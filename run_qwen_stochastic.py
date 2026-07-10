from __future__ import annotations

import argparse
import glob
import json
import os
import random
import secrets
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from decord import VideoReader, cpu
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

from ground_truth_merge import (
    attach_ground_truth,
    load_ground_truth_ratings_csv,
    print_ratings_csv_gap_report,
    read_json,
)

_CODE_ROOT = Path(__file__).resolve().parent.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))
from emoji_labels_prompt import (
    DEFAULT_EMOJI_LABELS_JSON,
    load_emoji_to_labels,
    resolve_allowed_categories,
)
from emoji_likert_seed_prompt import format_expression_likert_prompt
from qwen_omni_utils import process_mm_info

# DEFAULT_INPUT_DIR = "../../data/100_samples"
DEFAULT_INPUT_DIR = "../data/2111_videos"
# DEFAULT_INPUT_DIR = "../data/5_samples"
DEFAULT_OUTPUT_JSON = "../outputs/qwen/qwen2.5__emoji_subset_most_ambig_300_stochastic_tmp0.7_jul09_2.json"
DEFAULT_RATINGS_CSV = "../data/average_all_grouped.csv"
DEFAULT_VIDEO_LIST_CSV = "../data/most_ambig_300.csv"

_SEED_SPACE = 2**31 - 1


def set_cudnn_mode(*, deterministic: bool) -> None:
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def apply_torch_seed(seed: int) -> None:
    """Python + PyTorch RNG only (call before each stochastic generate when seeds must differ)."""
    seed = int(seed) % _SEED_SPACE
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_generation_runtime(cli_seed: int | None) -> None:
    """cuDNN: deterministic kernels when user pins --seed; otherwise faster non-deterministic ops."""
    set_cudnn_mode(deterministic=cli_seed is not None)


def repeat_seeds_from_base(base: int, n: int) -> list[int]:
    """n distinct seeds: base, base+1, … (modulo seed space)."""
    base = int(base) % _SEED_SPACE
    return [(base + i) % _SEED_SPACE for i in range(n)]


def _drop_none_label(categories: list[str] | None) -> list[str] | None:
    if categories is None:
        return None
    return [c for c in categories if isinstance(c, str) and c.strip() != "None"]


def _coerce_label_scores_from_indexed(
    parsed: dict | list | None, *, allowed_categories: list[str] | None
) -> dict | list | None:
    """
    If the model returns {"scores_by_index": [...]}, map it to {"scores": {label: score}}.
    This keeps output stable even if the model prefers index-based arrays.
    """
    if not isinstance(parsed, dict):
        return parsed
    sbi = parsed.get("scores_by_index")
    if not isinstance(sbi, list):
        return parsed
    if not isinstance(allowed_categories, list) or not allowed_categories:
        return parsed

    scores: dict[str, object] = {}
    n = min(len(allowed_categories), len(sbi))
    for i in range(n):
        lab = allowed_categories[i]
        if isinstance(lab, str) and lab.strip():
            scores[lab] = sbi[i]

    out = dict(parsed)
    out.pop("scores_by_index", None)
    out["scores"] = scores
    return out


def _validate_label_scores(
    parsed: dict | list | None, *, allowed_categories: list[str] | None
) -> tuple[bool, str | None]:
    """
    Ensure model returned scores for exactly the allowed labels.
    Returns (ok, error_message).
    """
    if not isinstance(allowed_categories, list) or not allowed_categories:
        return True, None
    if not isinstance(parsed, dict):
        return False, "parsed_json is not an object"
    scores = parsed.get("scores")
    if not isinstance(scores, dict):
        return False, "missing 'scores' dict"

    allowed_set = {c for c in allowed_categories if isinstance(c, str) and c.strip()}
    got_set = {str(k) for k in scores.keys()}
    missing = sorted(allowed_set - got_set)
    extra = sorted(got_set - allowed_set)
    if missing or extra:
        return False, f"scores keys mismatch: missing={missing[:5]} extra={extra[:5]}"
    bad: list[str] = []
    for k, v in scores.items():
        if not isinstance(v, int) or v not in (0, 1, 2, 3):
            bad.append(str(k))
            if len(bad) >= 5:
                break
    if bad:
        return False, f"invalid score values (expected int 0-3) for keys={bad}"
    return True, None


def _normalize_score_keys(
    parsed: dict | list | None, *, allowed_categories: list[str] | None
) -> dict | list | None:
    if not isinstance(parsed, dict):
        return parsed
    scores = parsed.get("scores")
    if not isinstance(scores, dict):
        return parsed
    if not isinstance(allowed_categories, list) or not allowed_categories:
        return parsed

    def norm(s: str) -> str:
        return " ".join(s.strip().split()).casefold()

    canon = {norm(lab): lab for lab in allowed_categories if isinstance(lab, str) and lab.strip()}
    aliases = {
        "question": "questioning",
        "questioning": "questioning",
    }

    fixed: dict[str, object] = {}
    for k, v in scores.items():
        ks = str(k)
        nk = norm(ks)
        if nk in canon:
            fixed[canon[nk]] = v
            continue
        if nk in aliases and aliases[nk] in canon:
            fixed[canon[aliases[nk]]] = v
            continue
        # If it doesn't match, just keep key as-is
        fixed[ks] = v

    out = dict(parsed)
    out["scores"] = fixed
    return out


def _write_mp4_rgb_uint8(frames_thwc: np.ndarray, fps: float, out_path: str) -> None:
    """Write (T,H,W,3) uint8 RGB to H.264/MP4 without relying on torchvision.io.write_video (often missing)."""
    x = np.asarray(frames_thwc)
    if x.dtype != np.uint8:
        x = np.clip(x, 0, 255).astype(np.uint8)
    if x.ndim != 4 or x.shape[-1] != 3:
        raise ValueError(f"expected (T,H,W,3) uint8 RGB, got {x.shape} {x.dtype}")

    errs: list[str] = []

    try:
        from torchvision.io import write_video as tv_write_video

        tv_write_video(out_path, x, fps=fps, video_codec="libx264", options={"crf": "20"})
        return
    except Exception as e:
        errs.append(f"torchvision.io.write_video: {e!r}")

    try:
        import imageio.v2 as imageio

        imageio.mimsave(
            out_path,
            [x[i] for i in range(x.shape[0])],
            fps=max(1e-3, float(fps)),
            codec="libx264",
            macro_block_size=1,
        )
        return
    except Exception as e:
        errs.append(f"imageio: {e!r}")

    try:
        import cv2

        t, h, w, c = x.shape
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(out_path, fourcc, max(1e-3, float(fps)), (w, h))
        if not vw.isOpened():
            raise RuntimeError("cv2.VideoWriter isOpened()==False")
        for i in range(t):
            vw.write(cv2.cvtColor(x[i], cv2.COLOR_RGB2BGR))
        vw.release()
        return
    except Exception as e:
        errs.append(f"cv2: {e!r}")

    raise RuntimeError("Could not write temp mp4 for Qwen trim; tried: " + "; ".join(errs))


def _qwen_prepare_trimmed_video(
    src_path: str, *, trim_start_frac: float, trim_end_frac: float
) -> tuple[str, dict, str | None]:
    """
    Qwen's processor reads the file end-to-end. When trimming is requested, write a short-lived
    mp4 of the kept frame range and return its path.

    Returns (path_for_processor, meta, temp_path_or_none).
    """
    ts = max(0.0, float(trim_start_frac))
    te = max(0.0, float(trim_end_frac))
    if ts <= 0 and te <= 0:
        return src_path, {"trim_start_frac": ts, "trim_end_frac": te, "used_temp_trim": False}, None

    vr = VideoReader(src_path, ctx=cpu(0), num_threads=1)
    n = len(vr)
    if n < 1:
        raise ValueError(f"empty video: {src_path}")
    fps = float(vr.get_avg_fps())
    max_idx = n - 1
    skip_s = int(round(ts * n)) if ts > 0 else 0
    skip_e = int(round(te * n)) if te > 0 else 0
    skip_s = max(0, min(skip_s, max_idx))
    skip_e = max(0, min(skip_e, max_idx - skip_s))
    start_i = skip_s
    end_excl = n - skip_e
    if end_excl <= start_i:
        return src_path, {
            "trim_start_frac": ts,
            "trim_end_frac": te,
            "original_num_frames": n,
            "used_temp_trim": False,
            "trim_skipped_insufficient_length": True,
        }, None

    batch = vr.get_batch(list(range(start_i, end_excl))).asnumpy()
    fd, tmp_path = tempfile.mkstemp(suffix=".mp4", prefix="qwen_trim_")
    os.close(fd)
    _write_mp4_rgb_uint8(batch, fps, tmp_path)
    return tmp_path, {
        "trim_start_frac": ts,
        "trim_end_frac": te,
        "original_num_frames": n,
        "trimmed_first_frame_index": int(start_i),
        "trimmed_num_frames": int(end_excl - start_i),
        "used_temp_trim": True,
        "trim_skipped_insufficient_length": False,
    }, tmp_path


def _format_repair_prompt(
    allowed_json: str, *, seed_base: int | None, previous_raw: str
) -> str:
    """
    Second-chance prompt when the model returns invalid/mangled score keys.
    Keep it short and force exact keys.
    """
    seed_txt = "null" if seed_base is None else str(int(seed_base))
    return f"""
Your previous JSON had invalid score keys.

Allowed categories (keys must match these EXACTLY):
{allowed_json}

Return strict JSON only with:
- seed_base (same value): {seed_txt}
- scores: a JSON object whose keys are EXACTLY the allowed labels above and whose values are integers 0,1,2,3
- visual_cues: brief visible facial cues

Do NOT shorten keys (no single letters like "F"). Do NOT add extra keys.

Previous output (for reference only, do not copy its keys):
{previous_raw}
""".strip()


def build_conversation(input_path: str, prompt: str, input_type: str, nframes: int = 32):
    content = []

    if input_type == "video":
        content.append({"type": "video", "video": input_path, "nframes": nframes})
    elif input_type == "image":
        content.append({"type": "image", "image": input_path})
    elif input_type == "audio":
        content.append({"type": "audio", "audio": input_path})
    elif input_type == "text":
        pass
    else:
        raise ValueError(f"Unknown input_type: {input_type}")

    content.append({"type": "text", "text": prompt})

    return [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "You are Qwen, a multimodal assistant. "
                        "Answer concisely and focus on visible evidence."
                    ),
                }
            ],
        },
        {
            "role": "user",
            "content": content,
        },
    ]


def _assistant_tail(text: str) -> str:
    """Qwen batch_decode often returns the full chat; keep only the assistant segment."""
    if not isinstance(text, str) or not text:
        return ""
    for marker in ("\nassistant\n", "\r\nassistant\r\n"):
        if marker in text:
            return text.split(marker, 1)[1]
    if text.startswith("assistant\n"):
        return text[len("assistant\n") :]
    return text.strip()


def _strip_markdown_json_fence(text: str) -> str:
    s = text.strip()
    if not s.startswith("```"):
        return s
    lines = s.split("\n")
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
    while lines and lines[-1].strip().replace("`", "") == "":
        lines.pop()
    while lines and lines[-1].strip() in ("```", "``", "`"):
        lines.pop()
    return "\n".join(lines).strip()


def _balanced_json_object_at(s: str, start: int) -> str | None:
    """Return substring s[start:end+1] for first balanced {...} from start, respecting strings."""
    if start < 0 or start >= len(s) or s[start] != "{":
        return None
    depth = 0
    i = start
    in_string = False
    escape = False
    while i < len(s):
        c = s[i]
        if in_string:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                in_string = False
        else:
            if c == '"':
                in_string = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return s[start : i + 1]
        i += 1
    return None


def _parse_first_json_object(s: str):
    """Find first {...} in s that json.loads successfully."""
    pos = 0
    while True:
        start = s.find("{", pos)
        if start == -1:
            return None
        chunk = _balanced_json_object_at(s, start)
        if chunk:
            try:
                return json.loads(chunk)
            except json.JSONDecodeError:
                pass
        pos = start + 1


def clean_qwen_decode(raw: str | dict | list | None) -> tuple[str, dict | list | None]:
    """
    From full batch_decode string: assistant JSON only + parsed object.
    Returns (pretty JSON string for storage, parsed dict/list or None).
    """
    if raw is None:
        return "", None
    if isinstance(raw, (dict, list)):
        return json.dumps(raw, ensure_ascii=False, indent=2), raw
    if not isinstance(raw, str):
        return str(raw), None

    tail = _assistant_tail(raw)
    unfenced = _strip_markdown_json_fence(tail)

    parsed = None
    for candidate in (unfenced.strip(), tail.strip(), raw.strip()):
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
            break
        except json.JSONDecodeError:
            parsed = _parse_first_json_object(candidate)
            if parsed is not None:
                break

    if parsed is not None:
        return json.dumps(parsed, ensure_ascii=False, indent=2), parsed

    clean = unfenced.strip() or tail.strip() or raw.strip()
    return clean, None


def ensure_top_categories_two_slots(parsed: dict | list | None) -> None:
    """
    In-place: keep only category_1 and category_2 entries in top_categories / top_3_categories;
    pad missing category_2 with "None". Drops category_3 so outputs stay two-slot.
    """
    if not isinstance(parsed, dict):
        return
    list_key = None
    if "top_3_categories" in parsed:
        list_key = "top_3_categories"
    elif "top_categories" in parsed:
        list_key = "top_categories"
    if list_key is None:
        return
    tc = parsed[list_key]
    if not isinstance(tc, list):
        return
    tc[:] = [e for e in tc if isinstance(e, dict) and "category_3" not in e]
    has_c2 = any(isinstance(e, dict) and "category_2" in e for e in tc)
    if not has_c2:
        tc.append({"category_2": "None"})


def fix_responses_json_file(path: Path) -> None:
    """Re-parse parsed_json from legacy `response` text, then strip `response` from the file."""
    path = path.resolve()
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise SystemExit(f"Expected dict with 'items' list: {path}")
    n_ok = 0
    for it in data["items"]:
        if not isinstance(it, dict):
            continue
        raw = it.get("response")
        if raw is None:
            it.pop("response", None)
            pj = it.get("parsed_json")
            if isinstance(pj, dict):
                ensure_top_categories_two_slots(pj)
            continue
        _, parsed = clean_qwen_decode(raw)
        it["raw_response"] = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
        it.pop("response", None)
        parsed = _coerce_label_scores_from_indexed(parsed, allowed_categories=it.get("allowed_categories"))
        it["parsed_json"] = parsed
        if isinstance(parsed, dict):
            ensure_top_categories_two_slots(parsed)
        if parsed is not None:
            n_ok += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"Wrote {path}: parsed_json recovered for {n_ok}/{len(data['items'])} items.")


def _stem_from_csv_video_name(video_name: str) -> str:
    vn = (video_name or "").strip()
    if vn.endswith(".mp4"):
        vn = vn[:-4]
    return vn


def _iter_video_paths(input_dir: str, *, video_list_csv: str | None = None) -> list[str]:
    root = Path(input_dir).resolve()
    if video_list_csv:
        csv_path = Path(video_list_csv).expanduser().resolve()
        if not csv_path.is_file():
            raise SystemExit(f"--video_list_csv not found: {csv_path}")
        stems: list[str] = []
        seen: set[str] = set()
        import csv as _csv

        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = _csv.DictReader(f)
            if reader.fieldnames is None or "video_name" not in reader.fieldnames:
                raise SystemExit(f"{csv_path} must have a video_name column")
            for row in reader:
                stem = _stem_from_csv_video_name(row.get("video_name", ""))
                if not stem or stem in seen:
                    continue
                seen.add(stem)
                stems.append(stem)

        paths: list[str] = []
        missing: list[str] = []
        for stem in stems:
            folder = root / stem
            candidate = folder / "frames_256.mp4"
            if candidate.is_file():
                paths.append(str(candidate))
                continue
            mp4s = sorted(folder.glob("*.mp4"))
            if mp4s:
                paths.append(str(mp4s[0].resolve()))
            else:
                missing.append(stem)
        if missing:
            print(
                f"Warning: {len(missing)} CSV folder(s) missing under {root} "
                f"(no frames_256.mp4 / *.mp4); skipping. Example: {missing[:3]}",
                flush=True,
            )
        return paths

    pattern = os.path.join(str(root), "**", "frames_256.mp4")
    paths = sorted(glob.glob(pattern, recursive=True))
    if not paths:
        paths = sorted(glob.glob(os.path.join(str(root), "**", "*.mp4"), recursive=True))
    return paths


def run_one_video(
    model,
    processor,
    *,
    video_path: str,
    prompt: str,
    input_type: str,
    nframes: int,
    max_new_tokens: int,
    use_audio_in_video: bool,
    temperature: float,
    top_p: float,
    top_k: int,
):
    conversation = build_conversation(
        input_path=video_path,
        prompt=prompt,
        input_type=input_type,
        nframes=nframes,
    )

    text = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=False,
    )

    audios, images, videos = process_mm_info(
        conversation,
        use_audio_in_video=use_audio_in_video,
    )

    inputs = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=use_audio_in_video,
    )

    inputs = inputs.to(model.device).to(model.dtype)

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        return_audio=False,
        use_audio_in_video=use_audio_in_video,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        num_beams=1,
    )
    if top_k > 0:
        gen_kwargs["top_k"] = top_k

    with torch.no_grad():
        text_ids = model.generate(**inputs, **gen_kwargs)

    output_text = processor.batch_decode(
        text_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return output_text[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dir",
        default=DEFAULT_INPUT_DIR,
        help="Root directory containing sample folders/videos (batch).",
    )
    parser.add_argument(
        "--video",
        default=None,
        help="If set, process only this video path (overrides batch from --input_dir).",
    )
    parser.add_argument(
        "--video_list_csv",
        default=None,
        help="CSV with video_name column (default high-spread). Pass empty string to glob all under --input_dir.",
    )
    parser.add_argument(
        "--input_type",
        choices=["video", "image", "audio", "text"],
        default="video",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Fixed prompt for every video (default: build from emoji_to_labels.json per video_name).",
    )
    parser.add_argument(
        "--emoji_labels_json",
        default=DEFAULT_EMOJI_LABELS_JSON,
        help="Maps emoji hex code -> allowed labels when --prompt is not set.",
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-Omni-7B")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Base RNG seed. With --repeats_per_video N>1, runs use seeds base, base+1, … "
            "Omit base for a random base (printed once)."
        ),
    )
    parser.add_argument(
        "--repeats_per_video",
        type=int,
        default=25,
        help="Run generation this many times per video (sequentially), each with a different seed; default 20.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (>0). Higher = more random (typical 0.6–1.2).",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Nucleus sampling: keep smallest token set with cumulative prob >= top_p.",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=20,
        help="Limit sampling to top_k logits; 0 disables top-k filtering.",
    )
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--nframes", type=int, default=32, help="Video frames sampled for Qwen.")
    parser.add_argument(
        "--trim_start_frac",
        type=float,
        default=0.1,
        help="Fraction of total frames to drop from the beginning before Qwen samples nframes (0 = none).",
    )
    parser.add_argument(
        "--trim_end_frac",
        type=float,
        default=0.0,
        help="Fraction of total frames to drop from the end before Qwen samples nframes (0 = none).",
    )
    parser.add_argument("--use_audio_in_video", action="store_true")
    parser.add_argument("--output_json", default=DEFAULT_OUTPUT_JSON, help="Aggregated results JSON.")
    parser.add_argument(
        "--ratings_csv",
        default=DEFAULT_RATINGS_CSV,
        help="CSV with video_name, emoji_code, avg_ratings, performer.",
    )
    parser.add_argument("--no_ground_truth", action="store_true", help="Do not attach ground truth from CSV.")
    parser.add_argument("--limit", type=int, default=0, help="Max videos to process (0 = no limit).")
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append/resume into an existing output_json (default: overwrite each run).",
    )
    parser.add_argument(
        "--fix-responses-json",
        metavar="PATH",
        default=None,
        help="Re-parse parsed_json from legacy response field and remove response; no model run.",
    )
    args = parser.parse_args()

    if not args.fix_responses_json and args.temperature <= 0:
        raise SystemExit("--temperature must be > 0 for stochastic sampling.")

    if not args.fix_responses_json and args.repeats_per_video < 1:
        raise SystemExit("--repeats_per_video must be >= 1.")

    repeat_seed_base: int | None = None
    repeat_seeds: list[int] = []
    if not args.fix_responses_json:
        prepare_generation_runtime(args.seed)
        repeat_seed_base = (
            int(args.seed) % _SEED_SPACE if args.seed is not None else secrets.randbelow(_SEED_SPACE)
        )
        repeat_seeds = repeat_seeds_from_base(repeat_seed_base, args.repeats_per_video)
        if args.seed is None:
            if args.repeats_per_video == 1:
                print(
                    f"Using random seed={repeat_seed_base} (pass --seed to reproduce this run).",
                    flush=True,
                )
            else:
                print(
                    f"Random repeat seed base={repeat_seed_base}: seeds are base+i for i in "
                    f"0..{args.repeats_per_video - 1} (pass --seed {repeat_seed_base} to replay).",
                    flush=True,
                )

    if args.fix_responses_json:
        fix_responses_json_file(Path(args.fix_responses_json).resolve())
        return

    if args.input_type != "video":
        raise SystemExit("Batch/resume format is implemented for --input_type video only.")

    video_list_csv_used: str | None = None
    if args.video:
        video_paths = [str(Path(args.video).resolve())]
    else:
        if args.video_list_csv is not None:
            video_list_csv_used = args.video_list_csv.strip() or None
        else:
            video_list_csv_used = DEFAULT_VIDEO_LIST_CSV
        video_paths = _iter_video_paths(
            str(Path(args.input_dir).resolve()),
            video_list_csv=video_list_csv_used,
        )

    if args.limit and args.limit > 0:
        video_paths = video_paths[: args.limit]

    if not video_paths:
        raise SystemExit(f"No videos resolved under {args.input_dir!r}")

    emoji_labels_path_resolved = None
    emoji_to_labels = None
    emoji_keys_sorted: list[str] = []
    if args.prompt is None:
        emoji_labels_path_resolved = os.path.abspath(os.path.expanduser(args.emoji_labels_json))
        if not os.path.isfile(emoji_labels_path_resolved):
            raise SystemExit(f"Emoji labels JSON not found: {emoji_labels_path_resolved}")
        emoji_to_labels = load_emoji_to_labels(emoji_labels_path_resolved)
        emoji_keys_sorted = sorted(emoji_to_labels.keys(), key=len, reverse=True)

    output_json = str(Path(args.output_json).resolve())

    if args.append:
        existing = read_json(output_json)
        if not isinstance(existing, dict) or "items" not in existing or not isinstance(existing["items"], list):
            existing = {"meta": {}, "items": []}
    else:
        existing = {"meta": {}, "items": []}

    for it in existing.get("items", []):
        if isinstance(it, dict):
            if it.get("response") is not None and it.get("raw_response") is None:
                r = it["response"]
                it["raw_response"] = r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)
            it.pop("response", None)

    gt_by_stem = {}
    if not args.no_ground_truth:
        gt_by_stem = load_ground_truth_ratings_csv(str(Path(args.ratings_csv).resolve()))
        for it in existing.get("items", []):
            if isinstance(it, dict):
                attach_ground_truth(it, gt_by_stem)

    already_done = set()
    if args.append:
        for it in existing.get("items", []):
            vp = it.get("video_path")
            if isinstance(vp, str) and it.get("status") == "ok":
                r = it.get("repeat_index")
                repeat_idx = int(r) if r is not None else 0
                already_done.add((vp, repeat_idx))

    print("Loading model...")
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.disable_talker()

    print("Loading processor...")
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)

    existing["meta"] = {
        "model": args.model,
        "input_dir": None if args.video else str(Path(args.input_dir).resolve()),
        "video_list_csv": None
        if args.video
        else (str(Path(video_list_csv_used).resolve()) if video_list_csv_used else None),
        "single_video": str(Path(args.video).resolve()) if args.video else None,
        "nframes": args.nframes,
        "trim_start_frac": args.trim_start_frac,
        "trim_end_frac": args.trim_end_frac,
        "max_new_tokens": args.max_new_tokens,
        "seed_base": repeat_seed_base,
        "repeats_per_video": args.repeats_per_video,
        "repeat_seeds": repeat_seeds,
        "generation": {
            "do_sample": True,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k if args.top_k > 0 else None,
            "num_beams": 1,
        },
        "generated_at_unix": int(time.time()),
        "total_videos_discovered": len(video_paths),
        "ratings_csv": None if args.no_ground_truth else str(Path(args.ratings_csv).resolve()),
        "ratings_csv_rows": 0 if args.no_ground_truth else len(gt_by_stem),
        "prompt_mode": "likert_all_labels" if args.prompt is None else "fixed",
        "emoji_labels_json": emoji_labels_path_resolved,
        "emoji_label_keys": len(emoji_to_labels) if emoji_to_labels else None,
    }

    processed = 0
    skipped = 0
    for idx, video_path in enumerate(video_paths, start=1):
        video_name = os.path.basename(os.path.dirname(video_path.rstrip("/")))
        print(f"\n[{idx}/{len(video_paths)}] {video_path}")

        proc_path, trim_meta, trim_tmp = _qwen_prepare_trimmed_video(
            video_path,
            trim_start_frac=args.trim_start_frac,
            trim_end_frac=args.trim_end_frac,
        )
        try:
            gt_row = gt_by_stem.get(video_name) if gt_by_stem else None
            gt_emoji = gt_row.get("emoji_code") if isinstance(gt_row, dict) else None

            if args.prompt is not None:
                prompt_text = args.prompt
                expr_emoji = None
                allowed_cats = None
                categories_src = "fixed_prompt"
            else:
                assert emoji_to_labels is not None
                allowed_cats, expr_emoji, categories_src = resolve_allowed_categories(
                    video_name,
                    emoji_to_labels,
                    emoji_keys_sorted,
                    gt_emoji,
                )
                allowed_cats = _drop_none_label(allowed_cats)
                allowed_json = json.dumps(allowed_cats, ensure_ascii=False)
                if categories_src == "fallback_all":
                    print(
                        f"Note: no emoji key matched video_name={video_name!r}; "
                        "using union of all labels from emoji_to_labels.json.",
                        flush=True,
                    )
            for repeat_idx, run_seed in enumerate(repeat_seeds):
                if (video_path, repeat_idx) in already_done:
                    skipped += 1
                    continue

                print(f"  repeat {repeat_idx + 1}/{len(repeat_seeds)} seed={run_seed}", flush=True)

                if args.prompt is None:
                    prompt_text = format_expression_likert_prompt(
                        allowed_json,
                        label_order_seed=run_seed,
                        video_key=video_name,
                    )

                item = {
                    "video_path": video_path,
                    "video_name": video_name,
                    "repeat_index": repeat_idx,
                    "run_seed": run_seed,
                    "status": "error",
                    "error": None,
                    "raw_response": None,
                    "parsed_json": None,
                    "video_info": {**trim_meta, "nframes": args.nframes},
                    "nframes": args.nframes,
                    "elapsed_s": None,
                    "expression_emoji_code": expr_emoji,
                    "allowed_categories": allowed_cats,
                    "allowed_categories_source": categories_src,
                }

                apply_torch_seed(run_seed)

                t0 = time.time()
                try:
                    raw = run_one_video(
                        model,
                        processor,
                        video_path=proc_path,
                        prompt=prompt_text,
                        input_type=args.input_type,
                        nframes=args.nframes,
                        max_new_tokens=args.max_new_tokens,
                        use_audio_in_video=args.use_audio_in_video,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                    )
                    item["raw_response"] = raw
                    _, parsed = clean_qwen_decode(raw)
                    parsed = _coerce_label_scores_from_indexed(parsed, allowed_categories=allowed_cats)
                    parsed = _normalize_score_keys(parsed, allowed_categories=allowed_cats)
                    ok, msg = _validate_label_scores(parsed, allowed_categories=allowed_cats)
                    if not ok:
                        item["parsed_json_warning"] = msg
                    item["parsed_json"] = parsed
                    item["status"] = "ok"
                except Exception as e:
                    item["error"] = repr(e)
                finally:
                    item["elapsed_s"] = round(time.time() - t0, 3)

                if not args.no_ground_truth:
                    attach_ground_truth(item, gt_by_stem)

                existing["items"].append(item)
                processed += 1

                print(item["parsed_json"])
                os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
                with open(output_json, "w", encoding="utf-8") as f:
                    json.dump(existing, f, indent=2)
        finally:
            if trim_tmp and os.path.isfile(trim_tmp):
                try:
                    os.unlink(trim_tmp)
                except OSError:
                    pass

    total_slots = len(video_paths) * len(repeat_seeds)
    print(
        f"\nDone. processed={processed}, skipped={skipped}, "
        f"videos={len(video_paths)}, repeats_per_video={len(repeat_seeds)}, slots={total_slots}. "
        f"Wrote {output_json}."
    )
    if not args.no_ground_truth:
        print_ratings_csv_gap_report(existing.get("items", []), gt_by_stem)


if __name__ == "__main__":
    main()
