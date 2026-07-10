from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import re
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
from emoji_likert_labels_prompt import format_expression_classification_prompt
from qwen_omni_utils import process_mm_info

DEFAULT_INPUT_DIR = "../data/2111_videos"
DEFAULT_OUTPUT_JSON = "../outputs/qwen/qwen2.5__intccplx_subset_VA_25_most_ambig_may23.json"
DEFAULT_RATINGS_CSV = "../data/average_all_grouped.csv"
DEFAULT_VIDEO_LIST_CSV = "../data/most_ambig_300.csv"

# FRIENDLINESS_LEVELS = (
#     "neutral",
#     "very_friendly",
#     "friendly",
#     "unfriendly",
#     "very_unfriendly",
# )
# STATUS_LEVELS = (
#     "balanced",
#     "very_dominant",
#     "dominant",
#     "submissive",
#     "very_submissive",
# )

VALENCE_LEVELS = (
    "neutral",
    "very_high",
    "high",
    "very_low",
    "low",
)
AROUSAL_LEVELS = (
    "neutral",
    "very_positive",
    "positive",
    "very_negative",
    "negative",
)
# PERSONA_RUNS_PER_VIDEO = len(FRIENDLINESS_LEVELS) * len(STATUS_LEVELS)
PERSONA_RUNS_PER_VIDEO = len(VALENCE_LEVELS) * len(AROUSAL_LEVELS)


def set_reproducibility(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _stem_from_csv_video_name(video_name: str) -> str:
    vn = (video_name or "").strip()
    if vn.endswith(".mp4"):
        vn = vn[:-4]
    return vn


_EMOJI_CODE_RE = re.compile(r"^[0-9a-fA-F]{4,10}$")


def _normalize_emoji_code(code: str | None) -> str | None:
    if not isinstance(code, str):
        return None
    c = code.strip().lower()
    if not c:
        return None
    return c if _EMOJI_CODE_RE.match(c) else None


def _emoji_code_from_video_stem(stem: str) -> str | None:
    """
    Chehre folder stems typically end with '_<emoji_hex>' e.g. 'WF_Y_001--uuid_1f92c'.
    Returns normalized lower-case hex, or None if not present/invalid.
    """
    if not isinstance(stem, str) or not stem:
        return None
    tail = stem.rsplit("_", 1)[-1]
    return _normalize_emoji_code(tail)


def _filter_video_paths_by_emoji_codes(video_paths: list[str], emoji_codes: set[str]) -> list[str]:
    if not emoji_codes:
        return video_paths
    kept: list[str] = []
    for vp in video_paths:
        stem = os.path.basename(os.path.dirname(vp.rstrip("/")))
        code = _emoji_code_from_video_stem(stem)
        if code in emoji_codes:
            kept.append(vp)
    return kept


def _iter_video_paths(input_dir: str, *, video_list_csv: str | None = None) -> list[str]:
    """
    If video_list_csv is set, return one mp4 path per CSV row (under input_dir/<stem>/),
    in CSV order. Otherwise glob all videos under input_dir (legacy).
    """
    root = Path(input_dir).resolve()
    if video_list_csv:
        csv_path = Path(video_list_csv).expanduser().resolve()
        if not csv_path.is_file():
            raise SystemExit(f"--video_list_csv not found: {csv_path}")
        stems: list[str] = []
        seen: set[str] = set()
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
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


def _iter_video_paths_from_text_list(input_dir: str, list_path: str) -> list[str]:
    """One folder stem (under input_dir) or path to an existing .mp4 per line; skip blanks and # comments."""
    root = Path(input_dir).resolve()
    lp = Path(list_path).expanduser().resolve()
    if not lp.is_file():
        raise SystemExit(f"--video_list not found: {lp}")

    paths: list[str] = []
    seen: set[str] = set()
    missing: list[str] = []

    def append_stem(stem: str) -> None:
        if not stem or stem in seen:
            return
        seen.add(stem)
        folder = root / stem
        candidate = folder / "frames_256.mp4"
        if candidate.is_file():
            paths.append(str(candidate))
            return
        mp4s = sorted(folder.glob("*.mp4"))
        if mp4s:
            paths.append(str(mp4s[0].resolve()))
        else:
            missing.append(stem)

    with open(lp, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = Path(line).expanduser()
            if p.is_file():
                key = str(p.resolve())
                if key not in seen:
                    seen.add(key)
                    paths.append(key)
                continue
            append_stem(_stem_from_csv_video_name(line))

    if missing:
        print(
            f"Warning: {len(missing)} list entr(y/ies) missing under {root} "
            f"(no frames_256.mp4 / *.mp4); skipped. Example: {missing[:3]}",
            flush=True,
        )
    return paths


def _resolve_single_clip_if_sample_folder(input_dir: str) -> str | None:
    """
    If --input_dir points at one Chehre sample folder, return its mp4 path.
    Handles: .../<stem>/frames_256.mp4 or .../<stem>/ with a single *.mp4,
    or .../ containing exactly one subfolder that holds the clip.
    """
    root = Path(input_dir).resolve()
    if not root.is_dir():
        return None
    direct = root / "frames_256.mp4"
    if direct.is_file():
        return str(direct.resolve())
    mp4_here = sorted(root.glob("*.mp4"))
    if len(mp4_here) == 1:
        return str(mp4_here[0].resolve())
    subdirs = sorted(p for p in root.iterdir() if p.is_dir())
    if len(subdirs) == 1:
        one = subdirs[0]
        cand = one / "frames_256.mp4"
        if cand.is_file():
            return str(cand.resolve())
        mp4s = sorted(one.glob("*.mp4"))
        if len(mp4s) == 1:
            return str(mp4s[0].resolve())
    return None


def _drop_none_expression_label(categories: list[str]) -> list[str]:
    return [c for c in categories if isinstance(c, str) and c.strip() != "None"]

def _assistant_tail(text: str) -> str:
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
    Match run_qwen.py behavior: keep assistant JSON only + parsed object.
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


def _coerce_label_scores_from_indexed(
    parsed: dict | list | None, *, allowed_categories: list[str] | None
) -> dict | list | None:
    """
    Convert index-based scoring into label-keyed scores.

    Some persona prompts return:
      {"scores_by_index": [..], ...}
    where the list positions correspond to `allowed_categories`.

    We convert that into:
      {"scores": {"LabelA": v0, "LabelB": v1, ...}, ...}
    leaving other keys intact, and removing scores_by_index.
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
        k = allowed_categories[i]
        if isinstance(k, str) and k.strip():
            scores[k] = sbi[i]

    out = dict(parsed)
    out.pop("scores_by_index", None)
    out["scores"] = scores
    return out


def _normalize_score_keys(
    parsed: dict | list | None, *, allowed_categories: list[str] | None
) -> dict | list | None:
    """
    Best-effort normalization of score keys when the model introduces minor formatting drift
    (extra spaces / casing) or common abbreviations like "question" for "Questioning".
    """
    if not isinstance(parsed, dict):
        return parsed
    scores = parsed.get("scores")
    if not isinstance(scores, dict):
        return parsed
    if not isinstance(allowed_categories, list) or not allowed_categories:
        return parsed

    # Canonical map: normalized(label) -> label
    def norm(s: str) -> str:
        return " ".join(s.strip().split()).casefold()

    canon = {norm(lab): lab for lab in allowed_categories if isinstance(lab, str) and lab.strip()}
    # Common alias fixes (extend if you see more)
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
        if nk in aliases:
            target = aliases[nk]
            if target in canon:
                fixed[canon[target]] = v
                continue
        fixed[ks] = v

    out = dict(parsed)
    out["scores"] = fixed
    return out


def _validate_label_scores(
    parsed: dict | list | None, *, allowed_categories: list[str] | None
) -> tuple[bool, str | None]:
    """
    Ensure model returned scores for exactly the allowed labels and with int values 0-3.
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


def build_conversation(input_path: str, prompt: str, input_type: str, nframes: int = 32):
    content = []
    if input_type == "video":
        content.append({"type": "video", "video": input_path, "nframes": nframes})
    else:
        raise ValueError(f"Unsupported input_type for this runner: {input_type}")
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


def run_one_video(
    model,
    processor,
    *,
    video_path: str,
    prompt: str,
    nframes: int,
    max_new_tokens: int,
    use_audio_in_video: bool,
):
    conversation = build_conversation(
        input_path=video_path,
        prompt=prompt,
        input_type="video",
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

    with torch.no_grad():
        text_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            return_audio=False,
            use_audio_in_video=use_audio_in_video,
            do_sample=False,
            num_beams=1,
        )

    output_text = processor.batch_decode(
        text_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return output_text[0]


def main():
    parser = argparse.ArgumentParser(description="Run Qwen2.5-Omni on Chehre samples with 25 persona prompts (Likert).")
    parser.add_argument("--input_dir", default=DEFAULT_INPUT_DIR, help="Dataset root or one sample folder.")
    parser.add_argument("--video", default=None, help="Single video path (overrides discovery).")
    parser.add_argument("--video_list", default=None, help="Text file of stems or mp4 paths (overrides CSV).")
    parser.add_argument(
        "--video_list_csv",
        default=None,
        help="CSV with video_name column (folders under --input_dir). Default is merged high-spread list.",
    )
    parser.add_argument("--output_json", default=DEFAULT_OUTPUT_JSON, help="Aggregated results JSON.")
    parser.add_argument("--append", action="store_true", help="Append/resume into an existing output_json.")
    parser.add_argument("--ratings_csv", default=DEFAULT_RATINGS_CSV, help="Ratings CSV for ground-truth attach.")
    parser.add_argument("--no_ground_truth", action="store_true", help="Skip attaching ratings CSV.")
    parser.add_argument("--limit", type=int, default=0, help="Max videos after discovery (0 = all).")

    parser.add_argument("--emoji_labels_json", default=DEFAULT_EMOJI_LABELS_JSON)
    parser.add_argument(
        "--emoji_codes",
        default=None,
        help="Comma-separated emoji hex codes to include (e.g. 1f928,1f9d0). Matches video folder stem suffix after last underscore.",
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-Omni-7B")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--nframes", type=int, default=32, help="Video frames sampled for Qwen.")
    parser.add_argument(
        "--trim_start_frac",
        type=float,
        default=0.1,
        help="Fraction of total frames to drop from the beginning before Qwen samples nframes (0 = none). "
        "Uses a temp trimmed mp4 per source clip.",
    )
    parser.add_argument(
        "--trim_end_frac",
        type=float,
        default=0.0,
        help="Fraction of total frames to drop from the end before Qwen samples nframes (0 = none).",
    )
    parser.add_argument("--use_audio_in_video", action="store_true")
    parser.add_argument(
        "--persona",
        default=None,
        help=(
            "Run only one persona, formatted as '<valence>_<arousal>' "
            f"where valence in {VALENCE_LEVELS} and arousal in {AROUSAL_LEVELS}. "
            "Example: very_positive_very_high"
        ),
    )
    parser.add_argument(
        "--shuffle_personas",
        action="store_true",
        help="Shuffle the 25 persona order per video (uses --seed).",
    )

    parser.add_argument(
        "--fix-responses-json",
        metavar="PATH",
        default=None,
        help="Re-parse parsed_json from legacy response field and remove response; no model run.",
    )
    args = parser.parse_args()
    
    if args.fix_responses_json:
        path = Path(args.fix_responses_json).resolve()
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
                continue
            _, parsed = clean_qwen_decode(raw)
            it["raw_response"] = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
            it.pop("response", None)
            parsed = _coerce_label_scores_from_indexed(parsed, allowed_categories=it.get("allowed_categories"))
            parsed = _normalize_score_keys(parsed, allowed_categories=it.get("allowed_categories"))
            ok, msg = _validate_label_scores(parsed, allowed_categories=it.get("allowed_categories"))
            if not ok:
                # keep parsed_json, but also mark an error so bad rows can be filtered
                it["parsed_json_error"] = msg
            it["parsed_json"] = parsed
            if parsed is not None:
                n_ok += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"Wrote {path}: parsed_json recovered for {n_ok}/{len(data['items'])} items.")
        return

    set_reproducibility(args.seed)

    persona_filter: tuple[str, str] | None = None
    if args.persona is not None and str(args.persona).strip():
        p = str(args.persona).strip()
        if "_" not in p:
            raise SystemExit("--persona must look like '<friendliness>_<status>'")
        fl, sl = p.rsplit("_", 1)
        if fl not in VALENCE_LEVELS or sl not in AROUSAL_LEVELS:
            raise SystemExit(
                f"--persona invalid: {p!r}. valence must be one of {VALENCE_LEVELS} "
                f"and arousal must be one of {AROUSAL_LEVELS}."
            )
        persona_filter = (fl, sl)

    emoji_labels_path = os.path.abspath(os.path.expanduser(args.emoji_labels_json))
    if not os.path.isfile(emoji_labels_path):
        raise SystemExit(f"Emoji labels JSON not found: {emoji_labels_path}")
    emoji_to_labels = load_emoji_to_labels(emoji_labels_path)
    emoji_keys_sorted = sorted(emoji_to_labels.keys(), key=len, reverse=True)

    video_list_csv_used: str | None = None
    video_list_file_used: str | None = None
    if args.video:
        video_paths = [str(Path(args.video).resolve())]
    else:
        if args.video_list is not None and str(args.video_list).strip():
            video_list_file_used = str(Path(args.video_list).expanduser().resolve())
            video_paths = _iter_video_paths_from_text_list(str(Path(args.input_dir).resolve()), args.video_list)
        else:
            single = _resolve_single_clip_if_sample_folder(args.input_dir)
            if single:
                video_paths = [single]
            else:
                if args.video_list_csv is not None:
                    video_list_csv_used = args.video_list_csv.strip() or None
                else:
                    video_list_csv_used = DEFAULT_VIDEO_LIST_CSV
                video_paths = _iter_video_paths(str(Path(args.input_dir).resolve()), video_list_csv=video_list_csv_used)

    emoji_filter: set[str] = set()
    if args.emoji_codes is not None and str(args.emoji_codes).strip():
        for raw in str(args.emoji_codes).split(","):
            norm = _normalize_emoji_code(raw)
            if norm:
                emoji_filter.add(norm)
        if not emoji_filter:
            raise SystemExit(f"--emoji_codes provided but none looked like hex codes: {args.emoji_codes!r}")
        before = len(video_paths)
        video_paths = _filter_video_paths_by_emoji_codes(video_paths, emoji_filter)
        print(f"Emoji filter kept {len(video_paths)}/{before} video(s): {sorted(emoji_filter)}", flush=True)

    if args.limit and args.limit > 0:
        video_paths = video_paths[: args.limit]
    if not video_paths:
        raise SystemExit(f"No videos resolved under {args.input_dir!r}")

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

    already_done: set[tuple] = set()
    if args.append:
        for it in existing.get("items", []):
            vp = it.get("video_path")
            if not isinstance(vp, str) or it.get("status") != "ok":
                continue
            fl = it.get("friendliness_level")
            sl = it.get("status_level")
            if isinstance(fl, str) and isinstance(sl, str):
                already_done.add((vp, fl, sl))

    to_process_videos = 0
    for vp in video_paths:
        pending = 0
        for fl in VALENCE_LEVELS:
            for sl in AROUSAL_LEVELS:
                if (vp, fl, sl) not in already_done:
                    pending += 1
        if pending:
            to_process_videos += 1

    print(f"Discovered {len(video_paths)} video(s). Will process {to_process_videos} video(s).", flush=True)

    print("Loading model...", flush=True)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.disable_talker()

    print("Loading processor...", flush=True)
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)

    existing["meta"] = {
        "model": args.model,
        "input_dir": None if args.video else str(Path(args.input_dir).resolve()),
        "video_list_csv": None if args.video else (str(Path(video_list_csv_used).resolve()) if video_list_csv_used else None),
        "video_list": None if args.video else video_list_file_used,
        "single_video": str(Path(args.video).resolve()) if args.video else None,
        "nframes": args.nframes,
        "trim_start_frac": args.trim_start_frac,
        "trim_end_frac": args.trim_end_frac,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "generation": {"do_sample": False, "num_beams": 1},
        "generated_at_unix": int(time.time()),
        "total_videos_discovered": len(video_paths),
        "ratings_csv": None if args.no_ground_truth else str(Path(args.ratings_csv).resolve()),
        "ratings_csv_rows": 0 if args.no_ground_truth else len(gt_by_stem),
        "emoji_labels_json": emoji_labels_path,
        "emoji_label_keys": len(emoji_to_labels),
        "persona_runs_per_video": PERSONA_RUNS_PER_VIDEO,
        "valence_levels": list(VALENCE_LEVELS),
        "arousal_levels": list(AROUSAL_LEVELS),
        "persona_filter": f"{persona_filter[0]}_{persona_filter[1]}" if persona_filter else None,
        "shuffle_personas": bool(args.shuffle_personas),
    }

    processed = 0
    skipped = 0

    def _count_done_personas_for_video(video_path: str) -> int:
        """Count distinct (friendliness_level, status_level) marked ok for this video_path in existing items."""
        done: set[tuple[str, str]] = set()
        for it in existing.get("items", []):
            if not isinstance(it, dict):
                continue
            if it.get("status") != "ok":
                continue
            if it.get("video_path") != video_path:
                continue
            fl = it.get("friendliness_level")
            sl = it.get("status_level")
            if isinstance(fl, str) and isinstance(sl, str):
                done.add((fl, sl))
        return len(done)

    for idx, video_path in enumerate(video_paths, start=1):
        video_name = os.path.basename(os.path.dirname(video_path.rstrip("/")))
        gt_row = gt_by_stem.get(video_name) if gt_by_stem else None
        gt_emoji = gt_row.get("emoji_code") if isinstance(gt_row, dict) else None

        allowed_cats, expr_emoji, categories_src = resolve_allowed_categories(
            video_name,
            emoji_to_labels,
            emoji_keys_sorted,
            gt_emoji,
        )
        allowed_cats = _drop_none_expression_label(allowed_cats)
        allowed_json = json.dumps(allowed_cats, ensure_ascii=False)
        if categories_src == "fallback_all":
            print(
                f"Note: no emoji key matched video_name={video_name!r}; "
                "using union of all labels from emoji_to_labels.json.",
                flush=True,
            )

        pending = [(fl, sl) for fl in VALENCE_LEVELS for sl in AROUSAL_LEVELS]
        if persona_filter is not None:
            pending = [persona_filter]
        if args.shuffle_personas and len(pending) > 1:
            random.shuffle(pending)
        pending = [(fl, sl) for (fl, sl) in pending if (video_path, fl, sl) not in already_done]
        if not pending:
            done_n = _count_done_personas_for_video(video_path)
            expected = 1 if persona_filter else PERSONA_RUNS_PER_VIDEO
            print(
                f"\n[{idx}/{len(video_paths)}] Skipping {video_path}: "
                f"no pending personas (done={done_n}/{expected}). "
                f"{'--append is on' if args.append else 'not appending'}",
                flush=True,
            )
            skipped += expected
            continue

        print(f"\n[{idx}/{len(video_paths)}] {video_path} ({len(pending)} persona run(s))", flush=True)

        proc_path, trim_meta, trim_tmp = _qwen_prepare_trimmed_video(
            video_path,
            trim_start_frac=args.trim_start_frac,
            trim_end_frac=args.trim_end_frac,
        )
        try:
            for run_i, (friendliness_level, status_level) in enumerate(pending, start=1):
                persona_key = f"{friendliness_level}_{status_level}"
                prompt_text = format_expression_classification_prompt(allowed_json, friendliness_level, status_level)
                print(f"  persona {run_i}/{len(pending)} {persona_key}", flush=True)
                if run_i == 1:
                    print(prompt_text)
                    print("--------------------------------")
                item = {
                    "video_path": video_path,
                    "video_name": video_name,
                    "friendliness_level": friendliness_level,
                    "status_level": status_level,
                    "persona": persona_key,
                    "status": "error",
                    "error": None,
                    "raw_response": None,
                    "parsed_json": None,
                    "nframes": args.nframes,
                    "elapsed_s": None,
                    "expression_emoji_code": expr_emoji,
                    "allowed_categories": allowed_cats,
                    "allowed_categories_source": categories_src,
                    "video_info": {**trim_meta, "nframes": args.nframes},
                }

                t0 = time.time()
                try:
                    raw = run_one_video(
                        model,
                        processor,
                        video_path=proc_path,
                        prompt=prompt_text,
                        nframes=args.nframes,
                        max_new_tokens=args.max_new_tokens,
                        use_audio_in_video=args.use_audio_in_video,
                    )
                    item["raw_response"] = raw
                    _pretty, parsed = clean_qwen_decode(raw)
                    parsed = _coerce_label_scores_from_indexed(parsed, allowed_categories=allowed_cats)
                    parsed = _normalize_score_keys(parsed, allowed_categories=allowed_cats)
                    ok, msg = _validate_label_scores(parsed, allowed_categories=allowed_cats)
                    if not ok:
                        item["parsed_json_warning"] = msg
                    item["parsed_json"] = parsed
                    item["status"] = "ok"
                    print(item["parsed_json"])
                except Exception as e:
                    item["error"] = repr(e)
                finally:
                    item["elapsed_s"] = round(time.time() - t0, 3)

                if not args.no_ground_truth:
                    attach_ground_truth(item, gt_by_stem)

                existing["items"].append(item)
                processed += 1
                os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
                with open(output_json, "w", encoding="utf-8") as f:
                    json.dump(existing, f, indent=2)
        finally:
            if trim_tmp and os.path.isfile(trim_tmp):
                try:
                    os.unlink(trim_tmp)
                except OSError:
                    pass

    print(
        f"\nDone. processed={processed}, skipped={skipped}, videos={len(video_paths)}. Wrote {output_json}.",
        flush=True,
    )
    if not args.no_ground_truth:
        print_ratings_csv_gap_report(existing.get("items", []), gt_by_stem)


if __name__ == "__main__":
    main()

