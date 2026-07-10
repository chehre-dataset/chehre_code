from __future__ import annotations

import os

os.environ["PYTHONBREAKPOINT"] = "0"

import argparse
import copy
import glob
import json
import random
import secrets
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from decord import VideoReader, cpu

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
from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates
from llava.mm_utils import tokenizer_image_token
from llava.model.builder import load_pretrained_model

warnings.filterwarnings("ignore")

# Paths relative to cwd = chehre_perc/code/ (same convention as qwen2.5_7B/run_qwen.py on cluster).
DEFAULT_INPUT_DIR = "../data/2111_videos"
DEFAULT_OUTPUT_JSON = "../outputs/llava/llava__emoji_subset_least_ambig_300_stochastic_temp7_may19.json"
DEFAULT_RATINGS_CSV = "../data/merged_all.csv"
DEFAULT_VIDEO_LIST_CSV = "../data/least_ambig_300.csv"

_SEED_SPACE = 2**31 - 1


def set_cudnn_mode(*, deterministic: bool) -> None:
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def apply_torch_seed(seed: int) -> None:
    seed = int(seed) % _SEED_SPACE
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_generation_runtime(cli_seed: int | None) -> None:
    set_cudnn_mode(deterministic=cli_seed is not None)


def repeat_seeds_from_base(base: int, n: int) -> list[int]:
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
    return True, None


def _asymmetric_trim_bounds(
    total_frame_num: int, trim_start_frac: float, trim_end_frac: float
) -> tuple[int, int, bool]:
    """
    Inclusive frame index range [first_u, last_u] after dropping
    round(trim_start_frac * N) from the start and round(trim_end_frac * N) from the end.
    If the trim would empty the clip, returns full range and trim_fallback True.
    """
    if total_frame_num <= 0:
        return 0, -1, True
    max_idx = total_frame_num - 1
    ts = max(0.0, float(trim_start_frac))
    te = max(0.0, float(trim_end_frac))
    skip_s = int(round(ts * total_frame_num)) if ts > 0 else 0
    skip_e = int(round(te * total_frame_num)) if te > 0 else 0
    skip_s = max(0, min(skip_s, max_idx))
    skip_e = max(0, min(skip_e, max_idx - skip_s))
    first_u = skip_s
    last_u = max_idx - skip_e
    if last_u < first_u:
        return 0, max_idx, True
    return first_u, last_u, False


def load_video(
    video_path,
    max_frames_num=32,
    fps=1,
    force_sample=True,
    *,
    trim_start_frac: float = 0.1,
    trim_end_frac: float = 0.0,
):
    if max_frames_num == 0:
        return np.zeros((1, 336, 336, 3)), "0.00s", 0.0, {}

    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    total_frame_num = len(vr)
    fps_v = vr.get_avg_fps()
    video_time = total_frame_num / fps_v

    first_u, last_u, trim_fallback = _asymmetric_trim_bounds(
        total_frame_num, trim_start_frac, trim_end_frac
    )

    frame_step = max(1, round(fps_v / fps))
    frame_idx = list(range(first_u, last_u + 1, frame_step))

    if len(frame_idx) > max_frames_num or force_sample:
        frame_idx = np.linspace(
            first_u,
            last_u,
            max_frames_num,
            dtype=int,
        ).tolist()

    frame_time = [i / fps_v for i in frame_idx]
    frame_time = ",".join([f"{t:.2f}s" for t in frame_time])

    frames = vr.get_batch(frame_idx).asnumpy()
    sampling_meta = {
        "trim_start_frac": float(trim_start_frac),
        "trim_end_frac": float(trim_end_frac),
        "sample_first_frame_index": int(first_u),
        "sample_last_frame_index": int(last_u),
        "total_frames_in_file": int(total_frame_num),
        "trim_skipped_insufficient_length": trim_fallback,
    }
    return frames, frame_time, video_time, sampling_meta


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


def clean_decode_response(raw: str | dict | list | None) -> tuple[str, dict | list | None]:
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
            continue
        _, parsed = clean_decode_response(raw)
        it["raw_response"] = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
        it.pop("response", None)
        it["parsed_json"] = _coerce_label_scores_from_indexed(
            parsed, allowed_categories=it.get("allowed_categories")
        )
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
    tokenizer,
    model,
    image_processor,
    device: str,
    conv_template: str,
    *,
    video_path: str,
    prompt: str,
    max_frames: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    trim_start_frac: float = 0.1,
    trim_end_frac: float = 0.0,
) -> tuple[str, dict]:
    video, frame_time, video_time, sampling_meta = load_video(
        video_path,
        max_frames_num=max_frames,
        fps=1,
        force_sample=True,
        trim_start_frac=trim_start_frac,
        trim_end_frac=trim_end_frac,
    )

    video_tensor = image_processor.preprocess(video, return_tensors="pt")["pixel_values"]
    video_tensor = video_tensor.to(device).to(torch.bfloat16)
    video_list = [video_tensor]

    n_tot = int(sampling_meta.get("total_frames_in_file") or 0)
    fi = int(sampling_meta.get("sample_first_frame_index") or 0)
    la = int(sampling_meta.get("sample_last_frame_index") or 0)
    dropped_start = fi
    dropped_end = max(0, n_tot - 1 - la) if n_tot > 0 else 0
    trim_parts: list[str] = []
    if dropped_start > 0:
        trim_parts.append(f"the first {dropped_start} frames are excluded")
    if dropped_end > 0:
        trim_parts.append(f"the last {dropped_end} frames are excluded")
    trim_clause = f"{' and '.join(trim_parts)}; " if trim_parts else ""
    time_instruction = (
        f"The video lasts for {video_time:.2f} seconds, and "
        f"{trim_clause}"
        f"{len(video_list[0])} frames are uniformly sampled from the remaining footage. "
        f"These frames are located at {frame_time}. "
        f"Answer the following question about the video."
    )

    question = DEFAULT_IMAGE_TOKEN + f"\n{time_instruction}\n{prompt}"

    conv = copy.deepcopy(conv_templates[conv_template])
    conv.append_message(conv.roles[0], question)
    conv.append_message(conv.roles[1], None)
    prompt_question = conv.get_prompt()

    input_ids = (
        tokenizer_image_token(
            prompt_question,
            tokenizer,
            IMAGE_TOKEN_INDEX,
            return_tensors="pt",
        )
        .unsqueeze(0)
        .to(device)
    )

    # LlavaQwenForCausalLM.generate(..., inputs, images, ...) expects token ids as the *first*
    # positional arg (`inputs`). Passing input_ids=... only puts it in **kwargs, so multimodal
    # prep sees inputs=None and crashes with: 'NoneType' object has no attribute 'shape'.
    gen_kw = dict(
        images=video_list,
        modalities=["video"],
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
    )
    if top_k > 0:
        gen_kw["top_k"] = top_k

    with torch.no_grad():
        output_ids = model.generate(input_ids, **gen_kw)

    raw = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    video_info = {
        "video_time_s": round(float(video_time), 4),
        "frame_time_labels": frame_time,
        "num_sampled_frames": int(len(video_list[0])),
        **sampling_meta,
    }
    return raw, video_info


def main():
    parser = argparse.ArgumentParser(description="Run LLaVA-Video on Chehre samples; write meta/items JSON.")
    parser.add_argument("--input_dir", default=DEFAULT_INPUT_DIR, help="Root with sample folders / videos.")
    parser.add_argument("--video", default=None, help="Single video path (overrides --input_dir batch).")
    parser.add_argument(
        "--video_list_csv",
        default=None,
        help="CSV with video_name column (default high-spread). Pass empty string to glob all under --input_dir.",
    )
    parser.add_argument("--output_json", default=DEFAULT_OUTPUT_JSON, help="Aggregated results JSON path.")
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append/resume into an existing output_json (default: overwrite each run).",
    )
    parser.add_argument("--ratings_csv", default=DEFAULT_RATINGS_CSV, help="merged_average_all.csv path.")
    parser.add_argument("--no_ground_truth", action="store_true", help="Skip attaching ratings CSV.")
    parser.add_argument("--limit", type=int, default=0, help="Max videos (0 = all).")
    parser.add_argument(
        "--fix-responses-json",
        metavar="PATH",
        default=None,
        help="Re-parse parsed_json from legacy response field and remove response; no model run.",
    )

    parser.add_argument("--pretrained", default="lmms-lab/LLaVA-Video-7B-Qwen2")
    parser.add_argument("--model_name", default="llava_qwen")
    parser.add_argument("--conv_template", default="qwen_1_5")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_frames", type=int, default=32)
    parser.add_argument(
        "--trim_start_frac",
        type=float,
        default=0.1,
        help="Fraction of total frames to drop from the beginning before uniform sampling (0 = none).",
    )
    parser.add_argument(
        "--trim_end_frac",
        type=float,
        default=0.0,
        help="Fraction of total frames to drop from the end before uniform sampling (0 = none).",
    )
    parser.add_argument("--max_new_tokens", type=int, default=512)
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
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Base RNG seed. With --repeats_per_video N>1, uses seeds base, base+1, … "
            "Omit for a random base (printed once)."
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
        help="Sampling temperature (>0). Higher = more random.",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Nucleus sampling top_p.",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=20,
        help="Top-k filtering; 0 disables.",
    )
    args = parser.parse_args()

    if args.fix_responses_json:
        fix_responses_json_file(Path(args.fix_responses_json).resolve())
        return

    if args.temperature <= 0:
        raise SystemExit("--temperature must be > 0 for stochastic sampling.")
    if args.repeats_per_video < 1:
        raise SystemExit("--repeats_per_video must be >= 1.")

    prepare_generation_runtime(args.seed)
    repeat_seed_base = (
        int(args.seed) % _SEED_SPACE if args.seed is not None else secrets.randbelow(_SEED_SPACE)
    )
    repeat_seeds_list = repeat_seeds_from_base(repeat_seed_base, args.repeats_per_video)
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
    tokenizer, model, image_processor, _max_length = load_pretrained_model(
        args.pretrained,
        None,
        args.model_name,
        torch_dtype="bfloat16",
        device_map={"": args.device},
        attn_implementation="sdpa",
    )
    model.eval()

    existing["meta"] = {
        "pretrained": args.pretrained,
        "model_name": args.model_name,
        "conv_template": args.conv_template,
        "device": args.device,
        "input_dir": None if args.video else str(Path(args.input_dir).resolve()),
        "video_list_csv": None
        if args.video
        else (str(Path(video_list_csv_used).resolve()) if video_list_csv_used else None),
        "single_video": str(Path(args.video).resolve()) if args.video else None,
        "max_frames": args.max_frames,
        "trim_start_frac": args.trim_start_frac,
        "trim_end_frac": args.trim_end_frac,
        "max_new_tokens": args.max_new_tokens,
        "seed_base": repeat_seed_base,
        "repeats_per_video": args.repeats_per_video,
        "repeat_seeds": repeat_seeds_list,
        "generation": {
            "do_sample": True,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k if args.top_k > 0 else None,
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
        for repeat_idx, run_seed in enumerate(repeat_seeds_list):
            if (video_path, repeat_idx) in already_done:
                skipped += 1
                continue

            print(f"  repeat {repeat_idx + 1}/{len(repeat_seeds_list)} seed={run_seed}", flush=True)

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
                "video_info": None,
                "max_frames": args.max_frames,
                "trim_start_frac": args.trim_start_frac,
                "trim_end_frac": args.trim_end_frac,
                "max_new_tokens": args.max_new_tokens,
                "elapsed_s": None,
                "expression_emoji_code": expr_emoji,
                "allowed_categories": allowed_cats,
                "allowed_categories_source": categories_src,
            }

            apply_torch_seed(run_seed)

            t0 = time.time()
            try:
                raw, video_info = run_one_video(
                    tokenizer,
                    model,
                    image_processor,
                    args.device,
                    args.conv_template,
                    video_path=video_path,
                    prompt=prompt_text,
                    max_frames=args.max_frames,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    trim_start_frac=args.trim_start_frac,
                    trim_end_frac=args.trim_end_frac,
                )
                item["video_info"] = video_info
                item["raw_response"] = raw
                _, parsed = clean_decode_response(raw)
                parsed = _coerce_label_scores_from_indexed(parsed, allowed_categories=allowed_cats)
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

    total_slots = len(video_paths) * len(repeat_seeds_list)
    print(
        f"\nDone. processed={processed}, skipped={skipped}, "
        f"videos={len(video_paths)}, repeats_per_video={len(repeat_seeds_list)}, slots={total_slots}. "
        f"Wrote {output_json}."
    )
    if not args.no_ground_truth:
        print_ratings_csv_gap_report(existing.get("items", []), gt_by_stem)


if __name__ == "__main__":
    main()
