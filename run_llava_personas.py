from __future__ import annotations

import os

os.environ["PYTHONBREAKPOINT"] = "0"

import argparse
import copy
import csv
import glob
import json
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
from emoji_likert_labels_prompt import format_expression_classification_prompt
from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates
from llava.mm_utils import tokenizer_image_token
from llava.model.builder import load_pretrained_model

warnings.filterwarnings("ignore")

# Paths relative to cwd = chehre_perc/code/ (same convention as qwen2.5_7B/run_qwen.py on cluster).
DEFAULT_INPUT_DIR = "../data/2111_videos"
# DEFAULT_INPUT_DIR = "../data/1_sample"
DEFAULT_OUTPUT_JSON = "../outputs/llava/llava__intccplx_subset_FD_1_least_ambig_v2_may19.json"
DEFAULT_RATINGS_CSV = "../data/merged_all.csv"
DEFAULT_VIDEO_LIST_CSV = "../data/least_ambig_300.csv"

# Persona grid for Likert scoring prompt (emoji_likert_labels_prompt); 5 × 5 = 25 forwards per video.
FRIENDLINESS_LEVELS = (
    "neutral",
#     "very_friendly",
#     "friendly",
#     "unfriendly",
#     "very_unfriendly",
)
STATUS_LEVELS = (
    "balanced",
    # "very_dominant",
    # "dominant",
    # "submissive",
    # "very_submissive",
)
PERSONA_RUNS_PER_VIDEO = len(FRIENDLINESS_LEVELS) * len(STATUS_LEVELS)


def _drop_none_expression_label(categories: list[str]) -> list[str]:
    """Remove the literal label 'None' (emoji_labels_prompt adds it via ensure_none_in_allowed)."""
    return [c for c in categories if isinstance(c, str) and c.strip() != "None"]


def _is_none_expression_token(value) -> bool:
    """Model/checklist pseudo-label for 'no expression' we do not score or analyze."""
    return isinstance(value, str) and value.strip() == "None"


def _strip_none_expression_from_parsed(parsed: dict | list | None) -> dict | list | None:
    """
    Drop the literal category key/value 'None' from decoded model JSON (scores dict,
    top_categories slots). Keeps raw_response unchanged.
    """
    if parsed is None:
        return None
    if isinstance(parsed, list):
        return [_strip_none_expression_from_parsed(x) for x in parsed]
    if not isinstance(parsed, dict):
        return parsed
    out = dict(parsed)
    scores = out.get("scores")
    if isinstance(scores, dict):
        cleaned: dict = {}
        for k, v in scores.items():
            ks = str(k) if k is not None else ""
            if _is_none_expression_token(ks):
                continue
            if _is_none_expression_token(v):
                continue
            cleaned[str(k)] = v
        out["scores"] = cleaned
    tc = out.get("top_categories")
    if isinstance(tc, list):
        new_tc = []
        for slot in tc:
            if not isinstance(slot, dict):
                new_tc.append(slot)
                continue
            filt = {kk: vv for kk, vv in slot.items() if not _is_none_expression_token(vv)}
            if filt:
                new_tc.append(filt)
        out["top_categories"] = new_tc
    return out


def _asymmetric_trim_bounds(
    total_frame_num: int, trim_start_frac: float, trim_end_frac: float
) -> tuple[int, int, bool]:
    """
    Inclusive frame index range [first_u, last_u] used for sampling after dropping
    round(trim_start_frac * N) frames from the beginning and round(trim_end_frac * N) from the end.
    If the trim would empty the clip, returns (0, total_frame_num - 1) and trim_fallback True.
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
    """
    Sample frames from the video. By default drops ~trim_start_frac of all frames from the
    start only (trim_end_frac from the end). Uniformly sample max_frames_num indices inside
    [first_u, last_u]. Set both fracs to 0 to use the full file.
    """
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
        it["parsed_json"] = _strip_none_expression_from_parsed(parsed)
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


def _iter_video_paths(input_dir: str, *, video_list_csv: str | None = None):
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

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            images=video_list,
            modalities=["video"],
            do_sample=False,
            temperature=0,
            max_new_tokens=max_new_tokens,
        )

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
    parser.add_argument(
        "--input_dir",
        default=DEFAULT_INPUT_DIR,
        help="Dataset root (many sample subfolders), OR one sample folder containing frames_256.mp4, "
        "OR a folder with exactly one sample subfolder.",
    )
    parser.add_argument("--video", default=None, help="Single video path (overrides --input_dir batch).")
    parser.add_argument("--output_json", default=DEFAULT_OUTPUT_JSON, help="Aggregated results JSON path.")
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append/resume into an existing output_json (default: overwrite each run).",
    )
    parser.add_argument("--ratings_csv", default=DEFAULT_RATINGS_CSV, help="merged_average_all.csv path.")
    parser.add_argument(
        "--video_list",
        default=None,
        metavar="PATH",
        help="Text file: one folder stem under --input_dir, or path to a .mp4, per line (# comments ok). "
        "When set, overrides --video_list_csv discovery.",
    )
    parser.add_argument(
        "--video_list_csv",
        default=None,
        metavar="PATH",
        help=(
            "CSV with video_name column (folders under --input_dir). "
            "If omitted: batch jobs use the default merged high-spread list; "
            "with --limit 1 (and no --video), scan all videos under --input_dir instead of that CSV. "
            "Pass \"\" to always glob the full tree."
        ),
    )
    parser.add_argument("--no_ground_truth", action="store_true", help="Skip attaching ratings CSV.")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max videos after discovery (0 = all). With limit 1 and no --video, discovery defaults to full-tree glob.",
    )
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
    args = parser.parse_args()

    if args.fix_responses_json:
        fix_responses_json_file(Path(args.fix_responses_json).resolve())
        return

    video_list_csv_used: str | None = None
    video_list_file_used: str | None = None
    if args.video:
        video_paths = [str(Path(args.video).resolve())]
    else:
        if args.video_list is not None and str(args.video_list).strip():
            video_list_file_used = str(Path(args.video_list).expanduser().resolve())
            video_paths = _iter_video_paths_from_text_list(
                str(Path(args.input_dir).resolve()),
                args.video_list,
            )
        else:
            single = _resolve_single_clip_if_sample_folder(args.input_dir)
            if single:
                video_paths = [single]
            else:
                if args.video_list_csv is not None:
                    video_list_csv_used = args.video_list_csv.strip() or None
                elif args.limit == 1:
                    video_list_csv_used = None
                else:
                    video_list_csv_used = DEFAULT_VIDEO_LIST_CSV
                video_paths = _iter_video_paths(
                    str(Path(args.input_dir).resolve()),
                    video_list_csv=video_list_csv_used,
                )

    if args.limit and args.limit > 0:
        video_paths = video_paths[: args.limit]

    if not video_paths:
        raise SystemExit(
            f"No videos resolved under {args.input_dir!r}. "
            "If this is one clip, use: --video PATH/to/frames_256.mp4 "
            "or set --input_dir to that sample folder (must contain frames_256.mp4). "
            "If this is the full dataset, point --input_dir at the parent of all sample folders "
            "(e.g. 2111_videos), not an empty or mismatched directory."
        )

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

    already_done: set[tuple] = set()
    if args.append:
        for it in existing.get("items", []):
            vp = it.get("video_path")
            if not isinstance(vp, str) or it.get("status") != "ok":
                continue
            if args.prompt is not None:
                already_done.add((vp,))
            else:
                fl = it.get("friendliness_level")
                sl = it.get("status_level")
                if isinstance(fl, str) and isinstance(sl, str):
                    already_done.add((vp, fl, sl))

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
        "video_list": None if args.video else video_list_file_used,
        "single_video": str(Path(args.video).resolve()) if args.video else None,
        "max_frames": args.max_frames,
        "trim_start_frac": args.trim_start_frac,
        "trim_end_frac": args.trim_end_frac,
        "max_new_tokens": args.max_new_tokens,
        "generated_at_unix": int(time.time()),
        "total_videos_discovered": len(video_paths),
        "ratings_csv": None if args.no_ground_truth else str(Path(args.ratings_csv).resolve()),
        "ratings_csv_rows": 0 if args.no_ground_truth else len(gt_by_stem),
        "prompt_mode": "emoji_labels" if args.prompt is None else "fixed",
        "emoji_labels_json": emoji_labels_path_resolved,
        "emoji_label_keys": len(emoji_to_labels) if emoji_to_labels else None,
        "persona_runs_per_video": 1 if args.prompt is not None else PERSONA_RUNS_PER_VIDEO,
        "friendliness_levels": None if args.prompt is not None else list(FRIENDLINESS_LEVELS),
        "status_levels": None if args.prompt is not None else list(STATUS_LEVELS),
    }

    processed = 0
    skipped = 0
    for idx, video_path in enumerate(video_paths, start=1):
        video_name = os.path.basename(os.path.dirname(video_path.rstrip("/")))
        gt_row = gt_by_stem.get(video_name) if gt_by_stem else None
        gt_emoji = gt_row.get("emoji_code") if isinstance(gt_row, dict) else None

        if args.prompt is not None:
            persona_combos: list[tuple[str | None, str | None]] = [(None, None)]
        else:
            assert emoji_to_labels is not None
            persona_combos = [(fl, sl) for fl in FRIENDLINESS_LEVELS for sl in STATUS_LEVELS]

        if args.prompt is not None:
            skip_key = (video_path,)
            if skip_key in already_done:
                skipped += 1
                continue
        else:
            pending = [(fl, sl) for fl, sl in persona_combos if (video_path, fl, sl) not in already_done]
            if not pending:
                skipped += PERSONA_RUNS_PER_VIDEO
                continue
            persona_combos = pending

        print(f"\n[{idx}/{len(video_paths)}] {video_path} ({len(persona_combos)} persona run(s))")

        if args.prompt is not None:
            expr_emoji = None
            allowed_cats = None
            categories_src = "fixed_prompt"
            allowed_json = "[]"
        else:
            assert emoji_to_labels is not None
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

        run_i = 0
        for friendliness_level, status_level in persona_combos:
            run_i += 1
            if args.prompt is not None:
                prompt_text = args.prompt
                persona_key = None
            else:
                assert friendliness_level is not None and status_level is not None
                prompt_text = format_expression_classification_prompt(
                    allowed_json,
                    friendliness_level,
                    status_level,
                )
                persona_key = f"{friendliness_level}_{status_level}"

            print(f"  persona {run_i}/{len(persona_combos)} {persona_key or 'fixed_prompt'}", flush=True)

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
                    trim_start_frac=args.trim_start_frac,
                    trim_end_frac=args.trim_end_frac,
                )
                item["video_info"] = video_info
                item["raw_response"] = raw
                _, parsed = clean_decode_response(raw)
                item["parsed_json"] = _strip_none_expression_from_parsed(parsed)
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

    print(
        f"\nDone. processed={processed}, skipped={skipped}, videos={len(video_paths)}. "
        f"Wrote {output_json}."
    )
    if not args.no_ground_truth:
        print_ratings_csv_gap_report(existing.get("items", []), gt_by_stem)


if __name__ == "__main__":
    main()
