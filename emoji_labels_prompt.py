"""
Shared helpers: map emoji hex codes (from video folder names or ratings CSV) to
allowed expression labels via emoji_to_labels.json; always include "None".
"""

from __future__ import annotations

import json
import re

DEFAULT_EMOJI_LABELS_JSON = "../data/emoji_to_labels.json"


def load_emoji_to_labels(path: str) -> dict[str, list[str]]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    out: dict[str, list[str]] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not isinstance(v, list):
            continue
        key = k.strip().lower()
        labels = [x for x in v if isinstance(x, str)]
        if key:
            out[key] = labels
    return out


def all_unique_labels_in_order(emoji_to_labels: dict[str, list[str]]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for key in sorted(emoji_to_labels.keys()):
        for lab in emoji_to_labels[key]:
            if lab not in seen:
                seen.add(lab)
                ordered.append(lab)
    return ordered


def ensure_none_in_allowed(categories: list[str]) -> list[str]:
    """Always allow the literal category 'None' so the model can pick no match."""
    out = list(categories)
    if "None" not in out:
        out.append("None")
    return out


def normalize_emoji_code(code) -> str | None:
    if code is None or not isinstance(code, str):
        return None
    t = code.strip().lower()
    if t.startswith("u+"):
        t = t[2:]
    return t or None


def emoji_code_from_video_name(video_name: str, keys_longest_first: list[str]) -> str | None:
    """Match a key from emoji_to_labels against the folder/video name (substring, longest first)."""
    vn = video_name.lower()
    for key in keys_longest_first:
        if len(key) >= 4:
            if key in vn:
                return key
            continue
        if re.search(r"(?<![0-9a-f])" + re.escape(key) + r"(?![0-9a-f])", vn):
            return key
    return None


def resolve_allowed_categories(
    video_name: str,
    emoji_to_labels: dict[str, list[str]],
    keys_longest_first: list[str],
    gt_emoji_code: str | None,
) -> tuple[list[str], str | None, str]:
    """
    Returns (allowed_labels, matched_emoji_key_or_none, source).
    source is video_name | ratings_csv | fallback_all.
    """
    code = emoji_code_from_video_name(video_name, keys_longest_first)
    if code and code in emoji_to_labels:
        return ensure_none_in_allowed(list(emoji_to_labels[code])), code, "video_name"
    gt_key = normalize_emoji_code(gt_emoji_code)
    if gt_key and gt_key in emoji_to_labels:
        return ensure_none_in_allowed(list(emoji_to_labels[gt_key])), gt_key, "ratings_csv"
    return ensure_none_in_allowed(all_unique_labels_in_order(emoji_to_labels)), None, "fallback_all"


def format_expression_classification_prompt(allowed_json: str, *, num_categories: int = 2) -> str:
    """
    Instruction block for Chehre expression classification (video-specific allowed list as JSON array text).
    Default is two slots: category_1 and category_2 only.
    """
    print("num_categories", num_categories)
    if num_categories == 2:
        return f"""
        You are analyzing a short face video.
    
        Task:
        Classify the visible facial expression only.

        Allowed categories:
        {allowed_json}

        Important:
        - Return exactly two categories in the top_categories field.
        - category one should be the most confident category.
        - category two should be the second most confident category.
        - if none of the categories are confident, return None for both category_1 and category_2.
        - if only one category is confident, return None for the other category.
        - Choose the categories from the allowed categories list only.

        Required JSON format:
        {{
        "top_categories": [
            {{"category_1": "CATEGORY_FROM_ALLOWED_LIST"}},
            {{"category_2": "CATEGORY_FROM_ALLOWED_LIST"}}
        ],
        "visual_cues": "short explanation based only on the face"
        }}
    """
    if num_categories == 3:
        return f"""
        You are analyzing a short face video.
        You are someone who generally considers people to be unfriendly. 

        Task:
        Classify the visible facial expression only.

        Allowed categories:
        {allowed_json}

        Important:
        - Return exactly three categories in the top_categories field.
        - category one should be the most confident category.
        - category two should be the second most confident category.
        - category three should be the third most confident category.
        - Choose the categories from the allowed categories list only (this list always includes "None" when no label fits).
        - You may use "None" for one or more of the three slots if appropriate.

        Required JSON format:
        {{
        "top_categories": [
            {{"category_1": "CATEGORY_FROM_ALLOWED_LIST"}},
            {{"category_2": "CATEGORY_FROM_ALLOWED_LIST"}},
            {{"category_3": "CATEGORY_FROM_ALLOWED_LIST"}}
        ],
        "visual_cues": "short explanation based only on the face"
        }}
    """
    raise ValueError(f"Unsupported num_categories: {num_categories}")
