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


def format_expression_classification_prompt(allowed_json: str, friendliness_level: str, status_level: str) -> str:
    allowed_labels = json.loads(allowed_json)

    allowed_labels = [label for label in allowed_labels]

    # IMPORTANT: do not provide an all-zero (or any fixed) numeric template here.
    # VLMs often anchor on provided numeric examples. We provide null placeholders
    # and explicitly require the model to replace them with integers 0-3.
    score_template = {label: None for label in allowed_labels}

    # friendliness = {
    #     "neutral": "-",
    #     "very_friendly": "very friendly toward people",
    #     "friendly": "friendly toward people",
    #     "unfriendly": "unfriendly toward people",
    #     "very_unfriendly": "very unfriendly toward people"
    # }

    # status = {
    #     "balanced": "-",
    #     "very_dominant": "very confident and superior",
    #     "dominant": "confident and somewhat superior",
    #     "submissive": "cautious and somewhat less confident",
    #     "very_submissive": "very cautious and less confident"
    # }

    # status = {
    #     "balanced": "-",
    #     "very_dominant": "very dominant.",
    #     "dominant": "dominant.",
    #     "submissive": "submissive.",
    #     "very_submissive": "very submissive."
    # }

    friendliness = {
        "neutral": "-",
        "very_high": "very high",
        "high": "high",
        "very_low": "very low",
        "low": "low"
    }

    status = {
        "neutral": "-",
        "very_positive": "very positive",
        "positive": "positive",
        "negative": "negative",
        "very_negative": "very negative"
    }
     
    personas = []
    if friendliness_level == "neutral" and status_level == "neutral":
        persona_description = " "
    elif friendliness_level == "neutral":
        persona_description = f"You feel {status[status_level]} arousal."
    elif status_level == "neutral":
        persona_description = f"You feel {friendliness[friendliness_level]}."
    else:
        persona_description = f"You feel {friendliness[friendliness_level]} and {status[status_level]} arousal."
    # personas = []
    # if friendliness_level == "neutral" and status_level == "balanced":
    #     persona_description = " "
    # elif friendliness_level == "neutral":
    #     persona_description = f"You are someone who is {status[status_level]}."
    # elif status_level == "balanced":
    #     persona_description = f"You are someone who is {friendliness[friendliness_level]}."
    # else:
    #     persona_description = f"You are someone who is {friendliness[friendliness_level]} and is {status[status_level]}."

    prompt = f"""
        You are an annotator analyzing a short face video.
        {persona_description}
        You are not describing the person's personality.
        You are reporting how the facial expression appears to you as this annotator persona.

        Task:
        For each allowed facial expression label, assign an intensity score from 0 to 3.

        Allowed categories:
        {json.dumps(allowed_labels, ensure_ascii=False)}

        Score each label from 0 to 3:
        - 0 = No visible evidence of this expression.
        - 1 = Weak or uncertain evidence of this expression.
        - 2 = Clear evidence of this expression.
        - 3 = Strong and obvious evidence of this expression.

        Rules:
        - Score every allowed label.
        - Score each label independently.
        - Do not rank the labels.
        - Do not choose only the best label.
        - Multiple labels can receive the same score.
        - Use only integers: 0, 1, 2, or 3.
        - Do not output null values in scores.
        - Consider the persona when judging how the expression appears to you.
        - The scores are from your perspective as the annotator persona.
        - The persona must not invent facial evidence that is not visible.      
        - If the face clearly shows an expression, score it according to the visible evidence.
        - The visual_cues field must describe only visible facial cues.
        - Do not mention the persona in visual_cues.

        Return strict JSON only:
        {{
        "persona": "{friendliness_level}_{status_level}",
        "scores": {json.dumps(score_template, ensure_ascii=False, indent=4)},
        "visual_cues": "Brief explanation based only on visible facial cues."
        }}
        """

    return prompt