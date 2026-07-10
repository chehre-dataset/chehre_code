"""
Likert-style prompt (no personas) for rating *all* allowed labels 0-3.

Label order is shuffled per call (seeded by label_order_seed + optional video_key)
so the model is not biased by a fixed list or JSON key ordering.
"""

from __future__ import annotations

import hashlib
import json
import random


def _derive_label_order_seed(label_order_seed: int | None, video_key: str | None) -> int | None:
    if label_order_seed is None:
        return None
    seed = int(label_order_seed)
    if not video_key:
        return seed
    digest = hashlib.sha256(f"{seed}:{video_key}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def format_expression_likert_prompt(
    allowed_json: str,
    *,
    label_order_seed: int | None,
    video_key: str | None = None,
) -> str:
    """
    allowed_json: JSON array string of allowed labels (no "None" expected).
    label_order_seed: seed for shuffling label order in the prompt (per inference).
    video_key: optional video identifier mixed into the shuffle seed so order
        varies across videos, not only across repeats.
    """
    allowed_labels = json.loads(allowed_json)
    if not isinstance(allowed_labels, list) or not all(isinstance(x, str) for x in allowed_labels):
        raise ValueError("allowed_json must be a JSON array of strings")

    order_seed = _derive_label_order_seed(label_order_seed, video_key)
    shuffled_labels = allowed_labels.copy()
    if order_seed is not None:
        random.seed(order_seed)
        random.shuffle(shuffled_labels)

    shuffled_json = json.dumps(shuffled_labels, ensure_ascii=False)

    # IMPORTANT: do not provide an all-zero (or any fixed) numeric template here.
    # VLMs often anchor on provided numeric examples. We provide null placeholders
    # and explicitly require the model to replace them with integers 0-3.
    score_template = {label: None for label in shuffled_labels}

    return f"""
You are an annotator analyzing a short face video.

Task:
For each allowed facial expression label, assign an intensity score from 0 to 3.

Allowed categories (use these exact labels only):
{shuffled_json}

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
- Do not add, remove, rename, or replace labels.
- Multiple labels can receive the same score.
- Use only integers: 0, 1, 2, or 3.
- Do not output null values in scores.
- Base the scores only on visible facial appearance and facial motion.
- Do not infer identity, personality, situation, age, gender, attractiveness.
- The visual_cues field must describe only visible facial cues.
- Do not invent facial evidence that is not visible.
- If the face clearly shows an expression, score it according to the visible evidence.
- Spell the labels correctly.

Required JSON format:
{{
  "scores": {json.dumps(score_template, ensure_ascii=False, indent=4)},
  "visual_cues": "Brief explanation based only on visible facial cues."
}}
""".strip()
