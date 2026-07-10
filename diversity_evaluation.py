#!/usr/bin/env python3


from __future__ import annotations

import argparse
import ast
import itertools
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from task1_metrics import compute_task1_from_means


# -----------------------------
# Basic helpers
# -----------------------------

def is_missing(x: Any) -> bool:
    if x is None:
        return True
    try:
        if pd.isna(x):
            return True
    except Exception:
        pass
    if isinstance(x, str) and x.strip() == "":
        return True
    return False


def normalize_video_name(name: Any) -> str:
    """Join key: strip whitespace, remove trailing .mp4."""
    if is_missing(name):
        return ""
    s = str(name).strip()
    if s.endswith(".mp4"):
        s = s[:-4]
    return s


def parse_json_dict_cell(x: Any) -> tuple[dict[str, Any] | None, str | None]:
    """
    Parse a CSV cell containing a JSON dict.

    Returns:
        (dict_or_none, error_or_none)
    """
    if is_missing(x):
        return None, "empty_or_nan"

    if isinstance(x, dict):
        return x, None

    s = str(x).strip()
    if not s:
        return None, "empty_string"

    try:
        obj = json.loads(s)
    except Exception:
        try:
            obj = ast.literal_eval(s)
        except Exception as e:
            return None, f"json_parse_error: {type(e).__name__}"

    if not isinstance(obj, dict):
        return None, "parsed_value_not_dict"

    # Support either {"Label": score, ...} or {"scores": {"Label": score, ...}}
    if "scores" in obj and isinstance(obj.get("scores"), dict):
        obj = obj["scores"]

    return obj, None


MODEL_SCORE_KEY_RENAMES: list[tuple[str, str]] = [
    ("Nnervous", "Nervous"),
    ("Nnauseous", "Nauseous"),
    ("NNauseous", "Nauseous"),
    ("N nauseous", "Nauseous"),
    ("nervous", "Nervous"),
    ("nauseous", "Nauseous"),
    ("Worrried", "Worried"),
    ("Wororried", "Worried"),
    ("Blow a kiss", "Blowing a kiss"),
    ("Bllow a kiss", "Blowing a kiss"),
    ("Unown", "Unsure"),
    ("Unwilling", "Unsure"),
    ("Sarcastist", "Sarcastic"),
    ("Sarcastst", "Sarcastic"),
    ("Terrered", "Terrified"),
    ("Terrored", "Terrified"),
    ("Skeptical", "Questioning"),
]


def is_model_inference_error_dict(d: dict[str, Any]) -> bool:
    """True when the cell is an API/inference error blob, not emotion scores."""
    if not isinstance(d, dict):
        return False
    if d.get("_status") == "error":
        return True
    if "_error" in d and "scores" not in d:
        return True
    return False


def coerce_model_rating_value(v: Any) -> int:
    """
    Map model score cell values to int 0-3: empty / NaN -> 0, numeric strings OK,
    4 and above -> 3, negatives -> 0. Booleans map to 0/1 then clamp.
    """
    if v is None:
        return 0
    try:
        if pd.isna(v):
            return 0
    except Exception:
        pass
    if isinstance(v, bool):
        return max(0, min(3, int(v)))
    if isinstance(v, str):
        t = v.strip()
        if t == "":
            return 0
        try:
            x = float(t)
        except ValueError:
            return 0
        if math.isnan(x) or math.isinf(x):
            return 0
        xi = int(round(x))
        return max(0, min(3, xi))
    if isinstance(v, (int, float)):
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return 0
        xi = int(round(float(v)))
        return max(0, min(3, xi))
    return 0


def apply_sure_typo_renames(d: dict[str, Any], labels: list[str]) -> dict[str, Any]:
    """Rename only keys in ``MODEL_SCORE_KEY_RENAMES`` when the target is in ``labels``."""
    allow = set(labels)
    out: dict[str, Any] = dict(d)
    for wrong, right in MODEL_SCORE_KEY_RENAMES:
        if wrong not in out or right not in allow or wrong in allow:
            continue
        if right not in out:
            out[right] = out.pop(wrong)
        else:
            del out[wrong]
    return out


def normalize_model_scores_dict(
    d: dict[str, Any],
    labels: list[str],
    *,
    typo_fix_only: bool = False,
) -> dict[str, Any] | None:
    """
  Drop error/metadata keys and apply typo renames.

    ``typo_fix_only=False`` (default): also map ambiguous ``N``, coerce values to
    int 0-3 (empty/NaN -> 0, out-of-range -> clamped).

    ``typo_fix_only=True``: only sure typo renames; leave values unchanged.
    """
    if is_model_inference_error_dict(d):
        return None

    allow = set(labels)
    out: dict[str, Any] = dict(d)

    for meta in ("_status", "_error", "visual_cues", "Visual_cues"):
        out.pop(meta, None)

    for k in list(out.keys()):
        if isinstance(k, str) and k.strip() == "":
            del out[k]

    out = apply_sure_typo_renames(out, labels)

    if typo_fix_only:
        return out

    hn = "Nervous" in allow
    ha = "Nauseous" in allow
    if "N" in out:
        if hn and not ha and "Nervous" not in out:
            out["Nervous"] = out.pop("N")
        elif ha and not hn and "Nauseous" not in out:
            out["Nauseous"] = out.pop("N")
        elif ha and not hn and "Nauseous" in out:
            out.pop("N", None)
        elif hn and not ha and "Nervous" in out:
            out.pop("N", None)

    for k in list(out.keys()):
        out[k] = coerce_model_rating_value(out[k])

    return out


def drop_model_keys_not_in_labels(d: dict[str, Any], labels: list[str]) -> list[str]:
    """Remove keys not in human ``labels``. Returns sorted list of dropped keys."""
    allow = set(labels)
    dropped: list[str] = []
    for k in list(d.keys()):
        if k not in allow:
            dropped.append(str(k))
            del d[k]
    return sorted(dropped)


def ensure_human_label_dict(d: dict[str, Any], labels: list[str]) -> list[str]:
    """
    Ensure ``d`` has exactly ``labels`` keys: missing labels get 0, values coerced to 0-3.
    Returns sorted list of labels that were missing before fill.
    """
    imputed: list[str] = []
    for lab in labels:
        if lab not in d:
            d[lab] = 0
            imputed.append(lab)
        else:
            d[lab] = coerce_model_rating_value(d[lab])
    return sorted(imputed)


def finalize_model_scores_for_eval(
    d: dict[str, Any],
    labels: list[str],
    *,
    typo_fix_only: bool = False,
) -> tuple[dict[str, Any], list[str], list[str]]:
    """
    Drop extra keys; optionally impute missing human labels with 0 and coerce scores.

    ``typo_fix_only=True``: drop keys not in ``labels`` only (no imputation/coercion).

    Returns:
        (dict ready for ``dict_to_vector``, dropped_extra_labels, imputed_missing_labels)
    """
    work = dict(d)
    dropped = drop_model_keys_not_in_labels(work, labels)
    if typo_fix_only:
        return work, dropped, []
    imputed = ensure_human_label_dict(work, labels)
    return work, dropped, imputed


def is_valid_score_value(v: Any) -> bool:
    """Valid score is integer 0,1,2,3. Reject bool and null."""
    if v is None:
        return False
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return v in (0, 1, 2, 3)
    if isinstance(v, float):
        return float(v).is_integer() and int(v) in (0, 1, 2, 3)
    return False


def dict_to_vector(
    d: dict[str, Any],
    labels: list[str],
    *,
    strict: bool,
) -> tuple[np.ndarray | None, str | None]:
    """
    Convert label-score dict to vector using canonical labels.

    strict=True requires:
    - exactly canonical labels
    - no missing labels
    - no extra labels
    - all values are integers in {0,1,2,3}
    """
    if not isinstance(d, dict):
        return None, "not_dict"

    got_keys = set(str(k) for k in d.keys())
    expected_keys = set(labels)

    missing = sorted(expected_keys - got_keys)
    extra = sorted(got_keys - expected_keys)

    if strict and missing:
        return None, f"missing_labels={missing[:5]}"
    if strict and extra:
        return None, f"extra_labels={extra[:5]}"

    vals: list[float] = []
    for lab in labels:
        if lab not in d:
            return None, f"missing_label={lab}"
        v = d[lab]
        if not is_valid_score_value(v):
            return None, f"invalid_score_for_{lab}={v!r}"
        vals.append(float(int(v)))

    return np.asarray(vals, dtype=float), None


def mean_pairwise_l2_over_sqrt_d(vectors: np.ndarray) -> float:
    """
    Mean pairwise L2 distance normalized by sqrt(D).

    vectors shape: K x D
    """
    if vectors is None:
        return float("nan")
    if len(vectors) < 2:
        return float("nan")

    vectors = np.asarray(vectors, dtype=float)
    k, d = vectors.shape
    if d <= 0:
        return float("nan")

    vals = []
    denom = math.sqrt(d)
    for i, j in itertools.combinations(range(k), 2):
        vals.append(float(np.linalg.norm(vectors[i] - vectors[j]) / denom))

    if not vals:
        return float("nan")
    return float(np.mean(vals))


def kl_human_model(
    human_mean: np.ndarray,
    model_mean: np.ndarray,
    *,
    epsilon: float = 1e-3,
) -> float:
    """
    Directional KL: D_KL(P_H || P_M).

    Human distribution is treated as reference.
    """
    h = np.asarray(human_mean, dtype=float)
    m = np.asarray(model_mean, dtype=float)

    h = h + epsilon
    m = m + epsilon

    p_h = h / h.sum()
    p_m = m / m.sum()

    return float(np.sum(p_h * np.log(p_h / p_m)))


def jsd_human_model(
    human_mean: np.ndarray,
    model_mean: np.ndarray,
    *,
    epsilon: float = 1e-6,
) -> float:
    """Symmetric Jensen–Shannon divergence between smoothed human and model means."""
    h = np.asarray(human_mean, dtype=float) + epsilon
    m = np.asarray(model_mean, dtype=float) + epsilon
    p_h = h / h.sum()
    p_m = m / m.sum()
    mix = 0.5 * (p_h + p_m)
    return float(
        0.5 * np.sum(p_h * np.log(p_h / mix))
        + 0.5 * np.sum(p_m * np.log(p_m / mix))
    )




def jsd_from_prob_vectors(p: np.ndarray, q: np.ndarray) -> float:
    """
    Jensen-Shannon divergence between two probability vectors.

    Uses natural logs. Zero-probability terms contribute 0, so no smoothing is
    required when p/q are valid empirical distributions.
    """
    p = np.asarray(p, dtype=float).reshape(-1)
    q = np.asarray(q, dtype=float).reshape(-1)
    if p.size == 0 or q.size == 0 or p.size != q.size:
        return float("nan")

    p_sum = float(p.sum())
    q_sum = float(q.sum())
    if p_sum <= 0 or q_sum <= 0:
        return float("nan")

    p = p / p_sum
    q = q / q_sum
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        if not np.any(mask):
            return 0.0
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))

    return float(0.5 * _kl(p, m) + 0.5 * _kl(q, m))


def score_histogram(scores: np.ndarray, *, n_scores: int = 4) -> np.ndarray:
    """
    Empirical distribution over integer Likert scores {0, 1, 2, 3}.

    Scores are rounded and clipped defensively. Human/model vectors should
    already be valid integers, but this keeps the metric robust.
    """
    arr = np.asarray(scores, dtype=float).reshape(-1)
    if arr.size == 0:
        return np.full(n_scores, float("nan"))
    idx = np.rint(arr).astype(int)
    idx = np.clip(idx, 0, n_scores - 1)
    counts = np.bincount(idx, minlength=n_scores).astype(float)
    total = counts.sum()
    if total <= 0:
        return np.full(n_scores, float("nan"))
    return counts / total


def rating_distribution_jsd(
    human_vectors: np.ndarray,
    model_vectors: np.ndarray,
    *,
    n_scores: int = 4,
) -> float:
    """
    Rating-JSD for one video.

    For each candidate label j, build two empirical distributions over scores
    {0,1,2,3}: one from individual human annotators and one from model samples.
    Then compute JSD for that label and average across labels.
    """
    h = np.asarray(human_vectors, dtype=float)
    m = np.asarray(model_vectors, dtype=float)
    if h.ndim != 2 or m.ndim != 2:
        return float("nan")
    if h.shape[0] == 0 or m.shape[0] == 0 or h.shape[1] == 0 or h.shape[1] != m.shape[1]:
        return float("nan")

    d = h.shape[1]
    vals: list[float] = []
    for j in range(d):
        p_h = score_histogram(h[:, j], n_scores=n_scores)
        p_m = score_histogram(m[:, j], n_scores=n_scores)
        val = jsd_from_prob_vectors(p_h, p_m)
        if not np.isnan(val):
            vals.append(val)

    if not vals:
        return float("nan")
    return float(np.mean(vals))


def human_coverage_at_threshold(
    human_vectors: np.ndarray,
    model_vectors: np.ndarray,
    *,
    threshold: float = 0.15,
) -> float:
    """
    Fraction of human annotator rating vectors covered by model samples.

    A human vector is covered if at least one model sample is within normalized
    L1 distance <= threshold:

        ||x_human - y_model||_1 / (3 * D)

    where D is the number of candidate labels and 3 is the maximum Likert score.
    """
    h = np.asarray(human_vectors, dtype=float)
    m = np.asarray(model_vectors, dtype=float)
    if h.ndim != 2 or m.ndim != 2:
        return float("nan")
    if h.shape[0] == 0 or m.shape[0] == 0 or h.shape[1] == 0 or h.shape[1] != m.shape[1]:
        return float("nan")

    d = h.shape[1]
    denom = 3.0 * d
    if denom <= 0:
        return float("nan")

    # Pairwise normalized L1 distances: human_count x model_count.
    distances = np.sum(np.abs(h[:, None, :] - m[None, :, :]), axis=2) / denom
    min_distances = np.min(distances, axis=1)
    return float(np.mean(min_distances <= threshold))


def entropy_from_counts(counts: dict[str, int]) -> float:
    total = sum(counts.values())
    if total <= 0:
        return float("nan")

    h = 0.0
    for c in counts.values():
        if c <= 0:
            continue
        p = c / total
        h -= p * math.log(p)
    return float(h)


def rank_value_or_none(x: Any, allowed: set[str]) -> str:
    """
    Missing rank means None.
    Unknown rank labels are also treated as None.
    """
    if is_missing(x):
        return "None"
    s = str(x).strip()
    if not s:
        return "None"
    if s in allowed:
        return s
    if s.lower() == "none":
        return "None"
    return "None"


def vector_json(labels: list[str], vec: np.ndarray | None) -> str:
    if vec is None:
        return ""
    if isinstance(vec, float) and math.isnan(vec):
        return ""
    out = {lab: float(v) for lab, v in zip(labels, vec)}
    return json.dumps(out, ensure_ascii=False)


def safe_mean(xs: list[float]) -> float:
    arr = np.asarray([x for x in xs if x is not None and not np.isnan(x)], dtype=float)
    if len(arr) == 0:
        return float("nan")
    return float(np.mean(arr))


def top_k_label_names(
    scores: np.ndarray,
    labels: list[str],
    k: int,
) -> list[str]:
    """Top-k labels by mean score (desc); ties broken alphabetically by label name."""
    if k <= 0:
        return []
    h = np.asarray(scores, dtype=float).reshape(-1)
    if len(h) != len(labels):
        return []
    ranked = sorted(
        ((labels[i], float(h[i])) for i in range(len(labels))),
        key=lambda x: (-x[1], x[0]),
    )
    return [lab for lab, _ in ranked[:k]]


def recall_at_k(
    human_mean: np.ndarray,
    model_mean: np.ndarray,
    labels: list[str],
    *,
    k: int = 2,
) -> float:
    """
    Recall@k: fraction of human top-k labels (by mean score) that appear in model top-k.

    Both sides use the same label ordering; human ground truth is ``human_mean``,
    model prediction is ``model_mean`` (mean over annotators / persona-run outputs).
    """
    if k <= 0:
        return float("nan")
    h_top = set(top_k_label_names(human_mean, labels, k))
    m_top = set(top_k_label_names(model_mean, labels, k))
    return len(h_top & m_top) / float(k)


def mean_score_mae(human_mean: np.ndarray, model_mean: np.ndarray) -> float:
    """
    Per-video mean absolute error between mean human and mean model 0-3 vectors:

    (1/D) * sum_j |μ_H(j) - μ_M(j)|
    """
    h = np.asarray(human_mean, dtype=float).reshape(-1)
    m = np.asarray(model_mean, dtype=float).reshape(-1)
    if len(h) == 0 or len(h) != len(m):
        return float("nan")
    d = len(h)
    return float(np.sum(np.abs(h - m)) / d)


def collapse_identical_output_vectors(vectors: list[np.ndarray]) -> list[np.ndarray]:
    """
  If every output vector is identical (e.g. FD=1 answer pasted across 25 personas),
  treat as a single model run for spread / zero / coverage metrics.
    """
    if len(vectors) <= 1:
        return vectors
    first = np.asarray(vectors[0], dtype=float).reshape(-1)
    if all(np.array_equal(np.asarray(v, dtype=float).reshape(-1), first) for v in vectors[1:]):
        return [vectors[0]]
    return vectors


def count_all_zero_vectors(vectors: list[np.ndarray]) -> int:
    """How many model output vectors are exactly all zeros (length D each)."""
    n = 0
    for v in vectors:
        a = np.asarray(v, dtype=float).reshape(-1)
        if a.size > 0 and np.all(a == 0.0):
            n += 1
    return n


def count_zero_labels(
    vectors: list[np.ndarray],
    *,
    zero_threshold: float = 0.5,
) -> tuple[int, int]:
    """
    Count entries with score < ``zero_threshold`` across all vectors.

    Returns:
        (n_low_labels, n_label_slots)
    """
    n_zeros = 0
    n_slots = 0
    for v in vectors:
        a = np.asarray(v, dtype=float).reshape(-1)
        n_slots += int(a.size)
        n_zeros += int(np.sum(a < zero_threshold))
    return n_zeros, n_slots


def human_zero_label_aggregate(
    human: dict[str, dict[str, Any]],
    *,
    video_keys: frozenset[str] | set[str] | None = None,
    zero_threshold: float = 0.5,
    use_mean_vector: bool = False,
) -> tuple[int, int, float]:
    """
    Empirical share of human label scores below ``zero_threshold``.

    ``use_mean_vector=False`` (default): every annotator × label cell from ``human_vectors``
    (values in {0,1,2,3}; with threshold 0.5 this matches score==0).

    ``use_mean_vector=True``: per-video mean human vector ``human_mean`` (can be fractional,
    e.g. 0.2); counts video × label slots with mean < threshold.

    If ``video_keys`` is given, only videos in both ``human`` and that set are counted.

    Returns:
        (n_low_scores, n_score_slots, low_rate)
    """
    n_zero = 0
    n_slots = 0
    if video_keys is None:
        keys_to_visit = list(human.keys())
    else:
        keys_to_visit = [k for k in video_keys if k in human]

    for key in keys_to_visit:
        if use_mean_vector:
            arr = np.asarray(human[key]["human_mean"], dtype=float).reshape(-1)
        else:
            arr = np.asarray(human[key]["human_vectors"], dtype=float)
        if arr.size == 0:
            continue
        n_slots += int(arr.size)
        n_zero += int(np.sum(arr < zero_threshold))

    rate = n_zero / n_slots if n_slots > 0 else float("nan")
    return n_zero, n_slots, rate


def find_pid_indices(columns: list[str]) -> list[int]:
    ids = set()
    for col in columns:
        m = re.match(r"pid_(\d+)_ratings$", col)
        if m:
            ids.add(int(m.group(1)))
    return sorted(ids)


def parse_human_csv(human_csv: str) -> dict[str, dict[str, Any]]:
    df = pd.read_csv(human_csv)
    pid_ids = find_pid_indices(list(df.columns))

    human: dict[str, dict[str, Any]] = {}

    for _, row in df.iterrows():
        video_name = row.get("video_name", "")
        key = normalize_video_name(video_name)
        if not key:
            continue

        emoji_code = row.get("emoji_code", "")

        # First pass: find canonical labels from first valid pid_*_ratings dict.
        canonical_labels: list[str] | None = None
        parsed_by_pid: dict[int, dict[str, Any]] = {}

        for pid in pid_ids:
            ratings_col = f"pid_{pid}_ratings"
            if ratings_col not in row:
                continue

            d, err = parse_json_dict_cell(row.get(ratings_col))
            if d is None:
                continue

            labels = [str(k) for k in d.keys()]
            if not labels:
                continue

            if canonical_labels is None:
                canonical_labels = labels

            parsed_by_pid[pid] = d

        if not canonical_labels:
            continue

        labels = canonical_labels

        vectors = []
        valid_pids = []

        for pid, d in parsed_by_pid.items():
            vec, err = dict_to_vector(d, labels, strict=False)
            if vec is None:
                continue
            vectors.append(vec)
            valid_pids.append(pid)

        if not vectors:
            continue

        human_vectors = np.vstack(vectors)
        human_mean = human_vectors.mean(axis=0)
        human_spread = mean_pairwise_l2_over_sqrt_d(human_vectors)

        # Rank entropy ambiguity S
        allowed_rank_labels = set(labels)
        allowed_with_none = list(labels) + ["None"]
        m_labels = len(allowed_with_none)

        rank1_counts = {lab: 0 for lab in allowed_with_none}
        rank2_counts = {lab: 0 for lab in allowed_with_none}

        for pid in valid_pids:
            r1_col = f"pid_{pid}_rank1"
            r2_col = f"pid_{pid}_rank2"

            r1 = rank_value_or_none(row.get(r1_col, ""), allowed_rank_labels)
            r2 = rank_value_or_none(row.get(r2_col, ""), allowed_rank_labels)

            rank1_counts[r1] += 1
            rank2_counts[r2] += 1

        h1 = entropy_from_counts(rank1_counts)
        h2 = entropy_from_counts(rank2_counts)

        denom = math.log(m_labels) if m_labels > 1 else float("nan")
        h1_norm = h1 / denom if denom and not np.isnan(denom) else float("nan")
        h2_norm = h2 / denom if denom and not np.isnan(denom) else float("nan")

        ambiguity_s = 0.75 * h1_norm + 0.25 * h2_norm

        n_ann = int(len(valid_pids))
        none_rate = (
            (rank1_counts.get("None", 0) + rank2_counts.get("None", 0)) / (2.0 * n_ann)
            if n_ann > 0
            else 0.0
        )

        participant_by_pid = {
            int(pid): np.asarray(vec, dtype=float).reshape(-1)
            for pid, vec in zip(valid_pids, vectors)
        }

        human[key] = {
            "video_key": key,
            "video_name": str(video_name),
            "emoji_code": emoji_code,
            "labels": labels,
            "D": len(labels),
            "n_human_annotators": n_ann,
            "valid_pids": [int(p) for p in valid_pids],
            "participant_by_pid": participant_by_pid,
            "human_vectors": human_vectors,
            "human_mean": human_mean,
            "human_spread": human_spread,
            "ambiguity_S": float(ambiguity_s),
            "none_rate": float(none_rate),
            "rank1_counts": rank1_counts,
            "rank2_counts": rank2_counts,
        }

    return human


# -----------------------------
# Model processing
# -----------------------------

# Exclude join helper from persona outputs (otherwise parsed as JSON ratings).
PERSONA_META_COLS = {"video_name", "emoji_code", "_video_key"}
STOCHASTIC_META_COLS = {"video_name", "emoji_code", "_video_key"}


def get_model_output_columns(df: pd.DataFrame, method: str) -> list[str]:
    cols = list(df.columns)

    if method == "stochastic":
        run_cols = []
        for c in cols:
            m = re.match(r"run(\d+)$", str(c))
            if m:
                run_cols.append((int(m.group(1)), c))
        run_cols.sort()
        return [c for _, c in run_cols]

    if method == "persona":
        return [
            c for c in cols
            if c not in PERSONA_META_COLS
        ]

    raise ValueError(f"Unknown method: {method}")


def load_model_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "video_name" not in df.columns:
        raise ValueError(f"{path} must contain video_name column")
    df["_video_key"] = df["video_name"].apply(normalize_video_name)
    return df


def build_model_index(df: pd.DataFrame) -> dict[str, pd.Series]:
    out = {}
    for _, row in df.iterrows():
        key = row.get("_video_key", "")
        if not key:
            continue
        # Keep first duplicate deterministically.
        if key not in out:
            out[key] = row
    return out


def evaluate_one_model_method(
    *,
    human: dict[str, dict[str, Any]],
    model_csv: str,
    model_name: str,
    method: str,
    epsilon: float,
    zero_threshold: float = 0.5,
    coverage_threshold: float = 0.15,
    typo_fix_only: bool = False,
    collapse_identical_outputs: bool = True,
    debug: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """
    Returns:
        per_video_rows, validity_rows, summary_row

    ``typo_fix_only``: do not impute empty/missing labels as 0 or coerce scores;
    only apply sure key typos from ``MODEL_SCORE_KEY_RENAMES``.
    """
    df = load_model_csv(model_csv)
    model_index = build_model_index(df)
    output_cols = get_model_output_columns(df, method)

    per_video_rows: list[dict[str, Any]] = []
    validity_rows: list[dict[str, Any]] = []

    total_valid_outputs = 0
    total_expected_outputs = 0
    total_zero_labels = 0
    total_label_slots = 0

    n_matched = 0

    for key, hrec in human.items():
        if key not in model_index:
            continue

        n_matched += 1
        row = model_index[key]

        labels = hrec["labels"]
        D = hrec["D"]

        model_vectors = []
        n_total = len(output_cols)
        n_valid = 0

        for col in output_cols:
            raw = row.get(col, "")

            d, parse_err = parse_json_dict_cell(raw)
            if d is None:
                if not typo_fix_only and parse_err in ("empty_or_nan", "empty_string"):
                    d = {lab: 0 for lab in labels}
                else:
                    validity_rows.append({
                        "model": model_name,
                        "method": method,
                        "video_name": hrec["video_name"],
                        "emoji_code": hrec.get("emoji_code", ""),
                        "column_name": col,
                        "reason": parse_err or "parse_error",
                        "expected_label_set": json.dumps(labels, ensure_ascii=False),
                        "model_label_keys": "[]",
                        "dropped_extra_labels": "[]",
                        "imputed_zero_labels": "[]",
                        "raw_value": "" if is_missing(raw) else str(raw)[:1000],
                    })
                    if debug:
                        print(f"[INVALID] {model_name}/{method} {key} {col}: {parse_err}")
                    continue

            d_norm = normalize_model_scores_dict(d, labels, typo_fix_only=typo_fix_only)
            if d_norm is None:
                validity_rows.append({
                    "model": model_name,
                    "method": method,
                    "video_name": hrec["video_name"],
                    "emoji_code": hrec.get("emoji_code", ""),
                    "column_name": col,
                    "reason": "inference_error",
                    "expected_label_set": json.dumps(labels, ensure_ascii=False),
                    "model_label_keys": "[]",
                    "dropped_extra_labels": "[]",
                    "imputed_zero_labels": "[]",
                    "raw_value": "" if is_missing(raw) else str(raw)[:1000],
                })
                if debug:
                    print(f"[INVALID] {model_name}/{method} {key} {col}: inference_error")
                continue

            keys_after_typo = sorted(d_norm.keys())
            d_final, dropped_extras, imputed_missing = finalize_model_scores_for_eval(
                d_norm, labels, typo_fix_only=typo_fix_only
            )

            vec, val_err = dict_to_vector(d_final, labels, strict=True)
            if vec is None:
                validity_rows.append({
                    "model": model_name,
                    "method": method,
                    "video_name": hrec["video_name"],
                    "emoji_code": hrec.get("emoji_code", ""),
                    "column_name": col,
                    "reason": val_err or "validation_error",
                    "expected_label_set": json.dumps(labels, ensure_ascii=False),
                    "model_label_keys": json.dumps(keys_after_typo, ensure_ascii=False),
                    "dropped_extra_labels": json.dumps(dropped_extras, ensure_ascii=False),
                    "imputed_zero_labels": json.dumps(imputed_missing, ensure_ascii=False),
                    "raw_value": "" if is_missing(raw) else str(raw)[:1000],
                })
                if debug:
                    print(f"[INVALID] {model_name}/{method} {key} {col}: {val_err}")
                continue

            model_vectors.append(vec)
            n_valid += 1

        n_raw_valid = n_valid
        if collapse_identical_outputs and n_valid > 0:
            model_vectors = collapse_identical_output_vectors(model_vectors)
            n_valid = len(model_vectors)

        if collapse_identical_outputs:
            total_expected_outputs += 1
            if n_valid >= 1:
                total_valid_outputs += 1
        else:
            total_expected_outputs += n_total
            total_valid_outputs += n_raw_valid

        model_mean = None
        model_spread = float("nan")
        rating_jsd = float("nan")
        human_coverage = float("nan")
        model_arr = None

        if n_valid >= 1:
            model_arr = np.vstack(model_vectors)
            model_mean = model_arr.mean(axis=0)

            # Main distributional metric: uses individual human/model vectors, not only means.
            rating_jsd = rating_distribution_jsd(
                hrec["human_vectors"],
                model_arr,
            )
            human_coverage = human_coverage_at_threshold(
                hrec["human_vectors"],
                model_arr,
                threshold=coverage_threshold,
            )

            # Legacy mean-vector KL/JSD are intentionally not reported in the main table.
            # They only compare normalized mean rating mass across labels, not individual
            # 0-3 rating distributions. Keep these here as reference if you want to
            # re-enable them later.
            # kl = kl_human_model(hrec["human_mean"], model_mean, epsilon=epsilon)
            # jsd = jsd_human_model(hrec["human_mean"], model_mean, epsilon=epsilon)

        if n_valid >= 2 and model_arr is not None:
            model_spread = mean_pairwise_l2_over_sqrt_d(model_arr)

        if collapse_identical_outputs:
            valid_rate_video = 1.0 if n_valid >= 1 else 0.0
        else:
            valid_rate_video = n_raw_valid / n_total if n_total > 0 else float("nan")

        n_model_outputs_all_zero = count_all_zero_vectors(model_vectors)
        n_zero_labels, n_label_slots = count_zero_labels(
            model_vectors, zero_threshold=zero_threshold
        )
        total_zero_labels += n_zero_labels
        total_label_slots += n_label_slots
        zero_label_rate_video = (
            n_zero_labels / n_label_slots if n_label_slots > 0 else float("nan")
        )
        mean_score_mae_val = float("nan")
        recall_at_2_val = float("nan")
        human_top2: list[str] = []
        model_top2: list[str] = []
        model_mean_all_zero = False
        if n_valid >= 1 and model_mean is not None:
            mean_score_mae_val = mean_score_mae(hrec["human_mean"], model_mean)
            recall_at_2_val = recall_at_k(
                hrec["human_mean"], model_mean, labels, k=2
            )
            human_top2 = top_k_label_names(hrec["human_mean"], labels, 2)
            model_top2 = top_k_label_names(model_mean, labels, 2)
            model_mean_all_zero = bool(np.all(np.asarray(model_mean, dtype=float).reshape(-1) == 0.0))

        task1 = compute_task1_from_means(
            labels,
            hrec["human_mean"],
            model_mean if n_valid >= 1 else None,
            none_rate=float(hrec.get("none_rate", 0.0) or 0.0),
            none_score=0.0,
        )

        per_video_rows.append({
            "model": model_name,
            "method": method,
            "video_name": hrec["video_name"],
            "video_key": key,
            "emoji_code": hrec["emoji_code"],
            "ambiguity_S": hrec["ambiguity_S"],
            "D": D,
            "n_human_annotators": hrec["n_human_annotators"],
            "n_model_valid_outputs": n_valid,
            "n_model_raw_valid_outputs": n_raw_valid,
            "n_model_total_outputs": n_total,
            "valid_output_rate_video": valid_rate_video,
            "collapsed_identical_outputs": bool(
                collapse_identical_outputs and n_raw_valid > 1 and n_valid == 1
            ),
            "human_spread": hrec["human_spread"],
            "model_spread": model_spread,
            "rating_jsd": rating_jsd,
            "human_coverage": human_coverage,
            "human_coverage_threshold": coverage_threshold,
            # Legacy mean-vector KL/JSD are not emitted to avoid mixing metrics.
            # "kl_human_model": kl,
            # "jsd_human_model": jsd,
            "mean_score_mae": mean_score_mae_val,
            "recall_at_2": recall_at_2_val,
            "human_top2_labels": "|".join(human_top2),
            "model_top2_labels": "|".join(model_top2),
            "top1": task1["top1"],
            "task1_recall_at_2": task1["task1_recall_at_2"],
            "task1_ndcg_at_2_human_ratings": task1["task1_ndcg_at_2_human_ratings"],
            "task1_ndcg_at_2_210": task1["task1_ndcg_at_2_210"],
            "false_none": task1["false_none"],
            "human_top1": task1["human_top1"],
            "model_top1": task1["model_top1"],
            "none_rate": task1.get("none_rate", hrec.get("none_rate", 0.0)),
            "n_model_outputs_all_zero": n_model_outputs_all_zero,
            "n_zero_labels": n_zero_labels,
            "n_label_slots": n_label_slots,
            "zero_label_rate_video": zero_label_rate_video,
            "model_mean_all_zero": model_mean_all_zero,
            "human_mean_vector_json": vector_json(labels, hrec["human_mean"]),
            "model_mean_vector_json": vector_json(labels, model_mean),
        })

    summary = summarize_model_method(
        human=human,
        per_video_rows=per_video_rows,
        model_name=model_name,
        method=method,
        total_valid_outputs=total_valid_outputs,
        total_expected_outputs=total_expected_outputs,
        total_zero_labels=total_zero_labels,
        total_label_slots=total_label_slots,
        n_matched=n_matched,
        coverage_threshold=coverage_threshold,
    )

    return per_video_rows, validity_rows, summary


def summarize_model_method(
    *,
    human: dict[str, dict[str, Any]],
    per_video_rows: list[dict[str, Any]],
    model_name: str,
    method: str,
    total_valid_outputs: int,
    total_expected_outputs: int,
    total_zero_labels: int,
    total_label_slots: int,
    n_matched: int,
    coverage_threshold: float,
) -> dict[str, Any]:

    valid_mean_rows = [
        r for r in per_video_rows
        if r["n_model_valid_outputs"] >= 1
    ]

    valid_distribution_rows = [
        r for r in per_video_rows
        if r["n_model_valid_outputs"] >= 1
        and r.get("rating_jsd") is not None
        and not np.isnan(r["rating_jsd"])
        and r.get("human_coverage") is not None
        and not np.isnan(r["human_coverage"])
    ]

    valid_spread_rows = [
        r for r in per_video_rows
        if r["n_model_valid_outputs"] >= 2
        and r["model_spread"] is not None
        and not np.isnan(r["model_spread"])
        and r["human_spread"] is not None
        and not np.isnan(r["human_spread"])
    ]

    mean_rating_jsd = safe_mean([float(r["rating_jsd"]) for r in valid_distribution_rows])
    mean_human_coverage = safe_mean([float(r["human_coverage"]) for r in valid_distribution_rows])

    # Legacy mean-vector KL/JSD are intentionally not summarized.
    # mean_kl = safe_mean([r["kl_human_model"] for r in valid_mean_rows])
    # mean_jsd = safe_mean([r["jsd_human_model"] for r in valid_mean_rows])

    mean_human_spread = safe_mean([r["human_spread"] for r in valid_spread_rows])
    mean_model_spread = safe_mean([r["model_spread"] for r in valid_spread_rows])

    spread_ratio = (
        mean_model_spread / mean_human_spread
        if mean_human_spread is not None
        and not np.isnan(mean_human_spread)
        and mean_human_spread > 0
        else float("nan")
    )

    valid_output_rate = (
        total_valid_outputs / total_expected_outputs
        if total_expected_outputs > 0
        else float("nan")
    )

    mae_video_rows = [
        r for r in per_video_rows
        if r["n_model_valid_outputs"] >= 1
        and r.get("mean_score_mae") is not None
        and not np.isnan(r["mean_score_mae"])
    ]
    mean_score_mae_avg = safe_mean([float(r["mean_score_mae"]) for r in mae_video_rows])

    recall_rows = [
        r for r in per_video_rows
        if r.get("recall_at_2") is not None and not np.isnan(r["recall_at_2"])
    ]
    mean_recall_at_2 = safe_mean([float(r["recall_at_2"]) for r in recall_rows])

    task1_rows = [
        r for r in per_video_rows
        if r.get("top1") is not None and not (
            isinstance(r["top1"], float) and np.isnan(r["top1"])
        )
    ]
    mean_top1 = safe_mean([float(r["top1"]) for r in task1_rows])
    mean_task1_recall_at_2 = safe_mean(
        [float(r["task1_recall_at_2"]) for r in task1_rows]
    )
    mean_task1_ndcg_human = safe_mean(
        [float(r["task1_ndcg_at_2_human_ratings"]) for r in task1_rows]
    )
    mean_task1_ndcg_210 = safe_mean(
        [float(r["task1_ndcg_at_2_210"]) for r in task1_rows]
    )
    mean_false_none_rate = safe_mean([float(r["false_none"]) for r in task1_rows])

    n_model_outputs_all_zero_total = int(
        sum(int(r.get("n_model_outputs_all_zero", 0) or 0) for r in per_video_rows)
    )
    n_videos_model_mean_all_zero = int(
        sum(1 for r in per_video_rows if r.get("model_mean_all_zero"))
    )
    all_zero_output_rate = (
        n_model_outputs_all_zero_total / total_valid_outputs
        if total_valid_outputs > 0
        else float("nan")
    )

    zero_label_rate = (
        total_zero_labels / total_label_slots
        if total_label_slots > 0
        else float("nan")
    )

    return {
        "model": model_name,
        "method": method,
        "n_human_videos": len(human),
        "n_matched_videos": n_matched,
        "n_videos_with_valid_mean": len(valid_mean_rows),
        "n_videos_with_valid_spread": len(valid_spread_rows),
        "valid_output_rate": valid_output_rate,
        "mean_rating_jsd": mean_rating_jsd,
        "mean_human_coverage": mean_human_coverage,
        "human_coverage_threshold": coverage_threshold,
        "n_videos_with_distribution_metrics": len(valid_distribution_rows),
        # Legacy mean-vector KL/JSD are not emitted in the main summary.
        # "mean_kl_human_model": mean_kl,
        # "mean_jsd_human_model": mean_jsd,
        "mean_human_spread": mean_human_spread,
        "mean_model_spread": mean_model_spread,
        "spread_ratio": spread_ratio,
        "mean_score_mae": mean_score_mae_avg,
        "mean_recall_at_2": mean_recall_at_2,
        "n_videos_with_recall_at_2": len(recall_rows),
        "mean_top1": mean_top1,
        "mean_task1_recall_at_2": mean_task1_recall_at_2,
        "mean_task1_ndcg_at_2_human_ratings": mean_task1_ndcg_human,
        "mean_task1_ndcg_at_2_210": mean_task1_ndcg_210,
        "mean_false_none_rate": mean_false_none_rate,
        "n_videos_with_task1": len(task1_rows),
        "n_model_outputs_all_zero": n_model_outputs_all_zero_total,
        "n_videos_model_mean_all_zero": n_videos_model_mean_all_zero,
        "all_zero_output_rate": all_zero_output_rate,
        "n_zero_labels": total_zero_labels,
        "n_label_slots": total_label_slots,
        "zero_label_rate": zero_label_rate,
    }


# -----------------------------
# CLI
# -----------------------------

SUMMARY_CSV_COLUMNS = [
    "model",
    "method",
    "source_csv",
    "valid_output_rate",
    "mean_rating_jsd",
    "mean_human_coverage",
    "spread_ratio",
    "mean_score_mae",
    "mean_recall_at_2",
    "mean_top1",
    "mean_task1_ndcg_at_2_human_ratings",
    "mean_task1_ndcg_at_2_210",
]


def add_optional_file_arg(parser: argparse.ArgumentParser, name: str) -> None:
    parser.add_argument(name, default=None, help=f"Path for {name}")


def existing_file_or_none(path: str | None) -> str | None:
    if path is None:
        return None
    if str(path).strip() == "":
        return None
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")
    return path


def infer_model_method_from_stem(stem: str) -> tuple[str, str]:
    s = stem.lower()
    if "qwen" in s:
        model = "Qwen"
    elif "llava" in s:
        model = "LLaVA"
    elif "internvl" in s:
        model = "InternVL"
    else:
        model = stem.split("__", 1)[0]

    method = "stochastic" if "stochastic" in s else "persona"
    return model, method


def discover_model_jobs_from_dir(
    model_csv_dir: str | Path,
    *,
    min_videos: int = 2,
) -> list[tuple[str, str, str, str]]:
    """
    Returns list of (model_name, method, csv_path, source_csv_filename).
    """
    root = Path(model_csv_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Not a directory: {root}")

    jobs: list[tuple[str, str, str, str]] = []
    for path in sorted(root.glob("*.csv")):
        n_lines = sum(1 for _ in open(path, encoding="utf-8")) - 1
        if n_lines < min_videos:
            print(f"SKIP {path.name}: only {n_lines} data rows")
            continue
        model_name, method = infer_model_method_from_stem(path.stem)
        jobs.append((model_name, method, str(path), path.name))
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate distributional diversity benchmark."
    )

    parser.add_argument("--human_csv", default="csvs/merged_all_apr26_orig.csv")
    parser.add_argument("--out_dir", default="csvs/diversity_results")
    parser.add_argument(
        "--epsilon",
        type=float,
        default=1e-3,
        help="Legacy smoothing value; kept only for backward compatibility with old KL/JSD code.",
    )
    parser.add_argument(
        "--zero-threshold",
        type=float,
        default=0.5,
        help="Count label scores strictly below this as low/zero.",
    )
    parser.add_argument(
        "--coverage-threshold",
        type=float,
        default=0.15,
        help=(
            "Human coverage threshold for normalized L1 distance: "
            "||human-model||_1 / (3 * D). Default 0.15."
        ),
    )
    parser.add_argument(
        "--model_csv_dir",
        default=None,
        help="Evaluate every *.csv in this directory (infers model/method from filename).",
    )
    parser.add_argument(
        "--min-videos",
        type=int,
        default=2,
        help="Skip model CSVs with fewer data rows than this.",
    )
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--typo-fix-only",
        action="store_true",
        help=(
            "Strict model parsing: only apply sure label typos; do not impute "
            "missing labels as 0, coerce scores, or fill empty cells with zeros."
        ),
    )
    parser.add_argument(
        "--no-collapse-identical-outputs",
        action="store_true",
        help=(
            "Do not collapse identical persona/run vectors to one (default: collapse "
            "when all outputs for a video are identical, e.g. FD=1 pasted 25×)."
        ),
    )

    parser.add_argument("--qwen_persona_csv", default=None)
    parser.add_argument("--llava_persona_csv", default="csvs/may15/csvs/llava__intccplx_subset_FD_25_low_spread_v2_may11.csv")
    parser.add_argument("--internvl_persona_csv", default="csvs/may15/csvs/internvl__intccplx_subset_FD_25_low_spread_v2_may11.csv")

    # parser.add_argument("--qwen_stochastic_csv", default="csvs/qwen2.5__emoji_subset_300_videos_stochastic_v1.csv")
    # parser.add_argument("--llava_stochastic_csv", default="csvs/llava__emoji_subset_300_videos_stochastic_v1.csv")
    # parser.add_argument("--internvl_stochastic_csv", default="csvs/internvl__emoji_subset_300_videos_stochastic_v1.csv")
    parser.add_argument("--qwen_stochastic_csv", default=None)
    parser.add_argument("--llava_stochastic_csv", default=None)
    parser.add_argument("--internvl_stochastic_csv", default=None)

    args = parser.parse_args()

    human_csv = existing_file_or_none(args.human_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.model_csv_dir:
        model_jobs = discover_model_jobs_from_dir(
            args.model_csv_dir, min_videos=args.min_videos
        )
        model_jobs = [(m, method, path, src) for m, method, path, src in model_jobs]
    else:
        model_jobs = [
            ("Qwen", "persona", existing_file_or_none(args.qwen_persona_csv), None),
            ("LLaVA", "persona", existing_file_or_none(args.llava_persona_csv), None),
            ("InternVL", "persona", existing_file_or_none(args.internvl_persona_csv), None),
            ("Qwen", "stochastic", existing_file_or_none(args.qwen_stochastic_csv), None),
            ("LLaVA", "stochastic", existing_file_or_none(args.llava_stochastic_csv), None),
            ("InternVL", "stochastic", existing_file_or_none(args.internvl_stochastic_csv), None),
        ]
        model_jobs = [
            (m, method, path, Path(path).name if path else None)
            for m, method, path, _ in model_jobs
            if path is not None
        ]

    if not model_jobs:
        raise SystemExit("No model CSVs provided.")

    print(f"Loading human CSV: {human_csv}")
    human = parse_human_csv(human_csv)
    print(f"Loaded {len(human)} human videos with valid ratings.")
    if args.typo_fix_only:
        print("Model parse mode: typo-fix-only (no imputation / score coercion)")

    all_per_video: list[dict[str, Any]] = []
    all_validity: list[dict[str, Any]] = []
    all_summary: list[dict[str, Any]] = []

    for model_name, method, path, source_csv in model_jobs:
        label = source_csv or path
        print(f"\nEvaluating {model_name} / {method}: {label}")

        per_video, validity, summary = evaluate_one_model_method(
            human=human,
            model_csv=path,
            model_name=model_name,
            method=method,
            epsilon=args.epsilon,
            zero_threshold=args.zero_threshold,
            coverage_threshold=args.coverage_threshold,
            typo_fix_only=args.typo_fix_only,
            collapse_identical_outputs=not args.no_collapse_identical_outputs,
            debug=args.debug,
        )

        summary["typo_fix_only"] = bool(args.typo_fix_only)
        if source_csv:
            summary = {**summary, "source_csv": source_csv}
            for row in per_video:
                row["source_csv"] = source_csv
            for row in validity:
                row["source_csv"] = source_csv

        all_per_video.extend(per_video)
        all_validity.extend(validity)
        all_summary.append(summary)

        print(
            f"{model_name:8s} {method:10s} | "
            f"matched={summary['n_matched_videos']} | "
            f"valid_rate={summary['valid_output_rate']:.3f} | "
            f"MAE={summary['mean_score_mae']:.4f} | "
            f"RatingJSD={summary['mean_rating_jsd']:.4f} | "
            f"HumanCov@{summary['human_coverage_threshold']:.2f}="
            f"{summary['mean_human_coverage']:.4f} | "
            f"top1={summary['mean_top1']:.4f} | "
            f"recall@2={summary['mean_task1_recall_at_2']:.4f} | "
            f"false_none={summary['mean_false_none_rate']:.4f} | "
            f"spread_ratio={summary['spread_ratio']:.4f} | "
            f"zero_rate={summary['zero_label_rate']:.3f} | "
            f"all_zero_out={summary['n_model_outputs_all_zero']} "
            f"({summary['all_zero_output_rate']:.3f}) "
            f"videos_mu0={summary['n_videos_model_mean_all_zero']}"
        )

    summary_df = pd.DataFrame(all_summary)
    per_video_df = pd.DataFrame(all_per_video)
    validity_df = pd.DataFrame(all_validity)

    summary_path = out_dir / "summary_metrics.csv"
    per_video_path = out_dir / "per_video_metrics.csv"
    validity_path = out_dir / "validity_report.csv"

    summary_out = summary_df.reindex(columns=SUMMARY_CSV_COLUMNS)
    summary_out.to_csv(summary_path, index=False)
    per_video_df.to_csv(per_video_path, index=False)
    validity_df.to_csv(validity_path, index=False)

    print("\nWrote:")
    print(f"  {summary_path}")
    print(f"  {per_video_path}")
    print(f"  {validity_path}")

    if len(validity_df) > 0:
        print(f"\nInvalid model outputs logged: {len(validity_df)}")
        print("Top invalid reasons:")
        print(validity_df["reason"].value_counts().head(10).to_string())
    else:
        print("\nNo invalid model outputs found.")


if __name__ == "__main__":
    main()
    