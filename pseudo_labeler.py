from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from label_taxonomy import LABEL_KEYS, get_high_precision_terms


DEFAULT_THRESHOLDS: dict[str, float] = {
    "religion_clergy": 0.40,
    "law": 0.38,
    "military": 0.36,
    "medicine": 0.38,
    "education_school": 0.33,
    "academia_research": 0.32,
    "politics_government": 0.34,
    "civil_service_administration": 0.34,
    "business_industry": 0.32,
    "writing_journalism": 0.34,
    "science_engineering": 0.32,
    "arts_culture": 0.32,
    "agriculture_land": 0.32,
    "sports": 0.32,
}

RULE_BOOST = 0.12

# I use these floors for short phrases like "Capt." or "Called to the Bar".
RULE_MIN_SCORES: dict[str, float] = {
    "religion_clergy": 0.24,
    "law": 0.22,
    "military": 0.12,
    "medicine": 0.18,
    "education_school": 0.16,
    "academia_research": 0.16,
    "politics_government": 0.16,
    "civil_service_administration": 0.16,
    "business_industry": 0.12,
    "writing_journalism": 0.10,
    "science_engineering": 0.10,
    "arts_culture": 0.10,
    "agriculture_land": 0.10,
    "sports": 0.10,
}

MIN_REVIEW_MARGIN = 0.04
MAX_LABELS_WITHOUT_REVIEW = 3

NON_CAREER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*no profession\.?\s*$", re.I),
    re.compile(r"^\s*no call\.?\s*$", re.I),
    re.compile(r"^\s*scholar\.?\s*$", re.I),
    re.compile(r"^\s*name off\b", re.I),
)


# Just to keep score column names consistent across files.
def score_col(label: str) -> str:
    return f"{label}_score"


# Compile the keyword rules once before going through all biographies.
def compile_term_patterns() -> dict[str, tuple[re.Pattern[str], ...]]:
    out = {}

    for label, terms in get_high_precision_terms().items():
        pats = []
        for term in terms:
            term_re = re.escape(term.lower()).replace(r"\ ", r"\s+")
            pats.append(re.compile(rf"(?<![a-z]){term_re}(?![a-z])", re.I))
        out[label] = tuple(pats)

    return out


# Keep the matched terms so I can later see why a rule fired.
def matched_terms(
    text: str,
    patterns_by_label: dict[str, tuple[re.Pattern[str], ...]],
) -> dict[str, list[str]]:
    matches: dict[str, list[str]] = {}

    for label, patterns in patterns_by_label.items():
        found = []
        for pattern in patterns:
            m = pattern.search(text)
            if m:
                found.append(m.group(0))

        if found:
            matches[label] = found

    return matches


# Should "Scholar." count as a career? I mark these short entries for review.
def is_non_career_text(text: str) -> bool:
    text = " ".join(text.strip().split())
    return any(pattern.search(text) for pattern in NON_CAREER_PATTERNS)

def dump_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)

# Turn weak semantic scores into labels the PyTorch model can learn from.
def assign_pseudo_labels(
    scores: pd.DataFrame,
    thresholds: dict[str, float] | None = None,
    rule_min_scores: dict[str, float] | None = None,
    rule_boost: float = RULE_BOOST,
    min_review_margin: float = MIN_REVIEW_MARGIN,
    max_labels_without_review: int = MAX_LABELS_WITHOUT_REVIEW,
) -> pd.DataFrame:
    thresholds = thresholds or DEFAULT_THRESHOLDS
    rule_min_scores = rule_min_scores or RULE_MIN_SCORES
    patterns_by_label = compile_term_patterns()

    records = []

    for row in scores.itertuples(index=False):
        row = row._asdict()
        career = str(row["career"])

        term_matches = matched_terms(career, patterns_by_label)

        adjusted = {}
        for label in LABEL_KEYS:
            raw = float(row[score_col(label)])
            boost = rule_boost if label in term_matches else 0.0
            adjusted[label] = min(raw + boost, 1.0)

        labels = []
        for label in LABEL_KEYS:
            raw = float(row[score_col(label)])
            passes_threshold = adjusted[label] >= thresholds[label]

            # I still require a small semantic score so names like "Rector" do
            # not fire rules everywhere.
            passes_rule_floor = label in term_matches and raw >= rule_min_scores[label]

            if passes_threshold or passes_rule_floor:
                labels.append(label)

        labels.sort(key=lambda label: adjusted[label], reverse=True)

        sorted_scores = sorted(adjusted.items(), key=lambda item: item[1], reverse=True)

        best_label, best_score = sorted_scores[0]
        second_score = sorted_scores[1][1] if len(sorted_scores) > 1 else 0.0
        margin = best_score - second_score

        non_career = is_non_career_text(career)
        if non_career:
            labels = []

        no_label = not labels
        low_margin = margin < min_review_margin
        too_many_labels = len(labels) > max_labels_without_review

        # Keep ambiguous rows in the CSV, but skip them during training.
        needs_review = no_label or low_margin or too_many_labels or non_career

        records.append(
            {
                "id": row["id"],
                "complete_name": row["complete_name"],
                "career": career,
                "pseudo_labels": "|".join(labels),
                "label_count": len(labels),
                "best_label": best_label,
                "best_score": best_score,
                "best_margin": margin,
                "needs_review": needs_review,
                "matched_terms": dump_json(term_matches),
                "adjusted_scores": dump_json(adjusted),
            }
        )

    return pd.DataFrame.from_records(records)


# Save pseudo-labels as the first concrete labeled version of the data.
def save_pseudo_labels(
    input_path: str | Path = "data/pseudo_label_scores.csv",
    output_path: str | Path = "data/pseudo_labeled_biographies.csv",
) -> pd.DataFrame:
    scores = pd.read_csv(input_path, dtype={"id": str}, keep_default_na=False)
    pseudo_labeled = assign_pseudo_labels(scores)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pseudo_labeled.to_csv(output_path, index=False)

    return pseudo_labeled


if __name__ == "__main__":
    save_pseudo_labels(
        input_path="data/pseudo_label_scores.csv",
        output_path="data/pseudo_labeled_biographies.csv",
    )
