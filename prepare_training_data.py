from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from label_taxonomy import LABEL_KEYS

def score_col(label: str) -> str:
    return f"{label}_score"

# Convert "law|military" into a multi-hot format
def multi_hot(labels: str) -> np.ndarray:
    selected = {label for label in labels.split("|") if label}
    return np.array([1.0 if label in selected else 0.0 for label in LABEL_KEYS])


# I join pseudo-labels with the 14 semantic scores used as features.
def load_modeling_frame(
    pseudo_labels_path: str | Path = "data/pseudo_labeled_biographies.csv",
    scores_path: str | Path = "data/pseudo_label_scores.csv",
    trusted_only: bool = True,
) -> pd.DataFrame:
    pseudo = pd.read_csv(pseudo_labels_path, dtype={"id": str}, keep_default_na=False)
    scores = pd.read_csv(scores_path, dtype={"id": str}, keep_default_na=False)

    score_cols = [score_col(label) for label in LABEL_KEYS]

    df = pseudo.merge(
        scores[["id", *score_cols]],
        on="id",
        how="inner",
    )

    df["label_count"] = df["label_count"].astype(int)
    df["needs_review"] = df["needs_review"].astype(str).str.lower() == "true"

    # Should I train on every pseudo-label? I start with the confident ones.
    if trusted_only:
        df = df[(df["label_count"] > 0) & (~df["needs_review"])].copy()
    else:
        df = df[df["label_count"] > 0].copy()

    return df.reset_index(drop=True)


def build_arrays(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    score_cols = [score_col(label) for label in LABEL_KEYS]

    x = frame[score_cols].astype(np.float32).to_numpy()
    y = np.vstack(frame["pseudo_labels"].map(multi_hot).to_numpy()).astype(np.float32)
    ids = frame["id"].astype(str).to_numpy()

    return x, y, ids


# Keep a fixed split so training metrics are comparable between runs.
def make_splits(
    n_rows: int,
    seed: int = 42,
    train_size: float = 0.80,
    val_size: float = 0.10,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n_rows)

    train_end = int(n_rows * train_size)
    val_end = int(n_rows * (train_size + val_size))

    return {
        "train_idx": idx[:train_end],
        "val_idx": idx[train_end:val_end],
        "test_idx": idx[val_end:],
    }


# Save one compact bundle instead of passing several CSVs into training.
def build_training_data(
    pseudo_labels_path: str | Path = "data/pseudo_labeled_biographies.csv",
    scores_path: str | Path = "data/pseudo_label_scores.csv",
    output_path: str | Path = "data/career_training_data.npz",
    metadata_path: str | Path = "data/career_training_metadata.json",
    trusted_only: bool = True,
    seed: int = 42,
) -> dict[str, object]:
    frame = load_modeling_frame(
        pseudo_labels_path=pseudo_labels_path,
        scores_path=scores_path,
        trusted_only=trusted_only,
    )

    x, y, ids = build_arrays(frame)
    splits = make_splits(len(frame), seed=seed)

    output_path = Path(output_path)
    metadata_path = Path(metadata_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        x=x,
        y=y,
        ids=ids,
        **splits,
    )

    label_counts = y.sum(axis=0).astype(int)

    metadata = {
        "feature_type": "semantic_label_scores",
        "num_rows": int(len(frame)),
        "num_features": int(x.shape[1]),
        "num_labels": int(y.shape[1]),
        "label_keys": list(LABEL_KEYS),
        "label_counts": {
            label: int(label_counts[i])
            for i, label in enumerate(LABEL_KEYS)
        },
        "splits": {
            name: int(len(indices))
            for name, indices in splits.items()
        },
        "trusted_only": trusted_only,
        "seed": seed,
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return metadata


if __name__ == "__main__":
    build_training_data(
        pseudo_labels_path="data/pseudo_labeled_biographies.csv",
        scores_path="data/pseudo_label_scores.csv",
        output_path="data/career_training_data.npz",
        metadata_path="data/career_training_metadata.json",
        trusted_only=True,
        seed=42,
    )
