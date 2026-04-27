from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train_career_mlp import CareerMLP

# Load the checkpoint saved by train_career_mlp.py.
def load_checkpoint(path: str | Path = "models/career_mlp.pt") -> dict[str, object]:
    return torch.load(path, map_location="cpu")


# Rebuild the MLP before loading the learned weights.
def load_model(checkpoint: dict[str, object]) -> CareerMLP:
    model = CareerMLP(
        input_dim=int(checkpoint["input_dim"]),
        output_dim=int(checkpoint["output_dim"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
        dropout=float(checkpoint["dropout"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


# Reuse the semantic score table as the final model input.
def load_scores(path: str | Path = "data/pseudo_label_scores.csv") -> pd.DataFrame:
    return pd.read_csv(path, dtype={"id": str}, keep_default_na=False)


# Run inference in batches
@torch.no_grad()
def predict_probabilities(
    model: CareerMLP,
    features: np.ndarray,
    batch_size: int = 1024,
) -> np.ndarray:
    batches = []

    for start in range(0, len(features), batch_size):
        X_batch = torch.from_numpy(features[start : start + batch_size]).float()
        logits = model(X_batch)
        batches.append(torch.sigmoid(logits).cpu().numpy())

    return np.vstack(batches)


# I also keep probabilities for inspection.
def build_prediction_frame(
    scores: pd.DataFrame,
    probabilities: np.ndarray,
    label_keys: list[str],
    threshold: float,
) -> pd.DataFrame:
    rows = []

    for i, row in scores.reset_index(drop=True).iterrows():
        label_probs = {
            label: float(probabilities[i, j])
            for j, label in enumerate(label_keys)
        }

        predicted = [
            label
            for label, prob in label_probs.items()
            if prob >= threshold
        ]

        predicted.sort(key=lambda label: label_probs[label], reverse=True)

        sorted_probs = sorted(
            label_probs.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        best_label, best_prob = sorted_probs[0]
        second_prob = sorted_probs[1][1] if len(sorted_probs) > 1 else 0.0

        rows.append(
            {
                "id": row["id"],
                "complete_name": row["complete_name"],
                "career": row["career"],
                "mlp_predicted_labels": "|".join(predicted),
                "mlp_label_count": len(predicted),
                "mlp_best_label": best_label,
                "mlp_best_probability": best_prob,
                "mlp_best_margin": best_prob - second_prob,
                "mlp_probabilities": json.dumps(
                    label_probs,
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            }
        )

    return pd.DataFrame.from_records(rows)


# I write the prediction CSV used at the end of the pipeline.
def save_predictions(
    scores_path: str | Path = "data/pseudo_label_scores.csv",
    model_path: str | Path = "models/career_mlp.pt",
    output_path: str | Path = "data/mlp_predicted_career_labels.csv",
    batch_size: int = 1024,
    threshold: float | None = None,
) -> pd.DataFrame:
    checkpoint = load_checkpoint(model_path)

    label_keys = list(checkpoint["label_keys"])
    model_threshold = float(checkpoint.get("threshold", 0.50))
    threshold = model_threshold if threshold is None else threshold

    scores = load_scores(scores_path)

    score_cols = [f"{label}_score" for label in label_keys]
    features = scores[score_cols].astype(np.float32).to_numpy()

    model = load_model(checkpoint)

    probabilities = predict_probabilities(
        model,
        features,
        batch_size=batch_size,
    )

    predictions = build_prediction_frame(
        scores,
        probabilities,
        label_keys,
        threshold,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)

    return predictions


if __name__ == "__main__":
    # 0.50 or 0.80? Let's use 0.80 for a more strict classification
    save_predictions(
        scores_path="data/pseudo_label_scores.csv",
        model_path="models/career_mlp.pt",
        output_path="data/mlp_predicted_career_labels_strict.csv",
        batch_size=1024,
        threshold=0.80,
    )
