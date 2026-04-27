from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from label_taxonomy import LABEL_KEYS, get_label_prompts


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# Normalize embeddings so the dot product becomes cosine similarity.
def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return matrix / norms

def load_cleaned_biographies(input_path: str | Path = "data/cleaned_biographies.csv") -> pd.DataFrame:
    return pd.read_csv(input_path, dtype=str, keep_default_na=False)

# Score each biography against the label prompts instead of clustering words.
def compute_label_scores(
    biographies: pd.DataFrame,
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 64,
    local_files_only: bool = False,
) -> pd.DataFrame:
    prompts = get_label_prompts()

    label_texts = [prompts[label] for label in LABEL_KEYS]
    bios = biographies["career"].astype(str).tolist()

    # Embed a full label prompt, not just a bare category name.
    model = SentenceTransformer(
        model_name,
        local_files_only=local_files_only,
    )

    bio_embeddings = model.encode(
        bios,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)

    label_embeddings = model.encode(
        label_texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)

    # I use cosine similarity as the first weak signal for each label.
    bio_embeddings = l2_normalize(bio_embeddings)
    label_embeddings = l2_normalize(label_embeddings)

    scores = bio_embeddings @ label_embeddings.T

    score_df = pd.DataFrame(
        {
            f"{label}_score": scores[:, i]
            for i, label in enumerate(LABEL_KEYS)
        }
    )

    result = pd.concat(
        [
            biographies[["id", "complete_name", "career"]].reset_index(drop=True),
            score_df.reset_index(drop=True),
        ],
        axis=1,
    )

    return result


# Save raw scores separately so I can tune labels without re-embedding text.
def save_label_scores(
    output_path: str | Path = "data/pseudo_label_scores.csv",
    input_path: str | Path = "data/cleaned_biographies.csv",
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 64,
    local_files_only: bool = False,
) -> pd.DataFrame:
    biographies = load_cleaned_biographies(input_path)

    scores = compute_label_scores(
        biographies,
        model_name=model_name,
        batch_size=batch_size,
        local_files_only=local_files_only,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    scores.to_csv(output_path, index=False)

    return scores


if __name__ == "__main__":
    save_label_scores(
        output_path="data/pseudo_label_scores.csv",
        input_path="data/cleaned_biographies.csv",
        model_name=DEFAULT_MODEL_NAME,
        batch_size=64,
        local_files_only=True,
    )
