from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# Use a small MLP because the inputs are already semantic label scores.
class CareerMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# Load the compact bundle made by prepare_training_data.py.
def load_training_bundle(
    data_path: str | Path = "data/career_training_data.npz",
    metadata_path: str | Path = "data/career_training_metadata.json",
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    data = dict(np.load(data_path, allow_pickle=True))
    meta = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    return data, meta


# Weight rare classes so the model does not ignore them.
def compute_pos_weight(y_train: np.ndarray) -> torch.Tensor:
    pos = y_train.sum(axis=0)
    neg = len(y_train) - pos

    # Clergy/law dominate the data so shouldn't leave labels unweighted
    weights = neg / np.maximum(pos, 1.0)
    weights = np.clip(weights, 1.0, 50.0)

    return torch.tensor(weights, dtype=torch.float32)


# Use micro metrics because the label distribution is very uneven.
def batch_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(np.float32)

    tp = float((y_pred * y_true).sum())
    fp = float((y_pred * (1.0 - y_true)).sum())
    fn = float(((1.0 - y_pred) * y_true).sum())

    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    exact_match = float((y_pred == y_true).all(axis=1).mean())

    return {
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": f1,
        "exact_match": exact_match,
    }


# Still save per-label metrics to see which small categories suffer.
def per_label_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label_keys: list[str],
    threshold: float = 0.50,
) -> dict[str, dict[str, float]]:
    y_pred = (y_prob >= threshold).astype(np.float32)
    metrics: dict[str, dict[str, float]] = {}

    for i, label in enumerate(label_keys):
        pred = y_pred[:, i]
        true = y_true[:, i]

        tp = float((pred * true).sum())
        fp = float((pred * (1.0 - true)).sum())
        fn = float(((1.0 - pred) * true).sum())

        precision = tp / max(tp + fp, 1.0)
        recall = tp / max(tp + fn, 1.0)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)

        metrics[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": float(true.sum()),
            "predicted": float(pred.sum()),
        }

    return metrics


# Evaluate without gradients to keep validation cheap.
@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.50,
) -> tuple[float, dict[str, float], np.ndarray, np.ndarray]:
    model.eval()

    losses = []
    targets = []
    probs = []

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(x_batch)
        loss = criterion(logits, y_batch)

        losses.append(float(loss.item()))
        targets.append(y_batch.cpu().numpy())
        probs.append(torch.sigmoid(logits).cpu().numpy())

    y_true = np.vstack(targets)
    y_prob = np.vstack(probs)

    return float(np.mean(losses)), batch_metrics(y_true, y_prob, threshold), y_true, y_prob


# I keep the best validation F1.
def train_model(
    data_path: str | Path = "data/career_training_data.npz",
    metadata_path: str | Path = "data/career_training_metadata.json",
    model_path: str | Path = "models/career_mlp.pt",
    metrics_path: str | Path = "models/career_mlp_metrics.json",
    hidden_dim: int = 64,
    dropout: float = 0.20,
    batch_size: int = 256,
    epochs: int = 40,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    threshold: float = 0.50,
    seed: int = 42,
) -> dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    data, meta = load_training_bundle(data_path, metadata_path)

    x = data["x"].astype(np.float32)
    y = data["y"].astype(np.float32)

    train_idx = data["train_idx"]
    val_idx = data["val_idx"]
    test_idx = data["test_idx"]

    label_keys = list(meta["label_keys"])

    input_dim = x.shape[1]
    output_dim = y.shape[1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_tensor = torch.from_numpy(x).float()
    y_tensor = torch.from_numpy(y).float()

    train_data = TensorDataset(x_tensor[train_idx], y_tensor[train_idx])
    val_data = TensorDataset(x_tensor[val_idx], y_tensor[val_idx])
    test_data = TensorDataset(x_tensor[test_idx], y_tensor[test_idx])

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size)
    test_loader = DataLoader(test_data, batch_size=batch_size)

    model = CareerMLP(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(device)

    # Use BCEWithLogitsLoss because each biography can have several labels.
    pos_weight = compute_pos_weight(y[train_idx]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    best_val_f1 = -1.0
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            logits = model(x_batch)
            loss = criterion(logits, y_batch)

            loss.backward()
            optimizer.step()

            train_losses.append(float(loss.item()))

        val_loss, val_metrics, _, _ = evaluate(
            model,
            val_loader,
            criterion,
            device,
            threshold=threshold,
        )

        train_loss = float(np.mean(train_losses))

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **val_metrics,
        }
        history.append(epoch_record)

        if val_metrics["micro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["micro_f1"]
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is not None:
        model.load_state_dict(best_state)

    val_loss, val_metrics, val_true, val_prob = evaluate(
        model,
        val_loader,
        criterion,
        device,
        threshold=threshold,
    )

    test_loss, test_metrics, test_true, test_prob = evaluate(
        model,
        test_loader,
        criterion,
        device,
        threshold=threshold,
    )

    val_per_label = per_label_metrics(
        val_true,
        val_prob,
        label_keys,
        threshold=threshold,
    )

    test_per_label = per_label_metrics(
        test_true,
        test_prob,
        label_keys,
        threshold=threshold,
    )

    metrics: dict[str, object] = {
        "model": "CareerMLP",
        "feature_type": meta.get("feature_type", "semantic_label_scores"),
        "device": str(device),
        "threshold": threshold,
        "best_val_micro_f1": best_val_f1,
        "validation": {"loss": val_loss, **val_metrics},
        "test": {"loss": test_loss, **test_metrics},
        "per_label_validation": val_per_label,
        "per_label_test": test_per_label,
        "history": history,
        "training_metadata": meta,
        "hyperparameters": {
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "seed": seed,
        },
    }

    model_path = Path(model_path)
    metrics_path = Path(metrics_path)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": int(input_dim),
            "output_dim": int(output_dim),
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "label_keys": label_keys,
            "threshold": threshold,
        },
        model_path,
    )

    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return metrics


if __name__ == "__main__":
    train_model(
        data_path="data/career_training_data.npz",
        metadata_path="data/career_training_metadata.json",
        model_path="models/career_mlp.pt",
        metrics_path="models/career_mlp_metrics.json",
        hidden_dim=64,
        dropout=0.20,
        batch_size=256,
        epochs=40,
        learning_rate=1e-3,
        weight_decay=1e-4,
        threshold=0.50,
        seed=42,
    )
