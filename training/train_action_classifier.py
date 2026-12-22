"""Training & annotation CLI for temporal pose-sequence vehicle interaction classification.

Expects human-reviewed consented sequence JSON files containing:
  [{"sequence": [[38 floats], ...], "label": "Motorcycle mounting", "consent_verified": true}, ...]

Saves weights strictly to `models/action_classifier.pt` and evaluation metrics to `models/action_classifier_meta.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from computer_vision.action_recognition import ACTION_CLASSES, PoseSequenceGRUClassifier


def load_annotated_sequences(dataset_path: Path, seq_len: int = 16) -> tuple[np.ndarray, np.ndarray, list[str]]:
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    label_to_idx = {name: i for i, name in enumerate(ACTION_CLASSES)}
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for item in raw:
        label = str(item.get("label", ""))
        if label not in label_to_idx:
            continue
        seq = np.asarray(item.get("sequence", []), dtype=np.float32)
        if seq.ndim != 2 or seq.shape[1] != 38 or seq.shape[0] < 3:
            continue
        if seq.shape[0] < seq_len:
            pad = np.repeat(seq[-1:, :], seq_len - seq.shape[0], axis=0)
            seq = np.concatenate([seq, pad], axis=0)
        else:
            seq = seq[-seq_len:, :]
        xs.append(seq)
        ys.append(label_to_idx[label])
    if not xs:
        raise ValueError(f"No valid 38-dim temporal sequences found in {dataset_path}.")
    return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64), ACTION_CLASSES


def train_model(
    data_path: Path,
    epochs: int = 25,
    lr: float = 1e-3,
    batch_size: int = 16,
    seq_len: int = 16,
    mark_validated: bool = False,
) -> dict[str, Any]:
    X, y, classes = load_annotated_sequences(data_path, seq_len=seq_len)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X))
    split = max(1, int(0.8 * len(X)))
    tr_idx, val_idx = perm[:split], perm[split:] if len(X) > 1 else perm[:1]

    train_ds = TensorDataset(torch.from_numpy(X[tr_idx]), torch.from_numpy(y[tr_idx]))
    val_ds = TensorDataset(torch.from_numpy(X[val_idx]), torch.from_numpy(y[val_idx]))
    tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = PoseSequenceGRUClassifier(input_dim=38, hidden_dim=64, num_classes=len(classes))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    best_acc = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in tr_loader:
            opt.zero_grad()
            logits = model(bx)
            loss = crit(logits, by)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(bx)

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for bx, by in val_loader:
                preds = model(bx).argmax(dim=-1)
                correct += int((preds == by).sum().item())
                total += len(by)
        val_acc = correct / max(1, total)
        best_acc = max(best_acc, val_acc)
        print(f"Epoch {ep:02d}/{epochs} | train_loss={total_loss / len(train_ds):.4f} | val_acc={val_acc:.3f}")

    ckpt_p = ROOT_DIR / "models" / "action_classifier.pt"
    meta_p = ROOT_DIR / "models" / "action_classifier_meta.json"
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_p)

    meta = {
        "architecture": "PoseSequenceGRUClassifier",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "source_dataset": str(data_path),
        "samples": int(len(X)),
        "epochs": epochs,
        "val_accuracy": round(best_acc, 4),
        "input_dim": 38,
        "hidden_dim": 64,
        "classes": classes,
        "validated": bool(mark_validated and len(X) >= 50),
    }
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Train temporal GRU pose-sequence action classifier.")
    parser.add_argument("--data", required=True, help="Path to annotated human-reviewed JSON sequences.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--validate", action="store_true", help="Mark model validated when trained on verified consented footage.")
    args = parser.parse_args()

    res = train_model(
        Path(args.data),
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        mark_validated=args.validate,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
