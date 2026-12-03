"""PyTorch training & inference loop with optional stochastic panel masking and AMP."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ml.data.panel_masker import sample_stochastic_masks


def compute_class_weights(y: np.ndarray, n_classes: int, power: float = 0.5) -> torch.Tensor:
    """Smoothed inverse-frequency class weights to protect rare cancer subtypes."""
    counts = np.bincount(y, minlength=n_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = (counts.sum() / counts) ** power
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def train_torch_model(
    model: nn.Module,
    X_tr: np.ndarray,
    M_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    M_va: np.ndarray,
    y_va: np.ndarray,
    n_classes: int,
    panels: Optional[Dict[int, np.ndarray]] = None,
    panel_probs: Optional[list[float]] = None,
    epochs: int = 40,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    use_amp: bool = True,
    seed: int = 42,
) -> Tuple[nn.Module, Dict[str, float]]:
    """Train a PyTorch origin classifier with early stopping on validation loss."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    class_w = compute_class_weights(y_tr, n_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))

    tr_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(M_tr), torch.from_numpy(y_tr).long())
    va_ds = TensorDataset(torch.from_numpy(X_va), torch.from_numpy(M_va), torch.from_numpy(y_va).long())
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False)

    best_loss = float("inf")
    best_state = None
    patience, wait = 8, 0

    for epoch in range(epochs):
        model.train()
        for xb, mb, yb in tr_loader:
            if panels is not None:
                stoch_m = torch.from_numpy(
                    sample_stochastic_masks(xb.shape[0], xb.shape[1], panels, rng, probs=panel_probs)
                )
                mb = mb * stoch_m
                xb = xb * mb

            xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
                logits = model(xb, mb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()

        # Validation
        model.eval()
        va_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for xb, mb, yb in va_loader:
                xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
                logits = model(xb, mb)
                va_loss += criterion(logits, yb).item() * len(yb)
                correct += (logits.argmax(dim=-1) == yb).sum().item()
                total += len(yb)
        va_loss /= max(total, 1)

        if va_loss < best_loss:
            best_loss = va_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model.cpu(), {"best_val_loss": float(best_loss), "val_acc": float(correct / max(total, 1))}


@torch.no_grad()
def predict_torch_proba(model: nn.Module, X: np.ndarray, M: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Return softmax probabilities (N, C) from a trained PyTorch model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    probs = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size]).to(device)
        mb = torch.from_numpy(M[i : i + batch_size]).to(device)
        logits = model(xb, mb)
        probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    model.cpu()
    return np.concatenate(probs, axis=0)
