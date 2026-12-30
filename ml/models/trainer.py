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
    extra_tr: Optional[Dict[str, np.ndarray]] = None,
    extra_va: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[nn.Module, Dict[str, float]]:
    """Train a PyTorch origin classifier with early stopping on validation loss.

    Optional `extra_tr`/`extra_va` dicts may contain `x_cna`, `m_cna`, `x_sv`, `m_sv`
    for multimodal MAP-Net v2 training.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    class_w = compute_class_weights(y_tr, n_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))

    def _pack_tensors(X: np.ndarray, M: np.ndarray, y: np.ndarray, extra: Optional[Dict[str, np.ndarray]]):
        items = [torch.from_numpy(X), torch.from_numpy(M), torch.from_numpy(y).long()]
        if extra:
            for k in ("x_cna", "m_cna", "x_sv", "m_sv"):
                items.append(
                    torch.from_numpy(extra[k]) if k in extra and extra[k] is not None else torch.zeros_like(items[0])
                )
        return TensorDataset(*items)

    has_extra = bool(extra_tr) and bool(extra_va)
    tr_ds = _pack_tensors(X_tr, M_tr, y_tr, extra_tr if has_extra else None)
    va_ds = _pack_tensors(X_va, M_va, y_va, extra_va if has_extra else None)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False)

    best_loss = float("inf")
    best_state = None
    patience, wait = 8, 0

    for epoch in range(epochs):
        model.train()
        for batch in tr_loader:
            if has_extra:
                xb, mb, yb, x_cna, m_cna, x_sv, m_sv = batch
            else:
                xb, mb, yb = batch
            if panels is not None:
                stoch_m = torch.from_numpy(
                    sample_stochastic_masks(xb.shape[0], xb.shape[1], panels, rng, probs=panel_probs)
                )
                mb = mb * stoch_m
                xb = xb * mb
                if has_extra:
                    m_cna = m_cna * stoch_m
                    x_cna = x_cna * m_cna
                    m_sv = m_sv * stoch_m
                    x_sv = x_sv * m_sv

            xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
            kwargs = {}
            if has_extra:
                if getattr(model, "use_cna", False):
                    kwargs["x_cna"] = x_cna.to(device)
                    kwargs["m_cna"] = m_cna.to(device)
                if getattr(model, "use_sv", False):
                    kwargs["x_sv"] = x_sv.to(device)
                    kwargs["m_sv"] = m_sv.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
                logits = model(xb, mb, **kwargs)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()

        # Validation
        model.eval()
        va_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for batch in va_loader:
                if has_extra:
                    xb, mb, yb, x_cna, m_cna, x_sv, m_sv = batch
                else:
                    xb, mb, yb = batch
                xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
                kwargs = {}
                if has_extra:
                    if getattr(model, "use_cna", False):
                        kwargs["x_cna"] = x_cna.to(device)
                        kwargs["m_cna"] = m_cna.to(device)
                    if getattr(model, "use_sv", False):
                        kwargs["x_sv"] = x_sv.to(device)
                        kwargs["m_sv"] = m_sv.to(device)
                logits = model(xb, mb, **kwargs)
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
def predict_torch_proba(
    model: nn.Module,
    X: np.ndarray,
    M: np.ndarray,
    batch_size: int = 256,
    extra: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    """Return softmax probabilities (N, C) from a trained PyTorch model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    probs = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size]).to(device)
        mb = torch.from_numpy(M[i : i + batch_size]).to(device)
        kwargs = {}
        if extra:
            if getattr(model, "use_cna", False) and extra.get("x_cna") is not None:
                kwargs["x_cna"] = torch.from_numpy(extra["x_cna"][i : i + batch_size]).to(device)
                kwargs["m_cna"] = torch.from_numpy(extra["m_cna"][i : i + batch_size]).to(device)
            if getattr(model, "use_sv", False) and extra.get("x_sv") is not None:
                kwargs["x_sv"] = torch.from_numpy(extra["x_sv"][i : i + batch_size]).to(device)
                kwargs["m_sv"] = torch.from_numpy(extra["m_sv"][i : i + batch_size]).to(device)
        logits = model(xb, mb, **kwargs)
        probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    model.cpu()
    return np.concatenate(probs, axis=0)
