"""brain/neural/engine.py — reusable DNN training engine.

Wraps the existing PyTorch DeepNeuralNet — does NOT replace train.py's
working path; adds: deterministic splits, optimizer/schedule config,
grad clipping, early stopping, resumable checkpoints (model+optimizer
state), structured metrics, data validation, leakage prevention.

Training is OPTIONAL and lazy — importing this module pulls torch only
when train() is called, so assistant startup is unaffected.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

BASE = Path(__file__).resolve().parent.parent.parent / "DataBase"
CKPT_DIR = BASE / "train_ckpts"


class TrainError(Exception):
    pass


@dataclass
class TrainConfig:
    """Versioned experiment configuration."""
    version: int = 1
    epochs: int = 100
    batch_size: int = 16
    learning_rate: float = 0.001
    weight_decay: float = 0.0
    optimizer: str = "adam"             # adam|sgd|rmsprop
    scheduler: str = "none"             # none|step|cosine
    step_size: int = 30
    gamma: float = 0.5
    grad_clip: float = 0.0              # 0 = disabled
    early_stop_patience: int = 0        # 0 = disabled
    hidden_size: int = 8
    seed: int = 42
    val_fraction: float = 0.15
    test_fraction: float = 0.15


@dataclass
class Split:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    fingerprint: str = ""


def _fingerprint(x: np.ndarray, y: np.ndarray) -> str:
    """Dataset identity — shape+dtype+content hash, detects leakage
    and accidental reuse."""
    import hashlib
    h = hashlib.sha256()
    h.update(str(x.shape).encode())
    h.update(str(y.shape).encode())
    h.update(x.tobytes()[:4096])
    h.update(y.tobytes()[:4096])
    return h.hexdigest()[:16]


def validate_data(x: np.ndarray, y: np.ndarray,
                  num_classes: int) -> None:
    """Structural checks — fail fast with clear errors."""
    if x.ndim != 2:
        raise TrainError(f"x must be 2D (samples,features), got {x.shape}")
    if y.ndim != 1:
        raise TrainError(f"y must be 1D labels, got {y.shape}")
    if len(x) != len(y):
        raise TrainError(f"x/y length mismatch: {len(x)} vs {len(y)}")
    if len(x) == 0:
        raise TrainError("empty dataset")
    if not np.issubdtype(y.dtype, np.integer):
        raise TrainError(f"labels must be integer class indices, "
                         f"got {y.dtype}")
    if y.min() < 0 or y.max() >= num_classes:
        raise TrainError(f"labels out of range [0,{num_classes}): "
                         f"min={y.min()} max={y.max()}")
    if not np.isfinite(x).all():
        raise TrainError("x contains NaN/Inf")


def split_data(x: np.ndarray, y: np.ndarray, cfg: TrainConfig,
               num_classes: int) -> Split:
    """Deterministic train/val/test split — seeded, stratified-ish
    (shuffled indices), no leakage: disjoint index sets guaranteed."""
    validate_data(x, y, num_classes)
    rng = np.random.RandomState(cfg.seed)
    idx = rng.permutation(len(x))
    n = len(x)
    n_test = max(1, int(n * cfg.test_fraction)) if n > 10 else 0
    n_val = max(1, int(n * cfg.val_fraction)) if n > 10 else 0
    i_test = idx[:n_test]
    i_val = idx[n_test:n_test + n_val]
    i_train = idx[n_test + n_val:]
    if len(i_train) == 0:
        raise TrainError("split leaves empty train set — dataset too "
                         "small for val/test fractions")
    sp = Split(x_train=x[i_train], y_train=y[i_train],
               x_val=x[i_val], y_val=y[i_val],
               x_test=x[i_test], y_test=y[i_test],
               fingerprint=_fingerprint(x, y))
    # leakage guard: index sets must be disjoint
    assert not (set(i_train) & set(i_val))
    assert not (set(i_train) & set(i_test))
    assert not (set(i_val) & set(i_test))
    return sp


@dataclass
class EpochMetrics:
    epoch: int
    train_loss: float
    val_loss: Optional[float]
    train_acc: Optional[float]
    val_acc: Optional[float]
    lr: float
    elapsed_s: float
    peak_mem_mb: Optional[float] = None


def _to_torch(np_x: np.ndarray):
    import torch
    return torch.from_numpy(np_x.astype(np.float32))


def _accuracy(logits, labels) -> float:
    import torch
    pred = torch.argmax(logits, dim=1)
    return float((pred == labels).float().mean())


def train(split: Split, cfg: TrainConfig,
          model: Optional[Any] = None,
          resume_ckpt: Optional[Path] = None,
          ckpt_dir: Optional[Path] = None,
          progress: Optional[Callable[[EpochMetrics], None]] = None
          ) -> Dict[str, Any]:
    """Train with validation-based early stopping + checkpointing.

    Returns {model, history, best_val_loss, stopped_reason}.
    Never claims accuracy — returns measured losses/accuracies only.
    """
    import torch
    import torch.nn as nn
    from brain.neural.deep_neural_network import DeepNeuralNet

    ckpt_dir = ckpt_dir or CKPT_DIR
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_size = split.x_train.shape[1]
    num_classes = int(split.y_train.max()) + 1

    if model is None:
        model = DeepNeuralNet(input_size, cfg.hidden_size,
                              num_classes).to(device)
    else:
        model = model.to(device)

    opt_name = cfg.optimizer.lower()
    if opt_name == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate,
                               weight_decay=cfg.weight_decay)
    elif opt_name == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=cfg.learning_rate,
                              weight_decay=cfg.weight_decay)
    elif opt_name == "rmsprop":
        opt = torch.optim.RMSprop(model.parameters(), lr=cfg.learning_rate,
                                  weight_decay=cfg.weight_decay)
    else:
        raise TrainError(f"unknown optimizer '{cfg.optimizer}'")

    sched = None
    if cfg.scheduler == "step":
        sched = torch.optim.lr_scheduler.StepLR(
            opt, step_size=cfg.step_size, gamma=cfg.gamma)
    elif cfg.scheduler == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=cfg.epochs)

    start_epoch = 0
    best_val = float("inf")
    bad_epochs = 0
    history: List[Dict] = []

    # resume from checkpoint (model + optimizer state)
    if resume_ckpt and resume_ckpt.exists():
        ck = torch.load(resume_ckpt, map_location=device,
                        weights_only=False)
        model.load_state_dict(ck["model_state"])
        opt.load_state_dict(ck["optimizer_state"])
        start_epoch = ck.get("epoch", 0) + 1
        best_val = ck.get("best_val", float("inf"))
        history = ck.get("history", [])

    criterion = nn.CrossEntropyLoss()
    xt = _to_torch(split.x_train)
    yt = torch.from_numpy(split.y_train.astype(np.int64))
    xv = _to_torch(split.x_val) if len(split.x_val) else None
    yv = (torch.from_numpy(split.y_val.astype(np.int64))
          if len(split.y_val) else None)

    n = len(xt)
    rng = np.random.RandomState(cfg.seed)
    stopped = "completed"
    t0 = time.time()

    for epoch in range(start_epoch, cfg.epochs):
        ep_t0 = time.time()
        model.train()
        perm = rng.permutation(n)
        tot_loss, tot_correct, seen = 0.0, 0, 0
        for i in range(0, n, cfg.batch_size):
            bi = perm[i:i + cfg.batch_size]
            xb = xt[bi].to(device)
            yb = yt[bi].to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            # non-finite guard
            if not torch.isfinite(loss):
                raise TrainError(
                    f"non-finite loss at epoch {epoch} batch {i} — "
                    "check data/labels/lr")
            opt.zero_grad()
            loss.backward()
            if cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(),
                                         cfg.grad_clip)
            opt.step()
            tot_loss += loss.item() * len(bi)
            tot_correct += int((logits.argmax(1) == yb).sum())
            seen += len(bi)
        train_loss = tot_loss / max(1, seen)
        train_acc = tot_correct / max(1, seen)

        val_loss = val_acc = None
        if xv is not None and len(xv):
            model.eval()
            with torch.no_grad():
                vl = criterion(model(xv.to(device)),
                               yv.to(device)).item()
                va = _accuracy(model(xv.to(device)), yv.to(device))
            val_loss, val_acc = vl, va
            if vl < best_val:
                best_val = vl
                bad_epochs = 0
                # checkpoint best model + optimizer state
                torch.save({"model_state": model.state_dict(),
                            "optimizer_state": opt.state_dict(),
                            "epoch": epoch, "best_val": best_val,
                            "config": vars(cfg),
                            "history": history[-50:]},
                           ckpt_dir / "best.pt")
            else:
                bad_epochs += 1
                if cfg.early_stop_patience and \
                        bad_epochs >= cfg.early_stop_patience:
                    stopped = f"early_stop@epoch{epoch}"
                    break
        else:
            best_val = train_loss

        if sched:
            sched.step()
        m = EpochMetrics(epoch=epoch, train_loss=round(train_loss, 5),
                         val_loss=round(val_loss, 5)
                         if val_loss is not None else None,
                         train_acc=round(train_acc, 4),
                         val_acc=round(val_acc, 4)
                         if val_acc is not None else None,
                         lr=opt.param_groups[0]["lr"],
                         elapsed_s=round(time.time() - ep_t0, 2))
        history.append(vars(m))
        if progress:
            progress(m)

    # final checkpoint (resumable)
    torch.save({"model_state": model.state_dict(),
                "optimizer_state": opt.state_dict(),
                "epoch": cfg.epochs - 1, "best_val": best_val,
                "config": vars(cfg), "history": history[-50:]},
               ckpt_dir / "last.pt")
    return {"model": model, "history": history,
            "best_val_loss": best_val,
            "stopped_reason": stopped,
            "elapsed_s": round(time.time() - t0, 2),
            "device": str(device),
            "dataset_fingerprint": split.fingerprint,
            "config_version": cfg.version,
            "note": "metrics are measured train/val — NOT test-set "
                    "accuracy; evaluate x_test separately"}


def evaluate(model, split: Split, cfg: TrainConfig) -> Dict[str, Any]:
    """Final test-set evaluation — run ONCE after training, on the
    held-out split that never influenced training/model selection."""
    import torch
    device = next(model.parameters()).device
    model.eval()
    xt = _to_torch(split.x_test).to(device)
    yt = torch.from_numpy(split.y_test.astype(np.int64)).to(device)
    correct = total = 0
    with torch.no_grad():
        for i in range(0, len(xt), cfg.batch_size):
            xb, yb = xt[i:i + cfg.batch_size], yt[i:i + cfg.batch_size]
            pred = model(xb).argmax(1)
            correct += int((pred == yb).sum())
            total += len(yb)
    return {"test_accuracy": round(correct / max(1, total), 4),
            "test_n": total,
            "note": "held-out test set — separate from val used for "
                    "early stopping/model selection"}


def synthetic_dataset(n: int = 200, features: int = 20,
                      classes: int = 4, seed: int = 0
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic synthetic data for TESTS ONLY — clustered blobs.
    Never report its accuracy as real-world performance."""
    rng = np.random.RandomState(seed)
    centers = rng.rand(classes, features) * 4
    x = np.vstack([centers[c] + rng.randn(n // classes, features)
                   for c in range(classes)])
    y = np.repeat(np.arange(classes), n // classes)
    rng.shuffle(x)
    # shuffle y identically is complex — regenerate labels by nearest
    # center instead for correctness
    d = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    y = d.argmin(1).astype(np.int64)
    return x.astype(np.float32), y
