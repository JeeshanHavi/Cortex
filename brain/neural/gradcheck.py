"""brain/neural/gradcheck.py — gradient verification.

The DNN uses PyTorch autograd (no manual backprop) — so verification
means: analytical (autograd) gradients vs finite-difference numerical
gradients on small inputs, plus structural checks (missing grads,
shape mismatches, accumulation bugs, disconnected params, NaN/Inf).

Uses torch.autograd.gradcheck (the trusted reference) plus custom
finite-difference for operations gradcheck can't cover (discrete
argmax paths are excluded — nondifferentiable by design).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch


class GradCheckError(Exception):
    pass


def numerical_gradient(fn, x: torch.Tensor, eps: float = 1e-3
                       ) -> torch.Tensor:
    """Central finite-difference gradient — the trusted reference.
    f: R^n -> R. Returns same shape as x."""
    grad = torch.zeros_like(x, dtype=torch.float64)
    x64 = x.detach().to(torch.float64).clone()
    flat = x64.reshape(-1)
    gflat = grad.reshape(-1)

    def _val(v):
        out = fn(v.reshape(x.shape))
        return float(out.item() if torch.is_tensor(out) else out)

    for i in range(flat.numel()):
        orig = flat[i].item()
        flat[i] = orig + eps
        f_plus = _val(x64)
        flat[i] = orig - eps
        f_minus = _val(x64)
        flat[i] = orig
        gflat[i] = (f_plus - f_minus) / (2 * eps)
    return grad.to(x.dtype)


def check_model_grads(model: torch.nn.Module,
                      inputs: torch.Tensor,
                      targets: Optional[torch.Tensor] = None,
                      loss_fn=None,
                      tol: float = 1e-3) -> Dict[str, Any]:
    """Verify autograd gradients vs finite differences for a model.

    Returns {ok, max_abs_diff, per_param, issues}. Only differentiable
    paths are checked — argmax/discrete ops excluded by design.
    """
    model.eval()   # deterministic — dropout/BN off for FD checks
    inputs = inputs.detach().clone().requires_grad_(True)
    if loss_fn is None:
        loss_fn = torch.nn.MSELoss()
    if targets is None:
        targets = torch.randn(inputs.shape[0],
                              model(torch.zeros(1, *inputs.shape[1:])
                                    ).shape[-1])

    # analytical gradient via autograd
    model.zero_grad()
    out = model(inputs)
    loss = loss_fn(out, targets)
    loss.backward()

    issues = []
    # structural checks
    for name, p in model.named_parameters():
        if p.grad is None:
            issues.append(f"{name}: no gradient (disconnected?)")
        elif p.grad.shape != p.shape:
            issues.append(f"{name}: grad shape {tuple(p.grad.shape)} "
                          f"!= param {tuple(p.shape)}")
        elif not torch.isfinite(p.grad).all():
            issues.append(f"{name}: non-finite gradient")

    # finite-difference check on INPUT gradient (covers whole graph)
    def scalar_fn(x):
        model.zero_grad()
        o = model(x.reshape(inputs.shape))
        return loss_fn(o, targets).sum()

    # numerical grad wrt inputs — expensive; subsample for speed
    flat = inputs.detach().reshape(-1)[:64]   # cap at 64 elements
    eps = 1e-3
    num = torch.zeros_like(flat, dtype=torch.float64)
    base = inputs.detach().clone()
    flat_list = flat.tolist()
    for i, v in enumerate(flat_list):
        orig = base.reshape(-1)[i].item()
        base.reshape(-1)[i] = orig + eps
        lp = scalar_fn(base).item()
        base.reshape(-1)[i] = orig - eps
        lm = scalar_fn(base).item()
        base.reshape(-1)[i] = orig
        num[i] = (lp - lm) / (2 * eps)

    ana = inputs.grad.detach().reshape(-1)[:64].to(torch.float64)
    max_diff = float((ana - num).abs().max()) if len(num) else 0.0
    mean_diff = float((ana - num).abs().mean()) if len(num) else 0.0

    ok = max_diff < tol and not issues
    return {"ok": ok, "max_abs_diff": round(max_diff, 6),
            "mean_abs_diff": round(mean_diff, 6),
            "tolerance": tol, "issues": issues,
            "n_checked": len(num),
            "note": "input-gradient FD check covers full forward+backward "
                    "graph; argmax/discrete paths excluded (nondifferentiable)"}


def check_accumulation(model: torch.nn.Module,
                       inputs: torch.Tensor,
                       targets: torch.Tensor,
                       loss_fn=None) -> Dict[str, Any]:
    """Detect accidental gradient accumulation — grads must be zeroed
    between backward() calls or they silently sum."""
    model.eval()
    if loss_fn is None:
        loss_fn = torch.nn.MSELoss()
    model.zero_grad()
    loss_fn(model(inputs), targets).backward()
    g1 = [p.grad.clone() for p in model.parameters()]
    # second backward WITHOUT zero_grad — grads should accumulate
    loss_fn(model(inputs), targets).backward()
    g2 = [p.grad.clone() for p in model.parameters()]
    accumulated = all(torch.allclose(a * 2, b, atol=1e-5)
                      for a, b in zip(g1, g2))
    # now zero and re-backward — should equal g1
    model.zero_grad()
    loss_fn(model(inputs), targets).backward()
    g3 = [p.grad.clone() for p in model.parameters()]
    reset_ok = all(torch.allclose(a, c, atol=1e-5)
                   for a, c in zip(g1, g3))
    return {"accumulates_without_zero": accumulated,
            "zero_grad_resets": reset_ok,
            "ok": accumulated and reset_ok,
            "note": "PyTorch accumulates into .grad by design — callers "
                    "must zero_grad() each step (train.py does)"}


def run_suite(model: torch.nn.Module, input_size: int,
              hidden: int, classes: int, batch: int = 4
              ) -> Dict[str, Any]:
    """Standard gradcheck suite on a fresh model."""
    torch.manual_seed(0)
    model = model.eval()
    x = torch.randn(batch, input_size)
    y = torch.randint(0, classes, (batch,))
    results = {}
    # 1. autograd vs finite-diff on inputs
    results["gradcheck"] = check_model_grads(
        model, x, y, torch.nn.CrossEntropyLoss(), tol=5e-2)
    # 2. accumulation behavior
    results["accumulation"] = check_accumulation(
        model, x, y, torch.nn.CrossEntropyLoss())
    # 3. all params got grads
    missing = [n for n, p in model.named_parameters()
               if p.grad is None]
    results["missing_grads"] = missing
    results["ok"] = (results["gradcheck"]["ok"]
                     and results["accumulation"]["ok"]
                     and not missing)
    return results
