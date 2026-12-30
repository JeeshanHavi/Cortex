"""brain/neural/experiments.py — neural architecture experiments.

Compares architecture candidates for a task using the existing
engine: one deterministic seeded split shared by all variants,
per-variant checkpoints, and the held-out test set evaluated once
for reporting only — never for selection.

A few conventions worth knowing:

- "improved/regressed" means beating the baseline by more than
  ``noise_margin`` on the validation metric; anything closer is
  inconclusive.
- Test accuracy is reported but flagged report-only.
- Checkpoints stay under ``DataBase/experiments/`` and promotion
  needs ``promote(..., validated=True)``.
- The search space is a small capped grid on purpose; fancier
  search (evolution, NAS) waits until simple experiments show it
  would help.
"""
from __future__ import annotations

import itertools
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from brain.neural import engine

BASE = Path(__file__).resolve().parent.parent.parent / "DataBase"
EXP_DIR = BASE / "experiments"

MAX_ARCHS = 12            # keep the search space small on purpose
MAX_PARAMS = 500_000      # default resource limit per variant
NOISE_MARGIN = 0.01       # |delta val_acc| <= this -> inconclusive

ACTIVATIONS = ("relu", "tanh", "gelu", "sigmoid")
OPTIMIZERS = ("adam", "sgd", "rmsprop")
SCHEDULERS = ("none", "step", "cosine")


class ExperimentError(Exception):
    pass


@dataclass
class ArchSpec:
    """One architecture + training configuration candidate."""
    name: str
    hidden: Tuple[int, ...] = (8,)
    activation: str = "relu"
    dropout: float = 0.0
    optimizer: str = "adam"
    learning_rate: float = 0.001
    weight_decay: float = 0.0
    scheduler: str = "none"
    epochs: int = 30
    batch_size: int = 16
    grad_clip: float = 0.0
    seed: int = 42
    max_params: int = MAX_PARAMS

    def validate(self) -> None:
        if not self.name or not self.name.replace("_", "").isalnum():
            raise ExperimentError(f"bad arch name {self.name!r}")
        if not self.hidden or any(h <= 0 for h in self.hidden):
            raise ExperimentError("hidden must be non-empty positive "
                                  "ints")
        if self.activation not in ACTIVATIONS:
            raise ExperimentError(
                f"activation {self.activation!r} not in {ACTIVATIONS}")
        if self.optimizer not in OPTIMIZERS:
            raise ExperimentError(
                f"optimizer {self.optimizer!r} not in {OPTIMIZERS}")
        if self.scheduler not in SCHEDULERS:
            raise ExperimentError(
                f"scheduler {self.scheduler!r} not in {SCHEDULERS}")
        if not 0.0 <= self.dropout < 1.0:
            raise ExperimentError("dropout must be in [0,1)")
        if self.epochs <= 0 or self.batch_size <= 0:
            raise ExperimentError("epochs/batch_size must be > 0")
        if self.learning_rate <= 0:
            raise ExperimentError("learning_rate must be > 0")

    def train_config(self) -> engine.TrainConfig:
        # engine.TrainConfig has a single hidden_size; experiments use
        # the first width for engine bookkeeping and pass a custom
        # model for the full layout.
        return engine.TrainConfig(
            epochs=self.epochs, batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay, optimizer=self.optimizer,
            scheduler=self.scheduler, grad_clip=self.grad_clip,
            hidden_size=self.hidden[0], seed=self.seed)

    def build_model(self, input_size: int, num_classes: int):
        """Build the torch module lazily (torch imported only here)."""
        import torch
        import torch.nn as nn

        act = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU,
               "sigmoid": nn.Sigmoid}[self.activation]
        layers: List[Any] = []
        prev = input_size
        for h in self.hidden:
            layers += [nn.Linear(prev, h), act()]
            if self.dropout > 0:
                layers.append(nn.Dropout(self.dropout))
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        return nn.Sequential(*layers)

    def param_count(self, input_size: int, num_classes: int) -> int:
        model = self.build_model(input_size, num_classes)
        return int(sum(p.numel() for p in model.parameters()))


@dataclass
class Experiment:
    """Fixed dataset + candidate set + resource limits."""
    name: str
    x: np.ndarray
    y: np.ndarray
    num_classes: int
    archs: List[ArchSpec]
    baseline: str = ""
    noise_margin: float = NOISE_MARGIN
    max_train_seconds: float = 600.0
    selection_metric: str = "val_acc"   # val-only; never test

    def validate(self) -> None:
        if not self.name:
            raise ExperimentError("experiment needs a name")
        if not self.archs:
            raise ExperimentError("no architectures")
        if len(self.archs) > MAX_ARCHS:
            raise ExperimentError(
                f"{len(self.archs)} archs exceeds small-search cap "
                f"{MAX_ARCHS} — extend deliberately, not by accident")
        names = [a.name for a in self.archs]
        if len(set(names)) != len(names):
            raise ExperimentError("duplicate arch names")
        for a in self.archs:
            a.validate()
        engine.validate_data(self.x, self.y, self.num_classes)
        if self.baseline and self.baseline not in names:
            raise ExperimentError(
                f"baseline {self.baseline!r} not among archs")
        if self.selection_metric not in ("val_acc", "val_loss"):
            raise ExperimentError("selection_metric must be val_* — "
                                  "test metrics are report-only")


def grid(hidden_choices: List[Tuple[int, ...]],
         activation_choices: Optional[List[str]] = None,
         **fixed: Any) -> List[ArchSpec]:
    """Small cartesian search space — capped at MAX_ARCHS.

    Deliberately simple: advanced search (evolution/NAS) only if
    these establish a meaningful benefit."""
    acts = activation_choices or ["relu"]
    combos = list(itertools.product(hidden_choices, acts))
    if len(combos) > MAX_ARCHS:
        raise ExperimentError(
            f"grid produces {len(combos)} archs > cap {MAX_ARCHS}")
    out = []
    for i, (hidden, act) in enumerate(combos):
        out.append(ArchSpec(name=f"arch{i}_{act}_" +
                            "x".join(map(str, hidden)),
                            hidden=hidden, activation=act, **fixed))
    return out


@dataclass
class VariantResult:
    arch: str
    config: Dict[str, Any]
    params: int
    train_seconds: float
    peak_mem_mb: Optional[float]
    val_acc: Optional[float]          # best val acc seen (selection)
    val_loss: Optional[float]
    test_acc: Optional[float]         # report-only, evaluated once
    status: str = "completed"         # completed|failed|over_budget
    error: str = ""
    ckpt_dir: str = ""


def _rss_mb() -> Optional[float]:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except Exception:
        return None


def _best_val(history: List[Dict]) -> Tuple[Optional[float],
                                           Optional[float]]:
    """Best validation acc / lowest val loss across epochs."""
    accs = [h["val_acc"] for h in history
            if h.get("val_acc") is not None]
    losses = [h["val_loss"] for h in history
              if h.get("val_loss") is not None]
    return (max(accs) if accs else None,
            min(losses) if losses else None)


def run(exp: Experiment, workdir: Optional[Path] = None,
        on_progress: Optional[Callable[[str, int], None]] = None
        ) -> List[VariantResult]:
    """Run all variants on ONE shared split — paired comparison,
    no leakage: identical train/val/test indices for every arch."""
    exp.validate()
    workdir = Path(workdir) if workdir else EXP_DIR / exp.name
    workdir.mkdir(parents=True, exist_ok=True)

    # single shared split from the baseline arch's seed
    base_arch = next((a for a in exp.archs if a.name == exp.baseline),
                     exp.archs[0])
    cfg0 = base_arch.train_config()
    split = engine.split_data(exp.x, exp.y, cfg0, exp.num_classes)

    results: List[VariantResult] = []
    input_size = exp.x.shape[1]
    for i, arch in enumerate(exp.archs):
        ckpt_dir = workdir / arch.name
        res = VariantResult(arch=arch.name, config={
            "hidden": list(arch.hidden), "activation": arch.activation,
            "dropout": arch.dropout, "optimizer": arch.optimizer,
            "lr": arch.learning_rate, "wd": arch.weight_decay,
            "scheduler": arch.scheduler, "epochs": arch.epochs,
            "batch_size": arch.batch_size, "seed": arch.seed,
            "grad_clip": arch.grad_clip},
            params=0, train_seconds=0.0, peak_mem_mb=None,
            val_acc=None, val_loss=None, test_acc=None,
            ckpt_dir=str(ckpt_dir))
        try:
            n_params = arch.param_count(input_size, exp.num_classes)
            if n_params > arch.max_params:
                res.status = "failed"
                res.error = (f"param count {n_params} > limit "
                             f"{arch.max_params}")
                results.append(res)
                continue
            res.params = n_params
            mem0 = _rss_mb()
            # seed torch init too — the engine seeds batching but
            # not weight init, so same-seed runs would differ
            import torch
            torch.manual_seed(arch.seed)
            model = arch.build_model(input_size, exp.num_classes)
            out = engine.train(split, arch.train_config(),
                               model=model, ckpt_dir=ckpt_dir)
            res.train_seconds = out["elapsed_s"]
            mem1 = _rss_mb()
            if mem0 is not None and mem1 is not None:
                res.peak_mem_mb = round(mem1 - mem0, 1)
            res.val_acc, res.val_loss = _best_val(out["history"])
            if res.train_seconds > exp.max_train_seconds:
                res.status = "over_budget"
                res.error = (f"train {res.train_seconds}s > budget "
                             f"{exp.max_train_seconds}s")
            # test is evaluated once for the report only; the
            # result never feeds back into selection
            ev = engine.evaluate(out["model"], split,
                                 arch.train_config())
            res.test_acc = ev["test_accuracy"]
        except Exception as e:  # one bad arch must not kill run
            res.status = "failed"
            res.error = f"{type(e).__name__}: {e}"[:300]
        results.append(res)
        if on_progress:
            on_progress(arch.name, i + 1)
    _save_run(exp, results, workdir)
    return results


def _save_run(exp: Experiment, results: List[VariantResult],
              workdir: Path) -> None:
    (workdir / "results.json").write_text(json.dumps({
        "experiment": exp.name, "selection_metric":
        exp.selection_metric, "noise_margin": exp.noise_margin,
        "baseline": exp.baseline,
        "dataset_fingerprint": engine._fingerprint(exp.x, exp.y),
        "variants": [vars(r) for r in results],
        "note": "test_acc is report-only; selection used val_*"},
        indent=2), encoding="utf-8")


@dataclass
class Comparison:
    arch: str
    verdict: str          # improved|regressed|inconclusive|failed
    delta: Optional[float]
    baseline_value: Optional[float]
    value: Optional[float]
    detail: str = ""


def compare(results: List[VariantResult],
            baseline: str,
            metric: str = "val_acc",
            noise_margin: float = NOISE_MARGIN
            ) -> List[Comparison]:
    """Classify each variant vs baseline on the SELECTION metric.

    |delta| <= noise_margin -> inconclusive (noise, not signal).
    Failed variants are reported, not silently dropped."""
    by_name = {r.arch: r for r in results}
    base = by_name.get(baseline)
    if base is None:
        raise ExperimentError(f"baseline {baseline!r} not in results")
    base_val = getattr(base, metric, None)
    out = []
    for r in results:
        if r.status != "completed":
            out.append(Comparison(r.arch, "failed", None,
                                  base_val, None,
                                  r.error or r.status))
            continue
        val = getattr(r, metric, None)
        if base_val is None or val is None:
            out.append(Comparison(r.arch, "inconclusive", None,
                                  base_val, val,
                                  "missing metric"))
            continue
        delta = val - base_val
        # for val_loss lower is better
        better = delta < -noise_margin if metric == "val_loss" \
            else delta > noise_margin
        worse = delta > noise_margin if metric == "val_loss" \
            else delta < -noise_margin
        verdict = ("improved" if better else
                   "regressed" if worse else "inconclusive")
        out.append(Comparison(r.arch, verdict, round(delta, 5),
                              base_val, val))
    return out


def report(results: List[VariantResult],
           comparisons: List[Comparison]) -> str:
    """Human-readable experiment report — what helped, hurt,
    or was inconclusive."""
    lines = ["# Experiment Report", ""]
    lines.append("| arch | params | train_s | val_acc | "
                 "test_acc* | verdict |")
    lines.append("|---|---|---|---|---|---|")
    cmap = {c.arch: c for c in comparisons}
    for r in results:
        c = cmap.get(r.arch)
        verdict = c.verdict if c else "?"
        lines.append(
            f"| {r.arch} | {r.params} | {r.train_seconds:.1f} | "
            f"{r.val_acc if r.val_acc is not None else '—'} | "
            f"{r.test_acc if r.test_acc is not None else '—'} | "
            f"{verdict} |")
    lines += ["", "*test_acc evaluated once on held-out split — "
                  "report-only, never used for selection.*", ""]
    imp = [c.arch for c in comparisons if c.verdict == "improved"]
    reg = [c.arch for c in comparisons if c.verdict == "regressed"]
    inc = [c.arch for c in comparisons
           if c.verdict == "inconclusive"]
    lines.append(f"Improved: {', '.join(imp) or 'none'}")
    lines.append(f"Regressed: {', '.join(reg) or 'none'}")
    lines.append(f"Inconclusive: {', '.join(inc) or 'none'}")
    lines.append("")
    lines.append("Note: single-run deltas within noise margin are "
                 "inconclusive — rerun with different seeds before "
                 "drawing conclusions.")
    return "\n".join(lines)


def promote(result: VariantResult, workdir: Path,
            validated: bool = False,
            note: str = "") -> Dict[str, Any]:
    """Promote an experimental checkpoint — REQUIRES explicit
    validation. Never automatic: experimental models stay under
    DataBase/experiments/ until a human/validator says so."""
    if not validated:
        raise ExperimentError(
            "promotion requires validated=True — experimental "
            "models are not production models by default")
    if result.status != "completed":
        raise ExperimentError(
            f"cannot promote {result.status} variant")
    src = Path(result.ckpt_dir) / "best.pt"
    if not src.exists():
        raise ExperimentError(f"no checkpoint at {src}")
    dest_dir = workdir / "promoted"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{result.arch}.pt"
    dest.write_bytes(src.read_bytes())
    record = {"arch": result.arch, "config": result.config,
              "val_acc": result.val_acc, "test_acc": result.test_acc,
              "promoted_from": str(src), "note": note,
              "validated": True}
    (dest_dir / f"{result.arch}.promotion.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8")
    return record
