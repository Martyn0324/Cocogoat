"""Helpers shared by the task entry points (config overrides, data, evaluation)."""

from __future__ import annotations

import dataclasses
import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

LOCAL_CACHE = Path("/content/cache") if Path("/content").exists() else Path.home() / ".cache" / "cocogoat"
DRIVE_ROOT = Path("/content/drive/MyDrive/Cocogoat")
USER_DATA = Path("/content/drive/MyDrive/Python/Projects/GANs")


def apply_overrides(cfg: Any, overrides: dict) -> Any:
    """Recursively apply a dict of overrides onto (nested) dataclasses."""
    for k, v in overrides.items():
        if not hasattr(cfg, k):
            raise KeyError(f"unknown config key {k!r} for {type(cfg).__name__}")
        cur = getattr(cfg, k)
        if dataclasses.is_dataclass(cur) and isinstance(v, dict):
            apply_overrides(cur, v)
        else:
            if isinstance(cur, tuple) and isinstance(v, list):
                v = tuple(v)
            setattr(cfg, k, v)
    return cfg


def parse_override(s: str | None) -> dict:
    return json.loads(s) if s else {}


def fresh_smoke_run(path: str | Path, root: str | Path | None = None) -> None:
    """Smoke tests start from scratch: delete a previous smoke run (only folders named ``*_smoke``)."""
    p = Path(path)
    if Path(root if root is not None else p).name.endswith("_smoke") and p.exists():
        shutil.rmtree(p)
        print(f"smoke test: removed the previous smoke run in {p}", flush=True)


def rotate_old_error(run_dir: Path) -> None:
    err = Path(run_dir) / "error.txt"
    if err.exists():
        err.rename(Path(run_dir) / f"error_{time.strftime('%Y%m%d_%H%M%S')}.txt")


class RandomFeatures(torch.nn.Module):
    """Deterministic random-projection 'feature extractor' - ONLY for CPU smoke tests."""

    def __init__(self, dim: int = 64, seed: int = 0):
        super().__init__()
        self.dim = dim
        self.seed = seed
        self.proj = None

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.adaptive_avg_pool2d(x.float(), 8).flatten(1)
        if self.proj is None or self.proj.shape[0] != x.shape[1]:
            g = torch.Generator().manual_seed(self.seed)
            self.proj = torch.randn(x.shape[1], self.dim, generator=g).to(x.device)
        return torch.tanh(x @ self.proj.to(x.device))


def make_feature_fn(kind: str, device: torch.device) -> Callable[[torch.Tensor], torch.Tensor]:
    if kind == "inception":
        from cocogoat.metrics import InceptionFeatures

        return InceptionFeatures(device)
    if kind == "random":
        return RandomFeatures().to(device)
    raise ValueError(kind)


class StepProfiler:
    """Profiles a few training steps of each phase with torch.profiler, for finding slow ops on the real GPU.

    Call step(phase) at the start of every training step and close() after the loop. The first `steps` steps of
    each phase after `skip` warm-up steps (e.g. "critic_off", "critic_on") are profiled; the table of their ops,
    sorted by self device time on CUDA (self CPU time otherwise), goes to profile_<phase>.txt in `out_dir`.
    steps = 0 turns it off. It times the steps it profiles (profiling adds some overhead to those steps).
    The default skip of 8 steps covers two cycles of a critic's R1/R2 pass (every 4 steps), so cuDNN's autotuning
    of new shapes happens before the profiled steps."""

    def __init__(self, out_dir: Path, steps: int, device: torch.device, skip: int = 8, rows: int = 40):
        self.out_dir, self.steps, self.device, self.skip, self.rows = Path(out_dir), steps, device, skip, rows
        self.seen: dict[str, int] = {}
        self.prof, self.phase, self.t0 = None, None, 0.0

    def step(self, phase: str) -> None:
        if not self.steps:
            return
        if self.prof is not None and phase != self.phase:
            self.close()
        n = self.seen.get(phase, 0)  # steps of this phase already run
        if self.prof is not None and n == self.skip + self.steps:
            self.close()
        self.seen[phase] = n + 1
        if n == self.skip and self.prof is None:
            from torch.profiler import ProfilerActivity, profile

            acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if self.device.type == "cuda" else [])
            self._sync()
            self.prof, self.phase, self.t0 = profile(activities=acts), phase, time.time()
            self.prof.start()

    def close(self) -> None:
        """Stop the open window, if any, and write its table (after the last profiled step has run)."""
        if self.prof is None:
            return
        self._sync()
        done = max(1, self.seen[self.phase] - self.skip)  # profiled steps: a phase can end before `steps`
        ms = (time.time() - self.t0) / done * 1000
        self.prof.stop()
        key = "self_device_time_total" if self.device.type == "cuda" else "self_cpu_time_total"
        table = self.prof.key_averages().table(sort_by=key, row_limit=self.rows)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / f"profile_{self.phase}.txt").write_text(
            f"{done} step{'s' * (done != 1)} of phase '{self.phase}' after {self.skip} warm-up steps: {ms:.1f} ms per step "
            f"(profiled), sorted by {key}\n\n{table}\n")
        self.prof = None

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize()


def eval_judge(name: str, smoke: bool, device: torch.device):
    """The evaluation CLIP (the "judge", a different model from the conditioning one) and an image-feature
    function for Frechet distances in its embedding space (L2-normalised embeddings).

    Inception features were trained on ImageNet labels, and FID can be lowered through ImageNet class information
    without better images, most on domains ImageNet has no class for, such as faces; CLIP never saw ImageNet, so
    a FID gain should show here too (Kynkaanniemi et al., "The Role of ImageNet Classes in Frechet Inception
    Distance", ICLR 2023, arXiv 2203.06026). Smoke runs load no CLIP: no judge, and random stand-in features."""
    if smoke:
        stand_in = RandomFeatures(dim=32, seed=1).to(device)
        return None, lambda x: torch.nn.functional.normalize(stand_in(x), dim=-1)
    from cocogoat.models.pretrained import CLIPEncoder

    judge = CLIPEncoder(name, device)
    return judge, judge.encode_images


def sample_labels(prior: torch.Tensor | None, n: int, device: torch.device) -> torch.Tensor | None:
    if prior is None:
        return None
    return torch.multinomial(prior.to(device), n, replacement=True)


def summarize_metrics_md(title: str, metrics: dict, extra: list[str] | None = None) -> str:
    lines = [f"# {title}", "", "| metric | value |", "|---|---|"]
    for k, v in metrics.items():
        if isinstance(v, float):
            v = f"{v:.4g}"
        lines.append(f"| {k} | {v} |")
    if extra:
        lines += [""] + extra
    return "\n".join(lines) + "\n"


def np_load_or(path: Path, fn: Callable[[], np.ndarray]) -> np.ndarray:
    if path.exists():
        return np.load(path)
    arr = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    return arr


def resume_or_skip(rd, requested_hours: float, force: bool = False) -> bool:
    """True if the stage should be skipped.

    A stage marked DONE is re-opened (DONE removed) when a *larger* time budget is requested,
    so ``--hours`` can be raised to continue training; ``--force`` always re-opens it.
    """
    if not rd.done:
        return False
    import json as _json

    try:
        done_info = _json.loads((rd.path / "DONE").read_text() or "{}")
    except ValueError:
        done_info = {}
    trained_budget = float(done_info.get("budget_hours", 0.0) or 0.0)
    if force or requested_hours > trained_budget + 1e-6:
        rd.print(f"re-opening finished stage (trained budget {trained_budget} h -> requested {requested_hours} h)")
        (rd.path / "DONE").unlink()
        return False
    rd.print("stage already DONE (raise --hours to continue training, or use --force)")
    return True


def _fits(module, saved: dict) -> bool:
    """True if a module's state_dict has exactly the saved keys and tensor shapes; for an optimizer, the checks its
    load_state_dict makes: as many parameter groups, each with as many parameters (other objects: checked on load)."""
    if isinstance(module, torch.optim.Optimizer):
        own, theirs = module.param_groups, saved.get("param_groups", [])
        return len(own) == len(theirs) and all(len(a["params"]) == len(b["params"]) for a, b in zip(own, theirs))
    if not isinstance(module, torch.nn.Module):
        return True
    own = module.state_dict()
    return set(own) == set(saved) and all(own[k].shape == getattr(saved[k], "shape", own[k].shape) for k in own)


def load_compatible(rd, modules: dict, state: dict | None) -> bool:
    """Load state_dicts; if shapes/keys no longer match the current architecture, archive the
    checkpoint and return False (caller starts fresh).

    The modules are checked before anything is loaded: a strict load_state_dict copies the matching tensors before
    it raises on the rest, which would leave a fresh start half-loaded (e.g. an old encoder with a new decoder)."""
    if state is None:
        return False
    reason = "keys or shapes differ"
    try:
        if all(name in state and _fits(module, state[name]) for name, module in modules.items()):
            for name, module in modules.items():
                module.load_state_dict(state[name])
            return True
    except (RuntimeError, KeyError, ValueError) as exc:  # e.g. an optimizer whose groups changed
        reason = type(exc).__name__
    stamp = time.strftime("%Y%m%d_%H%M%S")
    src = rd.path / "ckpt" / "latest.pt"
    if src.exists():
        src.rename(rd.path / "ckpt" / f"incompatible_{stamp}.pt")
    rd.print(f"checkpoint does not match the current architecture ({reason}); "
             f"archived as ckpt/incompatible_{stamp}.pt and starting fresh")
    return False
