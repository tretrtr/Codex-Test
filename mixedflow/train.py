"""Training and portable epoch checkpoints for the paired experiment."""

import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch
import yaml
from torch.nn.utils import clip_grad_norm_

from .config import Config
from .data import get_split, signature
from .model import JunctionForecaster, objective

VARIANTS = ("conditioned", "history_only")


def prepare(cfg: Config):
    torch.set_num_threads(cfg.cpu_threads)
    device = cfg.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA, but PyTorch cannot use it. Try --device cpu.")
    return torch.device(device)


def save_json(path: Path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def build_model(cfg, variant, device):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant}")
    return JunctionForecaster(
        cfg.training.hidden, cfg.sim.horizon, cfg.sim.jam_threshold, variant == "conditioned"
    ).to(device)


def read_checkpoint(path, cfg, variant):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        checkpoint["signature"] != signature(cfg)
        or checkpoint["variant"] != variant
        or checkpoint["hidden"] != cfg.training.hidden
    ):
        raise ValueError("Checkpoint and configuration differ. Use the original config.")
    return checkpoint


def load_best(cfg, variant, device):
    model = build_model(cfg, variant, device)
    state = read_checkpoint(cfg.out / variant / "best.pt", cfg, variant)
    model.load_state_dict(state["model"])
    return model.eval()


def _save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def _epoch(model, arrays, cfg, device, epoch, optimizer=None):
    training = optimizer is not None
    model.train(training)
    n = len(arrays["queue"])
    # Each shuffle is a pure function of the epoch. Branches are never split.
    rng = torch.Generator().manual_seed(cfg.seed + epoch)
    order = torch.randperm(n, generator=rng) if training else torch.arange(n)
    delays = torch.tensor(cfg.sim.request_delays, device=device)
    summed = torch.zeros((), device=device)
    with torch.set_grad_enabled(training):
        for idx in order.split(cfg.training.batch_size):
            batch = {k: x.index_select(0, idx).to(device) for k, x in arrays.items()}
            pred = model(batch["history"], delays)
            loss = objective(pred, batch, cfg.sim.jam_threshold)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
                optimizer.step()
            summed += loss.detach() * len(idx)
    return summed.item() / n


def fit(cfg: Config, device: torch.device, resume=False):
    cfg.out.mkdir(parents=True, exist_ok=True)
    for variant in VARIANTS:
        if (cfg.out / variant / "last.pt").exists() and not resume:
            raise FileExistsError(f"Existing run in {cfg.out}. Use --resume or a new --out.")
    train, val = [
        {k: torch.from_numpy(x) for k, x in get_split(cfg, split).items()}
        for split in ("train", "val")
    ]
    for variant in VARIANTS:
        folder = cfg.out / variant
        folder.mkdir(exist_ok=True)
        torch.manual_seed(cfg.seed)
        model = build_model(cfg, variant, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.training.lr)
        last = folder / "last.pt"
        settings = {
            "signature": signature(cfg),
            "hidden": cfg.training.hidden,
            "variant": variant,
            "batch_size": cfg.training.batch_size,
            "lr": cfg.training.lr,
        }
        log, best = [], float("inf")
        if resume and last.exists():
            prev = read_checkpoint(last, cfg, variant)
            if any(prev[k] != v for k, v in settings.items()):
                raise ValueError("Keep lr and batch_size unchanged for exact resume")
            log, best = prev["log"], prev["best"]
            if len(log) > cfg.training.epochs:
                raise ValueError("Epoch limit is below checkpoint epoch")
            model.load_state_dict(prev["model"])
            optimizer.load_state_dict(prev["optimizer"])
            if not (folder / "best.pt").exists():
                raise FileNotFoundError("Resume requires both best.pt and last.pt")
        print(
            f"{variant} | {device} | {sum(p.numel() for p in model.parameters()):,} parameters"
            f" | completed {len(log)}/{cfg.training.epochs}",
            flush=True,
        )
        for epoch in range(len(log) + 1, cfg.training.epochs + 1):
            tick = perf_counter()
            train_loss = _epoch(model, train, cfg, device, epoch, optimizer)
            val_loss = _epoch(model, val, cfg, device, epoch)
            log.append(dict(epoch=epoch, train=train_loss, val=val_loss))
            state = dict(settings, model=model.state_dict(), epoch=epoch)
            if val_loss < best:
                best = val_loss
                _save(folder / "best.pt", state)
            _save(last, dict(state, log=log, best=best, optimizer=optimizer.state_dict()))
            save_json(folder / "loss.json", log)
            if epoch == 1 or epoch % 5 == 0 or epoch == cfg.training.epochs:
                print(
                    f"  {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}"
                    f"  {perf_counter() - tick:.2f}s",
                    flush=True,
                )
    (cfg.out / "config.yaml").write_text(
        yaml.safe_dump(asdict(cfg), sort_keys=False), encoding="utf-8"
    )
