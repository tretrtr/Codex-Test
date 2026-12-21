"""Forecast from observations only. Supervision is used after prediction."""

from dataclasses import replace

import numpy as np
import torch

from .data import build_split, get_split, parse_request
from .sim import ARMS
from .train import VARIANTS, load_best, save_json


@torch.inference_mode()
def forecast(model, history, delays, device, batch_size=128):
    plans = torch.tensor(delays, dtype=torch.long, device=device)
    results = []
    for h in torch.from_numpy(history).split(batch_size):
        out = model(h.to(device), plans)
        batch = {
            "queue": out["queue"],
            "admitted": out["flow"].sum(-1).cumsum(-1),
            "jam": out["logits"].sigmoid(),
        }
        results.append({k: v.cpu().numpy() for k, v in batch.items()})
    return {k: np.concatenate([row[k] for row in results]) for k in results[0]}


def predict(cfg, request, device):
    """Evaluate supplied plans without access to a simulator or future trajectories."""
    history, delays = parse_request(request, cfg.sim)
    model = load_best(cfg, "conditioned", device)
    out = forecast(model, history[None], delays, device)
    return {
        "arm_order": list(ARMS),
        "seconds": list(range(1, cfg.sim.horizon + 1)),
        "jam_threshold": cfg.sim.jam_threshold,
        "predictions": [
            {
                "request_after_s": delay,
                "queue_by_arm": out["queue"][0, i].tolist(),
                "queue_total": out["queue"][0, i].sum(-1).tolist(),
                "cumulative_admitted": out["admitted"][0, i].tolist(),
                "jam_probability": out["jam"][0, i].tolist(),
            }
            for i, delay in enumerate(delays)
        ],
    }


def differences(total):
    """Earlier requests minus waiting through the entire horizon."""
    return total[:, :-1] - total[:, -1:]


def probe(cfg, device, delays):
    """Hold test histories fixed and replay request times absent from training."""
    trained = cfg.sim.request_delays
    if not delays or any(d in trained or not 0 < d < cfg.sim.horizon for d in delays):
        raise ValueError(f"Use delays inside the horizon and outside {trained}")
    unseen = sorted(set(delays))
    plans = [0, *unseen, cfg.sim.horizon]
    sim = replace(cfg.sim, request_delays=tuple(plans))
    audit = build_split(replace(cfg, sim=sim), "test")
    if not np.array_equal(audit["history"], get_split(cfg, "test")["history"]):
        raise RuntimeError("Expected the same historical observations")
    actual = audit["queue"].sum(-1)
    result = {
        "trained_delays": list(trained),
        "unseen_delays": unseen,
        "test_scenes": len(actual),
        "models": {},
    }
    for name in VARIANTS:
        model = load_best(cfg, name, device)
        pred = forecast(model, audit["history"], plans, device, cfg.training.batch_size)
        q = pred["queue"].sum(-1)
        delta_err = np.abs(differences(q) - differences(actual))
        result["models"][name] = {
            "total_queue_mae": float(np.abs(q[:, 1:-1] - actual[:, 1:-1]).mean()),
            "post_request_delta_mae": {
                str(d): float(delta_err[:, i, d:].mean()) for i, d in enumerate(unseen, 1)
            },
        }
    save_json(cfg.out / "probe.json", result)
    for name, v in result["models"].items():
        print(f"{name}: queue MAE at held-out request times = {v['total_queue_mae']:.4f}")
    return result


def score(pred, actual):
    predicted = pred["queue"].sum(-1)
    truth = actual["queue"].sum(-1)
    return {
        "total_queue_mae": np.abs(predicted - truth).mean((1, 2)),
        "arm_queue_mae": np.abs(pred["queue"] - actual["queue"]).mean((1, 2, 3)),
        "admitted_mae": np.abs(pred["admitted"] - actual["admitted"]).mean((1, 2)),
        "jam_brier": ((pred["jam"] - actual["jam"]) ** 2).mean((1, 2)),
        "delta_queue_mae": np.abs(differences(predicted) - differences(truth)).mean((1, 2)),
    }


def improvement_interval(before, after, seed):
    """Resample independent scenes, never individual timesteps or action branches."""
    gain = before - after
    rng = np.random.default_rng(seed)
    ix = rng.integers(len(gain), size=(2000, len(gain)))
    lo, hi = np.quantile(gain[ix].mean(1), [0.025, 0.975])
    return {"mean": float(gain.mean()), "ci95": [float(lo), float(hi)]}


def evaluate(cfg, device, split="test"):
    if split not in ("val", "test"):
        raise ValueError("Use val or test for evaluation")
    data = get_split(cfg, split)
    truth = {
        "queue": data["queue"],
        "admitted": data["flow"].sum(-1).cumsum(-1),
        "jam": (data["queue"].sum(-1) >= cfg.sim.jam_threshold).astype(np.float32),
    }
    predictions, scores, summary = {}, {}, {}
    for name in VARIANTS:
        model = load_best(cfg, name, device)
        y = forecast(
            model, data["history"], cfg.sim.request_delays, device, cfg.training.batch_size
        )
        predictions[name] = y
        scores[name] = score(y, truth)
        summary[name] = {k: float(v.mean()) for k, v in scores[name].items()}
        summary[name]["queue_mae_by_second"] = (
            np.abs(y["queue"].sum(-1) - truth["queue"].sum(-1)).mean((0, 1)).tolist()
        )

    # A stronger sanity check: is a constant plan-specific mean effect sufficient?
    train_effect = differences(get_split(cfg, "train")["queue"].sum(-1)).mean(0)
    naive = np.abs(differences(data["queue"].sum(-1)) - train_effect).mean((1, 2))
    paired = scores["conditioned"]["delta_queue_mae"]
    metrics = {
        "split": split,
        "scenes": len(paired),
        "seed": cfg.seed,
        "request_delays": list(cfg.sim.request_delays),
        "jam_threshold": cfg.sim.jam_threshold,
        "observed_jam_fraction": float(truth["jam"].mean()),
        "models": summary,
        "mean_effect_delta_mae": float(naive.mean()),
        "gain_vs_history_only": {
            m: improvement_interval(scores["history_only"][m], v, cfg.seed)
            for m, v in scores["conditioned"].items()
        },
        "delta_gain_vs_mean_effect": improvement_interval(naive, paired, cfg.seed),
    }
    save_json(cfg.out / f"{split}_metrics.json", metrics)
    print(f"{split} | {len(paired)} paired scenes | lower is better")
    print(f"{'variant':<16} {'queue':>8} {'admitted':>10} {'Brier':>9} {'delta':>9}")
    for name, row in summary.items():
        print(
            f"{name:<16} {row['total_queue_mae']:8.4f} {row['admitted_mae']:10.4f}"
            f" {row['jam_brier']:9.4f} {row['delta_queue_mae']:9.4f}"
        )
    print(f"train mean effect{'':>29} {naive.mean():9.4f}")
    return metrics, predictions, truth
