"""Split by scenario; keep all action branches together in every batch."""

import json
from dataclasses import asdict

import numpy as np

from .config import Config, Simulation
from .sim import ARMS, FEATURES, draw_tape, rollout

SPLITS = ("train", "val", "test")
FORMAT = 1


def scenario(sim: Simulation, seed: int, split: str, index: int) -> dict[str, np.ndarray]:
    tape = draw_tape(sim, (seed, SPLITS.index(split), index))
    traces = [rollout(sim, tape, d) for d in sim.request_delays]
    h = sim.history
    past = traces[0].observations[:h]
    if any(not np.array_equal(trace.observations[:h], past) for trace in traces[1:]):
        raise RuntimeError("Branches of a paired scenario have different histories")
    return {
        "history": past.copy(),
        "arrivals": traces[0].observations[h:, :, 5],
        "queue": np.stack([trace.queue[h:] for trace in traces]),
        "flow": np.stack([trace.admitted[h:] for trace in traces]),
    }


def build_split(cfg: Config, split: str) -> dict[str, np.ndarray]:
    count = getattr(cfg.data, split)
    arrays = {}
    for idx in range(count):
        example = scenario(cfg.sim, cfg.seed, split, idx)
        if not arrays:
            arrays = {k: np.empty((count, *v.shape), np.float32) for k, v in example.items()}
        for k, v in example.items():
            arrays[k][idx] = v
    return arrays


def signature(cfg: Config) -> str:
    return json.dumps(
        dict(
            schema=FORMAT,
            seed=cfg.seed,
            sim=asdict(cfg.sim),
            splits=asdict(cfg.data),
            arms=ARMS,
            features=FEATURES,
        ),
        sort_keys=True,
    )


def get_split(cfg: Config, split: str) -> dict[str, np.ndarray]:
    """Materialize a portable cache. Never mix simulations in a run directory."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split}")
    folder = cfg.out / "data"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"{split}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["metadata"]) != signature(cfg):
                raise ValueError(f"{path} has a different experiment. Use a new --out directory.")
            return {k: archive[k] for k in ("history", "arrivals", "queue", "flow")}
    data = build_split(cfg, split)
    tmp = folder / f"{split}.tmp.npz"
    np.savez_compressed(tmp, metadata=signature(cfg), **data)
    tmp.replace(path)
    print(f"{split}: {len(data['history'])} paired scenes -> {path}", flush=True)
    return data


def example_input(cfg: Config, index: int) -> dict:
    """A simulator-free inference request contains no labels or realized ego motion."""
    if not 0 <= index < cfg.data.test:
        raise ValueError("index must refer to a test scene")
    x = get_split(cfg, "test")["history"][index]
    return {"history": x.tolist(), "request_delays": list(cfg.sim.request_delays)}


def parse_request(request: dict, sim: Simulation) -> tuple[np.ndarray, list[int]]:
    if set(request) != {"history", "request_delays"}:
        raise ValueError("Expected only history and request_delays")
    arr = np.asarray(request["history"], dtype=np.float32)
    if arr.shape != (sim.history, len(ARMS), len(FEATURES)):
        raise ValueError(f"Expected history [{sim.history}, {len(ARMS)}, {len(FEATURES)}]")
    if not np.isfinite(arr).all() or (arr < 0).any():
        raise ValueError("History must be finite and nonnegative")
    delays = request["request_delays"]
    if (
        not isinstance(delays, list)
        or not delays
        or any(type(d) is not int or not 0 <= d <= sim.horizon for d in delays)
    ):
        raise ValueError("Provide one or more integer delays in [0, horizon]")
    return arr, delays
