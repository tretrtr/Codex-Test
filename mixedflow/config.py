"""Small, explicit experiment configs. All paths remain relocatable."""

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def positive(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class Simulation:
    agents: int
    history: int
    horizon: int
    request_delays: tuple[int, ...]
    jam_threshold: int

    def __post_init__(self):
        for field in ("agents", "history", "horizon", "jam_threshold"):
            positive(field, getattr(self, field))
        if self.agents < 3 or self.jam_threshold > self.agents:
            raise ValueError("Need >=3 background agents and a feasible congestion threshold")
        ds = tuple(self.request_delays)
        if (
            any(type(x) is not int for x in ds)
            or sorted(set(ds)) != list(ds)
            or not ds
            or ds[0] != 0
            or ds[-1] != self.horizon
        ):
            raise ValueError("request_delays must increase from 0 to horizon (wait)")
        object.__setattr__(self, "request_delays", ds)


@dataclass(frozen=True)
class Splits:
    train: int
    val: int
    test: int

    def __post_init__(self):
        for name, value in asdict(self).items():
            positive(name, value)


@dataclass(frozen=True)
class Training:
    hidden: int
    epochs: int
    batch_size: int
    lr: float

    def __post_init__(self):
        for name in ("hidden", "epochs", "batch_size"):
            positive(name, getattr(self, name))
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be positive and finite")


@dataclass(frozen=True)
class Config:
    seed: int
    device: str
    cpu_threads: int
    run_dir: str
    sim: Simulation
    data: Splits
    training: Training

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        if self.device not in ("cpu", "cuda", "auto"):
            raise ValueError("device must be cpu, cuda or auto")
        positive("cpu_threads", self.cpu_threads)
        if not isinstance(self.run_dir, str) or not self.run_dir.strip():
            raise ValueError("run_dir must be a non-empty path")

    @property
    def out(self):
        return ROOT / self.run_dir


def load_config(path: Path) -> Config:
    with path.open(encoding="utf-8") as fh:
        settings = yaml.safe_load(fh)
    return Config(
        sim=Simulation(**settings.pop("sim")),
        data=Splits(**settings.pop("data")),
        training=Training(**settings.pop("training")),
        **settings,
    )
