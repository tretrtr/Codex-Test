"""A discrete-event four-arm junction. One tick = one second.

Only a requested arrival time is imposed on the ego AGV. Crossing permission
depends on the competing queues. No future response is a model input.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

from .config import Simulation

ARMS = ("north", "east", "south", "west")
KINDS = ("person", "forklift", "agv")
FEATURES = (
    "person",
    "forklift",
    "agv",
    "near",
    "far",
    "arrivals",
    "admitted",
    "head_wait",
    "busy_after_tick",
)
# Positive time in the common conflict zone, in whole ticks.
CROSS_TIME = (1, 2, 2)
EGO_TIME = 3
EGO = -2
EMPTY = -1
N = len(ARMS)


@dataclass(frozen=True)
class Tape:
    """Pre-sampled demand and private reactions, shared by every plan."""

    kind: np.ndarray
    arm: np.ndarray
    arrival: np.ndarray
    near_far: np.ndarray
    priority: np.ndarray
    yield_draw: np.ndarray


def draw_tape(sim: Simulation, seed: tuple[int, ...]) -> Tape:
    rng = np.random.default_rng(seed)
    count, steps = sim.agents, sim.history + sim.horizon
    kind = rng.choice(3, count, p=(0.52, 0.25, 0.23))
    kind[:3] = rng.permutation(3)
    arm = rng.choice(N, count, p=rng.dirichlet(np.full(N, 3.0)))
    # Vary the demand per scenario. Some participants may arrive after our horizon.
    start = rng.integers(-2, steps + rng.integers(-2, 10), count)
    distance = rng.integers(2, 5, count)
    step_chance = np.array([0.73, 0.93, 0.88])[kind]
    moves = rng.random((steps, count)) < step_chance
    near_far = np.zeros((steps, N, 2), np.float32)
    arrival = np.full(count, steps)
    for t in range(steps):
        active = (start <= t) & (distance > 0)
        distance[active & moves[t]] -= 1
        arrival[active & (distance == 0)] = t
        approaching = active & (distance > 0)
        np.add.at(near_far[t], (arm[approaching], (distance[approaching] > 1).astype(int)), 1)

    # Noise is indexed by (tick, agent), never by random call order during rollout.
    return Tape(
        kind, arm, arrival, near_far, rng.random((steps, count)), rng.random((steps, count))
    )


@dataclass(frozen=True)
class Trace:
    # Rows are snapshots taken AFTER admission, before the next tick.
    observations: np.ndarray  # [time, arm, feature], excludes ego
    occupant: np.ndarray  # agent index, EMPTY or EGO, for auditing only

    @property
    def queue(self):
        return self.observations[..., :3].sum(-1)

    @property
    def admitted(self):
        return self.observations[..., FEATURES.index("admitted")]


def rollout(sim: Simulation, tape: Tape, delay: int) -> Trace:
    """Replay one exogenous ego request. Unserved requests remain pending."""
    if type(delay) is not int or not 0 <= delay <= sim.horizon:
        raise ValueError("delay must be an integer inside [0, horizon]")
    request_at = sim.history + delay
    steps = sim.history + sim.horizon
    obs = np.zeros((steps, N, len(FEATURES)), np.float32)
    obs[:, :, 3:5] = tape.near_far
    occupants = np.full(steps, EMPTY, np.int32)
    queues = [deque() for _ in ARMS]
    counts = np.zeros((N, 3), np.int32)
    remaining, current, served = 0, EMPTY, False
    for t in range(steps):
        for i in np.flatnonzero(tape.arrival == t):
            a = tape.arm[i]
            queues[a].append(i)
            counts[a, tape.kind[i]] += 1
            obs[t, a, 5] += 1

        if remaining == 0:
            heads = [q[0] for q in queues if q]
            # Within a lane: FIFO. Between lanes: age plus individual reaction noise.
            lead = max(
                heads, key=lambda i: t - tape.arrival[i] + 1.6 * tape.priority[t, i], default=EMPTY
            )
            requesting = t >= request_at and not served
            enter = requesting
            if requesting and lead != EMPTY:
                # A person, manual forklift or background AGV may yield differently.
                chance = (0.40, 0.61, 0.78)[tape.kind[lead]] + 0.20 * (t - request_at)
                enter = tape.yield_draw[t, lead] < min(chance, 1.0)
            if enter:
                current, remaining, served = EGO, EGO_TIME, True
            elif lead != EMPTY:
                a, k = tape.arm[lead], tape.kind[lead]
                queues[a].popleft()
                counts[a, k] -= 1
                obs[t, a, 6] = 1
                current, remaining = lead, CROSS_TIME[k]
            else:
                current = EMPTY

        occupants[t] = current
        remaining = max(0, remaining - 1)
        obs[t, :, :3] = counts
        for a, q in enumerate(queues):
            if q:
                obs[t, a, 7] = t - tape.arrival[q[0]]
        if current >= 0:
            obs[t, tape.arm[current], 8] = remaining
    return Trace(obs, occupants)
