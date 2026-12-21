"""Action-conditioned prediction of regional counts, crossings and congestion."""

import torch
import torch.nn.functional as F
from torch import nn

from .sim import FEATURES, N


def conserve(initial, arrivals, offered):
    """Reflect net demand at zero, without banking unused past capacity.

    Parameters have shapes B×1×1×N, B×1×T×N and B×P×T×N. Equivalent
    to q[t+1] = relu(q[t] + arrivals[t] - offered[t]) but vectorized.
    """
    net = initial + (arrivals - offered).cumsum(2)
    unused = (-net).clamp_min(0).cummax(2).values
    queue = net + unused
    flow = offered - torch.diff(unused, dim=2, prepend=torch.zeros_like(unused[:, :, :1]))
    return queue, flow.clamp_min(0)


class JunctionForecaster(nn.Module):
    """A star graph: four approaches exchange messages through a shared junction.

    Forward takes B×history×4×9 observations and a vector of P request times.
    All forecasts exclude the ego vehicle. No future traffic labels are inputs.
    """

    def __init__(self, hidden: int, horizon: int, threshold: int, conditioned: bool):
        super().__init__()
        self.conditioned = conditioned
        self.threshold = threshold
        self.horizon = horizon
        self.register_buffer("scale", torch.tensor([3, 2, 2, 2, 3, 2, 1, 6, 1.0]))
        self.history = nn.GRU(len(FEATURES), hidden, batch_first=True)
        self.to_center = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU())
        self.to_arm = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.Tanh())
        self.arrival = nn.Linear(hidden, horizon)
        self.decoder = nn.GRU(3, hidden, batch_first=True)
        self.gate = nn.Linear(hidden, 1)
        self.blocked = nn.Sequential(nn.Linear(hidden + 1, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        nn.init.constant_(self.arrival.bias, -1.6)
        nn.init.constant_(self.gate.bias, -1.2)

    def forward(self, history, delays):
        b, past, n, channels = history.shape
        p, t = delays.numel(), self.horizon
        nodes = (history / self.scale).transpose(1, 2).reshape(b * n, past, channels)
        _, encoded = self.history(nodes)
        arms = encoded[0].reshape(b, n, -1)
        center = self.to_center(arms).mean(1, keepdim=True)
        z = self.to_arm(torch.cat((arms, center.expand_as(arms)), -1))

        # Background arrivals are exogenous in this simulator, shared by plans.
        arrivals = F.softplus(self.arrival(z)).transpose(1, 2)[:, None]
        # Only the current and earlier intent can influence the current step.
        # An identical ablation network sees zero intent, even during training.
        tick = torch.arange(t, device=history.device)
        age = tick[None] - delays[:, None]
        pulse = (age == 0) & self.conditioned
        requested = (age >= 0) & self.conditioned
        plan = torch.stack([tick.expand(p, -1) / t, pulse, requested], -1)
        features = plan[None, :, None].expand(b, p, n, t, 3).reshape(b * p * n, t, 3)
        state = z[:, None].expand(b, p, n, -1).reshape(1, b * p * n, -1).contiguous()
        decoded, _ = self.decoder(features, state)
        decoded = decoded.view(b, p, n, t, -1).transpose(2, 3)

        # One shared conflict zone. The extra softmax category is no admission.
        logits = self.gate(decoded).squeeze(-1)
        offered = F.pad(logits, (0, 1)).softmax(-1)[..., :N]
        initial = history[:, -1, :, :3].sum(-1)[:, None, None]
        queue, flow = conserve(initial, arrivals, offered)
        gap = queue.sum(-1, keepdim=True) - self.threshold + 0.5
        jam_logits = self.blocked(torch.cat((decoded.mean(-2), gap), -1)).squeeze(-1)
        return {"queue": queue, "flow": flow, "arrivals": arrivals[:, 0], "logits": jam_logits}


def objective(pred, batch, threshold):
    """Learn absolute evolution and within-scene differences vs. waiting."""
    q, actual = pred["queue"], batch["queue"]
    total, truth = q.sum(-1), actual.sum(-1)
    delta = total[:, :-1] - total[:, -1:]
    delta_truth = truth[:, :-1] - truth[:, -1:]
    return (
        F.smooth_l1_loss(q, actual)
        + 0.60 * F.smooth_l1_loss(total, truth)
        + 0.40 * F.smooth_l1_loss(delta, delta_truth)
        + 0.50 * F.smooth_l1_loss(pred["flow"].cumsum(2), batch["flow"].cumsum(2))
        + 0.25 * F.mse_loss(pred["arrivals"], batch["arrivals"])
        + 0.30 * F.binary_cross_entropy_with_logits(pred["logits"], (truth >= threshold).float())
    )
