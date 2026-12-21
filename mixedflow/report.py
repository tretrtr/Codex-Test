"""Build a self-contained experiment viewer with no browser or network dependency."""

import json
from pathlib import Path

from .config import Config


def render(cfg: Config, metrics, forecasts, truth, limit=12):
    def rows(out):
        return {k: v[:limit].round(3).astype(float).round(3).tolist() for k, v in out.items()}

    payload = {
        "metrics": metrics,
        "history": cfg.sim.history,
        "agents": cfg.sim.agents,
        "truth": rows(truth),
        "forecast": rows(forecasts["conditioned"]),
        "baseline": rows(forecasts["history_only"]),
    }
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    html = template.replace("/*EXPERIMENT_DATA*/", encoded)
    (cfg.out / "report.html").write_text(html, encoding="utf-8")
