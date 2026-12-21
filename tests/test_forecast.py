import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from mixedflow.__main__ import main
from mixedflow.config import ROOT, load_config
from mixedflow.data import build_split
from mixedflow.evaluate import forecast
from mixedflow.model import conserve
from mixedflow.train import VARIANTS, build_model, fit, load_best, prepare

SMOKE = ROOT / "configs/smoke.yaml"
CFG = load_config(SMOKE)


def test_capacity_cannot_be_saved_or_create_negative_queues():
    x = torch.tensor
    q, f = conserve(x([[[[0.0]]]]), x([[[[0.0], [1.0], [0.0]]]]), x([[[[1.0], [0.0], [0.4]]]]))
    torch.testing.assert_close(q.flatten(), x([0.0, 1.0, 0.6]))
    torch.testing.assert_close(f.flatten(), x([0.0, 0.0, 0.4]))


def test_graph_symmetry_conservation_and_no_peeking():
    device = prepare(CFG)
    torch.manual_seed(42)
    test = build_split(CFG, "test")
    x = torch.from_numpy(test["history"])
    m = build_model(CFG, "conditioned", device).eval()
    ds = torch.tensor(CFG.sim.request_delays)
    out = m(x, ds)
    assert (out["queue"] >= 0).all() and (out["flow"] >= 0).all()
    assert (out["flow"].sum(-1) <= 1.00001).all()
    balance = x[:, -1, :, :3].sum(-1)[:, None, None] + (
        out["arrivals"][:, None] - out["flow"]
    ).cumsum(2)
    torch.testing.assert_close(balance, out["queue"], atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(out["queue"][:, 1, :4], out["queue"][:, 2, :4])
    torch.testing.assert_close(out["logits"][:, 1, :4], out["logits"][:, 2, :4])
    perm = [2, 0, 3, 1]
    other = m(x[:, :, perm], ds)
    torch.testing.assert_close(other["queue"], out["queue"][..., perm])
    torch.testing.assert_close(other["logits"], out["logits"])
    # Adding unrelated candidates cannot change the prediction for one plan.
    solo = m(x, torch.tensor([4]))
    torch.testing.assert_close(solo["queue"][:, 0], out["queue"][:, 1])


def test_history_only_cannot_see_plans():
    dev = prepare(CFG)
    model = build_model(CFG, "history_only", dev)
    data = build_split(CFG, "val")
    pred = forecast(model, data["history"], CFG.sim.request_delays, dev)
    for v in pred.values():
        np.testing.assert_allclose(v[:, 0], v[:, -1], atol=1e-6)


def test_resume_equal_to_uninterrupted_and_portable(tmp_path):
    cfg = replace(CFG, run_dir=str(tmp_path / "continuous"))
    device = prepare(cfg)
    fit(cfg, device)
    partial = replace(
        cfg, run_dir=str(tmp_path / "first"), training=replace(cfg.training, epochs=1)
    )
    fit(partial, device)
    moved = replace(cfg, run_dir=str(tmp_path / "new location"))
    shutil.copytree(partial.out, moved.out)
    fit(moved, device, resume=True)
    for name in VARIANTS:

        def last(c):
            return torch.load(c.out / name / "last.pt", map_location="cpu", weights_only=True)

        a, b = last(cfg), last(moved)
        assert a["log"] == b["log"] and a["epoch"] == 2
        for k, v in a["model"].items():
            assert torch.equal(v, b["model"][k])
    with pytest.raises(FileExistsError):
        fit(cfg, device)
    with pytest.raises(ValueError, match="configuration"):
        load_best(replace(cfg, seed=999), "conditioned", device)


def test_run_report_and_standalone_inference(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = ["--config", str(SMOKE), "--out", "run"]
    main(["run", *args])
    root = Path("run")
    r = json.loads((root / "test_metrics.json").read_text())
    assert r["scenes"] == CFG.data.test
    assert set(r["models"]) == set(VARIANTS)
    assert 0.0 <= r["models"]["conditioned"]["jam_brier"] <= 1.0
    html = (root / "report.html").read_text(encoding="utf-8")
    assert "/*EXPERIMENT_DATA*/" not in html and "<script src=" not in html
    assert str(tmp_path) not in html
    main(["probe", *args, "--delays", "2", "6", "8", "10"])
    audit = json.loads((root / "probe.json").read_text())
    assert audit["unseen_delays"] == [2, 6, 8, 10]
    assert 0 <= audit["models"]["conditioned"]["total_queue_mae"]
    with pytest.raises(ValueError, match="Use delays"):
        main(["probe", *args, "--delays", "4"])
    port = tmp_path / "predict-only"
    (port / "conditioned").mkdir(parents=True)
    shutil.copyfile(root / "conditioned/best.pt", port / "conditioned/best.pt")
    req = json.loads((root / "example.json").read_text())
    assert set(req) == {"history", "request_delays"}
    req["request_delays"] = [3, 12]
    file = tmp_path / "custom.json"
    file.write_text(json.dumps(req))
    main(["predict", "--config", str(SMOKE), "--out", str(port), "--input", str(file)])
    out = json.loads((port / "prediction.json").read_text())
    assert len(out["predictions"]) == 2 and not (port / "data").exists()
    row = out["predictions"][0]
    assert row["request_after_s"] == 3
    assert len(row["jam_probability"]) == CFG.sim.horizon
    assert np.all(np.diff(row["cumulative_admitted"]) >= -1e-6)


def test_auto_device_and_explicit_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert prepare(replace(CFG, device="auto")).type == "cpu"
    with pytest.raises(RuntimeError, match="CUDA"):
        prepare(replace(CFG, device="cuda"))
