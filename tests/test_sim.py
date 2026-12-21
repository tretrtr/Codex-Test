from dataclasses import replace

import numpy as np
import pytest

from mixedflow.config import ROOT, load_config
from mixedflow.data import build_split, get_split, parse_request
from mixedflow.sim import CROSS_TIME, EGO, EGO_TIME, draw_tape, rollout

CFG = load_config(ROOT / "configs/smoke.yaml")


def test_plan_prefix_and_conservation():
    sim = CFG.sim
    for seed in range(20):
        tape = draw_tape(sim, (seed,))
        ref = rollout(sim, tape, sim.horizon)
        for d in sim.request_delays:
            trace = rollout(sim, tape, d)
            cut = sim.history + d
            np.testing.assert_equal(trace.observations[:cut], ref.observations[:cut])
            np.testing.assert_equal(trace.occupant[:cut], ref.occupant[:cut])
            np.testing.assert_equal(trace.observations[:, :, 5], ref.observations[:, :, 5])
            arrivals = trace.observations[:, :, 5].cumsum(0)
            np.testing.assert_equal(trace.queue + trace.admitted.cumsum(0), arrivals)
            assert trace.queue.min() >= 0
            assert trace.admitted.sum(1).max() <= 1
            assert (trace.admitted[trace.occupant == EGO] == 0).all()
            assert (trace.occupant[:cut] != EGO).all()
            assert (trace.occupant == EGO).sum() <= EGO_TIME
            for t, a in enumerate(trace.occupant):
                if a >= 0 and trace.admitted[t].sum():
                    assert (trace.occupant[t : t + CROSS_TIME[tape.kind[a]]] == a).all()


def test_not_all_requests_are_automatically_granted():
    sim = CFG.sim
    got = []
    for i in range(30):
        tr = rollout(sim, draw_tape(sim, (i,)), 0)
        got.append(tr.occupant[sim.history] == EGO)
    assert any(got) and not all(got)


def test_paired_data_is_repeatable_and_splits_differ(tmp_path):
    cfg = replace(CFG, run_dir=str(tmp_path))
    val = get_split(cfg, "val")
    for data in [build_split(cfg, "val"), get_split(cfg, "val")]:
        for name in val:
            np.testing.assert_equal(val[name], data[name])
    test = get_split(cfg, "test")
    assert val["queue"].shape == (cfg.data.val, 3, 12, 4)
    assert not np.array_equal(val["history"], test["history"])
    with pytest.raises(ValueError, match="different experiment"):
        get_split(replace(cfg, seed=99), "test")


@pytest.mark.parametrize("bad", [[-1, 12], [0, 4], [0, 4, 4, 12], [0, 10, 4, 12], [0, 1.5, 12]])
def test_config_rejects_bad_delays(bad):
    with pytest.raises(ValueError):
        replace(CFG.sim, request_delays=bad)


def test_invalid_external_observations():
    req = {"history": np.zeros((8, 4, 9)), "request_delays": [0, 2, 12]}
    parse_request(req, CFG.sim)
    for bad in [
        {"history": np.zeros((7, 4, 9))},
        {"request_delays": [-1]},
        {"request_delays": [13]},
        {"request_delays": [0.5]},
        {"future": 4},
        {"history": np.full((8, 4, 9), np.nan)},
    ]:
        with pytest.raises(ValueError):
            parse_request({**req, **bad}, CFG.sim)
