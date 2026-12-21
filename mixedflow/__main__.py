"""Command-line entry point for headless Windows and Linux experiments."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .config import ROOT, load_config
from .data import SPLITS, example_input, get_split


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m mixedflow", description=__doc__)
    parser.add_argument(
        "task", choices=["simulate", "train", "evaluate", "predict", "probe", "run"]
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/local.yaml")
    parser.add_argument("--out", type=Path, help="run folder, relative to the current directory")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, help="override the simulation and model seed")
    parser.add_argument("--resume", action="store_true", help="continue the last completed epoch")
    parser.add_argument("--epochs", type=int, help="total epoch limit, including resumed epochs")
    parser.add_argument("--input", type=Path, help="inference JSON (no ground truth required)")
    parser.add_argument("--output", type=Path, help="prediction JSON destination")
    parser.add_argument("--delays", type=int, nargs="+", help="unseen request times for probe")
    args = parser.parse_args(argv)
    if (args.task == "probe") != (args.delays is not None):
        parser.error("Only probe accepts and requires --delays")
    if (args.resume or args.epochs is not None) and args.task not in ("train", "run"):
        parser.error("--resume/--epochs only apply to train or run")
    if (args.input or args.output) and args.task != "predict":
        parser.error("--input/--output only apply to predict")
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg = replace(cfg, seed=args.seed)
    if args.out:
        cfg = replace(cfg, run_dir=str(args.out.resolve()))
    if args.device:
        cfg = replace(cfg, device=args.device)
    if args.epochs is not None:
        cfg = replace(cfg, training=replace(cfg.training, epochs=args.epochs))

    if args.task == "simulate":
        for split in SPLITS:
            get_split(cfg, split)
        return

    from .evaluate import evaluate, predict, probe
    from .train import fit, prepare, save_json

    device = prepare(cfg)
    if args.task == "probe":
        probe(cfg, device, args.delays)
    if args.task in ("train", "run"):
        fit(cfg, device, resume=args.resume)
    if args.task in ("evaluate", "run"):
        from .report import render

        metrics, forecasts, truth = evaluate(cfg, device)
        render(cfg, metrics, forecasts, truth)
        save_json(cfg.out / "example.json", example_input(cfg, 0))
        print(f"Report: {cfg.out / 'report.html'}")
    if args.task in ("predict", "run"):
        source = args.input or cfg.out / "example.json"
        destination = args.output or cfg.out / "prediction.json"
        if source.resolve() == destination.resolve() or destination.suffix.lower() != ".json":
            parser.error("--output must be a distinct JSON file")
        req = json.loads(source.read_text(encoding="utf-8-sig"))
        save_json(destination, predict(cfg, req, device))
        print(f"Prediction: {destination}")


if __name__ == "__main__":
    main()
