"""Command line: analyse a file, train, and predict without the web app.

python -m autods run data.csv --target churn --out results
python -m autods predict results/model.autods new.csv --out predictions.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from autods import __version__
from autods.backend import pipeline
from autods.config import PRESETS
from autods.data.loader import load_dataset
from autods.ml import persistence
from autods.ml.drift import detect_drift
from autods.ml.predict import predict
from autods.reporting import export
from autods.reporting.content import build_sections, executive_summary


def _run(args: argparse.Namespace) -> None:
    source = Path(args.file)
    analysis = pipeline.autopilot(
        load_dataset(source),
        source.name,
        target=args.target,
        task=args.task,
        preset=args.preset,
        progress=lambda fraction, message: print(f"[{fraction:4.0%}] {message}", file=sys.stderr),
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    title, sections = f"Analysis of {source.name}", build_sections(analysis)
    (out / "report.html").write_bytes(export.to_html(title, sections))
    (out / "report.pdf").write_bytes(export.to_pdf(title, sections))
    (out / "results.xlsx").write_bytes(export.to_excel(export.result_tables(analysis)))
    if analysis.model or analysis.clusters:
        build = pipeline.model_bundle if analysis.model else pipeline.cluster_bundle
        (out / "model.autods").write_bytes(persistence.to_bytes(build(analysis, source.stem)))
    print("\n".join(f"- {line}" for line in executive_summary(analysis)))
    print(f"Results are in {out.resolve()}")


def _predict(args: argparse.Namespace) -> None:
    bundle = persistence.from_bytes(Path(args.model).read_bytes(), trust=args.trust)
    data = load_dataset(args.file)
    result = predict(bundle, data)
    for warning in result.validation.warnings:
        print(f"Warning: {warning}", file=sys.stderr)
    if args.drift:
        print(f"Drift: {detect_drift(bundle, data).message}", file=sys.stderr)
    result.table.to_csv(args.out, index=False)
    print(f"{len(result.table)} predictions written to {args.out}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="autods", description="Automated data science from the command line.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="analyse a dataset and write a report and a model")
    run.add_argument("file")
    run.add_argument("--target", help="column to predict (detected automatically when omitted)")
    run.add_argument("--task", choices=["classification", "regression", "clustering", "forecasting", "exploration"])
    run.add_argument("--preset", choices=list(PRESETS), default="Balanced")
    run.add_argument("--out", default="autods_results")
    run.set_defaults(handler=_run)
    score = commands.add_parser("predict", help="score new rows with a saved model")
    score.add_argument("model")
    score.add_argument("file")
    score.add_argument("--out", default="predictions.csv")
    score.add_argument("--drift", action="store_true", help="also compare the file with the training data")
    score.add_argument("--trust", action="store_true", help="open a model signed elsewhere (it can run code)")
    score.set_defaults(handler=_predict)
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
