"""Command-line interface and CSV/JSON/stdin loader for fitline."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from typing import List, Optional, Tuple

from . import __version__
from .core import FitError, compare_models, fit_curve


def _load_points(
    file_path: Optional[str],
    x_col: Optional[str],
    y_col: Optional[str],
) -> List[Tuple[float, float]]:
    if file_path and file_path != "-":
        try:
            with open(file_path, "r", encoding="utf-8") as fh:
                text = fh.read().strip()
        except OSError as exc:
            raise FitError(f"Cannot read '{file_path}': {exc}") from exc
    elif not sys.stdin.isatty():
        text = sys.stdin.read().strip()
    else:
        raise FitError("No data file provided and stdin is empty")

    if not text:
        raise FitError("Empty input data")

    if text.startswith("["):
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise FitError(f"Invalid JSON input: {exc}") from exc
        pts: List[Tuple[float, float]] = []
        for item in raw:
            if isinstance(item, list) and len(item) >= 2:
                pts.append((float(item[0]), float(item[1])))
            elif isinstance(item, dict):
                xk = x_col or "x"
                yk = y_col or "y"
                if xk not in item or yk not in item:
                    raise FitError(f"JSON object missing '{xk}' or '{yk}'")
                pts.append((float(item[xk]), float(item[yk])))
            else:
                raise FitError("JSON list items must be [x, y] pairs or dicts")
        return pts

    lines = [line for line in text.splitlines() if line.strip()]
    if x_col and y_col:
        reader = csv.DictReader(lines)
        if not reader.fieldnames or x_col not in reader.fieldnames or y_col not in reader.fieldnames:
            raise FitError(f"Columns '{x_col}', '{y_col}' not found in header {reader.fieldnames}")
        return [(float(row[x_col]), float(row[y_col])) for row in reader if row[x_col] and row[y_col]]

    pts = []
    for idx, row in enumerate(csv.reader(lines)):
        if len(row) < 2:
            tokens = row[0].split() if row else []
            if len(tokens) < 2:
                raise FitError(f"Line {idx + 1} does not contain two numbers")
            row = tokens
        try:
            pts.append((float(row[0].strip()), float(row[1].strip())))
        except ValueError:
            if idx == 0:
                continue  # skip header row
            raise FitError(f"Non-numeric data on line {idx + 1}: {row}")
    return pts


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fitline",
        description="Offline least-squares curve fitting and regression CLI.",
    )
    parser.add_argument("--version", action="version", version=f"fitline {__version__}")
    parser.add_argument("--json", action="store_true", help="Output JSON")

    sub = parser.add_subparsers(dest="command", required=True)

    p_fit = sub.add_parser("fit", help="Fit a single regression model")
    p_fit.add_argument("file", nargs="?", default=None, help="CSV/JSON file (reads stdin if omitted)")
    p_fit.add_argument("--model", choices=["linear", "poly", "exp", "log", "power"], default="linear")
    p_fit.add_argument("--degree", type=int, default=2, help="Degree for poly model (default: 2)")
    p_fit.add_argument("--x-col", default=None, help="X column name (CSV/JSON objects)")
    p_fit.add_argument("--y-col", default=None, help="Y column name (CSV/JSON objects)")

    p_cmp = sub.add_parser("compare", help="Fit and rank all applicable models by R^2")
    p_cmp.add_argument("file", nargs="?", default=None, help="CSV/JSON file (reads stdin if omitted)")
    p_cmp.add_argument("--x-col", default=None, help="X column name")
    p_cmp.add_argument("--y-col", default=None, help="Y column name")

    p_pred = sub.add_parser("predict", help="Fit a model and predict y for given x values")
    p_pred.add_argument("xs", nargs="+", type=float, help="X values to predict")
    p_pred.add_argument("--file", default=None, help="CSV/JSON file (reads stdin if omitted)")
    p_pred.add_argument("--model", choices=["linear", "poly", "exp", "log", "power"], default="linear")
    p_pred.add_argument("--degree", type=int, default=2, help="Degree for poly model (default: 2)")
    p_pred.add_argument("--x-col", default=None, help="X column name")
    p_pred.add_argument("--y-col", default=None, help="Y column name")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "fit":
            pts = _load_points(args.file, args.x_col, args.y_col)
            res = fit_curve(pts, args.model, degree=args.degree)
            if args.json:
                print(json.dumps(res.to_dict(), indent=2))
            else:
                print(f"model:    {res.model} (n={res.count})")
                print(f"equation: {res.equation}")
                print(f"R^2:      {res.r_squared:.6f}")
                print(f"RMSE:     {res.rmse:.6g}")
                print(f"MAE:      {res.mae:.6g}")
            return 0

        if args.command == "compare":
            pts = _load_points(args.file, args.x_col, args.y_col)
            ranked = compare_models(pts)
            if args.json:
                print(json.dumps([r.to_dict() for r in ranked], indent=2))
            else:
                print(f"{'MODEL':10s}  {'R^2':>10s}  {'RMSE':>12s}  EQUATION")
                for r in ranked:
                    print(f"{r.model:10s}  {r.r_squared:10.6f}  {r.rmse:12.6g}  {r.equation}")
            return 0

        if args.command == "predict":
            pts = _load_points(args.file, args.x_col, args.y_col)
            res = fit_curve(pts, args.model, degree=args.degree)
            preds = [{"x": x, "y_pred": res.predict(x)} for x in args.xs]
            if args.json:
                print(json.dumps({"model": res.model, "equation": res.equation, "predictions": preds}, indent=2))
            else:
                for p in preds:
                    print(f"x={p['x']:g} -> y={p['y_pred']:.6g}")
            return 0

    except FitError as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}), file=sys.stderr)
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
