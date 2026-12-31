"""Command-line interface for chronoguard CI quality gates."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import pandas as pd

from chronoguard.leak_zoo import get_causal_specimens, get_cv_specimens, get_pit_specimens
from chronoguard.pit import audit_pit
from chronoguard.report import render_summary_table, results_to_json, to_markdown
from chronoguard.types import AuditResult, Finding

OutputFormat = Literal["text", "markdown", "json"]


def _load_table(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True)
    raise ValueError(f"Unsupported file format {suffix!r}; expected .csv or .jsonl.")


def _emit(results: Sequence[AuditResult], fmt: OutputFormat) -> None:
    if fmt == "json":
        print(results_to_json(results))
    elif fmt == "markdown":
        print(render_summary_table(results))
        if len(results) == 1:
            print()
            print(to_markdown(results[0]))
    else:
        for res in results:
            print(res.format_report())


def _run_leak_zoo(*, include_sklearn: bool = True) -> list[AuditResult]:
    results: list[AuditResult] = []
    for specimen in get_causal_specimens(include_sklearn=include_sklearn):
        if specimen.requires_sklearn:
            try:
                import sklearn  # noqa: F401
            except ImportError:
                results.append(
                    AuditResult(
                        name=specimen.name,
                        status="skipped",
                        findings=(
                            Finding(
                                code="sklearn_not_installed",
                                message="scikit-learn optional extra not installed.",
                            ),
                        ),
                        summary="Skipped: scikit-learn not installed.",
                    )
                )
                continue
        from chronoguard.causal import audit_causal

        raw = audit_causal(specimen.fn, specimen.make_input(), cutoffs=specimen.cutoffs)
        matched = raw.status == specimen.expected_status
        results.append(
            AuditResult(
                name=f"leak_zoo:{specimen.name}",
                status="passed" if matched else "failed",
                findings=()
                if matched
                else (
                    Finding(
                        code="leak_zoo_mismatch",
                        message=(
                            f"Expected status={specimen.expected_status!r}, "
                            f"got {raw.status!r}."
                        ),
                    ),
                ),
                summary=(
                    f"Matched expected status ({specimen.expected_status})."
                    if matched
                    else f"Mismatch: expected {specimen.expected_status}, got {raw.status}."
                ),
                metadata={"expected_status": specimen.expected_status, "actual_status": raw.status},
            )
        )

    for generic in [*get_pit_specimens(), *get_cv_specimens()]:
        raw = generic.run()
        matched = raw.status == generic.expected_status
        results.append(
            AuditResult(
                name=f"leak_zoo:{generic.name}",
                status="passed" if matched else "failed",
                findings=()
                if matched
                else (
                    Finding(
                        code="leak_zoo_mismatch",
                        message=(
                            f"Expected status={generic.expected_status!r}, "
                            f"got {raw.status!r}."
                        ),
                    ),
                ),
                summary=(
                    f"Matched expected status ({generic.expected_status})."
                    if matched
                    else f"Mismatch: expected {generic.expected_status}, got {raw.status}."
                ),
                metadata={
                    "expected_status": generic.expected_status,
                    "actual_status": raw.status,
                },
            )
        )
    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chronoguard",
        description="Time-series leakage and overfitting audit CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    zoo_p = sub.add_parser("leak-zoo", help="Run built-in Leak Zoo self-verification suite.")
    zoo_p.add_argument(
        "--format",
        choices=("text", "markdown", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    zoo_p.add_argument(
        "--no-sklearn",
        action="store_true",
        help="Skip scikit-learn specimens.",
    )

    pit_p = sub.add_parser("pit", help="Audit a CSV/JSONL table for PIT timestamp contract.")
    pit_p.add_argument("path", help="Path to CSV or JSONL file.")
    pit_p.add_argument("--available-col", default="available_at")
    pit_p.add_argument("--decision-col", default="decision_at")
    pit_p.add_argument("--naive-policy", choices=("fail", "warn"), default="fail")
    pit_p.add_argument(
        "--format",
        choices=("text", "markdown", "json"),
        default="text",
    )

    stats_p = sub.add_parser(
        "stats",
        help="Audit a trial ledger CSV/JSONL for cost-multiplier sensitivity and DSR/PBO gates.",
    )
    stats_p.add_argument("path", help="Path to trial ledger CSV or JSONL file.")
    stats_p.add_argument("--gross-return-col", default="gross_return")
    stats_p.add_argument("--cost-col", default="cost")
    stats_p.add_argument("--trial-id-col", default="trial_id")
    stats_p.add_argument(
        "--cost-multipliers",
        default="1.0,2.0",
        help="Comma-separated cost multipliers (default: 1.0,2.0).",
    )
    stats_p.add_argument("--min-dsr", type=float, default=0.95)
    stats_p.add_argument("--max-pbo", type=float, default=0.50)
    stats_p.add_argument(
        "--format",
        choices=("text", "markdown", "json"),
        default="text",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the chronoguard CLI. Returns 0 on pass/skip, 1 on failure."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "leak-zoo":
        results = _run_leak_zoo(include_sklearn=not args.no_sklearn)
    elif args.command == "pit":
        df = _load_table(args.path)
        results = [
            audit_pit(
                df,
                available_col=args.available_col,
                decision_col=args.decision_col,
                naive_policy=args.naive_policy,
                name=f"pit:{Path(args.path).name}",
            )
        ]
    elif args.command == "stats":
        from chronoguard.stats import audit_trials

        multipliers = tuple(float(v.strip()) for v in args.cost_multipliers.split(",") if v.strip())
        results = [
            audit_trials(
                args.path,
                gross_return_col=args.gross_return_col,
                cost_col=args.cost_col,
                trial_id_col=args.trial_id_col,
                cost_multipliers=multipliers,
                min_dsr=args.min_dsr,
                max_pbo=args.max_pbo,
                name=f"stats:{Path(args.path).name}",
            )
        ]
    else:  # pragma: no cover
        parser.error(f"Unknown command: {args.command}")

    _emit(results, args.format)
    return 1 if any(r.status == "failed" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
