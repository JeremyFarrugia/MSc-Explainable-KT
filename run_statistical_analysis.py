#!/usr/bin/env python
"""Run the targeted statistical-inference layer for the P-XKT study."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from statistical_analysis.common import adjust_holm, read_json, write_json
from statistical_analysis.latent import analyse_latent_constructs
from statistical_analysis.predictive import analyse_predictive_comparison
from statistical_analysis.repeated import (
    analyse_latent_reproducibility,
    analyse_repeated_performance,
)
from statistical_analysis.synthetic import (
    analyse_synthetic_comparisons,
    analyse_within_kc_comparisons,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs" / "statistical_analysis" / "final_targeted.json"
DEFAULT_OUTPUT_ROOT = ROOT / "outputs" / "statistical_analysis"


def _path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Optional real-dataset subset, for example assist2009.",
    )
    parser.add_argument(
        "--sections",
        nargs="+",
        choices=[
            "predictive",
            "latent",
            "ablations",
            "repetitions",
            "synthetic5",
            "within_kc",
        ],
        default=None,
        help="Optional analysis subset; defaults to the sections declared by the plan.",
    )
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=None,
        help="Override the configured replicate count (useful for smoke tests).",
    )
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def _format_number(value: Any, digits: int = 4) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):.{digits}f}"


def _format_p(value: Any) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    number = float(value)
    return "<0.0001" if number < 0.0001 else f"{number:.4f}"


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def write_report(
    run_dir: Path,
    results: pd.DataFrame,
    noninferiority: pd.DataFrame,
    config: Mapping[str, Any],
    repetition_seed_metrics: pd.DataFrame | None = None,
    reproducibility_summary: pd.DataFrame | None = None,
    within_kc_summary: pd.DataFrame | None = None,
) -> None:
    lines = [
        "# Targeted Statistical Analysis",
        "",
        "This report is an inferential layer over frozen model and validation "
        "artifacts. It intentionally tests only the comparisons declared in the "
        "analysis configuration.",
        "",
        "Paired percentile intervals preserve the relevant clustering unit. "
        "Real-data p-values use null-centred paired bootstrap distributions and "
        "Synthetic-5 uses exact paired sign-flip tests. Holm adjustment is "
        "performed within the named hypothesis families.",
        "",
    ]
    for section, group in results.groupby("section", sort=False):
        lines.extend([f"## {section.replace('_', ' ').title()}", ""])
        table_rows = []
        for _, row in group.iterrows():
            interval = (
                f"[{_format_number(row['improvement_ci_low'])}, "
                f"{_format_number(row['improvement_ci_high'])}]"
            )
            table_rows.append(
                [
                    str(row["dataset"]),
                    str(row["comparison_id"]),
                    str(row["metric"]),
                    _format_number(row["candidate_estimate"]),
                    _format_number(row["reference_estimate"]),
                    _format_number(row["improvement"]),
                    interval,
                    _format_p(row["p_value"]),
                    _format_p(row["p_value_holm"]),
                    str(row["scope"]),
                ]
            )
        lines.extend(
            [
                _markdown_table(
                    [
                        "Dataset",
                        "Comparison",
                        "Metric",
                        "Candidate",
                        "Reference",
                        "Improvement",
                        "95% CI",
                        "p",
                        "Holm p",
                        "Scope",
                    ],
                    table_rows,
                ),
                "",
            ]
        )

    if repetition_seed_metrics is not None and not repetition_seed_metrics.empty:
        lines.extend(
            [
                "## Repeated-evaluation seed stability",
                "",
                "Each row is a complete held-out evaluation under one declared "
                "partition/training seed. Spread across the three fixed seeds is "
                "descriptive; pooled intervals in the table above resample student "
                "identities shared across repetitions and do not treat seeds as an "
                "independent population sample.",
                "",
            ]
        )
        table_rows = []
        for _, row in repetition_seed_metrics.iterrows():
            table_rows.append(
                [
                    str(row["dataset"]),
                    str(row["repetition_seed"]),
                    str(row["metric"]),
                    _format_number(row["candidate_estimate"]),
                    _format_number(row["reference_estimate"]),
                    _format_number(row["improvement"]),
                ]
            )
        lines.extend(
            [
                _markdown_table(
                    ["Dataset", "Seed", "Metric", "Candidate", "Reference", "Improvement"],
                    table_rows,
                ),
                "",
            ]
        )

    if reproducibility_summary is not None and not reproducibility_summary.empty:
        lines.extend(
            [
                "## Cross-seed latent reproducibility",
                "",
                "Agreement is pairwise rank correlation across matched items, "
                "students, or student–KC summaries. It is an identifiability and "
                "stability diagnostic, not evidence that a latent variable has its "
                "claimed educational interpretation. No null-hypothesis tests are "
                "attached to these descriptive correlations.",
                "",
            ]
        )
        table_rows = []
        for _, row in reproducibility_summary.iterrows():
            table_rows.append(
                [
                    str(row["dataset"]),
                    str(row["model"]),
                    str(row["field"]),
                    str(row["level"]),
                    _format_number(row["agreement_mean"]),
                    _format_number(row["agreement_min"]),
                    _format_number(row["agreement_max"]),
                ]
            )
        lines.extend(
            [
                _markdown_table(
                    ["Dataset", "Model", "Field", "Level", "Mean", "Min", "Max"],
                    table_rows,
                ),
                "",
                "Pair-level intervals and sample counts are retained in "
                "`latent_reproducibility.csv`.",
                "",
            ]
        )

    if within_kc_summary is not None and not within_kc_summary.empty:
        lines.extend(
            [
                "## Synthetic-5 within-KC recovery coverage",
                "",
                "The inferential rows above macro-average defined KC correlations "
                "inside each variant before pairing variants. Individual KCs are not "
                "treated as independent replicates. The full per-KC coverage and "
                "dispersion table is in `within_kc_summary.csv`.",
                "",
            ]
        )

    lines.extend(
        [
            "## Non-inferiority sensitivity analysis",
            "",
            "These margins were not preregistered and must not be presented as "
            "a single confirmatory non-inferiority test. They show how the "
            "conclusion changes across candidate practical thresholds.",
            "",
        ]
    )
    if noninferiority.empty:
        lines.extend(["No non-inferiority margins were configured.", ""])
    else:
        rows = []
        for _, row in noninferiority.iterrows():
            rows.append(
                [
                    str(row["dataset"]),
                    str(row["metric"]),
                    _format_number(row["margin"]),
                    _format_number(row["improvement_ci_low"]),
                    "yes" if bool(row["noninferior"]) else "no",
                ]
            )
        lines.extend(
            [
                _markdown_table(
                    ["Dataset", "Metric", "Margin", "Lower CI", "Non-inferior"],
                    rows,
                ),
                "",
            ]
        )

    lines.extend(["## Deliberately excluded from hypothesis testing", ""])
    for item in config.get("excluded_from_testing", []):
        lines.append(f"- {item}")
    lines.extend(
        [
            "",
            "The complete machine-readable results are in `results.csv`; "
            "bootstrap distributions are retained in "
            "`bootstrap_distributions.npz`.",
            "",
        ]
    )
    (run_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = read_json(args.config)
    seed = int(args.seed if args.seed is not None else config.get("seed", 42))
    n_bootstrap = int(
        args.bootstrap_replicates
        if args.bootstrap_replicates is not None
        else config.get("bootstrap_replicates", 2000)
    )
    if n_bootstrap < 10:
        raise ValueError("At least 10 bootstrap replicates are required")
    confidence = float(config.get("confidence_level", 0.95))
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence_level must lie between zero and one")
    tag = args.tag or "targeted_" + datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    sections = args.sections or list(
        config.get("sections", ["predictive", "latent", "synthetic5"])
    )
    output_root = _path(args.output_root)
    run_dir = output_root / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    configured_datasets = dict(config["datasets"])
    selected_datasets = args.datasets or list(configured_datasets)
    unknown = sorted(set(selected_datasets) - set(configured_datasets))
    if unknown:
        raise ValueError(f"Unknown configured datasets: {unknown}")

    rows: list[dict[str, Any]] = []
    noninferiority_rows: list[dict[str, Any]] = []
    distributions: dict[str, np.ndarray] = {}
    comparison = config["real_comparison"]
    repetition_seed_rows: list[dict[str, Any]] = []
    reproducibility_frames: list[pd.DataFrame] = []
    reproducibility_summary_frames: list[pd.DataFrame] = []
    within_kc_summary = pd.DataFrame()
    for dataset_index, dataset in enumerate(selected_datasets):
        dataset_config = configured_datasets[dataset]
        dataset_seed = seed + dataset_index * 10_000
        print(f"Analysing {dataset}...")
        if "predictive" in sections:
            predictive_rows, ni_rows, predictive_distributions = (
                analyse_predictive_comparison(
                    dataset=dataset,
                    ablation_batch=_path(dataset_config["ablation_batch"]),
                    comparison=comparison,
                    n_bootstrap=n_bootstrap,
                    confidence=confidence,
                    seed=dataset_seed,
                )
            )
            rows.extend(predictive_rows)
            noninferiority_rows.extend(ni_rows)
            distributions.update(predictive_distributions)
        if "latent" in sections:
            latent_rows, latent_distributions = analyse_latent_constructs(
                dataset=dataset,
                latent_report=_path(dataset_config["latent_report"]),
                irt_run=_path(dataset_config["irt_run"]),
                learning_run=_path(dataset_config["learning_run"]),
                candidate=str(comparison["candidate"]),
                reference=str(comparison["reference"]),
                specs=list(config["latent_analyses"]),
                n_bootstrap=n_bootstrap,
                confidence=confidence,
                seed=dataset_seed + 1_000,
            )
            rows.extend(latent_rows)
            distributions.update(latent_distributions)

        if "ablations" in sections:
            for comparison_index, ablation_comparison in enumerate(
                config.get("real_ablation_comparisons", [])
            ):
                ablation_rows, _, ablation_distributions = (
                    analyse_predictive_comparison(
                        dataset=dataset,
                        ablation_batch=_path(dataset_config["ablation_batch"]),
                        comparison=ablation_comparison,
                        n_bootstrap=n_bootstrap,
                        confidence=confidence,
                        seed=dataset_seed + 2_000 + comparison_index,
                    )
                )
                for row in ablation_rows:
                    row["section"] = "real_ablation_sensitivity"
                rows.extend(ablation_rows)
                distributions.update(ablation_distributions)

        if "repetitions" in sections:
            repetition_config = config.get("repeated_evaluation", {})
            configured_batches = dataset_config.get("repetition_batches", {})
            if repetition_config.get("enabled") and configured_batches:
                repetition_batches = {
                    str(repetition_seed): _path(path)
                    for repetition_seed, path in configured_batches.items()
                }
                repeated_rows, seed_rows, repeated_distributions = (
                    analyse_repeated_performance(
                        dataset=dataset,
                        repetition_batches=repetition_batches,
                        comparison=repetition_config["comparison"],
                        n_bootstrap=n_bootstrap,
                        confidence=confidence,
                        seed=dataset_seed + 3_000,
                    )
                )
                rows.extend(repeated_rows)
                repetition_seed_rows.extend(seed_rows)
                distributions.update(repeated_distributions)
                reproducibility_rows, reproducibility_aggregate, reproducibility_distributions = (
                    analyse_latent_reproducibility(
                        dataset=dataset,
                        repetition_batches=repetition_batches,
                        models=[str(value) for value in repetition_config["models"]],
                        measures=list(repetition_config["reproducibility_measures"]),
                        n_bootstrap=n_bootstrap,
                        confidence=confidence,
                        seed=dataset_seed + 4_000,
                    )
                )
                reproducibility_frames.append(reproducibility_rows)
                reproducibility_summary_frames.append(reproducibility_aggregate)
                distributions.update(reproducibility_distributions)

    if "synthetic5" in sections and config.get("synthetic5", {}).get("enabled"):
        print("Analysing Synthetic-5...")
        synthetic_rows, synthetic_distributions = analyse_synthetic_comparisons(
            run_dir=_path(config["synthetic5"]["run_dir"]),
            comparisons=list(config["synthetic5"]["comparisons"]),
            n_bootstrap=n_bootstrap,
            confidence=confidence,
            seed=seed + 50_000,
        )
        rows.extend(synthetic_rows)
        distributions.update(synthetic_distributions)

    if "within_kc" in sections and config.get("synthetic5", {}).get("enabled"):
        within_comparisons = list(
            config.get("synthetic5", {}).get("within_kc_comparisons", [])
        )
        if within_comparisons:
            print("Analysing Synthetic-5 within-KC recovery...")
            within_rows, within_distributions, within_kc_summary = (
                analyse_within_kc_comparisons(
                    run_dir=_path(config["synthetic5"]["run_dir"]),
                    comparisons=within_comparisons,
                    n_bootstrap=n_bootstrap,
                    confidence=confidence,
                    seed=seed + 60_000,
                )
            )
            rows.extend(within_rows)
            distributions.update(within_distributions)

    results = adjust_holm(pd.DataFrame(rows))
    noninferiority = pd.DataFrame(noninferiority_rows)
    results.to_csv(run_dir / "results.csv", index=False)
    noninferiority.to_csv(run_dir / "noninferiority_sensitivity.csv", index=False)
    repetition_seed_metrics = pd.DataFrame(repetition_seed_rows)
    reproducibility = (
        pd.concat(reproducibility_frames, ignore_index=True)
        if reproducibility_frames
        else pd.DataFrame()
    )
    reproducibility_summary = (
        pd.concat(reproducibility_summary_frames, ignore_index=True)
        if reproducibility_summary_frames
        else pd.DataFrame()
    )
    repetition_seed_metrics.to_csv(run_dir / "repetition_seed_metrics.csv", index=False)
    reproducibility.to_csv(run_dir / "latent_reproducibility.csv", index=False)
    reproducibility_summary.to_csv(
        run_dir / "latent_reproducibility_summary.csv", index=False
    )
    within_kc_summary.to_csv(run_dir / "within_kc_summary.csv", index=False)
    np.savez_compressed(run_dir / "bootstrap_distributions.npz", **distributions)
    snapshot = json.loads(json.dumps(config))
    write_json(run_dir / "analysis_plan_snapshot.json", snapshot)
    write_json(
        run_dir / "run_metadata.json",
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "tag": tag,
            "config": str(args.config),
            "datasets": selected_datasets,
            "sections": sections,
            "bootstrap_replicates": n_bootstrap,
            "confidence_level": confidence,
            "seed": seed,
            "n_tests": int(len(results)),
            "p_value_methods": {
                "real": "null-centred two-sided paired cluster bootstrap",
                "repeated": (
                    "null-centred two-sided bootstrap of students shared across "
                    "fixed repetitions; seed spread descriptive"
                ),
                "synthetic5": "exact paired sign-flip",
                "latent_reproducibility": "descriptive clustered bootstrap interval",
            },
        },
    )
    write_report(
        run_dir,
        results,
        noninferiority,
        config,
        repetition_seed_metrics=repetition_seed_metrics,
        reproducibility_summary=reproducibility_summary,
        within_kc_summary=within_kc_summary,
    )
    print(f"Statistical report written to {run_dir / 'REPORT.md'}")


if __name__ == "__main__":
    main()
