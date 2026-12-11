#!/usr/bin/env python
"""Compare XKT and P-XKT stability under valid input perturbations.

Binary responses have no smaller valid numerical edit than a flip. The audit
therefore treats one changed historical response as the minimum discrete edit,
then increases the perturbation by changing a small proportion of the observed
history. Continuous response-time perturbations are evaluated for P-XKT only.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cv_tune import _instantiate_model, _load_family  # noqa: E402
from dataset_support import (  # noqa: E402
    DATASET_CHOICES,
    resolve_artifact_dataset,
    resolve_dataset_paths,
    validate_data_metadata,
)
from inspect_model import _exkt_explain_forward, _xkt_explain_forward  # noqa: E402


@dataclass
class ModelRuntime:
    tag: str
    family: str
    model: torch.nn.Module
    explain: Callable[[torch.nn.Module, dict[str, Any], torch.device], list[dict]]
    checkpoint: Path


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def repeat_batch(batch: dict[str, Any], repeats: int) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            result[key] = value.repeat((repeats,) + (1,) * (value.ndim - 1))
        else:
            result[key] = value
    return result


def position_bin(step: int, seq_len: int) -> str:
    relative = step / max(seq_len - 1, 1)
    if relative < 1.0 / 3.0:
        return "early"
    if relative < 2.0 / 3.0:
        return "middle"
    return "late"


def subsample(values: np.ndarray, limit: int) -> np.ndarray:
    values = np.asarray(values, dtype=int)
    if values.size <= limit:
        return values
    indices = np.linspace(0, values.size - 1, limit).round().astype(int)
    return np.unique(values[indices])


def select_student_ids(
    sequences: list[dict[str, Any]],
    limit: int,
    seed: int,
    mode: str,
) -> tuple[set[int], dict[str, Any]]:
    """Select a fixed learner sample; length strata prevent a first-ID bias."""
    students = [(int(s["student_id"]), len(s["q_ids"])) for s in sequences]
    if mode == "first":
        selected = students[:limit]
    elif mode == "length-stratified":
        ordered = sorted(students, key=lambda row: (row[1], row[0]))
        strata = np.array_split(np.arange(len(ordered)), 4)
        rng = np.random.default_rng(seed)
        counts = [limit // 4 + int(index < limit % 4) for index in range(4)]
        chosen: list[tuple[int, int]] = []
        for indices, count in zip(strata, counts):
            if len(indices):
                drawn = rng.choice(indices, size=min(count, len(indices)), replace=False)
                chosen.extend(ordered[int(index)] for index in drawn)
        if len(chosen) < min(limit, len(students)):
            remaining = [row for row in ordered if row not in chosen]
            drawn = rng.choice(
                len(remaining), size=min(limit - len(chosen), len(remaining)), replace=False
            )
            chosen.extend(remaining[int(index)] for index in drawn)
        selected = chosen
    else:
        raise ValueError(f"Unknown student sampling mode {mode!r}")
    return {student_id for student_id, _ in selected}, {
        "mode": mode,
        "seed": seed,
        "n_eligible_students": len(students),
        "n_selected_students": len(selected),
        "selected_students": [
            {"student_id": student_id, "sequence_length": length}
            for student_id, length in sorted(selected)
        ],
    }


def shifted_rt(value: float, delta: float) -> tuple[float, float]:
    """Return an in-range RT value and the realised absolute perturbation."""
    changed = value + delta if value <= 1.0 - delta else value - delta
    return changed, abs(changed - value)


def normalise_nonnegative(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    values = np.clip(values, 0.0, None)
    total = float(values.sum())
    if total <= 0.0:
        return np.full(values.shape, 1.0 / max(values.size, 1), dtype=float)
    return values / total


def jensen_shannon(a: np.ndarray, b: np.ndarray) -> float:
    p = normalise_nonnegative(a)
    q = normalise_nonnegative(b)
    midpoint = 0.5 * (p + q)

    def kl(left: np.ndarray, right: np.ndarray) -> float:
        active = left > 0.0
        return float(np.sum(left[active] * np.log(left[active] / right[active])))

    return 0.5 * kl(p, midpoint) + 0.5 * kl(q, midpoint)


def record_delta(
    baseline: dict[str, Any],
    changed: dict[str, Any],
    step: int,
) -> dict[str, float]:
    def scalar(name: str) -> float:
        if name not in baseline or name not in changed:
            return float("nan")
        return abs(float(changed[name][step]) - float(baseline[name][step]))

    alpha_before = np.asarray(baseline["alpha"], dtype=float)[step]
    alpha_after = np.asarray(changed["alpha"], dtype=float)[step]
    mastery_before = np.asarray(baseline["mastery_raw"], dtype=float)[step]
    mastery_after = np.asarray(changed["mastery_raw"], dtype=float)[step]
    attention_before = normalise_nonnegative(alpha_before)
    attention_after = normalise_nonnegative(alpha_after)
    contribution_before = np.abs(alpha_before * mastery_before)
    contribution_after = np.abs(alpha_after * mastery_after)
    return {
        "abs_probability_change": scalar("pred_response"),
        "abs_ability_change": scalar("ability"),
        "abs_difficulty_change": scalar("difficulty"),
        "abs_discrimination_change": scalar("item_disc"),
        "attention_total_variation": float(
            0.5 * np.abs(attention_after - attention_before).sum()
        ),
        "attention_jsd": jensen_shannon(attention_before, attention_after),
        "top_attention_unchanged": float(
            int(np.argmax(attention_before)) == int(np.argmax(attention_after))
        ),
        "top_contribution_unchanged": float(
            int(np.argmax(contribution_before)) == int(np.argmax(contribution_after))
        ),
        "mastery_mae_per_kc": float(np.mean(np.abs(mastery_after - mastery_before))),
    }


def make_spec(
    intervention: str,
    evaluation_step: int,
    source_steps: list[int],
    **metadata: Any,
) -> dict[str, Any]:
    return {
        "intervention": intervention,
        "evaluation_step": int(evaluation_step),
        "source_steps": [int(value) for value in source_steps],
        **metadata,
    }


def response_specs(
    seq_len: int,
    max_timesteps: int,
    lags: list[int],
    budgets: list[float],
    budget_timesteps: int,
    budget_repetitions: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    current_steps = subsample(np.arange(seq_len), max_timesteps)
    for step in current_steps:
        specs.append(
            make_spec(
                "current_response",
                int(step),
                [int(step)],
                lag_label="current",
                actual_lag=0,
                perturbation_budget=np.nan,
                repetition=0,
            )
        )

    for lag in lags:
        for step in subsample(np.arange(lag, seq_len), max_timesteps):
            specs.append(
                make_spec(
                    f"response_lag_{lag}",
                    int(step),
                    [int(step - lag)],
                    lag_label=str(lag),
                    actual_lag=int(lag),
                    perturbation_budget=np.nan,
                    repetition=0,
                )
            )

    for step in subsample(np.arange(1, seq_len), max_timesteps):
        source = int(rng.integers(0, int(step)))
        specs.append(
            make_spec(
                "response_lag_random",
                int(step),
                [source],
                lag_label="random",
                actual_lag=int(step) - source,
                perturbation_budget=np.nan,
                repetition=0,
            )
        )

    budget_start = min(20, max(seq_len - 1, 1))
    if len(set(budgets)) > 1:
        for candidate in range(budget_start, seq_len):
            counts = {
                min(candidate, max(1, int(round(float(budget) * candidate))))
                for budget in budgets
            }
            if len(counts) > 1:
                budget_start = candidate
                break
    budget_candidates = np.arange(budget_start, seq_len)
    if budget_candidates.size == 0:
        budget_candidates = np.arange(1, seq_len)
    for step in subsample(budget_candidates, budget_timesteps):
        history = np.arange(int(step), dtype=int)
        for repetition in range(budget_repetitions):
            ordering = rng.permutation(history)
            for budget in sorted(budgets):
                count = min(len(history), max(1, int(round(float(budget) * len(history)))))
                # Budgets within one repetition are nested. Increasing the
                # budget therefore adds corruptions instead of replacing the
                # smaller perturbation with an unrelated random sample.
                sources = sorted(int(value) for value in ordering[:count])
                specs.append(
                    make_spec(
                        f"response_budget_{budget:g}",
                        int(step),
                        sources,
                        lag_label="budget",
                        actual_lag=np.nan,
                        perturbation_budget=float(budget),
                        repetition=repetition,
                    )
                )
    return specs


def rt_specs(
    batch: dict[str, Any],
    seq_len: int,
    max_timesteps: int,
    deltas: list[float],
) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    current_steps = subsample(np.arange(seq_len), max_timesteps)
    for step in current_steps:
        specs.append(
            make_spec(
                "current_rt",
                int(step),
                [int(step)],
                rt_delta=max(deltas),
                lag_label="current",
                actual_lag=0,
            )
        )
    valid_previous = np.asarray(
        [
            step
            for step in range(1, seq_len)
            if abs(float(batch["rt_seq"][0, step - 1].item())) > 1e-6
        ],
        dtype=int,
    )
    for delta in deltas:
        for step in subsample(valid_previous, max_timesteps):
            specs.append(
                make_spec(
                    f"rt_lag_1_delta_{delta:g}",
                    int(step),
                    [int(step - 1)],
                    rt_delta=float(delta),
                    lag_label="1",
                    actual_lag=1,
                )
            )
    return specs


def run_specs(
    runtime: ModelRuntime,
    batch: dict[str, Any],
    specs: list[dict[str, Any]],
    input_name: str,
    device: torch.device,
) -> list[dict[str, Any]]:
    if not specs:
        return []
    controls = repeat_batch(batch, len(specs))
    variants = repeat_batch(batch, len(specs))
    realised_rt_deltas = [float("nan")] * len(specs)
    for row, spec in enumerate(specs):
        if input_name == "response":
            for source in spec["source_steps"]:
                current = float(variants["responses"][row, source].item())
                variants["responses"][row, source] = 1.0 - current
        elif input_name == "rt":
            source = int(spec["source_steps"][0])
            current = float(variants["rt_seq"][row, source].item())
            changed, realised = shifted_rt(current, float(spec["rt_delta"]))
            variants["rt_seq"][row, source] = changed
            realised_rt_deltas[row] = realised
        else:
            raise ValueError(f"Unknown input name {input_name!r}.")

    control_records = runtime.explain(runtime.model, controls, device)
    changed_records = runtime.explain(runtime.model, variants, device)
    rows: list[dict[str, Any]] = []
    seq_len = int(control_records[0]["seq_len"])
    for row, spec in enumerate(specs):
        step = int(spec["evaluation_step"])
        history_length = max(step, 1)
        rows.append(
            {
                "model_tag": runtime.tag,
                "model_family": runtime.family,
                "intervention": spec["intervention"],
                "input_name": input_name,
                "step": step,
                "sequence_length": seq_len,
                "relative_position": step / max(seq_len - 1, 1),
                "position_bin": position_bin(step, seq_len),
                "lag_label": spec.get("lag_label"),
                "actual_lag": spec.get("actual_lag"),
                "perturbation_budget": spec.get("perturbation_budget", np.nan),
                "repetition": spec.get("repetition", 0),
                "n_changed_observations": len(spec["source_steps"]),
                "relative_history_corruption": (
                    len(spec["source_steps"]) / history_length
                    if input_name == "response"
                    and step > 0
                    and spec["intervention"] != "current_response"
                    else np.nan
                ),
                "rt_delta": spec.get("rt_delta", np.nan),
                "realised_rt_delta": realised_rt_deltas[row],
                **record_delta(control_records[row], changed_records[row], step),
            }
        )
    return rows


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "abs_probability_change",
        "abs_ability_change",
        "abs_difficulty_change",
        "abs_discrimination_change",
        "attention_total_variation",
        "attention_jsd",
        "top_attention_unchanged",
        "top_contribution_unchanged",
        "mastery_mae_per_kc",
    ]
    output: list[dict[str, Any]] = []
    for (model_tag, intervention), group in rows.groupby(
        ["model_tag", "intervention"], dropna=False
    ):
        row: dict[str, Any] = {
            "model_tag": model_tag,
            "model_family": group["model_family"].iloc[0],
            "intervention": intervention,
            "n": int(len(group)),
            "lag_label": group["lag_label"].iloc[0],
            "actual_lag_mean": float(pd.to_numeric(group["actual_lag"], errors="coerce").mean()),
            "perturbation_budget": float(
                pd.to_numeric(group["perturbation_budget"], errors="coerce").mean()
            ),
            "n_changed_observations_mean": float(group["n_changed_observations"].mean()),
            "relative_history_corruption_mean": float(
                pd.to_numeric(group["relative_history_corruption"], errors="coerce").mean()
            ),
            "rt_delta": float(pd.to_numeric(group["rt_delta"], errors="coerce").mean()),
        }
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy()
            if not values.size:
                continue
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_median"] = float(np.median(values))
            row[f"{metric}_p95"] = float(np.percentile(values, 95))
            row[f"{metric}_max"] = float(np.max(values))
        output.append(row)
    return pd.DataFrame(output)


def paired_model_summary(rows: pd.DataFrame) -> pd.DataFrame:
    response = rows[rows["input_name"] == "response"].copy()
    model_tags = list(response["model_tag"].drop_duplicates())
    if len(model_tags) != 2:
        return pd.DataFrame()
    index = ["case_id", "intervention"]
    pivot = response.pivot_table(
        index=index,
        columns="model_tag",
        values="abs_probability_change",
        aggfunc="first",
    ).dropna()
    output: list[dict[str, Any]] = []
    for intervention, group in pivot.groupby(level="intervention"):
        first = group[model_tags[0]].to_numpy(dtype=float)
        second = group[model_tags[1]].to_numpy(dtype=float)
        difference = first - second
        output.append(
            {
                "intervention": intervention,
                "first_model": model_tags[0],
                "second_model": model_tags[1],
                "n_pairs": int(len(group)),
                "first_mean_abs_probability_change": float(np.mean(first)),
                "second_mean_abs_probability_change": float(np.mean(second)),
                "paired_difference_mean": float(np.mean(difference)),
                "paired_difference_median": float(np.median(difference)),
                "paired_difference_q05": float(np.percentile(difference, 5)),
                "paired_difference_q95": float(np.percentile(difference, 95)),
                "first_more_sensitive_proportion": float(np.mean(difference > 0.0)),
            }
        )
    return pd.DataFrame(output)


def parse_number_list(raw: str, cast: Callable[[str], Any]) -> list[Any]:
    return [cast(value.strip()) for value in raw.split(",") if value.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ablation-batch",
        type=Path,
        default=Path("outputs/cv/ablations/initial-ablations"),
    )
    parser.add_argument("--model-tag", action="append", default=None)
    parser.add_argument("--dataset", choices=DATASET_CHOICES, default=None)
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--fold-id", type=int, default=0)
    parser.add_argument("--max-students", type=int, default=8)
    parser.add_argument(
        "--student-sampling",
        choices=["first", "length-stratified"],
        default="first",
        help="Use length-stratified sampling for an expanded audit; first preserves legacy runs.",
    )
    parser.add_argument("--max-timesteps", type=int, default=16)
    parser.add_argument("--response-lags", default="1,5,10")
    parser.add_argument("--response-budgets", default="0.01,0.05")
    parser.add_argument("--budget-timesteps", type=int, default=4)
    parser.add_argument("--budget-repetitions", type=int, default=3)
    parser.add_argument("--rt-deltas", default="0.025,0.05,0.1")
    parser.add_argument("--max-seq-len", type=int, default=200)
    parser.add_argument("--min-seq-len", type=int, default=10)
    parser.add_argument("--tolerance", type=float, default=1e-7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--tag", default=None)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/cv/sequence_perturbations"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_tags = args.model_tag or ["A1_exkt_full", "M1_xkt_baseline"]
    if len(model_tags) != 2:
        raise SystemExit("Provide exactly two --model-tag values for the matched audit.")
    lags = parse_number_list(args.response_lags, int)
    budgets = parse_number_list(args.response_budgets, float)
    rt_deltas = parse_number_list(args.rt_deltas, float)
    if args.max_students < 1 or args.max_timesteps < 1:
        raise SystemExit("Student and timestep limits must be positive.")
    if any(lag < 1 for lag in lags):
        raise SystemExit("Response lags must be positive integers.")
    if any(not 0.0 < budget <= 1.0 for budget in budgets):
        raise SystemExit("Response budgets must lie in (0, 1].")
    if any(not 0.0 < delta <= 1.0 for delta in rt_deltas):
        raise SystemExit("Response-time deltas must lie in (0, 1].")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable.")

    model_metadata = {
        tag: read_json(args.ablation_batch / tag / "run_metadata.json") for tag in model_tags
    }
    datasets = {
        resolve_artifact_dataset(meta, args.dataset, tag)
        for tag, meta in model_metadata.items()
    }
    if len(datasets) != 1:
        raise SystemExit(f"Models use incompatible datasets: {sorted(datasets)}")
    args.dataset = datasets.pop()
    paths = resolve_dataset_paths(args.dataset, ROOT, processed_dir=args.processed_dir)

    fold_dirs = {
        tag: args.ablation_batch / tag / "folds" / f"fold_{args.fold_id}"
        for tag in model_tags
    }
    splits = {tag: read_json(path / "student_split.json") for tag, path in fold_dirs.items()}
    reference_split = splits[model_tags[0]]
    for tag in model_tags[1:]:
        for field in ("inner_train_ids", "inner_val_ids", "test_ids"):
            if splits[tag][field] != reference_split[field]:
                raise SystemExit(f"{tag} does not share {field} with {model_tags[0]}.")

    first_family = str(model_metadata[model_tags[0]].get("model", "e-xkt"))
    _, get_dataloaders = _load_family(first_family)
    _, _, test_loader, data_meta = get_dataloaders(
        processed_dir=paths.processed_dir,
        pebg_path=None,
        dataset=args.dataset,
        max_seq_len=args.max_seq_len,
        min_seq_len=args.min_seq_len,
        batch_size=1,
        seed=int(model_metadata[model_tags[0]].get("seed", 42)) + args.fold_id,
        train_student_ids=[int(value) for value in reference_split["inner_train_ids"]],
        val_student_ids=[int(value) for value in reference_split["inner_val_ids"]],
        test_student_ids=[int(value) for value in reference_split["test_ids"]],
    )

    runtimes: list[ModelRuntime] = []
    for tag in model_tags:
        family = str(model_metadata[tag].get("model", "e-xkt"))
        XKT, _ = _load_family(family)
        config_path = args.ablation_batch / tag / "resolved_model_config.json"
        config = read_json(config_path) if config_path.exists() else read_json(fold_dirs[tag] / "fold_config.json")
        model = _instantiate_model(family, XKT, data_meta, config).to(device)
        checkpoint_path = fold_dirs[tag] / "checkpoint.pt"
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        validate_data_metadata(checkpoint, data_meta, str(checkpoint_path))
        model.load_state_dict(checkpoint["model"])
        model.eval()
        runtimes.append(
            ModelRuntime(
                tag=tag,
                family=family,
                model=model,
                explain=_exkt_explain_forward if family == "e-xkt" else _xkt_explain_forward,
                checkpoint=checkpoint_path,
            )
        )

    selected_ids, sampling = select_student_ids(
        test_loader.dataset.sequences,
        args.max_students,
        args.seed + args.fold_id,
        args.student_sampling,
    )
    all_rows: list[dict[str, Any]] = []
    for batch in test_loader:
        student_id = int(batch["student_ids"][0].item())
        if student_id not in selected_ids:
            continue
        seq_len = int((batch["targets"][0] >= 0.0).sum().item())
        rng = np.random.default_rng(args.seed + student_id)
        response_interventions = response_specs(
            seq_len,
            args.max_timesteps,
            lags,
            budgets,
            args.budget_timesteps,
            args.budget_repetitions,
            rng,
        )
        for runtime in runtimes:
            rows = run_specs(runtime, batch, response_interventions, "response", device)
            all_rows.extend(
                {
                    "case_id": f"{args.fold_id}:{student_id}:{row['intervention']}:{row['step']}:{row['repetition']}",
                    "student_id": student_id,
                    "fold_id": args.fold_id,
                    **row,
                }
                for row in rows
            )
            if runtime.family == "e-xkt":
                rows = run_specs(
                    runtime,
                    batch,
                    rt_specs(batch, seq_len, args.max_timesteps, rt_deltas),
                    "rt",
                    device,
                )
                all_rows.extend(
                    {
                        "case_id": f"{args.fold_id}:{student_id}:{row['intervention']}:{row['step']}:0",
                        "student_id": student_id,
                        "fold_id": args.fold_id,
                        **row,
                    }
                    for row in rows
                )

    details = pd.DataFrame(all_rows)
    if details.empty:
        raise SystemExit("No eligible held-out interactions were found.")
    summary = summarise(details)
    comparison = paired_model_summary(details)
    position_summary = (
        details.groupby(["model_tag", "intervention", "position_bin"])[
            "abs_probability_change"
        ]
        .agg(
            count="size",
            mean="mean",
            median="median",
            p95=lambda values: np.percentile(values, 95),
        )
        .reset_index()
    )
    output_dir = args.output_root / (
        args.tag or f"{args.dataset}-matched-stability-fold{args.fold_id}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    details.to_csv(output_dir / "perturbation_details.csv", index=False)
    summary.to_csv(output_dir / "perturbation_summary.csv", index=False)
    comparison.to_csv(output_dir / "paired_model_comparison.csv", index=False)
    position_summary.to_csv(output_dir / "position_summary.csv", index=False)

    checks: dict[str, Any] = {"tolerance": args.tolerance}
    for runtime in runtimes:
        current = details[
            (details["model_tag"] == runtime.tag)
            & (details["intervention"] == "current_response")
        ]["abs_probability_change"]
        maximum = float(current.max())
        checks[f"{runtime.tag}_current_response_max_probability_change"] = maximum
        checks[f"{runtime.tag}_current_response_causal_order_pass"] = maximum <= args.tolerance
    current_rt = details[details["intervention"] == "current_rt"]
    if not current_rt.empty:
        maximum = float(current_rt["abs_probability_change"].max())
        checks["pxkt_current_rt_max_probability_change"] = maximum
        checks["pxkt_current_rt_causal_order_pass"] = maximum <= args.tolerance

    payload = {
        "dataset": args.dataset,
        "model_tags": model_tags,
        "fold_id": args.fold_id,
        "checkpoints": {runtime.tag: str(runtime.checkpoint) for runtime in runtimes},
        "n_students": int(details["student_id"].nunique()),
        "student_sampling": sampling,
        "max_timesteps": args.max_timesteps,
        "response_lags": lags + ["random"],
        "response_budgets": budgets,
        "budget_repetitions": args.budget_repetitions,
        "rt_deltas_normalised_units": rt_deltas,
        "scope": (
            "Matched implementation-level causal-order and fitted-model stability audit. "
            "A one-response flip is the minimum valid discrete edit; results are not "
            "real-world causal effects or a formal robustness guarantee."
        ),
        "checks": checks,
    }
    with (output_dir / "audit.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Matched perturbation audit written to {output_dir}")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
