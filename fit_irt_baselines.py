#!/usr/bin/env python
"""Fit standard IRT baselines on the CV ablation folds.

The fitted item parameters use only each fold's inner training students. Held-out
test metrics are computed causally: a student's ability estimate is updated only
after the current response has first been predicted.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from dataset_support import (
    DATASET_CHOICES,
    resolve_artifact_dataset,
    resolve_dataset_paths,
)
from latent_validation.common import (
    binary_metrics,
    sanitise_for_json,
    summarise_fold_metric,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_BATCH = Path("outputs") / "cv" / "ablations" / "initial-ablations"
DEFAULT_OUTPUT_ROOT = Path("outputs") / "cv" / "irt_baselines"
DEFAULT_MODELS = ["IRT_1PL", "IRT_2PL", "IRT_QMIRT"]
ARTIFACT_VERSION = 2


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=json_default)


def json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def inv_softplus(value: float) -> float:
    return float(math.log(math.expm1(value)))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


@dataclass
class Sequence:
    student_id: int
    q_ids: np.ndarray
    responses: np.ndarray


@dataclass
class InteractionData:
    student_indices: torch.Tensor
    q_ids: torch.Tensor
    responses: torch.Tensor
    student_ids: list[int]


def load_sequences(processed_dir: Path, max_seq_len: int, min_seq_len: int) -> dict[int, Sequence]:
    logs = pd.read_csv(processed_dir / "student_logs.csv")
    logs = logs.sort_values(["student_id", "order_id"])
    sequences: dict[int, Sequence] = {}
    for sid, group in logs.groupby("student_id", sort=False):
        if len(group) < min_seq_len:
            continue
        group = group.iloc[-max_seq_len:]
        sequences[int(sid)] = Sequence(
            student_id=int(sid),
            q_ids=group["question_id"].to_numpy(dtype=np.int64),
            responses=group["correct"].to_numpy(dtype=np.float32),
        )
    return sequences


def build_interactions(sequences: dict[int, Sequence], student_ids: list[int]) -> InteractionData:
    q_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    s_parts: list[np.ndarray] = []
    present_ids: list[int] = []
    for idx, sid in enumerate(student_ids):
        seq = sequences.get(int(sid))
        if seq is None:
            continue
        present_ids.append(int(sid))
        q_parts.append(seq.q_ids)
        y_parts.append(seq.responses)
        s_parts.append(np.full(len(seq.q_ids), len(present_ids) - 1, dtype=np.int64))
    if not q_parts:
        raise ValueError("No interactions found for the supplied students.")
    return InteractionData(
        student_indices=torch.from_numpy(np.concatenate(s_parts)).long(),
        q_ids=torch.from_numpy(np.concatenate(q_parts)).long(),
        responses=torch.from_numpy(np.concatenate(y_parts)).float(),
        student_ids=present_ids,
    )


def build_q_matrix(questions_path: Path, num_questions: int, num_kcs: int) -> torch.Tensor:
    questions = pd.read_csv(questions_path)
    q_matrix = torch.zeros(num_questions, num_kcs, dtype=torch.float32)
    for _, row in questions.iterrows():
        qid = int(row["question_id"])
        raw = "" if pd.isna(row["kc_ids"]) else str(row["kc_ids"])
        if not raw:
            continue
        for kc in raw.split("|"):
            if kc == "":
                continue
            kc_id = int(kc)
            if 0 <= qid < num_questions and 0 <= kc_id < num_kcs:
                q_matrix[qid, kc_id] = 1.0
    return q_matrix


def initial_difficulty(train: InteractionData, num_questions: int) -> tuple[torch.Tensor, torch.Tensor, float]:
    counts = np.bincount(train.q_ids.numpy(), minlength=num_questions).astype(np.float64)
    correct = np.bincount(train.q_ids.numpy(), weights=train.responses.numpy(), minlength=num_questions)
    global_mean = float(train.responses.mean().item())
    smoothed = (correct + 2.0 * global_mean) / (counts + 2.0)
    difficulty = -logit(smoothed).astype(np.float32)
    return torch.from_numpy(difficulty).float(), torch.from_numpy(counts).float(), global_mean


def make_parameters(
    model_name: str,
    n_students: int,
    num_questions: int,
    num_kcs: int,
    init_b: torch.Tensor,
) -> dict[str, torch.Tensor]:
    params: dict[str, torch.Tensor] = {
        "difficulty": torch.nn.Parameter(init_b.clone()),
    }
    if model_name == "IRT_QMIRT":
        params["theta"] = torch.nn.Parameter(torch.zeros(n_students, num_kcs))
        params["disc_raw"] = torch.nn.Parameter(torch.full((num_questions, num_kcs), inv_softplus(0.4)))
    else:
        params["theta"] = torch.nn.Parameter(torch.zeros(n_students))
        if model_name == "IRT_2PL":
            params["disc_raw"] = torch.nn.Parameter(torch.full((num_questions,), inv_softplus(1.0)))
    return params


def parameters_to_device(
    params: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.nn.Parameter]:
    """Move fitted parameters while preserving optimizer-compatible leaves."""

    return {
        key: torch.nn.Parameter(value.detach().to(device))
        for key, value in params.items()
    }


def item_discrimination(model_name: str, params: dict[str, torch.Tensor], q_matrix: torch.Tensor | None = None) -> torch.Tensor | None:
    if model_name == "IRT_2PL":
        return F.softplus(params["disc_raw"]) + 1e-4
    if model_name == "IRT_QMIRT":
        assert q_matrix is not None
        return (F.softplus(params["disc_raw"]) + 1e-4) * q_matrix
    return None


def logits_for(
    model_name: str,
    params: dict[str, torch.Tensor],
    student_idx: torch.Tensor,
    q_ids: torch.Tensor,
    q_matrix: torch.Tensor | None = None,
) -> torch.Tensor:
    b = params["difficulty"][q_ids]
    if model_name == "IRT_1PL":
        return params["theta"][student_idx] - b
    if model_name == "IRT_2PL":
        a = item_discrimination(model_name, params)[q_ids]
        return a * (params["theta"][student_idx] - b)
    if model_name == "IRT_QMIRT":
        assert q_matrix is not None
        disc = item_discrimination(model_name, params, q_matrix)[q_ids]
        theta = params["theta"][student_idx]
        return (theta * disc).sum(dim=1) - b
    raise ValueError(f"Unknown model: {model_name}")


def causal_validation_loss(
    model_name: str,
    params: dict[str, torch.Tensor],
    val_sequences: list[Sequence],
    q_matrix: torch.Tensor | None,
    num_kcs: int,
    args: argparse.Namespace,
    device: torch.device,
) -> float:
    """Evaluate unseen validation students without borrowing train theta[0].

    Every validation student starts at zero ability.  The current response is
    scored first and only then used for an online ability update.
    """

    detached = {key: value.detach() for key, value in params.items()}
    difficulty = detached["difficulty"]
    disc = item_discrimination(
        model_name,
        detached,
        q_matrix if model_name == "IRT_QMIRT" else None,
    )
    losses: list[float] = []
    for sequence in val_sequences:
        theta = torch.zeros(
            num_kcs if model_name == "IRT_QMIRT" else (),
            device=device,
            requires_grad=True,
        )
        for qid, response in zip(sequence.q_ids.tolist(), sequence.responses.tolist()):
            logit = single_student_logit(
                model_name, theta, int(qid), difficulty, disc
            )
            with torch.no_grad():
                losses.append(
                    float(
                        F.binary_cross_entropy_with_logits(
                            logit.reshape(()),
                            torch.tensor(float(response), device=device),
                        ).item()
                    )
                )
            target = torch.tensor(float(response), device=device)
            for _ in range(args.online_steps):
                update_logit = single_student_logit(
                    model_name, theta, int(qid), difficulty, disc
                )
                update_loss = F.binary_cross_entropy_with_logits(
                    update_logit.reshape(()), target
                ) + args.online_theta_reg * theta.pow(2).mean()
                gradient = torch.autograd.grad(update_loss, theta)[0]
                with torch.no_grad():
                    theta -= args.online_lr * gradient
                theta.requires_grad_(True)
    return float(np.mean(losses)) if losses else float("inf")


def fit_model(
    model_name: str,
    train: InteractionData,
    val_sequences: list[Sequence],
    num_questions: int,
    num_kcs: int,
    q_matrix: torch.Tensor,
    init_b: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], list[dict]]:
    params = make_parameters(model_name, len(train.student_ids), num_questions, num_kcs, init_b)
    # ``Parameter.to(cuda)`` returns a non-leaf Tensor when it performs a
    # device copy, which optimizers reject.  Re-wrap the detached device copy
    # so CPU and CUDA both expose leaf Parameters.
    params = parameters_to_device(params, device)
    q_matrix_d = q_matrix.to(device)
    train_si = train.student_indices.to(device)
    train_q = train.q_ids.to(device)
    train_y = train.responses.to(device)
    opt = torch.optim.Adam(params.values(), lr=args.lr)
    best_state: dict[str, torch.Tensor] | None = None
    best_val = float("inf")
    stale = 0
    history: list[dict] = []
    n = len(train_y)
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)

    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(n, generator=generator, device=device)
        total_loss = 0.0
        total_seen = 0
        for start in range(0, n, args.batch_size):
            idx = perm[start : start + args.batch_size]
            logits = logits_for(model_name, params, train_si[idx], train_q[idx], q_matrix_d)
            loss = F.binary_cross_entropy_with_logits(logits, train_y[idx])
            theta = params["theta"]
            reg = args.theta_reg * theta.pow(2).mean()
            reg = reg + args.difficulty_reg * (params["difficulty"] - init_b.to(device)).pow(2).mean()
            disc = item_discrimination(model_name, params, q_matrix_d)
            if disc is not None:
                if model_name == "IRT_QMIRT":
                    mask = q_matrix_d > 0
                    if mask.any():
                        reg = reg + args.discrimination_reg * (disc[mask] - 1.0).pow(2).mean()
                else:
                    reg = reg + args.discrimination_reg * (disc - 1.0).pow(2).mean()
            loss = loss + reg
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(params.values()), 5.0)
            opt.step()
            total_loss += float(loss.item()) * len(idx)
            total_seen += len(idx)

        val_loss = causal_validation_loss(
            model_name,
            params,
            val_sequences,
            q_matrix_d if model_name == "IRT_QMIRT" else None,
            num_kcs,
            args,
            device,
        )
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(total_seen, 1),
            "val_loss": val_loss,
            "validation_protocol": "causal_online_unseen_student",
        }
        history.append(row)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in params.items()}
            stale = 0
        else:
            stale += 1
            if args.patience > 0 and stale >= args.patience:
                break

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in params.items()}
    return best_state, history


def single_student_logit(
    model_name: str,
    theta: torch.Tensor,
    qid: int,
    difficulty: torch.Tensor,
    disc: torch.Tensor | None,
) -> torch.Tensor:
    b = difficulty[qid]
    if model_name == "IRT_1PL":
        return theta - b
    if model_name == "IRT_2PL":
        assert disc is not None
        return disc[qid] * (theta - b)
    assert disc is not None
    return (theta * disc[qid]).sum() - b


def effective_ability(
    model_name: str,
    theta: torch.Tensor,
    qid: int,
    disc: torch.Tensor | None,
) -> float:
    if model_name in {"IRT_1PL", "IRT_2PL"}:
        return float(theta.detach().cpu().reshape(-1)[0])
    assert disc is not None
    return float((theta * disc[qid]).sum().detach().cpu().item())


def fit_student_theta(
    model_name: str,
    q_ids: np.ndarray,
    responses: np.ndarray,
    difficulty: torch.Tensor,
    disc: torch.Tensor | None,
    num_kcs: int,
    steps: int,
    lr: float,
    theta_reg: float,
    device: torch.device,
) -> torch.Tensor:
    if model_name == "IRT_QMIRT":
        theta = torch.zeros(num_kcs, device=device, requires_grad=True)
    else:
        theta = torch.zeros((), device=device, requires_grad=True)
    q_t = torch.from_numpy(q_ids).long().to(device)
    y_t = torch.from_numpy(responses).float().to(device)
    for _ in range(steps):
        logits = torch.stack([single_student_logit(model_name, theta, int(q), difficulty, disc) for q in q_t.tolist()])
        loss = F.binary_cross_entropy_with_logits(logits, y_t) + theta_reg * theta.pow(2).mean()
        grad = torch.autograd.grad(loss, theta)[0]
        with torch.no_grad():
            theta -= lr * grad
        theta.requires_grad_(True)
    return theta.detach()


def evaluate_causal(
    model_name: str,
    state: dict[str, torch.Tensor],
    test_sequences: list[Sequence],
    train_counts: torch.Tensor,
    q_matrix: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict, list[dict]]:
    difficulty = state["difficulty"].to(device)
    disc = item_discrimination(model_name, {k: v.to(device) for k, v in state.items()}, q_matrix.to(device) if model_name == "IRT_QMIRT" else None)
    all_probs: list[float] = []
    all_targets: list[float] = []
    records: list[dict] = []
    cold_steps = 0
    n_steps = 0
    student_slices: list[slice] = []
    cursor = 0

    for student_idx, seq in enumerate(test_sequences):
        theta = torch.zeros(q_matrix.shape[1] if model_name == "IRT_QMIRT" else (), device=device, requires_grad=True)
        pred: list[float] = []
        ability_series: list[float] = []
        difficulty_series: list[float] = []
        disc_series: list[float] = []
        for qid, y in zip(seq.q_ids.tolist(), seq.responses.tolist()):
            with torch.no_grad():
                logit_v = single_student_logit(model_name, theta, int(qid), difficulty, disc)
                p = float(torch.sigmoid(logit_v).item())
            pred.append(p)
            ability_series.append(effective_ability(model_name, theta, int(qid), disc))
            difficulty_series.append(float(difficulty[int(qid)].detach().cpu().item()))
            if disc is None:
                disc_series.append(1.0)
            elif model_name == "IRT_QMIRT":
                disc_series.append(float(torch.linalg.vector_norm(disc[int(qid)]).detach().cpu().item()))
            else:
                disc_series.append(float(disc[int(qid)].detach().cpu().item()))
            cold_steps += int(float(train_counts[int(qid)].item()) <= 0.0)
            n_steps += 1

            y_t = torch.tensor(float(y), device=device)
            for _ in range(args.online_steps):
                logit_train = single_student_logit(model_name, theta, int(qid), difficulty, disc)
                loss = F.binary_cross_entropy_with_logits(logit_train.reshape(()), y_t) + args.online_theta_reg * theta.pow(2).mean()
                grad = torch.autograd.grad(loss, theta)[0]
                with torch.no_grad():
                    theta -= args.online_lr * grad
                theta.requires_grad_(True)

        targets = seq.responses.astype(float).tolist()
        all_probs.extend(pred)
        all_targets.extend(targets)
        student_slices.append(slice(cursor, cursor + len(targets)))
        cursor += len(targets)
        theta_post = fit_student_theta(
            model_name,
            seq.q_ids,
            seq.responses,
            difficulty,
            disc,
            q_matrix.shape[1],
            args.posthoc_steps,
            args.posthoc_lr,
            args.online_theta_reg,
            device,
        )
        rec = {
            "student_idx": student_idx,
            "student_id": seq.student_id,
            "seq_len": int(len(seq.q_ids)),
            "q_ids": seq.q_ids,
            "actual_response": seq.responses,
            "pred_response": np.asarray(pred, dtype=np.float32),
            "irt_ability": np.asarray(ability_series, dtype=np.float32),
            "irt_difficulty": np.asarray(difficulty_series, dtype=np.float32),
            "irt_discrimination": np.asarray(disc_series, dtype=np.float32),
            "theta_posthoc": theta_post.detach().cpu().numpy().astype(np.float32),
        }
        records.append(rec)

    metrics = binary_metrics(all_targets, all_probs, student_slices)
    metrics.update({
        "cold_item_steps": int(cold_steps),
        "cold_item_rate": float(cold_steps / max(n_steps, 1)),
        "validation_protocol": "causal_online_unseen_student",
    })
    return metrics, records


def diagnostic_summary(records: list[dict], model_name: str) -> dict:
    def stats(key: str) -> dict | None:
        vals = [np.asarray(r[key]).reshape(-1) for r in records if key in r]
        if not vals:
            return None
        arr = np.concatenate(vals)
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    return {
        "model": model_name,
        "n_students": len(records),
        "n_steps": int(sum(int(r["seq_len"]) for r in records)),
        "pred_response": stats("pred_response"),
        "actual_response": stats("actual_response"),
        "irt_ability": stats("irt_ability"),
        "irt_difficulty": stats("irt_difficulty"),
        "irt_discrimination": stats("irt_discrimination"),
        "theta_posthoc": stats("theta_posthoc"),
    }


def save_item_params(
    path: Path,
    model_name: str,
    state: dict[str, torch.Tensor],
    train_counts: torch.Tensor,
    q_matrix: torch.Tensor,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    difficulty = state["difficulty"].detach().cpu().numpy()
    disc = item_discrimination(model_name, state, q_matrix if model_name == "IRT_QMIRT" else None)
    disc_np = disc.detach().cpu().numpy() if disc is not None else None
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["question_id", "difficulty", "discrimination", "train_count"])
        for qid in range(len(difficulty)):
            if disc_np is None:
                dval = 1.0
            elif model_name == "IRT_QMIRT":
                dval = float(np.linalg.norm(disc_np[qid]))
            else:
                dval = float(disc_np[qid])
            writer.writerow([qid, float(difficulty[qid]), dval, int(train_counts[qid].item())])


def write_comparison_csv(path: Path, summary: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["tag", "model", "metric", "mean", "std", "fold_values"])
        for model_name, model_summary in summary["models"].items():
            for metric in [
                "auc_global", "auc_macro", "log_loss", "brier", "accuracy",
                "balanced_accuracy", "mcc", "calibration_intercept",
                "calibration_slope", "ece", "cold_item_rate",
            ]:
                payload = model_summary.get(metric)
                if not isinstance(payload, dict):
                    continue
                writer.writerow([
                    model_name,
                    "irt",
                    metric,
                    payload["mean"],
                    payload["std"],
                    json.dumps(payload["values"]),
                ])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit standard IRT baselines on ablation CV folds.")
    parser.add_argument("--tag", default=None, help="Output tag. Defaults to irt_<timestamp>.")
    parser.add_argument("--ablation-batch", type=Path, default=DEFAULT_BATCH)
    parser.add_argument(
        "--dataset", choices=DATASET_CHOICES, default=None,
        help="Optional compatibility check; normally inferred from ablation metadata.",
    )
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--anchor-model", default="A1_exkt_full")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=DEFAULT_MODELS)
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=200)
    parser.add_argument("--min-seq-len", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--theta-reg", type=float, default=1e-3)
    parser.add_argument("--difficulty-reg", type=float, default=1e-4)
    parser.add_argument("--discrimination-reg", type=float, default=1e-3)
    parser.add_argument("--online-steps", type=int, default=1)
    parser.add_argument("--online-lr", type=float, default=0.2)
    parser.add_argument("--online-theta-reg", type=float, default=1e-3)
    parser.add_argument("--posthoc-steps", type=int, default=20)
    parser.add_argument("--posthoc-lr", type=float, default=0.1)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata_path = args.ablation_batch / "batch_metadata.json"
    if not metadata_path.exists():
        metadata_path = args.ablation_batch / args.anchor_model / "run_metadata.json"
    source_metadata = read_json(metadata_path) if metadata_path.exists() else {}
    args.dataset = resolve_artifact_dataset(
        source_metadata, args.dataset, str(args.ablation_batch)
    )
    paths = resolve_dataset_paths(
        args.dataset, ROOT, processed_dir=args.processed_dir
    )
    args.processed_dir = paths.processed_dir
    tag = args.tag or "irt_" + datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    run_dir = args.output_root / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")

    anchor_summary = read_json(args.ablation_batch / args.anchor_model / "summary_metrics.json")
    fold_ids = [int(f) for f in anchor_summary.get("fold_ids", [])]
    if args.max_folds is not None:
        fold_ids = [f for f in fold_ids if f < args.max_folds]
    if not fold_ids:
        raise SystemExit("No folds selected.")

    print(f"Loading sequences from {args.processed_dir}...")
    sequences = load_sequences(args.processed_dir, args.max_seq_len, args.min_seq_len)
    num_questions = int(pd.read_csv(args.processed_dir / "questions.csv")["question_id"].max()) + 1
    num_kcs = len(pd.read_csv(args.processed_dir / "kcs.csv"))
    q_matrix = build_q_matrix(args.processed_dir / "questions.csv", num_questions, num_kcs)

    metadata = {
        "dataset": args.dataset,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "tag": tag,
        "ablation_batch": str(args.ablation_batch),
        "anchor_model": args.anchor_model,
        "models": args.models,
        "fold_ids": fold_ids,
        "device": str(device),
        "artifact_version": ARTIFACT_VERSION,
        "causal_metrics": True,
        "posthoc_theta_used_for_metrics": False,
        "validation_protocol": "causal_online_unseen_student",
    }
    write_json(run_dir / "run_metadata.json", metadata)
    write_json(run_dir / "irt_config_snapshot.json", vars(args))

    per_model_fold_metrics: dict[str, list[dict]] = {model: [] for model in args.models}
    for fold_id in fold_ids:
        split_path = args.ablation_batch / args.anchor_model / "folds" / f"fold_{fold_id}" / "student_split.json"
        split = read_json(split_path)
        train_ids = [int(s) for s in split["inner_train_ids"]]
        val_ids = [int(s) for s in split["inner_val_ids"]]
        test_ids = [int(s) for s in split["test_ids"]]
        print(f"Fold {fold_id}: {len(train_ids)} train / {len(val_ids)} val / {len(test_ids)} test students")
        train = build_interactions(sequences, train_ids)
        val_sequences = [sequences[sid] for sid in val_ids if sid in sequences]
        test_sequences = [sequences[sid] for sid in test_ids if sid in sequences]
        init_b, train_counts, global_mean = initial_difficulty(train, num_questions)

        for model_name in args.models:
            model_dir = run_dir / "folds" / f"fold_{fold_id}" / model_name
            metrics_path = model_dir / "fold_metrics.json"
            if metrics_path.exists() and (model_dir / "diagnostics.pkl").exists():
                metrics = read_json(metrics_path)
                if metrics.get("artifact_version") == ARTIFACT_VERSION:
                    per_model_fold_metrics[model_name].append(metrics)
                    print(f"  {model_name}: compatible fold artifacts found, skipping")
                    continue
            print(f"  {model_name}: fitting...")
            model_dir.mkdir(parents=True, exist_ok=True)
            state, history = fit_model(
                model_name,
                train,
                val_sequences,
                num_questions,
                num_kcs,
                q_matrix,
                init_b,
                args,
                device,
            )
            metrics, records = evaluate_causal(
                model_name,
                state,
                test_sequences,
                train_counts,
                q_matrix,
                args,
                device,
            )
            metrics.update(
                {
                    "model": model_name,
                    "artifact_version": ARTIFACT_VERSION,
                    "fold_id": fold_id,
                    "n_train_students": len(train.student_ids),
                    "n_val_students": len(val_sequences),
                    "n_test_students": len(test_sequences),
                    "global_train_correct_rate": global_mean,
                    "best_epoch": int(np.argmin([h["val_loss"] for h in history]) + 1) if history else None,
                    "causal_metrics": True,
                    "posthoc_theta_used_for_metrics": False,
                    "validation_protocol": "causal_online_unseen_student",
                }
            )
            torch.save(state, model_dir / "params.pt")
            write_json(model_dir / "training_history.json", history)
            write_json(metrics_path, metrics)
            save_item_params(model_dir / "item_params.csv", model_name, state, train_counts, q_matrix)
            with (model_dir / "diagnostics.pkl").open("wb") as fh:
                pickle.dump({"model": model_name, "num_kcs": num_kcs, "records": records}, fh)
            write_json(model_dir / "diagnostics_summary.json", diagnostic_summary(records, model_name))
            per_model_fold_metrics[model_name].append(metrics)
            print(
                f"  {model_name}: AUC={metrics['auc_global']:.5f}, "
                f"loss={metrics['loss']:.5f}, cold={metrics['cold_item_rate']:.3%}"
            )

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "tag": tag,
        "ablation_batch": str(args.ablation_batch),
        "fold_ids": fold_ids,
        "models": {},
    }
    for model_name, folds in per_model_fold_metrics.items():
        model_summary = {
            "tag": model_name,
            "model": "irt",
            "fold_ids": [int(f["fold_id"]) for f in folds],
            "folds": folds,
        }
        for metric in [
            "auc_global", "auc_macro", "log_loss", "loss", "brier",
            "accuracy", "balanced_accuracy", "mcc", "calibration_intercept",
            "calibration_slope", "ece", "cold_item_rate",
        ]:
            model_summary[metric] = summarise_fold_metric(
                f.get(metric) for f in folds
            )
        model_summary["n_steps"] = int(sum(int(f.get("n_steps", 0)) for f in folds))
        model_summary["n_macro_students"] = int(sum(int(f.get("n_macro_students", 0)) for f in folds))
        summary["models"][model_name] = model_summary

    write_json(run_dir / "summary_metrics.json", sanitise_for_json(summary))
    write_comparison_csv(run_dir / "comparison_metrics.csv", summary)
    print(f"IRT baseline run written to {run_dir}")


if __name__ == "__main__":
    main()
