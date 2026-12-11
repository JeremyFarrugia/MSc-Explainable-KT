"""Export the fANOVA importance estimates used in the methodology appendix."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

STUDIES = (
    ("ASSISTments 2009", "XKT", "xkt-tune-v1"),
    ("ASSISTments 2009", "P-XKT", "exkt-tune-v1"),
    ("ASSISTments 2017", "XKT", "assist2017_seed42_xkt"),
    ("ASSISTments 2017", "P-XKT", "assist2017_seed42"),
)


def build_parameter_importances(output: Path, study_root: Path) -> None:
    import optuna
    from optuna.importance import FanovaImportanceEvaluator, get_param_importances

    rows: list[dict] = []
    for dataset, model, tag in STUDIES:
        database = study_root / tag / "study.db"
        if not database.is_file():
            raise FileNotFoundError(f"Missing tuning artefact: {database}")
        storage = f"sqlite:///{database.as_posix()}"
        summaries = optuna.study.get_all_study_summaries(storage=storage)
        if len(summaries) != 1:
            raise RuntimeError(f"Expected one study in {database}, found {len(summaries)}")
        study = optuna.load_study(
            study_name=summaries[0].study_name,
            storage=storage,
        )
        importances = get_param_importances(
            study, evaluator=FanovaImportanceEvaluator(seed=42)
        )
        for parameter, importance in importances.items():
            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "parameter": parameter,
                    "importance": importance,
                }
            )

    frame = pd.DataFrame(rows)
    frame.to_csv(output / "hyperparameter_importances.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=Path("outputs/cv/studies"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cv/tuning_summary"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    build_parameter_importances(args.output_dir, args.study_root)


if __name__ == "__main__":
    main()
