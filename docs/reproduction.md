# Reproducing the numerical evaluation

Run commands from the repository root. The examples below use a POSIX shell.
For long jobs, use the device appropriate to your installation. The dissertation
training environment used Python 3.11, PyTorch 2.5.1 with CUDA 12.4, and an
NVIDIA L40S. The thesis records the full software environment.

## Observational datasets

Obtain the releases named in the README and substitute the local filenames
below where necessary:

    python -m preprocessing.run --adapter assistments2009 \
      --input data/assist2009-skill-builder.csv --output processed
    python -m preprocessing.run --adapter assistments2017 \
      --input data/assist2017.csv --output processed/assist2017
    python cv_splits.py --dataset assist2009 \
      --out outputs/cv/splits/assist2009_seed42.json
    python cv_splits.py --dataset assist2017 \
      --out outputs/cv/splits/assist2017_seed42.json

The split commands use seed 42, five folds per pool, a 30% development pool
and a 70% evaluation pool. The default minimum is ten retained interactions;
the loaders keep the most recent 200. Manifests preserve membership across
models and need to be regenerated on the same input release.

### Fit and compare the reported configurations

The exact model selections are in 'configs/selected/'. This folder contains
only the settings used to define the runs; it is not an export of the study
databases, checkpoints or run summaries. To rerun the selections:

    python cv_ablate.py --dataset assist2009 --config-dir configs/ablations \
      --split-manifest outputs/cv/splits/assist2009_seed42.json \
      --tag initial-ablations --diagnostics full --device auto
    python cv_ablate.py --dataset assist2017 --config-dir configs/ablations \
      --split-manifest outputs/cv/splits/assist2017_seed42.json \
      --xkt-best-config configs/selected/assist2017_xkt.json \
      --exkt-best-config configs/selected/assist2017_exkt.json \
      --exclude 'A23*.json' --exclude 'A24*.json' \
      --tag assist2017-ablations --diagnostics full --device auto

The batch definitions default to the 2009 selections. Always override both
base configurations for 2017. A23 and A24 are 2009-only exploratory checks.
The runners generate their own fold-specific PEBG caches. Do not substitute
an embedding file fitted to the entire dataset. Each run writes held-out
metrics, checkpoints and optional diagnostics under 'outputs/cv/ablations/'.

For the repeated-fit analysis, generate seeds 43–46 after both main
manifests exist:

    python scripts/run_seed_extensions.py --seeds 43 44 45 46 --device auto

This keeps the development/evaluation membership fixed while reassigning
evaluation folds and varying fitting randomness.

### Optional: repeat hyperparameter selection

The frozen-selection runs above do not require retuning. To repeat a study, use
the development pool with 50 trials per dataset/model combination:

    python cv_tune.py --dataset assist2009 --model xkt \
      --split-manifest outputs/cv/splits/assist2009_seed42.json \
      --study-name xkt-tune-v1 --pool tune --n-trials 50 --device auto

Repeat with 'e-xkt' for P-XKT and with the 2017 dataset and manifest. The
study names for the fANOVA appendix calculation are 'xkt-tune-v1',
'exkt-tune-v1', 'assist2017_seed42_xkt', and 'assist2017_seed42',
respectively. New selections are written to the local study directory.
Keep them separate from the released selections used for the reported runs.

## Synthetic-5

    python prepare_synthetic5.py --variants 0-19
    python synthetic5_benchmark.py evaluate --tag synthetic5-mechanisms-v1 \
      --xkt-best-config configs/selected/synthetic5_xkt.json \
      --exkt-best-config configs/selected/synthetic5_exkt.json --device auto
    python synthetic5_benchmark.py report \
      --run-dir outputs/synthetic5/runs/synthetic5-mechanisms-v1

Evaluation defaults to held-out variants 5–19 and retains the original
student-level train/test division inside each variant. Both the main
mechanism comparisons and the subsequent sensitivities are in
'configs/synthetic5/mechanism_suite.json'. The report saves prediction,
generating-difficulty comparisons, the training-only item-rate reference,
and routing and update diagnostics. For optional retuning, use the 'tune'
subcommand separately for 'xkt' and 'e-xkt' with variants 0–4, 30 trials,
and distinct study names. The timing loss and RT input are disabled on
this dataset. P1 retains the detached encoder, while P4 specifically
removes it.

## Statistical references and latent evaluation

The example below uses the 2009 run tags expected by the supplied statistical
configuration:

    python fit_irt_baselines.py --dataset assist2009 \
      --ablation-batch outputs/cv/ablations/initial-ablations \
      --tag initial-ablations-irt-v2 --device auto
    python fit_learning_factor_baselines.py --dataset assist2009 \
      --ablation-batch outputs/cv/ablations/initial-ablations \
      --tag initial-ablations-learning-factors
    python validate_latents.py --dataset assist2009 \
      --ablation-batch outputs/cv/ablations/initial-ablations \
      --model-tags M1_xkt_baseline A1_exkt_full \
      --irt-run outputs/cv/irt_baselines/initial-ablations-irt-v2 \
      --learning-run outputs/cv/learning_factor_baselines/initial-ablations-learning-factors \
      --tag assist2009-latents-v2

For 2017, use dataset 'assist2017', batch 'assist2017-ablations', IRT tag
'assist2017-irt-v2', learning-factor tag 'assist2017-learning-factors', and
validation tag 'assist2017-latents-v2'. The latent evaluator writes the fold-wise
comparisons, item-controlled degree of agreement, difficulty diagnostics,
matched cross-fold statistics and 'interpretability_audit.json'. For the
signed-difficulty and routing ablations, use the corresponding model IDs in
'--model-tags' and a separate report tag. The interpretability audit includes
the largest overall and off-tag contribution-removal results.

The statistical plans refer to those tags and the Synthetic-5 run named
above. If using other names, set the paths in a local copy of the plan:

    python run_statistical_analysis.py \
      --config configs/statistical_analysis/final_targeted.json \
      --tag final-targeted-v1
    python run_statistical_analysis.py \
      --config configs/statistical_analysis/post_inspection_extensions.json \
      --tag post-inspection-extensions-v1

## Functional audits and appendix data

| Evidence | Command or entry point |
|---|---|
| Causal ordering and matched history perturbations | 'python scripts/run_perturbation_extension.py --device auto'. This calls the per-fold perturbation audit and then combines fold-, learner- and intervention-level results. |
| Routing alignment, leakage distribution and per-item audit | 'python scripts/analyze_kc_routing.py --batch-dir outputs/cv/ablations/initial-ablations --processed-dir processed --output-dir outputs/cv/routing/assist2009'. Repeat with the 2017 batch and 'processed/assist2017'. |
| ASSISTments filtering-gap audit | 'python scripts/audit_removed_action_blocks.py --assist2009 data/assist2009-skill-builder.csv --assist2017 data/assist2017.csv'. |
| Exploratory forgetting-gate diagnostics | 'python scripts/analyze_forgetting_gate_ablation.py'. Uses M1, A1, A23 and A24 from the 2009 batch. |
| Concept co-occurrence, behavioural association and response time by question type | 'python scripts/analyze_dataset_relationships.py'. The 2017 latent comparisons use the matched seed-45 run with full diagnostics, rather than substituting the primary 2017 batch. Paths can be overridden with '--help'. |
| Retained-dataset summaries, Synthetic-5 supplement, learner-example selection, history example and relevance variability | 'python scripts/summarise_appendix_data.py'. Use '--only datasets', '--only synthetic', '--only learners', '--only history' or '--only perception' to regenerate individual parts. |
| fANOVA importance estimates | 'python scripts/summarise_tuning.py', using the four observational study databases generated by the optional tuning commands. |

These commands produce local numerical results only. Dissertation figures,
generated tables, and learner-level artefacts are not part of the repository.
