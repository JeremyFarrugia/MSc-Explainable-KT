# Modelling Studenting Cognitive State and Mastery through Explainable Knowledge Tracing

Source code and experiment configurations for *Modelling Student Cognitive State
and Mastery through Explainable Knowledge Tracing Justification*. The project
compares a reconstruction of XKT with P-XKT on ASSISTments 2009, ASSISTments 2017,
and Synthetic-5. It provides the computations used for the predictive, latent,
and functional evaluations, including the numerical appendix analyses.

## Setup

Use Python 3.11 and run the commands from this repository's root. If using a
GPU, install an appropriate PyTorch build for your system before installing the
other dependencies.

    python -m pip install -r requirements.txt

Obtain observational data from the original providers and store it locally:

- [ASSISTments 2009 Skill Builder](https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010): use the corrected, collapsed Skill Builder release.
- [ASSISTments 2017](https://sites.google.com/view/assistmentsdatamining/dataset): use the action-level competition release.
- [Synthetic-5](https://github.com/chrispiech/DeepKnowledgeTracing/tree/master/data/synthetic): the preparation command can obtain the original response and generating-information files, or use a local copy.

Raw and processed data, data-bearing split manifests, trained weights,
embeddings, run outputs and learner-level diagnostics are not included.
Commands create these locally under ignored directories such as
`processed/` and `outputs/`. Full diagnostics can occupy several gigabytes.
Follow the data providers' terms and do not commit generated artefacts.

## Repository map

| Path | Contents |
|---|---|
| `xkt/`, `e-xkt/` | XKT and P-XKT architectures, data loaders and training code |
| `preprocessing/`, `prepare_synthetic5.py` | Observational adapters, question-embedding pre-training and Synthetic-5 preparation |
| `cv_splits.py`, `cv_tune.py`, `cv_ablate.py` | Student splits, tuning and matched observational evaluation |
| `synthetic5_benchmark.py` | Synthetic-5 tuning, evaluation, and generating-parameter comparisons |
| `fit_irt_baselines.py`, `fit_learning_factor_baselines.py`, `validate_latents.py`, `latent_validation/` | Statistical references and latent-variable evaluation |
| `run_statistical_analysis.py`, `statistical_analysis/` | Paired comparisons, intervals and repeated-fit summaries |
| `configs/` | Model settings, frozen selections and comparison definitions |
| `scripts/` | Numerical diagnostics and appendix summaries |

The `e-xkt` directory, model ID, and some identifiers containing `engagement`
are retained for compatibility with the scripts and run configurations. In
this dissertation, the model is P-XKT and that pathway is the response-process
encoder. It is not a validated measure of engagement.

See the [reproduction guide](docs/reproduction.md) for run order, output names,
and the distinction between using the frozen configurations and retuning.
The numerical evaluation does not require the dissertation's figure scripts.
