# Analysis and training

## Evaluation from saved predictions

Run commands from the root of a working copy. The evaluation scripts write tables to `results/evaluation/`. They use the saved test probabilities, scaffold assignments, fingerprint cache and random forest validation summaries.

```sh
python scripts/evaluate_test.py
python scripts/similarity_test.py
```

The first script pairs model versions within each split and random seed, then resamples scaffolds on the primary split for the 95% intervals. The second computes each test compound's closest training neighbor using Morgan fingerprints, groups compounds into similarity thirds within each split, and evaluates changes at a probability threshold of 0.5. The settings are in [test_evaluation.json](../config/test_evaluation.json).

Install the [notebook dependencies](../requirements.txt) plus RDKit for this workflow. For the original report figures, install SciPy, FontTools and Matplotlib 3.6 or newer, then run `python scripts/plot_figure1.py` through `python scripts/plot_figure4.py`. These scripts expect regular and bold Arial fonts discoverable by Matplotlib. They write the plots to `figures/` and their source tables to `figures/data/`.

## Refit the models

The original training run used Linux, Python 3.11.16, NumPy 1.26.4, pandas 3.0.5, SciPy 1.13.1, scikit-learn 1.6.1, joblib 1.6.0, RDKit 2026.03.6 and PyTorch 2.8.0. All three models were fitted on CPU. The archived D-MPNN run used eight compute threads. The training scripts use Linux process-affinity APIs. The original standardized table was produced with RDKit 2026.03.3-sch; use the archived table to preserve the study cohort.

Install the [recorded training dependencies](requirements-training.txt) in a separate Python 3.11 environment on Linux (`python -m pip install -r environment/requirements-training.txt`). Run the following in a working copy so that newly generated models and tables remain separate from the archived study results.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 GFORTRAN_UNBUFFERED_ALL=y
python scripts/train_logistic.py train > logs/logistic_train.log 2>&1
python scripts/rebuild_logistic_tables.py results/training
python scripts/train_forest.py train
python scripts/train_dmpnn.py
```

The archived table, fingerprint cache and data audit are included. To regenerate them, first run `python prepare_b3db.py` and then `python scripts/prepare.py` in a fresh copy. The three fitting scripts read these inputs and select settings or checkpoints by validation ROC-AUC. They write local checkpoints under `models/`.

The [pre-scoring manifest](../logs/prescore_model_manifest.tsv) records the original checkpoint identities, selected roles and SHA-256 hashes. The historical scoring and checkpoint-verification scripts check those hashes before loading model files. The repository distributes the resulting probabilities and model-selection records; the original checkpoint binaries are omitted. A refit in another software environment can yield different checkpoint hashes. Use the evaluation workflow above to reproduce the published comparisons directly from their archived inputs.
