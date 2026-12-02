# Morgan fingerprints for predicting blood–brain barrier permeability

[Project page](https://sane-kun.github.io/bbb-permeability/) · [Full report (PDF)](docs/assets/bbb-report.pdf) · [Results notebook](notebooks/reproduce_results.ipynb)

**Liu Rongxi, Peking University.** Course project for *Fundamentals of Python Programming for Health Data Science*.

This project tested whether Morgan fingerprints improve predictions for compounds with unfamiliar scaffolds. Three models were evaluated with and without fingerprints on three scaffold splits of 7,802 B3DB compounds. On all three scaffold splits, the fingerprint improved ranking for logistic regression and random forest. The directed message-passing neural network showed no clear ranking benefit. Its primary split change in ROC-AUC was −0.0091 (95% scaffold bootstrap interval −0.0278 to +0.0085).

## Reproduce the main results

The notebook starts from saved per-molecule test probabilities. It recomputes ROC-AUC and changes in correct classifications for all three models and splits, then examines similarity groups and the two compounds in Figure 4. Model weights and a GPU are unnecessary.

From the repository root in a Python environment, run:

```sh
python -m pip install -r requirements.txt
jupyter lab notebooks/reproduce_results.ipynb
```

Run all cells in order. The notebook includes its outputs for reading directly on GitHub. To rerun the bootstrap, similarity analysis, or model fitting, see the [analysis and training instructions](environment/README.md).

## Materials

| Directory | Contents |
| --- | --- |
| [data](data/README.md) | Original B3DB classification snapshot, standardized molecules, six descriptors and three frozen scaffold splits |
| [config](config/) and [scripts](scripts/) | Model definitions, training settings, evaluation and figure generation |
| [results/training](results/training/) | Candidate settings, training curves, validation predictions and selected models' metrics |
| [results/predictions](results/predictions/) | Held-out probabilities for the primary model comparisons and the random forest sensitivity analysis |
| [results/evaluation](results/evaluation/) | Paired model comparisons, 2,000 bootstrap draws, nearest training neighbors and case examples |
| [figures/data](figures/data/) | Tables behind the four report figures |
| [report](report/) and [docs](docs/) | LaTeX report source and the GitHub Pages showcase with figures and PDF |

## Data attribution

Meng, F., Xi, Y., Huang, J. & Ayers, P. W. A curated diverse molecular database of blood–brain barrier permeability with chemical descriptors. *Scientific Data* **8**, 289 (2021). [Paper](https://doi.org/10.1038/s41597-021-01069-5) · [B3DB repository](https://github.com/theochem/B3DB) · [B3DB license (CC0 1.0)](https://github.com/theochem/B3DB/blob/main/LICENSE)
