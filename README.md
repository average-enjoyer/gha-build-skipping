# Cost-aware prediction of CI build failures for skipping GitHub Actions runs: replication package

Data and code for the article "Cost-aware prediction of continuous integration build failures for skipping GitHub Actions runs" by O. V. Maksymov and D. E. Lysenko (submitted to *Herald of Advanced Information Technology*).

The study predicts the outcome of a GitHub Actions workflow run before it starts and skips runs predicted to pass, maximising the saved workflow time subject to a per-project lower bound on the share of failing runs that are still executed. It uses 134,547 labelled push and pull-request runs of the main build-and-test workflows of 24 open-source projects (August 2025 – September 2026).

## Contents

| Path | Content |
|---|---|
| `data/release/dataset_public.parquet` | Pseudonymised dataset: 142,708 labelled runs of 26 projects (the 24 analysed projects and the 2 projects excluded by the data-quality criterion, see `results/excluded.csv`) with labels, durations and all 62 features |
| `data/release/runs_all.parquet` | Identifiers, event, conclusion and timestamps of all 168,969 push and pull-request runs of the 26 workflows, including unlabelled (cancelled, approval-required, skipped) runs; used for the sensitivity analysis of cancelled runs |
| `data/selection.csv` | Decision for each of the 78 candidate repositories: screened and used workflow, language, whether it was selected, and the decision (analysed / excluded after data inspection / not selected / no runs) |
| `data/screening.csv` | Output of the screening of candidates (run counts are capped by the API query) |
| `data/selected.csv` | The 26 collected projects and their workflows |
| `src/` | Data collection, feature extraction and experiment code |
| `results/` | Results reported in the article (CSV, JSON, figures, log) |

### Pseudonymisation

GitHub logins (`actor`, `triggering_actor`), commit author e-mails, the names of all branches other than the default branch and fork names are replaced by salted SHA-256 pseudonyms (consistent within the release); the salt is not published. Raw commit messages are removed; the features derived from them are kept. Run identifiers and commit SHAs are kept for reproducibility, so a run or commit can be looked up on GitHub; please do not try to re-identify contributors.

## Reproducing the results

Tested with Python 3.15 on Linux x86_64.

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
DATASET=data/release/dataset_public.parquet .venv/bin/python src/experiments.py   # about 45 min on 8 cores
.venv/bin/python src/tables.py      # tables of the article -> results/tables.md
.venv/bin/python src/figures.py     # per-project savings figure
```

`src/experiments.py` applies the exclusion criterion, splits all projects by the common dates (train < 2026-05-15 ≤ validation < 2026-07-15 ≤ test, until the end of the data in September 2026), selects hyperparameters on the validation period, calibrates per-project thresholds and evaluates within-project, pooled and cross-project models, the baselines, the default-branch guard variant, the online deployment simulation, the results by run type, the sensitivity to cancelled runs, the feature-group ablation, SHAP and the Wilcoxon tests with Holm correction. LightGBM runs with `deterministic=True`, so the results are reproducible on the same platform.

## Collecting the data anew

GitHub retains workflow run records for a limited period, so a new collection gives a different time window and different numbers; the released dataset is the reference for replication.

```sh
.venv/bin/python src/screen_repos.py data/screening.csv      # screen the candidates (requires `gh auth login`)
.venv/bin/python src/collect_runs.py data/selected.csv       # runs via the GitHub REST API -> data/raw/runs/
.venv/bin/python src/git_features.py data/selected.csv       # clones repositories (~10 GB) -> data/raw/git/
.venv/bin/python src/build_dataset.py                        # -> data/processed/dataset.parquet (contains personal data)
RELEASE_SALT=<random secret> .venv/bin/python src/release_dataset.py   # -> data/release/
```

## License

Code: MIT (`LICENSE`). Data: CC BY 4.0 (`data/LICENSE`).

## Citation

Maksymov O. V., Lysenko D. E. "Cost-aware prediction of continuous integration build failures for skipping GitHub Actions runs". *Herald of Advanced Information Technology* (submitted).
