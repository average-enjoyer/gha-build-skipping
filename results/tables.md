**Table 1.** Characteristics of the studied projects and workflows (projects in Python: pydantic – numpy; Rust: ruff – bat; TypeScript: vite, vuejs/core; JavaScript: svelte, webpack; Go: prometheus – traefik; Java: guava, kafka; run time is the median run duration)

| Project | Workflow | Runs | Failure rate, % | Run time, min |
|---|---|---|---|---|
| pydantic | CI | 2,951 | 37.4 | 14.2 |
| fastapi | Test | 5,719 | 24.9 | 3.8 |
| mypy | Tests | 4,295 | 17.9 | 28.7 |
| pytest | test | 3,041 | 13.1 | 15.4 |
| matplotlib | Tests | 3,970 | 44.5 | 21.5 |
| celery | Celery | 2,780 | 27.9 | 25.4 |
| numpy | Linux tests | 5,792 | 12.0 | 20.2 |
| ruff | CI | 29,139 | 17.9 | 11.8 |
| tokio | CI | 2,863 | 30.2 | 18.5 |
| nushell | continuous-integration | 4,804 | 21.7 | 12.8 |
| helix | Build | 3,001 | 23.7 | 12.4 |
| tauri | test core | 2,955 | 27.4 | 13.3 |
| bat | CICD | 1,533 | 23.1 | 11.6 |
| vite | CI | 6,109 | 39.2 | 5.4 |
| vuejs/core | ci | 7,845 | 20.6 | 1.5 |
| svelte | CI | 3,928 | 26.3 | 3.7 |
| webpack | Github Actions | 4,987 | 43.8 | 53.2 |
| prometheus | CI | 10,998 | 43.0 | 21.8 |
| hugo | Test | 2,851 | 31.3 | 55.5 |
| cli/cli | Unit and Integration Tests | 2,729 | 5.4 | 9.1 |
| containerd | CI | 6,303 | 56.8 | 39.8 |
| traefik | Test Integration | 3,639 | 12.2 | 12.2 |
| guava | CI | 1,738 | 8.8 | 19.2 |
| kafka | CI | 10,577 | 31.0 | 141.9 |


**Table 2.** Mean offline results over 24 projects at target failure recall R* = 0.9 (the last-status rule has a fixed operating point)

| Approach | ROC AUC | PR AUC | Saved time, % | Failure recall | Projects with R ≥ R* |
|---|---|---|---|---|---|
| Random skipping | 0.502 | 0.254 | 11.4 | 0.890 | 13 |
| Last-status rule | 0.650 | – | 75.0 | 0.487 | – |
| SmartBuildSkip-style | 0.773 | 0.475 | 36.0 | 0.889 | 10 |
| LR, within-project | 0.754 | 0.520 | 35.1 | 0.872 | 11 |
| RF, within-project | 0.761 | 0.507 | 33.0 | 0.883 | 13 |
| LGBM, within-project | 0.759 | 0.512 | 36.1 | 0.877 | 10 |
| LGBM, cross-project | 0.789 | 0.580 | 32.6 | 0.895 | 13 |
| RF, pooled | 0.795 | 0.584 | 35.1 | 0.891 | 12 |
| LGBM, pooled (proposed) | 0.799 | 0.594 | 35.5 | 0.891 | 12 |


**Table 3.** Operating points of the proposed method (pooled LGBM) over 24 projects, offline / online

| Type | R* | Saved time, % (off / on) | Mean recall (off / on) | Projects with R ≥ R* (off / on) | Projects signif. below R* (off / on) |
|---|---|---|---|---|---|
| point | 0.800 | 51.3 / 53.3 | 0.797 / 0.745 | 11 / 11 | 8 / 10 |
| point | 0.900 | 35.5 / 36.6 | 0.891 / 0.868 | 12 / 11 | 8 / 12 |
| point | 0.950 | 24.5 / 24.5 | 0.944 / 0.936 | 12 / 12 | 8 / 10 |
| cons. | 0.800 | 41.1 / 43.3 | 0.846 / 0.804 | 15 / 12 | 4 / 9 |
| cons. | 0.900 | 26.0 / 26.9 | 0.925 / 0.914 | 17 / 15 | 3 / 6 |
| cons. | 0.950 | 11.9 / 12.0 | 0.975 / 0.973 | 20 / 19 | 0 / 1 |


**Table 4.** Comparison of the training settings and of the SmartBuildSkip-style policy at R* = 0.9 over 24 projects, offline / online

| Approach | Saved time, % (off / on) | Mean recall (off / on) | Min recall (off / on) | Projects with R ≥ R* (off / on) |
|---|---|---|---|---|
| LGBM, within-project | 36.1 / 37.6 | 0.877 / 0.833 | 0.713 / 0.534 | 10 / 8 |
| LGBM, cross-project | 32.6 / 34.2 | 0.895 / 0.871 | 0.724 / 0.681 | 13 / 10 |
| SmartBuildSkip-style | 36.0 / 37.2 | 0.889 / 0.862 | 0.728 / 0.630 | 10 / 10 |
| LGBM, pooled (proposed) | 35.5 / 36.6 | 0.891 / 0.868 | 0.710 / 0.670 | 12 / 11 |
| LGBM, pooled, default-branch guard | 28.4 / 28.2 | 0.880 / 0.863 | 0.704 / 0.696 | 11 / 9 |


**Table 5.** Pooled LGBM at R* = 0.9 by run type, summed over the test periods of all projects, without and with the default-branch guard

| Run type | Failing runs | Recall (off / on) | Saved time, % (off / on) | Recall with guard (off / on) | Saved time with guard, % (off / on) |
|---|---|---|---|---|---|
| Pull request | 7,327 | 0.923 / 0.908 | 22.0 / 22.6 | 0.885 / 0.873 | 30.8 / 30.3 |
| Push, default branch | 522 | 0.454 / 0.351 | 73.2 / 75.8 | 1.000 / 1.000 | 0.0 / 0.0 |
| Push, other branch | 284 | 0.789 / 0.771 | 48.9 / 44.8 | 0.729 / 0.697 | 67.1 / 66.7 |
| All runs | 8,133 | 0.888 / 0.868 | 32.6 / 33.3 | 0.887 / 0.875 | 26.7 / 26.2 |


**Table 6.** Feature-group ablation (pooled LGBM, offline, R* = 0.9)

| Feature set | ROC AUC | PR AUC | Saved time, % | Failure recall | Saved time at R = 0.9, % |
|---|---|---|---|---|---|
| All features | 0.799 | 0.594 | 35.5 | 0.891 | 36.6 |
| History + context | 0.793 | 0.581 | 35.7 | 0.884 | 36.1 |
| History only | 0.786 | 0.570 | 35.1 | 0.879 | 36.4 |
| Change + context | 0.659 | 0.390 | 26.9 | 0.862 | 24.3 |
| Context only | 0.649 | 0.377 | 25.2 | 0.868 | 24.3 |
| Change only | 0.579 | 0.308 | 19.4 | 0.857 | 14.7 |
