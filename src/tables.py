"""Render the paper's tables (Markdown) from results/*.csv into results/tables.md."""
import os
from pathlib import Path

import pandas as pd
from scipy.stats import binom

ROOT = Path(__file__).resolve().parent.parent
RES = Path(os.environ.get("RESULTS", ROOT / "results"))
TARGETS = (0.8, 0.9, 0.95)


def fmt(v):
    return f"{v:.3f}" if isinstance(v, float) and abs(v) < 1 else str(v)


def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


pct = lambda s: round(float(s) * 100, 1)

ds = pd.read_csv(RES / "dataset_summary.csv")
t1 = pd.DataFrame({
    "Project": [r if r.split("/")[1] in ("core", "cli") else r.split("/")[1] for r in ds["repo"]],
    "Workflow": ds["workflow"],
    "Runs": ds["runs"].map("{:,}".format), "Failure rate, %": (ds["fail_rate"] * 100).round(1),
    "Run time, min": ds["median_duration_min"].round(1)})

a = pd.read_csv(RES / "main_results.csv")
names = {"Random": "Random skipping", "LastStatus": "Last-status rule",
         "SBS": "SmartBuildSkip-style", "LR": "LR, within-project", "RF": "RF, within-project",
         "LGBM": "LGBM, within-project", "LGBM-CP": "LGBM, cross-project",
         "RF-Pooled": "RF, pooled", "LGBM-Pooled": "LGBM, pooled (proposed)"}
g = a.groupby("model").mean(numeric_only=True).reindex(list(names))
met = lambda m, r: int((a[a["model"] == m][f"fail_recall@{r}"] >= r).sum())
t2 = pd.DataFrame({
    "Approach": [names[m] for m in g.index],
    "ROC AUC": g["roc_auc"].round(3),
    "PR AUC": g["pr_auc"].round(3).astype(object).where(g["pr_auc"].notna(), "–"),
    "Saved time, %": [pct(v) for v in g["time_saved@0.9"].fillna(g["time_saved@rule"])],
    "Failure recall": g["fail_recall@0.9"].fillna(g["fail_recall@rule"]).round(3),
    "Projects with R ≥ R*": ["–" if m == "LastStatus" else met(m, 0.9) for m in g.index]})

on = pd.read_csv(RES / "online_results.csv")
test_fail = ds.set_index("repo")["test_fail"]


def below(recalls, repos, r):
    """Projects whose test recall is significantly below the target (one-sided exact binomial
    test at the 0.05 level, given the number of failing test runs of the project)."""
    n = test_fail.reindex(repos).to_numpy()
    caught = (recalls.to_numpy() * n).round()
    return int((binom.cdf(caught, n, r) < 0.05).sum())


def op_rows(model, label, targets=TARGETS, col="Approach"):
    rows = []
    for r in targets:
        off = a[a["model"] == model]
        o = on[(on["model"] == model) & (on["target"] == r)]
        rows.append({col: label, "R*": r,
                     "Saved time, % (off / on)": f"{pct(off[f'time_saved@{r}'].mean())} / {pct(o['time_saved'].mean())}",
                     "Mean recall (off / on)": f"{off[f'fail_recall@{r}'].mean():.3f} / {o['fail_recall'].mean():.3f}",
                     "Min recall (off / on)": f"{off[f'fail_recall@{r}'].min():.3f} / {o['fail_recall'].min():.3f}",
                     "Projects with R ≥ R* (off / on)": f"{int((off[f'fail_recall@{r}'] >= r).sum())} / {int((o['fail_recall'] >= r).sum())}",
                     "Projects signif. below R* (off / on)": f"{below(off[f'fail_recall@{r}'], off['repo'], r)} / {below(o['fail_recall'], o['repo'], r)}"})
    return rows


t3 = pd.DataFrame(op_rows("LGBM-Pooled", "point", col="Calibration")
                  + op_rows("LGBM-Pooled-Cons", "cons.", col="Calibration"))
t3 = t3.drop(columns=["Min recall (off / on)"]).rename(columns={"Calibration": "Type"})
t4 = pd.DataFrame(op_rows("LGBM", "LGBM, within-project", (0.9,)) + op_rows("LGBM-CP", "LGBM, cross-project", (0.9,))
                  + op_rows("SBS", "SmartBuildSkip-style", (0.9,)) + op_rows("LGBM-Pooled", "LGBM, pooled (proposed)", (0.9,))
                  + op_rows("LGBM-Pooled-Main", "LGBM, pooled, default-branch guard", (0.9,)))
t4 = t4.drop(columns=["R*", "Projects signif. below R* (off / on)"])

ab = pd.read_csv(RES / "ablation.csv").groupby("model").mean(numeric_only=True)
order = {"all": "All features", "all-change": "History + context", "history": "History only",
         "all-history": "Change + context", "context": "Context only", "change": "Change only"}
ab = ab.reindex(list(order))
t5 = pd.DataFrame({"Feature set": list(order.values()), "ROC AUC": ab["roc_auc"].round(3).values,
                   "PR AUC": ab["pr_auc"].round(3).values, "Saved time, %": [pct(v) for v in ab["time_saved@0.9"]],
                   "Failure recall": ab["fail_recall@0.9"].round(3).values,
                   "Saved time at R = 0.9, %": [pct(v) for v in ab["time_saved_matched@0.9"]]})

ev = pd.read_csv(RES / "by_event.csv")
types = {"pr": "Pull request", "main": "Push, default branch", "push": "Push, other branch"}


def ev_cell(model, et, col, scale=1.0, nd=3):
    vals = []
    for mode in ("offline", "online"):
        g = ev[(ev["model"] == model) & (ev["mode"] == mode)]
        if et == "all":
            g = g.assign(caught=g["fail_recall"] * g["failures"])
            v = {"fail_recall": g["caught"].sum() / g["failures"].sum(),
                 "time_saved": g["saved_h"].sum() / g["total_h"].sum()}[col]
        else:
            v = g[g["event_type"] == et][col].iloc[0]
        vals.append(f"{v * scale:.{nd}f}")
    return " / ".join(vals)


t6 = pd.DataFrame([{
    "Run type": types.get(et, "All runs"),
    "Failing runs": f"{int(ev[(ev['model'] == 'LGBM-Pooled') & (ev['mode'] == 'offline') & ((ev['event_type'] == et) | (et == 'all'))]['failures'].sum()):,}",
    "Recall (off / on)": ev_cell("LGBM-Pooled", et, "fail_recall"),
    "Saved time, % (off / on)": ev_cell("LGBM-Pooled", et, "time_saved", 100, 1),
    "Recall with guard (off / on)": ev_cell("LGBM-Pooled-Main", et, "fail_recall"),
    "Saved time with guard, % (off / on)": ev_cell("LGBM-Pooled-Main", et, "time_saved", 100, 1)}
    for et in ("pr", "main", "push", "all")])

out = ["**Table 1.** Characteristics of the studied projects and workflows (projects in Python: pydantic – numpy; Rust: ruff – bat; TypeScript: vite, vuejs/core; JavaScript: svelte, webpack; Go: prometheus – traefik; Java: guava, kafka; run time is the median run duration)\n", md(t1),
       "\n\n**Table 2.** Mean offline results over 24 projects at target failure recall R* = 0.9 (the last-status rule has a fixed operating point)\n", md(t2),
       "\n\n**Table 3.** Operating points of the proposed method (pooled LGBM) over 24 projects, offline / online\n", md(t3),
       "\n\n**Table 4.** Comparison of the training settings and of the SmartBuildSkip-style policy at R* = 0.9 over 24 projects, offline / online\n", md(t4),
       "\n\n**Table 5.** Pooled LGBM at R* = 0.9 by run type, summed over the test periods of all projects, without and with the default-branch guard\n", md(t6),
       "\n\n**Table 6.** Feature-group ablation (pooled LGBM, offline, R* = 0.9)\n", md(t5)]
(RES / "tables.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
