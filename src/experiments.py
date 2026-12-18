"""Run all experiments on data/processed/dataset.parquet and write tables/figures to results/.

All projects share one chronological split by calendar date: training runs were created
and finished before TRAIN_END, validation runs (hyperparameter selection and skip-threshold
calibration) were created and finished in [TRAIN_END, TEST_START), test runs were created
from TEST_START on. No model sees a run that finished after the start of a period it is
evaluated on, in any project.

Two evaluation modes are reported:
- offline: features are taken from the dataset, i.e. history features use the outcomes of
  all earlier runs, as in most build-prediction studies;
- online (deployment simulation): during the test period history features are recomputed
  from executed runs only, because a skipped run reveals no outcome.

Runs whose head commit could not be obtained (git_ok == 0, e.g. force-pushed away) have no
change features; they are kept in the history of other runs but excluded from training and
evaluation, and in the online replay they are always executed.
"""
import heapq
import itertools
import json
import os
import platform
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import beta, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import History  # noqa: E402  (same history definition as the dataset)

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
RES = Path(os.environ.get("RESULTS", ROOT / "results"))
RES.mkdir(exist_ok=True)
SEED = 42
TARGET_RECALLS = [0.8, 0.9, 0.95]
CONF = 0.9  # confidence of the conservative threshold calibration
TRAIN_END = pd.Timestamp("2026-05-15", tz="UTC")
TEST_START = pd.Timestamp("2026-07-15", tz="UTC")

HIST_STATS = ("n", "fail_rate", "prev_fail", "consec_fail", "recent_fail_rate", "hours_since")
HIST = [f"{p}_{s}" for p in ("br", "au", "pj", "mn") for s in HIST_STATS]
CHANGE = ["files", "added", "deleted", "dirs", "commits", "only_docs", "only_tests",
          "touches_ci", "touches_build"] + [f"{p}_{c}" for p in ("files", "churn")
                                            for c in ("src", "test", "docs", "ci", "build")]
CONTEXT = ["is_pr", "is_default_branch", "is_fork", "is_bot", "hour", "weekday",
           "author_prior_commits", "msg_len", "msg_lines", "kw_fix", "kw_docs", "kw_test",
           "kw_refactor", "kw_deps", "kw_ci", "kw_wip", "kw_revert", "kw_merge", "kw_feat"]
GROUPS = {"history": HIST, "change": CHANGE, "context": CONTEXT}
FEATS = HIST + CHANGE + CONTEXT
BR_PREV = FEATS.index("br_prev_fail")

# hyperparameter grids, searched on the validation period (selection by ROC AUC)
GRIDS = {
    "LR": [{"C": c} for c in (1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0)],
    "RF": [{"min_samples_leaf": l, "max_features": f} for l in (1, 5, 20, 50, 100, 200) for f in ("sqrt", 0.5)],
    "LGBM": [{"num_leaves": nl, "min_child_samples": mc, "n_estimators": ne}
             for nl in (3, 7, 15, 31, 63) for mc in (5, 20, 100, 400) for ne in (30, 60, 100, 300, 600, 1000)],
}


def make_model(name, **hp):
    if name == "LR":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=3000, class_weight="balanced", C=hp.get("C", 1.0)))
    if name == "RF":
        return make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(
            n_estimators=300, min_samples_leaf=hp.get("min_samples_leaf", 3),
            max_features=hp.get("max_features", "sqrt"), n_jobs=-1,
            class_weight="balanced_subsample", random_state=SEED))
    if name == "LGBM":
        return lgb.LGBMClassifier(n_estimators=hp.get("n_estimators", 300), learning_rate=0.03,
                                  num_leaves=hp.get("num_leaves", 31),
                                  min_child_samples=hp.get("min_child_samples", 20),
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                  is_unbalance=True, random_state=SEED, verbose=-1, n_jobs=8,
                                  deterministic=True, force_row_wise=True)
    raise ValueError(name)


def split(d):
    """Training, validation and test runs of one project (usable runs only)."""
    d = d[d["git_ok"] == 1]
    tr = d[(d["created_at"] < TRAIN_END) & (d["finish_est"] < TRAIN_END)]
    va = d[(d["created_at"] >= TRAIN_END) & (d["created_at"] < TEST_START) & (d["finish_est"] < TEST_START)]
    te = d[d["created_at"] >= TEST_START]
    return tr, va, te


def safe_auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan


def tune(name, train, vals, cols=FEATS):
    """Fit every configuration of the grid on `train`; pick the best mean validation ROC AUC
    over the validation sets in `vals` (one per project). Returns (model, params, val AUC).
    For LightGBM, all tree counts of one (num_leaves, min_child_samples) pair are evaluated on
    prefixes of a single ensemble with the largest count, which gives the same predictions as
    separate fits (boosting and the seeded subsampling are sequential), and the selected
    configuration is refitted."""
    best = None
    if name == "LGBM":
        counts = sorted({hp["n_estimators"] for hp in GRIDS[name]})
        for nl, mc in dict.fromkeys((hp["num_leaves"], hp["min_child_samples"]) for hp in GRIDS[name]):
            m = make_model(name, num_leaves=nl, min_child_samples=mc, n_estimators=max(counts)).fit(
                train[cols], train["y"])
            for ne in counts:
                auc = np.nanmean([safe_auc(v["y"], m.predict_proba(v[cols], num_iteration=ne)[:, 1]) for v in vals])
                if best is None or auc > best[2]:
                    best = (None, {"num_leaves": nl, "min_child_samples": mc, "n_estimators": ne}, auc)
        hp = best[1]
        return make_model(name, **hp).fit(train[cols], train["y"]), hp, best[2]
    for hp in GRIDS[name]:
        m = make_model(name, **hp).fit(train[cols], train["y"])
        auc = np.nanmean([safe_auc(v["y"], m.predict_proba(v[cols])[:, 1]) for v in vals])
        if best is None or auc > best[2]:
            best = (m, hp, auc)
    return best


def threshold_for_recall(y, p, recall):
    """Largest threshold tau such that executing runs with p >= tau keeps recall >= target (eq. 5)."""
    fails = np.sort(p[y == 1])
    if len(fails) == 0:
        return 0.0
    k = int(np.floor((1 - recall) * len(fails)))
    return fails[k]


def threshold_conservative(y, p, recall, conf=CONF):
    """Largest threshold whose validation recall has a one-sided Clopper-Pearson lower
    confidence bound (level conf) of at least the target; executes everything (tau = 0)
    if no threshold qualifies, e.g. when there are too few validation failures."""
    fails = np.sort(p[y == 1])
    k = len(fails)
    best = 0.0
    for j in range(k):  # j failures below the threshold are missed
        caught = k - j
        lower = beta.ppf(1 - conf, caught, j + 1) if caught > 0 else 0.0
        if lower >= recall:
            best = fails[j]
        else:
            break
    return best


def policy(y, p, tau, dur):
    """Skip a run when p < tau. Returns cost/benefit of the skip policy."""
    run = p >= tau
    caught = (run & (y == 1)).sum()
    return {
        "skip_rate": 1 - run.mean(),
        "time_saved": dur[~run].sum() / dur.sum(),
        "fail_recall": caught / max(1, (y == 1).sum()),
        "missed_failures": int(((~run) & (y == 1)).sum()),
    }


def event_type(frame):
    """pr: pull-request run; main: push to the default branch; push: push to another branch."""
    return np.where(frame["is_pr"] == 1, "pr", np.where(frame["is_default_branch"] == 1, "main", "push"))


IS_PR, IS_DEFAULT = FEATS.index("is_pr"), FEATS.index("is_default_branch")


def main_guard(frame, p):
    """Default-branch guard: always execute pushes to the default branch, use the model elsewhere."""
    return np.where((frame["is_pr"] == 0) & (frame["is_default_branch"] == 1), 1.0, p)


def guard_scorer(model):
    base = model_scorer(model)
    return lambda x: 1.0 if (x[IS_PR] == 0 and x[IS_DEFAULT] == 1) else base(x)


def last_status_baseline(df):
    """Last-status rule (the second phase of SmartBuildSkip alone): run if the last known run on
    the branch (else of the project) failed."""
    prev = np.where(df["br_prev_fail"] >= 0, df["br_prev_fail"], df["pj_prev_fail"])
    return (prev == 1).astype(float)


def evaluate(name, model_name, y, p, val_y, val_p, dur, conservative=False):
    row = {"repo": name, "model": model_name, "roc_auc": safe_auc(y, p), "val_failures": int(val_y.sum())}
    if len(np.unique(y)) > 1:
        row["pr_auc"] = average_precision_score(y, p)
    row["f1"] = f1_score(y, p >= 0.5, zero_division=0)
    calib = threshold_conservative if conservative else threshold_for_recall
    for r in TARGET_RECALLS:
        tau = calib(val_y, val_p, r)
        row[f"tau@{r}"] = tau
        for k, v in policy(y, p, tau, dur).items():
            row[f"{k}@{r}"] = v
    return row


# ---------------------------------------------------------------- online (deployment) simulation
def simulate_online(d, score, tau):
    """Replay one project's runs in creation order. Runs created before TEST_START were all
    executed (the period before deployment); from TEST_START on a usable run is executed only if
    score(features) >= tau, and only executed runs update the history once they finish.

    score: function(feature vector over FEATS) -> failure probability.
    Returns the replayed frame, the decisions and the online history features."""
    d = d.sort_values("created_at", kind="stable").reset_index(drop=True)
    hist_pos = [FEATS.index(c) for c in HIST]
    static = d[FEATS].to_numpy(dtype=float)
    created = d["created_at"].to_numpy()
    finish = d["finish_est"].to_numpy()
    y = d["y"].to_numpy()
    branch = list(zip(d["head_repo"], d["head_branch"]))
    actor = d["actor"].tolist()
    is_main = ((d["event"] == "push") & (d["is_default_branch"] == 1)).to_numpy()
    decide = ((d["created_at"] >= TEST_START) & (d["git_ok"] == 1)).to_numpy()

    hist = {}
    get = lambda k: hist.setdefault(k, History())
    heap, seq = [], itertools.count()
    executed = np.ones(len(d), dtype=bool)
    online_hist = np.full((len(d), len(HIST)), np.nan)
    for i in range(len(d)):
        now = pd.Timestamp(created[i])
        while heap and heap[0][0] < created[i]:
            _, _, j = heapq.heappop(heap)
            t = pd.Timestamp(finish[j])
            for key in (("branch",) + branch[j], ("author", actor[j]), ("project",)):
                get(key).add(y[j], t)
            if is_main[j]:
                get(("main",)).add(y[j], t)
        if decide[i]:
            f = {}
            f.update(get(("branch",) + branch[i]).feats("br", now))
            f.update(get(("author", actor[i])).feats("au", now))
            f.update(get(("project",)).feats("pj", now))
            f.update(get(("main",)).feats("mn", now))
            h = np.array([f[c] for c in HIST], dtype=float)
            online_hist[i] = h
            x = static[i].copy()
            x[hist_pos] = h
            executed[i] = score(x) >= tau
        if executed[i]:
            heapq.heappush(heap, (finish[i], next(seq), i))
    return d, executed, online_hist


def detection_delay(d, executed):
    """For every skipped failing test run: is the failure revealed later by an executed failing
    run on the same branch, and after how many hours (finish of that run minus the finish the
    skipped run would have had)?"""
    test = ((d["created_at"] >= TEST_START) & (d["git_ok"] == 1)).to_numpy()
    y = d["y"].to_numpy()
    keys = list(zip(d["head_repo"], d["head_branch"]))
    nxt = {}
    reveal = np.full(len(d), -1)
    for i in range(len(d) - 1, -1, -1):  # next executed run on the same branch
        reveal[i] = nxt.get(keys[i], -1)
        if executed[i]:
            nxt[keys[i]] = i
    finish = d["finish_est"]
    out = []
    for i in np.where(test & ~executed & (y == 1))[0]:
        j = reveal[i]
        revealed = j >= 0 and y[j] == 1
        out.append({"revealed": revealed, "next_passed": j >= 0 and y[j] == 0, "no_next": j < 0,
                    "delay_h": (finish.iloc[j] - finish.iloc[i]).total_seconds() / 3600 if revealed else np.nan})
    return pd.DataFrame(out, columns=["revealed", "next_passed", "no_next", "delay_h"])


def model_scorer(model):
    booster = model.booster_  # LightGBM models only
    return lambda x: booster.predict(x.reshape(1, -1))[0]


def sbs_scorer(model):
    """SmartBuildSkip-style policy: always run after an observed failure on the branch,
    otherwise use the first-failure predictor."""
    base = model_scorer(model)
    return lambda x: 1.0 if x[BR_PREV] == 1 else base(x)


RUN_LEVEL = []  # per-run decisions at R* = 0.9 for the analysis by event type


def online_rows(repo, d, model_name, score, val_y, val_p, conservative=False, keep_runs=False):
    rows, delays = [], []
    calib = threshold_conservative if conservative else threshold_for_recall
    for r in TARGET_RECALLS:
        tau = calib(val_y, val_p, r)
        dd, ex, _ = simulate_online(d, score, tau)
        test = ((dd["created_at"] >= TEST_START) & (dd["git_ok"] == 1)).to_numpy()
        pol = policy(dd["y"].to_numpy()[test], ex[test].astype(float), 0.5, dd["duration_min"].to_numpy()[test])
        dl = detection_delay(dd, ex)
        if keep_runs and r == 0.9:
            t = dd[test]
            RUN_LEVEL.append(pd.DataFrame({"repo": repo, "model": model_name, "mode": "online",
                                           "event_type": event_type(t), "y": t["y"].values,
                                           "executed": ex[test], "dur": t["duration_min"].values}))
        rows.append({"repo": repo, "model": model_name, "target": r, **pol,
                     "revealed_share": dl["revealed"].mean() if len(dl) else np.nan,
                     "next_passed_share": dl["next_passed"].mean() if len(dl) else np.nan,
                     "no_next_share": dl["no_next"].mean() if len(dl) else np.nan,
                     "median_delay_h": dl["delay_h"].median() if dl["revealed"].any() else np.nan})
        dl["repo"], dl["model"], dl["target"] = repo, model_name, r
        delays.append(dl)
    return rows, delays


# ---------------------------------------------------------------- experiments
def within_project(df):
    rows, hps, online, delays = [], [], [], []
    rng = np.random.default_rng(SEED)
    for repo, d in df.groupby("repo", sort=False):
        tr, va, te = split(d)
        y, dur = te["y"].values, te["duration_min"].values
        p = last_status_baseline(te)
        row = {"repo": repo, "model": "LastStatus", "f1": f1_score(y, p >= 0.5, zero_division=0),
               "roc_auc": safe_auc(y, p)}
        row.update({f"{k}@rule": v for k, v in policy(y, p, 0.5, dur).items()})
        rows.append(row)
        rows.append(evaluate(repo, "Random", y, rng.random(len(te)), va["y"].values, rng.random(len(va)), dur))
        for mname in ("LR", "RF", "LGBM"):
            m, hp, vauc = tune(mname, tr, [va])
            hps.append({"repo": repo, "model": mname, "val_roc_auc": vauc, **hp})
            p_te, p_va = m.predict_proba(te[FEATS])[:, 1], m.predict_proba(va[FEATS])[:, 1]
            rows.append(evaluate(repo, mname, y, p_te, va["y"].values, p_va, dur))
            if mname == "LGBM":
                r_, d_ = online_rows(repo, d, "LGBM", model_scorer(m), va["y"].values, p_va)
                online += r_
                delays += d_
        print(repo, "done", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(hps), online, delays


def smartbuildskip(df):
    """SmartBuildSkip-style two-phase policy [Jin & Servant 2020]. Phase 1: a first-failure
    predictor (the same LightGBM learner and grid as the proposed method, for a like-for-like
    comparison) trained on the pooled training runs that follow a passing run (or no run) on their branch,
    i.e. on candidates for a *first* failure; phase 2: every run after an observed failure on the
    branch is executed. The phase-1 threshold is calibrated per project so that the combined
    policy meets the target recall on the validation period."""
    parts = {repo: split(d) for repo, d in df.groupby("repo", sort=False)}
    train = pd.concat([t for t, _, _ in parts.values()])
    first = train[train["br_prev_fail"] != 1]
    vals = [v[v["br_prev_fail"] != 1] for _, v, _ in parts.values()]
    m, hp, vauc = tune("LGBM", first, vals)
    rows, online, delays = [], [], []
    comb = lambda frame, p: np.where(frame["br_prev_fail"] == 1, 1.0, p)
    for repo, d in df.groupby("repo", sort=False):
        _, va, te = parts[repo]
        p_va = comb(va, m.predict_proba(va[FEATS])[:, 1])
        p_te = comb(te, m.predict_proba(te[FEATS])[:, 1])
        rows.append(evaluate(repo, "SBS", te["y"].values, p_te, va["y"].values, p_va, te["duration_min"].values))
        r_, d_ = online_rows(repo, d, "SBS", sbs_scorer(m), va["y"].values, p_va)
        online += r_
        delays += d_
        print(repo, "SBS done", flush=True)
    return pd.DataFrame(rows), {"repo": "(pooled)", "model": "SBS-LGBM", "val_roc_auc": vauc, **hp}, online, delays


def pooled(df):
    """Global model trained on the training period of all projects, with the skipping threshold
    calibrated per project on its own validation period (point and conservative calibration)."""
    parts = {repo: split(d) for repo, d in df.groupby("repo", sort=False)}
    train = pd.concat([t for t, _, _ in parts.values()])
    vals = [v for _, v, _ in parts.values()]
    rows, preds, hps, fitted = [], [], [], {}
    for mname in ("RF", "LGBM"):
        m, hp, vauc = tune(mname, train, vals)
        hps.append({"repo": "(pooled)", "model": mname, "val_roc_auc": vauc, **hp})
        fitted[mname] = (m, hp)
        for repo, (_, va, te) in parts.items():
            p_te, p_va = m.predict_proba(te[FEATS])[:, 1], m.predict_proba(va[FEATS])[:, 1]
            args = (te["y"].values, p_te, va["y"].values, p_va, te["duration_min"].values)
            rows.append(evaluate(repo, f"{mname}-Pooled", *args))
            if mname == "LGBM":
                rows.append(evaluate(repo, "LGBM-Pooled-Cons", *args, conservative=True))
                g_te, g_va = main_guard(te, p_te), main_guard(va, p_va)
                guard = evaluate(repo, "LGBM-Pooled-Main", te["y"].values, g_te, va["y"].values, g_va,
                                 te["duration_min"].values)
                # forced scores make threshold-free metrics of the guard meaningless
                guard.update(roc_auc=np.nan, pr_auc=np.nan, f1=np.nan)
                rows.append(guard)
                for name, pt, pv, calib in (("LGBM-Pooled", p_te, p_va, threshold_for_recall),
                                            ("LGBM-Pooled-Cons", p_te, p_va, threshold_conservative),
                                            ("LGBM-Pooled-Main", g_te, g_va, threshold_for_recall)):
                    tau = calib(va["y"].values, pv, 0.9)
                    RUN_LEVEL.append(pd.DataFrame({"repo": repo, "model": name, "mode": "offline",
                                                   "event_type": event_type(te), "y": te["y"].values,
                                                   "executed": pt >= tau, "dur": te["duration_min"].values}))
            preds.append(pd.DataFrame({"model": f"{mname}-Pooled", "repo": repo, "p": p_te, "y": te["y"].values,
                                       "dur": te["duration_min"].values, "base": last_status_baseline(te)}))
    online, delays = [], []
    m = fitted["LGBM"][0]
    for repo, d in df.groupby("repo", sort=False):
        va = parts[repo][1]
        p_va = m.predict_proba(va[FEATS])[:, 1]
        for name, cons in (("LGBM-Pooled", False), ("LGBM-Pooled-Cons", True)):
            r_, d_ = online_rows(repo, d, name, model_scorer(m), va["y"].values, p_va, conservative=cons,
                                 keep_runs=True)
            online += r_
            delays += d_
        r_, d_ = online_rows(repo, d, "LGBM-Pooled-Main", guard_scorer(m), va["y"].values,
                             main_guard(va, p_va), keep_runs=True)
        online += r_
        delays += d_
    return pd.DataFrame(rows), pd.concat(preds), pd.DataFrame(hps), fitted["LGBM"][1], online, delays


def cross_project(df):
    """Leave-one-project-out: train on the training periods of all other projects (the same
    period as the pooled model), select hyperparameters on their validation periods,
    calibrate the threshold on the target's validation period, test on the target's test period."""
    parts = {repo: split(d) for repo, d in df.groupby("repo", sort=False)}
    rows, hps, online, delays = [], [], [], []
    for repo, d in df.groupby("repo", sort=False):
        _, va, te = parts[repo]
        train = pd.concat([t for r, (t, _, _) in parts.items() if r != repo])
        others_val = [v for r, (_, v, _) in parts.items() if r != repo]
        m, hp, vauc = tune("LGBM", train, others_val)
        hps.append({"repo": repo, "model": "LGBM-CP", "val_roc_auc": vauc, **hp})
        p_va = m.predict_proba(va[FEATS])[:, 1]
        rows.append(evaluate(repo, "LGBM-CP", te["y"].values, m.predict_proba(te[FEATS])[:, 1],
                             va["y"].values, p_va, te["duration_min"].values))
        r_, d_ = online_rows(repo, d, "LGBM-CP", model_scorer(m), va["y"].values, p_va)
        online += r_
        delays += d_
        print(repo, "CP done", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(hps), online, delays


def ablation(df, hp):
    """Feature-group ablation with the pooled LightGBM model."""
    parts = {repo: split(d) for repo, d in df.groupby("repo", sort=False)}
    train = pd.concat([t for t, _, _ in parts.values()])
    rows = []
    sets = {"all": FEATS, **GROUPS, "all-history": CHANGE + CONTEXT, "all-change": HIST + CONTEXT}
    for sname, cols in sets.items():
        m = make_model("LGBM", **hp).fit(train[cols], train["y"])
        for repo, (_, va, te) in parts.items():
            p_te = m.predict_proba(te[cols])[:, 1]
            row = evaluate(repo, sname, te["y"].values, p_te, va["y"].values, m.predict_proba(va[cols])[:, 1],
                           te["duration_min"].values)
            # savings at a matched test recall of 0.9 (threshold set on the test period itself), so
            # that feature sets are compared at equal risk rather than at their calibrated recall
            tau = threshold_for_recall(te["y"].values, p_te, 0.9)
            row["time_saved_matched@0.9"] = policy(te["y"].values, p_te, tau, te["duration_min"].values)["time_saved"]
            rows.append(row)
    return pd.DataFrame(rows)


def shap_global(df, hp, n=5000):
    import shap
    parts = [split(d) for _, d in df.groupby("repo", sort=False)]
    train = pd.concat([t for t, _, _ in parts])
    test = pd.concat([te for _, _, te in parts])
    test = test.sample(min(n, len(test)), random_state=SEED)
    m = make_model("LGBM", **hp).fit(train[FEATS], train["y"])
    sv = shap.TreeExplainer(m).shap_values(test[FEATS])
    sv = sv[1] if isinstance(sv, list) else sv
    imp = pd.Series(np.abs(sv).mean(0), index=FEATS).sort_values(ascending=False)
    imp.to_csv(RES / "shap_importance.csv", header=["mean_abs_shap"])
    plt.figure(figsize=(7, 6))
    shap.summary_plot(sv, test[FEATS], max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(RES / "fig_shap.png", dpi=200)
    plt.close()
    return imp


def tradeoff_curve(preds, res):
    """Skip-rate vs failure-recall curve over all test periods for the pooled LightGBM model,
    with the operating points of the calibrated per-project policy."""
    c = preds[preds["model"] == "LGBM-Pooled"].copy()
    # per-repo rank-normalise scores so a single global sweep is meaningful
    c["r"] = c.groupby("repo")["p"].rank(pct=True)
    pts = []
    for q in np.linspace(0, 1, 101):
        run = c["r"] > q
        pts.append({"skip_rate": 1 - run.mean(), "time_saved": c.loc[~run, "dur"].sum() / c["dur"].sum(),
                    "fail_recall": (run & (c["y"] == 1)).sum() / (c["y"] == 1).sum()})
    pts = pd.DataFrame(pts)
    run_b = c["base"] >= 0.5
    base_pt = (1 - run_b.mean(), (run_b & (c["y"] == 1)).sum() / (c["y"] == 1).sum())
    pts.to_csv(RES / "tradeoff_curve.csv", index=False)
    pooled = res[res["model"] == "LGBM-Pooled"]
    sbs = res[res["model"] == "SBS"]
    plt.rcParams.update({"font.size": 12})
    plt.figure(figsize=(5.5, 4.4))
    plt.plot(pts["skip_rate"], pts["fail_recall"], label="Pooled LightGBM, threshold sweep")
    plt.plot([0, 1], [1, 0], "--", color="grey", label="Random skipping")
    plt.scatter([pooled[f"skip_rate@{r}"].mean() for r in TARGET_RECALLS],
                [pooled[f"fail_recall@{r}"].mean() for r in TARGET_RECALLS],
                marker="s", color="C0", zorder=3, label="Pooled LightGBM, calibrated (R* = 0.8/0.9/0.95)")
    plt.scatter([sbs[f"skip_rate@{r}"].mean() for r in TARGET_RECALLS],
                [sbs[f"fail_recall@{r}"].mean() for r in TARGET_RECALLS],
                marker="^", color="C2", zorder=3, label="SmartBuildSkip-style, calibrated")
    plt.scatter(*base_pt, color="C3", zorder=3, label="Last-status rule")
    plt.xlabel("Share of skipped CI runs")
    plt.ylabel("Share of failing runs still executed (recall)")
    plt.grid(alpha=.3)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(RES / "fig_tradeoff.png", dpi=200)
    plt.close()


def holm(p):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def paired_stats(a, b, n_boot=10000):
    """Wilcoxon p-value, matched-pairs rank-biserial correlation and a bootstrap 95 % CI
    (resampling projects) of the mean difference a - b."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    _, p = wilcoxon(a, b)
    nz = diff[diff != 0]
    ranks = pd.Series(np.abs(nz)).rank().to_numpy()
    rbc = (ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum() if len(nz) else 0.0
    rng = np.random.default_rng(SEED)
    boots = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean_diff": diff.mean(), "ci_low": lo, "ci_high": hi, "rank_biserial": rbc, "p_value": p}


def significance(res, ref="LGBM-Pooled", family="offline"):
    """Paired comparisons across projects: the reference model vs every other model,
    Holm-corrected within each metric."""
    rows = []
    for metric in [c for c in ["roc_auc", "pr_auc", "time_saved@0.9", "fail_recall@0.9", "time_saved", "fail_recall"]
                   if c in res.columns]:
        piv = res.pivot(index="repo", columns="model", values=metric)
        if ref not in piv:
            continue
        part = []
        for other in piv.columns:
            if other == ref or piv[other].isna().all():
                continue
            pair = piv[[ref, other]].dropna()
            part.append({"family": family, "metric": metric, "ref": ref, "vs": other, "n": len(pair),
                         "median_ref": pair[ref].median(), "median_other": pair[other].median(),
                         **paired_stats(pair[ref], pair[other])})
        for r_, a in zip(part, holm([r["p_value"] for r in part])):
            r_["p_holm"] = a
        rows += part
    return pd.DataFrame(rows)


def mean_ci(x, n_boot=10000):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(SEED)
    boots = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": x.mean(), "ci_low": lo, "ci_high": hi, "median": np.median(x), "min": x.min(), "max": x.max()}


def recall_figure(res, online):
    """Per-project achieved recall of the pooled LightGBM: point vs conservative calibration,
    offline and online, for the three targets."""
    plt.rcParams.update({"font.size": 12})
    fig, ax = plt.subplots(figsize=(6, 4.4))
    pos, data, ticks, labels = [], [], [], []
    k = 0
    for r in TARGET_RECALLS:
        for name, lab in (("LGBM-Pooled", "point"), ("LGBM-Pooled-Cons", "conserv.")):
            off = res[res["model"] == name][f"fail_recall@{r}"].values
            on = online[(online["model"] == name) & (online["target"] == r)]["fail_recall"].values
            data += [off, on]
            pos += [k, k + 0.8]
            ticks.append(k + 0.4)
            labels.append(f"{lab}\nR* = {r}")
            k += 2.2
        k += 0.8
    bp = ax.boxplot(data, positions=pos, widths=0.7, patch_artist=True, showfliers=True)
    for i, b in enumerate(bp["boxes"]):
        b.set_facecolor("#1f77b4" if i % 2 == 0 else "#ff9f40")
    for j, r in enumerate(TARGET_RECALLS):
        ax.hlines(r, pos[4 * j] - 0.5, pos[4 * j + 3] + 0.5, colors="red", linestyles="--", linewidth=1)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0.3, 1.02)
    ax.set_ylabel("Achieved failure recall per project")
    ax.legend([bp["boxes"][0], bp["boxes"][1]], ["Offline", "Online simulation"], loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=11)
    ax.grid(axis="y", alpha=.3)
    plt.tight_layout()
    plt.savefig(RES / "fig_recall.png", dpi=200)
    plt.close()


def by_event(runs):
    """Decisions of the pooled policies at R* = 0.9 by run type, summed over all test periods."""
    rows = []
    for (model, mode, et), g in runs.groupby(["model", "mode", "event_type"]):
        rows.append({"model": model, "mode": mode, "event_type": et, "runs": len(g),
                     "failures": int(g["y"].sum()), "fail_recall": g.loc[g["y"] == 1, "executed"].mean(),
                     "skip_rate": 1 - g["executed"].mean(),
                     "time_saved": g.loc[~g["executed"], "dur"].sum() / g["dur"].sum(),
                     "saved_h": g.loc[~g["executed"], "dur"].sum() / 60, "total_h": g["dur"].sum() / 60})
    return pd.DataFrame(rows)


def cancelled_sensitivity(sel_repos, online):
    """Cancelled runs carry no pass/fail label and are excluded from training and evaluation,
    but in deployment the skip decision is also made for them. Their cost (time until
    cancellation) is added to the denominator of the savings under three assumptions about the
    decisions for them: all executed (lower bound), skipped in the same time share as labelled
    runs, all skipped (upper bound). Recall is unaffected, since cancelled runs reveal no outcome."""
    runs = pd.read_parquet(os.environ.get("RUNS_ALL", ROOT / "data" / "release" / "runs_all.parquet"))
    on = online[(online["model"] == "LGBM-Pooled") & (online["target"] == 0.9)].set_index("repo")
    rows = []
    for repo, (_, _, te) in sel_repos.items():
        r = runs[(runs["repo"] == repo) & runs["event"].isin(["push", "pull_request"])].copy()
        for c in ("created_at", "run_started_at", "updated_at"):
            r[c] = pd.to_datetime(r[c])
        r = r[r["created_at"] >= TEST_START]
        canc = r[r["conclusion"] == "cancelled"]
        dur = ((canc["updated_at"] - canc["run_started_at"]).dt.total_seconds() / 60).clip(0, 360).fillna(0)
        labelled = te["duration_min"].sum()
        s = on.loc[repo, "time_saved"]
        c = dur.sum()
        rows.append({"repo": repo, "test_runs_all": len(r), "cancelled_runs": len(canc),
                     "cancelled_share": len(canc) / len(r), "cancelled_time_share": c / (c + labelled),
                     "saved_reported": s, "saved_all_executed": s * labelled / (labelled + c),
                     "saved_proportional": s, "saved_all_skipped": (s * labelled + c) / (labelled + c)})
    return pd.DataFrame(rows)


def describe(df):
    parts = {repo: split(d) for repo, d in df.groupby("repo", sort=False)}
    t = df.groupby("repo", sort=False).agg(
        language=("language", "first"), workflow=("workflow", "first"), runs=("y", "size"),
        fail_rate=("y", "mean"), pr_share=("is_pr", "mean"), median_duration_min=("duration_min", "median"),
        imputed_duration=("duration_imputed", "mean"), git_unavailable=("git_ok", lambda s: int((s == 0).sum())),
        start=("created_at", "min"), end=("created_at", "max"))
    for name, k in (("train", 0), ("val", 1), ("test", 2)):
        t[f"{name}_runs"] = [len(parts[r][k]) for r in t.index]
        t[f"{name}_fail"] = [int(parts[r][k]["y"].sum()) for r in t.index]
    t.to_csv(RES / "dataset_summary.csv")
    return t


def check_online_replay(df):
    """Sanity check: with every run executed, the online replay must reproduce the dataset's
    history features (same definition, no look-ahead)."""
    worst, total, diff = 0.0, 0, 0
    for repo, d in df.groupby("repo", sort=False):
        dd, _, h = simulate_online(d, lambda x: 1.0, 0.0)
        test = ((dd["created_at"] >= TEST_START) & (dd["git_ok"] == 1)).to_numpy()
        a, b = h[test], dd.loc[test, HIST].to_numpy(dtype=float)
        mism = (~np.isclose(a, b, equal_nan=True)).any(axis=1)
        worst = max(worst, mism.mean())
        total += len(mism)
        diff += int(mism.sum())
    print(f"online replay check: {diff} of {total} test runs differ (worst project {worst:.4f})")
    return {"differing_runs": diff, "test_runs": total, "worst_project_share": worst}


if __name__ == "__main__":
    df = pd.read_parquet(os.environ.get("DATASET", ROOT / "data" / "processed" / "dataset.parquet"))
    sel = pd.read_csv(os.environ.get("SELECTED", ROOT / "data" / "selected.csv"))
    df = df.merge(sel[["repo", "language", "workflow"]], on="repo", how="left")
    # exclude projects with chronically broken CI (default branch red most of the time) or too little data
    main_fail = df[(df["event"] == "push") & (df["is_default_branch"] == 1)].groupby("repo")["y"].mean()
    size = df.groupby("repo").size()
    excluded = sorted(set(main_fail[main_fail > 0.5].index) | set(size[size < 1000].index))
    pd.DataFrame({"repo": excluded, "main_fail_rate": [main_fail.get(r) for r in excluded],
                  "runs": [size[r] for r in excluded]}).to_csv(RES / "excluded.csv", index=False)
    print("excluded:", excluded)
    df = df[~df["repo"].isin(excluded)]
    desc = describe(df)
    print(desc.to_string())
    replay = check_online_replay(df)

    wp, hp_wp, on_wp, dl_wp = within_project(df)
    pl, preds, hp_pl, best_hp, on_pl, dl_pl = pooled(df)
    print("pooled LGBM hyperparameters:", best_hp, flush=True)
    sbs, hp_sbs, on_sbs, dl_sbs = smartbuildskip(df)
    cp, hp_cp, on_cp, dl_cp = cross_project(df)
    allres = pd.concat([wp, pl, sbs, cp], ignore_index=True)
    allres.to_csv(RES / "main_results.csv", index=False)
    pd.concat([hp_wp, hp_pl, pd.DataFrame([hp_sbs]), hp_cp], ignore_index=True).to_csv(
        RES / "hyperparameters.csv", index=False)
    online = pd.DataFrame(on_wp + on_pl + on_sbs + on_cp)
    online.to_csv(RES / "online_results.csv", index=False)
    delays = pd.concat(dl_wp + dl_pl + dl_sbs + dl_cp, ignore_index=True)
    delays.to_csv(RES / "online_delays.csv", index=False)
    on9 = online[online["target"] == 0.9]
    sig = pd.concat([significance(allres[allres["model"] != "LGBM-Pooled-Cons"]),
                     significance(allres[allres["model"].isin(["LGBM-CP", "RF", "LR", "LGBM"])], ref="LGBM-CP",
                                  family="offline-cp"),
                     significance(on9[on9["model"] != "LGBM-Pooled-Cons"], family="online@0.9")],
                    ignore_index=True)
    sig.to_csv(RES / "significance.csv", index=False)
    ev = by_event(pd.concat(RUN_LEVEL, ignore_index=True))
    ev.to_csv(RES / "by_event.csv", index=False)
    canc = cancelled_sensitivity({r: split(d) for r, d in df.groupby("repo", sort=False)}, online)
    canc.to_csv(RES / "cancelled.csv", index=False)
    ab = ablation(df, best_hp)
    ab.to_csv(RES / "ablation.csv", index=False)
    tradeoff_curve(preds, allres)
    recall_figure(allres, online)
    imp = shap_global(df, best_hp)

    # dispersion of the main quantities across projects
    disp = {}
    for name in ("LGBM-Pooled", "LGBM-Pooled-Cons", "LGBM-Pooled-Main", "LGBM-CP", "SBS", "RF", "LGBM"):
        sub = allres[allres["model"] == name]
        for r in TARGET_RECALLS:
            for metric in ("time_saved", "fail_recall"):
                disp[f"offline {name} {metric}@{r}"] = mean_ci(sub[f"{metric}@{r}"])
            disp[f"offline {name} met@{r}"] = int((sub[f"fail_recall@{r}"] >= r).sum())
            o = online[(online["model"] == name) & (online["target"] == r)]
            if len(o):
                for metric in ("time_saved", "fail_recall"):
                    disp[f"online {name} {metric}@{r}"] = mean_ci(o[metric])
                disp[f"online {name} met@{r}"] = int((o["fail_recall"] >= r).sum())
    pd.DataFrame(disp).T.to_csv(RES / "dispersion.csv")

    on_mean = online.groupby(["model", "target"]).mean(numeric_only=True).round(3)
    pooled_delays = delays[(delays["model"] == "LGBM-Pooled") & (delays["target"] == 0.9)]
    usable = df[df["git_ok"] == 1]
    parts = [split(d) for _, d in df.groupby("repo", sort=False)]
    summary = {
        "versions": {"python": platform.python_version(), "lightgbm": lgb.__version__,
                     "scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__,
                     "scipy": scipy.__version__, "seed": SEED, "machine": platform.machine()},
        "split": {"train_end": str(TRAIN_END), "test_start": str(TEST_START),
                  "runs": len(df), "git_unavailable": int((df["git_ok"] == 0).sum()),
                  "train": sum(len(p[0]) for p in parts), "val": sum(len(p[1]) for p in parts),
                  "test": sum(len(p[2]) for p in parts), "test_failures": int(sum(p[2]["y"].sum() for p in parts)),
                  "dropped_at_boundaries": int(len(usable) - sum(len(p[0]) + len(p[1]) + len(p[2]) for p in parts)),
                  "imputed_duration_share": float(df["duration_imputed"].mean()),
                  "replay_check": replay},
        "pooled_hyperparameters": best_hp,
        "mean": allres.groupby("model").mean(numeric_only=True).round(3).to_dict("index"),
        "median": allres.groupby("model").median(numeric_only=True).round(3).to_dict("index"),
        "online_mean": {f"{m}@{t}": v for (m, t), v in on_mean.to_dict("index").items()},
        "online_pooled_delays@0.9": {
            "missed": len(pooled_delays), "revealed_share": round(pooled_delays["revealed"].mean(), 3),
            "next_passed_share": round(pooled_delays["next_passed"].mean(), 3),
            "no_next_share": round(pooled_delays["no_next"].mean(), 3),
            "median_delay_h": round(pooled_delays["delay_h"].median(), 2),
            "p75_delay_h": round(pooled_delays["delay_h"].quantile(.75), 2)},
        "by_event@0.9": ev.round(3).to_dict("records"),
        "cancelled": {k: round(float(v), 4) for k, v in canc.mean(numeric_only=True).items()}
        | {"cancelled_runs": int(canc["cancelled_runs"].sum()), "test_runs_all": int(canc["test_runs_all"].sum())},
        "ablation": ab.groupby("model").mean(numeric_only=True).round(3).to_dict("index"),
        "shap_top10": imp.head(10).round(4).to_dict(),
    }
    (RES / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))
