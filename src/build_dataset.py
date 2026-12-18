"""Merge runs + git features and derive history features into data/processed/dataset.parquet.

History features only use runs whose outcome was already known when the current run
was created (estimated finish time < current created_at), so there is no look-ahead.
"""
import os
import re
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

LABEL = {"failure": 1, "timed_out": 1, "success": 0}
KEYWORDS = {
    "kw_fix": r"\bfix|bug|patch|hotfix",
    "kw_docs": r"\bdocs?\b|readme|typo|documentation|comment",
    "kw_test": r"\btests?\b|testing|coverage",
    "kw_refactor": r"refactor|cleanup|clean up|rename|simplif",
    "kw_deps": r"\bbump\b|\bdeps?\b|dependenc|upgrade|update .* to |renovate|dependabot",
    "kw_ci": r"\bci\b|workflow|github action",
    "kw_wip": r"\bwip\b|draft|\btry\b|attempt|experiment",
    "kw_revert": r"\brevert",
    "kw_merge": r"^merge ",
    "kw_feat": r"\bfeat|\badd\b|implement|support|introduce",
}
GIT_COLS = ["files", "added", "deleted", "dirs", "commits"] + [
    f"{p}_{c}" for p in ("files", "churn") for c in ("src", "test", "docs", "ci", "build")]


class History:
    """Rolling outcome statistics for one key (branch, author, project...)."""

    def __init__(self):
        self.n = 0
        self.fails = 0
        self.last = -1
        self.consec = 0
        self.last_time = None
        self.recent = deque(maxlen=10)

    def add(self, y, t):
        self.n += 1
        self.fails += y
        self.last = y
        self.consec = self.consec + 1 if y else 0
        self.last_time = t
        self.recent.append(y)

    def feats(self, prefix, now):
        return {
            f"{prefix}_n": self.n,
            f"{prefix}_fail_rate": self.fails / self.n if self.n else np.nan,
            f"{prefix}_prev_fail": self.last,
            f"{prefix}_consec_fail": self.consec,
            f"{prefix}_recent_fail_rate": np.mean(self.recent) if self.recent else np.nan,
            f"{prefix}_hours_since": (now - self.last_time).total_seconds() / 3600 if self.last_time is not None else np.nan,
        }


def history_features(df, default_branch):
    df = df.sort_values("created_at").reset_index(drop=True)
    finished = df.sort_values("finish_est")
    fin_iter = iter(finished.itertuples())
    pending = next(fin_iter, None)
    hist = defaultdict(History)
    rows = []
    for r in df.itertuples():
        while pending is not None and pending.finish_est < r.created_at:
            p = pending
            for key in (("branch", p.head_repo, p.head_branch), ("author", p.actor), ("project",)):
                hist[key].add(p.y, p.finish_est)
            if p.event == "push" and p.head_branch == default_branch:
                hist[("main",)].add(p.y, p.finish_est)
            pending = next(fin_iter, None)
        f = {"run_id": r.run_id}
        f.update(hist[("branch", r.head_repo, r.head_branch)].feats("br", r.created_at))
        f.update(hist[("author", r.actor)].feats("au", r.created_at))
        f.update(hist[("project",)].feats("pj", r.created_at))
        f.update(hist[("main",)].feats("mn", r.created_at))
        rows.append(f)
    return pd.DataFrame(rows)


def build_repo(repo, default_branch):
    name = repo.replace("/", "__")
    runs = pd.read_parquet(RAW / "runs" / f"{name}.parquet")
    runs = runs[runs["event"].isin(["push", "pull_request"]) & runs["conclusion"].isin(LABEL)].copy()
    runs["y"] = runs["conclusion"].map(LABEL)
    for c in ("created_at", "run_started_at", "updated_at"):
        runs[c] = pd.to_datetime(runs[c])
    runs["head_repo"] = runs["head_repo"].fillna("<deleted>")
    # updated_at can be bumped long after completion (e.g. 30 days later); durations above the
    # default 360-minute job limit are treated as unreliable and replaced by the project median
    dur = (runs["updated_at"] - runs["run_started_at"]).dt.total_seconds() / 60
    valid = (dur > 0) & (dur <= 360)
    runs["duration_min"] = dur.where(valid, dur[valid].median())
    runs["duration_imputed"] = (~valid).astype(int)
    # the outcome becomes known at the estimated finish; for runs with an unreliable duration it is
    # conservatively assumed to become known only after the 360-minute limit
    known_after = np.where(valid, runs["duration_min"], 360.0)
    runs["finish_est"] = runs["run_started_at"] + pd.to_timedelta(known_after, unit="m")

    hist = history_features(runs, default_branch)
    git = pd.read_parquet(RAW / "git" / f"{name}.parquet")
    df = runs.merge(hist, on="run_id").merge(git, on="run_id", how="left")
    for c in GIT_COLS:
        if c not in df:
            df[c] = 0
    df[GIT_COLS] = df[GIT_COLS].fillna(0)

    msg = df["commit_message"].fillna("").str.lower()
    df["msg_len"] = msg.str.split("\n").str[0].str.len()
    df["msg_lines"] = msg.str.count("\n") + 1
    for k, rx in KEYWORDS.items():
        df[k] = msg.str.contains(rx, regex=True).astype(int)
    df["is_pr"] = (df["event"] == "pull_request").astype(int)
    df["is_default_branch"] = (df["head_branch"] == default_branch).astype(int)
    df["is_fork"] = (df["head_repo"] != repo).astype(int)
    df["is_bot"] = ((df["actor_type"] == "Bot") | df["actor"].fillna("").str.contains(r"\[bot\]|bot$", regex=True)).astype(int)
    df["hour"] = df["created_at"].dt.hour
    df["weekday"] = df["created_at"].dt.day_of_week
    df["only_docs"] = ((df["files"] > 0) & (df["files"] == df["files_docs"])).astype(int)
    df["only_tests"] = ((df["files"] > 0) & (df["files"] == df["files_test"])).astype(int)
    df["touches_ci"] = (df["files_ci"] > 0).astype(int)
    df["touches_build"] = (df["files_build"] > 0).astype(int)
    df["git_ok"] = df["git_ok"].fillna(False).astype(int)
    df["repo"] = repo
    return df.sort_values("created_at").reset_index(drop=True)


if __name__ == "__main__":
    import subprocess
    sel = pd.read_csv(os.environ.get("SELECTED", ROOT / "data" / "selected.csv"))
    parts = []
    for repo in sel["repo"]:
        d = ROOT / "repos" / repo.replace("/", "__")
        default = subprocess.run(["git", "-C", str(d), "symbolic-ref", "--short", "HEAD"],
                                 capture_output=True, text=True).stdout.strip()
        part = build_repo(repo, default)
        print(f"{repo:35s} {len(part):6d} runs  fail={part['y'].mean():.3f}", flush=True)
        parts.append(part)
    out = Path(os.environ.get("DATASET", ROOT / "data" / "processed" / "dataset.parquet"))
    pd.concat(parts, ignore_index=True).to_parquet(out, index=False)
    print("saved", out)
