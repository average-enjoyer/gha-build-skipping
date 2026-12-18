"""Write a pseudonymised copy of the dataset for public release: data/release/dataset_public.parquet.

Personal data are removed or replaced: GitHub logins (actor, triggering_actor) and commit
author e-mails are replaced by salted SHA-256 pseudonyms (consistent within the release, so
that author-level analyses remain possible), raw commit messages are dropped (the derived
message features are kept), and all head branch names except the default branch, which often
contain user names, and fork names are pseudonymised in the same way. Run identifiers, commit
SHAs and repository names are kept for reproducibility; they refer to public data on GitHub, so
the pseudonymisation protects against casual identification but not against a deliberate lookup
of a run or commit on GitHub.

The salt is read from the environment variable RELEASE_SALT and is not published.

Also writes data/release/runs_all.parquet: identifiers, event, conclusion and timestamps of
all push and pull-request runs of the selected workflows, including the unlabelled (cancelled,
approval-required, ...) runs, for the sensitivity analysis of cancelled runs. It contains no
personal data.
"""
import hashlib
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "processed" / "dataset.parquet"
OUT = ROOT / "data" / "release" / "dataset_public.parquet"
RAW_RUNS = ROOT / "data" / "raw" / "runs"
RUNS_OUT = ROOT / "data" / "release" / "runs_all.parquet"
RUN_COLS = ["repo", "run_id", "run_attempt", "event", "conclusion", "created_at", "run_started_at", "updated_at"]


def export_runs():
    runs = pd.concat([pd.read_parquet(f, columns=RUN_COLS) for f in sorted(RAW_RUNS.glob("*.parquet"))])
    runs = runs[runs["event"].isin(["push", "pull_request"])]
    RUNS_OUT.parent.mkdir(parents=True, exist_ok=True)
    runs.to_parquet(RUNS_OUT, index=False)
    print("saved", RUNS_OUT, len(runs), "runs")


def pseudonymise(values, salt, prefix):
    cache = {}

    def one(v):
        if not isinstance(v, str) or not v:
            return v
        if v not in cache:
            cache[v] = prefix + hashlib.sha256((salt + v.lower()).encode()).hexdigest()[:12]
        return cache[v]
    return values.map(one)


if __name__ == "__main__":
    salt = os.environ.get("RELEASE_SALT")
    if not salt:
        raise SystemExit("set RELEASE_SALT to a secret random string")
    df = pd.read_parquet(SRC)
    df = df.drop(columns=["commit_message"])
    df["actor"] = pseudonymise(df["actor"], salt, "user_")
    df["triggering_actor"] = pseudonymise(df["triggering_actor"], salt, "user_")
    df["commit_author_email"] = pseudonymise(df["commit_author_email"], salt, "email_")
    fork = df["head_repo"] != df["repo"]
    other = df["is_default_branch"] == 0
    df.loc[other, "head_branch"] = pseudonymise(df.loc[other, "head_branch"], salt, "branch_")
    df.loc[fork, "head_repo"] = pseudonymise(df.loc[fork, "head_repo"], salt, "fork_")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print("saved", OUT, len(df), "runs")
    export_runs()
