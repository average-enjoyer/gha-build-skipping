"""Collect all runs of one workflow in a time window into data/raw/runs/<owner>__<name>.parquet.

The runs endpoint returns at most 1000 results per filtered query, so the window is
split recursively until each slice fits.
"""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from gh import get

START = datetime(2025, 4, 1, tzinfo=timezone.utc)
END = datetime(2026, 10, 1, tzinfo=timezone.utc)
OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "runs"


def fmt(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_window(repo, wf, a, b):
    path = f"/repos/{repo}/actions/workflows/{wf}/runs"
    created = f"{fmt(a)}..{fmt(b - timedelta(seconds=1))}"
    first = get(path, {"per_page": 100, "created": created, "page": 1})
    total = first["total_count"]
    if total > 1000 and b - a > timedelta(minutes=10):
        mid = a + (b - a) / 2
        return fetch_window(repo, wf, a, mid) + fetch_window(repo, wf, mid, b)
    runs = first["workflow_runs"]
    page = 2
    while len(runs) < total and page <= 10:
        d = get(path, {"per_page": 100, "created": created, "page": page})
        if not d["workflow_runs"]:
            break
        runs += d["workflow_runs"]
        page += 1
    return runs


def flatten(r):
    hc = r.get("head_commit") or {}
    return dict(
        run_id=r["id"], run_number=r["run_number"], run_attempt=r["run_attempt"],
        event=r["event"], status=r["status"], conclusion=r["conclusion"],
        head_branch=r["head_branch"], head_sha=r["head_sha"],
        head_repo=(r.get("head_repository") or {}).get("full_name"),
        pr_numbers=",".join(str(p["number"]) for p in r.get("pull_requests") or []),
        actor=(r.get("actor") or {}).get("login"),
        actor_type=(r.get("actor") or {}).get("type"),
        triggering_actor=(r.get("triggering_actor") or {}).get("login"),
        created_at=r["created_at"], run_started_at=r.get("run_started_at"), updated_at=r["updated_at"],
        commit_message=hc.get("message"), commit_author_email=(hc.get("author") or {}).get("email"),
        commit_timestamp=hc.get("timestamp"),
    )


def collect(repo, wf):
    out = OUT / (repo.replace("/", "__") + ".parquet")
    if out.exists():
        print(repo, "exists, skipping", flush=True)
        return
    rows = []
    t = START
    while t < END:
        nxt = min(t + timedelta(days=30), END)
        got = fetch_window(repo, wf, t, nxt)
        rows += [flatten(r) for r in got]
        print(f"  {repo} {t.date()} +{len(got)}", flush=True)
        t = nxt
    df = pd.DataFrame(rows).drop_duplicates("run_id")
    df["repo"] = repo
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(repo, len(df), "runs", flush=True)


if __name__ == "__main__":
    selected = pd.read_csv(sys.argv[1])
    for _, row in selected.iterrows():
        collect(row["repo"], int(row["workflow_id"]))
