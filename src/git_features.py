"""Clone a repository and compute change features for every collected run.

For pull_request runs the change is diffed against the merge base of the PR head with
the default branch *as it was when the run was created* (the first-parent tip of the
default branch at that time), so that later merges cannot leak into the features; for
push runs against the head of the previous run on the same branch, falling back to the
first parent.
Output: data/raw/git/<owner>__<name>.parquet
"""
import re
import subprocess
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPOS = ROOT / "repos"
RUNS = ROOT / "data" / "raw" / "runs"
OUT = ROOT / "data" / "raw" / "git"

CATS = [
    ("ci", re.compile(r"^\.github/|\.gitlab-ci|azure-pipelines|\.circleci/")),
    ("test", re.compile(r"(^|/)(tests?|__tests__|spec|specs|testing|testdata|fixtures)/|(^|/)test_[^/]*$|_test\.\w+$|\.(test|spec)\.\w+$|Tests?\.\w+$")),
    ("docs", re.compile(r"(^|/)docs?/|\.(md|rst|txt|adoc)$", re.I)),
    ("build", re.compile(r"(^|/)(package(-lock)?\.json|yarn\.lock|pnpm-lock\.yaml|pyproject\.toml|setup\.(py|cfg)|requirements[^/]*\.txt|uv\.lock|poetry\.lock|Cargo\.(toml|lock)|go\.(mod|sum)|pom\.xml|build\.gradle(\.kts)?|settings\.gradle(\.kts)?|Gemfile(\.lock)?|composer\.(json|lock)|[^/]*\.csproj|Makefile|CMakeLists\.txt|tsconfig[^/]*\.json)$")),
]


def git(repo_dir, *args, check=True):
    r = subprocess.run(["git", "-C", str(repo_dir), *args], capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(r.stderr)
    return r


def clone(repo):
    d = REPOS / repo.replace("/", "__")
    if not d.exists():
        subprocess.run(["git", "clone", "--bare", "-q", f"https://github.com/{repo}.git", str(d)], check=True)
        # PR heads (including from forks) are only reachable via refs/pull/*
        git(d, "fetch", "-q", "origin", "+refs/pull/*/head:refs/pull/*", check=False)
    return d


def categorize(path):
    for name, rx in CATS:
        if rx.search(path):
            return name
    return "src"


def diff_features(d, base, sha):
    r = git(d, "diff", "--numstat", "--no-renames", base, sha, check=False)
    if r.returncode:
        return None
    f = defaultdict(int)
    dirs = set()
    for line in r.stdout.splitlines():
        a, dl, path = line.split("\t", 2)
        cat = categorize(path)
        f["files"] += 1
        f[f"files_{cat}"] += 1
        if a != "-":
            f["added"] += int(a)
            f["deleted"] += int(dl)
            f[f"churn_{cat}"] += int(a) + int(dl)
        dirs.add(path.split("/")[0])
    f["dirs"] = len(dirs)
    n = git(d, "rev-list", "--count", f"{base}..{sha}", check=False)
    f["commits"] = int(n.stdout) if not n.returncode else 1
    return dict(f)


def process(repo):
    out = OUT / (repo.replace("/", "__") + ".parquet")
    if out.exists():
        print(repo, "exists, skipping", flush=True)
        return
    runs = pd.read_parquet(RUNS / (repo.replace("/", "__") + ".parquet"))
    runs = runs.sort_values("created_at").reset_index(drop=True)
    d = clone(repo)
    default = git(d, "symbolic-ref", "--short", "HEAD").stdout.strip()

    # which head SHAs survive in the clone (force-pushed PR commits may be gone)
    shas = runs["head_sha"].unique()

    def present_shas():
        r = subprocess.run(["git", "-C", str(d), "cat-file", "--batch-check"], input="\n".join(shas) + "\n",
                           capture_output=True, text=True)
        return {line.split()[0] for line in r.stdout.splitlines() if not line.endswith("missing")}

    present = present_shas()
    # unreachable commits (force-pushed PRs, deleted branches) can still be fetched by SHA
    missing = [s for s in shas if s not in present]
    for k in range(0, len(missing), 200):
        git(d, "fetch", "-q", "origin", *missing[k:k + 200], check=False)
    if missing:
        present = present_shas()

    # author experience: prior commits by the same email
    log = git(d, "log", "--all", "--format=%ae%x09%ct").stdout.splitlines()
    by_author = defaultdict(list)
    for line in log:
        email, ts = line.rsplit("\t", 1)
        by_author[email.lower()].append(int(ts))
    for v in by_author.values():
        v.sort()

    # first-parent history of the default branch: (committer time, sha), to find its tip at any moment
    fp = []
    for line in git(d, "log", "--first-parent", "--format=%ct %H", default).stdout.splitlines():
        ts, h = line.split()
        fp.append((int(ts), h))
    fp.sort()
    fp_times = [t for t, _ in fp]

    # The commit time is not the time a commit reached the default branch (e.g. Copybara or
    # fast-forward pushes keep earlier commit times), so the tip is primarily taken from the
    # head SHA of the latest push run on the default branch created before the run.
    pushes = runs[(runs["event"] == "push") & (runs["head_branch"] == default)
                  & runs["head_sha"].isin(present)]
    push_tips = sorted(zip(pd.to_datetime(pushes["created_at"]).map(lambda t: t.timestamp()), pushes["head_sha"]))
    push_times = [t for t, _ in push_tips]

    def default_tip_at(ts):
        i = bisect_left(push_times, ts) - 1
        if i >= 0:
            return push_tips[i][1]
        i = bisect_right(fp_times, ts) - 1
        return fp[i][1] if i >= 0 else None

    prev_on_branch = {}
    tasks = []
    for i, run in runs.iterrows():
        sha = run["head_sha"]
        key = (run["head_repo"], run["head_branch"])
        if sha not in present:
            tasks.append((i, None))
        elif run["event"] == "pull_request":
            tip = default_tip_at(pd.Timestamp(run["created_at"]).timestamp())
            mb = git(d, "merge-base", tip, sha, check=False).stdout.strip() if tip else ""
            tasks.append((i, mb or f"{sha}^"))
        else:
            prev = prev_on_branch.get(key)
            tasks.append((i, prev if prev and prev != sha and prev in present else f"{sha}^"))
        prev_on_branch[key] = sha

    def work(t):
        i, base = t
        sha = runs.at[i, "head_sha"]
        feats = diff_features(d, base, sha) if base else None
        row = {"run_id": runs.at[i, "run_id"], "git_ok": feats is not None}
        if feats:
            row.update(feats)
        email = runs.at[i, "commit_author_email"]
        email = email.lower() if isinstance(email, str) else ""
        ts = pd.Timestamp(runs.at[i, "created_at"]).timestamp()
        row["author_prior_commits"] = bisect_left(by_author.get(email, []), ts)
        return row

    with ThreadPoolExecutor(12) as ex:
        rows = list(ex.map(work, tasks))
    df = pd.DataFrame(rows).fillna({c: 0 for c in ["files", "added", "deleted", "dirs"]})
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(repo, len(df), "runs, git_ok =", round(df["git_ok"].mean(), 3), flush=True)


if __name__ == "__main__":
    for repo in pd.read_csv(sys.argv[1])["repo"]:
        process(repo)
