"""Screen candidate repositories: find the main CI workflow and its run volume / failure rate."""
import re
import sys

import pandas as pd

from gh import get

START = "2025-04-01"
CANDIDATES = """
pandas-dev/pandas scikit-learn/scikit-learn numpy/numpy matplotlib/matplotlib pydantic/pydantic
fastapi/fastapi encode/httpx psf/black pytest-dev/pytest python/mypy astral-sh/ruff astral-sh/uv
sqlalchemy/sqlalchemy celery/celery apache/airflow huggingface/transformers pytorch/vision
streamlit/streamlit gradio-app/gradio home-assistant/core scrapy/scrapy sphinx-doc/sphinx
vitejs/vite vercel/next.js prettier/prettier eslint/eslint microsoft/TypeScript facebook/react
vuejs/core sveltejs/svelte nodejs/node denoland/deno oven-sh/bun webpack/webpack jestjs/jest
vitest-dev/vitest microsoft/playwright storybookjs/storybook mui/material-ui angular/angular
grafana/grafana prometheus/prometheus kubernetes/kubectl hashicorp/terraform containerd/containerd
golang/tools gin-gonic/gin gohugoio/hugo traefik/traefik minio/minio cli/cli etcd-io/etcd
tokio-rs/tokio rust-lang/rust-analyzer BurntSushi/ripgrep sharkdp/bat nushell/nushell
bevyengine/bevy tauri-apps/tauri alacritty/alacritty helix-editor/helix
square/okhttp google/guava junit-team/junit5 spring-projects/spring-boot apache/kafka
elastic/elasticsearch keycloak/keycloak quarkusio/quarkus netty/netty
rails/rails discourse/discourse rubocop/rubocop laravel/framework symfony/symfony
dotnet/aspnetcore godotengine/godot neovim/neovim
""".split()

SKIP = re.compile(r"codeql|lock|stale|publish|release|label|dependabot|scorecard|zizmor|docs|"
                  r"triage|greet|welcome|backport|cla|sponsor|deploy|nightly|benchmark|bench|"
                  r"pages|copilot|review|issue|close|merge|changelog|size|assign|milestone", re.I)


def count(repo, wf, **params):
    d = get(f"/repos/{repo}/actions/workflows/{wf}/runs",
            {"per_page": 1, "created": f">={START}", **params})
    return d["total_count"] if d else 0


rows = []
for repo in CANDIDATES:
    wfs = get(f"/repos/{repo}/actions/workflows", {"per_page": 100})
    if not wfs:
        print(repo, "not found", flush=True)
        continue
    best = None
    for wf in wfs["workflows"]:
        if wf["state"] != "active" or not wf["path"].startswith(".github/workflows") or SKIP.search(wf["name"] + wf["path"]):
            continue
        n_push = count(repo, wf["id"], event="push")
        n_pr = count(repo, wf["id"], event="pull_request")
        n = n_push + n_pr
        if best is None or n > best["runs"]:
            best = dict(repo=repo, workflow_id=wf["id"], workflow=wf["name"], path=wf["path"],
                        runs=n, push=n_push, pr=n_pr)
    if best and best["runs"]:
        best["failures"] = count(repo, best["workflow_id"], status="failure")
        best["successes"] = count(repo, best["workflow_id"], status="success")
        best["fail_rate"] = best["failures"] / max(1, best["failures"] + best["successes"])
        rows.append(best)
        print({k: best[k] for k in ("repo", "workflow", "runs", "fail_rate")}, flush=True)

df = pd.DataFrame(rows).sort_values("runs", ascending=False)
df.to_csv(sys.argv[1] if len(sys.argv) > 1 else "data/screening.csv", index=False)
print(df.to_string())
