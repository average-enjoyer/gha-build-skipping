"""Minimal GitHub REST client with rate-limit handling."""
import subprocess
import time

import requests

API = "https://api.github.com"
_session = requests.Session()
_session.headers.update({
    "Authorization": "Bearer " + subprocess.check_output(["gh", "auth", "token"], text=True).strip(),
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
})


def get(path, params=None, retries=5):
    url = path if path.startswith("http") else API + path
    for attempt in range(retries):
        r = _session.get(url, params=params, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (403, 429) and r.headers.get("X-RateLimit-Remaining") == "0":
            wait = int(r.headers["X-RateLimit-Reset"]) - time.time() + 5
            print(f"rate limit, sleeping {wait:.0f}s", flush=True)
            time.sleep(max(wait, 5))
            continue
        if r.status_code in (403, 429, 500, 502, 503, 504):
            print(f"retry {r.status_code} {url} {params} {r.text[:200]}", flush=True)
            time.sleep(2 ** attempt * 5)
            continue
        if r.status_code == 404:
            return None
        r.raise_for_status()
    raise RuntimeError(f"failed: {url} {params}")
