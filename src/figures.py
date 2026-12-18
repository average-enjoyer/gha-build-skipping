"""Extra figure: per-project CI time saved at target recall 0.9 by the pooled LightGBM model,
offline evaluation vs online deployment simulation."""
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RES = Path(os.environ.get("RESULTS", Path(__file__).resolve().parent.parent / "results"))
a = pd.read_csv(RES / "main_results.csv")
on = pd.read_csv(RES / "online_results.csv")
off = a[a["model"] == "LGBM-Pooled"].set_index("repo")["time_saved@0.9"]
onl = on[(on["model"] == "LGBM-Pooled") & (on["target"] == 0.9)].set_index("repo")["time_saved"]
piv = pd.DataFrame({"Offline evaluation": off, "Online simulation": onl}).sort_values("Offline evaluation")
piv.index = ["vue core" if r == "vuejs/core" else r.split("/")[1] for r in piv.index]
plt.rcParams.update({"font.size": 12})
ax = piv.plot.barh(figsize=(6, 6.2), width=0.8, color=["#1f77b4", "#ff9f40"])
ax.set_xlabel("Share of CI time saved at target failure recall 0.9")
ax.set_ylabel("")
ax.legend(title=None, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False)
ax.grid(axis="x", alpha=.3)
plt.tight_layout()
plt.savefig(RES / "fig_projects.png", dpi=200)
