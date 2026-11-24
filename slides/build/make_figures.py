"""Charts for the class deck, drawn from results/tables/ only (no number is typed here).

Writes slides/figures/*.png (2x resolution, white background, large type for a classroom) and
slides/figures/numbers.json, which build_deck.js reads for every number it puts on a slide.
Router colors come from demo/src/routerColors.json, the same palette as the demo and the paper figures.

    python slides/build/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "results" / "tables"
OUT = ROOT / "slides" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

PAL = json.loads((ROOT / "demo" / "src" / "routerColors.json").read_text())
COL = {k: v["color"] for k, v in PAL["routers"].items()}
COL["flat"] = "#7F7F7F"
NAME = {k: v["name"] for k, v in PAL["routers"].items()}
NAME["flat"] = "Flat"
INK, MUTED, GRID = "#1F2937", "#6B7280", "#E5E7EB"

plt.rcParams.update({"font.family": "Arial", "font.size": 20, "axes.edgecolor": "#9CA3AF", "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})

m3 = pd.read_csv(T / "main_L3.csv")
m13 = pd.read_csv(T / "main_L13.csv")
refs = pd.read_csv(T / "references.csv")
tr = pd.read_csv(T / "transfer.csv")
noise = pd.read_csv(T / "repeat_noise.csv")
spend = pd.read_csv(T / "spend.csv")
lad = pd.read_csv(T / "ladders.csv")


def g(df, variant, mode, group, metric):
    r = df[(df.variant == variant) & (df["mode"] == mode) & (df.group == group) & (df.metric == metric)]
    return float(r.value.iloc[0])


def ref(ladder, mode, group, col):
    return float(refs[(refs.ladder == ladder) & (refs["mode"] == mode) & (refs.group == group)][col].iloc[0])


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


ROUTERS = ["jev", "openai_decisions", "luna_stated", "trained", "dataset_id"]

# ---- slide 6: regular vs hard, within-rung AUROC, query-only (dumbbell), the three general-purpose routers
GEN = ["jev", "openai_decisions", "luna_stated"]
fig, ax = plt.subplots(figsize=(11, 4.9))
for i, r in enumerate(GEN):
    reg, hard = g(m3, r, "qo", "regular", "auroc_within_rung_mean"), g(m3, r, "qo", "hard", "auroc_within_rung_mean")
    y = len(GEN) - 1 - i
    ax.plot([hard, reg], [y, y], color=COL[r], lw=6, alpha=0.35, solid_capstyle="round", zorder=1)
    ax.scatter([reg], [y], s=420, color="white", edgecolor=COL[r], linewidth=4.5, zorder=3)
    ax.scatter([hard], [y], s=420, color=COL[r], edgecolor=COL[r], linewidth=4.5, zorder=3)
    ax.text(reg, y + 0.3, f"{reg:.3f}", ha="center", va="bottom", fontsize=19, color=MUTED, bbox=dict(fc="white", ec="none", pad=1.5), zorder=4)
    ax.text(hard, y - 0.3, f"{hard:.3f}", ha="center", va="top", fontsize=19, color=COL[r], fontweight="bold", bbox=dict(fc="white", ec="none", pad=1.5), zorder=4)
ax.axvline(0.5, color=INK, ls=(0, (6, 4)), lw=2.2, zorder=0)
ax.text(0.5, len(GEN) - 0.25, "coin flip", ha="center", va="bottom", fontsize=19, color=INK, fontweight="bold", bbox=dict(fc="white", ec="none", pad=2), zorder=4)
ax.set_yticks(range(len(GEN)))
ax.set_yticklabels([NAME[r] for r in reversed(GEN)], fontsize=21)
ax.set_xlim(0.44, 0.78)
ax.set_ylim(-0.75, len(GEN) - 0.05)
ax.set_xticks([0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75])
ax.set_xlabel("discrimination (AUROC within a rung), router sees only the query", fontsize=17, color=MUTED)
ax.grid(axis="x", color=GRID)
ax.tick_params(axis="y", length=0)
h1 = ax.scatter([], [], s=260, color="white", edgecolor=INK, linewidth=3.5)
h2 = ax.scatter([], [], s=260, color=INK)
ax.legend([h1, h2], ["regular questions", "hard questions"], loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2, fontsize=18, frameon=False)
save(fig, "s6_hard_vs_regular.png")

# ---- slide 8 left: ladder-solvable hard queries; right: trained vs dataset ID
fig, ax = plt.subplots(figsize=(6.2, 4.6))
gen = ["jev", "openai_decisions", "luna_stated"]
vals = [g(m3, r, "qo", "hard_solvable", "auroc_within_rung_mean") for r in gen]
bars = ax.bar(range(3), vals, color=[COL[r] for r in gen], width=0.6)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=19, fontweight="bold")
ax.axhline(0.5, color=INK, ls=(0, (6, 4)), lw=2)
ax.set_title("dashed line = coin flip (0.5)", loc="right", fontsize=16, color=MUTED, pad=14)
ax.set_xticks(range(3))
ax.set_xticklabels(["Jev", "Luna\n(Decisions)", "Luna\n(chat)"], fontsize=17)
ax.set_ylim(0, 0.8)
ax.set_yticks([0, 0.25, 0.5, 0.75])
ax.set_ylabel("discrimination (AUROC)", fontsize=16, color=MUTED)
save(fig, "s8_solvable.png")

fig, ax = plt.subplots(figsize=(6.2, 4.6))
two = ["trained", "dataset_id"]
vals = [g(m3, r, "qo", "hard", "auroc_within_rung_mean") for r in two]
bars = ax.bar(range(2), vals, color=[COL[r] for r in two], width=0.55)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=19, fontweight="bold")
ax.axhline(0.5, color=INK, ls=(0, (6, 4)), lw=2)
ax.set_xticks(range(2))
ax.set_xticklabels(["Trained\n(embeddings)", "Dataset ID only\n(benchmark name)"], fontsize=17)
ax.set_title("dashed line = coin flip (0.5)", loc="right", fontsize=16, color=MUTED, pad=14)
ax.set_ylim(0, 0.8)
ax.set_yticks([0, 0.25, 0.5, 0.75])
ax.set_ylabel("discrimination (AUROC)", fontsize=16, color=MUTED)
save(fig, "s8_dataset.png")

# ---- backup: fixed threshold 0.5, query-only test accuracy
fx = tr[(tr.ladder == "L3") & (tr["mode"] == "qo") & ~tr.variant.str.endswith("+T") & (tr.variant != "flat")]
rows = [("Best Single", ref("L3", "qo", "all_raw", "best_single_acc"), "#374151")]
rows += [(NAME[r.variant], float(r.fixed_test_acc), COL[r.variant]) for r in fx.itertuples()]
rows.sort(key=lambda x: x[1])
fig, ax = plt.subplots(figsize=(10, 4.8))
for i, (n, v, c) in enumerate(rows):
    ax.barh(i, v, color=c, height=0.62)
    ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=18, fontweight="bold")
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows], fontsize=18)
ax.set_xlim(0, 0.7)
ax.set_xlabel("test accuracy at threshold 0.5, query only", fontsize=16, color=MUTED)
ax.tick_params(axis="y", length=0)
save(fig, "b3_fixed_threshold.png")

# ---- backup: L13 routing AUC, query-only
l13 = [("Jev", g(m13, "jev", "qo", "all_raw", "curve_auc"), COL["jev"]),
       ("Luna (Decisions)", g(m13, "openai_decisions", "qo", "all_raw", "curve_auc"), COL["openai_decisions"]),
       ("Random router", ref("L13", "qo", "all_raw", "random_auc"), "#9CA3AF"),
       ("Oracle", ref("L13", "qo", "all_raw", "oracle_frontier_auc"), "#374151")]
fig, ax = plt.subplots(figsize=(10, 4.2))
for i, (n, v, c) in enumerate(reversed(l13)):
    ax.barh(i, v, color=c, height=0.6)
    ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=18, fontweight="bold")
ax.set_yticks(range(len(l13)))
ax.set_yticklabels([x[0] for x in reversed(l13)], fontsize=18)
ax.set_xlim(0, 1.1)
ax.set_xlabel("routing AUC, 13-model ladder, query only (higher is better)", fontsize=16, color=MUTED)
ax.tick_params(axis="y", length=0)
save(fig, "b4_l13.png")

# ---- every number the deck quotes
nz = {(r.router, r.mode): float(r.corr_rep0_rep1) for r in noise.itertuples()}
N = {
    "ladder": [{"model": r.model, "cost": float(r.mean_train_cost)} for r in lad[lad.ladder == "L3"].itertuples()],
    "wr_qo": {g_: {r: g(m3, r, "qo", g_, "auroc_within_rung_mean") for r in ROUTERS} for g_ in ("hard", "regular", "hard_solvable", "all_raw")},
    "n_solv": int(m3[(m3.group == "hard_solvable") & (m3["mode"] == "qo")].n_queries.iloc[0]),
    "solv_oracle_acc": ref("L3", "qo", "hard_solvable", "oracle_point_acc"),
    "solv_bs_acc": ref("L3", "qo", "hard_solvable", "best_single_acc"),
    "ece_qo": {r: g(m3, r, "qo", "all_raw", "ece") for r in ["jev", "openai_decisions", "luna_stated", "luna_stated+T", "trained"]},
    "rauc_qo": {r: g(m3, r, "qo", "all_raw", "curve_auc") for r in ["luna_stated", "luna_stated+T"]},
    "fixed_acc": {r[0]: r[1] for r in rows},
    "l13": {x[0]: x[1] for x in l13},
    "noise": {"jev_qo": nz[("jev", "qo")], "dec_qo": nz[("openai_decisions", "qo")], "luna_qo": nz[("luna_stated", "qo")], "luna_qa": nz[("luna_stated", "qa")]},
    "spend_usd": float(spend.usd.sum()),
    "spend_calls": int(len(spend)),
}
(OUT / "numbers.json").write_text(json.dumps(N, indent=2))
print("wrote", sorted(p.name for p in OUT.iterdir()))
