"""Figures 1-7 (HLD 11.2). One palette everywhere (Okabe-Ito, colorblind-safe); each router also has its own marker
and line style so the figures stay readable in grayscale. Jev is always the same vermillion."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False})

COLORS = {"jev": "#D55E00", "openai_decisions": "#0072B2", "luna_stated": "#009E73", "trained": "#CC79A7", "flat": "#7F7F7F", "dataset_id": "#E69F00"}
MARKERS = {"jev": "o", "openai_decisions": "s", "luna_stated": "^", "trained": "D", "flat": "x", "dataset_id": "P"}
STYLES = {"jev": "-", "openai_decisions": "--", "luna_stated": "-.", "trained": ":", "flat": (0, (1, 1)), "dataset_id": (0, (5, 2))}
NAMES = {"jev": "Jev", "openai_decisions": "GPT-6 Luna (Decisions)", "luna_stated": "GPT-6 Luna (chat)", "trained": "Trained (emb.+LR)", "flat": "Flat", "dataset_id": "Dataset ID only"}
MODE_NAMES = {"qo": "query-only (routing)", "qa": "query+answer (cascade)"}
SHORT = {"jev": "Jev", "openai_decisions": "Dec.", "luna_stated": "Chat", "trained": "Trained", "flat": "Flat", "dataset_id": "Dataset"}


def short_label(variant: str) -> str:
    base, t = split_name(variant)
    return SHORT[base] + (" +T" if t else "")


def split_name(variant: str) -> tuple[str, bool]:
    """'jev+T' -> ('jev', True)."""
    return (variant[:-2], True) if variant.endswith("+T") else (variant, False)


def label(variant: str) -> str:
    base, t = split_name(variant)
    return NAMES[base] + (" + T" if t else "")


def style(variant: str) -> dict:
    base, t = split_name(variant)
    return {"color": COLORS[base], "marker": MARKERS[base], "ls": STYLES[base] if not t else (0, (3, 1, 1, 1)), "alpha": 1.0}


def save(fig, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig1_money_plot(points: pd.DataFrame, out_dir: Path) -> None:
    """ECE (x) vs within-rung AUROC (y); color = routing curve AUC (viridis); marker = mode. One point per (router variant,
    mode, ladder). Within-rung AUROC removes the between-model component that pooled AUROC includes (flat sits at 0.5)."""
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    sc = None
    for mode, mk in (("qo", "o"), ("qa", "s")):
        d = points[points["mode"] == mode]
        l3, l13 = d[d["ladder"] == "L3"], d[d["ladder"] == "L13"]
        sc = ax.scatter(l3["ece"], l3["auroc_within"], c=l3["curve_auc"], cmap="viridis", vmin=points["curve_auc"].min(), vmax=points["curve_auc"].max(),
                        marker=mk, s=75, edgecolor="black", linewidth=0.8, label=MODE_NAMES[mode] + ", L3")
        ax.scatter(l13["ece"], l13["auroc_within"], c=l13["curve_auc"], cmap="viridis", vmin=points["curve_auc"].min(), vmax=points["curve_auc"].max(),
                   marker=mk, s=28, edgecolor="black", linewidth=0.5, alpha=0.8, label=MODE_NAMES[mode] + ", L13 (small)")
    for r in points[points["ladder"] == "L3"].itertuples():          # label L3 points only; L13 would overlap
        base, is_t = split_name(r.variant)
        right = r.ece > 0.27                                         # keep labels inside the axes, away from the color bar
        dx, dy = (-5 if (right or is_t) else 5), (-9 if is_t else 5)
        ax.annotate(short_label(r.variant), (r.ece, r.auroc_within), fontsize=7.5, xytext=(dx, dy), textcoords="offset points",
                    ha="right" if (right or is_t) else "left", va="center")
    ax.axhline(0.5, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("calibration error (ECE, lower is better)")
    ax.set_ylabel("discrimination (within-rung AUROC, mean over rungs)")
    ax.set_xlim(-0.01, 0.36); ax.set_ylim(0.48, 0.80)
    ax.set_title("Calibration vs. discrimination, colored by routing quality")
    cb = fig.colorbar(sc, ax=ax); cb.set_label("routing curve AUC")
    ax.legend(loc="lower right", fontsize=7, frameon=False)
    save(fig, out_dir, "fig1_money_plot")


def _curve_panel(ax, curves: dict, refs: dict, title: str, xlabel: bool = True) -> None:
    f = refs["front"]
    ax.plot(f["x"], f["acc"], color="black", lw=1.6, label="Oracle frontier")
    ax.plot(refs["random"]["x"], refs["random"]["acc"], color="grey", lw=1.2, ls=":", label="Random")
    ax.scatter([refs["bs_x"]], [refs["bs"]["acc"]], color="black", marker="*", s=90, zorder=5, label="Best Single")
    for v, sim in curves.items():
        st = style(v)
        ax.plot(sim["x"], sim["env"], color=st["color"], ls=st["ls"], lw=1.6, label=label(v))
    ax.set_title(title, fontsize=9)
    ax.set_xlim(0, 1.05)
    if xlabel:
        ax.set_xlabel("normalized cost (0 = cheapest rung, 1 = Best Single / full ladder)")
    ax.grid(alpha=0.25)


def fig_cost_accuracy(panels: list[tuple[str, dict, dict]], out_dir: Path, name: str, suptitle: str) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 4.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (title, curves, refs) in zip(axes, panels):
        _curve_panel(ax, curves, refs, title)
    axes[0].set_ylabel("accuracy of accepted answers")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(len(l), 4), frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(suptitle, fontsize=10)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    save(fig, out_dir, name)


def fig3_reliability(rel: pd.DataFrame, variants: list[str], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, mode in zip(axes, ("qo", "qa")):
        ax.plot([0, 1], [0, 1], color="grey", lw=1, ls=":")
        for v in variants:
            d = rel[(rel["variant"] == v) & (rel["mode"] == mode) & (rel["ladder"] == "L3")]
            if d.empty:
                continue
            st = style(v)
            ax.plot(d["mean_p"], d["frac_correct"], color=st["color"], ls=st["ls"], marker=st["marker"], ms=4, lw=1.3, label=label(v))
        ax.set_title(MODE_NAMES[mode], fontsize=9)
        ax.set_xlabel("mean predicted probability")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("observed accuracy")
    axes[0].legend(fontsize=7)
    fig.suptitle("Reliability diagrams (L3, test; equal-width bins)", fontsize=10)
    save(fig, out_dir, "fig3_reliability")


def fig4_qo_vs_qa(df: pd.DataFrame, out_dir: Path) -> None:
    """Paired bars: AUROC without and with the answer, per router, panels hard/regular."""
    variants = [v for v in df["variant"].unique() if not v.endswith("+T") and v != "flat"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, grp in zip(axes, ("hard", "regular")):
        x = np.arange(len(variants)); w = 0.38
        for j, mode in enumerate(("qo", "qa")):
            vals, los, his = [], [], []
            for v in variants:
                r = df[(df["variant"] == v) & (df["mode"] == mode) & (df["group"] == grp)]
                vals.append(r["value"].iloc[0] if len(r) else np.nan)
                los.append(r["ci_lo"].iloc[0] if len(r) else np.nan); his.append(r["ci_hi"].iloc[0] if len(r) else np.nan)
            vals, los, his = map(np.array, (vals, los, his))
            ax.bar(x + (j - 0.5) * w, vals, w, color=[COLORS[v] for v in variants], alpha=0.55 if mode == "qo" else 1.0,
                   hatch="" if mode == "qa" else "//", edgecolor="black", linewidth=0.6,
                   yerr=[vals - los, his - vals], capsize=2, label=MODE_NAMES[mode])
        ax.axhline(0.5, color="grey", lw=0.8, ls=":")
        ax.set_xticks(x); ax.set_xticklabels([NAMES[v].replace(" (", "\n(") for v in variants], fontsize=7)
        ax.set_title(f"{grp} queries", fontsize=9)
    axes[0].set_ylabel("within-rung AUROC, mean over rungs (95% CI)")
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc="grey", alpha=0.55, hatch="//", ec="black"), plt.Rectangle((0, 0), 1, 1, fc="grey", ec="black")],
               [MODE_NAMES["qo"], MODE_NAMES["qa"]], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Does seeing the answer change discrimination? (L3, test)", fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    save(fig, out_dir, "fig4_qo_vs_qa_auroc")


def fig5_transfer(tr: pd.DataFrame, refs: pd.DataFrame, out_dir: Path) -> None:
    """Where each router lands at the natural threshold tau = 0.5 (L3, test): accuracy vs. cost, with Best Single.
    Temperature scaling leaves tau = 0.5 unchanged (it is a fixed point of the map), so only raw routers are drawn.
    Tuned thresholds are omitted: matching Best Single's validation accuracy puts every router at Best Single by construction."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=True)
    for ax, mode in zip(axes, ("qo", "qa")):
        d = tr[(tr["mode"] == mode) & (tr["ladder"] == "L3") & ~tr["variant"].str.endswith("+T") & (tr["variant"] != "dataset_id")]
        r = refs[(refs["ladder"] == "L3") & (refs["mode"] == mode) & (refs["group"] == "all_raw")].iloc[0]
        ax.scatter([r.best_single_cost], [r.best_single_acc], marker="*", s=170, color="black", zorder=5, label="Best Single")
        for v in d["variant"]:
            row = d[d["variant"] == v].iloc[0]
            st = style(v)
            ax.scatter(row.fixed_test_cost, row.fixed_test_acc, color=st["color"], marker=st["marker"], s=70, edgecolor="black", linewidth=0.7, label=label(v), zorder=4)
        ax.set_title(MODE_NAMES[mode]); ax.set_xlabel(r"mean cost per query at $\tau$ = 0.5 (USD)"); ax.grid(alpha=0.25)
        ax.set_xlim(0, max(r.best_single_cost, d["fixed_test_cost"].max()) * 1.12)
    axes[0].set_ylabel(r"test accuracy at $\tau$ = 0.5")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Behavior at the natural threshold, L3 test set", fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    save(fig, out_dir, "fig5_transfer")


def fig6_hard_vs_regular(df: pd.DataFrame, out_dir: Path) -> None:
    """Routing curve AUC and gain over Best Single by group, L3."""
    variants = [v for v in df["variant"].unique() if v != "flat" and not v.endswith("+T")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, metric, ttl in zip(axes, ("curve_auc", "gain_over_best_single"), ("routing curve AUC", "best accuracy gain over Best Single, at or below its cost")):
        for j, mode in enumerate(("qo", "qa")):
            for i, grp in enumerate(("hard", "regular")):
                xs = []
                for k, v in enumerate(variants):
                    r = df[(df["variant"] == v) & (df["mode"] == mode) & (df["group"] == grp) & (df["metric"] == metric)]
                    if not len(r):
                        continue
                    x = k + (j * 2 + i - 1.5) * 0.18
                    val, lo, hi = r["value"].iloc[0], r["ci_lo"].iloc[0], r["ci_hi"].iloc[0]
                    ax.errorbar(x, val, yerr=[[val - lo], [hi - val]], fmt="o" if mode == "qo" else "s", color=COLORS[v],
                                mfc=COLORS[v] if grp == "hard" else "white", ms=5, capsize=2, lw=1)
        ax.axhline(0, color="grey", lw=0.8, ls=":")
        ax.set_xticks(range(len(variants))); ax.set_xticklabels([NAMES[v].replace(" (", "\n(") for v in variants], fontsize=7)
        ax.set_title(ttl, fontsize=9); ax.grid(alpha=0.25)
    axes[0].plot([], [], "o", color="k", label="query-only, hard"); axes[0].plot([], [], "o", mfc="white", color="k", label="query-only, regular")
    axes[0].plot([], [], "s", color="k", label="query+answer, hard"); axes[0].plot([], [], "s", mfc="white", color="k", label="query+answer, regular")
    axes[0].legend(fontsize=7)
    fig.suptitle("Routing quality on hard vs. regular queries (L3, test, 95% CI)", fontsize=10)
    save(fig, out_dir, "fig6_hard_vs_regular")


def make_all(tab: Path, fig_dir: Path) -> None:
    """Draw every figure from results/tables/*.csv only, so figures regenerate without rerunning the analysis."""
    m3, m13 = pd.read_csv(tab / "main_L3.csv"), pd.read_csv(tab / "main_L13.csv")
    allm = pd.concat([m3, m13])
    a = allm[(allm["group"] == "all_raw") & (allm["variant"] != "dataset_id") & allm["metric"].isin(["ece", "auroc_within_rung_mean", "curve_auc"])]
    pts = a.pivot_table(index=["variant", "mode", "ladder"], columns="metric", values="value").reset_index().rename(columns={"auroc_within_rung_mean": "auroc_within"})
    fig1_money_plot(pts, fig_dir)
    curves, refs = pd.read_csv(tab / "curves.csv"), pd.read_csv(tab / "curve_refs.csv")
    for ladder, name in (("L3", "fig2_cost_accuracy_L3"), ("L13", "fig7_cost_accuracy_L13")):
        panels = []
        for m in ("qo", "qa"):
            c = curves[(curves.ladder == ladder) & (curves["mode"] == m) & ~curves.variant.str.endswith("+T") & (curves.variant != "dataset_id")]
            if c.empty:
                continue
            r = refs[(refs.ladder == ladder) & (refs["mode"] == m)]
            bs = r[r.kind == "bs"].iloc[0]
            rr = {"front": r[r.kind == "front"].rename(columns={"x": "x"}), "random": r[r.kind == "random"], "bs": {"acc": bs.acc}, "bs_x": bs.x}
            panels.append((f"{MODE_NAMES[m]}, {ladder}", {v: g for v, g in c.groupby("variant")}, rr))
        if panels:
            fig_cost_accuracy(panels, fig_dir, name, f"Cost-accuracy curves, {ladder} ladder, test set (router cost included)")
    fig3_reliability(pd.read_csv(tab / "reliability.csv"), ["jev", "openai_decisions", "openai_decisions+T", "luna_stated", "luna_stated+T"], fig_dir)
    fig4_qo_vs_qa(m3[m3["metric"] == "auroc_within_rung_mean"], fig_dir)
    fig5_transfer(pd.read_csv(tab / "transfer.csv"), pd.read_csv(tab / "references.csv"), fig_dir)
    fig6_hard_vs_regular(m3[m3["group"].isin(["hard", "regular"])], fig_dir)
