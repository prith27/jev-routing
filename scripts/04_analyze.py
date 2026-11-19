"""Phase 3 analysis: regenerate every table and figure from committed scores. No API keys.

Inputs  results/scores/scores_*.parquet (router scores incl. cost_usd) and results/scores/inputs_{queries,outcomes}.parquet
        (labels and model costs; written from data/processed when present, so a clean clone needs no raw data).
Outputs results/tables/*.csv and results/figures/*.{png,pdf}.

Per (mode, ladder) task: temperature scaling (R6) fitted on val; flat control (R5); all metrics on TEST for
{all raw, all reweighted, hard, hard and solvable on this ladder, regular} with 95% bootstrap CIs; threshold transfer;
router-cost on/off; references. Controls: flat (R5) and a dataset-ID-only logistic regression (one-hot dataset name).
Luna chat (R2) uses the mean of three draws on val/test when scripts/03c_luna_repeats.py has been run.
Then across tasks: cross-router correlations (RQ3), paired differences (H1-H5), figures.
Bootstrap = resampling test queries (1,000 for L3, 300 for L13), the reference bundle is recomputed per resample.
"""
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata, spearmanr

from src import calibrate as cal
from src import cascade as cs
from src import metrics as mt
from src import plots
from src.bootstrap import bootstrap_draws, percentile_ci
from src.scorers import trained as tr_mod

TAB, FIG, SCD = ROOT / "results" / "tables", ROOT / "results" / "figures", ROOT / "results" / "scores"
CFG = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
import os
N_BOOT = {"L3": int(os.environ.get("ANALYSIS_NBOOT_L3", 1000)), "L13": int(os.environ.get("ANALYSIS_NBOOT_L13", 300))}   # env overrides are for debugging only
N_LAMBDA_BOOT = 120
TEMP_ROUTERS = ("jev", "openai_decisions", "luna_stated")
GROUPS = ("all_raw", "all_reweighted", "hard", "hard_solvable", "regular")
CONTROLS = ("flat", "dataset_id")      # diagnostic controls, kept out of the cross-router correlations
KEY_METRICS = ["ece", "ece_adaptive", "brier", "auroc", "auroc_within_rung_mean", "curve_auc", "gap_to_oracle", "gain_over_best_single",
               "cost_savings_at_matched_acc", "pareto_distance", "acc_at_fixed_tau", "cost_at_fixed_tau", "max_acc"]
TASKS: dict = {}


# ------------------------------------------------------------------------------------------------- inputs
def load_inputs():
    qp, op = SCD / "inputs_queries.parquet", SCD / "inputs_outcomes.parquet"
    proc = ROOT / "data" / "processed"
    if (proc / "queries.parquet").exists():
        q = pd.read_parquet(proc / "queries.parquet").drop(columns=["query"], errors="ignore")
        o = pd.read_parquet(proc / "outcomes.parquet")[["qid", "model", "correct", "cost"]]
        q.to_parquet(qp, index=False); o.to_parquet(op, index=False)
    return pd.read_parquet(qp).sort_values("qid").reset_index(drop=True), pd.read_parquet(op)


def load_scores() -> pd.DataFrame:
    files = sorted(f for f in SCD.glob("scores_L*_q*.parquet") if f.name.startswith("scores_L")) + sorted(SCD.glob("scores_trained_*.parquet"))
    # (startswith guards against case-insensitive matching of scores_luna_reps_*, which is merged below)
    if not files:
        sys.exit("no score files in results/scores")
    sc = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    # Luna chat (R2) is noisy draw to draw: where scripts/03c_luna_repeats.py added two more draws (val and test), use the
    # mean of the three draws and charge the router cost of all three calls. A draw that failed (NaN) is skipped in the mean.
    for f in sorted(f for f in SCD.glob("scores_luna_reps_L3_*.parquet") if f.name.startswith("scores_luna_reps")):
        reps = pd.read_parquet(f)
        mode = reps["mode"].iloc[0]
        agg = reps.groupby(["qid", "model"]).agg(p_sum=("p", lambda s: s.sum(min_count=1)), p_n=("p", "count"),
                                                 c_sum=("cost_usd", lambda s: s.fillna(0).sum())).reset_index()
        m = (sc["router"] == "luna_stated") & (sc["mode"] == mode) & (sc["ladder"] == "L3")
        base = sc[m].merge(agg, on=["qid", "model"], how="left")
        has = base["p_n"].notna()
        p0 = base["p"].fillna(0); n0 = base["p"].notna().astype(int)
        # rounded to 6 decimals: means of the same draws computed in different orders differ by float noise, and a monotone
        # map can merge values one ulp apart, which would change ties (and AUROC) under temperature scaling
        base.loc[has, "p"] = ((p0 + base["p_sum"].fillna(0)) / (n0 + base["p_n"].fillna(0)).replace(0, np.nan))[has].round(6)
        base.loc[has, "cost_usd"] = (base["cost_usd"].fillna(0) + base["c_sum"])[has]
        sc = pd.concat([sc[~m], base[sc.columns]], ignore_index=True)
    return sc


def pivot(df, qids, models, col):
    return df.pivot(index="qid", columns="model", values=col).reindex(index=qids, columns=models).to_numpy(float)


def build_tasks(q, o, scores, ladders):
    qids = q["qid"].tolist()
    for (ladder, mode), sc in scores.groupby(["ladder", "mode"]):
        models = ladders[ladder]
        om = o[o["model"].isin(models)]
        C, cost = pivot(om, qids, models, "correct"), pivot(om, qids, models, "cost")
        P, RC = {}, {}
        for router, g in sc.groupby("router"):
            P[router] = pivot(g, qids, models, "p")
            RC[router] = np.nan_to_num(pivot(g, qids, models, "cost_usd"), nan=0.0)
        split = q["split"].to_numpy()
        if mode == "qo":                       # R5 flat signal: train accuracy of each rung, same for every query (HLD 8.4)
            P["flat"] = np.tile(C[split == "train"].mean(axis=0), (len(qids), 1))
            RC["flat"] = np.zeros_like(C)
        # dataset-ID control: one logistic regression per rung on a one-hot of the dataset name only (fit on train, C on val
        # by Brier, same recipe as R4). It sees neither the query text nor the answer, so it is identical in both modes.
        X = pd.get_dummies(q["dataset"]).to_numpy(float)
        P["dataset_id"] = tr_mod.fit_predict({m: X for m in models}, C, models, split)
        RC["dataset_id"] = np.zeros_like(C)
        valid = np.ones(len(qids), bool)       # exclude NaN pairs consistently across routers (HLD 14)
        for r, m in P.items():
            if r not in CONTROLS:
                valid &= ~np.isnan(m).any(axis=1)
        TASKS[(mode, ladder)] = dict(mode=mode, ladder=ladder, models=models, C=C, cost=cost, P=P, RC=RC, valid=valid,
                                     split=split, group=q["group"].to_numpy(), dataset=q["dataset"].to_numpy(), solvable=C.max(axis=1) > 0, weight=q["weight"].to_numpy(), qids=np.array(qids),
                                     nan={r: pd.Series(np.isnan(m).any(axis=1)).groupby(q["group"].to_numpy()).mean().to_dict() for r, m in P.items() if r not in CONTROLS})


# ------------------------------------------------------------------------------------------------- one task
def eval_variants(D, variants, pos, w, unique, n_lambda, refs_cache=None):
    """All metrics for every variant on the query positions `pos` (with optional weights)."""
    C, cost, mode = D["C"][pos], D["cost"][pos], D["mode"]
    refs = mt.reference_bundle(C, cost, mode, w, n_lambda)
    out = {}
    for v, (P, RC) in variants.items():
        Ps = P[pos]
        d = mt.confidence_metrics(Ps, C, w, 15)
        d.update(mt.routing_metrics(Ps, C, cost, mode, RC[pos], True, w, include_unique=unique, n_lambda=n_lambda, refs=refs))
        d = {k: (float(x) if not isinstance(x, (np.ndarray, list)) else x) for k, x in d.items()}
        out[v] = d
    return out


def run_task(key):
    t0 = time.time()
    D = TASKS[key]
    mode, ladder, models = D["mode"], D["ladder"], D["models"]
    valid, split = D["valid"], D["split"]
    C, cost = D["C"], D["cost"]
    val = np.where((split == "val") & valid)[0]
    te = np.where((split == "test") & valid)[0]
    checks, temps = [], []

    # variants: raw routers + temperature-scaled copies fitted on val (R6)
    variants = {r: (D["P"][r], D["RC"][r]) for r in D["P"]}
    for r in TEMP_ROUTERS:
        if r in D["P"]:
            T = cal.fit_temperature(D["P"][r][val].ravel(), C[val].ravel())
            variants[f"{r}+T"] = (cal.apply_temperature(D["P"][r], T), D["RC"][r])
            temps.append({"router": r, "mode": mode, "ladder": ladder, "T": T, "n_val_pairs": int(val.size * len(models)),
                          "ece_val_raw": mt.ece(D["P"][r][val].ravel(), C[val].ravel()),
                          "ece_val_scaled": mt.ece(cal.apply_temperature(D["P"][r][val], T).ravel(), C[val].ravel())})
            a0 = mt.auroc(D["P"][r][te].ravel(), C[te].ravel()); a1 = mt.auroc(variants[f"{r}+T"][0][te].ravel(), C[te].ravel())
            checks.append(f"{ladder} {mode} {r}: AUROC raw {a0:.10f} vs scaled {a1:.10f} equal={abs(a0 - a1) < 1e-9}")
            assert abs(a0 - a1) < 1e-9, "temperature scaling changed AUROC"

    hard_te = te[D["group"][te] == "hard"]
    groups = {"all_raw": (te, None), "all_reweighted": (te, D["weight"][te]), "hard": (hard_te, None),
              "hard_solvable": (hard_te[D["solvable"][hard_te]], None),     # hard queries where at least one rung of THIS ladder is right
              "regular": (te[D["group"][te] == "regular"], None)}
    rows, draws_all, draws_grp, points_grp = [], {}, {}, {}
    nb = N_BOOT[ladder]
    for gname, (pos, w) in groups.items():
        point = eval_variants(D, variants, pos, w, unique=True, n_lambda=600)

        def fn(idx, pos=pos, w=w):
            sel = pos[idx]
            return eval_variants(D, variants, sel, None if w is None else D["weight"][sel], unique=False, n_lambda=N_LAMBDA_BOOT)
        draws = bootstrap_draws(fn, len(pos), nb, seed=42)
        for v in variants:
            for m, pv in point[v].items():
                if isinstance(pv, (list, np.ndarray)) or (m.startswith("auroc_rung") and ladder == "L13"):
                    continue
                lo, hi = percentile_ci([d[v][m] for d in draws])
                rows.append({"ladder": ladder, "mode": mode, "variant": v, "group": gname, "metric": m, "value": pv, "ci_lo": lo, "ci_hi": hi, "n_queries": len(pos)})
        if gname == "all_raw":
            draws_all = {v: {m: np.array([d[v][m] for d in draws]) for m in KEY_METRICS} for v in variants}
            points_all = point
        elif gname in ("hard", "hard_solvable"):
            hm = ("auroc_within_rung_mean", "curve_auc", "gain_over_best_single")
            draws_grp[gname] = {v: {m: np.array([d[v][m] for d in draws]) for m in hm} for v in variants}
            points_grp[gname] = {v: {m: point[v][m] for m in hm} for v in variants}

    # within-dataset-and-rung AUROC: per-query discrimination after removing what dataset identity alone explains.
    # Raw routers only (temperature scaling cannot change a ranking). Same resamples as above (same seed and n).
    raw = [v for v in variants if not v.endswith("+T")]
    for gname in ("all_raw", "hard", "hard_solvable", "regular"):
        pos = groups[gname][0]
        def fwd(idx, pos=pos):
            sel = pos[idx]
            return {v: mt.auroc_within_strata(variants[v][0][sel], C[sel], D["dataset"][sel]) for v in raw}
        point = fwd(np.arange(len(pos)))
        draws = bootstrap_draws(fwd, len(pos), nb, seed=42)
        for v in raw:
            lo, hi = percentile_ci([d[v] for d in draws])
            rows.append({"ladder": ladder, "mode": mode, "variant": v, "group": gname, "metric": "auroc_within_dataset_rung", "value": point[v],
                         "ci_lo": lo, "ci_hi": hi, "n_queries": len(pos)})

    # references, reliability, curves, sanity check (test, all raw)
    C_te, cost_te = C[te], cost[te]
    refs = mt.reference_bundle(C_te, cost_te, mode, None, 600)
    bs, lo_, hi_, front = refs["bs"], refs["lo"], refs["hi"], refs["front"]
    orc = cs.oracle_point(C_te, cost_te, mode)
    rnd = cs.random_curve(C_te, cost_te, mode)
    refrows = [{"ladder": ladder, "mode": mode, "group": "all_raw", "best_single_rung": bs["rung"] + 1, "best_single_model": models[bs["rung"]],
                "best_single_acc": bs["acc"], "best_single_cost": bs["cost"], "oracle_point_acc": orc["acc"], "oracle_point_cost": orc["cost"],
                "oracle_frontier_auc": mt.oracle_curve_auc(front, lo_, hi_), "random_auc": mt.curve_auc(rnd, lo_, hi_), "cost_lo": lo_, "cost_hi": hi_}]
    for g in ("hard", "hard_solvable", "regular"):
        pg = groups[g][0]
        rg = mt.reference_bundle(C[pg], cost[pg], mode, None, 600)
        og = cs.oracle_point(C[pg], cost[pg], mode)
        refrows.append({"ladder": ladder, "mode": mode, "group": g, "best_single_rung": rg["bs"]["rung"] + 1, "best_single_model": models[rg["bs"]["rung"]],
                        "best_single_acc": rg["bs"]["acc"], "best_single_cost": rg["bs"]["cost"], "oracle_point_acc": og["acc"], "oracle_point_cost": og["cost"],
                        "oracle_frontier_auc": mt.oracle_curve_auc(rg["front"], rg["lo"], rg["hi"]), "random_auc": mt.curve_auc(cs.random_curve(C[pg], cost[pg], mode), rg["lo"], rg["hi"]),
                        "cost_lo": rg["lo"], "cost_hi": rg["hi"]})
    rel, curves = [], {}
    for v, (P, RC) in variants.items():
        Pt = P[te]
        r = mt.reliability(Pt.ravel(), C_te.ravel(), 15)
        rel += [dict(ladder=ladder, mode=mode, variant=v, **x) for x in r.to_dict("records")]
        sim = cs.simulate(Pt, C_te, cost_te, mode, cs.tau_grid(Pt, 0.005, True), RC[te])
        x = (sim["cost"].to_numpy() - lo_) / (hi_ - lo_)
        grid = mt.X_GRID[::10]
        curves[v] = {"x": grid, "env": mt.envelope(x[x <= 1.0 + 1e-12], sim["acc"].to_numpy()[x <= 1.0 + 1e-12], grid)}
        bound = np.interp(sim["cost"], front["cost"], front["acc"])
        ok = bool((sim["acc"] <= bound + 1e-9).all())
        checks.append(f"{ladder} {mode} {v}: no point above the oracle frontier = {ok}")
        assert ok, f"{v} beats the oracle"
    plot_refs = {"front": {"x": (front["cost"].to_numpy() - lo_) / (hi_ - lo_), "acc": front["acc"].to_numpy()},
                 "random": {"x": (rnd["cost"].to_numpy() - lo_) / (hi_ - lo_), "acc": rnd["acc"].to_numpy()},
                 "bs": bs, "bs_x": (bs["cost"] - lo_) / (hi_ - lo_), "lo": lo_, "hi": hi_}

    # threshold transfer (HLD 9.3), router cost on/off (E7)
    trows, e7 = [], []
    for v, (P, RC) in variants.items():
        trs = mt.threshold_transfer({"P": P[val], "C": C[val], "cost": cost[val], "router_cost": RC[val]},
                                    {"P": P[te], "C": C[te], "cost": cost[te], "router_cost": RC[te]}, mode, lam=0.5, fixed_tau=0.5)
        trows.append({"ladder": ladder, "mode": mode, "variant": v, **trs})
        for gname in ("all_raw", "hard"):
            pos = te if gname == "all_raw" else te[D["group"][te] == "hard"]
            for inc in (True, False):
                r = mt.routing_metrics(P[pos], C[pos], cost[pos], mode, RC[pos], inc, None, include_unique=True, n_lambda=600)   # same grid as the main table
                e7.append({"ladder": ladder, "mode": mode, "variant": v, "group": gname, "router_cost_included": inc, "curve_auc": r["curve_auc"],
                           "gain_over_best_single": r["gain_over_best_single"], "cost_savings_at_matched_acc": r["cost_savings_at_matched_acc"]})
    # per-rung AUROC (appendix), L3 only
    perrung = []
    if ladder == "L3":
        for v in variants:
            cm = mt.confidence_metrics(variants[v][0][te], C_te, None, 15)
            perrung += [{"ladder": ladder, "mode": mode, "variant": v, "rung": k + 1, "model": models[k], "auroc": cm[f"auroc_rung{k + 1}"]} for k in range(len(models))]
    return {"key": key, "rows": rows, "refs": refrows, "rel": rel, "curves": curves, "plot_refs": plot_refs, "transfer": trows, "temps": temps,
            "e7": e7, "perrung": perrung, "draws": draws_all, "points": points_all, "draws_grp": draws_grp, "points_grp": points_grp, "checks": checks, "nan": D["nan"], "n_test": int(te.size),
            "n_valid": int(valid.sum()), "seconds": time.time() - t0}


# ------------------------------------------------------------------------------------------------- aggregation
def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    def resid(a, b):
        A = np.column_stack([np.ones_like(b), b]); beta = np.linalg.lstsq(A, a, rcond=None)[0]; return a - A @ beta
    return float(np.corrcoef(resid(rx, rz), resid(ry, rz))[0, 1])


def correlations(results):
    """RQ3: one point per (router variant, mode, ladder), values from the test all_raw group; CIs from the shared bootstrap resamples."""
    pts = []
    for res in results:
        mode, ladder = res["key"]
        for v, dr in res["draws"].items():
            if v in CONTROLS:
                continue
            pts.append({"variant": v, "mode": mode, "ladder": ladder, "point": res["points"][v], "draws": dr})
    n_boot = min(len(p["draws"]["ece"]) for p in pts)

    def stat(sel, k, center):
        ece = np.array([p[k]["ece"] for p in sel]); auc = np.array([p[k]["auroc"] for p in sel]); rau = np.array([p[k]["curve_auc"] for p in sel])
        wr = np.array([p[k]["auroc_within_rung_mean"] for p in sel])
        if center:                          # remove each (mode, ladder) group's mean, so pooling cannot create a correlation
            gid = np.array([f"{p['mode']}{p['ladder']}" for p in sel])
            for g in set(gid):
                m = gid == g; ece[m] -= ece[m].mean(); auc[m] -= auc[m].mean(); rau[m] -= rau[m].mean(); wr[m] -= wr[m].mean()
        return {"rho_auc_auroc": spearmanr(rau, auc)[0], "rho_auc_ece": spearmanr(rau, ece)[0], "rho_auc_auroc_within": spearmanr(rau, wr)[0],
                "partial_auroc_given_ece": partial_spearman(rau, auc, ece), "partial_ece_given_auroc": partial_spearman(rau, ece, auc)}

    metrics = ("ece", "auroc", "curve_auc", "auroc_within_rung_mean")
    rows = []
    for name, sel in (("excluding flat", pts), ("raw routers only (no +T, no flat)", [p for p in pts if not p["variant"].endswith("+T")])):
        for center in (False, True):
            def view(getter):
                return [{"mode": p["mode"], "ladder": p["ladder"], "k": {m: getter(p, m) for m in metrics}} for p in sel]
            pt_stat = stat(view(lambda p, m: p["point"][m]), "k", center)
            step = max(1, n_boot // 200)                                  # 200 resamples are plenty for a correlation CI
            boots = [stat(view(lambda p, m, b=b: p["draws"][m][b]), "k", center) for b in range(0, n_boot, step)]
            for m, val in pt_stat.items():
                lo, hi = percentile_ci([b[m] for b in boots])
                rows.append({"points": name, "centered_within_mode_ladder": center, "statistic": m, "value": val, "ci_lo": lo, "ci_hi": hi, "n_points": len(sel)})
    return pd.DataFrame(rows), pts


def paired_differences(results):
    """Paired bootstrap differences behind H1-H5 (same resamples across tasks, L3 test all_raw)."""
    D = {(r["key"], v): dr for r in results for v, dr in r["draws"].items()}
    P = {(r["key"], v): r["points"][v] for r in results for v in r["draws"]}
    rows = []

    def add(label, a, b, metric, kind):
        if a not in D or b not in D:
            return
        d = D[a][metric] - D[b][metric]
        lo, hi = percentile_ci(d)
        rows.append({"comparison": label, "kind": kind, "metric": metric, "value": P[a][metric] - P[b][metric], "ci_lo": lo, "ci_hi": hi})

    for mode in ("qo", "qa"):
        for a, b in (("jev", "openai_decisions"), ("jev", "luna_stated"), ("openai_decisions", "luna_stated"), ("jev", "trained"), ("openai_decisions", "trained"),
                     ("trained", "dataset_id"), ("jev", "dataset_id"), ("luna_stated", "dataset_id")):
            for m in ("ece", "brier", "auroc", "auroc_within_rung_mean", "curve_auc"):
                add(f"{a} - {b} [{mode}, L3]", (( mode, "L3"), a), ((mode, "L3"), b), m, "router difference (H1, H2)")
        for v in TEMP_ROUTERS:
            for m in ("ece", "brier", "curve_auc", "auroc"):
                add(f"{v}+T - {v} [{mode}, L3]", ((mode, "L3"), f"{v}+T"), ((mode, "L3"), v), m, "temperature scaling effect (H5)")
    for v in ("jev", "openai_decisions", "luna_stated", "trained", "jev+T", "openai_decisions+T", "luna_stated+T"):
        for m in ("auroc", "auroc_within_rung_mean", "ece", "curve_auc"):
            add(f"{v}: qa - qo [L3]", (("qa", "L3"), v), (("qo", "L3"), v), m, "seeing the answer (H4)")
    # H5: share of the ECE gap to Jev that temperature scaling closes for an LLM router
    for mode in ("qo", "qa"):
        for llm in ("openai_decisions", "luna_stated"):
            ks = [((mode, "L3"), x) for x in ("jev", llm, f"{llm}+T")]
            if all(k in D for k in ks):
                gap = D[ks[1]]["ece"] - D[ks[0]]["ece"]; closed = D[ks[1]]["ece"] - D[ks[2]]["ece"]
                frac = closed / np.where(np.abs(gap) < 1e-6, np.nan, gap)
                lo, hi = percentile_ci(frac)
                pgap = P[ks[1]]["ece"] - P[ks[0]]["ece"]
                rows.append({"comparison": f"share of (ECE {llm} - ECE jev) closed by +T [{mode}, L3]", "kind": "H5 recovery", "metric": "fraction",
                             "value": (P[ks[1]]["ece"] - P[ks[2]]["ece"]) / pgap if abs(pgap) > 1e-6 else np.nan, "ci_lo": lo, "ci_hi": hi})
    # the hard-query story: does the trained router beat the dataset-ID control, and the general-purpose routers, on hard queries?
    for r in results:
        mode, ladder = r["key"]
        if ladder != "L3":
            continue
        for g, dg in r["draws_grp"].items():
            pg = r["points_grp"][g]
            for a, b in (("trained", "dataset_id"), ("trained", "jev"), ("trained", "openai_decisions"), ("trained", "luna_stated"),
                         ("jev", "dataset_id"), ("luna_stated", "dataset_id"), ("jev", "openai_decisions")):
                if a in dg and b in dg:
                    for m in dg[a]:
                        lo, hi = percentile_ci(dg[a][m] - dg[b][m])
                        rows.append({"comparison": f"{a} - {b} [{mode}, L3, {g}]", "kind": f"group difference ({g})", "metric": m,
                                     "value": pg[a][m] - pg[b][m], "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------- main
def main():
    q, o = load_inputs()
    scores = load_scores()
    ladders = json.loads((ROOT / "data/processed/ladders.json").read_text()) if (ROOT / "data/processed/ladders.json").exists() else json.loads((SCD / "inputs_ladders.json").read_text())
    (SCD / "inputs_ladders.json").write_text(json.dumps(ladders, indent=2))
    TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    build_tasks(q, o, scores, ladders)
    print("tasks:", sorted(TASKS), flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(4, len(TASKS)), mp_context=multiprocessing.get_context("fork")) as ex:   # fork: workers inherit TASKS
        results = list(ex.map(run_task, sorted(TASKS)))
    print(f"tasks done in {time.time() - t0:.0f}s")
    for r in results:
        print(f"  {r['key']}: {r['n_valid']} valid queries, {r['n_test']} valid test queries, {r['seconds']:.0f}s")
        for c in r["checks"]:
            print("    check:", c)

    main_df = pd.DataFrame([x for r in results for x in r["rows"]])
    for ladder in ("L3", "L13"):
        d = main_df[main_df["ladder"] == ladder]
        if len(d):
            d.to_csv(TAB / f"main_{ladder}.csv", index=False)
    pd.DataFrame([x for r in results for x in r["refs"]]).to_csv(TAB / "references.csv", index=False)
    tr = pd.DataFrame([x for r in results for x in r["transfer"]]); tr.to_csv(TAB / "transfer.csv", index=False)
    pd.DataFrame([x for r in results for x in r["temps"]]).to_csv(TAB / "temperatures.csv", index=False)
    pd.DataFrame([x for r in results for x in r["e7"]]).to_csv(TAB / "router_cost_onoff.csv", index=False)
    pd.DataFrame([x for r in results for x in r["perrung"]]).to_csv(TAB / "auroc_per_rung.csv", index=False)
    rel = pd.DataFrame([x for r in results for x in r["rel"]]); rel.to_csv(TAB / "reliability.csv", index=False)
    nan_rows = [{"ladder": r["key"][1], "mode": r["key"][0], "router": rt, "group": g, "nan_rate": v} for r in results for rt, d in r["nan"].items() for g, v in d.items()]
    pd.DataFrame(nan_rows).to_csv(TAB / "nan_by_group.csv", index=False)
    corr, pts = correlations(results); corr.to_csv(TAB / "correlations.csv", index=False)
    paired = paired_differences(results); paired.to_csv(TAB / "paired_differences.csv", index=False)

    # curve data (so figures can be redrawn from CSV alone), then all figures
    crow, rrow = [], []
    for r in results:
        mode, ladder = r["key"]
        for v, c in r["curves"].items():
            crow += [{"ladder": ladder, "mode": mode, "variant": v, "x": float(x), "env": float(e)} for x, e in zip(c["x"], c["env"])]
        pr = r["plot_refs"]
        rrow += [{"ladder": ladder, "mode": mode, "kind": "front", "x": float(x), "acc": float(a)} for x, a in zip(pr["front"]["x"], pr["front"]["acc"])]
        rrow += [{"ladder": ladder, "mode": mode, "kind": "random", "x": float(x), "acc": float(a)} for x, a in zip(pr["random"]["x"], pr["random"]["acc"])]
        rrow += [{"ladder": ladder, "mode": mode, "kind": "bs", "x": float(pr["bs_x"]), "acc": float(pr["bs"]["acc"])}]
    pd.DataFrame(crow).to_csv(TAB / "curves.csv", index=False); pd.DataFrame(rrow).to_csv(TAB / "curve_refs.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    plots.make_all(TAB, FIG)
    m3 = main_df[main_df["ladder"] == "L3"]

    # console summary
    print("\n== L3 test, all queries (raw): point estimates with 95% CI")
    s = m3[(m3["group"] == "all_raw") & m3["metric"].isin(["ece", "brier", "auroc", "auroc_within_rung_mean", "curve_auc", "gain_over_best_single"])]
    s = s.assign(txt=lambda d: d.apply(lambda r: f"{r.value:.3f} [{r.ci_lo:.3f},{r.ci_hi:.3f}]", axis=1)).pivot_table(index=["mode", "variant"], columns="metric", values="txt", aggfunc="first")
    print(s.to_string())
    print("\n== references (test)"); print(pd.read_csv(TAB / "references.csv").round(3).to_string(index=False))
    print("\n== correlations (RQ3)"); print(corr.round(3).to_string(index=False))
    print("\n== paired differences"); print(paired.round(3).to_string(index=False))
    def show(name, query=None):
        d = pd.read_csv(TAB / name) if (TAB / name).stat().st_size > 1 else pd.DataFrame()
        d = d.query(query) if (query and len(d)) else d
        print(d.round(4).to_string(index=False) if len(d) else "(none)")
    print("\n== temperatures"); show("temperatures.csv")
    print("\n== NaN rate by group (only where > 0)"); show("nan_by_group.csv", "nan_rate > 0")


if __name__ == "__main__":
    main()
