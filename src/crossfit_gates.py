"""Cross-fitted evaluation of the free statistic and the alternative gates.

Reproduces manuscript Section 4.3, Table 6 and the robustness checks of
Sections 3.7 and 4.8 from the per-item prediction tables and label score
matrices. CPU only.

    python src/crossfit_gates.py PRED_DIR OUT_DIR

PRED_DIR holds `<model>__<dataset>.parquet` and `<model>__<dataset>__scores.npz`
for qwen3-1.7b, qwen3-4b and qwen3-14b (folder `results/tier_a` of the Zenodo
archive). Writes:

    crossfit_gates.csv       saving, retention and offload rate per method and pair
    crossfit_bootstrap.csv   95% bootstrap intervals for the free statistic
    gate_differences.csv     paired differences of each gate from the free statistic
    cpc_minimum.csv          where cost per correct decision is minimised on each frontier

Protocol (manuscript Section 3.6): five random five-fold splits. In each split
the statistic is chosen, any learned gate is trained and the threshold is
located on the four training folds only; learned gates are scored out of fold
inside the training folds (inner five-fold) before the threshold is placed.
Saving is 1 - C(E)/C(E_all) on the pooled held-out decisions of a split, and
retention is held-out accuracy divided by remote-tier accuracy.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0
PARAMS = {"qwen3-1.7b": 1.7, "qwen3-4b": 4.0}
LARGE, LARGE_PARAMS = "qwen3-14b", 14.0
DATASETS = ["cfpb", "banking77", "ledgar", "clinc150"]
SIGNALS = ["c1_max_softmax", "c2_margin", "c3_norm_entropy"]
N_SPLITS, N_FOLDS, N_STEPS = 5, 5, 200


# --------------------------------------------------------------------------- data
def load_pair(pred_dir: Path, small: str, dataset: str) -> dict:
    s = pd.read_parquet(pred_dir / f"{small}__{dataset}.parquet")
    l = pd.read_parquet(pred_dir / f"{LARGE}__{dataset}.parquet")
    m = s.merge(l, on="instance_id", suffixes=("_s", "_l"))
    z = np.load(pred_dir / f"{small}__{dataset}__scores.npz", allow_pickle=True)
    labels = list(z["labels"])
    scores = z["norms"][m.instance_id.values].astype(float)      # length-normalised log scores
    gold = m.gold_s.map({lab: i for i, lab in enumerate(labels)}).values
    s_ok = (m.pred_s == m.gold_s).values.astype(int)
    l_ok = (m.pred_l == m.gold_s).values.astype(int)
    return {
        "dataset": dataset, "small": small, "n": len(m), "K": len(labels),
        "s_ok": s_ok, "l_ok": l_ok, "scores": scores, "gold": gold,
        "signals": {c: m[f"{c}_s"].values.astype(float) for c in SIGNALS},
        "c_s": (PARAMS[small] * (m.prefix_tokens_s + m.label_tokens_s)).values.astype(float),
        "c_l": (LARGE_PARAMS * (m.prefix_tokens_l + m.label_tokens_l)).values.astype(float),
        "prefix_tokens": m.prefix_tokens_s.values.astype(float),
        "label_tokens": m.label_tokens_s.values.astype(float),
    }


def softmax(x: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = x / t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def features(d: dict, idx: np.ndarray) -> np.ndarray:
    """The thirteen features of manuscript Section 3.6."""
    sc = d["scores"][idx]
    p = softmax(sc)
    ps = -np.sort(-p, axis=1)
    top5 = ps[:, :5] if ps.shape[1] >= 5 else np.pad(ps, ((0, 0), (0, 5 - ps.shape[1])))
    margin = ps[:, 0] - ps[:, 1]
    ent = -(p * np.log(np.clip(p, 1e-12, None))).sum(1) / np.log(p.shape[1])
    raw = np.column_stack([sc.mean(1), sc.std(1), sc.max(1), sc.min(1)])
    return np.column_stack([top5, margin, ent, raw, np.log(d["prefix_tokens"][idx]),
                            d["label_tokens"][idx] / d["K"]])


# ---------------------------------------------------------------- thresholds
def cheapest_threshold(conf, s_ok, l_ok, target):
    """Fewest offloads (offload iff conf < theta) with accuracy >= target * remote accuracy."""
    order = np.argsort(conf, kind="stable")
    sc = conf[order]
    gain = np.concatenate([[0], np.cumsum((l_ok - s_ok)[order])])
    need = target * l_ok.mean() * len(conf) - s_ok.sum()
    cands = np.concatenate([[-np.inf], np.unique(np.quantile(conf, np.linspace(0, 1, N_STEPS))), [np.inf]])
    n_esc = np.searchsorted(sc, cands, side="left")
    ok = np.nonzero(gain[n_esc] >= need - 1e-9)[0]
    return cands[ok[0]] if len(ok) else np.inf


def outcome(esc, d, idx=None):
    idx = np.arange(d["n"]) if idx is None else idx
    s_ok, l_ok, cs, cl = d["s_ok"][idx], d["l_ok"][idx], d["c_s"][idx], d["c_l"][idx]
    acc = np.where(esc, l_ok, s_ok).mean()
    return {"retention": acc / l_ok.mean(), "offload": esc.mean(),
            "saving": 1 - (cs.sum() + cl[esc].sum()) / (cs.sum() + cl.sum())}


# --------------------------------------------------------------------- gates
def fit_temperature(scores, gold):
    ts = np.exp(np.linspace(np.log(0.05), np.log(20), 121))
    nll = [-np.log(np.clip(softmax(scores, t)[np.arange(len(gold)), gold], 1e-12, None)).mean() for t in ts]
    return ts[int(np.argmin(nll))]


def make_model(kind):
    if kind == "gbdt":
        return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
                                              min_samples_leaf=20, random_state=SEED)
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def learned_conf(kind, target_fn, d, tr, te, seed):
    """Out-of-fold scores on tr (inner folds) and scores on te from a model fit on all of tr."""
    X_tr, X_te = features(d, tr), features(d, te)
    y = target_fn(d, tr)

    def fit_predict(Xa, ya, Xb):
        mdl = make_model(kind)
        if kind != "ridge" and len(np.unique(ya)) < 2:
            return np.full(len(Xb), float(ya.mean()))
        mdl.fit(Xa, ya)
        return mdl.predict(Xb) if kind == "ridge" else mdl.predict_proba(Xb)[:, 1]

    inner = np.array_split(np.random.default_rng(seed).permutation(len(tr)), N_FOLDS)
    oof = np.empty(len(tr))
    for i in range(N_FOLDS):
        b = inner[i]
        a = np.concatenate([inner[j] for j in range(N_FOLDS) if j != i])
        oof[b] = fit_predict(X_tr[a], y[a], X_tr[b])
    return oof, fit_predict(X_tr, y, X_te)


TARGETS = {
    "lr_corr": ("lr", lambda d, i: d["s_ok"][i], +1),            # high = confident -> keep
    "gbdt_corr": ("gbdt", lambda d, i: d["s_ok"][i], +1),
    "lr_gain": ("lr", lambda d, i: (1 - d["s_ok"][i]) * d["l_ok"][i], -1),   # high gain -> offload
    "ridge_signed": ("ridge", lambda d, i: d["l_ok"][i] - d["s_ok"][i], -1),  # signed gain o_l - o_s
}


def gate_confidences(method, d, tr, te, seed):
    """Return (confidence on training folds, confidence on held-out fold); offload iff low."""
    if method in ("free", "free_cost"):
        if method == "free":
            au = {c: roc_auc_score(d["s_ok"][tr], d["signals"][c][tr]) for c in SIGNALS}
            best = max(au, key=au.get)
        else:  # choose the statistic whose training-fold threshold offloads least
            def offl(c):
                th = cheapest_threshold(d["signals"][c][tr], d["s_ok"][tr], d["l_ok"][tr], TARGET)
                return (d["signals"][c][tr] < th).mean()
            best = min(SIGNALS, key=offl)
        return d["signals"][best][tr], d["signals"][best][te]
    if method == "temp":
        t = fit_temperature(d["scores"][tr], d["gold"][tr])
        return softmax(d["scores"][tr], t).max(1), softmax(d["scores"][te], t).max(1)
    kind, fn, sign = TARGETS[method]
    a, b = learned_conf(kind, fn, d, tr, te, seed)
    return sign * a, sign * b


METHODS = ["free", "free_cost", "temp", "lr_corr", "gbdt_corr", "lr_gain", "ridge_signed"]
TARGET = 0.95


def crossfit(d, method, target=0.95, idx=None, splits=N_SPLITS, seed=SEED):
    """Mean held-out outcome over random five-fold splits; also returns per-split rows."""
    global TARGET
    TARGET = target
    idx = np.arange(d["n"]) if idx is None else idx
    rows = []
    for sp in range(splits):
        folds = np.array_split(np.random.default_rng(seed + sp).permutation(len(idx)), N_FOLDS)
        esc = np.zeros(len(idx), bool)
        for i in range(N_FOLDS):
            te = idx[folds[i]]
            tr = idx[np.concatenate([folds[j] for j in range(N_FOLDS) if j != i])]
            c_tr, c_te = gate_confidences(method, d, tr, te, seed + 100 * sp + i)
            th = cheapest_threshold(c_tr, d["s_ok"][tr], d["l_ok"][tr], target)
            esc[folds[i]] = c_te < th
        rows.append(outcome(esc, d, idx))
    return pd.DataFrame(rows)


# ------------------------------------------------------------- extra checks
def cpc_minimum(d, conf):
    """Offload rate at which measured cost per correct decision is lowest (nu = 0)."""
    order = np.argsort(conf, kind="stable")
    n = d["n"]
    cum_gain = np.concatenate([[0], np.cumsum((d["l_ok"] - d["s_ok"])[order])])
    cum_cost = np.concatenate([[0], np.cumsum(d["c_l"][order])])
    cpc = (d["c_s"].sum() + cum_cost) / (d["s_ok"].sum() + cum_gain)
    j = int(np.argmin(cpc))
    return j / n, float(cpc[0]), float(cpc.min())


def main(pred_dir: Path, out: Path, n_boot: int = 300):
    out.mkdir(parents=True, exist_ok=True)
    pairs = {(sm, ds): load_pair(pred_dir, sm, ds) for ds in DATASETS for sm in PARAMS}

    rows, diffs = [], []
    for (sm, ds), d in pairs.items():
        per = {}
        for mth in METHODS:
            r = crossfit(d, mth, 0.95)
            per[mth] = r
            rows.append({"dataset": ds, "small": sm, "method": mth, "target": 0.95,
                         "local_acc": round(d["s_ok"].mean(), 3),
                         "saving": r.saving.mean(), "saving_sd": r.saving.std(ddof=1),
                         "retention": r.retention.mean(), "retention_min": r.retention.min(),
                         "offload": r.offload.mean()})
        for tgt in (0.96, 0.99):
            r = crossfit(d, "free", tgt)
            rows.append({"dataset": ds, "small": sm, "method": "free", "target": tgt,
                         "local_acc": round(d["s_ok"].mean(), 3), "saving": r.saving.mean(),
                         "saving_sd": r.saving.std(ddof=1), "retention": r.retention.mean(),
                         "retention_min": r.retention.min(), "offload": r.offload.mean()})
        for mth in METHODS[1:]:
            diffs.append({"dataset": ds, "small": sm, "method": mth,
                          "diff_saving": (per[mth].saving - per["free"].saving).mean()})
        print(ds, sm, "done", flush=True)
    res = pd.DataFrame(rows)
    res.round(4).to_csv(out / "crossfit_gates.csv", index=False)

    # paired differences from the free statistic: mean over pairs with a bootstrap over pairs
    dd = pd.DataFrame(diffs)
    rng = np.random.default_rng(SEED)
    summ = []
    for mth, g in dd.groupby("method", sort=False):
        v = g.diff_saving.values
        boots = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(10000)]
        summ.append({"method": mth, "mean_diff": v.mean(), "lo": np.percentile(boots, 2.5),
                     "hi": np.percentile(boots, 97.5), "pairs_better": int((v > 0).sum())})
    pd.DataFrame(summ).round(4).to_csv(out / "gate_differences.csv", index=False)
    dd.round(4).to_csv(out / "gate_differences_by_pair.csv", index=False)

    # item bootstrap of the whole cross-fitted pipeline (free statistic), paired across local models
    boot = []
    for ds in DATASETS:
        n = pairs[("qwen3-1.7b", ds)]["n"]
        rng = np.random.default_rng(SEED)
        for b in range(n_boot):
            idx = rng.integers(0, n, n)
            r = {sm: crossfit(pairs[(sm, ds)], "free", 0.95, idx=idx, splits=1, seed=b).iloc[0]
                 for sm in PARAMS}
            boot.append({"dataset": ds, "b": b,
                         "save_17": r["qwen3-1.7b"].saving, "ret_17": r["qwen3-1.7b"].retention,
                         "save_4": r["qwen3-4b"].saving, "ret_4": r["qwen3-4b"].retention})
    B = pd.DataFrame(boot)
    B["diff"] = B.save_4 - B.save_17
    ci = []
    for ds, g in B.groupby("dataset", sort=False):
        q = lambda c: (np.percentile(g[c], 2.5), np.percentile(g[c], 97.5))
        ci.append({"dataset": ds, "save_17_lo": q("save_17")[0], "save_17_hi": q("save_17")[1],
                   "ret_17_lo": q("ret_17")[0], "ret_17_hi": q("ret_17")[1],
                   "save_4_lo": q("save_4")[0], "save_4_hi": q("save_4")[1],
                   "ret_4_lo": q("ret_4")[0], "ret_4_hi": q("ret_4")[1],
                   "diff_lo": q("diff")[0], "diff_hi": q("diff")[1]})
    pd.DataFrame(ci).round(4).to_csv(out / "crossfit_bootstrap.csv", index=False)

    # measured cost per correct decision along the full-sample frontier
    cp = []
    for (sm, ds), d in pairs.items():
        au = {c: roc_auc_score(d["s_ok"], d["signals"][c]) for c in SIGNALS}
        r_min, f0, fmin = cpc_minimum(d, d["signals"][max(au, key=au.get)])
        cp.append({"dataset": ds, "small": sm, "argmin_offload_rate": r_min,
                   "cpc_at_zero": f0, "cpc_min": fmin})
    pd.DataFrame(cp).to_csv(out / "cpc_minimum.csv", index=False)
    return res


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else Path("results"))
