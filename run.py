"""Train and evaluate everything, write results/ and the model bundle used by the dashboard.

    python run.py --nsl <NSL-KDD folder> [--unsw <UNSW-NB15 folder>]

Thresholds and model choices use a validation split carved out of the TRAINING data only;
the test files are used once, for the final numbers.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split

from ztids.data import load_nslkdd, load_unsw
from ztids.models import AutoencoderScorer, HybridScorer, baseline_models, feature_pipeline
from ztids.policy import (Policy, autoencoder_policy, classifier_metrics, detection_by_group, hybrid_policy,
                          policy_metrics, xgboost_policy)

SEED = 42


def prepare(ds, seed=SEED):
    numeric = [c for c in ds.train.X.columns if c not in ds.categorical]
    idx_tr, idx_va = train_test_split(np.arange(len(ds.train.y)), test_size=0.2, random_state=seed,
                                      stratify=ds.train.y)
    pipe = feature_pipeline(ds.categorical, numeric)
    Xtr = pipe.fit_transform(ds.train.X.iloc[idx_tr]).astype(np.float32)
    Xva = pipe.transform(ds.train.X.iloc[idx_va]).astype(np.float32)
    Xte = pipe.transform(ds.test.X).astype(np.float32)
    ytr, yva = ds.train.y.values[idx_tr], ds.train.y.values[idx_va]
    return pipe, numeric, Xtr, ytr, Xva, yva, Xte


def evaluate_dataset(ds, run_baselines=True, log=print):
    t0 = time.time()
    pipe, numeric, Xtr, ytr, Xva, yva, Xte = prepare(ds)
    yte = ds.test.y.values
    unseen_mask = ds.test.attack.isin(ds.unseen_attacks).values
    log(f"[{ds.name}] train={len(ytr)} val={len(yva)} test={len(yte)} features={Xtr.shape[1]} "
        f"unseen attack types in test={len(ds.unseen_attacks)} ({unseen_mask.sum()} connections)")
    out = {"dataset": ds.name, "n_train": int(len(ytr)), "n_val": int(len(yva)), "n_test": int(len(yte)),
           "n_features": int(Xtr.shape[1]), "unseen_attack_types": sorted(ds.unseen_attacks),
           "n_unseen_connections": int(unseen_mask.sum()), "baselines": {}}

    pos_weight = float((ytr == 0).sum() / max(1, (ytr == 1).sum()))
    models = baseline_models(SEED, pos_weight)
    if not run_baselines:
        models = {"XGBoost": models["XGBoost"]}
    for name, m in models.items():
        t = time.time()
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        r = classifier_metrics(yte, p)
        flagged = p >= 0.5
        r["unseen_detection"] = float(flagged[unseen_mask].mean()) if unseen_mask.any() else None
        r["by_category"] = detection_by_group(flagged, ds.test.category.values, yte == 1)
        r["train_seconds"] = round(time.time() - t, 1)
        out["baselines"][name] = r
        log(f"  {name:28s} acc={r['accuracy']:.4f} f1={r['f1']:.4f} auc={r['roc_auc']:.4f} "
            f"unseen={r['unseen_detection'] if r['unseen_detection'] is None else round(r['unseen_detection'], 4)}")
    xgbm = models["XGBoost"]

    ae = AutoencoderScorer(seed=SEED).fit(Xtr[ytr == 0], Xva[yva == 0])
    hybrid = HybridScorer(xgbm, ae)
    a_va_normal = ae.score(Xva[yva == 0])
    p_te, a_te = hybrid.components(Xte)

    results = {}
    for name, pol in [("XGBoost only", xgboost_policy()),
                      ("Autoencoder only", autoencoder_policy(a_va_normal)),
                      ("Hybrid (XGBoost + Autoencoder)", hybrid_policy(a_va_normal))]:
        dec = pol.decide(p_te, a_te)
        risk = (p_te if name == "XGBoost only" else a_te if name == "Autoencoder only" else Policy.risk(p_te, a_te))
        r = policy_metrics(yte, dec, risk)
        flagged = dec != "ALLOW"
        r["unseen_detection"] = float(flagged[unseen_mask].mean()) if unseen_mask.any() else None
        r["by_category"] = detection_by_group(flagged, ds.test.category.values, yte == 1)
        r["thresholds"] = {k: (None if v == float("inf") else v) for k, v in vars(pol).items()}
        results[name] = (r, pol)
        log(f"  policy[{name}] detect={r['detection_rate']:.4f} pass={r['pass_through']:.4f} "
            f"wrong_block={r['wrongful_block']:.4f} f1={r['f1']:.4f} auc={r['roc_auc']:.4f} "
            f"unseen={r['unseen_detection']}")
    out["zero_trust"] = {k: v[0] for k, v in results.items()}

    # global explanation: mean |SHAP| (XGBoost TreeSHAP) on up to 3000 test connections
    rng = np.random.default_rng(SEED)
    sel = rng.choice(len(Xte), size=min(3000, len(Xte)), replace=False)
    contrib = xgbm.get_booster().predict(xgb.DMatrix(Xte[sel]), pred_contribs=True)[:, :-1]
    names = list(pipe.get_feature_names_out())
    imp = pd.Series(np.abs(contrib).mean(0), index=names).sort_values(ascending=False)
    out["shap_top"] = {k.split("__", 1)[-1]: float(v) for k, v in imp.head(15).items()}
    out["seconds"] = round(time.time() - t0, 1)

    bundle = {"pipeline": pipe, "xgb": xgbm, "ae": ae, "policy": results["Hybrid (XGBoost + Autoencoder)"][1],
              "feature_names": names, "categorical": ds.categorical, "numeric": numeric, "dataset": ds.name}
    # per-connection test scores for the dashboard's policy simulator
    scores = pd.DataFrame({"p_xgb": p_te.astype(np.float32), "ae": a_te.astype(np.float32), "y": yte,
                           "category": ds.test.category.values, "attack": ds.test.attack.values,
                           "unseen": unseen_mask})
    # a small, stratified set of raw test connections the dashboard can analyze one by one
    raw = ds.test.X.copy()
    raw["attack"], raw["category"], raw["unseen_in_training"] = ds.test.attack.values, ds.test.category.values, unseen_mask
    picks = [g.sample(min(len(g), 12), random_state=SEED) for _, g in raw.groupby(["category", "unseen_in_training"])]
    samples = pd.concat(picks).sample(frac=1, random_state=SEED).reset_index(drop=True)
    return out, bundle, scores, samples


def write_markdown(res: dict, path: Path):
    L = ["# Results", "", "All numbers are produced by `run.py`; the test files are used only for these final numbers.",
         "Policies: **XGBoost only** — STEP-UP at p ≥ 0.5, BLOCK at p ≥ 0.9. **Autoencoder only** — thresholds at the",
         "90th / 97th percentile of normal validation traffic. **Hybrid** — XGBoost rules plus an autoencoder STEP-UP",
         "at the 90th percentile of normal validation traffic (the autoencoder can challenge, never block).",
         "Raw output: [`results.json`](results.json).", ""]
    for key, r in res.items():
        L += [f"## {r['dataset']}", "",
              f"Train {r['n_train']:,} · validation {r['n_val']:,} · test {r['n_test']:,} connections · "
              f"{r['n_features']} features after encoding.", ""]
        if r.get("unseen_attack_types"):
            L += [f"Test-only attack types ({len(r['unseen_attack_types'])}, {r['n_unseen_connections']:,} connections): "
                  + ", ".join(r["unseen_attack_types"]) + ".", ""]
        L += ["### Classifiers (threshold 0.5)", "",
              "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Unseen-attack detection |", "|---|---|---|---|---|---|---|"]
        for n, b in r["baselines"].items():
            u = "—" if b["unseen_detection"] is None else f"{b['unseen_detection']*100:.1f}%"
            L.append(f"| {n} | {b['accuracy']*100:.2f}% | {b['precision']:.4f} | {b['recall']:.4f} | {b['f1']:.4f} | "
                     f"{b['roc_auc']:.4f} | {u} |")
        L += ["", "### Zero Trust policy (ALLOW / STEP-UP / BLOCK)", "",
              "| Policy | Detection (STEP-UP or BLOCK) | Unseen-attack detection | Attacks passed through | "
              "Wrongful blocks | Normal users asked for MFA | F1 | ROC-AUC |", "|---|---|---|---|---|---|---|---|"]
        for n, z in r["zero_trust"].items():
            u = "—" if z["unseen_detection"] is None else f"{z['unseen_detection']*100:.1f}%"
            L.append(f"| {n} | {z['detection_rate']*100:.1f}% | {u} | {z['pass_through']*100:.1f}% | "
                     f"{z['wrongful_block']*100:.1f}% | {z['normal_challenged']*100:.1f}% | {z['f1']:.4f} | {z['roc_auc']:.4f} |")
        hz = r["zero_trust"]["Hybrid (XGBoost + Autoencoder)"]
        xz = r["zero_trust"]["XGBoost only"]
        L += ["", "Detection by attack category:", "", "| Category | n | XGBoost only | Hybrid |", "|---|---|---|---|"]
        for c, v in sorted(hz["by_category"].items()):
            L.append(f"| {c} | {v['n']:,} | {xz['by_category'][c]['detected']*100:.1f}% | {v['detected']*100:.1f}% |")
        L += ["", "Top features by mean |SHAP| (XGBoost):", "",
              ", ".join(f"`{k}`" for k in list(r["shap_top"])[:10]), ""]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nsl", required=True)
    ap.add_argument("--unsw", default=None)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    res = {}
    r, bundle, scores, samples = evaluate_dataset(load_nslkdd(a.nsl))
    res["nslkdd"] = r
    joblib.dump(bundle, "models/ztids_nslkdd.joblib", compress=3)
    scores.to_csv("models/nslkdd_test_scores.csv.gz", index=False)
    Path("samples").mkdir(exist_ok=True)
    samples.to_csv("samples/nslkdd_test_connections.csv", index=False)
    if a.unsw:
        r2, *_ = evaluate_dataset(load_unsw(a.unsw))
        res["unsw"] = r2
    (out / "results.json").write_text(json.dumps(res, indent=2))
    write_markdown(res, out / "RESULTS.md")
    print("wrote results/results.json, results/RESULTS.md, models/ztids_nslkdd.joblib")


if __name__ == "__main__":
    main()
