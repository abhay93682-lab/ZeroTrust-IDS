"""Dashboard pages: Overview, Inspect Connection, Policy Lab, Evaluation, About."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .core import DECISION_STYLE, bundle, explain, policy_eval, results, samples, score, test_scores
from .ui import GREEN, RED, VERDICT, bar, gauge, panel, setup

HYB = "Hybrid (XGBoost + Autoencoder)"


def _nsl():
    return results().get("nslkdd", {})


# -------------------------------------------------------------------------------------------- Overview
def overview():
    setup("Security Operations · Overview", "AI Intrusion Detection for Zero Trust Access")
    r = _nsl()
    z = r.get("zero_trust", {}).get(HYB, {})
    x = r.get("zero_trust", {}).get("XGBoost only", {})
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.markdown("""
<p style="font-size:18px; line-height:1.6; margin-top:0">
In a Zero Trust network, <b>no connection is trusted by default</b>. Every connection is scored by two
detectors and receives an access decision before it reaches a resource.</p>""", unsafe_allow_html=True)
        lanes = [("ALLOW", GREEN, "Looks like normal traffic — access granted."),
                 ("STEP-UP", "#d97706", "Suspicious or unfamiliar — verify the user with MFA first."),
                 ("BLOCK", RED, "Matches a known attack with high confidence — denied and logged.")]
        st.markdown("".join(f'<div class="z-lane" style="border-left:6px solid {c}"><b style="color:{c}">{k}</b>'
                            f'<span>{d}</span></div>' for k, c, d in lanes), unsafe_allow_html=True)
        st.write("")
        b1, b2 = st.columns(2)
        if b1.button("Inspect a connection", type="primary", width="stretch"):
            st.switch_page(PAGES["inspect"])
        if b2.button("Open the Policy Lab", width="stretch"):
            st.switch_page(PAGES["policy"])
    with right:
        if z:
            k = [("Attack detection", f'{z["detection_rate"]*100:.1f}%', "challenged or blocked · NSL-KDD test"),
                 ("Unseen attacks", f'{z["unseen_detection"]*100:.1f}%', f'XGBoost alone: {x.get("unseen_detection", 0)*100:.1f}%'),
                 ("Wrongful blocks", f'{z["wrongful_block"]*100:.1f}%', "legitimate connections blocked"),
                 ("ROC-AUC", f'{z["roc_auc"]:.3f}', "hybrid risk score")]
            c = st.columns(2)
            for i, (t, v, d) in enumerate(k):
                with c[i % 2]:
                    panel(f'<div class="z-label">{t}</div><div class="z-kpi">{v}</div><div class="z-small">{d}</div>',
                          dark=(i == 1))
                    st.write("")
    st.write("")
    st.markdown("#### Detection pipeline")
    steps = [("01 · features", "41 traffic features → one-hot protocol/service/flag, log-scaled, standardized."),
             ("02 · xgboost", "Supervised model for known attack families: DoS, Probe, R2L, U2R."),
             ("03 · autoencoder", "Trained on normal traffic only; high reconstruction error = unfamiliar behaviour."),
             ("04 · policy + shap", "Rules map both scores to a decision; TreeSHAP lists the features behind it.")]
    for col, (t, d) in zip(st.columns(4), steps):
        with col:
            panel(f'<div class="z-label" style="color:{GREEN}">{t}</div><div class="z-small" style="margin-top:8px; color:#0f1a14">{d}</div>')


# ----------------------------------------------------------------------------------- Inspect connection
def inspect():
    setup("Security Operations · Inspect", "Inspect a Network Connection")
    s = samples()
    left, right = st.columns([1.3, 1])
    with left:
        labels = [f'#{i:03d}  {r.protocol_type}/{r.service:<10} {r.category}{"  [unseen type]" if r.unseen_in_training else ""}'
                  for i, r in s.iterrows()]
        idx = st.selectbox("Connection from the NSL-KDD test set", range(len(s)), format_func=lambda i: labels[i])
    with right:
        up = st.file_uploader("…or upload a CSV of connections (NSL-KDD columns)", type=["csv"])
    rows = s.iloc[[idx]]
    if up is not None:
        try:
            rows = pd.read_csv(up)
            if len(rows) > 1:
                sc = score(rows)
                st.markdown(f"#### {len(rows)} connections scored")
                counts = sc["decision"].value_counts()
                c = st.columns(3)
                for col, k in zip(c, ("ALLOW", "STEP-UP", "BLOCK")):
                    col.metric(k, int(counts.get(k, 0)))
                st.dataframe(pd.concat([sc.reset_index(drop=True), rows.reset_index(drop=True)], axis=1),
                             hide_index=True, width="stretch")
                return
        except Exception as e:
            st.error(f"Could not score this file: {e}"); return

    sc = score(rows).iloc[0]
    color = VERDICT[sc["decision"]]
    pol = bundle()["policy"]
    t = rows.iloc[0]
    truth = ""
    if "attack" in rows.columns:
        truth = (f'<div class="z-label" style="margin-top:18px">ground truth</div>'
                 f'<div class="mono" style="font-size:16px; margin-top:4px">{t["attack"]} · {t["category"]}'
                 f'{"  — attack type never seen in training" if bool(t.get("unseen_in_training", False)) else ""}</div>')
    st.write("")
    a, b, c = st.columns([1.1, 1, 1], gap="medium")
    with a:
        panel(f'<div class="z-label">zero trust verdict</div><div style="margin:26px 0 18px">'
              f'<span class="z-stamp" style="color:{color}; border-color:{color}">{sc["decision"]}</span></div>'
              f'<div class="z-small">{DECISION_STYLE[sc["decision"]][1]}</div>{truth}')
    with b:
        panel(f'<div class="z-label">known-attack probability · xgboost</div>{gauge(sc["p_xgb"], pol.p_step, pol.p_block)}'
              f'<div class="z-small">MFA ≥ {pol.p_step:.2f} · block ≥ {pol.p_block:.2f}</div>')
    with c:
        panel(f'<div class="z-label">anomaly score · autoencoder</div>{gauge(sc["ae"], pol.a_step, 1.0)}'
              f'<div class="z-small">MFA ≥ {pol.a_step:.3f} · cannot block on its own</div>')
    st.write("")
    e1, e2 = st.columns([1.2, 1], gap="large")
    with e1:
        st.markdown("#### Why this decision — SHAP (XGBoost)")
        e = explain(rows.iloc[[0]])
        mx = max(1e-9, e["SHAP"].abs().max())
        html = "".join(
            f'<div class="z-row"><div class="mono" style="width:230px">{n}</div>'
            f'<div class="z-track" style="display:flex; justify-content:{"flex-start" if v > 0 else "flex-end"}">'
            f'<div style="width:{abs(v)/mx*100:.0f}%; height:100%; background:{RED if v > 0 else GREEN}"></div></div>'
            f'<div class="z-num">{v:+.2f}</div></div>' for n, v in e["SHAP"].items())
        panel(html + '<div class="z-small" style="margin-top:8px"><span style="color:#dc2626">■</span> pushes towards attack · '
                     '<span style="color:#059669">■</span> pushes towards normal</div>')
    with e2:
        st.markdown("#### Connection record")
        show = rows.iloc[0].drop(labels=[c for c in ("attack", "category", "unseen_in_training") if c in rows.columns])
        st.dataframe(show.astype(str).rename("value").to_frame(), height=420, width="stretch")


# ------------------------------------------------------------------------------------------- Policy Lab
def policy():
    setup("Security Operations · Policy Lab", "Tune the Zero Trust Policy")
    st.caption("Every change is re-scored instantly on all 22,544 NSL-KDD test connections.")
    df = test_scores()
    pol = bundle()["policy"]
    c1, c2, c3 = st.columns(3)
    ps = c1.slider("XGBoost → MFA at probability ≥", 0.0, 1.0, float(pol.p_step), 0.01)
    pb = c2.slider("XGBoost → BLOCK at probability ≥", 0.0, 1.0, float(pol.p_block), 0.01)
    ae_on = c3.toggle("Autoencoder may request MFA", value=True)
    as_ = c3.slider("…when anomaly score ≥", 0.5, 1.0, float(round(pol.a_step, 3)), 0.005, disabled=not ae_on)
    if pb < ps:
        st.warning("BLOCK threshold is below the MFA threshold: everything XGBoost flags will be blocked.")
    m = policy_eval(df, ps, pb, as_ if ae_on else float("inf"))
    k = st.columns(5)
    k[0].metric("Attack detection", f'{m["detection"]*100:.1f}%')
    k[1].metric("Unseen attacks", f'{m["unseen"]*100:.1f}%')
    k[2].metric("Passed through", f'{m["pass_through"]*100:.1f}%')
    k[3].metric("Wrongful blocks", f'{m["wrongful_block"]*100:.1f}%')
    k[4].metric("F1", f'{m["f1"]:.3f}')
    st.write("")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("#### Decisions")
        d = m["decisions"]
        panel("".join(bar(x, d.get(x, 0) / len(df), VERDICT[x], True) for x in ("ALLOW", "STEP-UP", "BLOCK"))
              + f'<div class="z-small" style="margin-top:6px">{m["normal_challenged"]*100:.1f}% of legitimate connections '
                f'are asked for MFA.</div>')
    with b:
        st.markdown("#### Detection by attack family")
        panel("".join(bar(x, v, "#0f1a14") for x, v in m["by_category"].items()))
    st.caption(f"Defaults: XGBoost 0.50 / 0.90 and autoencoder MFA at {pol.a_step:.3f} (90th percentile of normal "
               "validation traffic). Switch the autoencoder off to see the XGBoost-only policy.")


# ------------------------------------------------------------------------------------------- Evaluation
def evaluation():
    setup("Security Operations · Evaluation", "Measured Results")
    res = results()
    tabs = [k for k in ("nslkdd", "unsw") if k in res]
    if not tabs:
        st.info("No results found."); return
    for tab, key in zip(st.tabs([res[k]["dataset"] for k in tabs]), tabs):
        r = res[key]
        with tab:
            st.caption(f"Train {r['n_train']:,} · validation {r['n_val']:,} · test {r['n_test']:,} connections"
                       + (f" · {r['n_unseen_connections']:,} test connections from {len(r['unseen_attack_types'])} attack "
                          f"types absent from training" if r.get("unseen_attack_types") else ""))
            st.markdown("#### Zero Trust policies")
            st.dataframe(pd.DataFrame([{
                "Policy": n, "Detection": f'{z["detection_rate"]*100:.1f}%',
                "Unseen attacks": "—" if z["unseen_detection"] is None else f'{z["unseen_detection"]*100:.1f}%',
                "Passed through": f'{z["pass_through"]*100:.1f}%', "Wrongful blocks": f'{z["wrongful_block"]*100:.1f}%',
                "MFA for normal users": f'{z["normal_challenged"]*100:.1f}%', "F1": f'{z["f1"]:.4f}',
                "ROC-AUC": f'{z["roc_auc"]:.4f}'} for n, z in r["zero_trust"].items()]), hide_index=True, width="stretch")
            st.markdown("#### Five classifiers (threshold 0.5)")
            st.dataframe(pd.DataFrame([{
                "Model": n, "Accuracy": f'{b["accuracy"]*100:.2f}%', "Precision": f'{b["precision"]:.4f}',
                "Recall": f'{b["recall"]:.4f}', "F1": f'{b["f1"]:.4f}', "ROC-AUC": f'{b["roc_auc"]:.4f}',
                "Unseen attacks": "—" if b["unseen_detection"] is None else f'{b["unseen_detection"]*100:.1f}%'}
                for n, b in r["baselines"].items()]), hide_index=True, width="stretch")
            c1, c2 = st.columns(2, gap="large")
            with c1:
                st.markdown("#### Detection by attack family")
                h, xo = r["zero_trust"][HYB]["by_category"], r["zero_trust"]["XGBoost only"]["by_category"]
                st.dataframe(pd.DataFrame([{"Family": c, "n": v["n"], "XGBoost only": f'{xo[c]["detected"]*100:.1f}%',
                                            "Hybrid": f'{v["detected"]*100:.1f}%'} for c, v in sorted(h.items())]),
                             hide_index=True, width="stretch")
            with c2:
                st.markdown("#### Most influential features (mean |SHAP|)")
                top = pd.Series(r["shap_top"]).head(10)
                panel("".join(f'<div class="z-row"><div class="mono" style="width:230px">{n}</div><div class="z-track">'
                              f'<div style="width:{v/top.max()*100:.0f}%; height:100%; background:#0f1a14"></div></div>'
                              f'<div class="z-num">{v:.2f}</div></div>' for n, v in top.items()))


# ---------------------------------------------------------------------------------------------- About
def about():
    setup("Security Operations · About", "About this Project")
    st.markdown("""
**AI-based Intrusion Detection System for Zero Trust Security** — Abhay Kumar

| Component | Choice |
|---|---|
| Datasets | NSL-KDD (primary; its test set contains 17 attack types absent from training) and UNSW-NB15 |
| Baselines | Logistic Regression, Random Forest, linear SVM, XGBoost, MLP |
| Hybrid detector | XGBoost (known attacks) + autoencoder trained on normal traffic only (unfamiliar behaviour) |
| Policy | XGBoost p ≥ 0.5 → MFA, p ≥ 0.9 → BLOCK; autoencoder above the 90th percentile of normal validation traffic → MFA |
| Explainability | XGBoost TreeSHAP contributions per connection |

All thresholds are fixed on a validation split of the training data; test sets are used only for the reported numbers.

**Code:** https://github.com/abhay93682-lab/ZeroTrust-IDS
""")
    st.warning("Research prototype trained on public benchmark datasets — not a production security control.")


PAGES = {
    "overview": st.Page(overview, title="Overview", icon=":material/shield_lock:", url_path="overview", default=True),
    "inspect": st.Page(inspect, title="Inspect Connection", icon=":material/lan:", url_path="inspect"),
    "policy": st.Page(policy, title="Policy Lab", icon=":material/tune:", url_path="policy-lab"),
    "evaluation": st.Page(evaluation, title="Evaluation", icon=":material/query_stats:", url_path="evaluation"),
    "about": st.Page(about, title="About", icon=":material/info:", url_path="about"),
}
