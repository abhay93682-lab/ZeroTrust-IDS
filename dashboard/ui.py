"""Visual identity: a light 'security operations console' — off-white canvas, deep-green sidebar,
monospace data, sharp cards, a risk gauge and a verdict stamp."""
import math

import streamlit as st

GREEN, AMBER, RED = "#059669", "#d97706", "#dc2626"
VERDICT = {"ALLOW": GREEN, "STEP-UP": AMBER, "BLOCK": RED}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600;700&display=swap');
:root{--paper:#f5f6f1; --panel:#ffffff; --ink:#0f1a14; --muted:#5b6b62; --line:#dde3da; --green:#059669; --deep:#062a1f;}
html, body, .stApp, [data-testid="stAppViewContainer"]{background:var(--paper) !important; color:var(--ink);
  font-family:'IBM Plex Sans', system-ui, sans-serif;}
[data-testid="stHeader"]{background:transparent !important;}
.block-container{padding-top:2.2rem; max-width:1180px;}
h1,h2,h3{font-family:'IBM Plex Sans'; color:var(--ink) !important; font-weight:700 !important; letter-spacing:-.015em;}
[data-testid="stSidebar"]{background:var(--deep) !important; border-right:0;}
[data-testid="stSidebar"] *{color:#d1fae5 !important;}
[data-testid="stSidebarNav"] a{border-radius:6px; font-family:'JetBrains Mono', monospace; font-size:13.5px;}
[data-testid="stSidebarNav"] a[aria-current="page"]{background:rgba(16,185,129,.18) !important; border-left:3px solid #34d399;}
.mono{font-family:'JetBrains Mono', monospace;}
.z-top{display:flex; justify-content:space-between; align-items:flex-end; border-bottom:2px solid var(--ink); padding-bottom:12px; margin-bottom:26px;}
.z-kicker{font-family:'JetBrains Mono', monospace; font-size:12px; letter-spacing:.16em; color:var(--green); text-transform:uppercase; font-weight:700;}
.z-title{font-size:30px; font-weight:700; margin-top:4px;}
.z-status{font-family:'JetBrains Mono', monospace; font-size:12.5px; color:var(--muted); text-align:right;}
.z-status b{color:var(--green);}
.z-panel{background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:20px 22px; height:100%;}
.z-panel.dark{background:var(--deep); border-color:var(--deep); color:#ecfdf5;}
.z-panel.dark .z-label{color:#6ee7b7;}
.z-panel.dark .z-small{color:#a7f3d0;}
.z-label{font-family:'JetBrains Mono', monospace; font-size:11.5px; letter-spacing:.14em; text-transform:uppercase; color:var(--muted); font-weight:600;}
.z-kpi{font-family:'JetBrains Mono', monospace; font-size:34px; font-weight:700; margin:6px 0 2px; letter-spacing:-.02em;}
.z-small{font-size:13px; color:var(--muted);}
.z-lane{display:flex; align-items:center; gap:12px; padding:12px 14px; border-radius:6px; margin:8px 0; border:1px solid var(--line); background:#fff;}
.z-lane b{font-family:'JetBrains Mono', monospace; min-width:86px;}
.z-stamp{display:inline-block; font-family:'JetBrains Mono', monospace; font-weight:700; font-size:42px; letter-spacing:.06em;
  padding:6px 22px; border:4px solid; border-radius:6px; transform:rotate(-3deg);}
.z-row{display:flex; align-items:center; gap:12px; margin:10px 0; font-size:14px;}
.z-track{flex:1; height:10px; background:#eef1ea; border-radius:2px; overflow:hidden;}
.z-num{font-family:'JetBrains Mono', monospace; width:62px; text-align:right;}
div.stButton > button{border-radius:6px; font-weight:600; border:1.5px solid var(--ink); background:#fff; color:var(--ink);}
div.stButton > button[kind="primary"]{background:var(--ink); color:#fff; border-color:var(--ink);}
div.stButton > button[kind="primary"]:hover{background:var(--green); border-color:var(--green);}
[data-testid="stMetric"]{background:#fff; border:1px solid var(--line); border-radius:6px; padding:12px 16px;}
[data-testid="stMetricValue"]{font-family:'JetBrains Mono', monospace;}
footer{visibility:hidden;}
</style>
"""

def setup(kicker: str, title: str):
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f"""<div class="z-top"><div><div class="z-kicker">{kicker}</div><div class="z-title">{title}</div></div>
        <div class="z-status">ZERO-TRUST ENGINE <b>● ONLINE</b><br>model: hybrid xgb+ae · nsl-kdd</div></div>""",
                unsafe_allow_html=True)


def panel(inner: str, dark: bool = False):
    st.markdown(f'<div class="z-panel{" dark" if dark else ""}">{inner}</div>', unsafe_allow_html=True)


def bar(label: str, value: float, color: str, bold: bool = False) -> str:
    v = max(0.0, min(1.0, float(value)))
    return (f'<div class="z-row"><div style="width:200px; font-weight:{700 if bold else 400}">{label}</div>'
            f'<div class="z-track"><div style="width:{v*100:.1f}%; height:100%; background:{color}"></div></div>'
            f'<div class="z-num">{v*100:.1f}%</div></div>')


def gauge(risk: float, step: float, block: float) -> str:
    """Semicircle gauge (SVG) with ALLOW / STEP-UP / BLOCK zones and a needle at `risk`."""
    def pt(v, r):
        a = math.pi * (1 - v)
        return 150 + r * math.cos(a), 150 - r * math.sin(a)

    def arc(v0, v1, color):
        (x0, y0), (x1, y1) = pt(v0, 120), pt(v1, 120)
        if v1 - v0 <= 1e-6:
            return ""
        # a semicircle never spans more than 180 degrees, so the large-arc flag is always 0
        return f'<path d="M{x0:.1f},{y0:.1f} A120,120 0 0 1 {x1:.1f},{y1:.1f}" stroke="{color}" stroke-width="22" fill="none"/>'

    step, block = min(step, 1), min(block, 1)
    nx, ny = pt(max(0, min(1, risk)), 100)
    return f"""<svg viewBox="0 0 300 175" width="100%" style="max-width:360px">
      {arc(0, step, GREEN)}{arc(step, block, AMBER)}{arc(block, 1, RED)}
      <line x1="150" y1="150" x2="{nx:.1f}" y2="{ny:.1f}" stroke="#0f1a14" stroke-width="5" stroke-linecap="round"/>
      <circle cx="150" cy="150" r="9" fill="#0f1a14"/>
      <text x="150" y="128" text-anchor="middle" font-family="JetBrains Mono" font-size="26" font-weight="700" fill="#0f1a14">{risk:.3f}</text>
      <text x="22" y="172" font-family="JetBrains Mono" font-size="11" fill="#5b6b62">0</text>
      <text x="270" y="172" font-family="JetBrains Mono" font-size="11" fill="#5b6b62">1</text></svg>"""
