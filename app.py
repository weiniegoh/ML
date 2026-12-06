import random
from html import escape
from pathlib import Path
from zipfile import BadZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from matplotlib.text import Text
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from campus_environment import make_env
from campus_player import (
    build_compare_player_html,
    build_player_html,
    build_world,
    compare_player_height,
    reward_rows,
)


MODEL_FILES = {
    "Q-Learning": "q_table_battery.npz",
    "SARSA": "sarsa_table.npy",
    "A2C": "a2c_table.npy",
    "REINFORCE": "reinforce_table.npy",
}
RANDOM_BASELINE = "Random baseline"
ALL_MODELS = [*MODEL_FILES, RANDOM_BASELINE]
BASE_DIR = Path(__file__).resolve().parent
PLAYER_HEIGHT = 780

st.set_page_config(page_title="TAR UMT Campus Delivery", page_icon="🤖", layout="wide")

st.markdown("""
<style>
:root {
    color-scheme: light;
    --ink:#142c3c; --muted:#536b78; --teal:#08786d; --teal-dark:#075c54;
    --paper:#fff; --wash:#f3f7f7; --line:#dce8e8; --font:Inter,system-ui,sans-serif;
}
html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"],
[data-testid="stMain"], [data-testid="stBottom"] {background:var(--wash);color:var(--ink);}
[data-testid="stAppViewContainer"] {font-family:var(--font);}
[data-testid="stMainBlockContainer"], .block-container {
    max-width:1260px;padding:4.15rem 2rem 3rem;
}
[data-testid="stDecoration"] {display:none;}
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
[data-testid="stWidgetLabel"] p {color:var(--ink);letter-spacing:-.025em;}
[data-testid="stCaptionContainer"] p {color:var(--muted);}

/* Tactile 3D card containers */
[data-testid="stVerticalBlockBorderWrapper"],
.st-key-order_form, .st-key-route_card, .st-key-tracking_map, .st-key-tracking_status,
.st-key-summary_route, .st-key-summary_log,
.st-key-compare_table, .st-key-compare_charts, .st-key-compare_logs {
    background:linear-gradient(180deg, #ffffff 0%, #f8fbfb 100%)!important;
    border:1px solid #cfe0de!important;
    border-bottom:4px solid #b8d1ce!important;
    border-radius:18px!important;
    box-shadow:inset 0 1px 0 #ffffff, 0 10px 24px rgba(20, 44, 60, 0.09)!important;
}

[data-baseweb="select"] > div, [data-baseweb="select"] input {
    background:#fff!important;color:var(--ink)!important;border-color:#cfe0de;
    border-radius:10px!important;
    box-shadow:inset 0 1px 2px rgba(20, 44, 60, 0.05);
}
[data-baseweb="popover"], [role="listbox"], [role="option"] {
    background:#fff!important;color:var(--ink)!important;
}
[data-baseweb="popover"] * {color:var(--ink)!important;}

/* Tactile 3D primary & secondary buttons */
.stApp [data-testid="stBaseButton-primary"] {
    background:linear-gradient(180deg, #0b8a7d 0%, #076c62 100%);
    border:1px solid #076c62; border-bottom:3px solid #044a43;
    color:#fff; border-radius:11px; font-weight:700;
    box-shadow:inset 0 1px 0 rgba(255,255,255,0.24), 0 4px 10px rgba(7, 92, 84, 0.22);
    transition:transform .08s ease, box-shadow .12s ease;
}
.stApp [data-testid="stBaseButton-primary"]:hover {
    background:linear-gradient(180deg, #0d998b 0%, #07756a 100%);
    border-color:#076c62; border-bottom-color:#044a43; color:#fff;
    transform:translateY(-1px);
    box-shadow:inset 0 1px 0 rgba(255,255,255,0.28), 0 6px 14px rgba(7, 92, 84, 0.28);
}
.stApp [data-testid="stBaseButton-primary"]:active {
    transform:translateY(1.5px); border-bottom-width:1px;
}
.stApp [data-testid="stBaseButton-primary"]:disabled {
    background:#dbe6e6; border-color:#cbd9d9; border-bottom:3px solid #bccdcd;
    color:#536b78; opacity:1; box-shadow:none; transform:none;
}
.stApp [data-testid="stBaseButton-secondary"],
.stApp [data-testid="stBaseButton-secondaryFormSubmit"] {
    background:linear-gradient(180deg, #ffffff 0%, #f1f7f7 100%);
    color:var(--ink); border:1px solid #cfe0de; border-bottom:3px solid #bad0ce;
    border-radius:11px; font-weight:650;
    box-shadow:inset 0 1px 0 #ffffff, 0 3px 8px rgba(20, 44, 60, 0.06);
    transition:transform .08s ease, box-shadow .12s ease;
}
.stApp [data-testid="stBaseButton-secondary"]:hover,
.stApp [data-testid="stBaseButton-secondaryFormSubmit"]:hover {
    transform:translateY(-1px); border-color:#9bc4be;
    box-shadow:inset 0 1px 0 #ffffff, 0 5px 12px rgba(20, 44, 60, 0.10);
}
.stApp [data-testid="stBaseButton-secondary"]:active {
    transform:translateY(1.5px); border-bottom-width:1px;
}
.stApp button:focus-visible {outline:3px solid #54b8ad;outline-offset:3px;}

.st-key-campus_nav_order button,.st-key-campus_nav_tracking button,
.st-key-campus_nav_summary button {
    min-height:2.7rem;font-weight:650;
}
.st-key-campus_nav_order [data-testid="stBaseButton-primary"],
.st-key-campus_nav_tracking [data-testid="stBaseButton-primary"],
.st-key-campus_nav_summary [data-testid="stBaseButton-primary"] {
    background:linear-gradient(180deg, #e5f6f3 0%, #d2ede8 100%);
    color:#075c54; border:1px solid #85c8bc; border-bottom:3px solid #5eb0a2;
    box-shadow:inset 0 1px 0 #ffffff, 0 4px 10px rgba(8, 120, 109, 0.14);
}
.st-key-campus_nav_order button:disabled,
.st-key-campus_nav_tracking button:disabled,
.st-key-campus_nav_summary button:disabled {
    background:#f3f7f7; color:#687c86; border-color:#dce8e8; border-bottom:2px solid #d0dfdf;
    box-shadow:none; transform:none;
}

.st-key-player_finished, .st-key-compare_finished {
    position:absolute!important;left:-9999px;top:0;width:1px;height:1px;overflow:hidden;opacity:0;
}
.app-brand {display:flex;align-items:center;gap:.72rem;padding:.1rem 0 .2rem;}
.brand-mark {
    display:grid;place-content:center;width:37px;height:37px;flex:none;border-radius:11px;
    background:linear-gradient(180deg, #0e8d7f 0%, #08685e 100%);
    border-bottom:3px solid #04463f;
    box-shadow:inset 0 1px 0 rgba(255,255,255,.25), 0 4px 10px rgba(8, 104, 94, .24);
    color:#fff;font-size:1.15rem;font-weight:800;
}
.brand-main {color:#162e3e;font-weight:770;line-height:1.15;font-size:1.04rem;}
.brand-campus {color:#536b78;font-size:.75rem;}
.hero {
    position:relative;overflow:hidden;isolation:isolate;margin:.5rem 0 .95rem;
    padding:clamp(1.3rem,2.7vw,2.05rem);
    border-radius:20px;background:linear-gradient(112deg,#0f2b38 0%,#104d4c 65%,#13635f 100%);
    border:1px solid rgba(156,229,215,.22);
    border-bottom:4px solid #082029;
    box-shadow:inset 0 1px 0 rgba(255,255,255,.18), 0 12px 28px rgba(14, 42, 52, .18);
    color:#fff;
    display:flex;align-items:center;justify-content:space-between;gap:1.5rem;flex-wrap:wrap;
    transition:transform .32s cubic-bezier(.22,1,.36,1), box-shadow .32s ease, border-color .32s ease;
}
.hero:hover {
    transform:translateY(-3px);
    border-color:rgba(156,229,215,.5);
    box-shadow:inset 0 1px 0 rgba(255,255,255,.28), 0 18px 36px rgba(11, 56, 58, .28);
}
.hero::before,.hero::after {
    content:"";position:absolute;z-index:-1;border:1.5px solid rgba(156,229,215,.26);border-radius:50%;
    pointer-events:none;
    transition:transform .65s cubic-bezier(.22,1,.36,1), border-color .45s ease;
}
.hero::before {width:23rem;height:23rem;right:-6rem;top:-12rem;}
.hero::after {width:31rem;height:31rem;right:-8.5rem;top:-14.5rem;}
.hero:hover::before {
    transform:scale(1.1) translate(-10px, 6px);
    border-color:rgba(156,229,215,.55);
}
.hero:hover::after {
    transform:scale(1.06) translate(-6px, 4px);
    border-color:rgba(156,229,215,.38);
}
.hero-copy {flex:1;min-width:260px;}
.hero h1 {
    margin:.35rem 0 .35rem;padding:0;color:#fff!important;
    font-weight:760;font-size:clamp(1.8rem,3.8vw,2.8rem);line-height:1.1;letter-spacing:-.04em;
}
.hero p {margin:0;color:#d5ebe8;max-width:48ch;font-size:.96rem;line-height:1.5;}
.hero-tag {
    display:inline-block;padding:.24rem .68rem;border-radius:999px;
    background:rgba(255,255,255,.08);border:1px solid rgba(145,212,197,.45);
    color:#e6f7f3;font-size:.73rem;font-weight:650;letter-spacing:.02em;
}
.hero-glass {
    display:flex;align-items:center;gap:.85rem;
    padding:.75rem 1rem;border-radius:15px;
    background:rgba(255,255,255,.08);backdrop-filter:blur(8px);
    border:1px solid rgba(156,229,215,.28);
    box-shadow:inset 0 1px 0 rgba(255,255,255,.16), 0 8px 20px rgba(6,22,28,.22);
    transition:transform .35s cubic-bezier(.22,1,.36,1), background .3s ease;
}
.hero:hover .hero-glass {
    transform:translateY(-2px) scale(1.02);
    background:rgba(255,255,255,.13);
}
.hero-pulse {
    width:10px;height:10px;border-radius:50%;background:#2dd4bf;flex:none;
    box-shadow:0 0 0 0 rgba(45,212,191,.7);
    animation:pulseDot 2.2s infinite;
}
@keyframes pulseDot {
    0% {box-shadow:0 0 0 0 rgba(45,212,191,.65);}
    70% {box-shadow:0 0 0 9px rgba(45,212,191,0);}
    100% {box-shadow:0 0 0 0 rgba(45,212,191,0);}
}
.hero-glass-title {font-size:.72rem;color:#9ce5d7;font-weight:700;text-transform:uppercase;letter-spacing:.06em;}
.hero-glass-val {font-size:.9rem;color:#ffffff;font-weight:700;margin-top:.1rem;}
.section-heading {display:flex;align-items:baseline;justify-content:space-between;gap:.6rem;}
.section-heading h2 {
    margin:0;padding:0;color:var(--ink);font-size:1.14rem;letter-spacing:-.025em;font-weight:730;
}
.section-heading .aside {color:var(--muted);font-size:.78rem;}
.route-line {
    display:flex;align-items:center;gap:.85rem;flex-wrap:wrap;
    background:linear-gradient(180deg, #f5faf9 0%, #e9f3f2 100%);
    border:1px solid #d5e6e4; border-bottom:3px solid #bfd7d4;
    box-shadow:inset 0 1px 0 #ffffff, 0 4px 10px rgba(20, 44, 60, 0.05);
    border-radius:13px;padding:.75rem .9rem;margin:.2rem 0 .55rem;
}
.route-label {display:block;color:var(--muted);font-size:.7rem;line-height:1.3;}
.route-value {display:block;color:var(--ink);font-size:.91rem;font-weight:700;line-height:1.38;}
.route-extra {margin-left:auto;color:#536b78;font-size:.82rem;font-weight:600;}
.route-end {display:flex;align-items:center;gap:.52rem;}
.route-pin {width:9px;height:9px;border-radius:50%;background:#b46627;flex:none;}
.route-pin.drop {background:#08786d;}
.route-arrow {color:#65828b;font-size:1rem;}
.battery-card {
    background:linear-gradient(180deg, #f6fbfa 0%, #e9f4f2 100%);
    border:1px solid #cfe3df; border-bottom:3px solid #b5d2cd;
    border-radius:14px; padding:.9rem 1rem; color:var(--ink);
    box-shadow:inset 0 1px 0 #ffffff, 0 6px 14px rgba(20, 44, 60, 0.07);
}
.battery-heading {display:flex;align-items:center;justify-content:space-between;gap:.55rem;}
.battery-heading span {font-size:.86rem;font-weight:720;}
.battery-status {
    padding:.18rem .48rem;border-radius:999px;background:#dfefec;font-size:.72rem;font-weight:700;
}
.battery-status.low {background:#f8ebd7;color:#815411;}
.battery-status.critical {background:#fae2dd;color:#9a352a;}
.battery-reading {display:flex;align-items:baseline;justify-content:space-between;margin-top:.4rem;}
.battery-reading strong {font-size:1.56rem;letter-spacing:-.04em;line-height:1.2;}
.battery-reading small {color:var(--muted);font-size:.8rem;}
.battery-track {
    height:8px;background:#d9e8e5;border-radius:999px;overflow:hidden;margin-top:.6rem;
    box-shadow:inset 0 1px 3px rgba(15, 40, 48, 0.16);
}
.battery-fill {height:100%;border-radius:inherit;}
.result-panel {
    padding:1.05rem 1.2rem;border:1px solid #c6e2db;border-left:5px solid #08786d;
    border-bottom:3px solid #aed2c9;
    border-radius:14px;background:linear-gradient(180deg, #eefaf6 0%, #e1f4ee 100%);
    box-shadow:inset 0 1px 0 #ffffff, 0 6px 14px rgba(8, 120, 109, 0.09);
    color:#174b3d;margin:.4rem 0 .8rem;
}
.result-panel.warn {
    border-color:#efd8b3;border-left-color:#a6382c;border-bottom-color:#dfc092;
    background:linear-gradient(180deg, #fef6ec 0%, #fbeddd 100%);color:#733e22;
}
.result-panel strong {display:block;font-size:1.18rem;line-height:1.3;letter-spacing:-.025em;}
.result-panel span {display:block;margin-top:.2rem;font-size:.86rem;line-height:1.4;}
[data-testid="stMetric"] {
    background:linear-gradient(180deg, #ffffff 0%, #f3f9f9 100%);
    border:1px solid #cfe0de; border-bottom:3px solid #bad0ce;
    border-radius:13px; padding:.78rem .9rem;
    box-shadow:inset 0 1px 0 #ffffff, 0 6px 14px rgba(20, 44, 60, 0.07);
}
[data-testid="stMetricLabel"] p, [data-testid="stMetricValue"] {color:var(--ink)!important;}
[data-testid="stMetricValue"] {font-weight:720;letter-spacing:-.03em;}
[data-testid="stImage"] img {border-radius:12px;}
@media (max-width:640px) {
    [data-testid="stMainBlockContainer"], .block-container {padding:4.1rem .9rem 2rem;}
    .hero {margin-top:.25rem;}
    .hero p {font-size:.85rem;}
    .route-line {gap:.55rem;}
    [data-testid="stHorizontalBlock"]:has(
        > [data-testid="stColumn"] :is(.st-key-order_form, .st-key-tracking_map, .st-key-summary_route)
    ) {flex-direction:column;}
    [data-testid="stHorizontalBlock"]:has(
        > [data-testid="stColumn"] :is(.st-key-order_form, .st-key-tracking_map, .st-key-summary_route)
    ) > [data-testid="stColumn"] {width:100%!important;flex:1 1 auto!important;}
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-campus_nav_order) {
        display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.4rem;
    }
    [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-campus_nav_order)
    > [data-testid="stColumn"] {width:100%!important;min-width:0!important;}
    .st-key-campus_nav_order button,.st-key-campus_nav_tracking button,
    .st-key-campus_nav_summary button {font-size:.75rem;padding:.25rem .34rem;}
}
@keyframes fadeSlideIn {
    from { opacity: 0; transform: translateY(6px); }
    to   { opacity: 1; transform: translateY(0); }
}
[data-testid="stMainBlockContainer"] {
    animation: fadeSlideIn .35s ease-out;
}


.brand-mark {
    transition: transform .25s cubic-bezier(.22,1,.36,1), box-shadow .25s ease;
}
.app-brand:hover .brand-mark {
    transform: rotate(-8deg) scale(1.08);
    box-shadow: inset 0 1px 0 rgba(255,255,255,.35), 0 6px 14px rgba(8, 104, 94, .34);
}

.st-key-order_form, .st-key-route_card, .st-key-summary_route, .st-key-summary_log,
.st-key-compare_table, .st-key-compare_charts, .st-key-compare_logs,
.route-line, .battery-card, [data-testid="stMetric"] {
    transition: transform .24s cubic-bezier(.22,1,.36,1), box-shadow .24s ease, border-color .24s ease;
}
.st-key-order_form:hover, .st-key-route_card:hover, .st-key-summary_route:hover,
.st-key-summary_log:hover, .st-key-compare_table:hover, .st-key-compare_charts:hover,
.st-key-compare_logs:hover, [data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    border-color: #a9ceca!important;
    box-shadow: inset 0 1px 0 #ffffff, 0 14px 28px rgba(20, 44, 60, 0.12)!important;
}

.battery-fill {
    position: relative;
    overflow: hidden;
}
.battery-fill::after {
    content: "";
    position: absolute;
    inset: 0;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,.32), transparent);
    animation: batShimmer 2.4s infinite;
}
@keyframes batShimmer {
    0%   { transform: translateX(-100%); }
    100% { transform: translateX(100%); }
}
</style>
""", unsafe_allow_html=True)


def apply_tracking_page_theme(weather, time_of_day):
    """Apply Day / Evening / Night & Rain atmosphere ONLY to the Live Tracking page."""
    if time_of_day == "Night":
        st.markdown("""
        <style>
        html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"],
        [data-testid="stMain"], [data-testid="stBottom"] {
            background:#09131f!important; color:#e6f1f8!important;
        }
        .brand-main {color:#eef7ff!important;}
        .brand-campus, [data-testid="stCaptionContainer"] p {color:#9bb6ca!important;}
        .hero {
            background:linear-gradient(115deg, #091830 0%, #173459 100%)!important;
            border-bottom:4px solid #040b16!important;
        }
        .route-line {
            background:linear-gradient(180deg, #13263a 0%, #0d1c2c 100%)!important;
            border-color:#23415c!important; border-bottom-color:#07111c!important;
            box-shadow:inset 0 1px 0 rgba(200,230,255,.10), 0 6px 16px rgba(0,0,0,.35)!important;
        }
        .route-value {color:#eef7ff!important;}
        .route-label, .route-extra, .route-arrow {color:#9bb6ca!important;}
        .stApp [data-testid="stBaseButton-secondary"] {
            background:linear-gradient(180deg, #162b40 0%, #0f1f30 100%)!important;
            color:#e6f1f8!important; border-color:#264561!important; border-bottom-color:#08121d!important;
            box-shadow:inset 0 1px 0 rgba(200,230,255,.10), 0 4px 10px rgba(0,0,0,.35)!important;
        }
        .st-key-campus_nav_tracking [data-testid="stBaseButton-primary"] {
            background:linear-gradient(180deg, #15595d 0%, #0f4145 100%)!important;
            color:#aef4ea!important; border-color:#2fa69e!important; border-bottom-color:#08282b!important;
            box-shadow:inset 0 1px 0 rgba(200,255,248,.16), 0 4px 12px rgba(0,0,0,.35)!important;
        }
        .result-panel {
            background:linear-gradient(180deg, #113038 0%, #0c232b 100%)!important;
            border-color:#225c63!important; border-left-color:#2dd4bf!important; border-bottom-color:#07171c!important;
            color:#dff9f4!important; box-shadow:0 8px 18px rgba(0,0,0,.38)!important;
        }
        .result-panel.warn {
            background:linear-gradient(180deg, #351d1a 0%, #261412 100%)!important;
            border-color:#69342d!important; border-left-color:#f87171!important; border-bottom-color:#180b0a!important;
            color:#fee2e2!important;
        }
        /* Keep modal popup clean white & crisp */
        [data-testid="stDialog"] [role="dialog"] {background:#ffffff!important; color:#142c3c!important;}
        [data-testid="stDialog"] [role="dialog"] p,
        [data-testid="stDialog"] [role="dialog"] h1,
        [data-testid="stDialog"] [role="dialog"] h2,
        [data-testid="stDialog"] [role="dialog"] h3 {color:#142c3c!important;}
        [data-testid="stDialog"] [data-testid="stBaseButton-secondary"] {
            background:linear-gradient(180deg, #ffffff 0%, #f1f7f7 100%)!important;
            color:#142c3c!important; border-color:#cfe0de!important; border-bottom-color:#bad0ce!important;
            box-shadow:inset 0 1px 0 #ffffff, 0 3px 8px rgba(20, 44, 60, 0.06)!important;
        }
        </style>
        """, unsafe_allow_html=True)
    elif time_of_day == "Evening":
        st.markdown("""
        <style>
        html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"],
        [data-testid="stMain"], [data-testid="stBottom"] {
            background:#faf0e4!important;
        }
        .hero {
            background:linear-gradient(110deg, #4b1e14 5%, #b55422 100%)!important;
            border-bottom:4px solid #30120b!important;
        }
        .route-line {
            background:linear-gradient(180deg, #fff8f0 0%, #f6e4cf 100%)!important;
            border-color:#e4c39d!important; border-bottom-color:#cfa577!important;
        }
        </style>
        """, unsafe_allow_html=True)
    elif weather == "Rainy":
        st.markdown("""
        <style>
        html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"],
        [data-testid="stMain"], [data-testid="stBottom"] {
            background:#e8f1f5!important;
        }
        .hero {
            background:linear-gradient(110deg, #163042 5%, #2a5f75 100%)!important;
            border-bottom:4px solid #0d1f2b!important;
        }
        .route-line {
            background:linear-gradient(180deg, #f3f9fc 0%, #e3eff5 100%)!important;
            border-color:#c6dbe6!important; border-bottom-color:#acc6d4!important;
        }
        </style>
        """, unsafe_allow_html=True)


def model_available(model):
    return model == RANDOM_BASELINE or (BASE_DIR / MODEL_FILES[model]).is_file()


def init_compare_selection():
    for m in ALL_MODELS:
        key = f"cmp_chk_{m}"
        avail = model_available(m)
        if key not in st.session_state:
            st.session_state[key] = avail
        elif not avail:
            st.session_state[key] = False


def select_all_models():
    for m in ALL_MODELS:
        st.session_state[f"cmp_chk_{m}"] = model_available(m)


def clear_all_models():
    for m in ALL_MODELS:
        st.session_state[f"cmp_chk_{m}"] = False


def hero(title, description, tag=None):
    badge = f'<span class="hero-tag">{escape(tag)}</span>' if tag else '<span class="hero-tag">RL Autonomous Navigation</span>'
    st.markdown(
        f'<div class="hero">'
        f'<div class="hero-copy">{badge}<h1>{escape(title)}</h1><p>{escape(description)}</p></div>'
        f'<div class="hero-glass"><span class="hero-pulse"></span>'
        f'<div><div class="hero-glass-title">TAR UMT Campus Grid</div>'
        f'<div class="hero-glass-val">36 Nodes · 25-Unit Battery</div></div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

def section_heading(container, title, aside=""):
    detail = f'<span class="aside">{escape(aside)}</span>' if aside else ""
    container.markdown(
        f'<div class="section-heading"><h2>{escape(title)}</h2>{detail}</div>',
        unsafe_allow_html=True,
    )


def route_strip(container, pickup, destination, extra=""):
    extra_html = f'<div class="route-extra">{escape(extra)}</div>' if extra else ""
    container.markdown(
        f"""
        <div class="route-line">
            <div class="route-end"><span class="route-pin" aria-hidden="true"></span>
                <div><span class="route-label">Pickup</span>
                    <strong class="route-value">{escape(pickup)}</strong></div>
            </div>
            <div class="route-arrow" aria-hidden="true">→</div>
            <div class="route-end"><span class="route-pin drop" aria-hidden="true"></span>
                <div><span class="route-label">Destination</span>
                    <strong class="route-value">{escape(destination)}</strong></div>
            </div>
            {extra_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_battery(container, remaining, capacity, heading="Robot battery"):
    percent = 100 * remaining / capacity
    if not remaining:
        status, tone, color = "Depleted", "critical", "#b42318"
    elif percent <= 20:
        status, tone, color = "Critical", "critical", "#b42318"
    elif percent <= 40:
        status, tone, color = "Low charge", "low", "#ad6a20"
    else:
        status, tone, color = ("Fully charged" if remaining == capacity else "Available"), "", "#08786d"

    container.markdown(
        f"""
        <div class="battery-card">
            <div class="battery-heading"><span>{escape(heading)}</span>
                <span class="battery-status {tone}">{status}</span>
            </div>
            <div class="battery-reading">
                <strong>{remaining} / {capacity} units</strong><small>{percent:.0f}%</small>
            </div>
            <div class="battery-track" role="progressbar" aria-label="{escape(heading)}"
                 aria-valuemin="0" aria-valuemax="{capacity}" aria-valuenow="{remaining}">
                <div class="battery-fill" style="width:{percent:.2f}%;background:{color}"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def load_table(path, modified_ns):
    """Cache a model until its file is replaced."""
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        with loaded:
            return loaded["table"]
    return loaded


def model_table(model, env):
    if model == RANDOM_BASELINE:
        return None

    path = BASE_DIR / MODEL_FILES[model]
    try:
        table = load_table(str(path), path.stat().st_mtime_ns)
    except FileNotFoundError:
        raise ValueError(f"Place {path.name} next to app.py, or select Random baseline.") from None
    except (OSError, ValueError, KeyError, EOFError, BadZipFile) as exc:
        raise ValueError(f"Could not load {path.name}: {exc}") from exc

    shape = tuple(int(space.n) for space in env.observation_space.spaces) + (
        int(env.action_space.n),
    )
    if table.shape != shape or table.dtype.kind not in "fiu":
        raise ValueError(
            f"{path.name} must contain a numeric table of shape {shape}. "
            f"Found {table.shape} ({table.dtype}). Use a model trained with this battery environment."
        )
    return table


def choose_action(env, state, table, rng):
    valid = env.valid_actions(state[0])
    if table is None:
        return rng.choice(valid)
    values = table[state][valid]
    best = np.flatnonzero(values == values.max())
    if best.size == 0:
        raise ValueError("The policy contains invalid scores for this state.")
    return valid[int(rng.choice(best.tolist()))]


def round_box(x, y, width, height, radius, color, border, line_width=1.2):
    return FancyBboxPatch(
        (x, y), width, height, boxstyle=f"round,pad=0,rounding_size={radius}",
        fc=color, ec=border, lw=line_width,
    )


def robot_icon():
    icon = DrawingArea(30, 38, 0, 0)
    for x in (9, 21):
        icon.add_artist(Circle((x, 4), 3.6, fc="#334155", ec="white", lw=0.8))
    icon.add_artist(round_box(6, 6, 18, 11, 2.5, "#0e7490", "#164e63"))
    icon.add_artist(Rectangle((8, 9), 14, 3, fc="#67e8f9", ec="none"))
    icon.add_artist(Rectangle((14, 29), 2, 5, fc="#164e63", ec="none"))
    icon.add_artist(Circle((15, 35), 2.4, fc="#f97316", ec="#9a3412", lw=0.8))
    icon.add_artist(round_box(4, 17, 22, 12, 3.5, "#06b6d4", "#164e63", 1.5))
    for x in (11, 19):
        icon.add_artist(Circle((x, 23), 3, fc="white", ec="#164e63", lw=0.8))
        icon.add_artist(Circle((x, 23), 1.3, fc="#0f172a", ec="none"))
    return icon


def pedestrian_icon():
    icon = DrawingArea(22, 33, 0, 0)
    for x in (6, 12):
        icon.add_artist(Rectangle((x, 1), 4, 10, fc="#a16207", ec="#713f12", lw=0.8))
    icon.add_artist(round_box(3.5, 9, 15, 13, 5, "#facc15", "#854d0e", 1.3))
    icon.add_artist(Circle((11, 27.5), 5, fc="#fde68a", ec="#854d0e", lw=1.3))
    return icon


def car_icon():
    icon = DrawingArea(38, 23, 0, 0)
    icon.add_artist(Polygon([(10, 13), (13, 21), (27, 21), (30, 13)],
                            fc="#ef4444", ec="#7f1d1d", lw=1.3))
    icon.add_artist(Polygon([(13, 14), (15, 19.5), (26, 19.5), (28, 14)],
                            fc="#bae6fd", ec="none"))
    icon.add_artist(Rectangle((20, 14), 1, 5.5, fc="#b91c1c", ec="none"))
    icon.add_artist(round_box(2, 6, 34, 8, 3, "#ef4444", "#7f1d1d", 1.3))
    icon.add_artist(Circle((33.5, 10), 1.5, fc="#fef08a", ec="none"))
    for x in (11, 27):
        icon.add_artist(Circle((x, 6), 4.2, fc="#1f2937", ec="white", lw=0.8))
        icon.add_artist(Circle((x, 6), 1.6, fc="#9ca3af", ec="none"))
    return icon


def waypoint_icon(name, pickup):
    name = name.lower()
    if name.startswith("roof top"):
        return None

    icon = DrawingArea(30, 26, 0, 0)
    if pickup:
        icon.add_artist(Rectangle((5, 5), 20, 10, fc="#d97706", ec="#92400e", lw=0.8))
        icon.add_artist(Polygon([(3, 15), (27, 15), (24, 23), (6, 23)],
                                fc="#fb923c", ec="#9a3412", lw=0.8))
        for x in (8, 14, 20):
            icon.add_artist(Rectangle((x, 15), 3, 7, fc="#fff7ed", ec="none"))
    elif "swimming pool" in name:
        icon.add_artist(round_box(3, 5, 24, 17, 3, "#38bdf8", "#0369a1"))
        for y in (10, 15):
            icon.add_artist(Line2D([7, 12, 17, 22], [y, y + 2, y, y + 2], color="white", lw=1))
    elif "car park" in name or "carpark" in name:
        icon.add_artist(round_box(5, 4, 20, 21, 2, "#2563eb", "#1e40af"))
        icon.add_artist(Text(15, 14, "P", ha="center", va="center",
                             fontsize=15, fontweight="bold", color="white"))
    elif "bus stop" in name:
        icon.add_artist(Rectangle((14, 3), 2, 15, fc="#475569", ec="none"))
        icon.add_artist(round_box(4, 16, 22, 9, 1, "#0f766e", "#134e4a"))
        icon.add_artist(Text(15, 20, "BUS", ha="center", va="center",
                             fontsize=6, fontweight="bold", color="white"))
    elif "basketball" in name:
        icon.add_artist(Rectangle((3, 5), 24, 17, fc="#e9a15b", ec="#92400e", lw=1))
        icon.add_artist(Line2D([15, 15], [5, 22], color="white", lw=0.8))
        icon.add_artist(Circle((15, 13.5), 3.5, fc="none", ec="white", lw=0.8))
    elif "library" in name:
        for x, color in ((5, "#2563eb"), (13, "#16a34a"), (21, "#f59e0b")):
            icon.add_artist(Rectangle((x, 5), 5, 18, fc=color, ec="#334155", lw=0.8))
    else:
        icon.add_artist(Rectangle((5, 5), 20, 15, fc="#c4b49a", ec="#78664d", lw=0.9))
        icon.add_artist(Polygon([(3, 20), (15, 25), (27, 20)], fc="#8b7355", ec="#78664d"))
        for x in (9, 18):
            icon.add_artist(Rectangle((x, 9), 5, 7, fc="#e0f2fe", ec="#64748b", lw=0.6))
    return icon


def place_icon(ax, icon, xy, offset, order):
    marker = AnnotationBbox(
        icon, xy, xybox=offset, xycoords="data", boxcoords="offset points",
        frameon=False, pad=0, zorder=order,
    )
    ax.add_artist(marker)


def draw_map(env, start, target, path, robot_xy, pedestrians=(), cars=()):
    """Static 2D map for the Order preview (always stays clean standard daytime green)."""
    fig, ax = plt.subplots(figsize=(12.4, 7.6), facecolor="#f0f7f6")
    ground = "#dcead1"
    ax.set_facecolor(ground)
    coords = env.node_coords

    for x, y, width, height in (
        (5, 88, 13, 7), (39, 82, 10, 5), (47, 49, 8, 6),
        (70, 12, 12, 6), (4, 5, 9, 5), (88, 72, 9, 5),
    ):
        ax.add_patch(round_box(x, y, width, height, 1.5, "#c6dcb5", "none"))
    for x, y in (
        (4, 83), (20, 65), (25, 57), (47, 75), (58, 83), (88, 88), (96, 78),
        (5, 40), (16, 15), (35, 10), (68, 10), (76, 18), (94, 17), (96, 56),
    ):
        ax.add_patch(Circle((x, y), 1.15, fc="#5d9a54", ec="#3b7134", lw=0.6, zorder=0.9))

    for node, neighbors in env.graph.items():
        for neighbor in neighbors:
            if node >= neighbor:
                continue
            uncovered = frozenset((node, neighbor)) in env.uncovered_paths
            ax.plot(
                *zip(coords[node], coords[neighbor]),
                color="#ad7411" if uncovered else "#64748b",
                linestyle="--" if uncovered else "-", linewidth=1.9, zorder=1,
            )

    trail = [coords[node] for node in path]
    if robot_xy != trail[-1]:
        trail.append(robot_xy)
    if len(trail) > 1:
        ax.plot(*zip(*trail), color="#0891b2", linewidth=4.5, zorder=2)

    ax.scatter(*zip(*coords.values()), s=9, c="#50666e", zorder=3)
    for node, color in ((start, "#c35b17"), (target, "#087e73")):
        ax.scatter(*coords[node], c=color, s=110, edgecolors="white", linewidths=1.2, zorder=4)

    label_outline = [patheffects.withStroke(linewidth=2.6, foreground=ground)]
    offsets = {0: (-10, -18), 1: (0, 14), 2: (-5, 15), 3: (0, -17), 4: (3, 16),
               5: (6, 15), 17: (10, -14), 18: (-2, -15), 19: (9, -12), 26: (-3, 15),
               31: (9, 14), 33: (-12, 17)}
    for node, xy in coords.items():
        name = env.node_names[node]
        icon = waypoint_icon(name, node in env.start_locations)
        if icon is None:
            continue
        dx, dy = offsets.get(node, (4, 15))
        place_icon(ax, icon, xy, (dx, dy), 5)
        if "bus stop" in name.lower():
            continue
        align = "right" if xy[0] > 76 else "left"
        horizontal = dx - 15 if align == "right" else dx + 15
        label = ax.annotate(
            name, xy, xytext=(horizontal, dy), textcoords="offset points",
            ha=align, va="center", fontsize=7,
            fontweight="bold" if node in (start, target) else "normal",
            color="#143c42", zorder=6,
        )
        label.set_path_effects(label_outline)

    for positions, icon_factory, tag, offset in (
        (pedestrians, pedestrian_icon, "P", -17), (cars, car_icon, "C", 16),
    ):
        for index, xy in enumerate(positions, start=1):
            dx = offset + 9 * (index - 1)
            place_icon(ax, icon_factory(), xy, (dx, -8), 7)
            ax.annotate(
                f"{tag}{index}", xy, xytext=(dx, -26), textcoords="offset points",
                ha="center", va="center", color="#334155", fontsize=7,
                fontweight="bold", zorder=8, bbox={"fc": "white", "ec": "none", "alpha": .85},
            )

    legend = [
        Line2D([], [], color="#0891b2", lw=3, label="Travelled route"),
        Line2D([], [], color="#64748b", label="Covered path"),
        Line2D([], [], color="#ad7411", ls="--", label="Uncovered path"),
        Line2D([], [], marker="o", color="#c35b17", ls="", label="Pickup"),
        Line2D([], [], marker="o", color="#087e73", ls="", label="Destination"),
    ]
    if pedestrians or cars:
        legend.extend([
            Line2D([], [], marker="$P$", color="#9a5300", ls="", label="Pedestrian"),
            Line2D([], [], marker="$C$", color="#b42318", ls="", label="Car"),
        ])
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, -.02),
              ncol=4, frameon=False, fontsize=8.5)
    ax.set(xlim=(-7, 104), ylim=(0, 106), xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=0.8)
    return fig


def show_map(slot, *args, **kwargs):
    figure = draw_map(*args, **kwargs)
    try:
        slot.pyplot(figure, use_container_width=True)
    finally:
        plt.close(figure)


OUTCOME_LABELS = {
    "goal": "Delivery completed",
    "ped_collision": "Delivery failed · pedestrian collision",
    "car_collision": "Delivery failed · vehicle collision",
    "battery_depleted": "Delivery failed · battery depleted",
    "timeout": "Delivery timed out",
    "wait": "Robot waited",
    "retreat": "Robot retreated",
    "invalid": "Invalid action",
    "sidestep": "Robot sidestepped",
    "sidestep_failed": "Sidestep failed",
    "move": "Robot moved",
}


def obstacle_coordinates(env):
    return tuple(env.node_coords[n] for n in env.pedestrian_positions), tuple(
        env.node_coords[n] for n in env.car_positions
    )


def obstacle_status(env):
    intents = env.obstacle_intents()
    labels = []
    for kind, prefix in (("ped", "P"), ("car", "C")):
        for index, item in enumerate(intents[kind], start=1):
            here = env.node_names[item["node"]]
            goal = item["goal"]
            if goal is not None:
                detail = f" → {env.node_names[goal]}"
            else:
                detail = " · waiting" if item["waiting"] else ""
            labels.append(f"{prefix}{index} at {here}{detail}")
    return "  •  ".join(labels)


def show_log(slot, rows):
    if not rows:
        slot.caption("Waiting for the first movement decision.")
        return
    slot.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def run_episode(env, mission, table):
    """Run one complete delivery instantly and record every step for smooth playback."""
    order = mission["order"]
    start, target = order["start"], order["target"]
    state, info = env.reset(seed=mission["seed"], options=order)
    rng = random.Random(mission["seed"])
    initial_battery = info["battery_remaining"]
    capacity = info["battery_capacity"]
    battery = initial_battery
    path = [start]
    records, frames = [], []
    score = 0
    rain_violations = 0
    retreats = 0
    terminated = truncated = False
    rainy = env.current_weather == 1
    init = {
        "ped": [int(n) for n in env.pedestrian_positions],
        "car": [int(n) for n in env.car_positions],
        "traffic": info["traffic_str"], "battery": int(initial_battery),
    }

    while not (terminated or truncated):
        previous_node, previous_battery = state[0], battery
        old_pedestrians = [int(n) for n in env.pedestrian_positions]
        old_cars = [int(n) for n in env.car_positions]
        action = choose_action(env, state, table, rng)
        state, reward, terminated, truncated, info = env.step(action)
        current_node = state[0]
        battery = info["battery_remaining"]
        score += reward
        rain_violations += int(info["rain_violation"])
        retreats += int(info["retreated"])
        outcome = "timeout" if truncated else info["outcome"]
        records.append({
            "Step": env.steps,
            "From": env.node_names[previous_node],
            "To": env.node_names[current_node],
            "Outcome": outcome,
            "Reward": reward,
            "Cumulative Score": score,
            "Battery Remaining": battery,
            "Battery Capacity": capacity,
            "Energy Used": previous_battery - battery,
            "Weather": info["weather_str"],
            "Time of Day": info["time_of_day_str"],
            "Traffic": info["traffic_str"],
            "Rain Violation": info["rain_violation"],
        })
        blocked = info.get("blocked_node")
        frames.append({
            "step": int(env.steps), "from": int(previous_node), "to": int(current_node),
            "outcome": outcome, "reward": int(round(reward)), "score": int(round(score)),
            "battery": int(battery), "traffic": info["traffic_str"],
            "rainViolation": bool(info["rain_violation"]),
            "blocked": None if blocked is None else int(blocked),
            "pedFrom": old_pedestrians, "pedTo": [int(n) for n in env.pedestrian_positions],
            "carFrom": old_cars, "carTo": [int(n) for n in env.car_positions],
        })
        if current_node != previous_node:
            path.append(current_node)

    pedestrians, cars = obstacle_coordinates(env)
    return {
        "outcome": outcome, "score": score, "records": records, "path": path,
        "battery": battery, "capacity": capacity, "initial_battery": initial_battery,
        "pedestrians": pedestrians, "cars": cars, "rainy": rainy,
        "weather": info["weather_str"], "time_of_day": info["time_of_day_str"],
        "rain_violations": rain_violations, "retreats": retreats,
        "obstacle_status": obstacle_status(env),
        "frames": frames, "init": init,
    }


def run_compare_episodes(compare_mission):
    """Run every selected model on the exact same environment seed and order conditions."""
    results = {}
    for model_name in compare_mission["models"]:
        run_env = make_env()
        table = model_table(model_name, run_env)
        sub_mission = {
            "order": compare_mission["order"],
            "model": model_name,
            "animate": compare_mission["animate"],
            "seed": compare_mission["seed"],
        }
        results[model_name] = run_episode(run_env, sub_mission, table)
    return results


def rank_compare_results(results_dict):
    """Rank models: completed delivery first, then highest score, fewest steps, least energy."""
    def sort_key(item):
        name, res = item
        goal_rank = 0 if res["outcome"] == "goal" else 1
        energy = res["initial_battery"] - res["battery"]
        return (goal_rank, -res["score"], len(res["records"]), energy, name)
    return sorted(results_dict.items(), key=sort_key)


def comparison_dataframe(results_dict, env):
    ranked = rank_compare_results(results_dict)
    rows = []
    for idx, (model_name, res) in enumerate(ranked, start=1):
        rows.append({
            "Rank": idx,
            "Model": model_name,
            "Outcome": OUTCOME_LABELS.get(res["outcome"], res["outcome"]),
            "Final Score (pts)": int(round(res["score"])),
            "Delivery Steps": len(res["records"]),
            "Energy Used": res["initial_battery"] - res["battery"],
            "Battery Left": f'{res["battery"]} / {res["capacity"]}',
            "Retreats": res["retreats"],
            "Rain Violations": res["rain_violations"],
            "Route": " → ".join(env.node_names[n] for n in res["path"]),
        })
    return pd.DataFrame(rows)


def draw_compare_charts(results_dict):
    """Side-by-side comparison charts unified to the app's teal & earth theme palette."""
    ranked = rank_compare_results(results_dict)
    models = [name for name, _ in ranked]
    scores = [res["score"] for _, res in ranked]
    steps = [len(res["records"]) for _, res in ranked]
    energy = [res["initial_battery"] - res["battery"] for _, res in ranked]
    outcomes = [res["outcome"] for _, res in ranked]

    # Unified TAR UMT Campus Delivery theme palette
    TEAL_MAIN = "#08786d"
    TEAL_DEEP = "#113d47"
    TEAL_MINT = "#54b8ad"
    TEAL_SOFT = "#85c8bc"
    BRONZE = "#b46627"
    WARN_RED = "#a6382c"
    SLATE = "#536b78"
    INK = "#142c3c"

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), facecolor="#ffffff")
    for ax in axes:
        ax.set_facecolor("#fbfdfd")

    # 1. Final Score bar chart (theme teal for success, theme muted terracotta for fail)
    bar_colors = [TEAL_MAIN if o == "goal" else WARN_RED for o in outcomes]
    x = np.arange(len(models))
    bars = axes[0].bar(x, scores, width=0.52, color=bar_colors, edgecolor="#ffffff", linewidth=1)
    axes[0].axhline(0, color="#9ab5b4", linewidth=1)
    axes[0].set_title("Final Score (pts)", fontsize=11, fontweight="bold", color=INK, pad=10)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=15, ha="right", fontsize=9)
    axes[0].grid(axis="y", linestyle="--", color="#dce8e8", alpha=0.85)
    axes[0].set_axisbelow(True)
    for bar, val in zip(bars, scores):
        va = "bottom" if val >= 0 else "top"
        offset = 4 if val >= 0 else -5
        axes[0].annotate(
            f"{val:+.0f}", xy=(bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, offset), textcoords="offset points",
            ha="center", va=va, fontsize=9, fontweight="bold", color=INK,
        )
    y_lo, y_hi = min(0, min(scores)), max(10, max(scores))
    pad = max(14, (y_hi - y_lo) * 0.2)
    axes[0].set_ylim(y_lo - pad * (1 if y_lo < 0 else 0.15), y_hi + pad)

    # 2. Steps vs Energy Used grouped bar chart (deep teal + mint teal)
    w = 0.36
    b1 = axes[1].bar(x - w / 2, steps, width=w, label="Steps", color=TEAL_DEEP, edgecolor="#ffffff", linewidth=0.8)
    b2 = axes[1].bar(x + w / 2, energy, width=w, label="Energy used", color=TEAL_MINT, edgecolor="#ffffff", linewidth=0.8)
    axes[1].set_title("Steps vs Energy Used", fontsize=11, fontweight="bold", color=INK, pad=10)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, rotation=15, ha="right", fontsize=9)
    axes[1].grid(axis="y", linestyle="--", color="#dce8e8", alpha=0.85)
    axes[1].set_axisbelow(True)
    axes[1].legend(frameon=False, fontsize=8.5)
    for grp in (b1, b2):
        for bar in grp:
            h = bar.get_height()
            axes[1].annotate(
                f"{int(h)}", xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=INK,
            )
    axes[1].set_ylim(0, max(max(steps), max(energy), 5) * 1.24)

    # 3. Cumulative Reward per Step line chart (harmonized teal + earth accents)
    theme_lines = [TEAL_MAIN, TEAL_DEEP, TEAL_MINT, BRONZE, SLATE]
    for idx, (model_name, res) in enumerate(ranked):
        ys = [0] + [r["Cumulative Score"] for r in res["records"]]
        xs = list(range(len(ys)))
        c = theme_lines[idx % len(theme_lines)]
        axes[2].plot(
            xs, ys, marker="o", markersize=4.2, linewidth=2.3,
            color=c, label=model_name,
        )

    axes[2].axhline(0, color="#9ab5b4", linewidth=1, linestyle=":")
    axes[2].set_title("Cumulative Reward by Step", fontsize=11, fontweight="bold", color=INK, pad=10)
    axes[2].set_xlabel("Step", fontsize=9, color=SLATE)
    axes[2].grid(True, linestyle="--", color="#dce8e8", alpha=0.85)
    axes[2].set_axisbelow(True)
    axes[2].legend(frameon=False, fontsize=8.5)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#cfe0de")
        ax.spines["bottom"].set_color("#cfe0de")
        ax.tick_params(colors=SLATE)

    fig.tight_layout(pad=1.2)
    return fig


def navigate(page, mode=None):
    if mode is not None:
        st.session_state.campus_mode = mode
    st.session_state.campus_page = page


def mark_finished():
    """Pressed invisibly by the single player when the animation reaches the end."""
    st.session_state.campus_finished = True
    finished = st.session_state.campus_result
    st.session_state.campus_success_popup = bool(finished) and finished["outcome"] == "goal"


def mark_compare_finished():
    """Pressed invisibly by the comparison player when all models finish animating."""
    st.session_state.campus_compare_finished = True
    st.session_state.campus_compare_popup = True


def dispatch_single(start, target, food, weather, time_of_day, model, animate):
    order = {"start": start, "target": target, "food": food}
    if weather != "Random":
        order["weather"] = ("Sunny", "Rainy").index(weather)
    if time_of_day != "Random":
        order["time_of_day"] = ("Day", "Evening", "Night").index(time_of_day)
    st.session_state.campus_mode = "single"
    st.session_state.campus_mission = {
        "order": order, "model": model, "animate": animate,
        "seed": random.randrange(2**32),
    }
    st.session_state.campus_result = None
    st.session_state.campus_finished = False
    st.session_state.campus_success_popup = False
    st.session_state.campus_run = st.session_state.get("campus_run", 0) + 1
    navigate("tracking")


def dispatch_compare(start, target, food, weather, time_of_day, models, animate):
    order = {"start": start, "target": target, "food": food}
    if weather != "Random":
        order["weather"] = ("Sunny", "Rainy").index(weather)
    if time_of_day != "Random":
        order["time_of_day"] = ("Day", "Evening", "Night").index(time_of_day)
    st.session_state.campus_mode = "compare"
    st.session_state.campus_compare_mission = {
        "order": order, "models": list(models), "animate": animate,
        "seed": random.randrange(2**32),
    }
    st.session_state.campus_compare_results = None
    st.session_state.campus_compare_finished = False
    st.session_state.campus_compare_popup = False
    st.session_state.campus_compare_run = st.session_state.get("campus_compare_run", 0) + 1
    navigate("tracking")


def replay_single():
    st.session_state.campus_mode = "single"
    st.session_state.campus_result = None
    st.session_state.campus_finished = False
    st.session_state.campus_success_popup = False
    st.session_state.campus_run = st.session_state.get("campus_run", 0) + 1
    navigate("tracking")


def replay_compare():
    st.session_state.campus_mode = "compare"
    st.session_state.campus_compare_results = None
    st.session_state.campus_compare_finished = False
    st.session_state.campus_compare_popup = False
    st.session_state.campus_compare_run = st.session_state.get("campus_compare_run", 0) + 1
    navigate("tracking")


def result_callout(result):
    outcome = result["outcome"]
    title = OUTCOME_LABELS.get(outcome, outcome)
    if outcome == "goal":
        description = "The robot reached the selected destination."
        tone = ""
    else:
        description = f'The robot ended this delivery at {result["records"][-1]["To"]}.'
        tone = "warn"
    st.markdown(
        f'<div class="result-panel {tone}" role="status"><strong>{escape(title)}</strong>'
        f'<span>{escape(description)}</span></div>',
        unsafe_allow_html=True,
    )


def compare_winner_callout(results_dict):
    ranked = rank_compare_results(results_dict)
    best_name, best_res = ranked[0]
    best_energy = best_res["initial_battery"] - best_res["battery"]
    best_sig = (best_res["outcome"] == "goal", best_res["score"], len(best_res["records"]), best_energy)
    tied = [
        name for name, res in ranked
        if (res["outcome"] == "goal", res["score"], len(res["records"]), res["initial_battery"] - res["battery"]) == best_sig
    ]

    if best_res["outcome"] == "goal":
        title = (
            f'Best performer: {tied[0]}' if len(tied) == 1
            else f'Top tie: {", ".join(tied)}'
        )
        desc = (
            f'Completed the delivery with {best_res["score"]:+} pts in {len(best_res["records"])} steps '
            f'using {best_energy} battery units under identical campus conditions.'
        )
        tone = ""
    else:
        title = f'No model completed this delivery · Closest: {", ".join(tied)}'
        desc = (
            f'Highest score achieved was {best_res["score"]:+} pts '
            f'({OUTCOME_LABELS.get(best_res["outcome"], best_res["outcome"])}).'
        )
        tone = "warn"

    st.markdown(
        f'<div class="result-panel {tone}" role="status"><strong>{escape(title)}</strong>'
        f'<span>{escape(desc)}</span></div>',
        unsafe_allow_html=True,
    )


def export_log(result, model, key):
    st.download_button(
        "Download delivery log",
        data=pd.DataFrame(result["records"]).to_csv(index=False).encode("utf-8"),
        file_name=f"delivery_log_{model.lower().replace(' ', '_')}.csv",
        mime="text/csv",
        key=key,
        use_container_width=True,
    )


def export_compare_csv(results_dict, env, key):
    df = comparison_dataframe(results_dict, env)
    st.download_button(
        "Download comparison CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="model_comparison_results.csv",
        mime="text/csv",
        key=key,
        use_container_width=True,
    )


# ==============================================================================================
# SESSION STATE & 3-TAB TOP NAVIGATION
# ==============================================================================================
st.session_state.setdefault("campus_page", "order")
st.session_state.setdefault("campus_mode", "single")
st.session_state.setdefault("campus_mission", None)
st.session_state.setdefault("campus_result", None)
st.session_state.setdefault("campus_finished", False)
st.session_state.setdefault("campus_success_popup", False)
st.session_state.setdefault("campus_compare_mission", None)
st.session_state.setdefault("campus_compare_results", None)
st.session_state.setdefault("campus_compare_finished", False)
st.session_state.setdefault("campus_compare_popup", False)
init_compare_selection()

page = st.session_state.campus_page
mode = st.session_state.campus_mode
mission = st.session_state.campus_mission
result = st.session_state.campus_result
compare_mission = st.session_state.campus_compare_mission
compare_results = st.session_state.campus_compare_results
env = make_env()

has_tracking = (compare_mission is not None) if mode == "compare" else (mission is not None)
has_summary = (compare_results is not None) if mode == "compare" else (result is not None)

st.markdown("""
<div class="app-brand">
    <div class="brand-mark" aria-hidden="true">↗</div>
    <div><div class="brand-main">Campus Delivery</div>
        <div class="brand-campus">TAR UMT</div></div>
</div>
""", unsafe_allow_html=True)

for column, (label, name, disabled) in zip(st.columns(3), (
    ("Order", "order", False),
    ("Live Tracking", "tracking", not has_tracking),
    ("Delivery Summary", "summary", not has_summary),
)):
    column.button(
        label, type="primary" if page == name else "secondary",
        on_click=navigate, args=(name,), disabled=disabled,
        key=f"campus_nav_{name}", use_container_width=True,
    )


# ==============================================================================================
# PAGE 1: ORDER (Preview map always stays standard light-green Day style)
# ==============================================================================================
if page == "order":
    hero(
        "Order campus delivery",
        "Choose your food and destination, then track a single RL model or compare multiple models side by side.",
    )
    left, right = st.columns([.88, 1.35], gap="large")
    with left:
        with st.container(border=True, key="order_form"):
            section_heading(st, "New order")
            a, b = st.columns(2)
            start = a.selectbox("Pickup restaurant", env.start_locations,
                                format_func=env.node_names.__getitem__)
            target = b.selectbox("Delivery destination", env.target_destinations,
                                 format_func=env.node_names.__getitem__)
            food = st.selectbox("Food item", env.food_menus[start])

            with st.expander("Simulation settings", expanded=True):
                run_mode = st.radio(
                    "Evaluation mode",
                    ["Single model", "Compare models"],
                    index=0 if mode == "single" else 1,
                    horizontal=True,
                )

                if run_mode == "Single model":
                    model = st.selectbox("Navigation model", ALL_MODELS)
                    selected_models = [model]
                else:
                    st.caption("Select models to compare under the exact same weather, time of day, and traffic:")
                    c1, c2 = st.columns(2)
                    c1.button("Select all", on_click=select_all_models, use_container_width=True)
                    c2.button("Clear all", on_click=clear_all_models, use_container_width=True)

                    selected_models = []
                    for m in ALL_MODELS:
                        avail = model_available(m)
                        lbl = m if avail else f"{m} (missing {MODEL_FILES[m]})"
                        if st.checkbox(lbl, key=f"cmp_chk_{m}", disabled=not avail):
                            selected_models.append(m)

                a, b = st.columns(2)
                weather = a.selectbox("Weather", ["Random", "Sunny", "Rainy"])
                time_of_day = b.selectbox("Time of day", ["Random", "Day", "Evening", "Night"])
                
            if run_mode == "Single model":
                missing_file = not model_available(selected_models[0])
                if missing_file:
                    st.caption(
                        f"{selected_models[0]} needs `{MODEL_FILES[selected_models[0]]}`. "
                        "Choose Random baseline to try tracking."
                    )
                st.button(
                    "Dispatch order", type="primary", on_click=dispatch_single,
                    args=(start, target, food, weather, time_of_day, selected_models[0], True),
                    disabled=missing_file, use_container_width=True,
                )
            else:
                too_few = len(selected_models) < 2
                if too_few:
                    st.caption("Select at least 2 available models to run a fair comparison.")
                st.button(
                    f"Dispatch comparison ({len(selected_models)} models)",
                    type="primary", on_click=dispatch_compare,
                    args=(start, target, food, weather, time_of_day, selected_models, True),
                    disabled=too_few, use_container_width=True,
                )

    with right:
        with st.container(border=True, key="route_card"):
            section_heading(st, "Campus map", "Order preview")
            route_strip(st, env.node_names[start], env.node_names[target])
            show_map(st, env, start, target, [start], env.node_coords[start])
            render_battery(st, env.battery_capacity, env.battery_capacity, "Dispatch battery")


# ==============================================================================================
# PAGE 2: LIVE TRACKING (Page & Map adapt to Weather + Day / Evening / Night)
# ==============================================================================================
elif page == "tracking":
    if mode == "compare" and compare_mission is not None:
        order = compare_mission["order"]
        models = compare_mission["models"]
        start, target = order["start"], order["target"]
        order_id = f"Compare CD-{compare_mission['seed']:08X}"

        if compare_results is None:
            try:
                compare_results = run_compare_episodes(compare_mission)
            except ValueError as exc:
                st.error(str(exc))
                st.stop()
            st.session_state.campus_compare_results = compare_results

        first_res = next(iter(compare_results.values()))
       
        hero(
            "Comparison live tracking",
            f'{order["food"]} · {len(models)} models running on identical campus conditions',
            order_id,
        )
        route_strip(
            st, env.node_names[start], env.node_names[target],
            extra=f'{first_res["weather"]} · {first_res["time_of_day"]} · Seed #{compare_mission["seed"] % 100000}',
        )

        meta = {
            "orderId": order_id,
            "food": order["food"],
            "startId": int(start),
            "targetId": int(target),
            "weather": first_res["weather"],
            "tod": first_res["time_of_day"],
            "rewards": reward_rows(env),
            "run": st.session_state.get("campus_compare_run", 0),
            "animate": bool(compare_mission.get("animate", True)),
            "finished": bool(st.session_state.get("campus_compare_finished", False)),
        }
        player_h = compare_player_height(len(models))
        components.html(
            build_compare_player_html(build_world(env), compare_results, meta, height=player_h),
            height=player_h + 6,
        )
        st.caption(
            "All models were simulated independently using the exact same random seed, weather, time of day, "
            "and pedestrian/car trajectories, then replayed together on one map. Click any model in Live Ranking or a log column to focus it."
        )

        st.button("compare finished", key="compare_finished", on_click=mark_compare_finished)
        if st.session_state.get("campus_compare_finished"):
            compare_winner_callout(compare_results)

        first, second, third = st.columns(3)
        first.button("View model comparison", type="primary", on_click=navigate,
                     args=("summary", "compare"), use_container_width=True)
        second.button("Replay comparison", on_click=replay_compare, key="cmp_replay", use_container_width=True)
        with third:
            export_compare_csv(compare_results, env, "cmp_tracking_csv")

        # Same completion popup style as Single Model
        if st.session_state.pop("campus_compare_popup", False) and hasattr(st, "dialog"):
            ranked_cmp = rank_compare_results(compare_results)
            best_name, best_res = ranked_cmp[0]
            succeeded = [name for name, r in ranked_cmp if r["outcome"] == "goal"]
            popup_title = "Delivery complete" if succeeded else "Delivery ended"

            @st.dialog(popup_title)
            def show_compare_complete():
                if succeeded:
                    st.write(
                        f'{order["food"]} arrived at {env.node_names[target]} '
                        f'({len(succeeded)} of {len(ranked_cmp)} models succeeded).'
                    )
                    st.markdown(
                        f'**Top model:** {best_name} · {best_res["score"]:+} pts · {len(best_res["records"])} steps'
                    )
                    render_battery(
                        st, best_res["battery"], best_res["capacity"],
                        f"{best_name} battery at finish",
                    )
                else:
                    st.write(
                        f'None of the {len(ranked_cmp)} models reached {env.node_names[target]} in this run.'
                    )
                    st.markdown(
                        f'**Closest model:** {best_name} · {best_res["score"]:+} pts '
                        f'({OUTCOME_LABELS.get(best_res["outcome"], best_res["outcome"])})'
                    )
                    render_battery(
                        st, best_res["battery"], best_res["capacity"],
                        f"{best_name} battery at finish",
                    )

                if st.button(
                    "View model comparison", key="cmp_success_summary",
                    on_click=navigate, args=("summary", "compare"),
                    use_container_width=True,
                ):
                    st.rerun()

            show_compare_complete()

    else:
        order = mission["order"]
        model = mission["model"]
        start, target = order["start"], order["target"]
        order_id = f"Order CD-{mission['seed']:08X}"

        if result is not None and "frames" not in result:
            result = None

        if result is None:
            try:
                table = model_table(model, env)
                result = run_episode(env, mission, table)
            except ValueError as exc:
                st.error(str(exc))
                st.stop()
            st.session_state.campus_result = result


        hero("Track your delivery", f'{order["food"]} · {model}', order_id)
        route_strip(
            st, env.node_names[start], env.node_names[target],
            extra=f'{result["weather"]} · {result["time_of_day"]}',
        )

        meta = {
            "orderId": order_id, "food": order["food"], "model": model,
            "startId": int(start), "targetId": int(target), "capacity": int(result["capacity"]),
            "weather": result["weather"], "tod": result["time_of_day"],
            "rewards": reward_rows(env), "run": st.session_state.get("campus_run", 0),
            "animate": bool(mission.get("animate", True)),
            "finished": bool(st.session_state.get("campus_finished", False)),
        }
        components.html(
            build_player_html(build_world(env), result, meta, PLAYER_HEIGHT),
            height=PLAYER_HEIGHT + 6,
        )
        st.caption(
            "Use the controls above the map to restart, pause, skip, or adjust playback speed. "
            "Press Space to pause or resume."
        )

        st.button("player finished", key="player_finished", on_click=mark_finished)
        if st.session_state.get("campus_finished"):
            result_callout(result)

        first, second, third = st.columns(3)
        first.button("View delivery summary", type="primary", on_click=navigate,
                     args=("summary", "single"), use_container_width=True)
        second.button("Replay order", on_click=replay_single, key="tracking_replay", use_container_width=True)
        with third:
            export_log(result, model, "tracking_csv")

        if st.session_state.pop("campus_success_popup", False) and hasattr(st, "dialog"):
            @st.dialog("Delivery complete")
            def show_delivery_success():
                st.write(f'{order["food"]} arrived at {env.node_names[target]}.')
                render_battery(st, result["battery"], result["capacity"], "Battery at finish")
                if st.button(
                    "Open delivery summary", key="success_summary", on_click=navigate,
                    args=("summary", "single"), use_container_width=True,
                ):
                    st.rerun()

            show_delivery_success()


# ==============================================================================================
# PAGE 3: DELIVERY SUMMARY (Adapts to Single Model OR Model Comparison)
# ==============================================================================================
elif page == "summary":
    if mode == "compare" and compare_results is not None:
        order = compare_mission["order"]
        start, target = order["start"], order["target"]
        order_id = f"Compare CD-{compare_mission['seed']:08X}"
        first_res = next(iter(compare_results.values()))

        hero(
            "Model comparison results",
            f'{order["food"]} · {first_res["weather"]} / {first_res["time_of_day"]} · Same order & traffic seed',
            order_id,
        )
        route_strip(
            st, env.node_names[start], env.node_names[target],
            extra=f'{len(compare_results)} models evaluated',
        )
        compare_winner_callout(compare_results)

        ranked = rank_compare_results(compare_results)
        success_count = sum(1 for _, r in ranked if r["outcome"] == "goal")
        best_score = max(r["score"] for _, r in ranked)
        fewest_steps = min(len(r["records"]) for _, r in ranked)

        a, b, c, d = st.columns(4)
        a.metric("Models compared", len(ranked))
        b.metric("Completed deliveries", f"{success_count} / {len(ranked)}")
        c.metric("Highest score", f"{best_score:+} pts")
        d.metric("Fewest steps", fewest_steps)

        with st.container(border=True, key="compare_table"):
            section_heading(st, "Performance leaderboard", "Ranked by completion, score, steps, and energy")
            df_cmp = comparison_dataframe(compare_results, env)
            st.dataframe(df_cmp, hide_index=True, use_container_width=True)

        with st.container(border=True, key="compare_charts"):
            section_heading(st, "Visual comparison", "Score, efficiency, and step-by-step trajectory")
            fig = draw_compare_charts(compare_results)
            try:
                st.pyplot(fig, use_container_width=True)
            finally:
                plt.close(fig)

        with st.container(border=True, key="compare_logs"):
            section_heading(st, "Detailed logs by model", "Inspect each model's route and decisions")
            tabs = st.tabs([name for name, _ in ranked])
            for tab, (model_name, res) in zip(tabs, ranked):
                with tab:
                    c1, c2 = st.columns([1.4, 1], gap="medium")
                    with c1:
                        st.markdown(f'**Outcome:** {OUTCOME_LABELS.get(res["outcome"], res["outcome"])}')
                        st.markdown(f'**Route:** {" → ".join(env.node_names[n] for n in res["path"])}')
                        st.caption(
                            f'Score: {res["score"]:+} pts · Steps: {len(res["records"])} · '
                            f'Retreats: {res["retreats"]} · Rain violations: {res["rain_violations"]}'
                        )
                    with c2:
                        render_battery(st, res["battery"], res["capacity"], f"{model_name} finish battery")
                    show_log(st, res["records"])

        a, b, c = st.columns(3)
        a.button("Back to live tracking", on_click=navigate, args=("tracking", "compare"), use_container_width=True)
        b.button("Replay comparison", on_click=replay_compare, key="cmp_summary_replay", use_container_width=True)
        with c:
            export_compare_csv(compare_results, env, "cmp_summary_csv")

    else:
        order = mission["order"]
        model = mission["model"]
        order_id = f"Order CD-{mission['seed']:08X}"

        hero("Delivery summary", f'{order["food"]} · {model}', order_id)
        result_callout(result)

        a, b, c, d = st.columns(4)
        a.metric("Final score", f'{result["score"]:+} pts')
        b.metric("Delivery steps", len(result["records"]))
        c.metric("Energy used", f'{result["initial_battery"] - result["battery"]} units')
        d.metric("Retreats", result["retreats"])

        left, right = st.columns([1.35, 1], gap="large")
        with left:
            with st.container(border=True, key="summary_route"):
                section_heading(st, "Route recap")
                route_strip(st, env.node_names[order["start"]], env.node_names[order["target"]])
                st.write(" → ".join(env.node_names[node] for node in result["path"]))
        with right:
            with st.container(border=True):
                section_heading(st, "Battery and conditions")
                render_battery(st, result["battery"], result["capacity"], "Battery at finish")
                conditions = f'{result["weather"]} · {result["time_of_day"]}'
                if result["rainy"]:
                    conditions += f' · {result["rain_violations"]} uncovered moves'
                st.caption(conditions)

        with st.container(border=True, key="summary_log"):
            section_heading(st, "Delivery log", "Energy and decisions by step")
            show_log(st, result["records"])

        a, b, c = st.columns(3)
        a.button("Back to live map", on_click=navigate, args=("tracking", "single"), use_container_width=True)
        b.button("Replay order", on_click=replay_single, key="summary_replay", use_container_width=True)
        with c:
            export_log(result, model, "summary_csv")