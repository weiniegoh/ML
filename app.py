import base64
import mimetypes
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
import pickle
import torch
from torch import nn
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


# Place these four final model artifacts next to app.py in the GitHub repository.
# Q-Learning and SARSA are the Part 5 baselines; A2C and DQN are the Part 6 refined models.
MODEL_FILES = {
    "Q-Learning (Baseline)": "qlearn_seed_42.npz",
    "SARSA (Baseline)": "sarsa_seed_42.pkl",
    "A2C (Refined)": "tuned_a2c_seed_42.pt",
    "DQN (Refined)": "tuned_dqn_seed_42.pt",
}
MODEL_TYPES = {
    "Q-Learning (Baseline)": "q_table",
    "SARSA (Baseline)": "sarsa_pickle",
    "A2C (Refined)": "a2c_checkpoint",
    "DQN (Refined)": "dqn_checkpoint",
}
RANDOM_BASELINE = "Random baseline"
ALL_MODELS = [*MODEL_FILES, RANDOM_BASELINE]
BASE_DIR = Path(__file__).resolve().parent
FOOD_IMAGE_DIR = BASE_DIR / "food_images"
PLAYER_HEIGHT = 780

FOOD_CATALOG = {
    # 0: Red Bricks
    "Zhajiangmian": {
        "price": 7.50,
        "desc": "Wheat noodles topped with savoury minced meat bean sauce and fresh cucumber strips.",
        "slug": "zhajiangmian",
        "style": ("#fff7ed", "#9a3412", "noodles"),
    },
    "Nasi Lemak": {
        "price": 6.50,
        "desc": "Fragrant coconut rice with crispy anchovies, peanuts, boiled egg, and sambal.",
        "slug": "nasi_lemak",
        "style": ("#fff7ed", "#c2410c", "rice"),
    },
    "Claypot Rice": {
        "price": 9.00,
        "desc": "Slow-cooked claypot rice with marinated chicken, Chinese sausage, and dark soy glaze.",
        "slug": "claypot_rice",
        "style": ("#fefce8", "#92400e", "rice"),
    },
    # 4: Yum Yum
    "Chicken Rice": {
        "price": 7.50,
        "desc": "Tender roasted chicken over fragrant oil rice with chilli and ginger sauce.",
        "slug": "chicken_rice",
        "style": ("#fefce8", "#ca8a04", "rice"),
    },
    "Wantan Mee": {
        "price": 7.00,
        "desc": "Springy egg noodles tossed in dark soy sauce with char siew and soup wantans.",
        "slug": "wantan_mee",
        "style": ("#fff7ed", "#9a3412", "noodles"),
    },
    "Mixed Rice": {
        "price": 8.00,
        "desc": "Steamed white rice served with your daily pick of homestyle meat and greens.",
        "slug": "mixed_rice",
        "style": ("#ecfdf5", "#047857", "rice"),
    },
    # 16: Clubhouse
    "Thai Fried Rice": {
        "price": 8.50,
        "desc": "Wok-fried rice with aromatic basil, sweet chilli paste, egg, and fresh lime.",
        "slug": "thai_fried_rice",
        "style": ("#fefce8", "#b45309", "rice"),
    },
    "Chicken Chop Rice": {
        "price": 10.50,
        "desc": "Crispy pan-seared chicken chop served over warm rice with black pepper gravy.",
        "slug": "chicken_chop_rice",
        "style": ("#fef2f2", "#991b1b", "steak"),
    },
    "Curry Chicken Wantan Mee": {
        "price": 8.50,
        "desc": "Springy wantan noodles drenched in rich spiced curry gravy with tender chicken.",
        "slug": "curry_chicken_wantan_mee",
        "style": ("#fff7ed", "#c2410c", "noodles"),
    },
    # 22: FM (CITC)
    "Fish and Chips": {
        "price": 12.90,
        "desc": "Golden battered fish fillet paired with crispy fries, coleslaw, and tartar dip.",
        "slug": "fish_and_chips",
        "style": ("#fefce8", "#b45309", "steak"),
    },
    "Nasi Lemak Ayam Rendang": {
        "price": 9.50,
        "desc": "Coconut rice served with slow-simmered spiced chicken rendang, egg, and sambal.",
        "slug": "nasi_lemak_ayam_rendang",
        "style": ("#fef2f2", "#b91c1c", "rice"),
    },
    "Carbonara": {
        "price": 11.50,
        "desc": "Creamy parmesan spaghetti tossed with sautéed mushrooms, turkey ham, and herbs.",
        "slug": "carbonara",
        "style": ("#fefce8", "#a16207", "noodles"),
    },
    # 30: Casaurina Cafe
    "Fried Kuey Teow": {
        "price": 8.00,
        "desc": "Smoky wok-fried flat rice noodles with prawns, egg, bean sprouts, and chives.",
        "slug": "fried_kuey_teow",
        "style": ("#fff7ed", "#9a3412", "noodles"),
    },
    "Prawn Noodles": {
        "price": 8.50,
        "desc": "Rich prawn-simmered broth with yellow noodles, fresh prawns, kangkung, and egg.",
        "slug": "prawn_noodles",
        "style": ("#fef2f2", "#c2410c", "noodles"),
    },
}

st.set_page_config(page_title="TARCEats · TAR UMT Campus Delivery", page_icon="🤖", layout="wide")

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
.st-key-route_selector_card, .st-key-order_map_card, .st-key-menu_section_card,
.st-key-order_settings_card, .st-key-tracking_map, .st-key-tracking_status,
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
.app-header {
    display:flex;
    align-items:center;
    justify-content:space-between;
    gap:1rem;
    padding:.1rem 0 .45rem;
}
.app-brand {display:flex;align-items:center;gap:.72rem;}
.brand-mark {
    display:grid;place-content:center;width:37px;height:37px;flex:none;border-radius:11px;
    background:linear-gradient(180deg, #0e8d7f 0%, #08685e 100%);
    border-bottom:3px solid #04463f;
    box-shadow:inset 0 1px 0 rgba(255,255,255,.25), 0 4px 10px rgba(8, 104, 94, .24);
    color:#fff;font-size:1.15rem;font-weight:800;
}
.brand-main {color:#162e3e;font-weight:770;line-height:1.15;font-size:1.04rem;}
.brand-campus {color:#536b78;font-size:.75rem;}
.brand-logo-pill {
    display:flex;
    align-items:center;
    justify-content:center;
    background:transparent;
    border:none;
    border-radius:0;
    padding:0;
    box-shadow:none;
    transition:transform .2s ease, opacity .2s ease;
}
.brand-logo-pill:hover {
    transform:translateY(-1px);
    opacity:.92;
}
.brand-logo-pill img {
    height: 56px;
    width: auto;
    max-width: 320px;
    object-fit: contain;
    display: block;
}
.brand-logo-fallback {
    font-size:.8rem;
    font-weight:750;
    color:var(--ink);
    letter-spacing:.04em;
    padding:.18rem .2rem;
}
.hero {
    position:relative;overflow:hidden;isolation:isolate;margin:.5rem 0 .85rem;
    padding:clamp(1.25rem,2.5vw,1.95rem);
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
    margin:.32rem 0 .32rem;padding:0;color:#fff!important;
    font-weight:760;font-size:clamp(1.75rem,3.6vw,2.65rem);line-height:1.1;letter-spacing:-.04em;
}
.hero p {margin:0;color:#d5ebe8;max-width:56ch;font-size:.95rem;line-height:1.5;}
.hero-tag {
    display:inline-block;padding:.24rem .68rem;border-radius:999px;
    background:rgba(255,255,255,.08);border:1px solid rgba(145,212,197,.45);
    color:#e6f7f3;font-size:.73rem;font-weight:650;letter-spacing:.02em;
}

/* 3-Step Flow Indicator Bar */
.order-steps-strip {
    display:grid;
    grid-template-columns:repeat(3, minmax(0, 1fr));
    gap:.65rem;
    margin:0 0 .9rem;
}
.order-step-pill {
    display:flex;
    align-items:center;
    gap:.65rem;
    background:linear-gradient(180deg, #ffffff 0%, #f4faf9 100%);
    border:1px solid #d1e3e0;
    border-bottom:3px solid #bdd5d1;
    border-radius:14px;
    padding:.6rem .85rem;
    box-shadow:inset 0 1px 0 #ffffff, 0 4px 10px rgba(20, 44, 60, 0.05);
}
.step-num {
    width:26px;height:26px;flex:none;border-radius:8px;
    display:grid;place-content:center;
    background:linear-gradient(180deg, #0b8a7d 0%, #076c62 100%);
    color:#ffffff;font-size:.75rem;font-weight:800;
}
.step-meta strong {display:block;font-size:.82rem;font-weight:750;color:var(--ink);line-height:1.2;}
.step-meta span {display:block;font-size:.72rem;color:var(--muted);line-height:1.25;margin-top:1px;}

.section-heading {display:flex;align-items:baseline;justify-content:space-between;gap:.6rem;margin-bottom:.42rem;flex-wrap:wrap;}
.section-heading h2 {
    margin:0;padding:0;color:var(--ink);font-size:1.1rem;letter-spacing:-.025em;font-weight:740;
}
.section-heading .aside {color:var(--muted);font-size:.77rem;}
.step-badge-inline {
    display:inline-flex;align-items:center;justify-content:center;
    padding:2px 8px;border-radius:999px;margin-right:6px;
    background:#e3f5f2;color:#075c54;font-size:.7rem;font-weight:800;
    vertical-align:middle;letter-spacing:.03em;
}

/* Grab / Maps-style stacked route selector */
.route-icon-cell {
    display:flex;align-items:center;justify-content:center;height:40px;
}
.pickup-halo {
    width:24px;height:24px;border-radius:50%;
    background:rgba(37, 99, 235, 0.16);
    display:flex;align-items:center;justify-content:center;
}
.pickup-core {
    width:11px;height:11px;border-radius:50%;
    background:#2563eb;border:2px solid #ffffff;
    box-shadow:0 1px 4px rgba(37, 99, 235, 0.45);
}
.route-dots-cell {
    display:flex;flex-direction:column;align-items:center;justify-content:center;
    gap:3.5px;height:18px;
}
.route-dots-cell span {
    width:3.5px;height:3.5px;border-radius:50%;background:#94a3b8;display:block;
}
.route-divider-line {
    height:1px;background:#dce8e8;width:100%;margin:7px 0;
}
.route-field-label {
    font-size:.71rem;font-weight:750;text-transform:uppercase;letter-spacing:.05em;
    color:var(--muted);margin-bottom:.12rem;
}
.route-field-label.pickup {color:#2563eb;}
.route-field-label.dropoff {color:#dc2626;}
.soft-divider {
    height:1px;background:#e1eeec;width:100%;margin:.7rem 0 .65rem;
}

/* Clickable Full-Card Food Menu (no separate button below) */
[class*="st-key-food_slot_"] {
    position:relative!important;
    gap:0!important;
}
[class*="st-key-food_slot_"] > div[data-testid="stVerticalBlock"] {
    position:relative!important;
    gap:0!important;
}
[class*="st-key-food_slot_"] [class*="st-key-pick_food_"] {
    position:absolute!important;
    inset:0!important;
    width:100%!important;
    height:100%!important;
    z-index:20!important;
    margin:0!important;
    padding:0!important;
}
[class*="st-key-food_slot_"] [class*="st-key-pick_food_"] [data-testid="stButton"],
[class*="st-key-food_slot_"] [class*="st-key-pick_food_"] button {
    width:100%!important;
    height:100%!important;
    min-height:100%!important;
    opacity:0!important;
    cursor:pointer!important;
    border:none!important;
    background:transparent!important;
    box-shadow:none!important;
    padding:0!important;
    margin:0!important;
}
.menu-card {
    background:#ffffff;
    border:1.5px solid #d5e5e3;
    border-radius:16px;
    overflow:hidden;
    margin:0;
    box-shadow:0 4px 12px rgba(20, 44, 60, 0.05);
    transition:transform .2s ease, border-color .2s ease, box-shadow .2s ease;
    position:relative;
}
[class*="st-key-food_slot_"]:hover .menu-card {
    transform:translateY(-3px);
    border-color:#68b8ac;
    box-shadow:0 12px 24px rgba(20, 44, 60, 0.12);
}
[class*="st-key-food_slot_"]:has(button:focus-visible) .menu-card {
    outline:3px solid #54b8ad;
    outline-offset:2px;
}
.menu-card.selected {
    border:2.5px solid #08786d;
    background:linear-gradient(180deg, #ffffff 0%, #f1fbf9 100%);
    box-shadow:0 12px 26px rgba(8, 120, 109, 0.20);
}
.menu-selected-tag {
    position:absolute;
    top:10px;
    right:10px;
    z-index:5;
    padding:4px 10px;
    border-radius:999px;
    background:linear-gradient(180deg, #0b8a7d 0%, #076c62 100%);
    color:#ffffff;
    font-size:.72rem;
    font-weight:760;
    letter-spacing:.02em;
    box-shadow:0 4px 10px rgba(7, 92, 84, 0.32);
}
/* Uniform fixed-size photo box: auto-crops any image cleanly without stretching */
.menu-thumb-wrap {
    width: 100%;
    aspect-ratio: 4 / 3;
    overflow: hidden;
    background: #eef5f4;
    position: relative;
}
.menu-thumb-wrap img {
    width:100%;
    height:100%;
    object-fit:cover;
    object-position:center;
    display:block;
    transition:transform .35s ease;
}
[class*="st-key-food_slot_"]:hover .menu-thumb-wrap img {
    transform:scale(1.04);
}
.menu-body {
    padding:.85rem .95rem .95rem;
}
.menu-title-row {
    display:flex;
    align-items:flex-start;
    justify-content:space-between;
    gap:.6rem;
    min-height:2.45rem;
}
.menu-name {
    font-size:.98rem;
    font-weight:760;
    color:var(--ink);
    line-height:1.25;
}
.menu-price {
    font-size:.98rem;
    font-weight:820;
    color:#08786d;
    white-space:nowrap;
}
.menu-desc {
    margin-top:.28rem;
    font-size:.81rem;
    line-height:1.45;
    color:var(--muted);
    min-height:2.35rem;
    display:-webkit-box;
    -webkit-line-clamp:2;
    -webkit-box-orient:vertical;
    overflow:hidden;
}

/* Tactile Checkout Summary Card inside Dispatch Dock */
.checkout-dock-card {
    background:linear-gradient(180deg, #f3faf9 0%, #e6f4f1 100%);
    border:1px solid #c7e0dc;
    border-bottom:3px solid #aecfc9;
    border-radius:15px;
    padding:.9rem 1rem;
    margin-bottom:.75rem;
    box-shadow:inset 0 1px 0 #ffffff, 0 5px 14px rgba(20, 44, 60, 0.06);
}
.checkout-top {
    display:flex;
    align-items:center;
    gap:.8rem;
    padding-bottom:.7rem;
    border-bottom:1px dashed #bdd7d2;
}
.checkout-thumb {
    width:54px;height:54px;flex:none;border-radius:11px;overflow:hidden;
    border:1.5px solid #ffffff;box-shadow:0 3px 8px rgba(20, 44, 60, 0.12);
    background:#ffffff;
}
.checkout-thumb img {width:100%;height:100%;object-fit:cover;display:block;}
.checkout-item-label {font-size:.69rem;font-weight:750;text-transform:uppercase;color:var(--muted);letter-spacing:.05em;}
.checkout-item-val {font-size:.96rem;font-weight:780;color:var(--ink);line-height:1.25;margin-top:1px;}
.checkout-sub {font-size:.77rem;color:var(--muted);margin-top:2px;}
.checkout-price {margin-left:auto;font-size:1.22rem;font-weight:840;color:#08786d;white-space:nowrap;}
.checkout-chips {
    display:flex;flex-wrap:wrap;gap:.4rem;padding-top:.65rem;
}
.checkout-chip {
    display:inline-flex;align-items:center;gap:4px;
    padding:3px 9px;border-radius:999px;
    background:#ffffff;border:1px solid #cfe3df;
    font-size:.73rem;font-weight:650;color:#274654;
}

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
.route-pin {width:9px;height:9px;border-radius:50%;background:#2563eb;flex:none;}
.route-pin.drop {background:#dc2626;}
.route-arrow {color:#65828b;font-size:1rem;}
.battery-card {
    background:linear-gradient(180deg, #f6fbfa 0%, #e9f4f2 100%);
    border:1px solid #cfe3df; border-bottom:3px solid #b5d2cd;
    border-radius:14px; padding:.82rem .95rem; color:var(--ink);
    box-shadow:inset 0 1px 0 #ffffff, 0 6px 14px rgba(20, 44, 60, 0.07);
}
.battery-heading {display:flex;align-items:center;justify-content:space-between;gap:.55rem;}
.battery-heading span {font-size:.83rem;font-weight:720;}
.battery-status {
    padding:.16rem .46rem;border-radius:999px;background:#dfefec;font-size:.7rem;font-weight:700;
}
.battery-status.low {background:#f8ebd7;color:#815411;}
.battery-status.critical {background:#fae2dd;color:#9a352a;}
.battery-reading {display:flex;align-items:baseline;justify-content:space-between;margin-top:.32rem;}
.battery-reading strong {font-size:1.38rem;letter-spacing:-.04em;line-height:1.2;}
.battery-reading small {color:var(--muted);font-size:.78rem;}
.battery-track {
    height:8px;background:#d9e8e5;border-radius:999px;overflow:hidden;margin-top:.5rem;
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
@media (max-width:768px) {
    .order-steps-strip {grid-template-columns:1fr;gap:.45rem;}
}
@media (max-width:640px) {
    [data-testid="stMainBlockContainer"], .block-container {padding:4.1rem .9rem 2rem;}
    .hero {margin-top:.25rem;}
    .hero p {font-size:.85rem;}
    .route-line {gap:.55rem;}
    .brand-logo-pill {padding:.28rem .58rem;}
    .brand-logo-pill img {height:36px;max-width:195px;}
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
.st-key-route_selector_card, .st-key-order_map_card, .st-key-menu_section_card,
.st-key-order_settings_card, .st-key-summary_route, .st-key-summary_log,
.st-key-compare_table, .st-key-compare_charts, .st-key-compare_logs,
.route-line, .battery-card, [data-testid="stMetric"] {
    transition: transform .24s cubic-bezier(.22,1,.36,1), box-shadow .24s ease, border-color .24s ease;
}
.st-key-summary_route:hover, .st-key-summary_log:hover,
.st-key-compare_table:hover, .st-key-compare_charts:hover,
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


def fallback_food_svg_uri(bg, accent, dish_kind):
    """Clean illustrated placeholder when a real photo is not yet placed in food_images/."""
    if dish_kind == "noodles":
        art = (
            f'<path d="M128 96 Q134 150 200 150 Q266 150 272 96 Z" fill="{accent}"/>'
            f'<ellipse cx="200" cy="96" rx="72" ry="18" fill="#fff7ed" stroke="{accent}" stroke-width="4"/>'
            '<path d="M150 92 Q175 74 200 90 T250 88" fill="none" stroke="#d97706" stroke-width="6" stroke-linecap="round"/>'
            '<path d="M158 102 Q184 86 210 98 T244 96" fill="none" stroke="#f59e0b" stroke-width="5" stroke-linecap="round"/>'
            '<line x1="215" y1="36" x2="275" y2="70" stroke="#78350f" stroke-width="5" stroke-linecap="round"/>'
            '<line x1="208" y1="48" x2="270" y2="78" stroke="#78350f" stroke-width="5" stroke-linecap="round"/>'
        )
    elif dish_kind == "steak":
        art = (
            '<ellipse cx="200" cy="100" rx="82" ry="50" fill="#ffffff" stroke="#cbd5e1" stroke-width="4"/>'
            f'<ellipse cx="186" cy="96" rx="48" ry="28" fill="{accent}"/>'
            '<line x1="164" y1="84" x2="180" y2="110" stroke="#450a0a" stroke-width="4" stroke-linecap="round"/>'
            '<line x1="184" y1="80" x2="200" y2="108" stroke="#450a0a" stroke-width="4" stroke-linecap="round"/>'
            '<circle cx="244" cy="108" r="14" fill="#f59e0b"/>'
            '<circle cx="238" cy="82" r="11" fill="#16a34a"/>'
        )
    else:
        art = (
            '<ellipse cx="200" cy="102" rx="80" ry="52" fill="#ffffff" stroke="#cbd5e1" stroke-width="4"/>'
            '<ellipse cx="186" cy="98" rx="42" ry="30" fill="#f8fafc" stroke="#e2e8f0" stroke-width="3"/>'
            f'<ellipse cx="236" cy="106" rx="22" ry="15" fill="{accent}"/>'
            '<circle cx="222" cy="78" r="12" fill="#22c55e"/>'
            '<circle cx="152" cy="116" r="10" fill="#f59e0b"/>'
        )

    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 200">'
        '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0%" stop-color="{bg}"/><stop offset="100%" stop-color="#f1f5f9"/>'
        '</linearGradient></defs>'
        '<rect width="400" height="200" fill="url(#g)"/>'
        f'<circle cx="345" cy="35" r="56" fill="{accent}" opacity="0.08"/>'
        f'<circle cx="48" cy="175" r="64" fill="{accent}" opacity="0.07"/>'
        f'{art}</svg>'
    )
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


@st.cache_data(show_spinner=False)
def _encode_image_file(path_str, modified_ns):
    path = Path(path_str)
    ext_mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".jfif": "image/jpeg",
        ".webp": "image/webp",
        ".avif": "image/avif",
        ".svg": "image/svg+xml",
    }
    mime = ext_mime.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "image/jpeg"
    raw = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{raw}"


def _normalize_name(text):
    return "".join(ch for ch in text.lower() if ch.isalnum())


def get_food_image_uri(food_name):
    """Auto-load matching photo from food_images/ (ignores spaces, underscores, case, and supports jfif/avif)."""
    allowed_exts = {".jpg", ".jpeg", ".png", ".webp", ".jfif", ".avif"}
    target_key = _normalize_name(food_name)

    if FOOD_IMAGE_DIR.is_dir():
        for candidate in FOOD_IMAGE_DIR.iterdir():
            if candidate.is_file() and candidate.suffix.lower() in allowed_exts:
                base_name = candidate.name.split(".")[0]
                if _normalize_name(base_name) == target_key:
                    return _encode_image_file(str(candidate), candidate.stat().st_mtime_ns)

    meta = FOOD_CATALOG.get(food_name, {})
    bg, accent, kind = meta.get("style", ("#f3f7f7", "#08786d", "rice"))
    return fallback_food_svg_uri(bg, accent, kind)


def get_logo_uri():
    """Load TARCEats logo first, falling back to TAR UMT logo if not found."""
    allowed_exts = {".png", ".jpg", ".jpeg", ".webp", ".svg", ".jfif", ".avif"}
    search_dirs = (BASE_DIR, BASE_DIR / "assets", BASE_DIR / "images", FOOD_IMAGE_DIR)
    priority_keys = ("tarceats", "logo", "tarumt")

    for key in priority_keys:
        for folder in search_dirs:
            if not folder.is_dir():
                continue
            for candidate in sorted(folder.iterdir()):
                if not candidate.is_file() or candidate.suffix.lower() not in allowed_exts:
                    continue
                stem = _normalize_name(candidate.name.split(".")[0])
                if key in stem:
                    return _encode_image_file(str(candidate), candidate.stat().st_mtime_ns)
    return None


def render_splash_intro(logo_uri):
    """One-time TARCEats splash: step-by-step robot walk + pixel-exact fly to top-right logo."""
    if st.session_state.get("tarceats_splash_done", False) or not logo_uri:
        return
    st.session_state.tarceats_splash_done = True

    st.markdown(
        f"""
        <style>
        .tarc-splash-wrap {{
            position: fixed;
            inset: 0;
            z-index: 999999;
            pointer-events: all;
            animation: splashWrapDone 0.2s ease 4.95s forwards;
        }}
        .tarc-splash-bg {{
            position: fixed;
            inset: 0;
            background: radial-gradient(circle at 50% 45%, #ffffff 0%, #eef6f5 100%);
            animation: splashBgFade 0.9s cubic-bezier(0.4, 0, 0.2, 1) 3.95s forwards;
        }}
        /* Hide real header logo until splash logo lands cleanly on top of it */
        .brand-logo-pill img {{
            opacity: 0;
            animation: realLogoReveal 0.15s ease 4.8s forwards;
        }}
        @keyframes realLogoReveal {{
            to {{ opacity: 1; }}
        }}
        .tarc-splash-stage {{
            position: fixed;
            top: 46vh;
            left: 50vw;
            width: min(720px, 86vw);
            height: calc(min(720px, 86vw) / 3);
            transform: translate(-50%, -50%);
            will-change: top, left, width, height, transform;
            transition:
                top 0.85s cubic-bezier(0.65, 0, 0.35, 1),
                left 0.85s cubic-bezier(0.65, 0, 0.35, 1),
                width 0.85s cubic-bezier(0.65, 0, 0.35, 1),
                height 0.85s cubic-bezier(0.65, 0, 0.35, 1),
                transform 0.85s cubic-bezier(0.65, 0, 0.35, 1);
        }}
        .tarc-splash-layer {{
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
            object-fit: contain;
            pointer-events: none;
            user-select: none;
        }}
        .tarc-splash-robot {{
            clip-path: inset(0 71% 0 0);
            opacity: 0;
            animation: robotWalkSteps 1.45s linear 0.15s forwards;
        }}
        .tarc-splash-text {{
            clip-path: inset(0 71% 0 29%);
            opacity: 0;
            animation: textSweepIn 0.85s cubic-bezier(0.22, 1, 0.36, 1) 1.45s forwards;
        }}
        .tarc-splash-bar {{
            position: fixed;
            top: calc(46vh + min(120px, 14.5vw) + 22px);
            left: 50vw;
            transform: translateX(-50%);
            width: min(260px, 55vw);
            height: 5px;
            border-radius: 999px;
            background: #dceae8;
            overflow: hidden;
            opacity: 0;
            animation:
                barFadeIn 0.35s ease 1.45s forwards,
                barFadeOut 0.25s ease 3.75s forwards;
        }}
        .tarc-splash-bar-fill {{
            width: 0%;
            height: 100%;
            border-radius: inherit;
            background: linear-gradient(90deg, #08786d 0%, #54b8ad 60%, #d78547 100%);
            animation: barFill 2.25s cubic-bezier(0.4, 0, 0.2, 1) 1.5s forwards;
        }}
        @keyframes robotWalkSteps {{
            0%   {{ transform: translateX(-24vw) translateY(0px) rotate(0deg); opacity: 0; }}
            6%   {{ opacity: 1; }}
            9%   {{ transform: translateX(-21.8vw) translateY(-5px) rotate(-3.5deg); }}
            17%  {{ transform: translateX(-19.5vw) translateY(0px) rotate(0deg); }}
            25%  {{ transform: translateX(-17.2vw) translateY(-5px) rotate(3.5deg); }}
            33%  {{ transform: translateX(-15.0vw) translateY(0px) rotate(0deg); }}
            41%  {{ transform: translateX(-12.6vw) translateY(-5px) rotate(-3.5deg); }}
            50%  {{ transform: translateX(-10.2vw) translateY(0px) rotate(0deg); }}
            58%  {{ transform: translateX(-7.8vw) translateY(-5px) rotate(3.5deg); }}
            67%  {{ transform: translateX(-5.4vw) translateY(0px) rotate(0deg); }}
            75%  {{ transform: translateX(-3.2vw) translateY(-4px) rotate(-3deg); }}
            83%  {{ transform: translateX(-1.4vw) translateY(0px) rotate(0deg); }}
            92%  {{ transform: translateX(-0.4vw) translateY(-3px) rotate(2deg); }}
            100% {{ transform: translateX(0) translateY(0px) rotate(0deg); opacity: 1; }}
        }}
        @keyframes textSweepIn {{
            0%   {{ clip-path: inset(0 71% 0 29%); opacity: 0; transform: translateX(-8px); }}
            20%  {{ opacity: 1; }}
            100% {{ clip-path: inset(0 0% 0 29%); opacity: 1; transform: translateX(0); }}
        }}
        @keyframes barFadeIn {{ to {{ opacity: 1; }} }}
        @keyframes barFadeOut {{ to {{ opacity: 0; }} }}
        @keyframes barFill {{ to {{ width: 100%; }} }}
        @keyframes splashBgFade {{
            from {{ opacity: 1; }}
            to   {{ opacity: 0; }}
        }}
        @keyframes splashWrapDone {{
            to {{ opacity: 0; visibility: hidden; pointer-events: none; }}
        }}
        </style>
        <div class="tarc-splash-wrap" aria-hidden="true">
            <div class="tarc-splash-bg"></div>
            <div class="tarc-splash-stage" id="tarc-splash-stage">
                <img class="tarc-splash-layer tarc-splash-robot" src="{logo_uri}" alt="TARCEats Robot"/>
                <img class="tarc-splash-layer tarc-splash-text" src="{logo_uri}" alt="TARCEats"/>
            </div>
            <div class="tarc-splash-bar"><div class="tarc-splash-bar-fill"></div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    components.html(
        """
        <script>
        (function() {
            const doc = window.parent.document;
            setTimeout(() => {
                const stage = doc.getElementById("tarc-splash-stage");
                const target = doc.querySelector(".brand-logo-pill img");
                if (!stage || !target) return;
                const rect = target.getBoundingClientRect();
                if (rect.width > 0 && rect.height > 0) {
                    stage.style.top = rect.top + "px";
                    stage.style.left = rect.left + "px";
                    stage.style.width = rect.width + "px";
                    stage.style.height = rect.height + "px";
                    stage.style.transform = "translate(0, 0)";
                }
            }, 3950);
        })();
        </script>
        """,
        height=0,
    )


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


def select_food_item(item_name):
    st.session_state.selected_food = item_name


def hero(title, description, tag=None):
    badge = f'<span class="hero-tag">{escape(tag)}</span>' if tag else '<span class="hero-tag">RL Autonomous Navigation</span>'
    st.markdown(
        f'<div class="hero">'
        f'<div class="hero-copy">{badge}<h1>{escape(title)}</h1><p>{escape(description)}</p></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def section_heading(container, title, aside="", step=None):
    step_html = f'<span class="step-badge-inline">{escape(step)}</span>' if step else ""
    detail = f'<span class="aside">{escape(aside)}</span>' if aside else ""
    container.markdown(
        f'<div class="section-heading"><h2>{step_html}{escape(title)}</h2>{detail}</div>',
        unsafe_allow_html=True,
    )


def route_strip(container, pickup, destination, extra=""):
    extra_html = f'<div class="route-extra">{escape(extra)}</div>' if extra else ""
    container.markdown(
        f'<div class="route-line">'
        f'<div class="route-end"><span class="route-pin" aria-hidden="true"></span>'
        f'<div><span class="route-label">Pickup</span>'
        f'<strong class="route-value">{escape(pickup)}</strong></div></div>'
        f'<div class="route-arrow" aria-hidden="true">→</div>'
        f'<div class="route-end"><span class="route-pin drop" aria-hidden="true"></span>'
        f'<div><span class="route-label">Destination</span>'
        f'<strong class="route-value">{escape(destination)}</strong></div></div>'
        f'{extra_html}</div>',
        unsafe_allow_html=True,
    )


def render_battery(container, remaining, capacity, heading="Robot Battery"):
    percent = 100 * remaining / capacity
    if not remaining:
        status, tone, color = "Depleted", "critical", "#b42318"
    elif percent <= 20:
        status, tone, color = "Critical", "critical", "#b42318"
    elif percent <= 40:
        status, tone, color = "Low Charge", "low", "#ad6a20"
    else:
        status, tone, color = ("Fully Charged" if remaining == capacity else "Available"), "", "#08786d"

    container.markdown(
        f'<div class="battery-card">'
        f'<div class="battery-heading"><span>{escape(heading)}</span>'
        f'<span class="battery-status {tone}">{status}</span></div>'
        f'<div class="battery-reading"><strong>{remaining} / {capacity} units</strong>'
        f'<small>{percent:.0f}%</small></div>'
        f'<div class="battery-track" role="progressbar" aria-label="{escape(heading)}" '
        f'aria-valuemin="0" aria-valuemax="{capacity}" aria-valuenow="{remaining}">'
        f'<div class="battery-fill" style="width:{percent:.2f}%;background:{color}"></div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )


def render_receipt_card(
    *,
    title,
    subtitle,
    order_id="",
    food,
    price,
    pickup,
    destination,
    model_name,
    score,
    steps,
    battery,
    capacity,
    logo_uri=None,
    is_success=True,
):
    """Thermal POS printer animation: waits 1.5s then prints out a detailed delivery receipt."""
    pct = max(0, min(100, int(round(100 * battery / max(1, capacity)))))
    if pct <= 20:
        bat_color, bat_status = "#b42318", "Critical"
    elif pct <= 40:
        bat_color, bat_status = "#d97706", "Low"
    else:
        bat_color, bat_status = "#08786d", "Healthy"

    badge_bg = "#e6f6f3" if is_success else "#fdecec"
    badge_fg = "#08786d" if is_success else "#b42318"
    score_str = f"{score:+.0f} pts"

    robot_html = ""
    if logo_uri:
        robot_html = (
            f'<div class="rcpt-robot-only">'
            f'<img src="{logo_uri}" alt="TARCEats Robot"/>'
            f'</div>'
        )

    battery_svg = (
        f'<svg width="34" height="18" viewBox="0 0 34 18" fill="none" aria-hidden="true">'
        f'<rect x="1" y="2" width="28" height="14" rx="3.5" stroke="#142c3c" stroke-width="2" fill="#f3f7f7"/>'
        f'<rect x="30" y="6" width="3" height="6" rx="1.2" fill="#142c3c"/>'
        f'<rect x="3.5" y="4.5" width="{23 * pct / 100:.1f}" height="9" rx="1.8" fill="{bat_color}"/>'
        f'</svg>'
    )

    st.markdown(
        f"""
        <style>
        /* Turn the dialog primary button into the app's teal-green style */
        [data-testid="stDialog"] [data-testid="stBaseButton-primary"],
        [role="dialog"] [data-testid="stBaseButton-primary"],
        .st-key-cmp_success_summary button,
        .st-key-success_summary button {{
            background: linear-gradient(180deg, #0b8a7d 0%, #076c62 100%) !important;
            border: 1px solid #076c62 !important;
            border-bottom: 3px solid #044a43 !important;
            color: #ffffff !important;
            border-radius: 11px !important;
            font-weight: 700 !important;
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.24), 0 4px 10px rgba(7, 92, 84, 0.22) !important;
            transition: transform .08s ease, box-shadow .12s ease !important;
        }}
        [data-testid="stDialog"] [data-testid="stBaseButton-primary"]:hover,
        [role="dialog"] [data-testid="stBaseButton-primary"]:hover,
        .st-key-cmp_success_summary button:hover,
        .st-key-success_summary button:hover {{
            background: linear-gradient(180deg, #0d998b 0%, #07756a 100%) !important;
            border-color: #076c62 !important;
            border-bottom-color: #044a43 !important;
            transform: translateY(-1px) !important;
        }}
        [data-testid="stDialog"] [data-testid="stBaseButton-primary"]:active,
        [role="dialog"] [data-testid="stBaseButton-primary"]:active,
        .st-key-cmp_success_summary button:active,
        .st-key-success_summary button:active {{
            transform: translateY(1.5px) !important;
            border-bottom-width: 1px !important;
        }}

        .pos-scene {{
            position: relative;
            padding: 4px 0 8px;
            font-family: Inter, system-ui, sans-serif;
        }}
        .pos-machine {{
            background: linear-gradient(180deg, #173645 0%, #0e2430 100%);
            border: 1px solid #2b5466;
            border-bottom: 4px solid #08151d;
            border-radius: 16px 16px 12px 12px;
            padding: 13px 16px 12px;
            color: #e6f4f1;
            box-shadow: 0 10px 24px rgba(14, 36, 48, 0.24);
            position: relative;
            z-index: 3;
        }}
        .pos-top-bar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 11px;
        }}
        .pos-brand {{
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            color: #9ce5d7;
        }}
        .pos-status {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 0.72rem;
            font-weight: 650;
            color: #d5ebe8;
        }}
        .pos-led {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #34d399;
            box-shadow: 0 0 8px #34d399;
            animation: posLedBlink 0.5s ease-in-out 3;
        }}
        @keyframes posLedBlink {{
            0%, 100% {{ opacity: 1; }}
            50% {{ opacity: 0.25; }}
        }}
        .pos-slot {{
            height: 9px;
            background: #050d12;
            border-radius: 999px;
            box-shadow: inset 0 2px 5px rgba(0, 0, 0, 0.85);
            margin: 0 4px;
        }}
        .rcpt-tray {{
            overflow: hidden;
            margin: -5px 10px 0;
            padding-bottom: 12px;
            position: relative;
            z-index: 2;
        }}
        .rcpt-paper {{
            background: #ffffff;
            color: #142c3c;
            border-left: 1px solid #d7e5e3;
            border-right: 1px solid #d7e5e3;
            padding: 18px 18px 20px;
            box-shadow: 0 10px 22px rgba(20, 44, 60, 0.12);
            position: relative;
            transform: translateY(-102%);
            opacity: 0;
            animation: printReceiptOut 1.3s cubic-bezier(0.22, 1, 0.36, 1) 1.5s forwards;
        }}
        .rcpt-paper::after {{
            content: "";
            position: absolute;
            left: 0;
            right: 0;
            bottom: -7px;
            height: 8px;
            background:
                linear-gradient(-45deg, transparent 5px, #ffffff 0) 0 0 / 10px 8px repeat-x,
                linear-gradient(45deg, transparent 5px, #ffffff 0) 0 0 / 10px 8px repeat-x;
        }}
        @keyframes printReceiptOut {{
            0%   {{ transform: translateY(-102%); opacity: 0; }}
            8%   {{ opacity: 1; }}
            100% {{ transform: translateY(0%); opacity: 1; }}
        }}
        .rcpt-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            padding-bottom: 10px;
            border-bottom: 1.5px dashed #cbdcd9;
        }}
        .rcpt-badge {{
            display: inline-block;
            padding: 3px 9px;
            border-radius: 999px;
            background: {badge_bg};
            color: {badge_fg};
            font-size: 0.72rem;
            font-weight: 750;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        .rcpt-title {{
            font-size: 1.08rem;
            font-weight: 800;
            color: #142c3c;
            margin: 4px 0 2px;
        }}
        .rcpt-sub {{
            font-size: 0.78rem;
            color: #536b78;
        }}
        /* Clean robot only: no box, no border, strictly clipped so zero text peeks out */
        .rcpt-robot-only {{
            width: 58px;
            height: 68px;
            flex: none;
            position: relative;
            overflow: hidden;
            background: transparent;
            border: none;
        }}
        .rcpt-robot-only img {{
            position: absolute;
            height: 82px;
            width: auto;
            max-width: none;
            top: 50%;
            left: -20px;
            transform: translateY(-50%);
            clip-path: inset(0 71.5% 0 0);
            pointer-events: none;
            user-select: none;
        }}
        .rcpt-section {{
            padding: 10px 0;
            border-bottom: 1.5px dashed #cbdcd9;
        }}
        .rcpt-row {{
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 10px;
            font-size: 0.84rem;
            margin: 4px 0;
        }}
        .rcpt-lbl {{ color: #536b78; font-weight: 550; }}
        .rcpt-val {{ color: #142c3c; font-weight: 720; text-align: right; }}
        .rcpt-price {{ color: #08786d; font-weight: 820; font-size: 0.94rem; }}
        .rcpt-metrics {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 8px;
            margin-top: 8px;
        }}
        .rcpt-metric-box {{
            background: #f4faf9;
            border: 1px solid #d8e9e6;
            border-radius: 10px;
            padding: 7px 8px;
            text-align: center;
        }}
        .rcpt-metric-box small {{
            display: block;
            font-size: 0.68rem;
            color: #536b78;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        .rcpt-metric-box strong {{
            display: block;
            font-size: 0.86rem;
            color: #142c3c;
            margin-top: 2px;
            word-break: break-word;
        }}
        .rcpt-battery {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            padding-top: 10px;
        }}
        .rcpt-bat-left {{
            display: flex;
            align-items: center;
            gap: 9px;
        }}
        .rcpt-bat-text strong {{
            display: block;
            font-size: 0.86rem;
            color: #142c3c;
        }}
        .rcpt-bat-text small {{
            font-size: 0.73rem;
            color: #536b78;
        }}
        .rcpt-bat-pill {{
            font-size: 0.72rem;
            font-weight: 750;
            color: {bat_color};
            background: #f2f7f7;
            border: 1px solid #d5e5e3;
            padding: 3px 9px;
            border-radius: 999px;
        }}
        </style>
        <div class="pos-scene">
            <div class="pos-machine">
                <div class="pos-top-bar">
                    <span class="pos-brand">TARCEATS POS · THERMAL</span>
                    <span class="pos-status"><span class="pos-led"></span>PRINTING RECEIPT...</span>
                </div>
                <div class="pos-slot"></div>
            </div>
            <div class="rcpt-tray">
                <div class="rcpt-paper">
                    <div class="rcpt-header">
                        <div>
                            <span class="rcpt-badge">{escape(title)}</span>
                            <div class="rcpt-title">{escape(food)}</div>
                            <div class="rcpt-sub">{escape(subtitle)}</div>
                        </div>
                        {robot_html}
                    </div>
                    <div class="rcpt-section">
                        <div class="rcpt-row">
                            <span class="rcpt-lbl">Order Item</span>
                            <span class="rcpt-val">{escape(food)}</span>
                        </div>
                        <div class="rcpt-row">
                            <span class="rcpt-lbl">Total Paid</span>
                            <span class="rcpt-price">RM {price:.2f}</span>
                        </div>
                        <div class="rcpt-row">
                            <span class="rcpt-lbl">Route</span>
                            <span class="rcpt-val">{escape(pickup)} → {escape(destination)}</span>
                        </div>
                    </div>
                    <div class="rcpt-section">
                        <div class="rcpt-metrics">
                            <div class="rcpt-metric-box">
                                <small>Top Model</small>
                                <strong>{escape(model_name)}</strong>
                            </div>
                            <div class="rcpt-metric-box">
                                <small>Score</small>
                                <strong>{escape(score_str)}</strong>
                            </div>
                            <div class="rcpt-metric-box">
                                <small>Steps</small>
                                <strong>{steps} steps</strong>
                            </div>
                        </div>
                    </div>
                    <div class="rcpt-battery">
                        <div class="rcpt-bat-left">
                            {battery_svg}
                            <div class="rcpt-bat-text">
                                <strong>{battery} / {capacity} units ({pct}%)</strong>
                                <small>Battery remaining at finish</small>
                            </div>
                        </div>
                        <span class="rcpt-bat-pill">{bat_status}</span>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


class CampusA2C(nn.Module):
    """A2C architecture used by the Colab notebook's Part 6 checkpoints."""

    def __init__(self, state_sizes, num_actions, hidden_size):
        super().__init__()
        self.state_sizes = tuple(int(x) for x in state_sizes)
        self.num_actions = int(num_actions)
        offsets = [0, *np.cumsum(self.state_sizes[:-1]).tolist()]
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long))
        width = sum(self.state_sizes)
        self.trunk = nn.Sequential(
            nn.Linear(width, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
        )
        self.actor = nn.Linear(hidden_size, self.num_actions)
        self.critic = nn.Linear(hidden_size, 1)

    def forward(self, states):
        indices = states + self.offsets
        features = self.offsets.new_zeros(
            (states.shape[0], sum(self.state_sizes)), dtype=torch.float32
        )
        features.scatter_(1, indices, 1.0)
        hidden = self.trunk(features)
        return self.actor(hidden), self.critic(hidden).squeeze(-1)


class CampusDQN(nn.Module):
    """DQN architecture used by the Colab notebook's Part 5/6 checkpoints."""

    def __init__(self, state_sizes, num_actions, hidden_size):
        super().__init__()
        self.state_sizes = tuple(int(x) for x in state_sizes)
        self.num_actions = int(num_actions)
        offsets = [0, *np.cumsum(self.state_sizes[:-1]).tolist()]
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long))
        width = sum(self.state_sizes)
        self.network = nn.Sequential(
            nn.Linear(width, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, self.num_actions),
        )

    def forward(self, states):
        indices = states + self.offsets
        features = self.offsets.new_zeros(
            (states.shape[0], sum(self.state_sizes)), dtype=torch.float32
        )
        features.scatter_(1, indices, 1.0)
        return self.network(features)


@st.cache_resource(show_spinner=False)
def load_numpy_model(path, modified_ns):
    """Cache a numeric Q-table until its file is replaced."""
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        with loaded:
            return loaded["table"]
    return loaded


@st.cache_resource(show_spinner=False)
def load_sarsa_model(path, modified_ns):
    """Load the SARSA checkpoint saved by the Colab notebook."""
    with open(path, "rb") as file:
        checkpoint = pickle.load(file)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("q"), dict):
        raise ValueError("SARSA checkpoint must contain a dictionary under key 'q'.")
    return {"kind": "sarsa", "q": checkpoint["q"]}


@st.cache_resource(show_spinner=False)
def load_neural_model(path, modified_ns, model_type):
    """Rebuild a Colab A2C/DQN network from its saved state and metadata."""
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # Support PyTorch versions without weights_only.
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict) or "model_state" not in checkpoint:
        raise ValueError("Checkpoint is missing the Colab 'model_state' entry.")
    try:
        state_sizes = tuple(int(x) for x in checkpoint["state_sizes"])
        num_actions = int(checkpoint["num_actions"])
        hidden_size = int(checkpoint["config"]["hidden_size"])
        if model_type == "a2c_checkpoint":
            network = CampusA2C(state_sizes, num_actions, hidden_size)
        else:
            network = CampusDQN(state_sizes, num_actions, hidden_size)
        network.load_state_dict(checkpoint["model_state"])
        network.eval()
        return {"kind": model_type, "network": network, "state_sizes": state_sizes,
                "num_actions": num_actions}
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"Checkpoint metadata or network weights are incompatible: {exc}") from exc


def model_table(model, env):
    """Load the selected table or neural policy; kept as a wrapper for existing app flow."""
    if model == RANDOM_BASELINE:
        return None

    path = BASE_DIR / MODEL_FILES[model]
    if not path.is_file():
        raise ValueError(f"Place {path.name} next to app.py, or select Random baseline.")
    model_type = MODEL_TYPES[model]
    try:
        if model_type == "q_table":
            policy = load_numpy_model(str(path), path.stat().st_mtime_ns)
            expected_shape = tuple(int(space.n) for space in env.observation_space.spaces) + (
                int(env.action_space.n),
            )
            if policy.shape != expected_shape or policy.dtype.kind not in "fiu":
                raise ValueError(
                    f"{path.name} must contain a numeric Q-table of shape {expected_shape}; "
                    f"found {policy.shape} ({policy.dtype})."
                )
            return policy
        if model_type == "sarsa_pickle":
            policy = load_sarsa_model(str(path), path.stat().st_mtime_ns)
            policy["num_actions"] = int(env.action_space.n)
            return policy

        policy = load_neural_model(str(path), path.stat().st_mtime_ns, model_type)
        expected_state_sizes = tuple(int(space.n) for space in env.observation_space.spaces)
        if policy["state_sizes"] != expected_state_sizes or policy["num_actions"] != int(env.action_space.n):
            raise ValueError(
                f"{path.name} was trained for state sizes {policy['state_sizes']} and "
                f"{policy['num_actions']} actions, but this environment uses "
                f"{expected_state_sizes} and {env.action_space.n} actions."
            )
        return policy
    except (OSError, ValueError, KeyError, EOFError, BadZipFile) as exc:
        raise ValueError(f"Could not load {path.name}: {exc}") from exc


def choose_action(env, state, policy, rng):
    """Choose a legal action using the selected model's native representation."""
    valid = env.valid_actions(state[0])
    if policy is None:
        return rng.choice(valid)

    if isinstance(policy, np.ndarray):
        scores = policy[state][valid]
    elif policy["kind"] == "sarsa":
        row = policy["q"].get(tuple(int(x) for x in state))
        scores = (np.zeros(policy["num_actions"], dtype=np.float32) if row is None else np.asarray(row))[valid]
    else:
        network = policy["network"]
        observation = torch.as_tensor([state], dtype=torch.long)
        with torch.inference_mode():
            output = network(observation)
            scores = (output[0][0] if policy["kind"] == "a2c_checkpoint" else output[0]).numpy()[valid]

    best = np.flatnonzero(scores == np.max(scores))
    if best.size == 0:
        raise ValueError("The policy contains no valid action scores for this state.")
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


def red_pin_icon():
    """Red map destination pin matching the red pin in the route selector."""
    icon = DrawingArea(28, 36, 0, 0)
    icon.add_artist(Polygon([(4.8, 16.5), (23.2, 16.5), (14, 1.5)],
                            fc="#991b1b", ec="#991b1b", lw=1.2))
    icon.add_artist(Circle((14, 21.5), 10.6, fc="#991b1b", ec="white", lw=1.1))
    icon.add_artist(Polygon([(5.8, 16.8), (22.2, 16.8), (14, 3.0)],
                            fc="#dc2626", ec="none"))
    icon.add_artist(Circle((14, 21.5), 9.4, fc="#dc2626", ec="none"))
    icon.add_artist(Circle((14, 21.5), 4.0, fc="white", ec="none"))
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


def draw_map(env, start, target, path, robot_xy, pedestrians=(), cars=(), show_robot=True):
    """Static 2D map for the Order preview showing Robot at Pickup and Red Pin at Destination."""
    fig, ax = plt.subplots(figsize=(10.6, 5.95), facecolor="#f0f7f6")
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

    ax.scatter(*zip(*coords.values()), s=12, c="#50666e", zorder=3)

    # Pickup blue halo + core
    ax.scatter(*coords[start], c="#2563eb", s=420, alpha=0.22, edgecolors="none", zorder=4)
    ax.scatter(*coords[start], c="#2563eb", s=125, edgecolors="white", linewidths=1.8, zorder=4.5)

    # Destination red halo + core
    ax.scatter(*coords[target], c="#dc2626", s=440, alpha=0.22, edgecolors="none", zorder=4)
    ax.scatter(*coords[target], c="#dc2626", s=125, edgecolors="white", linewidths=1.8, zorder=4.5)

    label_outline = [patheffects.withStroke(linewidth=2.8, foreground=ground)]
    offsets = {0: (-10, -18), 1: (0, 14), 2: (-5, 15), 3: (0, -17), 4: (3, 16),
               5: (6, 15), 17: (10, -14), 18: (-2, -15), 19: (9, -12), 26: (-3, 15),
               31: (9, 14), 33: (-12, 17)}
    for node, xy in coords.items():
        name = env.node_names[node]
        icon = waypoint_icon(name, node in env.start_locations)
        if icon is None:
            continue
        dx, dy = offsets.get(node, (4, 15))
        if node not in (start, target):
            place_icon(ax, icon, xy, (dx, dy), 5)
        if "bus stop" in name.lower():
            continue
        align = "right" if xy[0] > 76 else "left"
        horizontal = dx - 15 if align == "right" else dx + 15
        if node == start:
            lbl_color, lbl_weight, lbl_size = "#1d4ed8", "bold", 8.0
            horizontal = -20 if align == "right" else 20
            dy_lbl = -16
        elif node == target:
            lbl_color, lbl_weight, lbl_size = "#b91c1c", "bold", 8.0
            horizontal = -20 if align == "right" else 20
            dy_lbl = -16
        else:
            lbl_color, lbl_weight, lbl_size = "#143c42", "normal", 7.0
            dy_lbl = dy

        label = ax.annotate(
            name, xy, xytext=(horizontal, dy_lbl), textcoords="offset points",
            ha=align, va="center", fontsize=lbl_size,
            fontweight=lbl_weight, color=lbl_color, zorder=6,
        )
        label.set_path_effects(label_outline)

    if show_robot:
        place_icon(ax, robot_icon(), robot_xy, (0, 18), 9)
    place_icon(ax, red_pin_icon(), coords[target], (0, 17), 9.5)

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
        Line2D([], [], marker="o", color="#2563eb", ms=8, ls="", label="Pickup (Robot)"),
        Line2D([], [], marker="v", color="#dc2626", ms=8, ls="", label="Destination Pin"),
        Line2D([], [], color="#64748b", lw=2, label="Covered Path"),
        Line2D([], [], color="#ad7411", lw=2, ls="--", label="Uncovered Path"),
    ]
    if len(trail) > 1:
        legend.insert(0, Line2D([], [], color="#0891b2", lw=3, label="Travelled Route"))
    if pedestrians or cars:
        legend.extend([
            Line2D([], [], marker="$P$", color="#9a5300", ls="", label="Pedestrian"),
            Line2D([], [], marker="$C$", color="#b42318", ls="", label="Car"),
        ])
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, -.02),
              ncol=len(legend), frameon=False, fontsize=8.4)
    ax.set(xlim=(-7, 104), ylim=(0, 106), xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=0.6)
    return fig


def show_map(slot, *args, **kwargs):
    figure = draw_map(*args, **kwargs)
    try:
        slot.pyplot(figure, use_container_width=True)
    finally:
        plt.close(figure)


OUTCOME_LABELS = {
    "goal": "Delivery Completed",
    "ped_collision": "Delivery Failed · Pedestrian Collision",
    "car_collision": "Delivery Failed · Vehicle Collision",
    "battery_depleted": "Delivery Failed · Battery Depleted",
    "timeout": "Delivery Timed Out",
    "wait": "Robot Waited",
    "retreat": "Robot Retreated",
    "invalid": "Invalid Action",
    "sidestep": "Robot Sidestepped",
    "sidestep_failed": "Sidestep Failed",
    "move": "Robot Moved",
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

    TEAL_MAIN = "#08786d"
    TEAL_DEEP = "#113d47"
    TEAL_MINT = "#54b8ad"
    BRONZE = "#b46627"
    WARN_RED = "#a6382c"
    SLATE = "#536b78"
    INK = "#142c3c"

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), facecolor="#ffffff")
    for ax in axes:
        ax.set_facecolor("#fbfdfd")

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

    w = 0.36
    b1 = axes[1].bar(x - w / 2, steps, width=w, label="Steps", color=TEAL_DEEP, edgecolor="#ffffff", linewidth=0.8)
    b2 = axes[1].bar(x + w / 2, energy, width=w, label="Energy Used", color=TEAL_MINT, edgecolor="#ffffff", linewidth=0.8)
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
    st.session_state.campus_finished = True
    finished = st.session_state.campus_result
    st.session_state.campus_success_popup = bool(finished) and finished["outcome"] == "goal"


def mark_compare_finished():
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
            f'Best Performer: {tied[0]}' if len(tied) == 1
            else f'Top Tie: {", ".join(tied)}'
        )
        desc = (
            f'Completed the delivery with {best_res["score"]:+} pts in {len(best_res["records"])} steps '
            f'using {best_energy} battery units under identical campus conditions.'
        )
        tone = ""
    else:
        title = f'No Model Completed This Delivery · Closest: {", ".join(tied)}'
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
        "Download Delivery Log",
        data=pd.DataFrame(result["records"]).to_csv(index=False).encode("utf-8"),
        file_name=f"delivery_log_{model.lower().replace(' ', '_')}.csv",
        mime="text/csv",
        key=key,
        use_container_width=True,
    )


def export_compare_csv(results_dict, env, key):
    df = comparison_dataframe(results_dict, env)
    st.download_button(
        "Download Comparison CSV",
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

if st.session_state.campus_page not in ("order", "tracking", "summary"):
    st.session_state.campus_page = "order"

page = st.session_state.campus_page
mode = st.session_state.campus_mode
mission = st.session_state.campus_mission
result = st.session_state.campus_result
compare_mission = st.session_state.campus_compare_mission
compare_results = st.session_state.campus_compare_results
env = make_env()

has_tracking = (compare_mission is not None) if mode == "compare" else (mission is not None)
has_summary = (compare_results is not None) if mode == "compare" else (result is not None)

logo_uri = get_logo_uri()
render_splash_intro(logo_uri)
logo_inner = (
    f'<img src="{logo_uri}" alt="TARCEats Logo"/>'
    if logo_uri
    else '<span class="brand-logo-fallback">TAR UMT</span>'
)

st.markdown(
    '<div class="app-header">'
    '<div class="app-brand">'
    '<div class="brand-mark" aria-hidden="true">↗</div>'
    '<div><div class="brand-main">TARCEats Campus Delivery</div>'
    '<div class="brand-campus">TAR UMT</div></div>'
    '</div>'
    f'<div class="brand-logo-pill">{logo_inner}</div>'
    '</div>',
    unsafe_allow_html=True,
)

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

import base64
import mimetypes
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
import pickle
import torch
from torch import nn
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


# Place these four final model artifacts next to app.py in the GitHub repository.
# Q-Learning and SARSA are the Part 5 baselines; A2C and DQN are the Part 6 refined models.
MODEL_FILES = {
    "Q-Learning (Baseline)": "qlearn_seed_42.npz",
    "SARSA (Baseline)": "sarsa_seed_42.pkl",
    "A2C (Refined)": "tuned_a2c_seed_42.pt",
    "DQN (Refined)": "tuned_dqn_seed_42.pt",
}
MODEL_TYPES = {
    "Q-Learning (Baseline)": "q_table",
    "SARSA (Baseline)": "sarsa_pickle",
    "A2C (Refined)": "a2c_checkpoint",
    "DQN (Refined)": "dqn_checkpoint",
}
RANDOM_BASELINE = "Random baseline"
ALL_MODELS = [*MODEL_FILES, RANDOM_BASELINE]
BASE_DIR = Path(__file__).resolve().parent
FOOD_IMAGE_DIR = BASE_DIR / "food_images"
PLAYER_HEIGHT = 780

FOOD_CATALOG = {
    # 0: Red Bricks
    "Zhajiangmian": {
        "price": 7.50,
        "desc": "Wheat noodles topped with savoury minced meat bean sauce and fresh cucumber strips.",
        "slug": "zhajiangmian",
        "style": ("#fff7ed", "#9a3412", "noodles"),
    },
    "Nasi Lemak": {
        "price": 6.50,
        "desc": "Fragrant coconut rice with crispy anchovies, peanuts, boiled egg, and sambal.",
        "slug": "nasi_lemak",
        "style": ("#fff7ed", "#c2410c", "rice"),
    },
    "Claypot Rice": {
        "price": 9.00,
        "desc": "Slow-cooked claypot rice with marinated chicken, Chinese sausage, and dark soy glaze.",
        "slug": "claypot_rice",
        "style": ("#fefce8", "#92400e", "rice"),
    },
    # 4: Yum Yum
    "Chicken Rice": {
        "price": 7.50,
        "desc": "Tender roasted chicken over fragrant oil rice with chilli and ginger sauce.",
        "slug": "chicken_rice",
        "style": ("#fefce8", "#ca8a04", "rice"),
    },
    "Wantan Mee": {
        "price": 7.00,
        "desc": "Springy egg noodles tossed in dark soy sauce with char siew and soup wantans.",
        "slug": "wantan_mee",
        "style": ("#fff7ed", "#9a3412", "noodles"),
    },
    "Mixed Rice": {
        "price": 8.00,
        "desc": "Steamed white rice served with your daily pick of homestyle meat and greens.",
        "slug": "mixed_rice",
        "style": ("#ecfdf5", "#047857", "rice"),
    },
    # 16: Clubhouse
    "Thai Fried Rice": {
        "price": 8.50,
        "desc": "Wok-fried rice with aromatic basil, sweet chilli paste, egg, and fresh lime.",
        "slug": "thai_fried_rice",
        "style": ("#fefce8", "#b45309", "rice"),
    },
    "Chicken Chop Rice": {
        "price": 10.50,
        "desc": "Crispy pan-seared chicken chop served over warm rice with black pepper gravy.",
        "slug": "chicken_chop_rice",
        "style": ("#fef2f2", "#991b1b", "steak"),
    },
    "Curry Chicken Wantan Mee": {
        "price": 8.50,
        "desc": "Springy wantan noodles drenched in rich spiced curry gravy with tender chicken.",
        "slug": "curry_chicken_wantan_mee",
        "style": ("#fff7ed", "#c2410c", "noodles"),
    },
    # 22: FM (CITC)
    "Fish and Chips": {
        "price": 12.90,
        "desc": "Golden battered fish fillet paired with crispy fries, coleslaw, and tartar dip.",
        "slug": "fish_and_chips",
        "style": ("#fefce8", "#b45309", "steak"),
    },
    "Nasi Lemak Ayam Rendang": {
        "price": 9.50,
        "desc": "Coconut rice served with slow-simmered spiced chicken rendang, egg, and sambal.",
        "slug": "nasi_lemak_ayam_rendang",
        "style": ("#fef2f2", "#b91c1c", "rice"),
    },
    "Carbonara": {
        "price": 11.50,
        "desc": "Creamy parmesan spaghetti tossed with sautéed mushrooms, turkey ham, and herbs.",
        "slug": "carbonara",
        "style": ("#fefce8", "#a16207", "noodles"),
    },
    # 30: Casaurina Cafe
    "Fried Kuey Teow": {
        "price": 8.00,
        "desc": "Smoky wok-fried flat rice noodles with prawns, egg, bean sprouts, and chives.",
        "slug": "fried_kuey_teow",
        "style": ("#fff7ed", "#9a3412", "noodles"),
    },
    "Prawn Noodles": {
        "price": 8.50,
        "desc": "Rich prawn-simmered broth with yellow noodles, fresh prawns, kangkung, and egg.",
        "slug": "prawn_noodles",
        "style": ("#fef2f2", "#c2410c", "noodles"),
    },
}

st.set_page_config(page_title="TARCEats · TAR UMT Campus Delivery", page_icon="🤖", layout="wide")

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
.st-key-route_selector_card, .st-key-order_map_card, .st-key-menu_section_card,
.st-key-order_settings_card, .st-key-tracking_map, .st-key-tracking_status,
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
.app-header {
    display:flex;
    align-items:center;
    justify-content:space-between;
    gap:1rem;
    padding:.1rem 0 .45rem;
}
.app-brand {display:flex;align-items:center;gap:.72rem;}
.brand-mark {
    display:grid;place-content:center;width:37px;height:37px;flex:none;border-radius:11px;
    background:linear-gradient(180deg, #0e8d7f 0%, #08685e 100%);
    border-bottom:3px solid #04463f;
    box-shadow:inset 0 1px 0 rgba(255,255,255,.25), 0 4px 10px rgba(8, 104, 94, .24);
    color:#fff;font-size:1.15rem;font-weight:800;
}
.brand-main {color:#162e3e;font-weight:770;line-height:1.15;font-size:1.04rem;}
.brand-campus {color:#536b78;font-size:.75rem;}
.brand-logo-pill {
    display:flex;
    align-items:center;
    justify-content:center;
    background:transparent;
    border:none;
    border-radius:0;
    padding:0;
    box-shadow:none;
    transition:transform .2s ease, opacity .2s ease;
}
.brand-logo-pill:hover {
    transform:translateY(-1px);
    opacity:.92;
}
.brand-logo-pill img {
    height: 56px;
    width: auto;
    max-width: 320px;
    object-fit: contain;
    display: block;
}
.brand-logo-fallback {
    font-size:.8rem;
    font-weight:750;
    color:var(--ink);
    letter-spacing:.04em;
    padding:.18rem .2rem;
}
.hero {
    position:relative;overflow:hidden;isolation:isolate;margin:.5rem 0 .85rem;
    padding:clamp(1.25rem,2.5vw,1.95rem);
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
    margin:.32rem 0 .32rem;padding:0;color:#fff!important;
    font-weight:760;font-size:clamp(1.75rem,3.6vw,2.65rem);line-height:1.1;letter-spacing:-.04em;
}
.hero p {margin:0;color:#d5ebe8;max-width:56ch;font-size:.95rem;line-height:1.5;}
.hero-tag {
    display:inline-block;padding:.24rem .68rem;border-radius:999px;
    background:rgba(255,255,255,.08);border:1px solid rgba(145,212,197,.45);
    color:#e6f7f3;font-size:.73rem;font-weight:650;letter-spacing:.02em;
}

/* 3-Step Flow Indicator Bar */
.order-steps-strip {
    display:grid;
    grid-template-columns:repeat(3, minmax(0, 1fr));
    gap:.65rem;
    margin:0 0 .9rem;
}
.order-step-pill {
    display:flex;
    align-items:center;
    gap:.65rem;
    background:linear-gradient(180deg, #ffffff 0%, #f4faf9 100%);
    border:1px solid #d1e3e0;
    border-bottom:3px solid #bdd5d1;
    border-radius:14px;
    padding:.6rem .85rem;
    box-shadow:inset 0 1px 0 #ffffff, 0 4px 10px rgba(20, 44, 60, 0.05);
}
.step-num {
    width:26px;height:26px;flex:none;border-radius:8px;
    display:grid;place-content:center;
    background:linear-gradient(180deg, #0b8a7d 0%, #076c62 100%);
    color:#ffffff;font-size:.75rem;font-weight:800;
}
.step-meta strong {display:block;font-size:.82rem;font-weight:750;color:var(--ink);line-height:1.2;}
.step-meta span {display:block;font-size:.72rem;color:var(--muted);line-height:1.25;margin-top:1px;}

.section-heading {display:flex;align-items:baseline;justify-content:space-between;gap:.6rem;margin-bottom:.42rem;flex-wrap:wrap;}
.section-heading h2 {
    margin:0;padding:0;color:var(--ink);font-size:1.1rem;letter-spacing:-.025em;font-weight:740;
}
.section-heading .aside {color:var(--muted);font-size:.77rem;}
.step-badge-inline {
    display:inline-flex;align-items:center;justify-content:center;
    padding:2px 8px;border-radius:999px;margin-right:6px;
    background:#e3f5f2;color:#075c54;font-size:.7rem;font-weight:800;
    vertical-align:middle;letter-spacing:.03em;
}

/* Grab / Maps-style stacked route selector */
.route-icon-cell {
    display:flex;align-items:center;justify-content:center;height:40px;
}
.pickup-halo {
    width:24px;height:24px;border-radius:50%;
    background:rgba(37, 99, 235, 0.16);
    display:flex;align-items:center;justify-content:center;
}
.pickup-core {
    width:11px;height:11px;border-radius:50%;
    background:#2563eb;border:2px solid #ffffff;
    box-shadow:0 1px 4px rgba(37, 99, 235, 0.45);
}
.route-dots-cell {
    display:flex;flex-direction:column;align-items:center;justify-content:center;
    gap:3.5px;height:18px;
}
.route-dots-cell span {
    width:3.5px;height:3.5px;border-radius:50%;background:#94a3b8;display:block;
}
.route-divider-line {
    height:1px;background:#dce8e8;width:100%;margin:7px 0;
}
.route-field-label {
    font-size:.71rem;font-weight:750;text-transform:uppercase;letter-spacing:.05em;
    color:var(--muted);margin-bottom:.12rem;
}
.route-field-label.pickup {color:#2563eb;}
.route-field-label.dropoff {color:#dc2626;}
.soft-divider {
    height:1px;background:#e1eeec;width:100%;margin:.7rem 0 .65rem;
}

/* Clickable Full-Card Food Menu (no separate button below) */
[class*="st-key-food_slot_"] {
    position:relative!important;
    gap:0!important;
}
[class*="st-key-food_slot_"] > div[data-testid="stVerticalBlock"] {
    position:relative!important;
    gap:0!important;
}
[class*="st-key-food_slot_"] [class*="st-key-pick_food_"] {
    position:absolute!important;
    inset:0!important;
    width:100%!important;
    height:100%!important;
    z-index:20!important;
    margin:0!important;
    padding:0!important;
}
[class*="st-key-food_slot_"] [class*="st-key-pick_food_"] [data-testid="stButton"],
[class*="st-key-food_slot_"] [class*="st-key-pick_food_"] button {
    width:100%!important;
    height:100%!important;
    min-height:100%!important;
    opacity:0!important;
    cursor:pointer!important;
    border:none!important;
    background:transparent!important;
    box-shadow:none!important;
    padding:0!important;
    margin:0!important;
}
.menu-card {
    background:#ffffff;
    border:1.5px solid #d5e5e3;
    border-radius:16px;
    overflow:hidden;
    margin:0;
    box-shadow:0 4px 12px rgba(20, 44, 60, 0.05);
    transition:transform .2s ease, border-color .2s ease, box-shadow .2s ease;
    position:relative;
}
[class*="st-key-food_slot_"]:hover .menu-card {
    transform:translateY(-3px);
    border-color:#68b8ac;
    box-shadow:0 12px 24px rgba(20, 44, 60, 0.12);
}
[class*="st-key-food_slot_"]:has(button:focus-visible) .menu-card {
    outline:3px solid #54b8ad;
    outline-offset:2px;
}
.menu-card.selected {
    border:2.5px solid #08786d;
    background:linear-gradient(180deg, #ffffff 0%, #f1fbf9 100%);
    box-shadow:0 12px 26px rgba(8, 120, 109, 0.20);
}
.menu-selected-tag {
    position:absolute;
    top:10px;
    right:10px;
    z-index:5;
    padding:4px 10px;
    border-radius:999px;
    background:linear-gradient(180deg, #0b8a7d 0%, #076c62 100%);
    color:#ffffff;
    font-size:.72rem;
    font-weight:760;
    letter-spacing:.02em;
    box-shadow:0 4px 10px rgba(7, 92, 84, 0.32);
}
/* Uniform fixed-size photo box: auto-crops any image cleanly without stretching */
.menu-thumb-wrap {
    width: 100%;
    aspect-ratio: 4 / 3;
    overflow: hidden;
    background: #eef5f4;
    position: relative;
}
.menu-thumb-wrap img {
    width:100%;
    height:100%;
    object-fit:cover;
    object-position:center;
    display:block;
    transition:transform .35s ease;
}
[class*="st-key-food_slot_"]:hover .menu-thumb-wrap img {
    transform:scale(1.04);
}
.menu-body {
    padding:.85rem .95rem .95rem;
}
.menu-title-row {
    display:flex;
    align-items:flex-start;
    justify-content:space-between;
    gap:.6rem;
    min-height:2.45rem;
}
.menu-name {
    font-size:.98rem;
    font-weight:760;
    color:var(--ink);
    line-height:1.25;
}
.menu-price {
    font-size:.98rem;
    font-weight:820;
    color:#08786d;
    white-space:nowrap;
}
.menu-desc {
    margin-top:.28rem;
    font-size:.81rem;
    line-height:1.45;
    color:var(--muted);
    min-height:2.35rem;
    display:-webkit-box;
    -webkit-line-clamp:2;
    -webkit-box-orient:vertical;
    overflow:hidden;
}

/* Tactile Checkout Summary Card inside Dispatch Dock */
.checkout-dock-card {
    background:linear-gradient(180deg, #f3faf9 0%, #e6f4f1 100%);
    border:1px solid #c7e0dc;
    border-bottom:3px solid #aecfc9;
    border-radius:15px;
    padding:.9rem 1rem;
    margin-bottom:.75rem;
    box-shadow:inset 0 1px 0 #ffffff, 0 5px 14px rgba(20, 44, 60, 0.06);
}
.checkout-top {
    display:flex;
    align-items:center;
    gap:.8rem;
    padding-bottom:.7rem;
    border-bottom:1px dashed #bdd7d2;
}
.checkout-thumb {
    width:54px;height:54px;flex:none;border-radius:11px;overflow:hidden;
    border:1.5px solid #ffffff;box-shadow:0 3px 8px rgba(20, 44, 60, 0.12);
    background:#ffffff;
}
.checkout-thumb img {width:100%;height:100%;object-fit:cover;display:block;}
.checkout-item-label {font-size:.69rem;font-weight:750;text-transform:uppercase;color:var(--muted);letter-spacing:.05em;}
.checkout-item-val {font-size:.96rem;font-weight:780;color:var(--ink);line-height:1.25;margin-top:1px;}
.checkout-sub {font-size:.77rem;color:var(--muted);margin-top:2px;}
.checkout-price {margin-left:auto;font-size:1.22rem;font-weight:840;color:#08786d;white-space:nowrap;}
.checkout-chips {
    display:flex;flex-wrap:wrap;gap:.4rem;padding-top:.65rem;
}
.checkout-chip {
    display:inline-flex;align-items:center;gap:4px;
    padding:3px 9px;border-radius:999px;
    background:#ffffff;border:1px solid #cfe3df;
    font-size:.73rem;font-weight:650;color:#274654;
}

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
.route-pin {width:9px;height:9px;border-radius:50%;background:#2563eb;flex:none;}
.route-pin.drop {background:#dc2626;}
.route-arrow {color:#65828b;font-size:1rem;}
.battery-card {
    background:linear-gradient(180deg, #f6fbfa 0%, #e9f4f2 100%);
    border:1px solid #cfe3df; border-bottom:3px solid #b5d2cd;
    border-radius:14px; padding:.82rem .95rem; color:var(--ink);
    box-shadow:inset 0 1px 0 #ffffff, 0 6px 14px rgba(20, 44, 60, 0.07);
}
.battery-heading {display:flex;align-items:center;justify-content:space-between;gap:.55rem;}
.battery-heading span {font-size:.83rem;font-weight:720;}
.battery-status {
    padding:.16rem .46rem;border-radius:999px;background:#dfefec;font-size:.7rem;font-weight:700;
}
.battery-status.low {background:#f8ebd7;color:#815411;}
.battery-status.critical {background:#fae2dd;color:#9a352a;}
.battery-reading {display:flex;align-items:baseline;justify-content:space-between;margin-top:.32rem;}
.battery-reading strong {font-size:1.38rem;letter-spacing:-.04em;line-height:1.2;}
.battery-reading small {color:var(--muted);font-size:.78rem;}
.battery-track {
    height:8px;background:#d9e8e5;border-radius:999px;overflow:hidden;margin-top:.5rem;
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
@media (max-width:768px) {
    .order-steps-strip {grid-template-columns:1fr;gap:.45rem;}
}
@media (max-width:640px) {
    [data-testid="stMainBlockContainer"], .block-container {padding:4.1rem .9rem 2rem;}
    .hero {margin-top:.25rem;}
    .hero p {font-size:.85rem;}
    .route-line {gap:.55rem;}
    .brand-logo-pill {padding:.28rem .58rem;}
    .brand-logo-pill img {height:36px;max-width:195px;}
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
.st-key-route_selector_card, .st-key-order_map_card, .st-key-menu_section_card,
.st-key-order_settings_card, .st-key-summary_route, .st-key-summary_log,
.st-key-compare_table, .st-key-compare_charts, .st-key-compare_logs,
.route-line, .battery-card, [data-testid="stMetric"] {
    transition: transform .24s cubic-bezier(.22,1,.36,1), box-shadow .24s ease, border-color .24s ease;
}
.st-key-summary_route:hover, .st-key-summary_log:hover,
.st-key-compare_table:hover, .st-key-compare_charts:hover,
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


def fallback_food_svg_uri(bg, accent, dish_kind):
    """Clean illustrated placeholder when a real photo is not yet placed in food_images/."""
    if dish_kind == "noodles":
        art = (
            f'<path d="M128 96 Q134 150 200 150 Q266 150 272 96 Z" fill="{accent}"/>'
            f'<ellipse cx="200" cy="96" rx="72" ry="18" fill="#fff7ed" stroke="{accent}" stroke-width="4"/>'
            '<path d="M150 92 Q175 74 200 90 T250 88" fill="none" stroke="#d97706" stroke-width="6" stroke-linecap="round"/>'
            '<path d="M158 102 Q184 86 210 98 T244 96" fill="none" stroke="#f59e0b" stroke-width="5" stroke-linecap="round"/>'
            '<line x1="215" y1="36" x2="275" y2="70" stroke="#78350f" stroke-width="5" stroke-linecap="round"/>'
            '<line x1="208" y1="48" x2="270" y2="78" stroke="#78350f" stroke-width="5" stroke-linecap="round"/>'
        )
    elif dish_kind == "steak":
        art = (
            '<ellipse cx="200" cy="100" rx="82" ry="50" fill="#ffffff" stroke="#cbd5e1" stroke-width="4"/>'
            f'<ellipse cx="186" cy="96" rx="48" ry="28" fill="{accent}"/>'
            '<line x1="164" y1="84" x2="180" y2="110" stroke="#450a0a" stroke-width="4" stroke-linecap="round"/>'
            '<line x1="184" y1="80" x2="200" y2="108" stroke="#450a0a" stroke-width="4" stroke-linecap="round"/>'
            '<circle cx="244" cy="108" r="14" fill="#f59e0b"/>'
            '<circle cx="238" cy="82" r="11" fill="#16a34a"/>'
        )
    else:
        art = (
            '<ellipse cx="200" cy="102" rx="80" ry="52" fill="#ffffff" stroke="#cbd5e1" stroke-width="4"/>'
            '<ellipse cx="186" cy="98" rx="42" ry="30" fill="#f8fafc" stroke="#e2e8f0" stroke-width="3"/>'
            f'<ellipse cx="236" cy="106" rx="22" ry="15" fill="{accent}"/>'
            '<circle cx="222" cy="78" r="12" fill="#22c55e"/>'
            '<circle cx="152" cy="116" r="10" fill="#f59e0b"/>'
        )

    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 200">'
        '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0%" stop-color="{bg}"/><stop offset="100%" stop-color="#f1f5f9"/>'
        '</linearGradient></defs>'
        '<rect width="400" height="200" fill="url(#g)"/>'
        f'<circle cx="345" cy="35" r="56" fill="{accent}" opacity="0.08"/>'
        f'<circle cx="48" cy="175" r="64" fill="{accent}" opacity="0.07"/>'
        f'{art}</svg>'
    )
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


@st.cache_data(show_spinner=False)
def _encode_image_file(path_str, modified_ns):
    path = Path(path_str)
    ext_mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".jfif": "image/jpeg",
        ".webp": "image/webp",
        ".avif": "image/avif",
        ".svg": "image/svg+xml",
    }
    mime = ext_mime.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "image/jpeg"
    raw = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{raw}"


def _normalize_name(text):
    return "".join(ch for ch in text.lower() if ch.isalnum())


def get_food_image_uri(food_name):
    """Auto-load matching photo from food_images/ (ignores spaces, underscores, case, and supports jfif/avif)."""
    allowed_exts = {".jpg", ".jpeg", ".png", ".webp", ".jfif", ".avif"}
    target_key = _normalize_name(food_name)

    if FOOD_IMAGE_DIR.is_dir():
        for candidate in FOOD_IMAGE_DIR.iterdir():
            if candidate.is_file() and candidate.suffix.lower() in allowed_exts:
                base_name = candidate.name.split(".")[0]
                if _normalize_name(base_name) == target_key:
                    return _encode_image_file(str(candidate), candidate.stat().st_mtime_ns)

    meta = FOOD_CATALOG.get(food_name, {})
    bg, accent, kind = meta.get("style", ("#f3f7f7", "#08786d", "rice"))
    return fallback_food_svg_uri(bg, accent, kind)


def get_logo_uri():
    """Load TARCEats logo first, falling back to TAR UMT logo if not found."""
    allowed_exts = {".png", ".jpg", ".jpeg", ".webp", ".svg", ".jfif", ".avif"}
    search_dirs = (BASE_DIR, BASE_DIR / "assets", BASE_DIR / "images", FOOD_IMAGE_DIR)
    priority_keys = ("tarceats", "logo", "tarumt")

    for key in priority_keys:
        for folder in search_dirs:
            if not folder.is_dir():
                continue
            for candidate in sorted(folder.iterdir()):
                if not candidate.is_file() or candidate.suffix.lower() not in allowed_exts:
                    continue
                stem = _normalize_name(candidate.name.split(".")[0])
                if key in stem:
                    return _encode_image_file(str(candidate), candidate.stat().st_mtime_ns)
    return None


def render_splash_intro(logo_uri):
    """One-time TARCEats splash: step-by-step robot walk + pixel-exact fly to top-right logo."""
    if st.session_state.get("tarceats_splash_done", False) or not logo_uri:
        return
    st.session_state.tarceats_splash_done = True

    st.markdown(
        f"""
        <style>
        .tarc-splash-wrap {{
            position: fixed;
            inset: 0;
            z-index: 999999;
            pointer-events: all;
            animation: splashWrapDone 0.2s ease 4.95s forwards;
        }}
        .tarc-splash-bg {{
            position: fixed;
            inset: 0;
            background: radial-gradient(circle at 50% 45%, #ffffff 0%, #eef6f5 100%);
            animation: splashBgFade 0.9s cubic-bezier(0.4, 0, 0.2, 1) 3.95s forwards;
        }}
        /* Hide real header logo until splash logo lands cleanly on top of it */
        .brand-logo-pill img {{
            opacity: 0;
            animation: realLogoReveal 0.15s ease 4.8s forwards;
        }}
        @keyframes realLogoReveal {{
            to {{ opacity: 1; }}
        }}
        .tarc-splash-stage {{
            position: fixed;
            top: 46vh;
            left: 50vw;
            width: min(720px, 86vw);
            height: calc(min(720px, 86vw) / 3);
            transform: translate(-50%, -50%);
            will-change: top, left, width, height, transform;
            transition:
                top 0.85s cubic-bezier(0.65, 0, 0.35, 1),
                left 0.85s cubic-bezier(0.65, 0, 0.35, 1),
                width 0.85s cubic-bezier(0.65, 0, 0.35, 1),
                height 0.85s cubic-bezier(0.65, 0, 0.35, 1),
                transform 0.85s cubic-bezier(0.65, 0, 0.35, 1);
        }}
        .tarc-splash-layer {{
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
            object-fit: contain;
            pointer-events: none;
            user-select: none;
        }}
        .tarc-splash-robot {{
            clip-path: inset(0 71% 0 0);
            opacity: 0;
            animation: robotWalkSteps 1.45s linear 0.15s forwards;
        }}
        .tarc-splash-text {{
            clip-path: inset(0 71% 0 29%);
            opacity: 0;
            animation: textSweepIn 0.85s cubic-bezier(0.22, 1, 0.36, 1) 1.45s forwards;
        }}
        .tarc-splash-bar {{
            position: fixed;
            top: calc(46vh + min(120px, 14.5vw) + 22px);
            left: 50vw;
            transform: translateX(-50%);
            width: min(260px, 55vw);
            height: 5px;
            border-radius: 999px;
            background: #dceae8;
            overflow: hidden;
            opacity: 0;
            animation:
                barFadeIn 0.35s ease 1.45s forwards,
                barFadeOut 0.25s ease 3.75s forwards;
        }}
        .tarc-splash-bar-fill {{
            width: 0%;
            height: 100%;
            border-radius: inherit;
            background: linear-gradient(90deg, #08786d 0%, #54b8ad 60%, #d78547 100%);
            animation: barFill 2.25s cubic-bezier(0.4, 0, 0.2, 1) 1.5s forwards;
        }}
        @keyframes robotWalkSteps {{
            0%   {{ transform: translateX(-24vw) translateY(0px) rotate(0deg); opacity: 0; }}
            6%   {{ opacity: 1; }}
            9%   {{ transform: translateX(-21.8vw) translateY(-5px) rotate(-3.5deg); }}
            17%  {{ transform: translateX(-19.5vw) translateY(0px) rotate(0deg); }}
            25%  {{ transform: translateX(-17.2vw) translateY(-5px) rotate(3.5deg); }}
            33%  {{ transform: translateX(-15.0vw) translateY(0px) rotate(0deg); }}
            41%  {{ transform: translateX(-12.6vw) translateY(-5px) rotate(-3.5deg); }}
            50%  {{ transform: translateX(-10.2vw) translateY(0px) rotate(0deg); }}
            58%  {{ transform: translateX(-7.8vw) translateY(-5px) rotate(3.5deg); }}
            67%  {{ transform: translateX(-5.4vw) translateY(0px) rotate(0deg); }}
            75%  {{ transform: translateX(-3.2vw) translateY(-4px) rotate(-3deg); }}
            83%  {{ transform: translateX(-1.4vw) translateY(0px) rotate(0deg); }}
            92%  {{ transform: translateX(-0.4vw) translateY(-3px) rotate(2deg); }}
            100% {{ transform: translateX(0) translateY(0px) rotate(0deg); opacity: 1; }}
        }}
        @keyframes textSweepIn {{
            0%   {{ clip-path: inset(0 71% 0 29%); opacity: 0; transform: translateX(-8px); }}
            20%  {{ opacity: 1; }}
            100% {{ clip-path: inset(0 0% 0 29%); opacity: 1; transform: translateX(0); }}
        }}
        @keyframes barFadeIn {{ to {{ opacity: 1; }} }}
        @keyframes barFadeOut {{ to {{ opacity: 0; }} }}
        @keyframes barFill {{ to {{ width: 100%; }} }}
        @keyframes splashBgFade {{
            from {{ opacity: 1; }}
            to   {{ opacity: 0; }}
        }}
        @keyframes splashWrapDone {{
            to {{ opacity: 0; visibility: hidden; pointer-events: none; }}
        }}
        </style>
        <div class="tarc-splash-wrap" aria-hidden="true">
            <div class="tarc-splash-bg"></div>
            <div class="tarc-splash-stage" id="tarc-splash-stage">
                <img class="tarc-splash-layer tarc-splash-robot" src="{logo_uri}" alt="TARCEats Robot"/>
                <img class="tarc-splash-layer tarc-splash-text" src="{logo_uri}" alt="TARCEats"/>
            </div>
            <div class="tarc-splash-bar"><div class="tarc-splash-bar-fill"></div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    components.html(
        """
        <script>
        (function() {
            const doc = window.parent.document;
            setTimeout(() => {
                const stage = doc.getElementById("tarc-splash-stage");
                const target = doc.querySelector(".brand-logo-pill img");
                if (!stage || !target) return;
                const rect = target.getBoundingClientRect();
                if (rect.width > 0 && rect.height > 0) {
                    stage.style.top = rect.top + "px";
                    stage.style.left = rect.left + "px";
                    stage.style.width = rect.width + "px";
                    stage.style.height = rect.height + "px";
                    stage.style.transform = "translate(0, 0)";
                }
            }, 3950);
        })();
        </script>
        """,
        height=0,
    )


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


def select_food_item(item_name):
    st.session_state.selected_food = item_name


def hero(title, description, tag=None):
    badge = f'<span class="hero-tag">{escape(tag)}</span>' if tag else '<span class="hero-tag">RL Autonomous Navigation</span>'
    st.markdown(
        f'<div class="hero">'
        f'<div class="hero-copy">{badge}<h1>{escape(title)}</h1><p>{escape(description)}</p></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def section_heading(container, title, aside="", step=None):
    step_html = f'<span class="step-badge-inline">{escape(step)}</span>' if step else ""
    detail = f'<span class="aside">{escape(aside)}</span>' if aside else ""
    container.markdown(
        f'<div class="section-heading"><h2>{step_html}{escape(title)}</h2>{detail}</div>',
        unsafe_allow_html=True,
    )


def route_strip(container, pickup, destination, extra=""):
    extra_html = f'<div class="route-extra">{escape(extra)}</div>' if extra else ""
    container.markdown(
        f'<div class="route-line">'
        f'<div class="route-end"><span class="route-pin" aria-hidden="true"></span>'
        f'<div><span class="route-label">Pickup</span>'
        f'<strong class="route-value">{escape(pickup)}</strong></div></div>'
        f'<div class="route-arrow" aria-hidden="true">→</div>'
        f'<div class="route-end"><span class="route-pin drop" aria-hidden="true"></span>'
        f'<div><span class="route-label">Destination</span>'
        f'<strong class="route-value">{escape(destination)}</strong></div></div>'
        f'{extra_html}</div>',
        unsafe_allow_html=True,
    )


def render_battery(container, remaining, capacity, heading="Robot Battery"):
    percent = 100 * remaining / capacity
    if not remaining:
        status, tone, color = "Depleted", "critical", "#b42318"
    elif percent <= 20:
        status, tone, color = "Critical", "critical", "#b42318"
    elif percent <= 40:
        status, tone, color = "Low Charge", "low", "#ad6a20"
    else:
        status, tone, color = ("Fully Charged" if remaining == capacity else "Available"), "", "#08786d"

    container.markdown(
        f'<div class="battery-card">'
        f'<div class="battery-heading"><span>{escape(heading)}</span>'
        f'<span class="battery-status {tone}">{status}</span></div>'
        f'<div class="battery-reading"><strong>{remaining} / {capacity} units</strong>'
        f'<small>{percent:.0f}%</small></div>'
        f'<div class="battery-track" role="progressbar" aria-label="{escape(heading)}" '
        f'aria-valuemin="0" aria-valuemax="{capacity}" aria-valuenow="{remaining}">'
        f'<div class="battery-fill" style="width:{percent:.2f}%;background:{color}"></div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )


def render_receipt_card(
    *,
    title,
    subtitle,
    order_id="",
    food,
    price,
    pickup,
    destination,
    model_name,
    score,
    steps,
    battery,
    capacity,
    logo_uri=None,
    is_success=True,
):
    """Thermal POS printer animation: waits 1.5s then prints out a detailed delivery receipt."""
    pct = max(0, min(100, int(round(100 * battery / max(1, capacity)))))
    if pct <= 20:
        bat_color, bat_status = "#b42318", "Critical"
    elif pct <= 40:
        bat_color, bat_status = "#d97706", "Low"
    else:
        bat_color, bat_status = "#08786d", "Healthy"

    badge_bg = "#e6f6f3" if is_success else "#fdecec"
    badge_fg = "#08786d" if is_success else "#b42318"
    score_str = f"{score:+.0f} pts"

    robot_html = ""
    if logo_uri:
        robot_html = (
            f'<div class="rcpt-robot-only">'
            f'<img src="{logo_uri}" alt="TARCEats Robot"/>'
            f'</div>'
        )

    battery_svg = (
        f'<svg width="34" height="18" viewBox="0 0 34 18" fill="none" aria-hidden="true">'
        f'<rect x="1" y="2" width="28" height="14" rx="3.5" stroke="#142c3c" stroke-width="2" fill="#f3f7f7"/>'
        f'<rect x="30" y="6" width="3" height="6" rx="1.2" fill="#142c3c"/>'
        f'<rect x="3.5" y="4.5" width="{23 * pct / 100:.1f}" height="9" rx="1.8" fill="{bat_color}"/>'
        f'</svg>'
    )

    st.markdown(
        f"""
        <style>
        /* Turn the dialog primary button into the app's teal-green style */
        [data-testid="stDialog"] [data-testid="stBaseButton-primary"],
        [role="dialog"] [data-testid="stBaseButton-primary"],
        .st-key-cmp_success_summary button,
        .st-key-success_summary button {{
            background: linear-gradient(180deg, #0b8a7d 0%, #076c62 100%) !important;
            border: 1px solid #076c62 !important;
            border-bottom: 3px solid #044a43 !important;
            color: #ffffff !important;
            border-radius: 11px !important;
            font-weight: 700 !important;
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.24), 0 4px 10px rgba(7, 92, 84, 0.22) !important;
            transition: transform .08s ease, box-shadow .12s ease !important;
        }}
        [data-testid="stDialog"] [data-testid="stBaseButton-primary"]:hover,
        [role="dialog"] [data-testid="stBaseButton-primary"]:hover,
        .st-key-cmp_success_summary button:hover,
        .st-key-success_summary button:hover {{
            background: linear-gradient(180deg, #0d998b 0%, #07756a 100%) !important;
            border-color: #076c62 !important;
            border-bottom-color: #044a43 !important;
            transform: translateY(-1px) !important;
        }}
        [data-testid="stDialog"] [data-testid="stBaseButton-primary"]:active,
        [role="dialog"] [data-testid="stBaseButton-primary"]:active,
        .st-key-cmp_success_summary button:active,
        .st-key-success_summary button:active {{
            transform: translateY(1.5px) !important;
            border-bottom-width: 1px !important;
        }}

        .pos-scene {{
            position: relative;
            padding: 4px 0 8px;
            font-family: Inter, system-ui, sans-serif;
        }}
        .pos-machine {{
            background: linear-gradient(180deg, #173645 0%, #0e2430 100%);
            border: 1px solid #2b5466;
            border-bottom: 4px solid #08151d;
            border-radius: 16px 16px 12px 12px;
            padding: 13px 16px 12px;
            color: #e6f4f1;
            box-shadow: 0 10px 24px rgba(14, 36, 48, 0.24);
            position: relative;
            z-index: 3;
        }}
        .pos-top-bar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 11px;
        }}
        .pos-brand {{
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            color: #9ce5d7;
        }}
        .pos-status {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 0.72rem;
            font-weight: 650;
            color: #d5ebe8;
        }}
        .pos-led {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #34d399;
            box-shadow: 0 0 8px #34d399;
            animation: posLedBlink 0.5s ease-in-out 3;
        }}
        @keyframes posLedBlink {{
            0%, 100% {{ opacity: 1; }}
            50% {{ opacity: 0.25; }}
        }}
        .pos-slot {{
            height: 9px;
            background: #050d12;
            border-radius: 999px;
            box-shadow: inset 0 2px 5px rgba(0, 0, 0, 0.85);
            margin: 0 4px;
        }}
        .rcpt-tray {{
            overflow: hidden;
            margin: -5px 10px 0;
            padding-bottom: 12px;
            position: relative;
            z-index: 2;
        }}
        .rcpt-paper {{
            background: #ffffff;
            color: #142c3c;
            border-left: 1px solid #d7e5e3;
            border-right: 1px solid #d7e5e3;
            padding: 18px 18px 20px;
            box-shadow: 0 10px 22px rgba(20, 44, 60, 0.12);
            position: relative;
            transform: translateY(-102%);
            opacity: 0;
            animation: printReceiptOut 1.3s cubic-bezier(0.22, 1, 0.36, 1) 1.5s forwards;
        }}
        .rcpt-paper::after {{
            content: "";
            position: absolute;
            left: 0;
            right: 0;
            bottom: -7px;
            height: 8px;
            background:
                linear-gradient(-45deg, transparent 5px, #ffffff 0) 0 0 / 10px 8px repeat-x,
                linear-gradient(45deg, transparent 5px, #ffffff 0) 0 0 / 10px 8px repeat-x;
        }}
        @keyframes printReceiptOut {{
            0%   {{ transform: translateY(-102%); opacity: 0; }}
            8%   {{ opacity: 1; }}
            100% {{ transform: translateY(0%); opacity: 1; }}
        }}
        .rcpt-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            padding-bottom: 10px;
            border-bottom: 1.5px dashed #cbdcd9;
        }}
        .rcpt-badge {{
            display: inline-block;
            padding: 3px 9px;
            border-radius: 999px;
            background: {badge_bg};
            color: {badge_fg};
            font-size: 0.72rem;
            font-weight: 750;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        .rcpt-title {{
            font-size: 1.08rem;
            font-weight: 800;
            color: #142c3c;
            margin: 4px 0 2px;
        }}
        .rcpt-sub {{
            font-size: 0.78rem;
            color: #536b78;
        }}
        /* Clean robot only: no box, no border, strictly clipped so zero text peeks out */
        .rcpt-robot-only {{
            width: 58px;
            height: 68px;
            flex: none;
            position: relative;
            overflow: hidden;
            background: transparent;
            border: none;
        }}
        .rcpt-robot-only img {{
            position: absolute;
            height: 82px;
            width: auto;
            max-width: none;
            top: 50%;
            left: -20px;
            transform: translateY(-50%);
            clip-path: inset(0 71.5% 0 0);
            pointer-events: none;
            user-select: none;
        }}
        .rcpt-section {{
            padding: 10px 0;
            border-bottom: 1.5px dashed #cbdcd9;
        }}
        .rcpt-row {{
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 10px;
            font-size: 0.84rem;
            margin: 4px 0;
        }}
        .rcpt-lbl {{ color: #536b78; font-weight: 550; }}
        .rcpt-val {{ color: #142c3c; font-weight: 720; text-align: right; }}
        .rcpt-price {{ color: #08786d; font-weight: 820; font-size: 0.94rem; }}
        .rcpt-metrics {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 8px;
            margin-top: 8px;
        }}
        .rcpt-metric-box {{
            background: #f4faf9;
            border: 1px solid #d8e9e6;
            border-radius: 10px;
            padding: 7px 8px;
            text-align: center;
        }}
        .rcpt-metric-box small {{
            display: block;
            font-size: 0.68rem;
            color: #536b78;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        .rcpt-metric-box strong {{
            display: block;
            font-size: 0.86rem;
            color: #142c3c;
            margin-top: 2px;
            word-break: break-word;
        }}
        .rcpt-battery {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            padding-top: 10px;
        }}
        .rcpt-bat-left {{
            display: flex;
            align-items: center;
            gap: 9px;
        }}
        .rcpt-bat-text strong {{
            display: block;
            font-size: 0.86rem;
            color: #142c3c;
        }}
        .rcpt-bat-text small {{
            font-size: 0.73rem;
            color: #536b78;
        }}
        .rcpt-bat-pill {{
            font-size: 0.72rem;
            font-weight: 750;
            color: {bat_color};
            background: #f2f7f7;
            border: 1px solid #d5e5e3;
            padding: 3px 9px;
            border-radius: 999px;
        }}
        </style>
        <div class="pos-scene">
            <div class="pos-machine">
                <div class="pos-top-bar">
                    <span class="pos-brand">TARCEATS POS · THERMAL</span>
                    <span class="pos-status"><span class="pos-led"></span>PRINTING RECEIPT...</span>
                </div>
                <div class="pos-slot"></div>
            </div>
            <div class="rcpt-tray">
                <div class="rcpt-paper">
                    <div class="rcpt-header">
                        <div>
                            <span class="rcpt-badge">{escape(title)}</span>
                            <div class="rcpt-title">{escape(food)}</div>
                            <div class="rcpt-sub">{escape(subtitle)}</div>
                        </div>
                        {robot_html}
                    </div>
                    <div class="rcpt-section">
                        <div class="rcpt-row">
                            <span class="rcpt-lbl">Order Item</span>
                            <span class="rcpt-val">{escape(food)}</span>
                        </div>
                        <div class="rcpt-row">
                            <span class="rcpt-lbl">Total Paid</span>
                            <span class="rcpt-price">RM {price:.2f}</span>
                        </div>
                        <div class="rcpt-row">
                            <span class="rcpt-lbl">Route</span>
                            <span class="rcpt-val">{escape(pickup)} → {escape(destination)}</span>
                        </div>
                    </div>
                    <div class="rcpt-section">
                        <div class="rcpt-metrics">
                            <div class="rcpt-metric-box">
                                <small>Top Model</small>
                                <strong>{escape(model_name)}</strong>
                            </div>
                            <div class="rcpt-metric-box">
                                <small>Score</small>
                                <strong>{escape(score_str)}</strong>
                            </div>
                            <div class="rcpt-metric-box">
                                <small>Steps</small>
                                <strong>{steps} steps</strong>
                            </div>
                        </div>
                    </div>
                    <div class="rcpt-battery">
                        <div class="rcpt-bat-left">
                            {battery_svg}
                            <div class="rcpt-bat-text">
                                <strong>{battery} / {capacity} units ({pct}%)</strong>
                                <small>Battery remaining at finish</small>
                            </div>
                        </div>
                        <span class="rcpt-bat-pill">{bat_status}</span>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


class CampusA2C(nn.Module):
    """A2C architecture used by the Colab notebook's Part 6 checkpoints."""

    def __init__(self, state_sizes, num_actions, hidden_size):
        super().__init__()
        self.state_sizes = tuple(int(x) for x in state_sizes)
        self.num_actions = int(num_actions)
        offsets = [0, *np.cumsum(self.state_sizes[:-1]).tolist()]
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long))
        width = sum(self.state_sizes)
        self.trunk = nn.Sequential(
            nn.Linear(width, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
        )
        self.actor = nn.Linear(hidden_size, self.num_actions)
        self.critic = nn.Linear(hidden_size, 1)

    def forward(self, states):
        indices = states + self.offsets
        features = self.offsets.new_zeros(
            (states.shape[0], sum(self.state_sizes)), dtype=torch.float32
        )
        features.scatter_(1, indices, 1.0)
        hidden = self.trunk(features)
        return self.actor(hidden), self.critic(hidden).squeeze(-1)


class CampusDQN(nn.Module):
    """DQN architecture used by the Colab notebook's Part 5/6 checkpoints."""

    def __init__(self, state_sizes, num_actions, hidden_size):
        super().__init__()
        self.state_sizes = tuple(int(x) for x in state_sizes)
        self.num_actions = int(num_actions)
        offsets = [0, *np.cumsum(self.state_sizes[:-1]).tolist()]
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long))
        width = sum(self.state_sizes)
        self.network = nn.Sequential(
            nn.Linear(width, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, self.num_actions),
        )

    def forward(self, states):
        indices = states + self.offsets
        features = self.offsets.new_zeros(
            (states.shape[0], sum(self.state_sizes)), dtype=torch.float32
        )
        features.scatter_(1, indices, 1.0)
        return self.network(features)


@st.cache_resource(show_spinner=False)
def load_numpy_model(path, modified_ns):
    """Cache a numeric Q-table until its file is replaced."""
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        with loaded:
            return loaded["table"]
    return loaded


@st.cache_resource(show_spinner=False)
def load_sarsa_model(path, modified_ns):
    """Load the SARSA checkpoint saved by the Colab notebook."""
    with open(path, "rb") as file:
        checkpoint = pickle.load(file)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("q"), dict):
        raise ValueError("SARSA checkpoint must contain a dictionary under key 'q'.")
    return {"kind": "sarsa", "q": checkpoint["q"]}


@st.cache_resource(show_spinner=False)
def load_neural_model(path, modified_ns, model_type):
    """Rebuild a Colab A2C/DQN network from its saved state and metadata."""
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # Support PyTorch versions without weights_only.
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict) or "model_state" not in checkpoint:
        raise ValueError("Checkpoint is missing the Colab 'model_state' entry.")
    try:
        state_sizes = tuple(int(x) for x in checkpoint["state_sizes"])
        num_actions = int(checkpoint["num_actions"])
        hidden_size = int(checkpoint["config"]["hidden_size"])
        if model_type == "a2c_checkpoint":
            network = CampusA2C(state_sizes, num_actions, hidden_size)
        else:
            network = CampusDQN(state_sizes, num_actions, hidden_size)
        network.load_state_dict(checkpoint["model_state"])
        network.eval()
        return {"kind": model_type, "network": network, "state_sizes": state_sizes,
                "num_actions": num_actions}
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"Checkpoint metadata or network weights are incompatible: {exc}") from exc


def model_table(model, env):
    """Load the selected table or neural policy; kept as a wrapper for existing app flow."""
    if model == RANDOM_BASELINE:
        return None

    path = BASE_DIR / MODEL_FILES[model]
    if not path.is_file():
        raise ValueError(f"Place {path.name} next to app.py, or select Random baseline.")
    model_type = MODEL_TYPES[model]
    try:
        if model_type == "q_table":
            policy = load_numpy_model(str(path), path.stat().st_mtime_ns)
            expected_shape = tuple(int(space.n) for space in env.observation_space.spaces) + (
                int(env.action_space.n),
            )
            if policy.shape != expected_shape or policy.dtype.kind not in "fiu":
                raise ValueError(
                    f"{path.name} must contain a numeric Q-table of shape {expected_shape}; "
                    f"found {policy.shape} ({policy.dtype})."
                )
            return policy
        if model_type == "sarsa_pickle":
            policy = load_sarsa_model(str(path), path.stat().st_mtime_ns)
            policy["num_actions"] = int(env.action_space.n)
            return policy

        policy = load_neural_model(str(path), path.stat().st_mtime_ns, model_type)
        expected_state_sizes = tuple(int(space.n) for space in env.observation_space.spaces)
        if policy["state_sizes"] != expected_state_sizes or policy["num_actions"] != int(env.action_space.n):
            raise ValueError(
                f"{path.name} was trained for state sizes {policy['state_sizes']} and "
                f"{policy['num_actions']} actions, but this environment uses "
                f"{expected_state_sizes} and {env.action_space.n} actions."
            )
        return policy
    except (OSError, ValueError, KeyError, EOFError, BadZipFile) as exc:
        raise ValueError(f"Could not load {path.name}: {exc}") from exc


def choose_action(env, state, policy, rng):
    """Choose a legal action using the selected model's native representation."""
    valid = env.valid_actions(state[0])
    if policy is None:
        return rng.choice(valid)

    if isinstance(policy, np.ndarray):
        scores = policy[state][valid]
    elif policy["kind"] == "sarsa":
        row = policy["q"].get(tuple(int(x) for x in state))
        scores = (np.zeros(policy["num_actions"], dtype=np.float32) if row is None else np.asarray(row))[valid]
    else:
        network = policy["network"]
        observation = torch.as_tensor([state], dtype=torch.long)
        with torch.inference_mode():
            output = network(observation)
            scores = (output[0][0] if policy["kind"] == "a2c_checkpoint" else output[0]).numpy()[valid]

    best = np.flatnonzero(scores == np.max(scores))
    if best.size == 0:
        raise ValueError("The policy contains no valid action scores for this state.")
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


def red_pin_icon():
    """Red map destination pin matching the red pin in the route selector."""
    icon = DrawingArea(28, 36, 0, 0)
    icon.add_artist(Polygon([(4.8, 16.5), (23.2, 16.5), (14, 1.5)],
                            fc="#991b1b", ec="#991b1b", lw=1.2))
    icon.add_artist(Circle((14, 21.5), 10.6, fc="#991b1b", ec="white", lw=1.1))
    icon.add_artist(Polygon([(5.8, 16.8), (22.2, 16.8), (14, 3.0)],
                            fc="#dc2626", ec="none"))
    icon.add_artist(Circle((14, 21.5), 9.4, fc="#dc2626", ec="none"))
    icon.add_artist(Circle((14, 21.5), 4.0, fc="white", ec="none"))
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


def draw_map(env, start, target, path, robot_xy, pedestrians=(), cars=(), show_robot=True):
    """Static 2D map for the Order preview showing Robot at Pickup and Red Pin at Destination."""
    fig, ax = plt.subplots(figsize=(10.6, 5.95), facecolor="#f0f7f6")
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

    ax.scatter(*zip(*coords.values()), s=12, c="#50666e", zorder=3)

    # Pickup blue halo + core
    ax.scatter(*coords[start], c="#2563eb", s=420, alpha=0.22, edgecolors="none", zorder=4)
    ax.scatter(*coords[start], c="#2563eb", s=125, edgecolors="white", linewidths=1.8, zorder=4.5)

    # Destination red halo + core
    ax.scatter(*coords[target], c="#dc2626", s=440, alpha=0.22, edgecolors="none", zorder=4)
    ax.scatter(*coords[target], c="#dc2626", s=125, edgecolors="white", linewidths=1.8, zorder=4.5)

    label_outline = [patheffects.withStroke(linewidth=2.8, foreground=ground)]
    offsets = {0: (-10, -18), 1: (0, 14), 2: (-5, 15), 3: (0, -17), 4: (3, 16),
               5: (6, 15), 17: (10, -14), 18: (-2, -15), 19: (9, -12), 26: (-3, 15),
               31: (9, 14), 33: (-12, 17)}
    for node, xy in coords.items():
        name = env.node_names[node]
        icon = waypoint_icon(name, node in env.start_locations)
        if icon is None:
            continue
        dx, dy = offsets.get(node, (4, 15))
        if node not in (start, target):
            place_icon(ax, icon, xy, (dx, dy), 5)
        if "bus stop" in name.lower():
            continue
        align = "right" if xy[0] > 76 else "left"
        horizontal = dx - 15 if align == "right" else dx + 15
        if node == start:
            lbl_color, lbl_weight, lbl_size = "#1d4ed8", "bold", 8.0
            horizontal = -20 if align == "right" else 20
            dy_lbl = -16
        elif node == target:
            lbl_color, lbl_weight, lbl_size = "#b91c1c", "bold", 8.0
            horizontal = -20 if align == "right" else 20
            dy_lbl = -16
        else:
            lbl_color, lbl_weight, lbl_size = "#143c42", "normal", 7.0
            dy_lbl = dy

        label = ax.annotate(
            name, xy, xytext=(horizontal, dy_lbl), textcoords="offset points",
            ha=align, va="center", fontsize=lbl_size,
            fontweight=lbl_weight, color=lbl_color, zorder=6,
        )
        label.set_path_effects(label_outline)

    if show_robot:
        place_icon(ax, robot_icon(), robot_xy, (0, 18), 9)
    place_icon(ax, red_pin_icon(), coords[target], (0, 17), 9.5)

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
        Line2D([], [], marker="o", color="#2563eb", ms=8, ls="", label="Pickup (Robot)"),
        Line2D([], [], marker="v", color="#dc2626", ms=8, ls="", label="Destination Pin"),
        Line2D([], [], color="#64748b", lw=2, label="Covered Path"),
        Line2D([], [], color="#ad7411", lw=2, ls="--", label="Uncovered Path"),
    ]
    if len(trail) > 1:
        legend.insert(0, Line2D([], [], color="#0891b2", lw=3, label="Travelled Route"))
    if pedestrians or cars:
        legend.extend([
            Line2D([], [], marker="$P$", color="#9a5300", ls="", label="Pedestrian"),
            Line2D([], [], marker="$C$", color="#b42318", ls="", label="Car"),
        ])
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, -.02),
              ncol=len(legend), frameon=False, fontsize=8.4)
    ax.set(xlim=(-7, 104), ylim=(0, 106), xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=0.6)
    return fig


def show_map(slot, *args, **kwargs):
    figure = draw_map(*args, **kwargs)
    try:
        slot.pyplot(figure, use_container_width=True)
    finally:
        plt.close(figure)


OUTCOME_LABELS = {
    "goal": "Delivery Completed",
    "ped_collision": "Delivery Failed · Pedestrian Collision",
    "car_collision": "Delivery Failed · Vehicle Collision",
    "battery_depleted": "Delivery Failed · Battery Depleted",
    "timeout": "Delivery Timed Out",
    "wait": "Robot Waited",
    "retreat": "Robot Retreated",
    "invalid": "Invalid Action",
    "sidestep": "Robot Sidestepped",
    "sidestep_failed": "Sidestep Failed",
    "move": "Robot Moved",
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

    TEAL_MAIN = "#08786d"
    TEAL_DEEP = "#113d47"
    TEAL_MINT = "#54b8ad"
    BRONZE = "#b46627"
    WARN_RED = "#a6382c"
    SLATE = "#536b78"
    INK = "#142c3c"

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), facecolor="#ffffff")
    for ax in axes:
        ax.set_facecolor("#fbfdfd")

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

    w = 0.36
    b1 = axes[1].bar(x - w / 2, steps, width=w, label="Steps", color=TEAL_DEEP, edgecolor="#ffffff", linewidth=0.8)
    b2 = axes[1].bar(x + w / 2, energy, width=w, label="Energy Used", color=TEAL_MINT, edgecolor="#ffffff", linewidth=0.8)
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
    st.session_state.campus_finished = True
    finished = st.session_state.campus_result
    st.session_state.campus_success_popup = bool(finished) and finished["outcome"] == "goal"


def mark_compare_finished():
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
            f'Best Performer: {tied[0]}' if len(tied) == 1
            else f'Top Tie: {", ".join(tied)}'
        )
        desc = (
            f'Completed the delivery with {best_res["score"]:+} pts in {len(best_res["records"])} steps '
            f'using {best_energy} battery units under identical campus conditions.'
        )
        tone = ""
    else:
        title = f'No Model Completed This Delivery · Closest: {", ".join(tied)}'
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
        "Download Delivery Log",
        data=pd.DataFrame(result["records"]).to_csv(index=False).encode("utf-8"),
        file_name=f"delivery_log_{model.lower().replace(' ', '_')}.csv",
        mime="text/csv",
        key=key,
        use_container_width=True,
    )


def export_compare_csv(results_dict, env, key):
    df = comparison_dataframe(results_dict, env)
    st.download_button(
        "Download Comparison CSV",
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

if st.session_state.campus_page not in ("order", "tracking", "summary"):
    st.session_state.campus_page = "order"

page = st.session_state.campus_page
mode = st.session_state.campus_mode
mission = st.session_state.campus_mission
result = st.session_state.campus_result
compare_mission = st.session_state.campus_compare_mission
compare_results = st.session_state.campus_compare_results
env = make_env()

has_tracking = (compare_mission is not None) if mode == "compare" else (mission is not None)
has_summary = (compare_results is not None) if mode == "compare" else (result is not None)

logo_uri = get_logo_uri()
render_splash_intro(logo_uri)
logo_inner = (
    f'<img src="{logo_uri}" alt="TARCEats Logo"/>'
    if logo_uri
    else '<span class="brand-logo-fallback">TAR UMT</span>'
)

st.markdown(
    '<div class="app-header">'
    '<div class="app-brand">'
    '<div class="brand-mark" aria-hidden="true">↗</div>'
    '<div><div class="brand-main">TARCEats Campus Delivery</div>'
    '<div class="brand-campus">TAR UMT</div></div>'
    '</div>'
    f'<div class="brand-logo-pill">{logo_inner}</div>'
    '</div>',
    unsafe_allow_html=True,
)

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
# PAGE 1: ORDER (Split Route+Map Studio → Canteen Menu → AI Agent & Checkout Dock)
# ==============================================================================================
if page == "order":
    hero(
        "Order Campus Delivery",
        "Pick your canteen and drop-off point, choose a meal, and dispatch a single RL agent or compare multiple models side by side.",
    )

    st.markdown(
        '<div class="order-steps-strip">'
        '<div class="order-step-pill"><span class="step-num">1</span>'
        '<div class="step-meta"><strong>Set Route & Conditions</strong><span>Live map updates as you pick</span></div></div>'
        '<div class="order-step-pill"><span class="step-num">2</span>'
        '<div class="step-meta"><strong>Choose Your Meal</strong><span>Tap any canteen dish card</span></div></div>'
        '<div class="order-step-pill"><span class="step-num">3</span>'
        '<div class="step-meta"><strong>Dispatch AI Agent</strong><span>Single run or live model race</span></div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # 1. SIDE-BY-SIDE STUDIO: Left = Route + Conditions + Battery | Right = Live Campus Map
    route_col, map_col = st.columns([1.0, 1.55], gap="medium")

    with route_col:
        with st.container(border=True, key="route_selector_card"):
            section_heading(st, "Delivery Route", "Pickup & drop-off", step="STEP 1")

            icon_col, input_col = st.columns([0.11, 0.89], vertical_alignment="center")
            with icon_col:
                st.markdown(
                    '<div class="route-icon-cell" style="margin-top:15px;">'
                    '<div class="pickup-halo"><div class="pickup-core"></div></div></div>',
                    unsafe_allow_html=True,
                )
            with input_col:
                st.markdown('<div class="route-field-label pickup">Pickup Restaurant</div>', unsafe_allow_html=True)
                start = st.selectbox(
                    "Pickup restaurant",
                    env.start_locations,
                    format_func=env.node_names.__getitem__,
                    label_visibility="collapsed",
                    key="order_pickup_select",
                )

            dot_col, div_col = st.columns([0.11, 0.89], vertical_alignment="center")
            with dot_col:
                st.markdown(
                    '<div class="route-dots-cell"><span></span><span></span><span></span></div>',
                    unsafe_allow_html=True,
                )
            with div_col:
                st.markdown('<div class="route-divider-line"></div>', unsafe_allow_html=True)

            icon_col2, input_col2 = st.columns([0.11, 0.89], vertical_alignment="center")
            with icon_col2:
                st.markdown(
                    '<div class="route-icon-cell" style="margin-top:15px;">'
                    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
                    '<path d="M12 2C7.86 2 4.5 5.36 4.5 9.5C4.5 14.78 12 22 12 22C12 22 19.5 14.78 19.5 9.5C19.5 5.36 16.14 2 12 2Z" '
                    'stroke="#dc2626" stroke-width="2.1" fill="#fee2e2"/>'
                    '<circle cx="12" cy="9.5" r="2.6" fill="#dc2626"/></svg></div>',
                    unsafe_allow_html=True,
                )
            with input_col2:
                st.markdown('<div class="route-field-label dropoff">Delivery Destination</div>', unsafe_allow_html=True)
                target = st.selectbox(
                    "Delivery destination",
                    env.target_destinations,
                    format_func=env.node_names.__getitem__,
                    label_visibility="collapsed",
                    key="order_target_select",
                )

            st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)
            section_heading(st, "Campus Conditions", "Weather & traffic")
            w_col, t_col = st.columns(2, gap="small")
            weather = w_col.selectbox("Weather", ["Random", "Sunny", "Rainy"])
            time_of_day = t_col.selectbox("Time of Day", ["Random", "Day", "Evening", "Night"])

            st.markdown("<div style='height:.35rem'></div>", unsafe_allow_html=True)
            render_battery(st, env.battery_capacity, env.battery_capacity, "Dispatch Battery")

    with map_col:
        with st.container(border=True, key="order_map_card"):
            section_heading(
                st,
                "Campus Route Preview",
                f"Robot at {env.node_names[start]}  ·  Pin at {env.node_names[target]}",
            )
            show_map(st, env, start, target, [start], env.node_coords[start], show_robot=True)

    # 2. RESTAURANT MENU CARDS (Click card directly to select — photo, name, price, short details)
    canteen_menu = env.food_menus[start]
    if st.session_state.get("selected_food") not in canteen_menu:
        st.session_state.selected_food = canteen_menu[0]
    food = st.session_state.selected_food

    with st.container(border=True, key="menu_section_card"):
        section_heading(
            st,
            f"{env.node_names[start]} Menu",
            "Click a dish card to select",
            step="STEP 2",
        )
        menu_cols = st.columns(3, gap="medium")
        for idx, (col, item_name) in enumerate(zip(menu_cols, canteen_menu)):
            item_info = FOOD_CATALOG.get(
                item_name,
                {"price": 7.00, "desc": "Freshly prepared campus meal."},
            )
            is_selected = (food == item_name)
            img_uri = get_food_image_uri(item_name)
            selected_cls = "selected" if is_selected else ""
            selected_badge = '<span class="menu-selected-tag">Selected ✓</span>' if is_selected else ""

            card_html = (
                f'<div class="menu-card {selected_cls}">'
                f'{selected_badge}'
                f'<div class="menu-thumb-wrap">'
                f'<img src="{img_uri}" alt="{escape(item_name)}"/>'
                f'</div>'
                f'<div class="menu-body">'
                f'<div class="menu-title-row">'
                f'<span class="menu-name">{escape(item_name)}</span>'
                f'<span class="menu-price">RM {item_info["price"]:.2f}</span>'
                f'</div>'
                f'<div class="menu-desc">{escape(item_info["desc"])}</div>'
                f'</div>'
                f'</div>'
            )

            with col:
                with st.container(key=f"food_slot_{idx}"):
                    st.markdown(card_html, unsafe_allow_html=True)
                    st.button(
                        f"Select {item_name}",
                        key=f"pick_food_{start}_{idx}",
                        on_click=select_food_item,
                        args=(item_name,),
                        use_container_width=True,
                    )

    # 3. AI AGENT SELECTION & CHECKOUT DOCK
    food_price = FOOD_CATALOG.get(food, {}).get("price", 7.00)
    selected_food_uri = get_food_image_uri(food)

    with st.container(border=True, key="order_settings_card"):
        section_heading(
            st,
            "AI Agent & Dispatch Dock",
            "Choose navigation mode and send your robot",
            step="STEP 3",
        )

        settings_left, settings_right = st.columns([1.25, 1.0], gap="large")
        with settings_left:
            run_mode = st.radio(
                "Evaluation Mode",
                ["Single Model", "Compare Models"],
                index=0 if mode == "single" else 1,
                horizontal=True,
            )

            if run_mode == "Single Model":
                model = st.selectbox("Navigation Model", ALL_MODELS)
                selected_models = [model]
            else:
                st.caption("Select models to race under the exact same weather, time of day, and traffic:")
                c1, c2 = st.columns(2)
                c1.button("Select All", on_click=select_all_models, use_container_width=True)
                c2.button("Clear All", on_click=clear_all_models, use_container_width=True)

                selected_models = []
                chk_cols = st.columns(2)
                for idx, m in enumerate(ALL_MODELS):
                    avail = model_available(m)
                    lbl = m if avail else f"{m} (missing {MODEL_FILES[m]})"
                    if chk_cols[idx % 2].checkbox(lbl, key=f"cmp_chk_{m}", disabled=not avail):
                        selected_models.append(m)

        with settings_right:
            mode_chip = selected_models[0] if (run_mode == "Single Model" and selected_models) else f"{len(selected_models)} Models Selected"
            st.markdown(
                f'<div class="checkout-dock-card">'
                f'<div class="checkout-top">'
                f'<div class="checkout-thumb"><img src="{selected_food_uri}" alt="{escape(food)}"/></div>'
                f'<div>'
                f'<div class="checkout-item-label">Order Summary</div>'
                f'<div class="checkout-item-val">{escape(food)}</div>'
                f'<div class="checkout-sub">{escape(env.node_names[start])} → {escape(env.node_names[target])}</div>'
                f'</div>'
                f'<div class="checkout-price">RM {food_price:.2f}</div>'
                f'</div>'
                f'<div class="checkout-chips">'
                f'<span class="checkout-chip">🌤 {escape(weather)}</span>'
                f'<span class="checkout-chip">🕒 {escape(time_of_day)}</span>'
                f'<span class="checkout-chip">🤖 {escape(mode_chip)}</span>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            if run_mode == "Single Model":
                missing_file = not model_available(selected_models[0])
                if missing_file:
                    st.caption(
                        f"{selected_models[0]} needs `{MODEL_FILES[selected_models[0]]}`. "
                        "Choose Random baseline to try tracking."
                    )
                st.button(
                    f"Dispatch Order · {food} (RM {food_price:.2f})",
                    type="primary",
                    on_click=dispatch_single,
                    args=(start, target, food, weather, time_of_day, selected_models[0], True),
                    disabled=missing_file,
                    use_container_width=True,
                )
            else:
                too_few = len(selected_models) < 2
                if too_few:
                    st.caption("Select at least 2 available models to run a fair comparison.")
                st.button(
                    f"Dispatch Comparison ({len(selected_models)} Models) · RM {food_price:.2f}",
                    type="primary",
                    on_click=dispatch_compare,
                    args=(start, target, food, weather, time_of_day, selected_models, True),
                    disabled=too_few,
                    use_container_width=True,
                )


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
            "Comparison Live Tracking",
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
        first.button("View Model Comparison", type="primary", on_click=navigate,
                     args=("summary", "compare"), use_container_width=True)
        second.button("Replay Comparison", on_click=replay_compare, key="cmp_replay", use_container_width=True)
        with third:
            export_compare_csv(compare_results, env, "cmp_tracking_csv")

        if st.session_state.pop("campus_compare_popup", False) and hasattr(st, "dialog"):
            ranked_cmp = rank_compare_results(compare_results)
            best_name, best_res = ranked_cmp[0]
            succeeded = [name for name, r in ranked_cmp if r["outcome"] == "goal"]
            popup_title = "Delivery Complete" if succeeded else "Delivery Ended"
            food_price = FOOD_CATALOG.get(order["food"], {}).get("price", 7.00)
            sub_txt = (
                f'{len(succeeded)} of {len(ranked_cmp)} models arrived safely'
                if succeeded
                else f'Closest: {OUTCOME_LABELS.get(best_res["outcome"], best_res["outcome"])}'
            )

            @st.dialog(popup_title)
            def show_compare_complete():
                render_receipt_card(
                    title=popup_title,
                    subtitle=sub_txt,
                    order_id=order_id,
                    food=order["food"],
                    price=food_price,
                    pickup=env.node_names[start],
                    destination=env.node_names[target],
                    model_name=best_name,
                    score=best_res["score"],
                    steps=len(best_res["records"]),
                    battery=best_res["battery"],
                    capacity=best_res["capacity"],
                    logo_uri=logo_uri,
                    is_success=bool(succeeded),
                )
                if st.button(
                    "View Model Comparison", key="cmp_success_summary",
                    type="primary",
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

        hero("Track Your Delivery", f'{order["food"]} · {model}', order_id)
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
        first.button("View Delivery Summary", type="primary", on_click=navigate,
                     args=("summary", "single"), use_container_width=True)
        second.button("Replay Order", on_click=replay_single, key="tracking_replay", use_container_width=True)
        with third:
            export_log(result, model, "tracking_csv")

        if st.session_state.pop("campus_success_popup", False) and hasattr(st, "dialog"):
            food_price = FOOD_CATALOG.get(order["food"], {}).get("price", 7.00)

            @st.dialog("Delivery Complete")
            def show_delivery_success():
                render_receipt_card(
                    title="Delivery Complete",
                    subtitle=f"Delivered by {model}",
                    order_id=order_id,
                    food=order["food"],
                    price=food_price,
                    pickup=env.node_names[start],
                    destination=env.node_names[target],
                    model_name=model,
                    score=result["score"],
                    steps=len(result["records"]),
                    battery=result["battery"],
                    capacity=result["capacity"],
                    logo_uri=logo_uri,
                    is_success=True,
                )
                if st.button(
                    "Open Delivery Summary", key="success_summary",
                    type="primary",
                    on_click=navigate, args=("summary", "single"),
                    use_container_width=True,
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
            "Model Comparison Results",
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
        a.metric("Models Compared", len(ranked))
        b.metric("Completed Deliveries", f"{success_count} / {len(ranked)}")
        c.metric("Highest Score", f"{best_score:+} pts")
        d.metric("Fewest Steps", fewest_steps)

        with st.container(border=True, key="compare_table"):
            section_heading(st, "Performance Leaderboard", "Ranked by completion, score, steps, and energy")
            df_cmp = comparison_dataframe(compare_results, env)
            st.dataframe(df_cmp, hide_index=True, use_container_width=True)

        with st.container(border=True, key="compare_charts"):
            section_heading(st, "Visual Comparison", "Score, efficiency, and step-by-step trajectory")
            fig = draw_compare_charts(compare_results)
            try:
                st.pyplot(fig, use_container_width=True)
            finally:
                plt.close(fig)

        with st.container(border=True, key="compare_logs"):
            section_heading(st, "Detailed Logs by Model", "Inspect each model's route and decisions")
            tabs = st.tabs([name for name, _ in ranked])
            for tab, (model_name, res) in zip(tabs, ranked):
                with tab:
                    c1, c2 = st.columns([1.4, 1], gap="medium")
                    with c1:
                        st.markdown(f'**Outcome:** {OUTCOME_LABELS.get(res["outcome"], res["outcome"])}')
                        st.markdown(f'**Route:** {" → ".join(env.node_names[n] for n in res["path"])}')
                        st.caption(
                            f'Score: {res["score"]:+} pts · Steps: {len(res["records"])} · '
                            f'Retreats: {res["retreats"]} · Rain Violations: {res["rain_violations"]}'
                        )
                    with c2:
                        render_battery(st, res["battery"], res["capacity"], f"{model_name} Finish Battery")
                    show_log(st, res["records"])

        a, b, c = st.columns(3)
        a.button("Back to Live Tracking", on_click=navigate, args=("tracking", "compare"), use_container_width=True)
        b.button("Replay Comparison", on_click=replay_compare, key="cmp_summary_replay", use_container_width=True)
        with c:
            export_compare_csv(compare_results, env, "cmp_summary_csv")

    else:
        order = mission["order"]
        model = mission["model"]
        order_id = f"Order CD-{mission['seed']:08X}"

        hero("Delivery Summary", f'{order["food"]} · {model}', order_id)
        result_callout(result)

        a, b, c, d = st.columns(4)
        a.metric("Final Score", f'{result["score"]:+} pts')
        b.metric("Delivery Steps", len(result["records"]))
        c.metric("Energy Used", f'{result["initial_battery"] - result["battery"]} units')
        d.metric("Retreats", result["retreats"])

        left, right = st.columns([1.35, 1], gap="large")
        with left:
            with st.container(border=True, key="summary_route"):
                section_heading(st, "Route Recap")
                route_strip(st, env.node_names[order["start"]], env.node_names[order["target"]])
                st.write(" → ".join(env.node_names[node] for node in result["path"]))
        with right:
            with st.container(border=True):
                section_heading(st, "Battery & Conditions")
                render_battery(st, result["battery"], result["capacity"], "Battery at Finish")
                conditions = f'{result["weather"]} · {result["time_of_day"]}'
                if result["rainy"]:
                    conditions += f' · {result["rain_violations"]} uncovered moves'
                st.caption(conditions)

        with st.container(border=True, key="summary_log"):
            section_heading(st, "Delivery Log", "Energy and decisions by step")
            show_log(st, result["records"])

        a, b, c = st.columns(3)
        a.button("Back to Live Map", on_click=navigate, args=("tracking", "single"), use_container_width=True)
        b.button("Replay Order", on_click=replay_single, key="summary_replay", use_container_width=True)
        with c:
            export_log(result, model, "summary_csv")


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
            "Comparison Live Tracking",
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
        first.button("View Model Comparison", type="primary", on_click=navigate,
                     args=("summary", "compare"), use_container_width=True)
        second.button("Replay Comparison", on_click=replay_compare, key="cmp_replay", use_container_width=True)
        with third:
            export_compare_csv(compare_results, env, "cmp_tracking_csv")

        if st.session_state.pop("campus_compare_popup", False) and hasattr(st, "dialog"):
            ranked_cmp = rank_compare_results(compare_results)
            best_name, best_res = ranked_cmp[0]
            succeeded = [name for name, r in ranked_cmp if r["outcome"] == "goal"]
            popup_title = "Delivery Complete" if succeeded else "Delivery Ended"
            food_price = FOOD_CATALOG.get(order["food"], {}).get("price", 7.00)
            sub_txt = (
                f'{len(succeeded)} of {len(ranked_cmp)} models arrived safely'
                if succeeded
                else f'Closest: {OUTCOME_LABELS.get(best_res["outcome"], best_res["outcome"])}'
            )

            @st.dialog(popup_title)
            def show_compare_complete():
                render_receipt_card(
                    title=popup_title,
                    subtitle=sub_txt,
                    order_id=order_id,
                    food=order["food"],
                    price=food_price,
                    pickup=env.node_names[start],
                    destination=env.node_names[target],
                    model_name=best_name,
                    score=best_res["score"],
                    steps=len(best_res["records"]),
                    battery=best_res["battery"],
                    capacity=best_res["capacity"],
                    logo_uri=logo_uri,
                    is_success=bool(succeeded),
                )
                if st.button(
                    "View Model Comparison", key="cmp_success_summary",
                    type="primary",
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

        hero("Track Your Delivery", f'{order["food"]} · {model}', order_id)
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
        first.button("View Delivery Summary", type="primary", on_click=navigate,
                     args=("summary", "single"), use_container_width=True)
        second.button("Replay Order", on_click=replay_single, key="tracking_replay", use_container_width=True)
        with third:
            export_log(result, model, "tracking_csv")

        if st.session_state.pop("campus_success_popup", False) and hasattr(st, "dialog"):
            food_price = FOOD_CATALOG.get(order["food"], {}).get("price", 7.00)

            @st.dialog("Delivery Complete")
            def show_delivery_success():
                render_receipt_card(
                    title="Delivery Complete",
                    subtitle=f"Delivered by {model}",
                    order_id=order_id,
                    food=order["food"],
                    price=food_price,
                    pickup=env.node_names[start],
                    destination=env.node_names[target],
                    model_name=model,
                    score=result["score"],
                    steps=len(result["records"]),
                    battery=result["battery"],
                    capacity=result["capacity"],
                    logo_uri=logo_uri,
                    is_success=True,
                )
                if st.button(
                    "Open Delivery Summary", key="success_summary",
                    type="primary",
                    on_click=navigate, args=("summary", "single"),
                    use_container_width=True,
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
            "Model Comparison Results",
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
        a.metric("Models Compared", len(ranked))
        b.metric("Completed Deliveries", f"{success_count} / {len(ranked)}")
        c.metric("Highest Score", f"{best_score:+} pts")
        d.metric("Fewest Steps", fewest_steps)

        with st.container(border=True, key="compare_table"):
            section_heading(st, "Performance Leaderboard", "Ranked by completion, score, steps, and energy")
            df_cmp = comparison_dataframe(compare_results, env)
            st.dataframe(df_cmp, hide_index=True, use_container_width=True)

        with st.container(border=True, key="compare_charts"):
            section_heading(st, "Visual Comparison", "Score, efficiency, and step-by-step trajectory")
            fig = draw_compare_charts(compare_results)
            try:
                st.pyplot(fig, use_container_width=True)
            finally:
                plt.close(fig)

        with st.container(border=True, key="compare_logs"):
            section_heading(st, "Detailed Logs by Model", "Inspect each model's route and decisions")
            tabs = st.tabs([name for name, _ in ranked])
            for tab, (model_name, res) in zip(tabs, ranked):
                with tab:
                    c1, c2 = st.columns([1.4, 1], gap="medium")
                    with c1:
                        st.markdown(f'**Outcome:** {OUTCOME_LABELS.get(res["outcome"], res["outcome"])}')
                        st.markdown(f'**Route:** {" → ".join(env.node_names[n] for n in res["path"])}')
                        st.caption(
                            f'Score: {res["score"]:+} pts · Steps: {len(res["records"])} · '
                            f'Retreats: {res["retreats"]} · Rain Violations: {res["rain_violations"]}'
                        )
                    with c2:
                        render_battery(st, res["battery"], res["capacity"], f"{model_name} Finish Battery")
                    show_log(st, res["records"])

        a, b, c = st.columns(3)
        a.button("Back to Live Tracking", on_click=navigate, args=("tracking", "compare"), use_container_width=True)
        b.button("Replay Comparison", on_click=replay_compare, key="cmp_summary_replay", use_container_width=True)
        with c:
            export_compare_csv(compare_results, env, "cmp_summary_csv")

    else:
        order = mission["order"]
        model = mission["model"]
        order_id = f"Order CD-{mission['seed']:08X}"

        hero("Delivery Summary", f'{order["food"]} · {model}', order_id)
        result_callout(result)

        a, b, c, d = st.columns(4)
        a.metric("Final Score", f'{result["score"]:+} pts')
        b.metric("Delivery Steps", len(result["records"]))
        c.metric("Energy Used", f'{result["initial_battery"] - result["battery"]} units')
        d.metric("Retreats", result["retreats"])

        left, right = st.columns([1.35, 1], gap="large")
        with left:
            with st.container(border=True, key="summary_route"):
                section_heading(st, "Route Recap")
                route_strip(st, env.node_names[order["start"]], env.node_names[order["target"]])
                st.write(" → ".join(env.node_names[node] for node in result["path"]))
        with right:
            with st.container(border=True):
                section_heading(st, "Battery & Conditions")
                render_battery(st, result["battery"], result["capacity"], "Battery at Finish")
                conditions = f'{result["weather"]} · {result["time_of_day"]}'
                if result["rainy"]:
                    conditions += f' · {result["rain_violations"]} uncovered moves'
                st.caption(conditions)

        with st.container(border=True, key="summary_log"):
            section_heading(st, "Delivery Log", "Energy and decisions by step")
            show_log(st, result["records"])

        a, b, c = st.columns(3)
        a.button("Back to Live Map", on_click=navigate, args=("tracking", "single"), use_container_width=True)
        b.button("Replay Order", on_click=replay_single, key="summary_replay", use_container_width=True)
        with c:
            export_log(result, model, "summary_csv")