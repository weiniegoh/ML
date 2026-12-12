"""
campus_player.py
================
Browser-side 2D live tracking player for the TAR UMT campus delivery app.
Supports:
1. Single-model 2D live tracking (`build_player_html`)
2. Single-map multi-model comparison with color-coded routes, live ranking,
     consistent per-model detail HUD, and fixed equal-width column step logs (`build_compare_player_html`)
Includes Day / Evening (amber sunset) / Night (dark mode with moon & stars) themes
and tactile 3D card styling.
"""
import json


def build_world(env):
    """Static description of the campus nodes and roads."""
    starts = set(env.start_locations)
    nodes = []
    for node_id, (x, y) in sorted(env.node_coords.items()):
        nodes.append({
            "id": int(node_id),
            "name": env.node_names[node_id],
            "x": round(float(x), 2),
            "y": round(float(y), 2),
            "isStart": node_id in starts,
        })

    edges = []
    for a, neighbours in env.graph.items():
        for b in neighbours:
            if a < b:
                key = frozenset((a, b))
                edges.append({
                    "a": int(a),
                    "b": int(b),
                    "covered": key not in env.uncovered_paths,
                    "long": key in env.longer_paths,
                })

    return {"nodes": nodes, "edges": edges}


def reward_rows(env):
    """Numbers shown in the REWARDS / PENALTY box. Keep in sync with campus_environment.py."""
    long_costs = sorted({v for v in env.longer_paths.values()}, reverse=True)
    long_txt = " / ".join(str(v) for v in long_costs) if long_costs else "-"
    return [
        ["Goal", "+100"],
        ["Step (normal / long road)", f"-1 / {long_txt}"],
        ["Wait", "-2 x wait streak"],
        ["Retreat", str(env.retreat_penalty)],
        ["Rain on uncovered path", "-40"],
        ["Evening / night visibility", "-1 / -2"],
        ["Pedestrian collision", "-25"],
        ["Car collision", "-50"],
        ["Battery depleted", "-20"],
    ]


def build_player_html(world, result, meta, height=780):
    """Return one self-contained HTML page that plays a single recorded 2D delivery."""
    payload = {
        "world": world,
        "meta": meta,
        "init": result["init"],
        "frames": result["frames"],
    }
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    return PLAYER_TEMPLATE.replace("__DATA__", data).replace("__HEIGHT__", str(int(height)))


def compare_player_height(num_models=None):
    """Unified full-size 2D map height for multi-model comparison."""
    return 860


def build_compare_player_html(world, results_by_model, meta, height=None):
    """Return a single-map multi-model 2D player with distinct route colors, live ranking, and equal-width column logs."""
    runs = []
    for model_name, res in results_by_model.items():
        runs.append({
            "model": model_name,
            "outcome": res["outcome"],
            "score": int(round(res["score"])),
            "steps": len(res["records"]),
            "battery": int(res["battery"]),
            "capacity": int(res["capacity"]),
            "init": res["init"],
            "frames": res["frames"],
        })
    if height is None:
        height = compare_player_height(len(runs))
    payload = {
        "world": world,
        "meta": meta,
        "runs": runs,
    }
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    return COMPARE_TEMPLATE.replace("__DATA__", data).replace("__HEIGHT__", str(int(height)))


# ==============================================================================================
# SHARED 2D SCENE + DAY / EVENING / NIGHT THEME RENDERER (JS SNIPPET)
# ==============================================================================================
THEME_RENDER_JS = r"""
const STARS = [
  [0.08,0.10,1.4],[0.15,0.22,1.1],[0.24,0.08,1.5],[0.36,0.14,1.0],[0.48,0.07,1.3],
  [0.62,0.12,1.2],[0.74,0.08,1.6],[0.82,0.18,1.1],[0.91,0.09,1.5],[0.95,0.24,1.2],
  [0.05,0.34,1.0],[0.88,0.36,1.3],[0.12,0.78,1.2],[0.86,0.82,1.4],[0.94,0.68,1.1]
];

function getTheme(tod, rainy) {
  if (tod === "Night") {
    return {
      isNight: true,
      stageBg: "#eef5f4",
      ground: rainy ? "#0d1b2a" : "#112336",
      patch: rainy ? "#13263a" : "#172f46",
      border: "#223c54",
      treeFill: "#265942",
      treeStroke: "#153828",
      roadCovered: "#7699b8",
      roadUncovered: "#f59e0b",
      nodeDot: "#94a3b8",
      labelText: "#eef7ff",
      labelStroke: "#0d1b2a",
      rainColor: "rgba(186, 230, 253, 0.52)",
      skyGradTop: "rgba(8, 18, 42, 0.36)",
      skyGradBot: "rgba(8, 18, 42, 0.0)"
    };
  }
  if (tod === "Evening") {
    return {
      isNight: false,
      stageBg: "#eef5f4",
      ground: rainy ? "#dccab6" : "#f3d7b3",
      patch: rainy ? "#cbb7a0" : "#e6c192",
      border: "#dfb98c",
      treeFill: "#5c8c4a",
      treeStroke: "#3c612d",
      roadCovered: "#57534e",
      roadUncovered: "#c2410c",
      nodeDot: "#574436",
      labelText: "#3a1d0b",
      labelStroke: rainy ? "#dccab6" : "#f3d7b3",
      rainColor: "rgba(95, 118, 148, 0.44)",
      skyGradTop: "rgba(255, 126, 46, 0.25)",
      skyGradBot: "rgba(255, 198, 112, 0.03)"
    };
  }
  return {
    isNight: false,
    stageBg: "#eef5f4",
    ground: rainy ? "#d4e6ef" : "#dcead1",
    patch: rainy ? "#bdd6e3" : "#c6dcb5",
    border: "#c5dad6",
    treeFill: "#5d9a54",
    treeStroke: "#3b7134",
    roadCovered: "#64748b",
    roadUncovered: "#ad7411",
    nodeDot: "#50666e",
    labelText: "#143c42",
    labelStroke: rainy ? "#d4e6ef" : "#dcead1",
    rainColor: "rgba(62, 120, 178, 0.42)",
    skyGradTop: "rgba(255, 255, 255, 0.0)",
    skyGradBot: "rgba(255, 255, 255, 0.0)"
  };
}

function applyStageThemeClass(tod) {}

function drawAtmosphereLayer(c, box, tod, rainy, theme, simTime) {
  if (tod === "Evening" || tod === "Night") {
    const grad = c.createLinearGradient(box.bgX, box.bgY, box.bgX, box.bgY + box.bgH * 0.55);
    grad.addColorStop(0, theme.skyGradTop);
    grad.addColorStop(1, theme.skyGradBot);
    c.fillStyle = grad;
    c.fillRect(box.bgX, box.bgY, box.bgW, box.bgH * 0.55);
  }

  // Night stars + glowing crescent moon in upper-right corner of map
  if (tod === "Night") {
    STARS.forEach(function (s, idx) {
      const tw = 0.35 + 0.65 * Math.abs(Math.sin(simTime * 1.8 + idx * 1.7));
      const sx = box.bgX + s[0] * box.bgW;
      const sy = box.bgY + s[1] * box.bgH;
      c.beginPath();
      c.arc(sx, sy, s[2], 0, Math.PI * 2);
      c.fillStyle = "rgba(248, 250, 252, " + (tw * 0.85).toFixed(2) + ")";
      c.fill();
    });

    const mx = box.bgX + box.bgW - 34;
    const my = box.bgY + 32;
    const glow = c.createRadialGradient(mx, my, 4, mx, my, 32);
    glow.addColorStop(0, "rgba(254, 243, 199, 0.42)");
    glow.addColorStop(1, "rgba(254, 243, 199, 0)");
    c.fillStyle = glow;
    c.beginPath(); c.arc(mx, my, 32, 0, Math.PI * 2); c.fill();

    // Crescent moon
    c.save();
    c.beginPath(); c.arc(mx, my, 12.5, 0, Math.PI * 2);
    c.fillStyle = "#fef08a"; c.fill();
    c.beginPath(); c.arc(mx + 5.5, my - 3.5, 10.5, 0, Math.PI * 2);
    c.fillStyle = theme.ground; c.fill();
    c.restore();
  } else if (tod === "Evening") {
    // Warm golden setting sun in upper-right corner
    const sx = box.bgX + box.bgW - 34;
    const sy = box.bgY + 32;
    const glow = c.createRadialGradient(sx, sy, 5, sx, sy, 34);
    glow.addColorStop(0, "rgba(251, 146, 60, 0.55)");
    glow.addColorStop(1, "rgba(251, 146, 60, 0)");
    c.fillStyle = glow;
    c.beginPath(); c.arc(sx, sy, 34, 0, Math.PI * 2); c.fill();
    c.beginPath(); c.arc(sx, sy, 12, 0, Math.PI * 2);
    c.fillStyle = "#fb923c"; c.fill();
    c.beginPath(); c.arc(sx, sy, 8.5, 0, Math.PI * 2);
    c.fillStyle = "#fde68a"; c.fill();
  } else {
    // Crisp daylight sun
    const sx = box.bgX + box.bgW - 32;
    const sy = box.bgY + 30;
    const glow = c.createRadialGradient(sx, sy, 4, sx, sy, 26);
    glow.addColorStop(0, "rgba(250, 204, 21, 0.36)");
    glow.addColorStop(1, "rgba(250, 204, 21, 0)");
    c.fillStyle = glow;
    c.beginPath(); c.arc(sx, sy, 26, 0, Math.PI * 2); c.fill();
    c.beginPath(); c.arc(sx, sy, 9.5, 0, Math.PI * 2);
    c.fillStyle = "#facc15"; c.fill();
    c.strokeStyle = "#fef08a"; c.lineWidth = 1.6; c.stroke();
  }

  // Small weather/time badge pill under the celestial icon
  const badgeTxt = (tod === "Night" ? "🌙 Night" : (tod === "Evening" ? "🌇 Evening" : "☀️ Day")) + (rainy ? " · 🌧️ Rain" : "");
  c.font = "700 10.5px Inter, sans-serif";
  const bw = c.measureText(badgeTxt).width + 16;
  const bx = box.bgX + box.bgW - bw - 12;
  const by = box.bgY + 54;
  roundRectPath(bx, by, bw, 20, 999);
  c.fillStyle = tod === "Night" ? "rgba(15, 32, 52, 0.86)" : (tod === "Evening" ? "rgba(92, 42, 16, 0.78)" : "rgba(20, 44, 60, 0.78)");
  c.fill();
  c.strokeStyle = tod === "Night" ? "rgba(148, 197, 255, 0.35)" : "rgba(255, 255, 255, 0.25)";
  c.lineWidth = 1; c.stroke();
  c.fillStyle = "#f8fafc";
  c.textAlign = "center"; c.textBaseline = "middle";
  c.fillText(badgeTxt, bx + bw / 2, by + 10.5);
}
"""


# ==============================================================================================
# 1. SINGLE-MODEL 2D PLAYER TEMPLATE
# ==============================================================================================
PLAYER_TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  :root {
    --ink:#e8f3f1; --muted:#9db8b4; --teal:#2dd4bf;
    --line:rgba(130,210,200,.26);
  }
  * { box-sizing:border-box; }
  html, body {
    margin:0; padding:0; background:transparent;
    font-family:Inter, system-ui, -apple-system, "Segoe UI", sans-serif;
  }
  #stage {
    position:relative; width:100%; height:__HEIGHT__px; overflow:hidden;
    border-radius:18px; background:#eef5f4;
    border:1px solid #cfe0de; border-bottom:4px solid #b5cecb;
    box-shadow:0 12px 28px rgba(14, 38, 48, 0.14);
    color:var(--ink); user-select:none;
  }
  #stage.theme-evening {
    background:#f6eee5; border-color:#e2c4a0; border-bottom-color:#c99f72;
  }
  #stage.theme-night {
    background:#0a1520; border-color:#20384e; border-bottom-color:#050c14;
    box-shadow:0 14px 32px rgba(2, 8, 16, 0.55);
  }
  #cv { position:absolute; inset:0; width:100%; height:100%; display:block; }

  /* Tactile 3D dark HUD blocks */
  .panel {
    position:absolute;
    background:linear-gradient(180deg, #173a48 0%, #0d232d 100%);
    border:1px solid var(--line);
    border-bottom:3px solid #051117;
    border-radius:13px; padding:10px 12px;
    box-shadow:inset 0 1px 0 rgba(255,255,255,0.14), 0 8px 18px rgba(6, 18, 25, 0.28);
  }
  #stage.theme-night .panel {
    background:linear-gradient(180deg, #162a3d 0%, #0d1b29 100%);
    border-color:rgba(125, 190, 235, 0.26);
    border-bottom-color:#040a11;
    box-shadow:inset 0 1px 0 rgba(200,230,255,0.14), 0 9px 22px rgba(0, 0, 0, 0.5);
  }
  .hdr {
    font-size:11px; font-weight:800; letter-spacing:.9px;
    color:#f5c451; margin-bottom:6px; text-transform:uppercase;
  }

  #topBar {
    top:12px; left:12px; display:flex; flex-wrap:wrap; align-items:center;
    gap:8px; padding:6px 10px;
  }
  .seg {
    display:flex; gap:4px; background:rgba(0,0,0,.22);
    border-radius:10px; padding:3px; align-items:center;
    box-shadow:inset 0 2px 4px rgba(0,0,0,.35);
  }
  .seg button, .seg select {
    font:inherit; font-size:12px; font-weight:650; color:var(--ink);
    background:linear-gradient(180deg, rgba(255,255,255,.14), rgba(255,255,255,.05));
    border:1px solid rgba(255,255,255,.12);
    border-bottom:2px solid rgba(0,0,0,.45);
    border-radius:7px; padding:5px 10px; cursor:pointer;
    box-shadow:inset 0 1px 0 rgba(255,255,255,.16);
    transition:transform .08s ease, background .15s ease;
  }
  .seg select option { color:#10222e; }
  .seg button:hover { background:linear-gradient(180deg, rgba(45,212,191,.30), rgba(45,212,191,.14)); transform:translateY(-1px); }
  .seg button:active { transform:translateY(1.5px); border-bottom-width:1px; }
  #orderTag { font-size:12px; color:var(--muted); padding:0 4px; }
  #orderTag b { color:var(--ink); }

  #right {
    position:absolute; top:12px; right:12px; width:256px;
    display:flex; flex-direction:column; gap:9px;
  }
  #right .panel { position:static; }
  .row {
    display:flex; justify-content:space-between; gap:8px;
    font-size:12.5px; padding:2.5px 0;
  }
  .row span:first-child { color:var(--muted); }
  .row span:last-child { font-weight:700; text-align:right; color:var(--ink); }
  .bad { color:#ff8a7a !important; }
  .ok { color:#5eead4 !important; }
  #batTrack {
    height:8px; background:rgba(0,0,0,.32); border-radius:99px;
    margin-top:6px; overflow:hidden; box-shadow:inset 0 2px 4px rgba(0,0,0,.4);
  }
  #batFill {
    height:100%; width:100%; background:#2dd4bf; border-radius:99px;
    box-shadow:inset 0 1px 0 rgba(255,255,255,.45);
    transition:width .25s ease;
  }
  #hudAction { font-size:13.5px; font-weight:700; color:#9be7ff; line-height:1.35; }
  .rw {
    display:flex; justify-content:space-between; font-size:11.5px;
    padding:2px 0; color:#dbece9;
  }
  .rw span:last-child { font-weight:700; color:#fca5a5; }
  .rw.goal span:last-child { color:#86efac; }
  .cum {
    display:flex; justify-content:space-between; align-items:baseline;
    margin-top:7px; padding-top:7px; border-top:1px solid var(--line); font-size:12.5px;
  }
  .cum b { font-size:20px; color:#86efac; }
  #sp { width:100%; height:56px; display:block; }

  #logBox {
    left:12px; right:280px; bottom:50px; height:84px;
    font-size:11.5px; line-height:1.45; padding:8px 12px;
    font-family:ui-monospace, Menlo, Consolas, monospace;
    display:flex; flex-direction:column; justify-content:center;
    overflow-y:auto;
  }
  #logBox div { white-space:normal; word-break:break-word; }
  #logBox .sys { color:#7dd3fc; }
  #logBox .warn { color:#fcd34d; }
  #logBox .err { color:#fca5a5; }
  #logBox .good { color:#86efac; }

  /* Tactile 3D Legend bar (adapts to Day / Evening / Night) */
  #legendBar {
    position:absolute; left:12px; bottom:10px; right:280px;
    display:flex; flex-wrap:wrap; align-items:center; justify-content:center;
    gap:14px; font-size:11.5px; color:#142c3c; font-weight:600;
    background:linear-gradient(180deg, #ffffff 0%, #eaf3f2 100%);
    border:1px solid #cce0dd; border-bottom:3px solid #b1ccc8;
    border-radius:11px; padding:6px 12px;
    box-shadow:inset 0 1px 0 #ffffff, 0 4px 10px rgba(16, 44, 60, 0.10);
  }
  #stage.theme-evening #legendBar {
    background:linear-gradient(180deg, #fffaf2 0%, #f5e2c9 100%);
    border-color:#e2c097; border-bottom-color:#c69a68; color:#3a1d0b;
  }
  #stage.theme-night #legendBar {
    background:linear-gradient(180deg, #172b3e 0%, #0e1c2b 100%);
    border-color:rgba(125, 190, 235, 0.25); border-bottom-color:#050b12;
    color:#e2f1ff;
    box-shadow:inset 0 1px 0 rgba(200,230,255,0.12), 0 6px 14px rgba(0, 0, 0, 0.45);
  }
  .leg-item { display:inline-flex; align-items:center; gap:6px; white-space:nowrap; }
  .leg-line { display:inline-block; width:20px; height:0; border-top:3px solid; }
  .leg-dot { display:inline-block; width:9px; height:9px; border-radius:50%; }
  .leg-char { font-weight:800; font-size:12px; }

  @media (max-width: 860px) {
    #hudRewards, #sparkPanel { display:none; }
    #right { width:215px; }
    #logBox { left:12px; right:12px; bottom:50px; }
    #legendBar { right:12px; }
  }
</style></head>
<body>
<div id="stage">
  <canvas id="cv"></canvas>

  <div class="panel" id="topBar">
    <div class="seg">
      <button id="bRestart" title="Restart">&#9198;</button>
      <button id="bPlay" title="Play / Pause">&#9208;</button>
      <button id="bSkip" title="Skip to end">&#9197;</button>
      <select id="speed" title="Playback speed">
        <option value="0.5">0.5x</option>
        <option value="1" selected>1x</option>
        <option value="2">2x</option>
        <option value="4">4x</option>
      </select>
    </div>
    <div id="orderTag"></div>
  </div>

  <div id="right">
    <div class="panel" id="hudStatus">
      <div class="row"><span>Current location</span><span id="hLoc">-</span></div>
      <div class="row"><span>Target</span><span id="hTarget">-</span></div>
      <div class="row"><span>Condition</span><span id="hCond">-</span></div>
      <div class="row"><span>Traffic sensor</span><span id="hTraffic">-</span></div>
      <div class="row"><span>Battery</span><span id="hBat">-</span></div>
      <div id="batTrack"><div id="batFill"></div></div>
    </div>
    <div class="panel">
      <div class="hdr">Action</div>
      <div id="hudAction">-</div>
    </div>
    <div class="panel" id="hudRewards">
      <div class="hdr">Rewards / Penalty</div>
      <div id="rwList"></div>
      <div class="cum"><span>Cumulative Reward</span><b id="hCum">0</b></div>
    </div>
    <div class="panel" id="sparkPanel">
      <div class="hdr">Reward per step</div>
      <canvas id="sp" width="440" height="112"></canvas>
    </div>
  </div>

  <div class="panel" id="logBox"></div>

  <div id="legendBar">
    <span class="leg-item"><i class="leg-line" style="border-color:#0891b2"></i>Travelled route</span>
    <span class="leg-item"><i class="leg-line" style="border-color:#64748b;border-top-width:2px"></i>Covered path</span>
    <span class="leg-item"><i class="leg-line" style="border-color:#f59e0b;border-top-width:2px;border-top-style:dashed"></i>Uncovered path</span>
    <span class="leg-item"><i class="leg-dot" style="background:#c35b17"></i>Pickup</span>
    <span class="leg-item"><i class="leg-dot" style="background:#087e73"></i>Destination</span>
    <span class="leg-item"><span class="leg-char" style="color:#d97706">P</span>Pedestrian</span>
    <span class="leg-item"><span class="leg-char" style="color:#ef4444">C</span>Car</span>
  </div>
</div>

<script>
(function () {
"use strict";
const D = __DATA__;
const WORLD = D.world, META = D.meta, FR = D.frames || [], INIT = D.init;
const NODE = {};
WORLD.nodes.forEach(function (n) { NODE[n.id] = n; });

const $ = function (id) { return document.getElementById(id); };
const canvas = $("cv"), ctx = canvas.getContext("2d");
let W = 900, H = 780, DPR = 1;

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const lerp = (a, b, t) => a + (b - a) * t;
const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);
function escHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

const TOD = META.tod;
const RAINY = META.weather === "Rainy";
__THEME_RENDER_JS__
const THEME = getTheme(TOD, RAINY);
applyStageThemeClass(TOD);

const MEADOWS = [
  [5, 88, 13, 7], [39, 82, 10, 5], [47, 49, 8, 6],
  [70, 12, 12, 6], [4, 5, 9, 5], [88, 72, 9, 5]
];
const TREES = [
  [4, 83], [20, 65], [25, 57], [47, 75], [58, 83], [88, 88], [96, 78],
  [5, 40], [16, 15], [35, 10], [68, 10], [76, 18], [94, 17], [96, 56]
];
const ICON_OFFSETS = {
  0: [-10, -18], 1: [0, 14], 2: [-5, 15], 3: [0, -17], 4: [3, 16],
  5: [6, 15], 17: [10, -14], 18: [-2, -15], 19: [9, -12], 26: [-3, 15],
  31: [9, 14], 33: [-12, 17]
};

const X_MIN = -1, X_MAX = 101, Y_MIN = 1, Y_MAX = 100;
let mapBox = { x: 12, y: 60, w: 600, h: 520, scaleX: 6, scaleY: 5, scale: 5 };

function computeViewport() {
  const rightReserved = W > 860 ? 280 : 12;
  const topReserved = 62;
  const bottomReserved = 144;
  const bgX = 12;
  const bgY = topReserved;
  const bgW = Math.max(260, W - bgX - rightReserved);
  const bgH = Math.max(220, H - bgY - bottomReserved);

  const padX = 18;
  const padY = 14;
  const drawW = Math.max(200, bgW - padX * 2);
  const drawH = Math.max(180, bgH - padY * 2);
  const scaleX = drawW / (X_MAX - X_MIN);
  const scaleY = drawH / (Y_MAX - Y_MIN);

  mapBox = {
    x: bgX + padX, y: bgY + padY, w: drawW, h: drawH,
    scaleX: scaleX, scaleY: scaleY, scale: Math.min(scaleX, scaleY),
    bgX: bgX, bgY: bgY, bgW: bgW, bgH: bgH
  };
}

function toPx(wx, wy) {
  return [mapBox.x + (wx - X_MIN) * mapBox.scaleX, mapBox.y + (Y_MAX - wy) * mapBox.scaleY];
}

function roundRectPath(x, y, w, h, r) {
  r = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function fillStroke(fill, stroke, lw) {
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw || 1; ctx.stroke(); }
}

function drawIconSprite(cx, cy, w, h, scale, flipX, fn) {
  ctx.save();
  ctx.translate(cx, cy);
  if (flipX) ctx.scale(-scale, scale); else ctx.scale(scale, scale);
  ctx.translate(-w / 2, -h / 2);
  const api = {
    rect: function (x, y, rw, rh, fill, stroke, lw) {
      ctx.beginPath(); ctx.rect(x, h - y - rh, rw, rh); fillStroke(fill, stroke, lw);
    },
    rbox: function (x, y, rw, rh, r, fill, stroke, lw) {
      roundRectPath(x, h - y - rh, rw, rh, r); fillStroke(fill, stroke, lw);
    },
    circle: function (x, y, r, fill, stroke, lw) {
      ctx.beginPath(); ctx.arc(x, h - y, r, 0, Math.PI * 2); fillStroke(fill, stroke, lw);
    },
    poly: function (pts, fill, stroke, lw) {
      ctx.beginPath();
      pts.forEach(function (p, idx) { if (idx === 0) ctx.moveTo(p[0], h - p[1]); else ctx.lineTo(p[0], h - p[1]); });
      ctx.closePath(); fillStroke(fill, stroke, lw);
    },
    line: function (pts, stroke, lw) {
      ctx.beginPath();
      pts.forEach(function (p, idx) { if (idx === 0) ctx.moveTo(p[0], h - p[1]); else ctx.lineTo(p[0], h - p[1]); });
      ctx.strokeStyle = stroke; ctx.lineWidth = lw || 1; ctx.stroke();
    },
    text: function (x, y, str, size, color) {
      ctx.fillStyle = color; ctx.font = "bold " + size + "px Inter, sans-serif";
      ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(str, x, h - y);
    }
  };
  fn(api);
  ctx.restore();
}

function drawWaypointIcon(cx, cy, name, isPickup, sc) {
  const n = name.toLowerCase();
  if (n.startsWith("roof top")) return false;
  ctx.beginPath();
  ctx.ellipse(cx, cy + 9 * sc, 11 * sc, 4 * sc, 0, 0, Math.PI * 2);
  ctx.fillStyle = THEME.isNight ? "rgba(0,0,0,0.45)" : "rgba(20,44,60,0.16)";
  ctx.fill();

  drawIconSprite(cx, cy, 30, 26, sc, false, function (g) {
    if (isPickup) {
      g.rect(5, 5, 20, 10, "#d97706", "#92400e", 0.9);
      g.poly([[3, 15], [27, 15], [24, 23], [6, 23]], "#fb923c", "#9a3412", 0.9);
      [8, 14, 20].forEach(x => g.rect(x, 15, 3, 7, "#fff7ed", null, 0));
    } else if (n.includes("swimming pool")) {
      g.rbox(3, 5, 24, 17, 3, "#38bdf8", "#0369a1", 1.1);
      [10, 15].forEach(y => g.line([[7, y], [12, y + 2], [17, y], [22, y + 2]], "#ffffff", 1.1));
    } else if (n.includes("car park") || n.includes("carpark")) {
      g.rbox(5, 4, 20, 21, 2.5, "#2563eb", "#1e40af", 1.1);
      g.text(15, 14, "P", 15, "#ffffff");
    } else if (n.includes("bus stop")) {
      g.rect(14, 3, 2, 15, "#475569", null, 0);
      g.rbox(4, 16, 22, 9, 1.5, "#0f766e", "#134e4a", 1.0);
      g.text(15, 20.5, "BUS", 6.5, "#ffffff");
    } else if (n.includes("basketball")) {
      g.rect(3, 5, 24, 17, "#e9a15b", "#92400e", 1.0);
      g.line([[15, 5], [15, 22]], "#ffffff", 0.9);
      g.circle(15, 13.5, 3.5, null, "#ffffff", 0.9);
    } else if (n.includes("library")) {
      [[5, "#2563eb"], [13, "#16a34a"], [21, "#f59e0b"]].forEach(function (b) {
        g.rect(b[0], 5, 5, 18, b[1], "#334155", 0.9);
      });
    } else {
      g.rect(5, 5, 20, 15, "#c4b49a", "#78664d", 0.95);
      g.poly([[3, 20], [15, 25], [27, 20]], "#8b7355", "#78664d", 0.95);
      [9, 18].forEach(x => g.rect(x, 9, 5, 7, THEME.isNight ? "#fde68a" : "#e0f2fe", "#64748b", 0.7));
    }
  });
  return true;
}

function drawRobotIcon(cx, cy, sc, bobPx, pulse) {
  if (THEME.isNight) {
    const glow = ctx.createRadialGradient(cx, cy + 4 * sc, 3, cx, cy + 4 * sc, 28 * sc);
    glow.addColorStop(0, "rgba(56, 189, 248, 0.45)");
    glow.addColorStop(1, "rgba(56, 189, 248, 0)");
    ctx.fillStyle = glow;
    ctx.beginPath(); ctx.arc(cx, cy + 4 * sc, 28 * sc, 0, Math.PI * 2); ctx.fill();
  }
  ctx.beginPath();
  ctx.arc(cx, cy + 12 * sc, (14 + pulse * 2.5) * sc, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(8, 145, 178, 0.18)"; ctx.fill();
  ctx.strokeStyle = THEME.isNight ? "#67e8f9" : "rgba(8, 145, 178, 0.5)";
  ctx.lineWidth = 1.5; ctx.stroke();

  drawIconSprite(cx, cy - bobPx, 30, 38, sc * 1.08, false, function (g) {
    [9, 21].forEach(x => g.circle(x, 4, 3.6, "#334155", "#ffffff", 0.9));
    g.rbox(6, 6, 18, 11, 2.5, "#0e7490", "#164e63", 1.1);
    g.rect(8, 9, 14, 3, "#67e8f9", null, 0);
    g.rect(14, 29, 2, 5, "#164e63", null, 0);
    g.circle(15, 35, 2.5 + pulse * 0.4, "#f97316", "#9a3412", 0.9);
    g.rbox(4, 17, 22, 12, 3.5, "#06b6d4", "#164e63", 1.4);
    [11, 19].forEach(function (x) {
      g.circle(x, 23, 3, "#ffffff", "#164e63", 0.9);
      g.circle(x, 23, 1.3, "#0f172a", null, 0);
    });
  });
}

function drawActorTag(cx, cy, tag) {
  ctx.font = "700 10px Inter, sans-serif";
  const w = ctx.measureText(tag).width + 8;
  roundRectPath(cx - w / 2, cy - 7, w, 14, 4);
  ctx.fillStyle = THEME.isNight ? "rgba(15, 23, 42, 0.92)" : "rgba(255,255,255,0.90)";
  ctx.fill();
  ctx.fillStyle = THEME.isNight ? "#f8fafc" : "#334155";
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.fillText(tag, cx, cy + 0.5);
}

function drawPedestrianIcon(cx, cy, sc, bobPx, tag) {
  drawIconSprite(cx, cy - bobPx, 22, 33, sc * 0.95, false, function (g) {
    [6, 12].forEach(x => g.rect(x, 1, 4, 10, "#a16207", "#713f12", 0.85));
    g.rbox(3.5, 9, 15, 13, 5, "#facc15", "#854d0e", 1.2);
    g.circle(11, 27.5, 5, "#fde68a", "#854d0e", 1.2);
  });
  drawActorTag(cx, cy + 20 * sc, tag);
}

function drawCarIcon(cx, cy, sc, flipX, tag) {
  drawIconSprite(cx, cy, 38, 23, sc * 0.96, flipX, function (g) {
    g.poly([[10, 13], [13, 21], [27, 21], [30, 13]], "#ef4444", "#7f1d1d", 1.2);
    g.poly([[13, 14], [15, 19.5], [26, 19.5], [28, 14]], "#bae6fd", null, 0);
    g.rect(20, 14, 1, 5.5, "#b91c1c", null, 0);
    g.rbox(2, 6, 34, 8, 3, "#ef4444", "#7f1d1d", 1.2);
    g.circle(33.5, 10, 1.8, "#fef08a", null, 0);
    [11, 27].forEach(function (x) {
      g.circle(x, 6, 4.2, "#1f2937", "#ffffff", 0.85);
      g.circle(x, 6, 1.6, "#9ca3af", null, 0);
    });
  });
  drawActorTag(cx, cy + 16 * sc, tag);
}

function frameDur(f) {
  if (f.outcome === "wait") return 0.72;
  if (f.outcome === "retreat") return 1.05;
  if (f.outcome === "invalid" || f.outcome === "sidestep_failed") return 0.58;
  if (f.from === f.to) return 0.72;
  const a = NODE[f.from], b = NODE[f.to];
  return clamp(0.55 + Math.hypot(a.x - b.x, a.y - b.y) / 14, 0.85, 2.1);
}

const STARTS = [], DURS = [];
let TOTAL = 0;
FR.forEach(function (f) { const d = frameDur(f); STARTS.push(TOTAL); DURS.push(d); TOTAL += d; });
const HOLD = 0.65;

function locate(t) {
  if (FR.length === 0) return { i: -1, u: 1 };
  if (t < 0) return { i: 0, u: 0 };
  if (t >= TOTAL) return { i: FR.length - 1, u: 1 };
  let i = 0;
  for (let k = 0; k < FR.length; k++) { if (t >= STARTS[k]) i = k; }
  return { i: i, u: (t - STARTS[i]) / DURS[i] };
}

function poseAt(i, u) {
  if (i < 0 || !FR[i]) { const s = NODE[META.startId]; return { x: s.x, y: s.y, moving: false, wob: 0 }; }
  const f = FR[i], A = NODE[f.from], B = NODE[f.to];
  let x = A.x, y = A.y, moving = false, wob = 0;
  if (f.from !== f.to) {
    const e = ease(u); x = lerp(A.x, B.x, e); y = lerp(A.y, B.y, e); moving = u > 0.01 && u < 0.99;
  } else if (f.outcome === "retreat") {
    let tx = A.x + 6, ty = A.y;
    if (f.blocked !== null && f.blocked !== undefined && NODE[f.blocked]) { tx = NODE[f.blocked].x; ty = NODE[f.blocked].y; }
    const k = 0.34 * Math.sin(Math.PI * clamp(u, 0, 1));
    x = lerp(A.x, tx, k); y = lerp(A.y, ty, k); moving = u > 0.01 && u < 0.99;
  } else if (f.outcome === "invalid" || f.outcome === "sidestep_failed") {
    wob = Math.sin(u * Math.PI * 6) * 3.0;
  }
  return { x: x, y: y, moving: moving, wob: wob };
}

const carFacingLeft = [];
function obstaclePositions(kind, i, u) {
  const out = [];
  if (i < 0 || !FR[i]) {
    const list = kind === "ped" ? INIT.ped : INIT.car;
    list.forEach(function (nid, j) { const A = NODE[nid]; if (A) out.push({ x: A.x, y: A.y, moving: false, flipX: false, j: j }); });
    return out;
  }
  const f = FR[i], from = kind === "ped" ? f.pedFrom : f.carFrom, to = kind === "ped" ? f.pedTo : f.carTo;
  const e = ease(clamp(u, 0, 1));
  for (let j = 0; j < Math.min(from.length, to.length); j++) {
    const A = NODE[from[j]], B = NODE[to[j]];
    if (!A || !B) continue;
    const moving = from[j] !== to[j] && u > 0.01 && u < 0.99;
    if (kind === "car" && from[j] !== to[j] && Math.abs(B.x - A.x) > 0.5) carFacingLeft[j] = B.x < A.x;
    out.push({ x: lerp(A.x, B.x, e), y: lerp(A.y, B.y, e), moving: moving, flipX: kind === "car" ? !!carFacingLeft[j] : false, j: j });
  }
  return out;
}

const ACTION_TEXT = function (f) {
  if (!f) return "Dispatched";
  switch (f.outcome) {
    case "move": return "Move to " + NODE[f.to].name + (f.rainViolation ? " (uncovered in rain!)" : "");
    case "goal": return "Arrived at " + NODE[f.to].name;
    case "wait": return "Wait (obstacle ahead)";
    case "retreat": return "Retreat (junction blocked)";
    case "sidestep": return "Sidestep to " + NODE[f.to].name;
    case "sidestep_failed": return "Sidestep failed";
    case "invalid": return "Invalid action";
    case "insufficient_battery": return "Not enough battery";
    case "ped_collision": return "Pedestrian collision!";
    case "car_collision": return "Vehicle collision!";
    case "battery_depleted": return "Battery depleted";
    case "timeout": return "Time limit reached";
    default: return f.outcome;
  }
};

const logBox = $("logBox"), logLines = [];
function pushLog(cls, text) {
  logLines.push({ cls: cls, text: text });
  while (logLines.length > 4) logLines.shift();
  logBox.innerHTML = logLines.map(l => '<div class="' + l.cls + '">' + escHtml(l.text) + "</div>").join("");
}
function resetLog() {
  logLines.length = 0;
  pushLog("sys", "[SYSTEM] " + META.weather + " / " + META.tod + (RAINY ? ": prefer sheltered paths" : ": all paths usable"));
  pushLog("sys", "[ORDER] " + META.food + " (" + NODE[META.startId].name + " → " + NODE[META.targetId].name + ")");
}

$("rwList").innerHTML = (META.rewards || []).map(r =>
  '<div class="rw' + (r[0] === "Goal" ? " goal" : "") + '"><span>' + escHtml(r[0]) + "</span><span>" + escHtml(r[1]) + "</span></div>"
).join("");
$("orderTag").innerHTML = "<b>" + escHtml(META.orderId) + "</b> &middot; " + escHtml(META.food) + " &middot; " + escHtml(META.model);

const spark = $("sp"), sctx = spark.getContext("2d");
function drawSpark(idx, partial) {
  sctx.clearRect(0, 0, spark.width, spark.height);
  const vals = [0];
  for (let k = 0; k <= idx && k < FR.length; k++) vals.push(FR[k].score);
  if (!partial && vals.length > 1) vals.pop();
  const lo = Math.min(0, Math.min.apply(null, vals)), hi = Math.max(1, Math.max.apply(null, vals));
  const X = k => 6 + (k / Math.max(1, FR.length)) * (spark.width - 12);
  const Y = v => spark.height - 8 - ((v - lo) / (hi - lo)) * (spark.height - 16);
  sctx.strokeStyle = "rgba(255,255,255,0.22)"; sctx.lineWidth = 1;
  sctx.beginPath(); sctx.moveTo(0, Y(0)); sctx.lineTo(spark.width, Y(0)); sctx.stroke();
  sctx.strokeStyle = "#5eead4"; sctx.lineWidth = 3; sctx.beginPath();
  vals.forEach((v, k) => { if (k === 0) sctx.moveTo(X(k), Y(v)); else sctx.lineTo(X(k), Y(v)); });
  sctx.stroke();
  const last = vals.length - 1;
  sctx.fillStyle = "#f5c451"; sctx.beginPath(); sctx.arc(X(last), Y(vals[last]), 4.5, 0, Math.PI * 2); sctx.fill();
}

let hudKey = "";
function updateHud(i, u) {
  const f = i >= 0 ? FR[i] : null, prev = i > 0 ? FR[i - 1] : null, arrived = u > 0.5;
  const key = i + ":" + arrived;
  if (key === hudKey) return;
  hudKey = key;

  const locId = f ? (arrived ? f.to : f.from) : META.startId;
  $("hLoc").textContent = NODE[locId].name;
  $("hTarget").textContent = NODE[META.targetId].name;
  $("hCond").textContent = META.weather + " / " + META.tod;

  const traffic = f ? (arrived ? f.traffic : (prev ? prev.traffic : INIT.traffic)) : INIT.traffic;
  $("hTraffic").textContent = traffic;
  $("hTraffic").className = traffic === "Clear" ? "ok" : "bad";

  const bat = f ? (arrived ? f.battery : (prev ? prev.battery : INIT.battery)) : INIT.battery;
  $("hBat").textContent = bat + " / " + META.capacity;
  $("batFill").style.width = (100 * bat / META.capacity) + "%";
  $("batFill").style.background = bat / META.capacity <= 0.2 ? "#f87171" : bat / META.capacity <= 0.4 ? "#fbbf24" : "#2dd4bf";

  $("hudAction").textContent = ACTION_TEXT(f);
  const cum = f ? (arrived ? f.score : (prev ? prev.score : 0)) : 0;
  $("hCum").textContent = (cum > 0 ? "+" : "") + cum;
  $("hCum").style.color = cum < 0 ? "#fca5a5" : "#86efac";
  drawSpark(i, arrived);
}

let lastLogged = -1;
function logUpTo(i) {
  if (i <= lastLogged || i < 0) return;
  for (let k = lastLogged + 1; k <= i && k < FR.length; k++) {
    const f = FR[k];
    const cls = (f.outcome === "wait" || f.outcome === "retreat") ? "warn"
      : (f.outcome === "goal" ? "good" : (/collision|depleted|timeout/.test(f.outcome) ? "err" : ""));
    pushLog(cls, "[STEP " + f.step + "] " + ACTION_TEXT(f) + "  (" + (f.reward > 0 ? "+" : "") + f.reward + ")");
  }
  lastLogged = i;
}

let finishSent = false;
function notifyStreamlitFinished() {
  if (finishSent || META.finished) return;
  finishSent = true;
  try { const btn = window.parent.document.querySelector(".st-key-player_finished button"); if (btn) btn.click(); } catch (e) {}
}

const rain = [];
for (let k = 0; k < 120; k++) rain.push({ x: Math.random(), y: Math.random(), v: 0.6 + Math.random() * 0.7 });

function drawScene(i, u, pose, dt, simTime) {
  ctx.fillStyle = THEME.stageBg;
  ctx.fillRect(0, 0, W, H);

  ctx.save();
  ctx.shadowColor = THEME.isNight ? "rgba(0,0,0,0.55)" : "rgba(16, 44, 60, 0.14)";
  ctx.shadowBlur = 14;
  ctx.shadowOffsetY = 5;
  roundRectPath(mapBox.bgX, mapBox.bgY, mapBox.bgW, mapBox.bgH, 14);
  ctx.fillStyle = THEME.ground;
  ctx.fill();
  ctx.restore();

  roundRectPath(mapBox.bgX, mapBox.bgY, mapBox.bgW, mapBox.bgH, 14);
  ctx.strokeStyle = THEME.border;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.save();
  roundRectPath(mapBox.bgX, mapBox.bgY, mapBox.bgW, mapBox.bgH, 14);
  ctx.clip();

  MEADOWS.forEach(function (m) {
    const p1 = toPx(m[0], m[1] + m[3]);
    roundRectPath(p1[0], p1[1], m[2] * mapBox.scaleX, m[3] * mapBox.scaleY, 1.5 * mapBox.scale);
    ctx.fillStyle = THEME.patch; ctx.fill();
  });

  drawAtmosphereLayer(ctx, mapBox, TOD, RAINY, THEME, simTime);

  const treeRx = Math.max(4.0, 1.15 * mapBox.scaleX);
  const treeRy = Math.max(3.2, 1.15 * mapBox.scaleY);
  TREES.forEach(function (tr) {
    const p = toPx(tr[0], tr[1]);
    ctx.beginPath(); ctx.ellipse(p[0], p[1], treeRx, treeRy, 0, 0, Math.PI * 2);
    ctx.fillStyle = THEME.treeFill; ctx.fill();
    ctx.strokeStyle = THEME.treeStroke; ctx.lineWidth = 0.8; ctx.stroke();
  });

  WORLD.edges.forEach(function (e) {
    const A = toPx(NODE[e.a].x, NODE[e.a].y), B = toPx(NODE[e.b].x, NODE[e.b].y);
    ctx.beginPath(); ctx.moveTo(A[0], A[1]); ctx.lineTo(B[0], B[1]);
    ctx.strokeStyle = e.covered ? THEME.roadCovered : THEME.roadUncovered;
    ctx.lineWidth = THEME.isNight ? 2.4 : 2.1;
    ctx.setLineDash(e.covered ? [] : [7, 5]);
    ctx.stroke();
  });
  ctx.setLineDash([]);

  const trail = [NODE[META.startId]];
  for (let k = 0; k < i && k < FR.length; k++) { if (FR[k].from !== FR[k].to) trail.push(NODE[FR[k].to]); }
  trail.push({ x: pose.x, y: pose.y });
  if (trail.length > 1) {
    ctx.beginPath();
    trail.forEach(function (pt, idx) {
      const p = toPx(pt.x, pt.y);
      if (idx === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
    });
    ctx.strokeStyle = THEME.isNight ? "#22d3ee" : "#0891b2";
    ctx.lineWidth = 4.6; ctx.lineCap = "round"; ctx.lineJoin = "round"; ctx.stroke();
  }

  WORLD.nodes.forEach(function (n) {
    const p = toPx(n.x, n.y);
    ctx.beginPath(); ctx.arc(p[0], p[1], 2.8, 0, Math.PI * 2);
    ctx.fillStyle = THEME.nodeDot; ctx.fill();
  });

  const pulse = 0.5 + 0.5 * Math.sin(simTime * 3.5);
  const startP = toPx(NODE[META.startId].x, NODE[META.startId].y);
  const targetP = toPx(NODE[META.targetId].x, NODE[META.targetId].y);

  ctx.beginPath();
  ctx.arc(targetP[0], targetP[1], 8.5 + pulse * 4, 0, Math.PI * 2);
  ctx.strokeStyle = "rgba(45, 212, 191, " + (0.65 - pulse * 0.35).toFixed(2) + ")";
  ctx.lineWidth = 2; ctx.stroke();

  [[startP, "#ea580c"], [targetP, "#10b981"]].forEach(function (m) {
    ctx.beginPath(); ctx.arc(m[0][0], m[0][1], 6.4, 0, Math.PI * 2);
    ctx.fillStyle = m[1]; ctx.fill();
    ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.6; ctx.stroke();
  });

  const iconScale = clamp(mapBox.scale / 5.5, 0.78, 1.05);
  WORLD.nodes.forEach(function (n) {
    const p = toPx(n.x, n.y);
    const off = ICON_OFFSETS[n.id] || [4, 15];
    const ix = p[0] + off[0] * iconScale, iy = p[1] - off[1] * iconScale;

    const drawn = drawWaypointIcon(ix, iy, n.name, n.isStart, iconScale);
    if (!drawn || n.name.toLowerCase().includes("bus stop")) return;

    const align = n.x > 76 ? "right" : "left";
    const tx = align === "right" ? (ix - 15 * iconScale) : (ix + 15 * iconScale);
    const isSpecial = n.id === META.startId || n.id === META.targetId;
    ctx.font = (isSpecial ? "700 " : "500 ") + Math.round(10.5 * clamp(iconScale, 0.85, 1.08)) + "px Inter, sans-serif";
    ctx.textAlign = align; ctx.textBaseline = "middle";
    ctx.lineWidth = 3.2; ctx.strokeStyle = THEME.labelStroke;
    ctx.strokeText(n.name, tx, iy);
    ctx.fillStyle = THEME.labelText;
    ctx.fillText(n.name, tx, iy);
  });

  obstaclePositions("ped", i, u).forEach(function (o) {
    const p = toPx(o.x, o.y);
    const dx = (-15 + 9 * o.j) * iconScale;
    const bob = o.moving ? Math.abs(Math.sin(simTime * 10 + o.j)) * 2.5 : 0;
    drawPedestrianIcon(p[0] + dx, p[1] + 8 * iconScale, iconScale, bob, "P" + (o.j + 1));
  });

  obstaclePositions("car", i, u).forEach(function (o) {
    const p = toPx(o.x, o.y);
    const dx = (15 + 9 * o.j) * iconScale;
    drawCarIcon(p[0] + dx, p[1] + 8 * iconScale, iconScale, o.flipX, "C" + (o.j + 1));
  });

  const rp = toPx(pose.x, pose.y);
  const robotBob = pose.moving ? Math.abs(Math.sin(simTime * 12)) * 2.2 : 0;
  drawRobotIcon(rp[0] + pose.wob, rp[1] - 10 * iconScale, iconScale, robotBob, pulse);

  if (RAINY) {
    ctx.strokeStyle = THEME.rainColor; ctx.lineWidth = 1.15; ctx.beginPath();
    rain.forEach(function (r) {
      r.y += dt * r.v * 1.25; r.x -= dt * r.v * 0.22;
      if (r.y > 1) { r.y = 0; r.x = Math.random() * 1.2; }
      const rx = mapBox.bgX + r.x * mapBox.bgW, ry = mapBox.bgY + r.y * mapBox.bgH;
      ctx.moveTo(rx, ry); ctx.lineTo(rx - 3.5, ry + 13);
    });
    ctx.stroke();
  }
  ctx.restore();
}

const START_AT_END = META.finished || META.animate === false || FR.length === 0;
let T = START_AT_END ? (TOTAL + HOLD) : -0.45, playing = !START_AT_END, speed = 1, ended = START_AT_END, lastTs = null, simTime = 0;
if (!playing) $("bPlay").innerHTML = "&#9654;";

function restart() {
  T = -0.45; ended = false; hudKey = ""; lastLogged = -1; playing = true;
  $("bPlay").innerHTML = "&#9208;"; resetLog();
}
function resize() {
  const st = $("stage");
  W = Math.max(320, st.clientWidth || 900); H = Math.max(300, st.clientHeight || 780);
  DPR = window.devicePixelRatio || 1;
  canvas.width = Math.round(W * DPR); canvas.height = Math.round(H * DPR);
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0); computeViewport();
}
function frame(ts) {
  const dt = lastTs === null ? 0 : Math.min(0.05, (ts - lastTs) / 1000);
  lastTs = ts; simTime += dt;
  if (playing && !ended) {
    T += dt * speed;
    if (T >= TOTAL + HOLD) { T = TOTAL + HOLD; ended = true; playing = false; $("bPlay").innerHTML = "&#9654;"; }
  }
  const loc = locate(T), i = loc.i, u = T >= TOTAL ? 1 : loc.u, pose = poseAt(i, u);
  if (T >= 0 && i >= 0) logUpTo(i);
  updateHud(i, u);
  drawScene(i, u, pose, dt, simTime);
  if (ended) notifyStreamlitFinished();
  requestAnimationFrame(frame);
}

$("bRestart").addEventListener("click", restart);
$("bPlay").addEventListener("click", function () {
  if (ended) { restart(); return; }
  playing = !playing; $("bPlay").innerHTML = playing ? "&#9208;" : "&#9654;";
});
$("bSkip").addEventListener("click", function () {
  T = TOTAL + HOLD; ended = true; playing = false; $("bPlay").innerHTML = "&#9654;";
  if (FR.length > 0) logUpTo(FR.length - 1);
  notifyStreamlitFinished();
});
$("speed").addEventListener("change", function () { speed = parseFloat($("speed").value) || 1; });
window.addEventListener("resize", resize);
window.addEventListener("keydown", function (e) { if (e.key === " ") { e.preventDefault && e.preventDefault(); $("bPlay").click(); } });

resize(); resetLog();
if (START_AT_END && FR.length > 0) { logUpTo(FR.length - 1); if (!META.finished) notifyStreamlitFinished(); }
requestAnimationFrame(frame);
})();
</script>
</body></html>
""".replace("__THEME_RENDER_JS__", THEME_RENDER_JS)


# ==============================================================================================
# 2. SINGLE-MAP MULTI-MODEL COMPARISON PLAYER TEMPLATE
#    - Consistent Right HUD (Live Ranking + Focused Model Status / Action / Rewards)
#    - Fixed Equal-Width Side-by-Side Column Step Logs separated by crisp "|" dividers
#    - Day / Evening / Night (Dark Mode + Moon) + Tactile 3D Card Styling
# ==============================================================================================
COMPARE_TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  :root {
    --ink:#e8f3f1; --muted:#9db8b4; --teal:#2dd4bf;
    --line:rgba(130,210,200,.26);
  }
  * { box-sizing:border-box; }
  html, body {
    margin:0; padding:0; background:transparent;
    font-family:Inter, system-ui, -apple-system, "Segoe UI", sans-serif;
  }
  #stage {
    position:relative; width:100%; height:__HEIGHT__px; overflow:hidden;
    border-radius:18px; background:#eef5f4;
    border:1px solid #cfe0de; border-bottom:4px solid #b5cecb;
    box-shadow:0 12px 28px rgba(14, 38, 48, 0.14);
    color:var(--ink); user-select:none;
  }
  #stage.theme-evening {
    background:#f6eee5; border-color:#e2c4a0; border-bottom-color:#c99f72;
  }
  #stage.theme-night {
    background:#0a1520; border-color:#20384e; border-bottom-color:#050c14;
    box-shadow:0 14px 32px rgba(2, 8, 16, 0.55);
  }
  #cv { position:absolute; inset:0; width:100%; height:100%; display:block; }

  /* Tactile 3D dark HUD blocks */
  .panel {
    position:absolute;
    background:linear-gradient(180deg, #173a48 0%, #0d232d 100%);
    border:1px solid var(--line);
    border-bottom:3px solid #051117;
    border-radius:13px; padding:9px 11px;
    box-shadow:inset 0 1px 0 rgba(255,255,255,0.14), 0 8px 18px rgba(6, 18, 25, 0.28);
  }
  #stage.theme-night .panel {
    background:linear-gradient(180deg, #162a3d 0%, #0d1b29 100%);
    border-color:rgba(125, 190, 235, 0.26);
    border-bottom-color:#040a11;
    box-shadow:inset 0 1px 0 rgba(200,230,255,0.14), 0 9px 22px rgba(0, 0, 0, 0.5);
  }
  .hdr {
    display:flex; align-items:center; justify-content:space-between; gap:6px;
    font-size:10.5px; font-weight:800; letter-spacing:.85px;
    color:#f5c451; margin-bottom:6px; text-transform:uppercase;
  }
  .hdr span.sub { font-size:10.5px; font-weight:650; color:#5eead4; letter-spacing:0; text-transform:none; }

  /* Top-left playback toolbar */
  #topBar {
    top:12px; left:12px; display:flex; flex-wrap:wrap; align-items:center;
    gap:8px; padding:6px 10px;
  }
  .seg {
    display:flex; gap:4px; background:rgba(0,0,0,.22);
    border-radius:10px; padding:3px; align-items:center;
    box-shadow:inset 0 2px 4px rgba(0,0,0,.35);
  }
  .seg button, .seg select {
    font:inherit; font-size:12px; font-weight:650; color:var(--ink);
    background:linear-gradient(180deg, rgba(255,255,255,.14), rgba(255,255,255,.05));
    border:1px solid rgba(255,255,255,.12);
    border-bottom:2px solid rgba(0,0,0,.45);
    border-radius:7px; padding:5px 10px; cursor:pointer;
    box-shadow:inset 0 1px 0 rgba(255,255,255,.16);
    transition:transform .08s ease, background .15s ease;
  }
  .seg select option { color:#10222e; }
  .seg button:hover { background:linear-gradient(180deg, rgba(45,212,191,.30), rgba(45,212,191,.14)); transform:translateY(-1px); }
  .seg button:active { transform:translateY(1.5px); border-bottom-width:1px; }
  #orderTag { font-size:12px; color:var(--muted); padding:0 4px; }
  #orderTag b { color:var(--ink); }

  /* Right HUD column: consistent with Single Model + Live Ranking */
  #right {
    position:absolute; top:12px; right:12px; bottom:10px; width:282px;
    display:flex; flex-direction:column; gap:8px; overflow-y:auto;
    padding-right:2px;
  }
  #right::-webkit-scrollbar { width:4px; }
  #right::-webkit-scrollbar-thumb { background:rgba(148,163,184,.35); border-radius:99px; }
  #right .panel { position:static; flex:none; }

  .rk-list { display:flex; flex-direction:column; gap:5px; }
  .rk-card {
    background:linear-gradient(180deg, rgba(255,255,255,.08), rgba(255,255,255,.03));
    border:1px solid rgba(255,255,255,.11);
    border-bottom:2px solid rgba(0,0,0,.42);
    border-left:4px solid #2dd4bf;
    border-radius:9px; padding:6px 8px; cursor:pointer;
    transition:transform .1s ease, border-color .15s ease, background .15s ease;
  }
  .rk-card:hover { transform:translateY(-1px); background:rgba(255,255,255,.11); }
  .rk-card.selected {
    background:linear-gradient(180deg, rgba(45, 212, 191, 0.20), rgba(45, 212, 191, 0.08));
    border-color:rgba(94, 234, 212, 0.65);
    box-shadow:0 0 0 1px rgba(94, 234, 212, 0.35), 0 4px 10px rgba(0,0,0,.28);
  }
  .rk-top { display:flex; align-items:center; justify-content:space-between; gap:5px; }
  .rk-left { display:flex; align-items:center; gap:5px; min-width:0; }
  .rk-pos {
    display:inline-flex; align-items:center; justify-content:center;
    min-width:22px; height:18px; padding:0 4px; border-radius:5px;
    font-size:10.5px; font-weight:800; background:rgba(255,255,255,.12); color:#e2e8f0;
  }
  .rk-pos.p1 { background:#f5c451; color:#1c1917; }
  .rk-pos.p2 { background:#cbd5e1; color:#0f172a; }
  .rk-pos.p3 { background:#d97706; color:#ffffff; }
  .rk-name { font-size:12px; font-weight:750; color:#f8fafc; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .rk-score { font-size:12px; font-weight:800; color:#86efac; white-space:nowrap; }
  .rk-score.neg { color:#fca5a5; }
  .rk-mid {
    display:flex; align-items:center; justify-content:space-between; gap:5px;
    margin-top:3px; font-size:10.5px; color:var(--muted);
  }
  .rk-badge {
    font-size:10px; font-weight:700; padding:1px 6px; border-radius:999px;
    background:rgba(56,189,248,.16); color:#7dd3fc;
  }
  .rk-badge.ok  { background:rgba(34,197,94,.20); color:#86efac; }
  .rk-badge.bad { background:rgba(248,113,113,.22); color:#fca5a5; }
  .rk-hint { font-size:10px; color:var(--muted); margin-top:4px; text-align:right; }

  .row { display:flex; justify-content:space-between; gap:8px; font-size:12px; padding:2px 0; }
  .row span:first-child { color:var(--muted); }
  .row span:last-child { font-weight:700; text-align:right; color:var(--ink); }
  .bad { color:#ff8a7a !important; }
  .ok { color:#5eead4 !important; }
  #batTrack {
    height:7px; background:rgba(0,0,0,.32); border-radius:99px;
    margin-top:5px; overflow:hidden; box-shadow:inset 0 2px 4px rgba(0,0,0,.4);
  }
  #batFill {
    height:100%; width:100%; background:#2dd4bf; border-radius:99px;
    box-shadow:inset 0 1px 0 rgba(255,255,255,.45);
    transition:width .25s ease;
  }
  #hudAction { font-size:12.5px; font-weight:700; color:#9be7ff; line-height:1.35; }
  .focus-chip {
    display:inline-flex; align-items:center; gap:5px;
    padding:2px 7px; border-radius:999px; font-size:10.5px; font-weight:750;
    color:#ffffff; letter-spacing:0; text-transform:none;
  }
  .rw { display:flex; justify-content:space-between; font-size:11px; padding:1.5px 0; color:#dbece9; }
  .rw span:last-child { font-weight:700; color:#fca5a5; }
  .rw.goal span:last-child { color:#86efac; }
  details.rw-details summary {
    list-style:none; cursor:pointer; display:flex; align-items:center; justify-content:space-between;
    font-size:10.5px; font-weight:800; letter-spacing:.85px; color:#f5c451; text-transform:uppercase;
  }
  details.rw-details summary::-webkit-details-marker { display:none; }
  details.rw-details[open] summary { margin-bottom:5px; }

  /* Fixed equal-width side-by-side column log box with full wrapped text (no truncation) */
  #logPanel {
    left:12px; right:306px; bottom:50px; height:156px;
    padding:8px 8px; overflow:hidden;
  }
  #logGrid {
    display:grid; width:100%; height:100%;
  }
  .log-col {
    display:flex; flex-direction:column; min-width:0; height:100%;
    padding:2px 7px;
    border-left:1.5px solid rgba(148, 210, 210, 0.35);
    cursor:pointer; border-radius:4px;
    transition:background .15s ease;
  }
  .log-col:first-child { border-left:none; padding-left:3px; }
  .log-col:last-child { padding-right:3px; }
  .log-col:hover { background:rgba(255, 255, 255, 0.05); }
  .log-col.active { background:rgba(45, 212, 191, 0.11); }
  .log-col-hdr {
    flex:none; display:flex; align-items:flex-start; justify-content:space-between; gap:4px;
    font-size:10.5px; font-weight:750; color:#f8fafc; line-height:1.25;
    padding-bottom:5px; margin-bottom:4px;
    border-bottom:1px solid rgba(255,255,255,0.16);
  }
  .log-col-title {
    display:flex; align-items:flex-start; gap:5px; min-width:0;
    white-space:normal; word-break:break-word;
  }
  .log-col-hdr i { width:8px; height:8px; border-radius:50%; flex:none; margin-top:3px; }
  .log-col-cnt { font-size:9.5px; color:var(--muted); font-weight:600; flex:none; white-space:nowrap; }
  .log-col-body {
    flex:1; min-height:0; overflow-y:auto;
    font-size:10.5px; line-height:1.36;
    font-family:ui-monospace, Menlo, Consolas, monospace;
    padding-right:3px;
  }
  .log-col-body::-webkit-scrollbar { width:3px; }
  .log-col-body::-webkit-scrollbar-thumb { background:rgba(148,163,184,.35); border-radius:99px; }
  .log-col-body div {
    white-space:normal;
    word-break:break-word;
    padding:2px 0;
    border-bottom:1px dashed rgba(255, 255, 255, 0.08);
  }
  .log-col-body div:last-child { border-bottom:none; }
  .log-col-body .sys { color:#7dd3fc; }
  .log-col-body .warn { color:#fcd34d; }
  .log-col-body .err { color:#fca5a5; }
  .log-col-body .good { color:#86efac; }

  /* Tactile 3D Legend bar */
  #legendBar {
    position:absolute; left:12px; bottom:10px; right:306px;
    display:flex; flex-wrap:wrap; align-items:center; justify-content:center;
    gap:12px; font-size:11.5px; color:#142c3c; font-weight:600;
    background:linear-gradient(180deg, #ffffff 0%, #eaf3f2 100%);
    border:1px solid #cce0dd; border-bottom:3px solid #b1ccc8;
    border-radius:11px; padding:6px 12px;
    box-shadow:inset 0 1px 0 #ffffff, 0 4px 10px rgba(16, 44, 60, 0.10);
  }
  #stage.theme-evening #legendBar {
    background:linear-gradient(180deg, #fffaf2 0%, #f5e2c9 100%);
    border-color:#e2c097; border-bottom-color:#c69a68; color:#3a1d0b;
  }
  #stage.theme-night #legendBar {
    background:linear-gradient(180deg, #172b3e 0%, #0e1c2b 100%);
    border-color:rgba(125, 190, 235, 0.25); border-bottom-color:#050b12;
    color:#e2f1ff;
    box-shadow:inset 0 1px 0 rgba(200,230,255,0.12), 0 6px 14px rgba(0, 0, 0, 0.45);
  }
  .leg-item { display:inline-flex; align-items:center; gap:5px; white-space:nowrap; }
  .leg-line { display:inline-block; width:18px; height:0; border-top:3.5px solid; border-radius:2px; }
  .leg-dot { display:inline-block; width:8px; height:8px; border-radius:50%; }
  .leg-sep { color:#94a3b8; opacity:.5; }

  @media (max-width: 900px) {
    #right { width:235px; }
    #logPanel, #legendBar { right:12px; }
  }
</style></head>
<body>
<div id="stage">
  <canvas id="cv"></canvas>

  <div class="panel" id="topBar">
    <div class="seg">
      <button id="bRestart" title="Restart race">&#9198;</button>
      <button id="bPlay" title="Play / Pause">&#9208;</button>
      <button id="bSkip" title="Skip to end">&#9197;</button>
      <select id="speed" title="Playback speed">
        <option value="0.5">0.5x</option>
        <option value="1" selected>1x</option>
        <option value="2">2x</option>
        <option value="4">4x</option>
      </select>
    </div>
    <div id="orderTag"></div>
  </div>

  <div id="right">
    <div class="panel" id="rankPanel">
      <div class="hdr">
        <span>Live Ranking</span>
        <span class="sub" id="syncPill">Step 0</span>
      </div>
      <div class="rk-list" id="rkList"></div>
      <div class="rk-hint">Click any model or log column to inspect</div>
    </div>

    <div class="panel" id="hudStatus">
      <div class="hdr">
        <span>Model Status</span>
        <span class="focus-chip" id="focusChip">-</span>
      </div>
      <div class="row"><span>Current location</span><span id="hLoc">-</span></div>
      <div class="row"><span>Target</span><span id="hTarget">-</span></div>
      <div class="row"><span>Condition</span><span id="hCond">-</span></div>
      <div class="row"><span>Traffic sensor</span><span id="hTraffic">-</span></div>
      <div class="row"><span>Battery</span><span id="hBat">-</span></div>
      <div id="batTrack"><div id="batFill"></div></div>
    </div>

    <div class="panel">
      <div class="hdr">
        <span>Current Action</span>
        <span class="sub" id="hCum">0 pts</span>
      </div>
      <div id="hudAction">-</div>
    </div>

    <div class="panel" id="hudRewards">
      <details class="rw-details">
        <summary><span>Rewards / Penalty</span><span style="color:#9db8b4;font-size:10px;">▾</span></summary>
        <div id="rwList"></div>
      </details>
    </div>
  </div>

  <div class="panel" id="logPanel">
    <div id="logGrid"></div>
  </div>
  <div id="legendBar"></div>
</div>

<script>
(function () {
"use strict";
const D = __DATA__;
const WORLD = D.world, META = D.meta, RUNS = D.runs || [];
const NODE = {};
WORLD.nodes.forEach(function (n) { NODE[n.id] = n; });

const $ = function (id) { return document.getElementById(id); };
const canvas = $("cv"), ctx = canvas.getContext("2d");
let W = 900, H = 860, DPR = 1;

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const lerp = (a, b, t) => a + (b - a) * t;
const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);
function escHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

const TOD = META.tod;
const RAINY = META.weather === "Rainy";
__THEME_RENDER_JS__
const THEME = getTheme(TOD, RAINY);
applyStageThemeClass(TOD);

const MODEL_STYLE = {
  "Q-Learning":            { color: "#0891b2", dark: "#164e63", light: "#a5f3fc", short: "QL" },
  "Q-Learning (Baseline)": { color: "#0891b2", dark: "#164e63", light: "#a5f3fc", short: "QL" },
  "SARSA":                 { color: "#7c3aed", dark: "#3b0764", light: "#ddd6fe", short: "SARSA" },
  "SARSA (Baseline)":      { color: "#7c3aed", dark: "#3b0764", light: "#ddd6fe", short: "SARSA" },
  "A2C":                   { color: "#ea580c", dark: "#7c2d12", light: "#fed7aa", short: "A2C" },
  "A2C (Ensemble)":         { color: "#ea580c", dark: "#7c2d12", light: "#fed7aa", short: "A2C" },
  "DQN":                   { color: "#059669", dark: "#064e3b", light: "#a7f3d0", short: "DQN" },
  "DQN (Ensemble)":         { color: "#059669", dark: "#064e3b", light: "#a7f3d0", short: "DQN" },
  "REINFORCE":             { color: "#059669", dark: "#064e3b", light: "#a7f3d0", short: "RF" },
  "Random baseline":       { color: "#e11d48", dark: "#881337", light: "#fecdd3", short: "RND" }
};
const FALLBACK_STYLES = [
  { color: "#0891b2", dark: "#164e63", light: "#a5f3fc", short: "M1" },
  { color: "#7c3aed", dark: "#3b0764", light: "#ddd6fe", short: "M2" },
  { color: "#ea580c", dark: "#7c2d12", light: "#fed7aa", short: "M3" },
  { color: "#059669", dark: "#064e3b", light: "#a7f3d0", short: "M4" },
  { color: "#e11d48", dark: "#881337", light: "#fecdd3", short: "M5" }
];
function styleFor(name, idx) { return MODEL_STYLE[name] || FALLBACK_STYLES[idx % FALLBACK_STYLES.length]; }

const MEADOWS = [
  [5, 88, 13, 7], [39, 82, 10, 5], [47, 49, 8, 6],
  [70, 12, 12, 6], [4, 5, 9, 5], [88, 72, 9, 5]
];
const TREES = [
  [4, 83], [20, 65], [25, 57], [47, 75], [58, 83], [88, 88], [96, 78],
  [5, 40], [16, 15], [35, 10], [68, 10], [76, 18], [94, 17], [96, 56]
];
const ICON_OFFSETS = {
  0: [-10, -18], 1: [0, 14], 2: [-5, 15], 3: [0, -17], 4: [3, 16],
  5: [6, 15], 17: [10, -14], 18: [-2, -15], 19: [9, -12], 26: [-3, 15],
  31: [9, 14], 33: [-12, 17]
};

const X_MIN = -1, X_MAX = 101, Y_MIN = 1, Y_MAX = 100;
let mapBox = { x: 12, y: 60, w: 600, h: 520, scaleX: 6, scaleY: 5, scale: 5 };

function computeViewport() {
  const rightReserved = W > 900 ? 306 : 12;
  const topReserved = 62;
  const bottomReserved = 216; // room for equal-width wrapped column log + legend bar
  const bgX = 12;
  const bgY = topReserved;
  const bgW = Math.max(260, W - bgX - rightReserved);
  const bgH = Math.max(220, H - bgY - bottomReserved);

  const padX = 18;
  const padY = 14;
  const drawW = Math.max(200, bgW - padX * 2);
  const drawH = Math.max(180, bgH - padY * 2);
  const scaleX = drawW / (X_MAX - X_MIN);
  const scaleY = drawH / (Y_MAX - Y_MIN);

  mapBox = {
    x: bgX + padX, y: bgY + padY, w: drawW, h: drawH,
    scaleX: scaleX, scaleY: scaleY, scale: Math.min(scaleX, scaleY),
    bgX: bgX, bgY: bgY, bgW: bgW, bgH: bgH
  };
}

function toPx(wx, wy) {
  return [mapBox.x + (wx - X_MIN) * mapBox.scaleX, mapBox.y + (Y_MAX - wy) * mapBox.scaleY];
}

function roundRectPath(x, y, w, h, r) {
  r = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function fillStroke(fill, stroke, lw) {
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw || 1; ctx.stroke(); }
}

function drawIconSprite(cx, cy, w, h, scale, flipX, fn) {
  ctx.save();
  ctx.translate(cx, cy);
  if (flipX) ctx.scale(-scale, scale); else ctx.scale(scale, scale);
  ctx.translate(-w / 2, -h / 2);
  const api = {
    rect: function (x, y, rw, rh, fill, stroke, lw) {
      ctx.beginPath(); ctx.rect(x, h - y - rh, rw, rh); fillStroke(fill, stroke, lw);
    },
    rbox: function (x, y, rw, rh, r, fill, stroke, lw) {
      roundRectPath(x, h - y - rh, rw, rh, r); fillStroke(fill, stroke, lw);
    },
    circle: function (x, y, r, fill, stroke, lw) {
      ctx.beginPath(); ctx.arc(x, h - y, r, 0, Math.PI * 2); fillStroke(fill, stroke, lw);
    },
    poly: function (pts, fill, stroke, lw) {
      ctx.beginPath();
      pts.forEach(function (p, idx) { if (idx === 0) ctx.moveTo(p[0], h - p[1]); else ctx.lineTo(p[0], h - p[1]); });
      ctx.closePath(); fillStroke(fill, stroke, lw);
    },
    line: function (pts, stroke, lw) {
      ctx.beginPath();
      pts.forEach(function (p, idx) { if (idx === 0) ctx.moveTo(p[0], h - p[1]); else ctx.lineTo(p[0], h - p[1]); });
      ctx.strokeStyle = stroke; ctx.lineWidth = lw || 1; ctx.stroke();
    },
    text: function (x, y, str, size, color) {
      ctx.fillStyle = color; ctx.font = "bold " + size + "px Inter, sans-serif";
      ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(str, x, h - y);
    }
  };
  fn(api);
  ctx.restore();
}

function drawWaypointIcon(cx, cy, name, isPickup, sc) {
  const n = name.toLowerCase();
  if (n.startsWith("roof top")) return false;
  ctx.beginPath();
  ctx.ellipse(cx, cy + 9 * sc, 11 * sc, 4 * sc, 0, 0, Math.PI * 2);
  ctx.fillStyle = THEME.isNight ? "rgba(0,0,0,0.45)" : "rgba(20,44,60,0.16)";
  ctx.fill();

  drawIconSprite(cx, cy, 30, 26, sc, false, function (g) {
    if (isPickup) {
      g.rect(5, 5, 20, 10, "#d97706", "#92400e", 0.9);
      g.poly([[3, 15], [27, 15], [24, 23], [6, 23]], "#fb923c", "#9a3412", 0.9);
      [8, 14, 20].forEach(x => g.rect(x, 15, 3, 7, "#fff7ed", null, 0));
    } else if (n.includes("swimming pool")) {
      g.rbox(3, 5, 24, 17, 3, "#38bdf8", "#0369a1", 1.1);
      [10, 15].forEach(y => g.line([[7, y], [12, y + 2], [17, y], [22, y + 2]], "#ffffff", 1.1));
    } else if (n.includes("car park") || n.includes("carpark")) {
      g.rbox(5, 4, 20, 21, 2.5, "#2563eb", "#1e40af", 1.1);
      g.text(15, 14, "P", 15, "#ffffff");
    } else if (n.includes("bus stop")) {
      g.rect(14, 3, 2, 15, "#475569", null, 0);
      g.rbox(4, 16, 22, 9, 1.5, "#0f766e", "#134e4a", 1.0);
      g.text(15, 20.5, "BUS", 6.5, "#ffffff");
    } else if (n.includes("basketball")) {
      g.rect(3, 5, 24, 17, "#e9a15b", "#92400e", 1.0);
      g.line([[15, 5], [15, 22]], "#ffffff", 0.9);
      g.circle(15, 13.5, 3.5, null, "#ffffff", 0.9);
    } else if (n.includes("library")) {
      [[5, "#2563eb"], [13, "#16a34a"], [21, "#f59e0b"]].forEach(function (b) {
        g.rect(b[0], 5, 5, 18, b[1], "#334155", 0.9);
      });
    } else {
      g.rect(5, 5, 20, 15, "#c4b49a", "#78664d", 0.95);
      g.poly([[3, 20], [15, 25], [27, 20]], "#8b7355", "#78664d", 0.95);
      [9, 18].forEach(x => g.rect(x, 9, 5, 7, THEME.isNight ? "#fde68a" : "#e0f2fe", "#64748b", 0.7));
    }
  });
  return true;
}

function drawColorRobot(cx, cy, sc, bobPx, pulse, st, rankNum, isFocused) {
  if (THEME.isNight || isFocused) {
    const glow = ctx.createRadialGradient(cx, cy + 4 * sc, 3, cx, cy + 4 * sc, (isFocused ? 28 : 22) * sc);
    glow.addColorStop(0, isFocused ? "rgba(255, 255, 255, 0.42)" : "rgba(56, 189, 248, 0.30)");
    glow.addColorStop(1, "rgba(255, 255, 255, 0)");
    ctx.fillStyle = glow;
    ctx.beginPath(); ctx.arc(cx, cy + 4 * sc, (isFocused ? 28 : 22) * sc, 0, Math.PI * 2); ctx.fill();
  }

  ctx.beginPath();
  ctx.arc(cx, cy + 10 * sc, (13 + pulse * 2.0) * sc, 0, Math.PI * 2);
  ctx.fillStyle = isFocused ? "rgba(255,255,255,0.62)" : "rgba(255,255,255,0.38)";
  ctx.fill();
  ctx.strokeStyle = st.color;
  ctx.lineWidth = isFocused ? 2.6 : 1.8;
  ctx.stroke();

  drawIconSprite(cx, cy - bobPx, 30, 38, sc * (isFocused ? 1.03 : 0.94), false, function (g) {
    [9, 21].forEach(x => g.circle(x, 4, 3.6, "#334155", "#ffffff", 0.9));
    g.rbox(6, 6, 18, 11, 2.5, st.dark, "#ffffff", 0.9);
    g.rect(8, 9, 14, 3, st.light, null, 0);
    g.rect(14, 29, 2, 5, st.dark, null, 0);
    g.circle(15, 35, 2.6 + pulse * 0.4, st.color, "#ffffff", 0.9);
    g.rbox(4, 17, 22, 12, 3.5, st.color, "#ffffff", 1.3);
    [11, 19].forEach(function (x) {
      g.circle(x, 23, 3, "#ffffff", st.dark, 0.9);
      g.circle(x, 23, 1.3, "#0f172a", null, 0);
    });
  });

  const label = "#" + rankNum + " " + st.short;
  ctx.font = "800 9.5px Inter, sans-serif";
  const tw = ctx.measureText(label).width + 9;
  const by = cy - bobPx - 23 * sc;
  roundRectPath(cx - tw / 2, by - 7.5, tw, 15, 5);
  ctx.fillStyle = st.color; ctx.fill();
  ctx.strokeStyle = isFocused ? "#fef08a" : "#ffffff";
  ctx.lineWidth = isFocused ? 1.8 : 1.2; ctx.stroke();
  ctx.fillStyle = "#ffffff";
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.fillText(label, cx, by + 0.5);
}

function drawActorTag(cx, cy, tag) {
  ctx.font = "700 9.5px Inter, sans-serif";
  const w = ctx.measureText(tag).width + 8;
  roundRectPath(cx - w / 2, cy - 6.5, w, 13, 4);
  ctx.fillStyle = THEME.isNight ? "rgba(15, 23, 42, 0.92)" : "rgba(255,255,255,0.90)";
  ctx.fill();
  ctx.fillStyle = THEME.isNight ? "#f8fafc" : "#334155";
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.fillText(tag, cx, cy + 0.5);
}

function drawPedestrianIcon(cx, cy, sc, bobPx, tag) {
  drawIconSprite(cx, cy - bobPx, 22, 33, sc * 0.92, false, function (g) {
    [6, 12].forEach(x => g.rect(x, 1, 4, 10, "#a16207", "#713f12", 0.85));
    g.rbox(3.5, 9, 15, 13, 5, "#facc15", "#854d0e", 1.2);
    g.circle(11, 27.5, 5, "#fde68a", "#854d0e", 1.2);
  });
  drawActorTag(cx, cy + 19 * sc, tag);
}

function drawCarIcon(cx, cy, sc, flipX, tag) {
  drawIconSprite(cx, cy, 38, 23, sc * 0.92, flipX, function (g) {
    g.poly([[10, 13], [13, 21], [27, 21], [30, 13]], "#ef4444", "#7f1d1d", 1.2);
    g.poly([[13, 14], [15, 19.5], [26, 19.5], [28, 14]], "#bae6fd", null, 0);
    g.rect(20, 14, 1, 5.5, "#b91c1c", null, 0);
    g.rbox(2, 6, 34, 8, 3, "#ef4444", "#7f1d1d", 1.2);
    g.circle(33.5, 10, 1.8, "#fef08a", null, 0);
    [11, 27].forEach(function (x) {
      g.circle(x, 6, 4.2, "#1f2937", "#ffffff", 0.85);
      g.circle(x, 6, 1.6, "#9ca3af", null, 0);
    });
  });
  drawActorTag(cx, cy + 15 * sc, tag);
}

// ============================== Synchronized Step Timeline ==============================
const STEP_DUR = 1.05;
const HOLD = 0.7;
const MAX_STEPS = RUNS.reduce((m, r) => Math.max(m, (r.frames || []).length), 0);
const TOTAL = MAX_STEPS * STEP_DUR;

const MASTER_FRAMES = RUNS.reduce((best, r) => ((r.frames || []).length > best.length ? r.frames : best), []);
const MASTER_INIT = RUNS.length > 0 ? RUNS[0].init : { ped: [], car: [], traffic: "Clear", battery: 25 };

const models = RUNS.map(function (run, idx) {
  return {
    idx: idx,
    run: run,
    style: styleFor(run.model, idx),
    laneOffset: idx - (RUNS.length - 1) / 2
  };
});

let focusedIdx = 0;

$("orderTag").innerHTML =
  "<b>" + escHtml(META.orderId) + "</b> &middot; " + escHtml(META.food) +
  " &middot; " + escHtml(META.weather) + " / " + escHtml(META.tod);

$("rwList").innerHTML = (META.rewards || []).map(r =>
  '<div class="rw' + (r[0] === "Goal" ? " goal" : "") + '"><span>' + escHtml(r[0]) + "</span><span>" + escHtml(r[1]) + "</span></div>"
).join("");
if (!(META.rewards || []).length) $("hudRewards").style.display = "none";

const modelLegendHtml = models.map(m =>
  '<span class="leg-item"><i class="leg-line" style="border-color:' + m.style.color + '"></i>' +
  escHtml(m.run.model) + "</span>"
).join("");

$("legendBar").innerHTML =
  modelLegendHtml +
  '<span class="leg-sep">|</span>' +
  '<span class="leg-item"><i class="leg-line" style="border-color:#64748b;border-top-width:2px"></i>Covered</span>' +
  '<span class="leg-item"><i class="leg-line" style="border-color:#f59e0b;border-top-width:2px;border-top-style:dashed"></i>Uncovered</span>' +
  '<span class="leg-item"><i class="leg-dot" style="background:#ea580c"></i>Pickup</span>' +
  '<span class="leg-item"><i class="leg-dot" style="background:#10b981"></i>Destination</span>';

// Build equal fixed-width side-by-side log columns separated by straight "|" dividers
const logGrid = $("logGrid");
logGrid.style.gridTemplateColumns = "repeat(" + Math.max(1, models.length) + ", minmax(0, 1fr))";
const logColEls = models.map(function (m) {
  const col = document.createElement("div");
  col.className = "log-col" + (m.idx === focusedIdx ? " active" : "");
  col.innerHTML =
    '<div class="log-col-hdr">' +
      '<span class="log-col-title"><i style="background:' + m.style.color + '"></i>' + escHtml(m.run.model) + '</span>' +
      '<span class="log-col-cnt">0 steps</span>' +
    '</div>' +
    '<div class="log-col-body"><div class="sys">Ready at pickup...</div></div>';
  col.addEventListener("click", function () { selectModel(m.idx); });
  logGrid.appendChild(col);
  return {
    col: col,
    cnt: col.querySelector(".log-col-cnt"),
    body: col.querySelector(".log-col-body")
  };
});

let lastLogCounts = models.map(() => -1);
let hudKey = "";
let rankKey = "";

function selectModel(idx) {
  if (idx < 0 || idx >= models.length) return;
  focusedIdx = idx;
  rankKey = "";
  hudKey = "";
  logColEls.forEach(function (el, i) {
    el.col.className = "log-col" + (i === focusedIdx ? " active" : "");
  });
}

const ACTION_TEXT = function (f) {
  if (!f) return "Ready at pickup";
  switch (f.outcome) {
    case "move": return "Move → " + NODE[f.to].name + (f.rainViolation ? " (rain!)" : "");
    case "goal": return "Arrived at " + NODE[f.to].name;
    case "wait": return "Wait (obstacle ahead)";
    case "retreat": return "Retreat (blocked)";
    case "sidestep": return "Sidestep → " + NODE[f.to].name;
    case "sidestep_failed": return "Sidestep failed";
    case "invalid": return "Invalid action";
    case "insufficient_battery": return "Not enough battery";
    case "ped_collision": return "Pedestrian collision!";
    case "car_collision": return "Vehicle collision!";
    case "battery_depleted": return "Battery depleted";
    case "timeout": return "Time limit reached";
    default: return f.outcome;
  }
};

function statusBadge(done, outcome, stepNum) {
  if (!done) return ["Step " + stepNum, ""];
  if (outcome === "goal") return ["Arrived ✓", "ok"];
  if (outcome === "ped_collision") return ["Ped crash", "bad"];
  if (outcome === "car_collision") return ["Car crash", "bad"];
  if (outcome === "battery_depleted") return ["No battery", "bad"];
  if (outcome === "timeout") return ["Timeout", "bad"];
  return ["Ended", "bad"];
}

function modelStateAt(m, t) {
  const fr = m.run.frames || [];
  if (fr.length === 0) {
    const s = NODE[META.startId];
    return {
      m: m, i: -1, u: 1, done: true, arrived: true,
      x: s.x, y: s.y, moving: false, wob: 0,
      stepNum: 0, totalSteps: 0, score: 0,
      bat: m.run.init.battery, traffic: m.run.init.traffic,
      locId: META.startId, isGoal: false, isFailed: true,
      actionText: "No steps recorded"
    };
  }

  let i, u, done;
  if (t < 0) { i = 0; u = 0; done = false; }
  else if (t >= fr.length * STEP_DUR) { i = fr.length - 1; u = 1; done = true; }
  else { const raw = t / STEP_DUR; i = Math.floor(raw); u = raw - i; done = false; }

  const f = fr[i], prev = i > 0 ? fr[i - 1] : null, arrived = done || u > 0.5;
  const A = NODE[f.from], B = NODE[f.to];
  let x = A.x, y = A.y, moving = false, wob = 0;
  if (f.from !== f.to) {
    const e = ease(u); x = lerp(A.x, B.x, e); y = lerp(A.y, B.y, e); moving = !done && u > 0.01 && u < 0.99;
  } else if (!done && f.outcome === "retreat") {
    let tx = A.x + 6, ty = A.y;
    if (f.blocked !== null && f.blocked !== undefined && NODE[f.blocked]) { tx = NODE[f.blocked].x; ty = NODE[f.blocked].y; }
    const k = 0.34 * Math.sin(Math.PI * clamp(u, 0, 1));
    x = lerp(A.x, tx, k); y = lerp(A.y, ty, k); moving = u > 0.01 && u < 0.99;
  } else if (!done && (f.outcome === "invalid" || f.outcome === "sidestep_failed")) {
    wob = Math.sin(u * Math.PI * 6) * 2.8;
  }

  const stepNum = done ? fr.length : (t < 0 ? 0 : (arrived ? f.step : f.step - 1));
  const score = t < 0 ? 0 : (arrived ? f.score : (prev ? prev.score : 0));
  const bat = t < 0 ? m.run.init.battery : (arrived ? f.battery : (prev ? prev.battery : m.run.init.battery));
  const traffic = t < 0 ? m.run.init.traffic : (arrived ? f.traffic : (prev ? prev.traffic : m.run.init.traffic));
  const locId = t < 0 ? META.startId : (arrived ? f.to : f.from);

  return {
    m: m, i: i, u: u, done: done, arrived: arrived,
    x: x, y: y, moving: moving, wob: wob,
    stepNum: stepNum, totalSteps: fr.length,
    score: score, bat: bat, traffic: traffic, locId: locId,
    isGoal: done && m.run.outcome === "goal",
    isFailed: done && m.run.outcome !== "goal",
    actionText: t < 0 ? "Dispatched" : ACTION_TEXT(f)
  };
}

function rankLiveStates(states) {
  return states.slice().sort(function (a, b) {
    if (a.isGoal !== b.isGoal) return a.isGoal ? -1 : 1;
    if (a.isGoal && b.isGoal) {
      if (b.score !== a.score) return b.score - a.score;
      if (a.totalSteps !== b.totalSteps) return a.totalSteps - b.totalSteps;
      return b.bat - a.bat;
    }
    if (a.isFailed !== b.isFailed) return a.isFailed ? 1 : -1;
    if (b.score !== a.score) return b.score - a.score;
    if (b.bat !== a.bat) return b.bat - a.bat;
    return a.m.idx - b.m.idx;
  });
}

const carFacingLeft = [];
function sharedObstacles(kind, t) {
  const out = [];
  if (MASTER_FRAMES.length === 0 || t < 0) {
    const list = kind === "ped" ? MASTER_INIT.ped : MASTER_INIT.car;
    list.forEach(function (nid, j) { const A = NODE[nid]; if (A) out.push({ x: A.x, y: A.y, moving: false, flipX: false, j: j }); });
    return out;
  }
  const clampedT = Math.min(t, MASTER_FRAMES.length * STEP_DUR - 0.0001);
  const i = Math.floor(clampedT / STEP_DUR);
  const u = t >= MASTER_FRAMES.length * STEP_DUR ? 1 : (clampedT / STEP_DUR - i);
  const f = MASTER_FRAMES[i], from = kind === "ped" ? f.pedFrom : f.carFrom, to = kind === "ped" ? f.pedTo : f.carTo;
  const e = ease(clamp(u, 0, 1));
  for (let j = 0; j < Math.min(from.length, to.length); j++) {
    const A = NODE[from[j]], B = NODE[to[j]];
    if (!A || !B) continue;
    const moving = t < MASTER_FRAMES.length * STEP_DUR && from[j] !== to[j] && u > 0.01 && u < 0.99;
    if (kind === "car" && from[j] !== to[j] && Math.abs(B.x - A.x) > 0.5) carFacingLeft[j] = B.x < A.x;
    out.push({ x: lerp(A.x, B.x, e), y: lerp(A.y, B.y, e), moving: moving, flipX: kind === "car" ? !!carFacingLeft[j] : false, j: j });
  }
  return out;
}

// ============================== Live Ranking + Model HUD + Equal-Width Column Logs ==============================
const rkList = $("rkList");

function renderLiveRanking(ranked, stepDisplay, allEnded) {
  $("syncPill").textContent = allEnded ? "Final Ranking" : ("Step " + stepDisplay + " / " + MAX_STEPS);

  const key = focusedIdx + "||" + ranked.map((st, idx) =>
    idx + ":" + st.m.idx + ":" + st.stepNum + ":" + st.score + ":" + st.bat + ":" + st.done
  ).join("|");
  if (key === rankKey) return;
  rankKey = key;

  rkList.innerHTML = ranked.map(function (st, idx) {
    const rank = idx + 1;
    const posCls = rank === 1 ? "p1" : (rank === 2 ? "p2" : (rank === 3 ? "p3" : ""));
    const badge = statusBadge(st.done, st.m.run.outcome, st.stepNum);
    const scoreCls = st.score < 0 ? "neg" : "";
    const selCls = st.m.idx === focusedIdx ? " selected" : "";
    return (
      '<div class="rk-card' + selCls + '" data-idx="' + st.m.idx + '" style="border-left-color:' + st.m.style.color + '">' +
        '<div class="rk-top">' +
          '<div class="rk-left">' +
            '<span class="rk-pos ' + posCls + '">#' + rank + '</span>' +
            '<span class="rk-name">' + escHtml(st.m.run.model) + '</span>' +
          '</div>' +
          '<span class="rk-score ' + scoreCls + '">' + (st.score > 0 ? "+" : "") + st.score + ' pts</span>' +
        '</div>' +
        '<div class="rk-mid">' +
          '<span class="rk-badge ' + badge[1] + '">' + escHtml(badge[0]) + '</span>' +
          '<span>Bat ' + st.bat + '/' + st.m.run.capacity + '</span>' +
        '</div>' +
      '</div>'
    );
  }).join("");

  Array.from(rkList.querySelectorAll(".rk-card")).forEach(function (card) {
    card.addEventListener("click", function () {
      selectModel(parseInt(card.getAttribute("data-idx"), 10));
    });
  });
}

function renderFocusedHud(st) {
  if (!st) return;
  const key = st.m.idx + ":" + st.stepNum + ":" + st.score + ":" + st.bat + ":" + st.locId + ":" + st.traffic + ":" + st.actionText;
  if (key === hudKey) return;
  hudKey = key;

  const chip = $("focusChip");
  chip.textContent = st.m.run.model;
  chip.style.background = st.m.style.color;

  $("hLoc").textContent = NODE[st.locId].name;
  $("hTarget").textContent = NODE[META.targetId].name;
  $("hCond").textContent = META.weather + " / " + META.tod;
  $("hTraffic").textContent = st.traffic;
  $("hTraffic").className = st.traffic === "Clear" ? "ok" : "bad";

  const cap = st.m.run.capacity;
  $("hBat").textContent = st.bat + " / " + cap;
  $("batFill").style.width = (100 * st.bat / cap) + "%";
  $("batFill").style.background = st.bat / cap <= 0.2 ? "#f87171" : st.bat / cap <= 0.4 ? "#fbbf24" : "#2dd4bf";

  $("hudAction").textContent = st.actionText;
  $("hCum").textContent = (st.score > 0 ? "+" : "") + st.score + " pts";
  $("hCum").style.color = st.score < 0 ? "#fca5a5" : "#86efac";
}

function renderAllColumnLogs(states, t) {
  const stepPrefix = models.length >= 4 ? "S" : "STEP ";
  states.forEach(function (st) {
    const idx = st.m.idx;
    const fr = st.m.run.frames || [];
    const count = t < 0 ? 0 : (st.done ? fr.length : Math.min(fr.length, st.i + 1));
    if (count === lastLogCounts[idx]) return;
    lastLogCounts[idx] = count;

    const colEl = logColEls[idx];
    colEl.cnt.textContent = count + (count === 1 ? " step" : " steps");
    if (count === 0) {
      colEl.body.innerHTML = '<div class="sys">Ready at ' + escHtml(NODE[META.startId].name) + '</div>';
      return;
    }

    const html = [];
    for (let k = 0; k < count; k++) {
      const f = fr[k];
      const cls = (f.outcome === "wait" || f.outcome === "retreat") ? "warn"
        : (f.outcome === "goal" ? "good" : (/collision|depleted|timeout/.test(f.outcome) ? "err" : ""));
      const txt = "[" + stepPrefix + f.step + "] " + ACTION_TEXT(f) + " (" + (f.reward > 0 ? "+" : "") + f.reward + ")";
      html.push('<div class="' + cls + '" title="' + escHtml(txt) + '">' + escHtml(txt) + "</div>");
    }
    colEl.body.innerHTML = html.join("");
    colEl.body.scrollTop = colEl.body.scrollHeight;
  });
}

// ============================== Render Single Map with All Models ==============================
const rain = [];
for (let k = 0; k < 120; k++) rain.push({ x: Math.random(), y: Math.random(), v: 0.6 + Math.random() * 0.7 });

function drawOffsetPolyline(pts, offsetPx, color, width) {
  if (pts.length < 2) return;
  ctx.beginPath();
  for (let k = 0; k < pts.length; k++) {
    const cur = pts[k], prev = k > 0 ? pts[k - 1] : cur, next = k + 1 < pts.length ? pts[k + 1] : cur;
    const dx = next[0] - prev[0], dy = next[1] - prev[1], len = Math.hypot(dx, dy) || 1;
    const px = cur[0] + (-dy / len) * offsetPx, py = cur[1] + (dx / len) * offsetPx;
    if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineCap = "round"; ctx.lineJoin = "round"; ctx.stroke();
}

function drawScene(states, ranked, t, dt, simTime) {
  ctx.fillStyle = THEME.stageBg;
  ctx.fillRect(0, 0, W, H);

  ctx.save();
  ctx.shadowColor = THEME.isNight ? "rgba(0,0,0,0.55)" : "rgba(16, 44, 60, 0.14)";
  ctx.shadowBlur = 14;
  ctx.shadowOffsetY = 5;
  roundRectPath(mapBox.bgX, mapBox.bgY, mapBox.bgW, mapBox.bgH, 14);
  ctx.fillStyle = THEME.ground;
  ctx.fill();
  ctx.restore();

  roundRectPath(mapBox.bgX, mapBox.bgY, mapBox.bgW, mapBox.bgH, 14);
  ctx.strokeStyle = THEME.border;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.save();
  roundRectPath(mapBox.bgX, mapBox.bgY, mapBox.bgW, mapBox.bgH, 14);
  ctx.clip();

  MEADOWS.forEach(function (m) {
    const p1 = toPx(m[0], m[1] + m[3]);
    roundRectPath(p1[0], p1[1], m[2] * mapBox.scaleX, m[3] * mapBox.scaleY, 1.5 * mapBox.scale);
    ctx.fillStyle = THEME.patch; ctx.fill();
  });

  drawAtmosphereLayer(ctx, mapBox, TOD, RAINY, THEME, simTime);

  const treeRx = Math.max(4.0, 1.15 * mapBox.scaleX);
  const treeRy = Math.max(3.2, 1.15 * mapBox.scaleY);
  TREES.forEach(function (tr) {
    const p = toPx(tr[0], tr[1]);
    ctx.beginPath(); ctx.ellipse(p[0], p[1], treeRx, treeRy, 0, 0, Math.PI * 2);
    ctx.fillStyle = THEME.treeFill; ctx.fill();
    ctx.strokeStyle = THEME.treeStroke; ctx.lineWidth = 0.8; ctx.stroke();
  });

  WORLD.edges.forEach(function (e) {
    const A = toPx(NODE[e.a].x, NODE[e.a].y), B = toPx(NODE[e.b].x, NODE[e.b].y);
    ctx.beginPath(); ctx.moveTo(A[0], A[1]); ctx.lineTo(B[0], B[1]);
    ctx.strokeStyle = e.covered ? THEME.roadCovered : THEME.roadUncovered;
    ctx.lineWidth = THEME.isNight ? 2.3 : 2.0;
    ctx.setLineDash(e.covered ? [] : [7, 5]);
    ctx.stroke();
  });
  ctx.setLineDash([]);

  const laneGap = models.length > 3 ? 2.6 : 3.2;
  states.forEach(function (st) {
    const fr = st.m.run.frames || [];
    const pts = [toPx(NODE[META.startId].x, NODE[META.startId].y)];
    for (let k = 0; k < st.i && k < fr.length; k++) {
      if (fr[k].from !== fr[k].to) pts.push(toPx(NODE[fr[k].to].x, NODE[fr[k].to].y));
    }
    pts.push(toPx(st.x, st.y));
    if (pts.length > 1) {
      const lw = st.m.idx === focusedIdx ? 4.4 : 3.2;
      drawOffsetPolyline(pts, st.m.laneOffset * laneGap, st.m.style.color, lw);
    }
  });

  WORLD.nodes.forEach(function (n) {
    const p = toPx(n.x, n.y);
    ctx.beginPath(); ctx.arc(p[0], p[1], 2.7, 0, Math.PI * 2);
    ctx.fillStyle = THEME.nodeDot; ctx.fill();
  });

  const pulse = 0.5 + 0.5 * Math.sin(simTime * 3.5);
  const startP = toPx(NODE[META.startId].x, NODE[META.startId].y);
  const targetP = toPx(NODE[META.targetId].x, NODE[META.targetId].y);

  ctx.beginPath();
  ctx.arc(targetP[0], targetP[1], 8.5 + pulse * 4, 0, Math.PI * 2);
  ctx.strokeStyle = "rgba(45, 212, 191, " + (0.65 - pulse * 0.35).toFixed(2) + ")";
  ctx.lineWidth = 2; ctx.stroke();

  [[startP, "#ea580c"], [targetP, "#10b981"]].forEach(function (m) {
    ctx.beginPath(); ctx.arc(m[0][0], m[0][1], 6.2, 0, Math.PI * 2);
    ctx.fillStyle = m[1]; ctx.fill();
    ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.6; ctx.stroke();
  });

  const iconScale = clamp(mapBox.scale / 5.5, 0.78, 1.05);
  WORLD.nodes.forEach(function (n) {
    const p = toPx(n.x, n.y);
    const off = ICON_OFFSETS[n.id] || [4, 15];
    const ix = p[0] + off[0] * iconScale, iy = p[1] - off[1] * iconScale;

    const drawn = drawWaypointIcon(ix, iy, n.name, n.isStart, iconScale);
    if (!drawn || n.name.toLowerCase().includes("bus stop")) return;

    const align = n.x > 76 ? "right" : "left";
    const tx = align === "right" ? (ix - 15 * iconScale) : (ix + 15 * iconScale);
    const isSpecial = n.id === META.startId || n.id === META.targetId;
    ctx.font = (isSpecial ? "700 " : "500 ") + Math.round(10.5 * clamp(iconScale, 0.85, 1.08)) + "px Inter, sans-serif";
    ctx.textAlign = align; ctx.textBaseline = "middle";
    ctx.lineWidth = 3.2; ctx.strokeStyle = THEME.labelStroke;
    ctx.strokeText(n.name, tx, iy);
    ctx.fillStyle = THEME.labelText;
    ctx.fillText(n.name, tx, iy);
  });

  sharedObstacles("ped", t).forEach(function (o) {
    const p = toPx(o.x, o.y);
    const dx = (-15 + 9 * o.j) * iconScale;
    const bob = o.moving ? Math.abs(Math.sin(simTime * 10 + o.j)) * 2.5 : 0;
    drawPedestrianIcon(p[0] + dx, p[1] + 8 * iconScale, iconScale, bob, "P" + (o.j + 1));
  });

  sharedObstacles("car", t).forEach(function (o) {
    const p = toPx(o.x, o.y);
    const dx = (15 + 9 * o.j) * iconScale;
    drawCarIcon(p[0] + dx, p[1] + 8 * iconScale, iconScale, o.flipX, "C" + (o.j + 1));
  });

  const rankOf = {};
  ranked.forEach((st, idx) => { rankOf[st.m.idx] = idx + 1; });

  const drawOrder = states.slice().sort(function (a, b) {
    if (a.m.idx === focusedIdx) return 1;
    if (b.m.idx === focusedIdx) return -1;
    return rankOf[b.m.idx] - rankOf[a.m.idx];
  });
  drawOrder.forEach(function (st) {
    const rp = toPx(st.x, st.y);
    const spreadX = st.m.laneOffset * 7.5 * iconScale;
    const robotBob = st.moving ? Math.abs(Math.sin(simTime * 12 + st.m.idx)) * 2.2 : 0;
    drawColorRobot(
      rp[0] + spreadX + st.wob,
      rp[1] - 10 * iconScale,
      iconScale,
      robotBob,
      pulse,
      st.m.style,
      rankOf[st.m.idx],
      st.m.idx === focusedIdx
    );
  });

  if (RAINY) {
    ctx.strokeStyle = THEME.rainColor; ctx.lineWidth = 1.15; ctx.beginPath();
    rain.forEach(function (r) {
      r.y += dt * r.v * 1.25; r.x -= dt * r.v * 0.22;
      if (r.y > 1) { r.y = 0; r.x = Math.random() * 1.2; }
      const rx = mapBox.bgX + r.x * mapBox.bgW, ry = mapBox.bgY + r.y * mapBox.bgH;
      ctx.moveTo(rx, ry); ctx.lineTo(rx - 3.5, ry + 13);
    });
    ctx.stroke();
  }
  ctx.restore();
}

// ============================== Main Loop & Controls ==============================
const START_AT_END = META.finished || META.animate === false || TOTAL === 0;
let T = START_AT_END ? (TOTAL + HOLD) : -0.5, playing = !START_AT_END, speed = 1, ended = START_AT_END, lastTs = null, simTime = 0;
if (!playing) $("bPlay").innerHTML = "&#9654;";

let finishSent = false;
function notifyStreamlitFinished() {
  if (finishSent || META.finished) return;
  finishSent = true;
  try { const btn = window.parent.document.querySelector(".st-key-compare_finished button"); if (btn) btn.click(); } catch (e) {}
}

function restartAll() {
  T = -0.5; ended = false; rankKey = ""; hudKey = "";
  lastLogCounts = models.map(() => -1);
  carFacingLeft.length = 0; playing = true; $("bPlay").innerHTML = "&#9208;";
}

function resize() {
  const st = $("stage");
  W = Math.max(320, st.clientWidth || 900); H = Math.max(300, st.clientHeight || 860);
  DPR = window.devicePixelRatio || 1;
  canvas.width = Math.round(W * DPR); canvas.height = Math.round(H * DPR);
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0); computeViewport();
}

function frame(ts) {
  const dt = lastTs === null ? 0 : Math.min(0.05, (ts - lastTs) / 1000);
  lastTs = ts; simTime += dt;

  if (playing && !ended) {
    T += dt * speed;
    if (T >= TOTAL + HOLD) { T = TOTAL + HOLD; ended = true; playing = false; $("bPlay").innerHTML = "&#9654;"; }
  }

  const states = models.map(m => modelStateAt(m, T));
  const ranked = rankLiveStates(states);
  const stepIdx = T < 0 ? -1 : Math.min(MAX_STEPS - 1, Math.floor(T / STEP_DUR));
  const stepDisplay = T < 0 ? 0 : Math.min(MAX_STEPS, stepIdx + 1);
  const focusedState = states[focusedIdx] || states[0];

  renderLiveRanking(ranked, stepDisplay, ended);
  renderFocusedHud(focusedState);
  renderAllColumnLogs(states, T);
  drawScene(states, ranked, T, dt, simTime);

  if (ended) notifyStreamlitFinished();
  requestAnimationFrame(frame);
}

$("bRestart").addEventListener("click", restartAll);
$("bPlay").addEventListener("click", function () {
  if (ended) { restartAll(); return; }
  playing = !playing; $("bPlay").innerHTML = playing ? "&#9208;" : "&#9654;";
});
$("bSkip").addEventListener("click", function () {
  T = TOTAL + HOLD; ended = true; playing = false; $("bPlay").innerHTML = "&#9654;";
  notifyStreamlitFinished();
});
$("speed").addEventListener("change", function () { speed = parseFloat($("speed").value) || 1; });
window.addEventListener("resize", resize);
window.addEventListener("keydown", function (e) { if (e.key === " ") { e.preventDefault && e.preventDefault(); $("bPlay").click(); } });

resize();
if (START_AT_END && !META.finished) notifyStreamlitFinished();
requestAnimationFrame(frame);
})();
</script>
</body></html>
""".replace("__THEME_RENDER_JS__", THEME_RENDER_JS)