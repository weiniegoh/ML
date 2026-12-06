"""
campus_player.py
================
Browser-side 2D live tracking player for the TAR UMT campus delivery app.
Supports:
  1. Single-model 2D live tracking (`build_player_html`)
  2. Synchronized multi-model comparison tracking (`build_compare_player_html`)
"""
import json
import math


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


def build_player_html(world, result, meta, height=760):
    """Return one self-contained HTML page that plays a single recorded 2D delivery."""
    payload = {
        "world": world,
        "meta": meta,
        "init": result["init"],
        "frames": result["frames"],
    }
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    return PLAYER_TEMPLATE.replace("__DATA__", data).replace("__HEIGHT__", str(int(height)))


def compare_player_height(num_models):
    """Compute a balanced iframe height for the multi-panel comparison grid."""
    rows = max(1, math.ceil(num_models / 2))
    panel_h = 440 if rows == 1 else 390
    return 66 + rows * panel_h + (rows - 1) * 12 + 48


def build_compare_player_html(world, results_by_model, meta, height=None):
    """Return a synchronized multi-panel 2D player playing all models side by side."""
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
# 1. SINGLE-MODEL 2D PLAYER TEMPLATE
# ==============================================================================================
PLAYER_TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  :root {
    --ink:#e8f3f1; --muted:#9db8b4; --teal:#2dd4bf;
    --panel:rgba(13,34,43,.92); --line:rgba(120,200,190,.24);
  }
  * { box-sizing:border-box; }
  html, body {
    margin:0; padding:0; background:transparent;
    font-family:Inter, system-ui, -apple-system, "Segoe UI", sans-serif;
  }
  #stage {
    position:relative; width:100%; height:__HEIGHT__px; overflow:hidden;
    border-radius:16px; background:#f0f7f6; border:1px solid #dce8e8;
    color:var(--ink); user-select:none;
  }
  #cv { position:absolute; inset:0; width:100%; height:100%; display:block; }

  .panel {
    position:absolute; background:var(--panel); border:1px solid var(--line);
    border-radius:12px; padding:10px 12px; backdrop-filter:blur(4px);
    box-shadow:0 6px 20px rgba(10, 26, 34, 0.16);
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
    display:flex; gap:3px; background:rgba(255,255,255,.07);
    border-radius:9px; padding:3px; align-items:center;
  }
  .seg button, .seg select {
    font:inherit; font-size:12px; font-weight:650; color:var(--ink);
    background:transparent; border:0; border-radius:7px; padding:5px 9px; cursor:pointer;
  }
  .seg select { background:rgba(255,255,255,.10); padding:5px 7px; }
  .seg select option { color:#10222e; }
  .seg button:hover { background:rgba(255,255,255,.14); }
  #orderTag { font-size:12px; color:var(--muted); padding:0 4px; }
  #orderTag b { color:var(--ink); }

  #right {
    position:absolute; top:12px; right:12px; width:246px;
    display:flex; flex-direction:column; gap:8px;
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
    height:7px; background:rgba(255,255,255,.15); border-radius:99px;
    margin-top:6px; overflow:hidden;
  }
  #batFill {
    height:100%; width:100%; background:#2dd4bf; border-radius:99px;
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
    left:12px; right:270px; bottom:46px; height:80px;
    font-size:11.5px; line-height:1.45; padding:8px 12px;
    font-family:ui-monospace, Menlo, Consolas, monospace;
    display:flex; flex-direction:column; justify-content:center;
  }
  #logBox div { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  #logBox .sys { color:#7dd3fc; }
  #logBox .warn { color:#fcd34d; }
  #logBox .err { color:#fca5a5; }
  #logBox .good { color:#86efac; }

  #legendBar {
    position:absolute; left:12px; bottom:10px; right:270px;
    display:flex; flex-wrap:wrap; align-items:center; justify-content:center;
    gap:14px; font-size:11.5px; color:#142c3c; font-weight:500;
    background:rgba(240,247,246,.92); border:1px solid #d5e4e2;
    border-radius:10px; padding:5px 12px;
  }
  .leg-item { display:inline-flex; align-items:center; gap:6px; white-space:nowrap; }
  .leg-line { display:inline-block; width:20px; height:0; border-top:3px solid; }
  .leg-dot { display:inline-block; width:9px; height:9px; border-radius:50%; }
  .leg-char { font-weight:800; font-size:12px; }

  @media (max-width: 860px) {
    #hudRewards, #sparkPanel { display:none; }
    #right { width:210px; }
    #logBox { left:12px; right:12px; bottom:46px; }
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
    <span class="leg-item"><i class="leg-line" style="border-color:#ad7411;border-top-width:2px;border-top-style:dashed"></i>Uncovered path</span>
    <span class="leg-item"><i class="leg-dot" style="background:#c35b17"></i>Pickup</span>
    <span class="leg-item"><i class="leg-dot" style="background:#087e73"></i>Destination</span>
    <span class="leg-item"><span class="leg-char" style="color:#9a5300">P</span>Pedestrian</span>
    <span class="leg-item"><span class="leg-char" style="color:#b42318">C</span>Car</span>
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
let W = 900, H = 760, DPR = 1;

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const lerp = (a, b, t) => a + (b - a) * t;
const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);
function escHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

const TOD = META.tod;
const RAINY = META.weather === "Rainy";
const GROUND = RAINY ? "#dcebf0" : "#dcead1";
const PATCH_COL = RAINY ? "#c6dce4" : "#c6dcb5";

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
let mapBox = { x: 12, y: 58, w: 600, h: 520, scaleX: 6, scaleY: 5, scale: 5 };

function computeViewport() {
  const rightReserved = W > 860 ? 270 : 12;
  const topReserved = 58;
  const bottomReserved = 136;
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
    x: bgX + padX,
    y: bgY + padY,
    w: drawW,
    h: drawH,
    scaleX: scaleX,
    scaleY: scaleY,
    scale: Math.min(scaleX, scaleY),
    bgX: bgX, bgY: bgY, bgW: bgW, bgH: bgH
  };
}

function toPx(wx, wy) {
  return [
    mapBox.x + (wx - X_MIN) * mapBox.scaleX,
    mapBox.y + (Y_MAX - wy) * mapBox.scaleY
  ];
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
  if (flipX) ctx.scale(-scale, scale);
  else ctx.scale(scale, scale);
  ctx.translate(-w / 2, -h / 2);
  const api = {
    rect: function (x, y, rw, rh, fill, stroke, lw) {
      ctx.beginPath();
      ctx.rect(x, h - y - rh, rw, rh);
      fillStroke(fill, stroke, lw);
    },
    rbox: function (x, y, rw, rh, r, fill, stroke, lw) {
      roundRectPath(x, h - y - rh, rw, rh, r);
      fillStroke(fill, stroke, lw);
    },
    circle: function (x, y, r, fill, stroke, lw) {
      ctx.beginPath();
      ctx.arc(x, h - y, r, 0, Math.PI * 2);
      fillStroke(fill, stroke, lw);
    },
    poly: function (pts, fill, stroke, lw) {
      ctx.beginPath();
      pts.forEach(function (p, idx) {
        if (idx === 0) ctx.moveTo(p[0], h - p[1]);
        else ctx.lineTo(p[0], h - p[1]);
      });
      ctx.closePath();
      fillStroke(fill, stroke, lw);
    },
    line: function (pts, stroke, lw) {
      ctx.beginPath();
      pts.forEach(function (p, idx) {
        if (idx === 0) ctx.moveTo(p[0], h - p[1]);
        else ctx.lineTo(p[0], h - p[1]);
      });
      ctx.strokeStyle = stroke; ctx.lineWidth = lw || 1; ctx.stroke();
    },
    text: function (x, y, str, size, color) {
      ctx.fillStyle = color;
      ctx.font = "bold " + size + "px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(str, x, h - y);
    }
  };
  fn(api);
  ctx.restore();
}

function drawWaypointIcon(cx, cy, name, isPickup, sc) {
  const n = name.toLowerCase();
  if (n.startsWith("roof top")) return false;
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
      [9, 18].forEach(x => g.rect(x, 9, 5, 7, "#e0f2fe", "#64748b", 0.7));
    }
  });
  return true;
}

function drawRobotIcon(cx, cy, sc, bobPx, pulse) {
  ctx.beginPath();
  ctx.arc(cx, cy + 12 * sc, (14 + pulse * 2.5) * sc, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(8, 145, 178, 0.16)";
  ctx.fill();
  ctx.strokeStyle = "rgba(8, 145, 178, 0.45)";
  ctx.lineWidth = 1.4;
  ctx.stroke();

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
    g.circle(33.5, 10, 1.5, "#fef08a", null, 0);
    [11, 27].forEach(function (x) {
      g.circle(x, 6, 4.2, "#1f2937", "#ffffff", 0.85);
      g.circle(x, 6, 1.6, "#9ca3af", null, 0);
    });
  });
  drawActorTag(cx, cy + 16 * sc, tag);
}

function drawActorTag(cx, cy, tag) {
  ctx.font = "700 10px Inter, sans-serif";
  const w = ctx.measureText(tag).width + 8;
  roundRectPath(cx - w / 2, cy - 7, w, 14, 4);
  ctx.fillStyle = "rgba(255,255,255,0.88)";
  ctx.fill();
  ctx.fillStyle = "#334155";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(tag, cx, cy + 0.5);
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
FR.forEach(function (f) {
  const d = frameDur(f);
  STARTS.push(TOTAL);
  DURS.push(d);
  TOTAL += d;
});
const HOLD = 0.65;

function locate(t) {
  if (FR.length === 0) return { i: -1, u: 1 };
  if (t < 0) return { i: 0, u: 0 };
  if (t >= TOTAL) return { i: FR.length - 1, u: 1 };
  let i = 0;
  for (let k = 0; k < FR.length; k++) {
    if (t >= STARTS[k]) i = k;
  }
  return { i: i, u: (t - STARTS[i]) / DURS[i] };
}

function poseAt(i, u) {
  if (i < 0 || !FR[i]) {
    const s = NODE[META.startId];
    return { x: s.x, y: s.y, moving: false, wob: 0 };
  }
  const f = FR[i], A = NODE[f.from], B = NODE[f.to];
  let x = A.x, y = A.y, moving = false, wob = 0;
  if (f.from !== f.to) {
    const e = ease(u);
    x = lerp(A.x, B.x, e);
    y = lerp(A.y, B.y, e);
    moving = u > 0.01 && u < 0.99;
  } else if (f.outcome === "retreat") {
    let tx = A.x + 6, ty = A.y;
    if (f.blocked !== null && f.blocked !== undefined && NODE[f.blocked]) {
      tx = NODE[f.blocked].x;
      ty = NODE[f.blocked].y;
    }
    const k = 0.34 * Math.sin(Math.PI * clamp(u, 0, 1));
    x = lerp(A.x, tx, k);
    y = lerp(A.y, ty, k);
    moving = u > 0.01 && u < 0.99;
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
    list.forEach(function (nid, j) {
      const A = NODE[nid];
      if (A) out.push({ x: A.x, y: A.y, moving: false, flipX: false, j: j });
    });
    return out;
  }
  const f = FR[i];
  const from = kind === "ped" ? f.pedFrom : f.carFrom;
  const to = kind === "ped" ? f.pedTo : f.carTo;
  const e = ease(clamp(u, 0, 1));
  for (let j = 0; j < Math.min(from.length, to.length); j++) {
    const A = NODE[from[j]], B = NODE[to[j]];
    if (!A || !B) continue;
    const moving = from[j] !== to[j] && u > 0.01 && u < 0.99;
    if (kind === "car" && from[j] !== to[j] && Math.abs(B.x - A.x) > 0.5) {
      carFacingLeft[j] = B.x < A.x;
    }
    out.push({
      x: lerp(A.x, B.x, e),
      y: lerp(A.y, B.y, e),
      moving: moving,
      flipX: kind === "car" ? !!carFacingLeft[j] : false,
      j: j
    });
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

$("rwList").innerHTML = META.rewards.map(r =>
  '<div class="rw' + (r[0] === "Goal" ? " goal" : "") + '"><span>' + escHtml(r[0]) + "</span><span>" + escHtml(r[1]) + "</span></div>"
).join("");
$("orderTag").innerHTML = "<b>" + escHtml(META.orderId) + "</b> &middot; " + escHtml(META.food) + " &middot; " + escHtml(META.model);

const spark = $("sp"), sctx = spark.getContext("2d");
function drawSpark(idx, partial) {
  sctx.clearRect(0, 0, spark.width, spark.height);
  const vals = [0];
  for (let k = 0; k <= idx && k < FR.length; k++) vals.push(FR[k].score);
  if (!partial && vals.length > 1) vals.pop();
  const lo = Math.min(0, Math.min.apply(null, vals));
  const hi = Math.max(1, Math.max.apply(null, vals));
  const X = k => 6 + (k / Math.max(1, FR.length)) * (spark.width - 12);
  const Y = v => spark.height - 8 - ((v - lo) / (hi - lo)) * (spark.height - 16);
  sctx.strokeStyle = "rgba(255,255,255,0.22)";
  sctx.lineWidth = 1;
  sctx.beginPath(); sctx.moveTo(0, Y(0)); sctx.lineTo(spark.width, Y(0)); sctx.stroke();
  sctx.strokeStyle = "#5eead4"; sctx.lineWidth = 3; sctx.beginPath();
  vals.forEach((v, k) => { if (k === 0) sctx.moveTo(X(k), Y(v)); else sctx.lineTo(X(k), Y(v)); });
  sctx.stroke();
  const last = vals.length - 1;
  sctx.fillStyle = "#f5c451";
  sctx.beginPath(); sctx.arc(X(last), Y(vals[last]), 4.5, 0, Math.PI * 2); sctx.fill();
}

let hudKey = "";
function updateHud(i, u) {
  const f = i >= 0 ? FR[i] : null;
  const prev = i > 0 ? FR[i - 1] : null;
  const arrived = u > 0.5;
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
  try {
    const btn = window.parent.document.querySelector(".st-key-player_finished button");
    if (btn) btn.click();
  } catch (e) {}
}

const rain = [];
for (let k = 0; k < 110; k++) rain.push({ x: Math.random(), y: Math.random(), v: 0.6 + Math.random() * 0.7 });

function drawScene(i, u, pose, dt, simTime) {
  ctx.fillStyle = "#f0f7f6";
  ctx.fillRect(0, 0, W, H);

  roundRectPath(mapBox.bgX, mapBox.bgY, mapBox.bgW, mapBox.bgH, 14);
  ctx.fillStyle = GROUND;
  ctx.fill();
  ctx.strokeStyle = "#cfe0dc";
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.save();
  roundRectPath(mapBox.bgX, mapBox.bgY, mapBox.bgW, mapBox.bgH, 14);
  ctx.clip();

  MEADOWS.forEach(function (m) {
    const p1 = toPx(m[0], m[1] + m[3]);
    const rw = m[2] * mapBox.scaleX;
    const rh = m[3] * mapBox.scaleY;
    roundRectPath(p1[0], p1[1], rw, rh, 1.5 * mapBox.scale);
    ctx.fillStyle = PATCH_COL;
    ctx.fill();
  });

  const treeRx = Math.max(4.0, 1.15 * mapBox.scaleX);
  const treeRy = Math.max(3.2, 1.15 * mapBox.scaleY);
  TREES.forEach(function (tr) {
    const p = toPx(tr[0], tr[1]);
    ctx.beginPath();
    ctx.ellipse(p[0], p[1], treeRx, treeRy, 0, 0, Math.PI * 2);
    ctx.fillStyle = "#5d9a54";
    ctx.fill();
    ctx.strokeStyle = "#3b7134";
    ctx.lineWidth = 0.8;
    ctx.stroke();
  });

  WORLD.edges.forEach(function (e) {
    const A = toPx(NODE[e.a].x, NODE[e.a].y);
    const B = toPx(NODE[e.b].x, NODE[e.b].y);
    ctx.beginPath();
    ctx.moveTo(A[0], A[1]);
    ctx.lineTo(B[0], B[1]);
    ctx.strokeStyle = e.covered ? "#64748b" : "#ad7411";
    ctx.lineWidth = 2.1;
    ctx.setLineDash(e.covered ? [] : [7, 5]);
    ctx.stroke();
  });
  ctx.setLineDash([]);

  const trail = [NODE[META.startId]];
  for (let k = 0; k < i && k < FR.length; k++) {
    if (FR[k].from !== FR[k].to) trail.push(NODE[FR[k].to]);
  }
  trail.push({ x: pose.x, y: pose.y });
  if (trail.length > 1) {
    ctx.beginPath();
    trail.forEach(function (pt, idx) {
      const p = toPx(pt.x, pt.y);
      if (idx === 0) ctx.moveTo(p[0], p[1]);
      else ctx.lineTo(p[0], p[1]);
    });
    ctx.strokeStyle = "#0891b2";
    ctx.lineWidth = 4.6;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.stroke();
  }

  WORLD.nodes.forEach(function (n) {
    const p = toPx(n.x, n.y);
    ctx.beginPath();
    ctx.arc(p[0], p[1], 2.8, 0, Math.PI * 2);
    ctx.fillStyle = "#50666e";
    ctx.fill();
  });

  const pulse = 0.5 + 0.5 * Math.sin(simTime * 3.5);
  const startP = toPx(NODE[META.startId].x, NODE[META.startId].y);
  const targetP = toPx(NODE[META.targetId].x, NODE[META.targetId].y);

  ctx.beginPath();
  ctx.arc(targetP[0], targetP[1], 8.5 + pulse * 4, 0, Math.PI * 2);
  ctx.strokeStyle = "rgba(8, 126, 115, " + (0.55 - pulse * 0.35).toFixed(2) + ")";
  ctx.lineWidth = 2;
  ctx.stroke();

  [[startP, "#c35b17"], [targetP, "#087e73"]].forEach(function (m) {
    ctx.beginPath();
    ctx.arc(m[0][0], m[0][1], 6.4, 0, Math.PI * 2);
    ctx.fillStyle = m[1];
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.6;
    ctx.stroke();
  });

  const iconScale = clamp(mapBox.scale / 5.5, 0.78, 1.05);
  WORLD.nodes.forEach(function (n) {
    const p = toPx(n.x, n.y);
    const off = ICON_OFFSETS[n.id] || [4, 15];
    const dx = off[0] * iconScale;
    const dy = off[1] * iconScale;
    const ix = p[0] + dx;
    const iy = p[1] - dy;

    const drawn = drawWaypointIcon(ix, iy, n.name, n.isStart, iconScale);
    if (!drawn || n.name.toLowerCase().includes("bus stop")) return;

    const align = n.x > 76 ? "right" : "left";
    const tx = align === "right" ? (ix - 15 * iconScale) : (ix + 15 * iconScale);
    const isSpecial = n.id === META.startId || n.id === META.targetId;
    ctx.font = (isSpecial ? "700 " : "500 ") + Math.round(10.5 * clamp(iconScale, 0.85, 1.08)) + "px Inter, sans-serif";
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    ctx.lineWidth = 3;
    ctx.strokeStyle = GROUND;
    ctx.strokeText(n.name, tx, iy);
    ctx.fillStyle = "#143c42";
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

  if (TOD === "Evening") {
    ctx.fillStyle = "rgba(255, 130, 45, 0.07)";
    ctx.fillRect(mapBox.bgX, mapBox.bgY, mapBox.bgW, mapBox.bgH);
  } else if (TOD === "Night") {
    ctx.fillStyle = "rgba(15, 32, 72, 0.14)";
    ctx.fillRect(mapBox.bgX, mapBox.bgY, mapBox.bgW, mapBox.bgH);
  }
  if (RAINY) {
    ctx.strokeStyle = "rgba(70, 125, 175, 0.38)";
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    rain.forEach(function (r) {
      r.y += dt * r.v * 1.25;
      r.x -= dt * r.v * 0.22;
      if (r.y > 1) { r.y = 0; r.x = Math.random() * 1.2; }
      const rx = mapBox.bgX + r.x * mapBox.bgW;
      const ry = mapBox.bgY + r.y * mapBox.bgH;
      ctx.moveTo(rx, ry);
      ctx.lineTo(rx - 3.5, ry + 12);
    });
    ctx.stroke();
  }

  ctx.restore();
}

const START_AT_END = META.finished || META.animate === false || FR.length === 0;
let T = START_AT_END ? (TOTAL + HOLD) : -0.45;
let playing = !START_AT_END;
let speed = 1;
let ended = START_AT_END;
let lastTs = null;
let simTime = 0;

if (!playing) $("bPlay").innerHTML = "&#9654;";

function restart() {
  T = -0.45;
  ended = false;
  hudKey = "";
  lastLogged = -1;
  playing = true;
  $("bPlay").innerHTML = "&#9208;";
  resetLog();
}

function resize() {
  const st = $("stage");
  W = Math.max(320, st.clientWidth || 900);
  H = Math.max(300, st.clientHeight || 760);
  DPR = window.devicePixelRatio || 1;
  canvas.width = Math.round(W * DPR);
  canvas.height = Math.round(H * DPR);
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  computeViewport();
}

function frame(ts) {
  const dt = lastTs === null ? 0 : Math.min(0.05, (ts - lastTs) / 1000);
  lastTs = ts;
  simTime += dt;

  if (playing && !ended) {
    T += dt * speed;
    if (T >= TOTAL + HOLD) {
      T = TOTAL + HOLD;
      ended = true;
      playing = false;
      $("bPlay").innerHTML = "&#9654;";
    }
  }

  const loc = locate(T);
  const i = loc.i;
  const u = T >= TOTAL ? 1 : loc.u;
  const pose = poseAt(i, u);

  if (T >= 0 && i >= 0) logUpTo(i);
  updateHud(i, u);
  drawScene(i, u, pose, dt, simTime);

  if (ended) notifyStreamlitFinished();
  requestAnimationFrame(frame);
}

$("bRestart").addEventListener("click", restart);
$("bPlay").addEventListener("click", function () {
  if (ended) { restart(); return; }
  playing = !playing;
  $("bPlay").innerHTML = playing ? "&#9208;" : "&#9654;";
});
$("bSkip").addEventListener("click", function () {
  T = TOTAL + HOLD;
  ended = true;
  playing = false;
  $("bPlay").innerHTML = "&#9654;";
  if (FR.length > 0) logUpTo(FR.length - 1);
  notifyStreamlitFinished();
});
$("speed").addEventListener("change", function () {
  speed = parseFloat($("speed").value) || 1;
});
window.addEventListener("resize", resize);
window.addEventListener("keydown", function (e) {
  if (e.key === " ") {
    e.preventDefault && e.preventDefault();
    $("bPlay").click();
  }
});

resize();
resetLog();
if (START_AT_END && FR.length > 0) {
  logUpTo(FR.length - 1);
  if (!META.finished) notifyStreamlitFinished();
}
requestAnimationFrame(frame);
})();
</script>
</body></html>
"""


# ==============================================================================================
# 2. SYNCHRONIZED MULTI-MODEL COMPARISON PLAYER TEMPLATE
# ==============================================================================================
COMPARE_TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  :root {
    --ink:#142c3c; --muted:#536b78; --teal:#08786d;
    --dark:#0d222b; --dark-ink:#e8f3f1; --dark-muted:#9db8b4;
    --line:#dce8e8;
  }
  * { box-sizing:border-box; }
  html, body {
    margin:0; padding:0; background:transparent;
    font-family:Inter, system-ui, -apple-system, "Segoe UI", sans-serif;
  }
  #stage {
    width:100%; height:__HEIGHT__px; display:flex; flex-direction:column; gap:10px;
    padding:10px 12px; border-radius:16px; background:#f0f7f6; border:1px solid var(--line);
    color:var(--ink); user-select:none; overflow:hidden;
  }

  /* Master synchronized toolbar */
  #topBar {
    flex:none; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between;
    gap:10px; background:rgba(13,34,43,.94); color:var(--dark-ink);
    border:1px solid rgba(120,200,190,.24); border-radius:12px; padding:7px 12px;
  }
  .tb-left { display:flex; flex-wrap:wrap; align-items:center; gap:10px; }
  .seg {
    display:flex; gap:3px; background:rgba(255,255,255,.08);
    border-radius:9px; padding:3px; align-items:center;
  }
  .seg button, .seg select {
    font:inherit; font-size:12px; font-weight:650; color:var(--dark-ink);
    background:transparent; border:0; border-radius:7px; padding:5px 9px; cursor:pointer;
  }
  .seg select { background:rgba(255,255,255,.12); padding:5px 7px; }
  .seg select option { color:#10222e; }
  .seg button:hover { background:rgba(255,255,255,.16); }
  #metaTag { font-size:12px; color:var(--dark-muted); }
  #metaTag b { color:var(--dark-ink); }
  #syncPill {
    font-size:11.5px; font-weight:700; padding:4px 10px; border-radius:999px;
    background:rgba(45,212,191,.16); color:#5eead4; white-space:nowrap;
  }

  /* Multi-panel tracking grid (2 per row, last odd card centered cleanly) */
  #grid {
    flex:1; min-height:0; display:flex; flex-wrap:wrap; justify-content:center;
    align-content:stretch; gap:12px;
  }
  .m-card {
    width:calc(50% - 6px);
    display:flex; flex-direction:column;
    background:#ffffff; border:1px solid #d2e4e2; border-radius:14px;
    overflow:hidden; box-shadow:0 5px 16px rgba(16, 44, 60, 0.08);
  }
  .m-head {
    flex:none; display:flex; align-items:center; justify-content:space-between; gap:8px;
    padding:8px 12px; background:#0d222b; color:var(--dark-ink);
  }
  .m-title { display:flex; align-items:center; gap:8px; min-width:0; }
  .m-dot { width:10px; height:10px; border-radius:50%; flex:none; }
  .m-name { font-size:13.5px; font-weight:750; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .m-badge {
    font-size:11px; font-weight:700; padding:2px 8px; border-radius:999px;
    background:rgba(148,163,184,.2); color:#cbd5e1; white-space:nowrap;
  }
  .m-badge.run { background:rgba(56,189,248,.18); color:#7dd3fc; }
  .m-badge.ok  { background:rgba(34,197,94,.20); color:#86efac; }
  .m-badge.bad { background:rgba(248,113,113,.22); color:#fca5a5; }
  .m-stats {
    display:flex; align-items:center; gap:10px; font-size:12px; font-weight:700; white-space:nowrap;
  }
  .m-stats .st-step { color:var(--dark-muted); font-weight:600; }
  .m-stats .st-score.pos { color:#86efac; }
  .m-stats .st-score.neg { color:#fca5a5; }
  .m-stats .st-bat { color:#5eead4; }

  .m-cv-wrap { flex:1; min-height:0; position:relative; background:#dcead1; }
  .m-cv { position:absolute; inset:0; width:100%; height:100%; display:block; }

  .m-foot {
    flex:none; display:flex; align-items:center; justify-content:space-between; gap:8px;
    padding:6px 11px; background:#f8fbfb; border-top:1px solid #e1eceb;
    font-size:11.5px; color:var(--ink);
  }
  .m-act {
    flex:1; min-width:0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
    font-weight:650; color:#0b5d55;
  }
  .m-act.warn { color:#9a5300; }
  .m-act.bad  { color:#b42318; }
  .m-sensor {
    flex:none; font-size:11px; font-weight:700; padding:2px 7px; border-radius:999px;
    background:#dff1ee; color:#075c54;
  }
  .m-sensor.warn { background:#fde8e4; color:#b42318; }

  /* Shared legend bar */
  #legendBar {
    flex:none; display:flex; flex-wrap:wrap; align-items:center; justify-content:center;
    gap:14px; font-size:11.5px; color:#142c3c; font-weight:500;
    background:#ffffff; border:1px solid #d5e4e2; border-radius:10px; padding:5px 12px;
  }
  .leg-item { display:inline-flex; align-items:center; gap:6px; white-space:nowrap; }
  .leg-line { display:inline-block; width:18px; height:0; border-top:3px solid; }
  .leg-dot { display:inline-block; width:9px; height:9px; border-radius:50%; }
  .leg-char { font-weight:800; font-size:12px; }

  @media (max-width: 780px) {
    .m-card { width:100%; }
  }
</style></head>
<body>
<div id="stage">
  <div id="topBar">
    <div class="tb-left">
      <div class="seg">
        <button id="bRestart" title="Restart all">&#9198;</button>
        <button id="bPlay" title="Play / Pause all">&#9208;</button>
        <button id="bSkip" title="Skip all to end">&#9197;</button>
        <select id="speed" title="Playback speed">
          <option value="0.5">0.5x</option>
          <option value="1" selected>1x</option>
          <option value="2">2x</option>
          <option value="4">4x</option>
        </select>
      </div>
      <div id="metaTag"></div>
    </div>
    <div id="syncPill">Synchronized</div>
  </div>

  <div id="grid"></div>

  <div id="legendBar">
    <span class="leg-item"><i class="leg-line" style="border-color:#0891b2"></i>Travelled route</span>
    <span class="leg-item"><i class="leg-line" style="border-color:#64748b;border-top-width:2px"></i>Covered path</span>
    <span class="leg-item"><i class="leg-line" style="border-color:#ad7411;border-top-width:2px;border-top-style:dashed"></i>Uncovered path</span>
    <span class="leg-item"><i class="leg-dot" style="background:#c35b17"></i>Pickup</span>
    <span class="leg-item"><i class="leg-dot" style="background:#087e73"></i>Destination</span>
    <span class="leg-item"><span class="leg-char" style="color:#9a5300">P</span>Pedestrian</span>
    <span class="leg-item"><span class="leg-char" style="color:#b42318">C</span>Car</span>
  </div>
</div>

<script>
(function () {
"use strict";
const D = __DATA__;
const WORLD = D.world, META = D.meta, RUNS = D.runs || [];
const NODE = {};
WORLD.nodes.forEach(function (n) { NODE[n.id] = n; });

const $ = function (id) { return document.getElementById(id); };
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const lerp = (a, b, t) => a + (b - a) * t;
const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);
function escHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

const TOD = META.tod;
const RAINY = META.weather === "Rainy";
const GROUND = RAINY ? "#dcebf0" : "#dcead1";
const PATCH_COL = RAINY ? "#c6dce4" : "#c6dcb5";
const MODEL_ACCENTS = ["#0891b2", "#7c3aed", "#d97706", "#059669", "#dc2626"];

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

$("metaTag").innerHTML =
  "<b>" + escHtml(META.orderId) + "</b> &middot; " + escHtml(META.food) +
  " &middot; " + escHtml(META.weather) + " / " + escHtml(META.tod) +
  " &middot; " + RUNS.length + " models";

function frameDur(f) {
  if (f.outcome === "wait") return 0.72;
  if (f.outcome === "retreat") return 1.05;
  if (f.outcome === "invalid" || f.outcome === "sidestep_failed") return 0.58;
  if (f.from === f.to) return 0.72;
  const a = NODE[f.from], b = NODE[f.to];
  return clamp(0.55 + Math.hypot(a.x - b.x, a.y - b.y) / 14, 0.85, 2.1);
}

const ACTION_TEXT = function (f) {
  if (!f) return "Dispatched";
  switch (f.outcome) {
    case "move": return "Move → " + NODE[f.to].name + (f.rainViolation ? " (rain!)" : "");
    case "goal": return "Arrived at " + NODE[f.to].name;
    case "wait": return "Wait (obstacle ahead)";
    case "retreat": return "Retreat (blocked)";
    case "sidestep": return "Sidestep → " + NODE[f.to].name;
    case "sidestep_failed": return "Sidestep failed";
    case "invalid": return "Invalid action";
    case "insufficient_battery": return "Low battery";
    case "ped_collision": return "Pedestrian collision!";
    case "car_collision": return "Vehicle collision!";
    case "battery_depleted": return "Battery depleted";
    case "timeout": return "Timed out";
    default: return f.outcome;
  }
};

function outcomeShort(outcome) {
  if (outcome === "goal") return ["Completed", "ok"];
  if (outcome === "ped_collision") return ["Ped collision", "bad"];
  if (outcome === "car_collision") return ["Car collision", "bad"];
  if (outcome === "battery_depleted") return ["Battery empty", "bad"];
  if (outcome === "timeout") return ["Timeout", "bad"];
  return ["Ended", "bad"];
}

// Build DOM cards and timeline state for every selected model
const grid = $("grid");
const numRows = Math.max(1, Math.ceil(RUNS.length / 2));
const rowHeightPct = "calc(" + (100 / numRows).toFixed(4) + "% - " + ((numRows - 1) * 12 / numRows).toFixed(2) + "px)";

const panels = RUNS.map(function (run, idx) {
  const accent = MODEL_ACCENTS[idx % MODEL_ACCENTS.length];
  const starts = [], durs = [];
  let total = 0;
  (run.frames || []).forEach(function (f) {
    const d = frameDur(f);
    starts.push(total);
    durs.push(d);
    total += d;
  });

  const card = document.createElement("div");
  card.className = "m-card";
  card.style.height = rowHeightPct;
  card.innerHTML =
    '<div class="m-head">' +
      '<div class="m-title">' +
        '<span class="m-dot" style="background:' + accent + '"></span>' +
        '<span class="m-name">' + escHtml(run.model) + '</span>' +
        '<span class="m-badge run">Running</span>' +
      '</div>' +
      '<div class="m-stats">' +
        '<span class="st-step">Step 0</span>' +
        '<span class="st-score pos">0 pts</span>' +
        '<span class="st-bat">' + run.init.battery + '/' + run.capacity + '</span>' +
      '</div>' +
    '</div>' +
    '<div class="m-cv-wrap"><canvas class="m-cv"></canvas></div>' +
    '<div class="m-foot">' +
      '<span class="m-act">Dispatched</span>' +
      '<span class="m-sensor">Clear</span>' +
    '</div>';
  grid.appendChild(card);

  const cvWrap = card.querySelector(".m-cv-wrap");
  const cv = card.querySelector(".m-cv");
  return {
    run: run,
    accent: accent,
    starts: starts,
    durs: durs,
    total: total,
    carFacingLeft: [],
    hudKey: "",
    cvWrap: cvWrap,
    cv: cv,
    ctx: cv.getContext("2d"),
    elBadge: card.querySelector(".m-badge"),
    elStep: card.querySelector(".st-step"),
    elScore: card.querySelector(".st-score"),
    elBat: card.querySelector(".st-bat"),
    elAct: card.querySelector(".m-act"),
    elSensor: card.querySelector(".m-sensor"),
    w: 400, h: 260,
    box: { x: 10, y: 10, w: 380, h: 240, scaleX: 3.8, scaleY: 2.4, scale: 2.4 }
  };
});

const MAX_TOTAL = panels.reduce((m, p) => Math.max(m, p.total), 0);
const HOLD = 0.7;

// ============================== Shared 2D Canvas Drawing ==============================
function roundRectPath(c, x, y, w, h, r) {
  r = Math.min(r, w / 2, h / 2);
  c.beginPath();
  c.moveTo(x + r, y);
  c.lineTo(x + w - r, y);
  c.quadraticCurveTo(x + w, y, x + w, y + r);
  c.lineTo(x + w, y + h - r);
  c.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  c.lineTo(x + r, y + h);
  c.quadraticCurveTo(x, y + h, x, y + h - r);
  c.lineTo(x, y + r);
  c.quadraticCurveTo(x, y, x + r, y);
  c.closePath();
}

function fillStroke(c, fill, stroke, lw) {
  if (fill) { c.fillStyle = fill; c.fill(); }
  if (stroke) { c.strokeStyle = stroke; c.lineWidth = lw || 1; c.stroke(); }
}

function drawIconSprite(c, cx, cy, w, h, scale, flipX, fn) {
  c.save();
  c.translate(cx, cy);
  if (flipX) c.scale(-scale, scale);
  else c.scale(scale, scale);
  c.translate(-w / 2, -h / 2);
  const api = {
    rect: function (x, y, rw, rh, fill, stroke, lw) {
      c.beginPath(); c.rect(x, h - y - rh, rw, rh); fillStroke(c, fill, stroke, lw);
    },
    rbox: function (x, y, rw, rh, r, fill, stroke, lw) {
      roundRectPath(c, x, h - y - rh, rw, rh, r); fillStroke(c, fill, stroke, lw);
    },
    circle: function (x, y, r, fill, stroke, lw) {
      c.beginPath(); c.arc(x, h - y, r, 0, Math.PI * 2); fillStroke(c, fill, stroke, lw);
    },
    poly: function (pts, fill, stroke, lw) {
      c.beginPath();
      pts.forEach(function (p, idx) {
        if (idx === 0) c.moveTo(p[0], h - p[1]); else c.lineTo(p[0], h - p[1]);
      });
      c.closePath(); fillStroke(c, fill, stroke, lw);
    },
    line: function (pts, stroke, lw) {
      c.beginPath();
      pts.forEach(function (p, idx) {
        if (idx === 0) c.moveTo(p[0], h - p[1]); else c.lineTo(p[0], h - p[1]);
      });
      c.strokeStyle = stroke; c.lineWidth = lw || 1; c.stroke();
    },
    text: function (x, y, str, size, color) {
      c.fillStyle = color;
      c.font = "bold " + size + "px Inter, sans-serif";
      c.textAlign = "center"; c.textBaseline = "middle";
      c.fillText(str, x, h - y);
    }
  };
  fn(api);
  c.restore();
}

function drawWaypointIcon(c, cx, cy, name, isPickup, sc) {
  const n = name.toLowerCase();
  if (n.startsWith("roof top")) return false;
  drawIconSprite(c, cx, cy, 30, 26, sc, false, function (g) {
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
      [9, 18].forEach(x => g.rect(x, 9, 5, 7, "#e0f2fe", "#64748b", 0.7));
    }
  });
  return true;
}

function drawRobotIcon(c, cx, cy, sc, bobPx, pulse, accent) {
  c.beginPath();
  c.arc(cx, cy + 12 * sc, (14 + pulse * 2.5) * sc, 0, Math.PI * 2);
  c.fillStyle = "rgba(8, 145, 178, 0.18)";
  c.fill();
  c.strokeStyle = accent || "#0891b2";
  c.lineWidth = 1.6;
  c.stroke();

  drawIconSprite(c, cx, cy - bobPx, 30, 38, sc * 1.12, false, function (g) {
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

function drawActorTag(c, cx, cy, tag) {
  c.font = "700 8.5px Inter, sans-serif";
  const w = c.measureText(tag).width + 6;
  roundRectPath(c, cx - w / 2, cy - 6, w, 12, 3);
  c.fillStyle = "rgba(255,255,255,0.88)";
  c.fill();
  c.fillStyle = "#334155";
  c.textAlign = "center";
  c.textBaseline = "middle";
  c.fillText(tag, cx, cy + 0.5);
}

function drawPedestrianIcon(c, cx, cy, sc, bobPx, tag) {
  drawIconSprite(c, cx, cy - bobPx, 22, 33, sc * 0.92, false, function (g) {
    [6, 12].forEach(x => g.rect(x, 1, 4, 10, "#a16207", "#713f12", 0.85));
    g.rbox(3.5, 9, 15, 13, 5, "#facc15", "#854d0e", 1.2);
    g.circle(11, 27.5, 5, "#fde68a", "#854d0e", 1.2);
  });
  drawActorTag(c, cx, cy + 18 * sc, tag);
}

function drawCarIcon(c, cx, cy, sc, flipX, tag) {
  drawIconSprite(c, cx, cy, 38, 23, sc * 0.92, flipX, function (g) {
    g.poly([[10, 13], [13, 21], [27, 21], [30, 13]], "#ef4444", "#7f1d1d", 1.2);
    g.poly([[13, 14], [15, 19.5], [26, 19.5], [28, 14]], "#bae6fd", null, 0);
    g.rect(20, 14, 1, 5.5, "#b91c1c", null, 0);
    g.rbox(2, 6, 34, 8, 3, "#ef4444", "#7f1d1d", 1.2);
    g.circle(33.5, 10, 1.5, "#fef08a", null, 0);
    [11, 27].forEach(function (x) {
      g.circle(x, 6, 4.2, "#1f2937", "#ffffff", 0.85);
      g.circle(x, 6, 1.6, "#9ca3af", null, 0);
    });
  });
  drawActorTag(c, cx, cy + 14 * sc, tag);
}

// ============================== Per-Panel Pose & Rendering ==============================
function locatePanel(p, t) {
  const fr = p.run.frames || [];
  if (fr.length === 0) return { i: -1, u: 1, done: true };
  if (t < 0) return { i: 0, u: 0, done: false };
  if (t >= p.total) return { i: fr.length - 1, u: 1, done: true };
  let i = 0;
  for (let k = 0; k < fr.length; k++) {
    if (t >= p.starts[k]) i = k;
  }
  return { i: i, u: (t - p.starts[i]) / p.durs[i], done: false };
}

function poseForPanel(p, i, u) {
  const fr = p.run.frames || [];
  if (i < 0 || !fr[i]) {
    const s = NODE[META.startId];
    return { x: s.x, y: s.y, moving: false, wob: 0 };
  }
  const f = fr[i], A = NODE[f.from], B = NODE[f.to];
  let x = A.x, y = A.y, moving = false, wob = 0;
  if (f.from !== f.to) {
    const e = ease(u);
    x = lerp(A.x, B.x, e);
    y = lerp(A.y, B.y, e);
    moving = u > 0.01 && u < 0.99;
  } else if (f.outcome === "retreat") {
    let tx = A.x + 6, ty = A.y;
    if (f.blocked !== null && f.blocked !== undefined && NODE[f.blocked]) {
      tx = NODE[f.blocked].x; ty = NODE[f.blocked].y;
    }
    const k = 0.34 * Math.sin(Math.PI * clamp(u, 0, 1));
    x = lerp(A.x, tx, k);
    y = lerp(A.y, ty, k);
    moving = u > 0.01 && u < 0.99;
  } else if (f.outcome === "invalid" || f.outcome === "sidestep_failed") {
    wob = Math.sin(u * Math.PI * 6) * 2.6;
  }
  return { x: x, y: y, moving: moving, wob: wob };
}

function obstaclesForPanel(p, kind, i, u) {
  const fr = p.run.frames || [];
  const out = [];
  if (i < 0 || !fr[i]) {
    const list = kind === "ped" ? p.run.init.ped : p.run.init.car;
    list.forEach(function (nid, j) {
      const A = NODE[nid];
      if (A) out.push({ x: A.x, y: A.y, moving: false, flipX: false, j: j });
    });
    return out;
  }
  const f = fr[i];
  const from = kind === "ped" ? f.pedFrom : f.carFrom;
  const to = kind === "ped" ? f.pedTo : f.carTo;
  const e = ease(clamp(u, 0, 1));
  for (let j = 0; j < Math.min(from.length, to.length); j++) {
    const A = NODE[from[j]], B = NODE[to[j]];
    if (!A || !B) continue;
    const moving = from[j] !== to[j] && u > 0.01 && u < 0.99;
    if (kind === "car" && from[j] !== to[j] && Math.abs(B.x - A.x) > 0.5) {
      p.carFacingLeft[j] = B.x < A.x;
    }
    out.push({
      x: lerp(A.x, B.x, e),
      y: lerp(A.y, B.y, e),
      moving: moving,
      flipX: kind === "car" ? !!p.carFacingLeft[j] : false,
      j: j
    });
  }
  return out;
}

function updatePanelHud(p, i, u, done) {
  const fr = p.run.frames || [];
  const f = i >= 0 ? fr[i] : null;
  const prev = i > 0 ? fr[i - 1] : null;
  const arrived = done || u > 0.5;
  const key = i + ":" + arrived + ":" + done;
  if (key === p.hudKey) return;
  p.hudKey = key;

  const stepNum = done ? fr.length : (f ? f.step : 0);
  const score = f ? (arrived ? f.score : (prev ? prev.score : 0)) : 0;
  const bat = f ? (arrived ? f.battery : (prev ? prev.battery : p.run.init.battery)) : p.run.init.battery;
  const traffic = f ? (arrived ? f.traffic : (prev ? prev.traffic : p.run.init.traffic)) : p.run.init.traffic;

  p.elStep.textContent = "Step " + stepNum;
  p.elScore.textContent = (score > 0 ? "+" : "") + score + " pts";
  p.elScore.className = "st-score " + (score < 0 ? "neg" : "pos");
  p.elBat.textContent = "Bat " + bat + "/" + p.run.capacity;

  if (done) {
    const info = outcomeShort(p.run.outcome);
    p.elBadge.textContent = info[0];
    p.elBadge.className = "m-badge " + info[1];
  } else {
    p.elBadge.textContent = "Running";
    p.elBadge.className = "m-badge run";
  }

  const locId = f ? (arrived ? f.to : f.from) : META.startId;
  p.elAct.textContent = NODE[locId].name + " · " + ACTION_TEXT(f);
  if (f && /collision|depleted|timeout/.test(f.outcome)) p.elAct.className = "m-act bad";
  else if (f && (f.outcome === "wait" || f.outcome === "retreat" || f.rainViolation)) p.elAct.className = "m-act warn";
  else p.elAct.className = "m-act";

  p.elSensor.textContent = traffic;
  p.elSensor.className = traffic === "Clear" ? "m-sensor" : "m-sensor warn";
}

const rain = [];
for (let k = 0; k < 65; k++) rain.push({ x: Math.random(), y: Math.random(), v: 0.6 + Math.random() * 0.7 });

function drawPanelScene(p, i, u, pose, simTime) {
  const c = p.ctx, box = p.box, fr = p.run.frames || [];
  const toPx = (wx, wy) => [box.x + (wx - X_MIN) * box.scaleX, box.y + (Y_MAX - wy) * box.scaleY];

  c.fillStyle = GROUND;
  c.fillRect(0, 0, p.w, p.h);

  MEADOWS.forEach(function (m) {
    const p1 = toPx(m[0], m[1] + m[3]);
    roundRectPath(c, p1[0], p1[1], m[2] * box.scaleX, m[3] * box.scaleY, 1.4 * box.scale);
    c.fillStyle = PATCH_COL;
    c.fill();
  });

  const treeRx = Math.max(3.0, 1.1 * box.scaleX);
  const treeRy = Math.max(2.4, 1.1 * box.scaleY);
  TREES.forEach(function (tr) {
    const pt = toPx(tr[0], tr[1]);
    c.beginPath();
    c.ellipse(pt[0], pt[1], treeRx, treeRy, 0, 0, Math.PI * 2);
    c.fillStyle = "#5d9a54"; c.fill();
    c.strokeStyle = "#3b7134"; c.lineWidth = 0.7; c.stroke();
  });

  WORLD.edges.forEach(function (e) {
    const A = toPx(NODE[e.a].x, NODE[e.a].y);
    const B = toPx(NODE[e.b].x, NODE[e.b].y);
    c.beginPath(); c.moveTo(A[0], A[1]); c.lineTo(B[0], B[1]);
    c.strokeStyle = e.covered ? "#64748b" : "#ad7411";
    c.lineWidth = 1.75;
    c.setLineDash(e.covered ? [] : [5, 4]);
    c.stroke();
  });
  c.setLineDash([]);

  const trail = [NODE[META.startId]];
  for (let k = 0; k < i && k < fr.length; k++) {
    if (fr[k].from !== fr[k].to) trail.push(NODE[fr[k].to]);
  }
  trail.push({ x: pose.x, y: pose.y });
  if (trail.length > 1) {
    c.beginPath();
    trail.forEach(function (pt, idx) {
      const xy = toPx(pt.x, pt.y);
      if (idx === 0) c.moveTo(xy[0], xy[1]); else c.lineTo(xy[0], xy[1]);
    });
    c.strokeStyle = "#0891b2";
    c.lineWidth = 3.8;
    c.lineCap = "round"; c.lineJoin = "round";
    c.stroke();
  }

  WORLD.nodes.forEach(function (n) {
    const pt = toPx(n.x, n.y);
    c.beginPath(); c.arc(pt[0], pt[1], 2.2, 0, Math.PI * 2);
    c.fillStyle = "#50666e"; c.fill();
  });

  const pulse = 0.5 + 0.5 * Math.sin(simTime * 3.5);
  const startP = toPx(NODE[META.startId].x, NODE[META.startId].y);
  const targetP = toPx(NODE[META.targetId].x, NODE[META.targetId].y);

  c.beginPath();
  c.arc(targetP[0], targetP[1], 6.5 + pulse * 3.0, 0, Math.PI * 2);
  c.strokeStyle = "rgba(8, 126, 115, " + (0.55 - pulse * 0.35).toFixed(2) + ")";
  c.lineWidth = 1.6;
  c.stroke();

  [[startP, "#c35b17"], [targetP, "#087e73"]].forEach(function (m) {
    c.beginPath(); c.arc(m[0][0], m[0][1], 5.0, 0, Math.PI * 2);
    c.fillStyle = m[1]; c.fill();
    c.strokeStyle = "#ffffff"; c.lineWidth = 1.3; c.stroke();
  });

  const iconScale = clamp(box.scale / 5.4, 0.52, 0.82);
  WORLD.nodes.forEach(function (n) {
    const pt = toPx(n.x, n.y);
    const off = ICON_OFFSETS[n.id] || [4, 15];
    const ix = pt[0] + off[0] * iconScale;
    const iy = pt[1] - off[1] * iconScale;
    const drawn = drawWaypointIcon(c, ix, iy, n.name, n.isStart, iconScale);
    if (!drawn || n.name.toLowerCase().includes("bus stop")) return;

    const align = n.x > 76 ? "right" : "left";
    const tx = align === "right" ? (ix - 14 * iconScale) : (ix + 14 * iconScale);
    const isSpecial = n.id === META.startId || n.id === META.targetId;
    c.font = (isSpecial ? "700 " : "500 ") + Math.round(9.5 * clamp(iconScale / 0.72, 0.82, 1.08)) + "px Inter, sans-serif";
    c.textAlign = align; c.textBaseline = "middle";
    c.lineWidth = 2.6; c.strokeStyle = GROUND;
    c.strokeText(n.name, tx, iy);
    c.fillStyle = "#143c42";
    c.fillText(n.name, tx, iy);
  });

  obstaclesForPanel(p, "ped", i, u).forEach(function (o) {
    const pt = toPx(o.x, o.y);
    const dx = (-13 + 8 * o.j) * iconScale;
    const bob = o.moving ? Math.abs(Math.sin(simTime * 10 + o.j)) * 2.0 : 0;
    drawPedestrianIcon(c, pt[0] + dx, pt[1] + 7 * iconScale, iconScale, bob, "P" + (o.j + 1));
  });

  obstaclesForPanel(p, "car", i, u).forEach(function (o) {
    const pt = toPx(o.x, o.y);
    const dx = (13 + 8 * o.j) * iconScale;
    drawCarIcon(c, pt[0] + dx, pt[1] + 7 * iconScale, iconScale, o.flipX, "C" + (o.j + 1));
  });

  const rp = toPx(pose.x, pose.y);
  const robotBob = pose.moving ? Math.abs(Math.sin(simTime * 12)) * 2.0 : 0;
  drawRobotIcon(c, rp[0] + pose.wob, rp[1] - 9 * iconScale, iconScale, robotBob, pulse, p.accent);

  if (TOD === "Evening") {
    c.fillStyle = "rgba(255, 130, 45, 0.07)"; c.fillRect(0, 0, p.w, p.h);
  } else if (TOD === "Night") {
    c.fillStyle = "rgba(15, 32, 72, 0.14)"; c.fillRect(0, 0, p.w, p.h);
  }
  if (RAINY) {
    c.strokeStyle = "rgba(70, 125, 175, 0.35)"; c.lineWidth = 1.0; c.beginPath();
    rain.forEach(function (r) {
      const rx = r.x * p.w, ry = r.y * p.h;
      c.moveTo(rx, ry); c.lineTo(rx - 3, ry + 10);
    });
    c.stroke();
  }
}

// ============================== Master Sync Loop ==============================
const START_AT_END = META.finished || META.animate === false || MAX_TOTAL === 0;
let T = START_AT_END ? (MAX_TOTAL + HOLD) : -0.45;
let playing = !START_AT_END;
let speed = 1;
let ended = START_AT_END;
let lastTs = null;
let simTime = 0;

if (!playing) $("bPlay").innerHTML = "&#9654;";

let finishSent = false;
function notifyStreamlitFinished() {
  if (finishSent || META.finished) return;
  finishSent = true;
  try {
    const btn = window.parent.document.querySelector(".st-key-compare_finished button");
    if (btn) btn.click();
  } catch (e) {}
}

function resizeAll() {
  const DPR = window.devicePixelRatio || 1;
  panels.forEach(function (p) {
    const w = Math.max(220, p.cvWrap.clientWidth || 400);
    const h = Math.max(160, p.cvWrap.clientHeight || 260);
    p.w = w; p.h = h;
    p.cv.width = Math.round(w * DPR);
    p.cv.height = Math.round(h * DPR);
    p.ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    const padX = 14, padY = 12;
    const drawW = Math.max(160, w - padX * 2);
    const drawH = Math.max(120, h - padY * 2);
    const scaleX = drawW / (X_MAX - X_MIN);
    const scaleY = drawH / (Y_MAX - Y_MIN);
    p.box = {
      x: padX, y: padY, w: drawW, h: drawH,
      scaleX: scaleX, scaleY: scaleY, scale: Math.min(scaleX, scaleY)
    };
  });
}

function restartAll() {
  T = -0.45;
  ended = false;
  playing = true;
  $("bPlay").innerHTML = "&#9208;";
  panels.forEach(function (p) { p.hudKey = ""; p.carFacingLeft.length = 0; });
}

function frame(ts) {
  const dt = lastTs === null ? 0 : Math.min(0.05, (ts - lastTs) / 1000);
  lastTs = ts;
  simTime += dt;

  if (RAINY) {
    rain.forEach(function (r) {
      r.y += dt * r.v * 1.25;
      r.x -= dt * r.v * 0.22;
      if (r.y > 1) { r.y = 0; r.x = Math.random() * 1.2; }
    });
  }

  if (playing && !ended) {
    T += dt * speed;
    if (T >= MAX_TOTAL + HOLD) {
      T = MAX_TOTAL + HOLD;
      ended = true;
      playing = false;
      $("bPlay").innerHTML = "&#9654;";
    }
  }

  let doneCount = 0;
  panels.forEach(function (p) {
    const loc = locatePanel(p, T);
    if (loc.done) doneCount++;
    const pose = poseForPanel(p, loc.i, loc.u);
    updatePanelHud(p, loc.i, loc.u, loc.done);
    drawPanelScene(p, loc.i, loc.u, pose, simTime);
  });

  $("syncPill").textContent = ended
    ? "All " + panels.length + " finished"
    : ("Synced · " + doneCount + "/" + panels.length + " finished");

  if (ended) notifyStreamlitFinished();
  requestAnimationFrame(frame);
}

$("bRestart").addEventListener("click", restartAll);
$("bPlay").addEventListener("click", function () {
  if (ended) { restartAll(); return; }
  playing = !playing;
  $("bPlay").innerHTML = playing ? "&#9208;" : "&#9654;";
});
$("bSkip").addEventListener("click", function () {
  T = MAX_TOTAL + HOLD;
  ended = true;
  playing = false;
  $("bPlay").innerHTML = "&#9654;";
  notifyStreamlitFinished();
});
$("speed").addEventListener("change", function () {
  speed = parseFloat($("speed").value) || 1;
});
window.addEventListener("resize", resizeAll);
window.addEventListener("keydown", function (e) {
  if (e.key === " ") {
    e.preventDefault && e.preventDefault();
    $("bPlay").click();
  }
});

resizeAll();
if (START_AT_END && !META.finished) notifyStreamlitFinished();
requestAnimationFrame(frame);
})();
</script>
</body></html>
"""