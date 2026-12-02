"""
campus_player.py
================
Browser-side live tracking player for the campus delivery app.
"""
import json
import math
import random
import zlib

# ----------------------------------------------------------------------------------------------
# 1. WORLD BUILDER (static map data derived from the environment)
# ----------------------------------------------------------------------------------------------
BUILDING_COLORS = ["#d9cfc1", "#cbd5e1", "#e7d9c4", "#d6c8b0", "#c9d6df", "#e2d4c8"]


def _kind(name, is_start):
    n = name.lower()
    if n.startswith("roof top"):
        return "roof"
    if "car park" in n or "carpark" in n:
        return "park"
    if "bus stop" in n:
        return "bus"
    if "swimming" in n:
        return "pool"
    if "basketball" in n:
        return "court"
    if "arena" in n:
        return "arena"
    if "hostel" in n:
        return "hostel"
    if "slope" in n:
        return "slope"
    if is_start:
        return "food"
    return "building"


def _seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    t = 0 if dx == dy == 0 else max(0, min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _prop_radius(kind, w, d):
    if kind == "hostel":
        return math.hypot((3 * w + 1.4) / 2.0, d / 2.0)
    return math.hypot(w / 2.0, d / 2.0)


def build_world(env):
    """Static description of the campus: nodes, roads, buildings, trees."""
    starts = set(env.start_locations)
    nodes = []
    for node_id, (x, y) in sorted(env.node_coords.items()):
        name = env.node_names[node_id]
        nodes.append({
            "id": int(node_id), "name": name,
            "x": round(float(x), 2), "y": round(float(y), 2),
            "kind": _kind(name, node_id in starts),
        })

    edges = []
    for a, neighbours in env.graph.items():
        for b in neighbours:
            if a < b:
                key = frozenset((a, b))
                edges.append({
                    "a": int(a), "b": int(b),
                    "covered": key not in env.uncovered_paths,
                    "long": key in env.longer_paths,
                })

    by_id = {n["id"]: n for n in nodes}
    edge_pts = [(by_id[e["a"]]["x"], by_id[e["a"]]["y"], by_id[e["b"]]["x"], by_id[e["b"]]["y"]) for e in edges]
    node_pts = [(n["x"], n["y"]) for n in nodes]

    # Compact footprints so buildings never overlap roads or obscure the robot
    specs = []
    for n in nodes:
        kind = n["kind"]
        if kind == "roof":
            continue
        h = zlib.crc32(n["name"].encode())
        size = {
            "building": (3.8 + (h % 2) * 0.7, 3.0 + ((h >> 3) % 2) * 0.6, 3.0 + (h >> 5) % 3),
            "food":     (4.0, 3.0, 2.7),
            "hostel":   (2.5, 2.8, 5.2),
            "park":     (5.0, 3.3, 0.0),
            "bus":      (2.4, 1.2, 1.7),
            "pool":     (4.6, 2.8, 0.0),
            "court":    (4.4, 2.8, 0.0),
            "arena":    (7.2, 4.8, 0.0),
            "slope":    (5.2, 3.4, 0.0),
        }[kind]
        eff_r = _prop_radius(kind, size[0], size[1])
        specs.append((eff_r, h, n, kind, size))

    # Place larger props first so they claim clean open pockets
    specs.sort(key=lambda item: item[0], reverse=True)

    angle_offsets = [0, 20, -20, 42, -42, 68, -68, 95, -95, 125, -125, 155, -155, 180]
    props = []
    placed = []  # (x, y, eff_r)

    for eff_r, h, n, kind, size in specs:
        vx = vy = 0.0
        for nb in env.graph[n["id"]]:
            vx += n["x"] - by_id[nb]["x"]
            vy += n["y"] - by_id[nb]["y"]
        base_ang = math.pi / 2 if math.hypot(vx, vy) < 1e-6 else math.atan2(vy, vx)

        min_d = max(3.4, eff_r + 1.8)
        max_d = eff_r + 6.4
        dists = [min_d + step * 0.75 for step in range(int((max_d - min_d) / 0.75) + 2)]

        best_clear = None   # (score, px, py) for completely clear placements
        best_any = None     # (clearance, px, py) fallback

        for d in dists:
            for deg in angle_offsets:
                ang = base_ang + math.radians(deg)
                px = n["x"] + math.cos(ang) * d
                py = n["y"] + math.sin(ang) * d
                if px < -1.5 or px > 101.5 or py < 1.0 or py > 102.5:
                    continue

                edge_clear = min(_seg_dist(px, py, ax, ay, bx, by) for ax, ay, bx, by in edge_pts) - (eff_r + 1.35)
                node_clear = min(math.hypot(px - nx, py - ny) for nx, ny in node_pts) - (eff_r + 1.45)
                prop_clear = (
                    min(math.hypot(px - ox, py - oy) - (eff_r + orad + 1.1) for ox, oy, orad in placed)
                    if placed else 10.0
                )
                clearance = min(edge_clear, node_clear, prop_clear)

                if clearance >= 0:
                    # Prefer staying close to own node and roughly facing outward
                    score = d + abs(deg) * 0.015
                    if best_clear is None or score < best_clear[0]:
                        best_clear = (score, px, py)
                else:
                    if best_any is None or clearance > best_any[0]:
                        best_any = (clearance, px, py)

        if best_clear is not None:
            _, px, py = best_clear
        elif best_any is not None:
            _, px, py = best_any
        else:
            px = max(-1.5, min(101.5, n["x"] + math.cos(base_ang) * min_d))
            py = max(1.0, min(102.5, n["y"] + math.sin(base_ang) * min_d))

        placed.append((px, py, eff_r))
        props.append({
            "type": kind, "node": n["id"], "name": n["name"],
            "x": round(px, 2), "y": round(py, 2),
            "w": round(size[0], 2), "d": round(size[1], 2), "h": round(size[2], 2),
            "yaw": round(math.atan2(py - n["y"], px - n["x"]) + math.pi / 2, 3),
            "color": BUILDING_COLORS[h % len(BUILDING_COLORS)],
        })

    # Trees: smaller and well clear of roads and buildings
    rng = random.Random(7)
    trees = []
    for _ in range(500):
        if len(trees) >= 34:
            break
        x, y = rng.uniform(-2, 102), rng.uniform(0, 103)
        if any(_seg_dist(x, y, ax, ay, bx, by) < 4.5 for ax, ay, bx, by in edge_pts):
            continue
        if any(math.hypot(x - ox, y - oy) < orad + 2.4 for ox, oy, orad in placed):
            continue
        if any(math.hypot(x - tx, y - ty) < 3.6 for tx, ty, _ in trees):
            continue
        trees.append([round(x, 1), round(y, 1), round(rng.uniform(0.75, 1.15), 2)])

    return {"nodes": nodes, "edges": edges, "props": props, "trees": trees}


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
    """Return one self-contained HTML page that plays the recorded delivery."""
    payload = {"world": world, "meta": meta, "init": result["init"], "frames": result["frames"]}
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    return (PLAYER_TEMPLATE.replace("__DATA__", data).replace("__HEIGHT__", str(int(height))))


# ----------------------------------------------------------------------------------------------
# 2. THE PLAYER (HTML + CSS + JavaScript)
# ----------------------------------------------------------------------------------------------
PLAYER_TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  :root { --ink:#e8f3f1; --muted:#9db8b4; --teal:#2dd4bf; --panel:rgba(10,26,34,.80); --line:rgba(120,200,190,.28); }
  * { box-sizing:border-box; }
  html, body { margin:0; padding:0; background:transparent; font-family:Inter, system-ui, -apple-system, "Segoe UI", sans-serif; }
  #stage { position:relative; width:100%; height:__HEIGHT__px; overflow:hidden; border-radius:16px; background:#10222e; color:var(--ink); user-select:none; }
  #cv { position:absolute; inset:0; width:100%; height:100%; display:block; }
  .panel { position:absolute; background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:9px 11px; backdrop-filter:blur(3px); }
  .hdr { font-size:11px; font-weight:800; letter-spacing:.9px; color:#f5c451; margin-bottom:5px; text-transform:uppercase; }
  #toolbar { top:12px; left:12px; display:flex; flex-wrap:wrap; gap:8px; padding:7px; }
  .seg { display:flex; gap:3px; background:rgba(255,255,255,.06); border-radius:9px; padding:3px; align-items:center; }
  .seg button, .seg select { font:inherit; font-size:12px; font-weight:650; color:var(--ink); background:transparent; border:0; border-radius:7px; padding:6px 10px; cursor:pointer; }
  .seg select { background:rgba(255,255,255,.08); padding:5px 6px; }
  .seg select option { color:#10222e; }
  .seg button:hover { background:rgba(255,255,255,.12); }
  .seg button.on { background:var(--teal); color:#06302b; }
  #orderTag { top:62px; left:12px; font-size:12px; color:var(--muted); padding:6px 10px; }
  #orderTag b { color:var(--ink); }
  #legend { top:100px; left:12px; font-size:11px; color:var(--ink); line-height:1.7; }
  #legend i { display:inline-block; width:22px; height:0; border-top:3px solid; vertical-align:middle; margin-right:7px; }
  #right { position:absolute; top:12px; right:12px; width:236px; display:flex; flex-direction:column; gap:8px; }
  #right .panel { position:static; }
  .row { display:flex; justify-content:space-between; gap:8px; font-size:12.5px; padding:2px 0; }
  .row span:first-child { color:var(--muted); }
  .row span:last-child { font-weight:700; text-align:right; }
  .bad { color:#ff8a7a; } .ok { color:#5eead4; }
  #batTrack { height:7px; background:rgba(255,255,255,.14); border-radius:99px; margin-top:5px; overflow:hidden; }
  #batFill { height:100%; width:100%; background:#2dd4bf; border-radius:99px; transition:width .3s; }
  #hudAction { font-size:13px; font-weight:650; color:#9be7ff; }
  .rw { display:flex; justify-content:space-between; font-size:11.5px; padding:1.5px 0; }
  .rw span:last-child { font-weight:700; color:#fca5a5; } .rw.goal span:last-child { color:#86efac; }
  .cum { display:flex; justify-content:space-between; align-items:baseline; margin-top:6px; padding-top:6px; border-top:1px solid var(--line); font-size:12px; }
  .cum b { font-size:20px; color:#86efac; }
  #logBox { left:12px; bottom:12px; width:min(520px, 58%); font-size:11.5px; line-height:1.55; font-family:ui-monospace, Menlo, Consolas, monospace; }
  #logBox div { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  #logBox .sys { color:#7dd3fc; } #logBox .warn { color:#fcd34d; } #logBox .err { color:#fca5a5; } #logBox .good { color:#86efac; }
  #sparkBox { right:12px; bottom:12px; width:236px; padding:8px 10px; }
  #sp { width:100%; height:64px; display:block; }

  /* Delivery complete dialog matching Figure 3 */
  #endCard {
    position:absolute; inset:0; display:none; align-items:center; justify-content:center;
    background:rgba(15, 23, 42, 0.36); z-index:20;
  }
  #endInner {
    width:min(490px, 92%); text-align:left; background:#ffffff; color:#142c3c;
    border-radius:16px; padding:24px 26px 22px; box-shadow:0 20px 55px rgba(15,23,42,.28);
  }
  .end-head { display:flex; align-items:center; justify-content:space-between; gap:12px; }
  .end-head h2 { margin:0; font-size:22px; font-weight:750; letter-spacing:-.025em; color:#142c3c; }
  .end-close {
    background:transparent; border:0; color:#536b78; font-size:22px; line-height:1;
    padding:4px 6px; border-radius:8px; cursor:pointer;
  }
  .end-close:hover { background:#f3f7f7; color:#142c3c; }
  .end-sub { margin:14px 0 18px; font-size:15px; color:#142c3c; line-height:1.45; }
  .end-bat {
    background:#f0f7f6; border:1px solid #d8eae6; border-radius:13px; padding:15px 17px; color:#142c3c;
  }
  .end-bat-head { display:flex; align-items:center; justify-content:space-between; gap:8px; }
  .end-bat-head span:first-child { font-size:14px; font-weight:720; color:#142c3c; }
  .end-badge {
    padding:3px 10px; border-radius:999px; background:#dfefec; color:#142c3c;
    font-size:12px; font-weight:700;
  }
  .end-badge.low { background:#f8ebd7; color:#815411; }
  .end-badge.critical { background:#fae2dd; color:#9a352a; }
  .end-bat-read { display:flex; align-items:baseline; justify-content:space-between; margin-top:8px; }
  .end-bat-read strong { font-size:26px; font-weight:760; letter-spacing:-.035em; line-height:1.2; color:#142c3c; }
  .end-bat-read small { font-size:13px; color:#536b78; }
  .end-bat-track { height:8px; background:#d9e8e5; border-radius:999px; overflow:hidden; margin-top:10px; }
  .end-bat-fill { height:100%; border-radius:inherit; }
  .end-summary-btn {
    margin-top:14px; width:100%; padding:10px 16px; border-radius:10px;
    background:#ffffff; color:#142c3c; border:1px solid #dce8e8;
    font:inherit; font-size:14px; font-weight:600; cursor:pointer;
  }
  .end-summary-btn:hover { background:#f3f7f7; border-color:#85c8bc; color:#075c54; }
  @media (max-width: 860px) { #hudRewards, #legend { display:none; } #right { width:200px; } #logBox { width:calc(100% - 24px); bottom:84px; } }
</style></head>
<body>
<div id="stage">
  <canvas id="cv"></canvas>
  <div class="panel" id="toolbar">
    <div class="seg"><button id="bTop">God view</button><button id="bIso" class="on">Isometric</button><button id="bFol">Follow robot</button></div>
    <div class="seg"><button id="bRestart" title="Restart">&#9198;</button><button id="bPlay" title="Play / pause">&#9208;</button><button id="bSkip" title="Skip to the end">&#9197;</button>
      <select id="speed" title="Speed"><option value="0.5">0.5x</option><option value="1" selected>1x</option><option value="2">2x</option><option value="4">4x</option></select></div>
  </div>
  <div class="panel" id="orderTag"></div>
  <div class="panel" id="legend">
    <div><i style="border-color:#38bdf8"></i>Sheltered path</div>
    <div><i style="border-color:#fb923c;border-top-style:dashed"></i>Unsheltered shortcut &#9888;</div>
    <div><i style="border-color:#22d3ee"></i>Route travelled</div>
    <div><i style="border-color:#f87171"></i>Pedestrian / car</div>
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
    <div class="panel"><div class="hdr">Action</div><div id="hudAction">-</div></div>
    <div class="panel" id="hudRewards"><div class="hdr">Rewards / Penalty</div><div id="rwList"></div>
      <div class="cum"><span>Cumulative reward</span><b id="hCum">0</b></div></div>
  </div>
  <div class="panel" id="logBox"></div>
  <div class="panel" id="sparkBox"><div class="hdr">Reward per step</div><canvas id="sp" width="440" height="128"></canvas></div>
  <div id="endCard"><div id="endInner"></div></div>
</div>

<script>
(function () {
"use strict";
const D = __DATA__;
const WORLD = D.world, META = D.meta, FR = D.frames, INIT = D.init;
const NODE = {};
WORLD.nodes.forEach(function (n) { NODE[n.id] = n; });
const $ = function (id) { return document.getElementById(id); };
const canvas = $("cv"), ctx = canvas.getContext("2d");
let W = 900, H = 600, DPR = 1;

// ============================== small math helpers ==============================
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const lerp = (a, b, t) => a + (b - a) * t;
const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);
const angDiff = (a, b) => { let d = (b - a) % (2 * Math.PI); if (d > Math.PI) d -= 2 * Math.PI; if (d < -Math.PI) d += 2 * Math.PI; return d; };

function hex2rgb(h) { return [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)]; }
function shade(h, f) { const c = hex2rgb(h); return "rgb(" + c.map(v => clamp(Math.round(v * f), 0, 255)).join(",") + ")"; }
function rgba(h, a) { const c = hex2rgb(h); return "rgba(" + c[0] + "," + c[1] + "," + c[2] + "," + a + ")"; }
function escHtml(s) { return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;"); }

// ============================== static scene data ==============================
const EDGES = WORLD.edges.map(function (e) {
  const A = NODE[e.a], B = NODE[e.b];
  const dx = B.x - A.x, dy = B.y - A.y, len = Math.hypot(dx, dy) || 1;
  return { covered: e.covered, long: e.long, a: A, b: B, ux: dx / len, uy: dy / len, len: len,
           nx: -dy / len, ny: dx / len, mx: (A.x + B.x) / 2, my: (A.y + B.y) / 2 };
});
const ROAD_HALF = 1.05;
const BX0 = Math.min.apply(null, WORLD.nodes.map(n => n.x)) - 8, BX1 = Math.max.apply(null, WORLD.nodes.map(n => n.x)) + 8;
const BY0 = Math.min.apply(null, WORLD.nodes.map(n => n.y)) - 8, BY1 = Math.max.apply(null, WORLD.nodes.map(n => n.y)) + 8;
const MCX = (BX0 + BX1) / 2, MCY = (BY0 + BY1) / 2;
const TOD = META.tod;
const RAINY = META.weather === "Rainy";
const SKY = { Day: ["#6fb6ee", "#cfeaff"], Evening: ["#f08a54", "#ffd9a6"], Night: ["#0a1430", "#26386b"] }[TOD] || ["#6fb6ee", "#cfeaff"];
const GROUND = { Day: "#8fc36b", Evening: "#7fa65a", Night: "#2f5a40" }[TOD] || "#8fc36b";

// ============================== camera (shared by all three modes) ==============================
let camMode = "iso";
const cam = { pos: [0, 0, 0], r: [1, 0, 0], u: [0, 1, 0], f: [0, 0, -1], persp: false, F: 800, s: 6, ox: 0, oy: 0, cy: 300, near: 0.7 };

function lookAt(pos, target) {
  const f = norm(sub(target, pos));
  const hint = Math.abs(f[2]) > 0.999 ? [0, 1, 0] : [0, 0, 1];
  const r = norm(cross(f, hint));
  cam.pos = pos; cam.f = f; cam.r = r; cam.u = cross(r, f);
}
function toCam(P) { const rel = sub(P, cam.pos); return [dot(rel, cam.r), dot(rel, cam.u), dot(rel, cam.f)]; }
function toScreen(c) {
  return cam.persp ? [W / 2 + (c[0] / c[2]) * cam.F, cam.cy - (c[1] / c[2]) * cam.F]
                   : [cam.ox + c[0] * cam.s, cam.oy - c[1] * cam.s];
}
function clipNear(pc) {
  if (!cam.persp) return pc;
  const out = [], nr = cam.near;
  for (let i = 0; i < pc.length; i++) {
    const a = pc[i], b = pc[(i + 1) % pc.length], ain = a[2] >= nr, bin = b[2] >= nr;
    if (ain) out.push(a);
    if (ain !== bin) { const t = (nr - a[2]) / (b[2] - a[2]); out.push([lerp(a[0], b[0], t), lerp(a[1], b[1], t), nr]); }
  }
  return out;
}
function fitOrtho() {
  cam.s = 1; cam.ox = 0; cam.oy = 0;
  let minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9;
  [BX0, BX1].forEach(function (x) { [BY0, BY1].forEach(function (y) { [0, 7].forEach(function (z) {
    const s = toScreen(toCam([x, y, z]));
    minX = Math.min(minX, s[0]); maxX = Math.max(maxX, s[0]); minY = Math.min(minY, s[1]); maxY = Math.max(maxY, s[1]);
  }); }); });
  // Keep the entire campus neatly framed between the HUD panels (slightly zoomed out)
  const leftPad = W > 920 ? 155 : 18;
  const rightPad = W > 920 ? 250 : 18;
  const topPad = 56;
  const botPad = 82;
  const availW = Math.max(240, (W - leftPad - rightPad) * 0.94);
  const availH = Math.max(200, (H - topPad - botPad) * 0.94);
  cam.s = Math.min(availW / (maxX - minX), availH / (maxY - minY));
  cam.ox = leftPad + (W - leftPad - rightPad) / 2 - cam.s * (minX + maxX) / 2;
  cam.oy = topPad + (H - topPad - botPad) / 2 - cam.s * (minY + maxY) / 2;
}
function setupCamera(rx, ry, heading) {
  if (camMode === "top") {
    cam.persp = false; lookAt([MCX, MCY, 300], [MCX, MCY, 0]); fitOrtho();
  } else if (camMode === "iso") {
    cam.persp = false;
    const az = 0.62, el = 0.78, v = [Math.sin(az) * Math.cos(el), -Math.cos(az) * Math.cos(el), Math.sin(el)];
    lookAt(add([MCX, MCY, 2], mul(v, 300)), [MCX, MCY, 2]); fitOrtho();
  } else {
    cam.persp = true; cam.F = W * 0.8; cam.cy = H * 0.46;
    const d = [Math.cos(heading), Math.sin(heading), 0];
    lookAt([rx - d[0] * 16, ry - d[1] * 16, 9.0], [rx + d[0] * 12, ry + d[1] * 12, 0.5]);
  }
}
function pxPerUnit(c) { return cam.persp ? cam.F / c[2] : cam.s; }

// ============================== drawing primitives ==============================
function offscreen(pts) {
  let a = 1e9, b = -1e9, c = 1e9, d = -1e9;
  for (let i = 0; i < pts.length; i++) { a = Math.min(a, pts[i][0]); b = Math.max(b, pts[i][0]); c = Math.min(c, pts[i][1]); d = Math.max(d, pts[i][1]); }
  return b < 0 || a > W || d < 0 || c > H;
}
function poly(P3, fill, stroke, lw) {
  const pc = clipNear(P3.map(toCam));
  if (pc.length < 3) return;
  const pts = pc.map(toScreen);
  if (offscreen(pts)) return;
  ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
  ctx.closePath();
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw || 1; ctx.stroke(); }
}
function seg(P0, P1, color, lw) {
  let a = toCam(P0), b = toCam(P1);
  if (cam.persp) {
    const nr = cam.near;
    if (a[2] < nr && b[2] < nr) return;
    if (a[2] < nr) { const t = (nr - a[2]) / (b[2] - a[2]); a = [lerp(a[0], b[0], t), lerp(a[1], b[1], t), nr]; }
    else if (b[2] < nr) { const t = (nr - b[2]) / (a[2] - b[2]); b = [lerp(b[0], a[0], t), lerp(b[1], a[1], t), nr]; }
  }
  const s0 = toScreen(a), s1 = toScreen(b);
  ctx.beginPath(); ctx.moveTo(s0[0], s0[1]); ctx.lineTo(s1[0], s1[1]);
  ctx.strokeStyle = color; ctx.lineWidth = lw || 1; ctx.stroke();
}
function bill(P) {
  const c = toCam(P);
  if (cam.persp && c[2] < cam.near) return null;
  const s = toScreen(c);
  return { x: s[0], y: s[1], k: pxPerUnit(c), z: c[2] };
}
function disc(P, radius, fill, stroke, lw) {
  const b = bill(P);
  if (!b) return;
  const rad = Math.max(1.2, radius * b.k);
  ctx.beginPath(); ctx.arc(b.x, b.y, rad, 0, Math.PI * 2);
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw || 1; ctx.stroke(); }
}
function ellipse3(x, y, rx, ry, rot, fill, z, stroke) {
  const pts = [], c = Math.cos(rot), s = Math.sin(rot);
  for (let i = 0; i < 20; i++) {
    const a = (i / 20) * Math.PI * 2, px = Math.cos(a) * rx, py = Math.sin(a) * ry;
    pts.push([x + px * c - py * s, y + px * s + py * c, z]);
  }
  poly(pts, fill, stroke, 1);
}
function rect3(cx, cy, w, d, yaw, z, fill, stroke) {
  const c = Math.cos(yaw), s = Math.sin(yaw);
  poly([[-w / 2, -d / 2], [w / 2, -d / 2], [w / 2, d / 2], [-w / 2, d / 2]]
    .map(p => [cx + p[0] * c - p[1] * s, cy + p[0] * s + p[1] * c, z]), fill, stroke, 1);
}
function drawBox(cx, cy, w, d, h, yaw, z0, topCol, sideCol, windows) {
  const c = Math.cos(yaw), s = Math.sin(yaw), z1 = z0 + h;
  const pts = [[-w / 2, -d / 2], [w / 2, -d / 2], [w / 2, d / 2], [-w / 2, d / 2]]
    .map(p => [cx + p[0] * c - p[1] * s, cy + p[0] * s + p[1] * c]);
  const faces = [];
  for (let k = 0; k < 4; k++) {
    const a = pts[k], b = pts[(k + 1) % 4];
    const n = norm([b[1] - a[1], -(b[0] - a[0]), 0]);
    const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (z0 + z1) / 2];
    const visible = cam.persp ? dot(n, sub(cam.pos, mid)) > 0 : dot(n, mul(cam.f, -1)) > 0;
    if (visible) faces.push({ a: a, b: b, n: n, depth: toCam(mid)[2] });
  }
  faces.sort((p, q) => q.depth - p.depth);
  faces.forEach(function (fc) {
    const light = 0.72 + 0.3 * Math.max(0, dot(fc.n, norm([-0.5, -0.8, 0])));
    poly([[fc.a[0], fc.a[1], z0], [fc.b[0], fc.b[1], z0], [fc.b[0], fc.b[1], z1], [fc.a[0], fc.a[1], z1]],
      shade(sideCol, light), "rgba(0,0,0,0.26)", 0.8);
    if (windows && h > 2.0) {
      [[0.30, 0.46], [0.60, 0.76]].forEach(function (band) {
        const p0 = [lerp(fc.a[0], fc.b[0], 0.14), lerp(fc.a[1], fc.b[1], 0.14)];
        const p1 = [lerp(fc.a[0], fc.b[0], 0.86), lerp(fc.a[1], fc.b[1], 0.86)];
        poly([[p0[0], p0[1], z0 + h * band[0]], [p1[0], p1[1], z0 + h * band[0]],
              [p1[0], p1[1], z0 + h * band[1]], [p0[0], p0[1], z0 + h * band[1]]], "rgba(120,175,215,0.78)");
      });
    }
  });
  const topVisible = cam.persp ? cam.pos[2] > z1 : cam.f[2] < 0;
  if (topVisible) poly(pts.map(p => [p[0], p[1], z1]), topCol, "rgba(0,0,0,0.26)", 0.8);
}
function local(cx, cy, yaw, lx, ly) {
  const c = Math.cos(yaw), s = Math.sin(yaw);
  return [cx + lx * c - ly * s, cy + lx * s + ly * c];
}

// ============================== moving things ==============================
function drawRobot(x, y, yaw, bob, t) {
  const sc = cam.persp ? 1.0 : 1.18;
  if (!cam.persp) {
    const pulse = 0.25 * Math.sin(t * 5);
    disc([x, y, 0.10], 3.1 + pulse, "rgba(6, 182, 212, 0.24)", "#ffffff", 2.0);
  }
  ellipse3(x, y, 2.2 * sc, 1.45 * sc, yaw, "rgba(0,0,0,0.32)", 0.05);
  const wheels = [[-1.05, -1.1], [1.05, -1.1], [-1.05, 1.1], [1.05, 1.1]].map(function (p) { return local(x, y, yaw, p[0] * sc, p[1] * sc); });
  wheels.forEach(function (q) { drawBox(q[0], q[1], 0.85 * sc, 0.38 * sc, 0.85 * sc, yaw, 0, "#334155", "#1f2937", false); });
  drawBox(x, y, 3.2 * sc, 2.1 * sc, 0.95 * sc, yaw, 0.55 * sc + bob, "#06b6d4", "#0e7490", false);
  const cab = local(x, y, yaw, -0.18 * sc, 0);
  drawBox(cab[0], cab[1], 1.75 * sc, 1.45 * sc, 0.78 * sc, yaw, 1.5 * sc + bob, "#f0fdff", "#0891b2", false);
  [-0.68, 0.68].forEach(function (ly) { const l = local(x, y, yaw, 1.62 * sc, ly * sc); drawBox(l[0], l[1], 0.2 * sc, 0.48 * sc, 0.28 * sc, yaw, 0.9 * sc + bob, "#fef08a", "#facc15", false); });
  disc([x, y, 2.7 * sc + bob], (0.42 + 0.08 * Math.sin(t * 6)) * sc, "#fb923c", "#ffffff", 1.4);
}
function drawCar(x, y, yaw) {
  ellipse3(x, y, 2.5, 1.4, yaw, "rgba(0,0,0,0.26)", 0.04);
  [[-1.3, -0.95], [1.3, -0.95], [-1.3, 0.95], [1.3, 0.95]].forEach(function (p) { const q = local(x, y, yaw, p[0], p[1]); drawBox(q[0], q[1], 0.95, 0.36, 0.85, yaw, 0, "#1f2937", "#111827", false); });
  drawBox(x, y, 4.1, 2.0, 0.95, yaw, 0.45, "#ef4444", "#b91c1c", false);
  const cab = local(x, y, yaw, -0.25, 0);
  drawBox(cab[0], cab[1], 2.2, 1.7, 0.8, yaw, 1.4, "#bae6fd", "#7f1d1d", false);
  [-0.7, 0.7].forEach(function (ly) { const l = local(x, y, yaw, 2.08, ly); drawBox(l[0], l[1], 0.14, 0.44, 0.26, yaw, 0.85, "#fef9c3", "#fde047", false); });
}
function drawPed(x, y, yaw, t, shirt) {
  const bob = Math.abs(Math.sin(t * 7 + x)) * 0.12;
  ellipse3(x, y, 0.72, 0.52, 0, "rgba(0,0,0,0.25)", 0.04);
  drawBox(x, y, 0.5, 0.4, 0.5, yaw, bob, "#92400e", "#713f12", false);
  drawBox(x, y, 0.8, 0.55, 1.05, yaw, 0.45 + bob, shirt, shirt, false);
  disc([x, y, 1.9 + bob], 0.34, "#fde68a", "#854d0e", 1);
}
function drawTree(x, y, sz) {
  const base = toCam([x, y, 0]);
  if (cam.persp && base[2] < cam.near) return;
  seg([x, y, 0], [x, y, 1.15 * sz], "#7c4a1d", Math.max(1.2, 0.3 * pxPerUnit(base)));
  disc([x, y, 2.1 * sz], 1.1 * sz, "#2f7d3a", "#1f5a29", 0.9);
  disc([x - 0.2 * sz, y, 2.4 * sz], 0.65 * sz, "#4fa34f");
}
function drawSign(x, y) {
  seg([x, y, 0], [x, y, 2.1], "#64748b", 1.2);
  const b = bill([x, y, 2.4]);
  if (!b) return;
  const sz = clamp(1.25 * b.k, 7, 20);
  ctx.beginPath(); ctx.moveTo(b.x, b.y - sz * 0.62); ctx.lineTo(b.x + sz * 0.6, b.y + sz * 0.42); ctx.lineTo(b.x - sz * 0.6, b.y + sz * 0.42); ctx.closePath();
  ctx.fillStyle = "#ef4444"; ctx.fill(); ctx.strokeStyle = "#ffffff"; ctx.lineWidth = Math.max(1, sz * 0.08); ctx.stroke();
  ctx.fillStyle = "#ffffff"; ctx.font = "bold " + Math.round(sz * 0.55) + "px sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.fillText("!", b.x, b.y + sz * 0.1);
}

// ============================== static things: ground, roads, props ==============================
function drawBackground() {
  if (cam.persp) {
    const phi = Math.asin(clamp(-cam.f[2], -1, 1));
    const hy = clamp(cam.cy - cam.F * Math.tan(phi), -50, H + 50);
    const bands = 14;
    for (let i = 0; i < bands; i++) {
      const t = i / (bands - 1);
      const c0 = hex2rgb(SKY[0]), c1 = hex2rgb(SKY[1]);
      ctx.fillStyle = "rgb(" + [0, 1, 2].map(k => Math.round(lerp(c0[k], c1[k], t))).join(",") + ")";
      ctx.fillRect(0, (hy * i) / bands, W, hy / bands + 1);
    }
    ctx.fillStyle = GROUND; ctx.fillRect(0, hy, W, H - hy);
    for (let i = 0; i < 6; i++) { ctx.fillStyle = "rgba(255,255,255," + (0.05 * (6 - i)) + ")"; ctx.fillRect(0, hy + i * 5, W, 5); }
  } else {
    ctx.fillStyle = GROUND; ctx.fillRect(0, 0, W, H);
    poly([[-5, -3, 0], [106, -3, 0], [106, 107, 0], [-5, 107, 0]], rgba(GROUND, 0.0), "rgba(0,0,0,0.10)", 1.5);
  }
}
function quad(p0x, p0y, p1x, p1y, nx, ny, w0, w1, z, fill) {
  poly([[p0x + nx * w0, p0y + ny * w0, z], [p1x + nx * w0, p1y + ny * w0, z], [p1x + nx * w1, p1y + ny * w1, z], [p0x + nx * w1, p0y + ny * w1, z]], fill);
}
function drawRoads(rx, ry) {
  const follow = cam.persp;
  EDGES.forEach(function (e) {
    if (follow && Math.min(Math.hypot(e.a.x - rx, e.a.y - ry), Math.hypot(e.b.x - rx, e.b.y - ry), Math.hypot(e.mx - rx, e.my - ry)) > 75) return;
    const asphalt = e.covered ? "#4d6b8f" : "#5b5f66";
    quad(e.a.x, e.a.y, e.b.x, e.b.y, e.nx, e.ny, -ROAD_HALF, ROAD_HALF, 0.02, asphalt);
    if (e.covered) {
      quad(e.a.x, e.a.y, e.b.x, e.b.y, e.nx, e.ny, ROAD_HALF - 0.22, ROAD_HALF, 0.03, "#38bdf8");
      quad(e.a.x, e.a.y, e.b.x, e.b.y, e.nx, e.ny, -ROAD_HALF, -ROAD_HALF + 0.22, 0.03, "#38bdf8");
    } else {
      for (let s = 0.5; s < e.len; s += 2.4) {
        const s1 = Math.min(e.len, s + 1.2);
        [1, -1].forEach(function (side) {
          quad(e.a.x + e.ux * s, e.a.y + e.uy * s, e.a.x + e.ux * s1, e.a.y + e.uy * s1, e.nx, e.ny, side * (ROAD_HALF - 0.22), side * ROAD_HALF, 0.03, "#fb923c");
        });
      }
    }
    const dashLimit = follow ? 45 : 1e9;
    if (Math.hypot(e.mx - rx, e.my - ry) < dashLimit) {
      for (let s = 1.0; s < e.len - 1.0; s += 3.0) {
        quad(e.a.x + e.ux * s, e.a.y + e.uy * s, e.a.x + e.ux * (s + 1.2), e.a.y + e.uy * (s + 1.2), e.nx, e.ny, -0.08, 0.08, 0.035, e.covered ? "rgba(255,255,255,0.42)" : "rgba(255,255,255,0.72)");
      }
    }
  });
  WORLD.nodes.forEach(function (n) {
    if (follow && Math.hypot(n.x - rx, n.y - ry) > 75) return;
    ellipse3(n.x, n.y, ROAD_HALF * 1.25, ROAD_HALF * 1.25, 0, "#565b63", 0.025);
  });
}
function drawCanopies(rx, ry) {
  const alpha = cam.persp ? 0.08 : (camMode === "top" ? 0.13 : 0.18);
  EDGES.forEach(function (e) {
    if (!e.covered) return;
    if (cam.persp && Math.hypot(e.mx - rx, e.my - ry) > 70) return;
    quad(e.a.x, e.a.y, e.b.x, e.b.y, e.nx, e.ny, -ROAD_HALF - 0.12, ROAD_HALF + 0.12, 2.3, "rgba(56,189,248," + alpha + ")");
    if (camMode !== "top") {
      const dirn = [e.ux, e.uy];
      for (let s = 2.0; s < e.len - 1.0; s += 8.0) {
        [1, -1].forEach(function (side) {
          const px = e.a.x + dirn[0] * s + e.nx * side * ROAD_HALF, py = e.a.y + dirn[1] * s + e.ny * side * ROAD_HALF;
          seg([px, py, 0], [px, py, 2.3], "rgba(226,240,255,0.7)", 1.1);
        });
      }
    }
  });
}
function drawFlatProps() {
  WORLD.props.forEach(function (p) {
    if (p.type === "park") {
      rect3(p.x, p.y, p.w, p.d, p.yaw, 0.03, "#7b8088", "#e5e7eb");
      const step = p.w / 5;
      for (let i = -2; i <= 2; i++) {
        const q = local(p.x, p.y, p.yaw, i * step, 0);
        rect3(q[0], q[1], 0.10, p.d * 0.72, p.yaw, 0.035, "rgba(255,255,255,0.82)", null);
      }
    } else if (p.type === "pool") {
      rect3(p.x, p.y, p.w + 0.7, p.d + 0.7, p.yaw, 0.03, "#e2e8f0", "#94a3b8");
      rect3(p.x, p.y, p.w, p.d, p.yaw, 0.05, "#38bdf8", "#0369a1");
    } else if (p.type === "court") {
      rect3(p.x, p.y, p.w, p.d, p.yaw, 0.03, "#e08a45", "#ffffff");
      rect3(p.x, p.y, 0.14, p.d, p.yaw, 0.04, "#ffffff", null);
    } else if (p.type === "arena") {
      ellipse3(p.x, p.y, p.w / 2, p.d / 2, p.yaw, "#b4533a", 0.03, "#7f2d1a");
      ellipse3(p.x, p.y, p.w * 0.36, p.d * 0.34, p.yaw, "#58a855", 0.05, "#ffffff");
    } else if (p.type === "slope") {
      ellipse3(p.x, p.y, p.w / 2, p.d / 2, p.yaw, "#78ad5a", 0.03, null);
    }
  });
}
function propItems(items, rx, ry) {
  WORLD.props.forEach(function (p0) {
    const near = Math.hypot(p0.x - rx, p0.y - ry);
    const HS = cam.persp ? (near < 14 ? 0.35 : 0.65) : (camMode === "iso" ? 0.75 : 1.0);
    const p = Object.assign({}, p0, { h: p0.h * HS });
    const dep = toCam([p.x, p.y, 0])[2];
    if (p.type === "building") {
      items.push({ d: dep, f: () => drawBox(p.x, p.y, p.w, p.d, p.h, p.yaw, 0, "#f3ede4", p.color, true) });
    } else if (p.type === "food") {
      items.push({ d: dep, f: function () {
        drawBox(p.x, p.y, p.w, p.d, p.h, p.yaw, 0, "#f59e0b", "#f1d9b8", true);
        const q = local(p.x, p.y, p.yaw, 0, -p.d * 0.52);
        drawBox(q[0], q[1], p.w * 0.9, 0.65, 0.25, p.yaw, p.h * 0.68, "#fb923c", "#ea580c", false);
      } });
    } else if (p.type === "hostel") {
      [-1, 0, 1].forEach(function (k) {
        const q = local(p.x, p.y, p.yaw, k * (p.w + 0.5), 0);
        const towerH = p.h * (1 - Math.abs(k) * 0.22);
        items.push({ d: toCam([q[0], q[1], 0])[2], f: () => drawBox(q[0], q[1], p.w, p.d, towerH, p.yaw, 0, "#eee7dc", "#d8cbb8", true) });
      });
    } else if (p.type === "bus") {
      items.push({ d: dep, f: function () {
        drawBox(p.x, p.y, p.w, p.d, 0.22, p.yaw, 1.7, "#0f766e", "#115e59", false);
        [-1, 1].forEach(function (s) {
          const q = local(p.x, p.y, p.yaw, s * p.w * 0.42, 0);
          seg([q[0], q[1], 0], [q[0], q[1], 1.7], "#475569", 1.3);
        });
      } });
    }
  });
}

// ============================== labels ==============================
function labelSize(text, size) { ctx.font = "bold " + size + "px sans-serif"; return { w: ctx.measureText(text).width + 7, h: size + 4 }; }
function pill(x, y, text, size, bg, fg) {
  const m = labelSize(text, size);
  ctx.fillStyle = bg; ctx.fillRect(x - m.w / 2, y - m.h / 2, m.w, m.h);
  ctx.fillStyle = fg; ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.fillText(text, x, y + 0.5);
}
function drawLabels() {
  const propOf = {};
  WORLD.props.forEach(function (p) { propOf[p.node] = p; });
  const HS = cam.persp ? 0.65 : (camMode === "iso" ? 0.75 : 1.0), cands = [];
  WORLD.nodes.forEach(function (n) {
    if (n.kind === "roof") return;
    const isStart = n.id === META.startId, isTarget = n.id === META.targetId;
    const p = propOf[n.id];
    // Anchor labels to the building position so they don't cover roads
    const lx = p ? p.x : n.x;
    const ly = p ? p.y : n.y;
    const z = (p && p.h > 0 ? p.h * HS : 0) + 1.2;
    const b = bill([lx, ly, isStart || isTarget ? Math.max(4.2, z + 1.0) : z]);
    if (!b) return;
    if (b.x < 24 || b.x > W - 24 || b.y < 18 || b.y > H - 18) return;
    if (cam.persp && !(isStart || isTarget) && (b.z < 7 || b.z > 45 || b.y > H - 130)) return;
    cands.push({ n: n, b: b, special: isStart || isTarget, isStart: isStart });
  });
  cands.sort(function (p, q) { return (q.special - p.special) || (cam.persp ? p.b.z - q.b.z : q.b.y - p.b.y); });
  const placed = [];
  let shown = 0;
  cands.forEach(function (c) {
    const size = cam.persp ? clamp(0.88 * c.b.k, 9, 16) : 9.5;
    if (!c.special && cam.persp && shown >= 6) return;
    const m = labelSize(c.n.name, size), h = c.special ? m.h * 2 + 2 : m.h;
    const box = { x: c.b.x, y: c.b.y, w: m.w + 2, h: h + 2 };
    if (!c.special && placed.some(r => Math.abs(box.x - r.x) < (box.w + r.w) / 2 && Math.abs(box.y - r.y) < (box.h + r.h) / 2)) return;
    placed.push(box); if (!c.special) shown++;
    if (c.special) {
      pill(c.b.x, c.b.y - size, c.isStart ? "PICKUP" : "DESTINATION", size - 1, c.isStart ? "#ea580c" : "#0d9488", "#ffffff");
      pill(c.b.x, c.b.y + 2, c.n.name, size, "rgba(255,255,255,0.94)", "#10333a");
    } else {
      pill(c.b.x, c.b.y, c.n.name, size, "rgba(255,255,255,0.84)", "#10333a");
    }
  });
}

// ============================== timeline ==============================
function frameDur(f) {
  if (f.outcome === "wait") return 0.75;
  if (f.outcome === "retreat") return 1.1;
  if (f.outcome === "invalid" || f.outcome === "sidestep_failed") return 0.6;
  if (f.from === f.to) return 0.75;
  const a = NODE[f.from], b = NODE[f.to];
  return clamp(0.55 + Math.hypot(a.x - b.x, a.y - b.y) / 13, 0.9, 2.3);
}
const STARTS = [], DURS = [];
let TOTAL = 0;
FR.forEach(function (f) { const d = frameDur(f); STARTS.push(TOTAL); DURS.push(d); TOTAL += d; });
const HOLD = 1.0;
function locate(t) {
  if (t < 0) return { i: 0, u: 0 };
  if (t >= TOTAL) return { i: FR.length - 1, u: 1 };
  let i = 0;
  for (let k = 0; k < FR.length; k++) { if (t >= STARTS[k]) i = k; }
  return { i: i, u: (t - STARTS[i]) / DURS[i] };
}
function initialHeading() {
  for (let k = 0; k < FR.length; k++) {
    if (FR[k].from !== FR[k].to) return Math.atan2(NODE[FR[k].to].y - NODE[FR[k].from].y, NODE[FR[k].to].x - NODE[FR[k].from].x);
  }
  const s = NODE[META.startId], t = NODE[META.targetId];
  return Math.atan2(t.y - s.y, t.x - s.x);
}
function poseAt(i, u, hdg) {
  const f = FR[i], A = NODE[f.from], B = NODE[f.to];
  let x = A.x, y = A.y, want = null, wob = 0;
  if (f.from !== f.to) {
    const e = ease(u); x = lerp(A.x, B.x, e); y = lerp(A.y, B.y, e); want = Math.atan2(B.y - A.y, B.x - A.x);
  } else if (f.outcome === "retreat") {
    let tx, ty;
    if (f.blocked !== null && f.blocked !== undefined && NODE[f.blocked]) { tx = NODE[f.blocked].x; ty = NODE[f.blocked].y; }
    else { tx = A.x + Math.cos(hdg) * 10; ty = A.y + Math.sin(hdg) * 10; }
    const k = 0.36 * Math.sin(Math.PI * clamp(u, 0, 1));
    x = lerp(A.x, tx, k); y = lerp(A.y, ty, k); want = Math.atan2(ty - A.y, tx - A.x);
  } else if (f.outcome === "invalid" || f.outcome === "sidestep_failed") {
    wob = Math.sin(u * Math.PI * 6) * 0.4;
  }
  return { x: x, y: y, want: want, wob: wob };
}

// ============================== HUD ==============================
const ACTION_TEXT = function (f) {
  switch (f.outcome) {
    case "move": return "Move to " + NODE[f.to].name + (f.rainViolation ? " (exposed path in rain!)" : "");
    case "goal": return "Arrived at " + NODE[f.to].name;
    case "wait": return "Wait (obstacle ahead)";
    case "retreat": return "Retreat (junction blocked)";
    case "sidestep": return "Sidestep to " + NODE[f.to].name;
    case "sidestep_failed": return "Sidestep failed";
    case "invalid": return "Invalid action";
    case "insufficient_battery": return "Not enough battery for this road";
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
  while (logLines.length > 5) logLines.shift();
  logBox.innerHTML = logLines.map(l => '<div class="' + l.cls + '">' + escHtml(l.text) + "</div>").join("");
}
function resetLog() {
  logLines.length = 0;
  pushLog("sys", "[SYSTEM] " + META.weather + " / " + META.tod + (RAINY ? ": route should prefer sheltered paths" : ": all paths usable"));
  pushLog("sys", "[ORDER] " + META.food + " from " + NODE[META.startId].name + " to " + NODE[META.targetId].name + " (" + META.model + ")");
}
$("rwList").innerHTML = META.rewards.map(r => '<div class="rw' + (r[0] === "Goal" ? " goal" : "") + '"><span>' + r[0] + "</span><span>" + r[1] + "</span></div>").join("");
$("orderTag").innerHTML = "<b>" + META.orderId + "</b> &middot; " + escHtml(META.food) + " &middot; " + escHtml(META.model);

const spark = $("sp"), sctx = spark.getContext("2d");
function drawSpark(idx, partial) {
  sctx.clearRect(0, 0, spark.width, spark.height);
  const vals = [0];
  for (let k = 0; k <= idx && k < FR.length; k++) vals.push(FR[k].score);
  if (!partial && vals.length > 1) vals.pop();
  const lo = Math.min(0, Math.min.apply(null, vals)), hi = Math.max(1, Math.max.apply(null, vals));
  const X = k => 6 + (k / Math.max(1, FR.length)) * (spark.width - 12), Y = v => spark.height - 8 - ((v - lo) / (hi - lo)) * (spark.height - 16);
  sctx.strokeStyle = "rgba(255,255,255,0.25)"; sctx.lineWidth = 1; sctx.beginPath(); sctx.moveTo(0, Y(0)); sctx.lineTo(spark.width, Y(0)); sctx.stroke();
  sctx.strokeStyle = "#5eead4"; sctx.lineWidth = 3; sctx.beginPath();
  vals.forEach((v, k) => { if (k === 0) sctx.moveTo(X(k), Y(v)); else sctx.lineTo(X(k), Y(v)); });
  sctx.stroke();
  const last = vals.length - 1; sctx.fillStyle = "#f5c451"; sctx.beginPath(); sctx.arc(X(last), Y(vals[last]), 5, 0, Math.PI * 2); sctx.fill();
}
let hudKey = "";
function updateHud(i, u) {
  const f = FR[i], prev = i > 0 ? FR[i - 1] : null, arrived = u > 0.5;
  const key = i + ":" + arrived;
  if (key === hudKey) return;
  hudKey = key;
  $("hLoc").textContent = NODE[arrived ? f.to : f.from].name;
  $("hTarget").textContent = NODE[META.targetId].name;
  $("hCond").textContent = META.weather + " / " + META.tod;
  const traffic = arrived ? f.traffic : (prev ? prev.traffic : INIT.traffic);
  $("hTraffic").textContent = traffic; $("hTraffic").className = traffic === "Clear" ? "ok" : "bad";
  const bat = arrived ? f.battery : (prev ? prev.battery : INIT.battery);
  $("hBat").textContent = bat + " / " + META.capacity;
  $("batFill").style.width = (100 * bat / META.capacity) + "%";
  $("batFill").style.background = bat / META.capacity <= 0.2 ? "#f87171" : bat / META.capacity <= 0.4 ? "#fbbf24" : "#2dd4bf";
  $("hudAction").textContent = ACTION_TEXT(f);
  const cum = arrived ? f.score : (prev ? prev.score : 0);
  $("hCum").textContent = (cum > 0 ? "+" : "") + cum;
  drawSpark(i, arrived);
}
let lastLogged = -1;
function logFrame(i) {
  if (i === lastLogged) return;
  lastLogged = i;
  const f = FR[i];
  const cls = f.outcome === "wait" || f.outcome === "retreat" ? "warn" : (f.outcome === "goal" ? "good" : (/collision|depleted|timeout/.test(f.outcome) ? "err" : ""));
  pushLog(cls, "[STEP " + f.step + "] " + ACTION_TEXT(f) + "  (" + (f.reward > 0 ? "+" : "") + f.reward + ")");
}

// ============================== end card (Figure 3 style) ==============================
const END_TITLES = {
  goal: "Delivery complete",
  ped_collision: "Delivery failed · pedestrian collision",
  car_collision: "Delivery failed · vehicle collision",
  battery_depleted: "Delivery failed · battery depleted",
  timeout: "Delivery timed out"
};

function openSummaryPage() {
  try {
    const doc = window.parent.document;
    const btn = doc.querySelector(".st-key-tracking_summary_btn button") ||
      Array.from(doc.querySelectorAll("button")).find(function (b) {
        return (b.textContent || "").trim() === "View delivery summary";
      });
    if (btn) {
      btn.click();
      return;
    }
  } catch (e) {}
  $("endCard").style.display = "none";
}

function showEnd() {
  endShown = true;
  const last = FR[FR.length - 1] || { outcome: "goal", battery: INIT.battery, to: META.targetId };
  const title = END_TITLES[last.outcome] || "Delivery ended";
  const targetName = NODE[META.targetId].name;
  const endNodeName = NODE[last.to] ? NODE[last.to].name : targetName;
  const subtitle = last.outcome === "goal"
    ? (META.food + " arrived at " + targetName + ".")
    : ("The robot ended this delivery at " + endNodeName + ".");

  const remaining = last.battery;
  const capacity = META.capacity;
  const pct = Math.max(0, Math.min(100, (100 * remaining) / capacity));
  let status, tone, color;
  if (!remaining) {
    status = "Depleted"; tone = "critical"; color = "#b42318";
  } else if (pct <= 20) {
    status = "Critical"; tone = "critical"; color = "#b42318";
  } else if (pct <= 40) {
    status = "Low charge"; tone = "low"; color = "#ad6a20";
  } else {
    status = (remaining === capacity ? "Fully charged" : "Available");
    tone = ""; color = "#08786d";
  }

  $("endInner").innerHTML =
    '<div class="end-head">' +
      '<h2>' + escHtml(title) + '</h2>' +
      '<button class="end-close" id="eClose" aria-label="Close">&times;</button>' +
    '</div>' +
    '<p class="end-sub">' + escHtml(subtitle) + '</p>' +
    '<div class="end-bat">' +
      '<div class="end-bat-head">' +
        '<span>Battery at finish</span>' +
        '<span class="end-badge ' + tone + '">' + status + '</span>' +
      '</div>' +
      '<div class="end-bat-read">' +
        '<strong>' + remaining + ' / ' + capacity + ' units</strong>' +
        '<small>' + Math.round(pct) + '%</small>' +
      '</div>' +
      '<div class="end-bat-track">' +
        '<div class="end-bat-fill" style="width:' + pct.toFixed(2) + '%;background:' + color + '"></div>' +
      '</div>' +
    '</div>' +
    '<button class="end-summary-btn" id="eSummary">Open delivery summary</button>';

  $("endCard").style.display = "flex";
  $("eClose").addEventListener("click", function () { $("endCard").style.display = "none"; });
  $("eSummary").addEventListener("click", openSummaryPage);
}

// ============================== main loop ==============================
const ANIMATE = META.animate !== false;
let T = ANIMATE ? -0.7 : (TOTAL + HOLD), playing = ANIMATE, speed = 1, ended = !ANIMATE, endShown = false, lastTs = null;
let hdg = initialHeading(), camHdg = hdg, simTime = 0;
const obsHdg = { ped: [], car: [] };
const SHIRTS = ["#facc15", "#fb7185", "#60a5fa", "#a78bfa", "#34d399"];
const rain = [];
for (let k = 0; k < 150; k++) rain.push({ x: Math.random(), y: Math.random(), v: 0.6 + Math.random() * 0.8 });

function restart() {
  T = -0.7; ended = false; endShown = false; hudKey = ""; lastLogged = -1; hdg = initialHeading(); camHdg = hdg;
  $("endCard").style.display = "none"; playing = true; $("bPlay").innerHTML = "&#9208;"; resetLog();
}
function setMode(m) {
  camMode = m;
  ["Top", "Iso", "Fol"].forEach(k => $("b" + k).className = "");
  $({ top: "bTop", iso: "bIso", follow: "bFol" }[m]).className = "on";
}
function resize() {
  const st = $("stage");
  W = Math.max(320, st.clientWidth || 900); H = Math.max(300, st.clientHeight || 600);
  DPR = window.devicePixelRatio || 1;
  canvas.width = Math.round(W * DPR); canvas.height = Math.round(H * DPR);
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
}

function obstaclePositions(kind, i, u) {
  const f = FR[i], from = kind === "ped" ? f.pedFrom : f.carFrom, to = kind === "ped" ? f.pedTo : f.carTo, out = [];
  for (let j = 0; j < Math.min(from.length, to.length); j++) {
    const A = NODE[from[j]], B = NODE[to[j]];
    if (!A || !B) continue;
    if (from[j] !== to[j]) obsHdg[kind][j] = Math.atan2(B.y - A.y, B.x - A.x);
    out.push({ x: lerp(A.x, B.x, u), y: lerp(A.y, B.y, u), h: obsHdg[kind][j] || 0, j: j });
  }
  return out;
}

function frame(ts) {
  const dt = lastTs === null ? 0 : Math.min(0.05, (ts - lastTs) / 1000);
  lastTs = ts; simTime += dt;
  if (playing && !ended) { T += dt * speed; if (T >= TOTAL + HOLD) { T = TOTAL + HOLD; ended = true; } }
  const loc = locate(T), i = loc.i, u = T >= TOTAL ? 1 : loc.u;
  const pose = poseAt(i, u, hdg);
  if (pose.want !== null) hdg += angDiff(hdg, pose.want) * Math.min(1, dt * 8);
  camHdg += angDiff(camHdg, hdg) * Math.min(1, dt * 2.6);
  if (T >= 0) logFrame(i);
  updateHud(i, u);

  const rx = pose.x, ry = pose.y;
  setupCamera(rx, ry, camHdg);
  drawBackground();
  drawRoads(rx, ry);
  drawFlatProps();

  // travelled route (cyan ribbon on the road)
  const path = [];
  for (let k = 0; k <= i; k++) { if (path.length === 0) path.push(NODE[FR[k].from]); if (FR[k].from !== FR[k].to && k < i) path.push(NODE[FR[k].to]); }
  path.push({ x: rx, y: ry });
  for (let k = 0; k + 1 < path.length; k++) {
    const a = path[k], b = path[k + 1], dx = b.x - a.x, dy = b.y - a.y, l = Math.hypot(dx, dy);
    if (l > 0.01) quad(a.x, a.y, b.x, b.y, -dy / l, dx / l, -0.42, 0.42, 0.06, "rgba(34,211,238,0.92)");
  }

  // destination ring and pickup ring
  const tg = NODE[META.targetId], sp = NODE[META.startId], pulse = 0.5 + 0.5 * Math.sin(simTime * 3);
  ellipse3(tg.x, tg.y, 2.7 + pulse * 0.8, 2.7 + pulse * 0.8, 0, "rgba(16,185,129,0.32)", 0.07, "#10b981");
  ellipse3(sp.x, sp.y, 2.2, 2.2, 0, "rgba(249,115,22,0.30)", 0.07, "#f97316");
  drawCanopies(rx, ry);

  // Static upright props, trees, and signs
  const staticItems = [];
  propItems(staticItems, rx, ry);
  WORLD.trees.forEach(function (t) { staticItems.push({ d: toCam([t[0], t[1], 0])[2], f: () => drawTree(t[0], t[1], t[2]) }); });
  EDGES.forEach(function (e) { if (!e.covered && e.len > 11) staticItems.push({ d: toCam([e.mx, e.my, 0])[2], f: () => drawSign(e.mx + e.nx * 1.75, e.my + e.ny * 1.75) }); });

  // Moving actors (pedestrians, cars, robot)
  const bob = pose.wob * 0.15 + (pose.want !== null ? 0.04 * Math.sin(simTime * 14) : 0);
  const actors = [];
  obstaclePositions("ped", i, u).forEach(function (o) { actors.push({ d: toCam([o.x, o.y, 0])[2], f: () => drawPed(o.x, o.y, o.h, simTime, SHIRTS[o.j % SHIRTS.length]) }); });
  obstaclePositions("car", i, u).forEach(function (o) { actors.push({ d: toCam([o.x, o.y, 0])[2], f: () => drawCar(o.x, o.y, o.h) }); });
  actors.push({ d: toCam([rx, ry, 0])[2] - 0.5, f: () => drawRobot(rx, ry, hdg, bob, simTime) });

  if (cam.persp) {
    // Follow mode: true 3D depth sorting across everything
    const all = staticItems.concat(actors);
    all.sort((a, b) => b.d - a.d);
    all.forEach(function (it) { if (it.d > cam.near) it.f(); });
  } else {
    // God view & Isometric: draw buildings/trees first, then actors on top so robot is NEVER occluded
    staticItems.sort((a, b) => b.d - a.d);
    staticItems.forEach(function (it) { it.f(); });
    actors.sort((a, b) => b.d - a.d);
    actors.forEach(function (it) { it.f(); });
  }

  drawLabels();

  // screen effects
  if (TOD === "Evening") { ctx.fillStyle = "rgba(255,120,40,0.12)"; ctx.fillRect(0, 0, W, H); }
  if (TOD === "Night") { ctx.fillStyle = "rgba(8,16,48,0.38)"; ctx.fillRect(0, 0, W, H); }
  if (RAINY) {
    ctx.fillStyle = "rgba(40,60,90,0.10)"; ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = "rgba(210,230,255,0.55)"; ctx.lineWidth = 1; ctx.beginPath();
    rain.forEach(function (r) {
      r.y += dt * r.v * 1.4; r.x -= dt * r.v * 0.25; if (r.y > 1) { r.y = 0; r.x = Math.random() * 1.2; }
      const px = r.x * W, py = r.y * H; ctx.moveTo(px, py); ctx.lineTo(px - 4, py + 15);
    });
    ctx.stroke();
  }
  if (ended && !endShown) showEnd();
  requestAnimationFrame(frame);
}

// ============================== controls ==============================
$("bTop").addEventListener("click", () => setMode("top"));
$("bIso").addEventListener("click", () => setMode("iso"));
$("bFol").addEventListener("click", () => setMode("follow"));
$("bRestart").addEventListener("click", restart);
$("bPlay").addEventListener("click", function () {
  if (ended) { restart(); return; }
  playing = !playing; $("bPlay").innerHTML = playing ? "&#9208;" : "&#9654;";
});
$("bSkip").addEventListener("click", function () { T = TOTAL + HOLD; });
$("speed").addEventListener("change", function () { speed = parseFloat($("speed").value) || 1; });
window.addEventListener("resize", resize);
window.addEventListener("keydown", function (e) {
  if (e.key === "1") setMode("top"); else if (e.key === "2") setMode("iso"); else if (e.key === "3") setMode("follow");
  else if (e.key === " ") { e.preventDefault && e.preventDefault(); $("bPlay").click && $("bPlay").click(); }
});

resize(); resetLog();
window.__player = { frame: frame, setMode: setMode, restart: restart, state: function () { return { T: T, total: TOTAL, ended: ended, mode: camMode }; } };
requestAnimationFrame(frame);
})();
</script>
</body></html>
"""