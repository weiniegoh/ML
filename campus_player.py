"""
campus_player.py
================
Browser-side live tracking player for the campus delivery app.

How it works
------------
1. Python runs the whole delivery first (fast, no sleeping) and records every step as a "frame".
2. `build_player_html()` packs the map + frames into one self-contained HTML page (canvas + JavaScript).
3. The browser plays the animation itself, so it is smooth and switching camera never reruns Streamlit.

Three cameras share one tiny 3D engine written for <canvas>:
    God view      - top-down 2D map (like the old matplotlib map)
    Isometric     - tilted "game map" view (like the reference photo)
    Follow robot  - chase camera behind the robot, road-level feel

No external libraries are needed (works offline).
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


def build_world(env):
    """Static description of the campus: nodes, roads, buildings, trees."""
    starts = set(env.start_locations)
    nodes = []
    for node_id, (x, y) in sorted(env.node_coords.items()):
        name = env.node_names[node_id]
        nodes.append({"id": int(node_id), "name": name, "x": round(float(x), 2), "y": round(float(y), 2),
                      "kind": _kind(name, node_id in starts)})

    edges = []
    for a, neighbours in env.graph.items():
        for b in neighbours:
            if a < b:
                key = frozenset((a, b))
                edges.append({"a": int(a), "b": int(b), "covered": key not in env.uncovered_paths,
                              "long": key in env.longer_paths})

    # ---- buildings and other props: small, set back from the road, and never on top of each other ----
    by_id = {n["id"]: n for n in nodes}
    props = []
    CLEAR = 1.25 + 1.3                                  # road half-width + empty space between road and building
    for n in nodes:
        kind = n["kind"]
        if kind == "roof":
            continue
        vx = vy = 0.0
        for nb in env.graph[n["id"]]:
            vx += n["x"] - by_id[nb]["x"]
            vy += n["y"] - by_id[nb]["y"]
        length = math.hypot(vx, vy)
        if length < 1e-6:
            vx, vy = 0.0, 1.0
        else:
            vx, vy = vx / length, vy / length
        h = zlib.crc32(n["name"].encode())
        dist = {"building": 10.0, "food": 9.0, "hostel": 11.0, "park": 8.0, "bus": 3.6,
                "pool": 10.0, "court": 9.5, "arena": 14.0, "slope": 9.0}[kind]
        size = {"building": (5.5 + h % 3, 4.2 + (h >> 3) % 2, 5.5 + (h >> 5) % 4),
                "food": (5.5, 4.4, 3.6), "hostel": (3.8, 4.6, 12.0), "park": (9.0, 5.5, 0.0),
                "bus": (3.2, 1.5, 2.4), "pool": (7.5, 4.5, 0.0), "court": (6.5, 4.2, 0.0),
                "arena": (18.0, 12.0, 0.0), "slope": (11.0, 7.0, 0.0)}[kind]
        radius = max(size[0], size[1]) / 2.0 + (size[0] * 0.8 if kind == "hostel" else 0.0)
        base_angle = math.atan2(vy, vx)

        def clearance(qx, qy):
            return min(_seg_dist(qx, qy, by_id[e["a"]]["x"], by_id[e["a"]]["y"], by_id[e["b"]]["x"], by_id[e["b"]]["y"])
                       for e in edges) - radius

        def free(qx, qy, margin):
            if not (-1.0 <= qx <= 101.0 and 2.0 <= qy <= 104.0):
                return False
            if any(math.hypot(qx - q["x"], qy - q["y"]) < (q["r"] + radius) * 0.95 for q in props):
                return False
            return clearance(qx, qy) >= margin

        px, py = n["x"] + vx * dist, n["y"] + vy * dist
        if kind != "bus":
            margin = CLEAR if kind not in ("arena", "slope") else 0.4
            best, best_clear, found = (px, py), -1e9, False
            # look for the nearest free spot around the node, preferring the direction away from the roads
            for ring in [dist + 2.0 * i for i in range(0, 12)]:
                offsets = sorted([k * 20 for k in range(-9, 10)], key=abs)
                for off in offsets:
                    ang = base_angle + math.radians(off)
                    qx, qy = n["x"] + math.cos(ang) * ring, n["y"] + math.sin(ang) * ring
                    if free(qx, qy, margin):
                        px, py, found = qx, qy, True
                        break
                    if -1.0 <= qx <= 101.0 and 2.0 <= qy <= 104.0 and clearance(qx, qy) > best_clear:
                        best, best_clear = (qx, qy), clearance(qx, qy)
                if found:
                    break
            if not found:
                px, py = best
        props.append({
            "type": kind, "node": n["id"], "name": n["name"], "r": round(radius, 2),
            "x": round(max(-2.0, min(102.0, px)), 2), "y": round(max(0.0, min(104.0, py)), 2),
            "w": size[0], "d": size[1], "h": size[2],
            "floors": max(1, round(size[2] / 3.0)),
            "roof": "gable" if kind == "food" or (kind == "building" and (h >> 9) % 3 == 0) else "flat",
            "yaw": round(math.atan2(vy, vx) + math.pi / 2, 3),
            "color": BUILDING_COLORS[h % len(BUILDING_COLORS)],
        })

    # ---- trees: random but fixed, kept away from roads and buildings ----
    rng = random.Random(7)
    coords = {n["id"]: (n["x"], n["y"]) for n in nodes}
    trees = []
    for _ in range(600):
        if len(trees) >= 42:
            break
        x, y = rng.uniform(-4, 104), rng.uniform(-2, 106)
        if any(_seg_dist(x, y, *coords[e["a"]], *coords[e["b"]]) < 4.6 for e in edges):
            continue
        if any(math.hypot(x - p["x"], y - p["y"]) < p["r"] + 3.2 for p in props):
            continue
        trees.append([round(x, 1), round(y, 1), round(rng.uniform(1.1, 1.8), 2)])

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
  #toast { position:absolute; left:50%; bottom:16px; transform:translateX(-50%); display:none; background:rgba(10,26,34,.9); color:var(--ink); border:1px solid var(--line); border-radius:999px; padding:8px 18px; font-weight:700; font-size:13px; z-index:5; white-space:nowrap; }
  #endCard { position:absolute; inset:0; display:none; align-items:center; justify-content:center; background:rgba(6,18,24,.55); }
  #endInner { min-width:300px; max-width:420px; text-align:center; background:#f4fbf9; color:#10333a; border-radius:20px; padding:26px 28px 22px; box-shadow:0 20px 60px rgba(0,0,0,.45); }
  #endInner .big { font-size:46px; line-height:1; }
  #endInner h2 { margin:10px 0 2px; font-size:25px; letter-spacing:-.02em; }
  #endInner .score { font-size:38px; font-weight:900; margin:6px 0 2px; }
  #endInner .stats { color:#4b6b72; font-size:13px; margin-bottom:6px; }
  #endInner .hint { color:#6b8890; font-size:12px; margin:8px 0 14px; }
  #endInner button { font:inherit; font-weight:700; font-size:13px; border:0; border-radius:10px; padding:9px 18px; margin:0 4px; cursor:pointer; background:#0b7469; color:#fff; }
  #endInner button.alt { background:#e2eeee; color:#10333a; }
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
  <div id="toast"></div>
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

// ============================== static scene data ==============================
const EDGES = WORLD.edges.map(function (e) {
  const A = NODE[e.a], B = NODE[e.b];
  const dx = B.x - A.x, dy = B.y - A.y, len = Math.hypot(dx, dy) || 1;
  return { covered: e.covered, long: e.long, a: A, b: B, ux: dx / len, uy: dy / len, len: len,
           nx: -dy / len, ny: dx / len, mx: (A.x + B.x) / 2, my: (A.y + B.y) / 2 };
});
const ROAD_HALF = 1.25;
const BX0 = Math.min.apply(null, WORLD.nodes.map(n => n.x)) - 13, BX1 = Math.max.apply(null, WORLD.nodes.map(n => n.x)) + 13;
const BY0 = Math.min.apply(null, WORLD.nodes.map(n => n.y)) - 11, BY1 = Math.max.apply(null, WORLD.nodes.map(n => n.y)) + 11;
const MCX = (BX0 + BX1) / 2, MCY = (BY0 + BY1) / 2;
const TOD = META.tod;                 // "Day" | "Evening" | "Night"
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
const FIT = [];
WORLD.nodes.forEach(n => FIT.push([n.x, n.y, 3]));
WORLD.props.forEach(p => FIT.push([p.x, p.y, Math.max(p.h, 2) + 1.5]));
function fitOrtho() {
  cam.s = 1; cam.ox = 0; cam.oy = 0;
  let minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9;
  FIT.forEach(function (pt) {
    [-6, 6].forEach(function (dx) { [-6, 6].forEach(function (dy) { [0, pt[2]].forEach(function (z) {
      const q = toScreen(toCam([pt[0] + dx, pt[1] + dy, z]));
      minX = Math.min(minX, q[0]); maxX = Math.max(maxX, q[0]); minY = Math.min(minY, q[1]); maxY = Math.max(maxY, q[1]);
    }); }); });
  });
  const reserveRight = W > 900 ? 256 : 0, reserveBottom = 64;
  const vw = W - reserveRight, vh = H - reserveBottom;
  cam.s = Math.min((vw * 0.97) / (maxX - minX), (vh * 0.95) / (maxY - minY));
  cam.ox = vw / 2 - cam.s * (minX + maxX) / 2;
  cam.oy = vh / 2 + 4 - cam.s * (minY + maxY) / 2;
}
function setupCamera(rx, ry, heading) {
  if (camMode === "top") {
    cam.persp = false;
    const elT = 1.2, vT = [0, -Math.cos(elT), Math.sin(elT)];
    lookAt(add([MCX, MCY, 2], mul(vT, 300)), [MCX, MCY, 2]); fitOrtho();
  } else if (camMode === "iso") {
    cam.persp = false;
    const az = 0.62, el = 0.74, v = [Math.sin(az) * Math.cos(el), -Math.cos(az) * Math.cos(el), Math.sin(el)];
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
function bill(P) {          // screen position + pixels-per-world-unit, or null when behind the camera
  const c = toCam(P);
  if (cam.persp && c[2] < cam.near) return null;
  const s = toScreen(c);
  return { x: s[0], y: s[1], k: pxPerUnit(c), z: c[2] };
}
function disc(P, radius, fill, stroke) {
  const b = bill(P);
  if (!b) return;
  const rad = Math.max(1.2, radius * b.k);
  ctx.beginPath(); ctx.arc(b.x, b.y, rad, 0, Math.PI * 2);
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.stroke(); }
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
function drawWindows(fc, z0, h, win) {
  const fw = Math.hypot(fc.b[0] - fc.a[0], fc.b[1] - fc.a[1]);
  const mid = toCam([(fc.a[0] + fc.b[0]) / 2, (fc.a[1] + fc.b[1]) / 2, z0 + h / 2]);
  if (cam.persp && mid[2] < cam.near) return;
  if (fw * pxPerUnit(mid) < 15) return;                       // too small on screen to show windows
  const cols = Math.max(2, Math.round(fw / 1.7)), rows = Math.max(1, win.floors || Math.round(h / 3));
  const lit = TOD === "Night" ? 0.65 : (TOD === "Evening" ? 0.25 : 0);
  const X = t => lerp(fc.a[0], fc.b[0], t), Y = t => lerp(fc.a[1], fc.b[1], t);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const t0 = (c + 0.22) / cols, t1 = (c + 0.78) / cols;
      const zA = z0 + h * (r + 0.28) / rows, zB = z0 + h * (r + 0.74) / rows;
      const seed = ((r * 7 + c * 13 + Math.round(fc.a[0] * 3 + fc.a[1] * 5)) % 10 + 10) % 10 / 10;
      poly([[X(t0), Y(t0), zA], [X(t1), Y(t1), zA], [X(t1), Y(t1), zB], [X(t0), Y(t0), zB]],
        seed < lit ? "rgba(255,226,140,0.95)" : "rgba(122,172,212,0.85)", "rgba(40,60,80,0.35)", 0.6);
    }
  }
  if (win.door && fc.k === 2) {                               // entrance on the side that faces the road
    const t0 = 0.5 - 0.6 / fw, t1 = 0.5 + 0.6 / fw, dh = Math.min(2.1, h * 0.45);
    poly([[X(t0), Y(t0), z0], [X(t1), Y(t1), z0], [X(t1), Y(t1), z0 + dh], [X(t0), Y(t0), z0 + dh]], "#5b4636", "rgba(0,0,0,0.4)", 0.7);
  }
}
function drawBox(cx, cy, w, d, h, yaw, z0, topCol, sideCol, win) {
  const c = Math.cos(yaw), s = Math.sin(yaw), z1 = z0 + h;
  const pts = [[-w / 2, -d / 2], [w / 2, -d / 2], [w / 2, d / 2], [-w / 2, d / 2]]
    .map(p => [cx + p[0] * c - p[1] * s, cy + p[0] * s + p[1] * c]);
  const faces = [];
  for (let k = 0; k < 4; k++) {
    const a = pts[k], b = pts[(k + 1) % 4];
    const n = norm([b[1] - a[1], -(b[0] - a[0]), 0]);
    const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (z0 + z1) / 2];
    const visible = cam.persp ? dot(n, sub(cam.pos, mid)) > 0 : dot(n, mul(cam.f, -1)) > 0;
    if (visible) faces.push({ a: a, b: b, n: n, k: k, depth: toCam(mid)[2] });
  }
  faces.sort((p, q) => q.depth - p.depth);
  faces.forEach(function (fc) {
    const light = 0.72 + 0.3 * Math.max(0, dot(fc.n, norm([-0.5, -0.8, 0])));
    poly([[fc.a[0], fc.a[1], z0], [fc.b[0], fc.b[1], z0], [fc.b[0], fc.b[1], z1], [fc.a[0], fc.a[1], z1]],
      shade(sideCol, light), "rgba(0,0,0,0.30)", 0.8);
    if (win && h > 2.5) drawWindows(fc, z0, h, win);
  });
  const topVisible = cam.persp ? cam.pos[2] > z1 : cam.f[2] < 0;
  if (topVisible && !(win && win.noTop)) {
    poly(pts.map(p => [p[0], p[1], z1]), topCol, "rgba(0,0,0,0.30)", 0.8);
    if (win && win.roofBits) {                                // parapet line + a rooftop unit
      const m = 0.18, q = pts.map(p => [lerp(p[0], cx, m), lerp(p[1], cy, m), z1 + 0.02]);
      poly(q, null, "rgba(0,0,0,0.18)", 1);
      const u = local(cx, cy, yaw, w * 0.18, -d * 0.12);
      drawBox(u[0], u[1], 1.1, 0.9, 0.55, yaw, z1, "#b8c0c9", "#8f99a5", false);
    }
  }
}
function drawGable(cx, cy, w, d, zb, rh, yaw, roofCol, wallCol) {
  const W2 = w / 2 + 0.25, D2 = d / 2 + 0.25;
  const L = (lx, ly, lz) => { const q = local(cx, cy, yaw, lx, ly); return [q[0], q[1], zb + lz]; };
  const C = [cx, cy, zb + rh / 2];
  const faces = [
    { P: [L(-W2, D2, 0), L(W2, D2, 0), L(W2, 0, rh), L(-W2, 0, rh)], n: norm(sub(L(0, 1, 0), L(0, 0, 0)).map((v, i) => i === 2 ? 0 : v)), roof: true, up: 1 },
    { P: [L(-W2, -D2, 0), L(W2, -D2, 0), L(W2, 0, rh), L(-W2, 0, rh)], n: norm(sub(L(0, -1, 0), L(0, 0, 0)).map((v, i) => i === 2 ? 0 : v)), roof: true, up: 1 },
    { P: [L(W2 - 0.25, -d / 2, 0), L(W2 - 0.25, d / 2, 0), L(W2 - 0.25, 0, rh)], n: norm(sub(L(1, 0, 0), L(0, 0, 0)).map((v, i) => i === 2 ? 0 : v)), roof: false },
    { P: [L(-W2 + 0.25, -d / 2, 0), L(-W2 + 0.25, d / 2, 0), L(-W2 + 0.25, 0, rh)], n: norm(sub(L(-1, 0, 0), L(0, 0, 0)).map((v, i) => i === 2 ? 0 : v)), roof: false }
  ];
  faces.forEach(function (f) {
    const m = f.P.reduce((a, p) => add(a, p), [0, 0, 0]).map(v => v / f.P.length);
    // the slopes also tilt upward, so compare against a normal that includes the slope
    const nn = f.roof ? norm([f.n[0] * rh, f.n[1] * rh, (d / 2 + 0.25)]) : f.n;
    f.depth = toCam(m)[2]; f.nn = nn; f.mid = m;
    f.vis = cam.persp ? dot(f.roof ? norm([f.n[0] * 0.5, f.n[1] * 0.5, 1]) : f.n, sub(cam.pos, m)) > 0 : dot(f.roof ? norm([f.n[0] * 0.5, f.n[1] * 0.5, 1]) : f.n, mul(cam.f, -1)) > 0;
  });
  faces.filter(f => f.vis).sort((p, q) => q.depth - p.depth).forEach(function (f) {
    const light = 0.78 + 0.25 * Math.max(0, dot(f.n, norm([-0.5, -0.8, 0])));
    poly(f.P, shade(f.roof ? roofCol : wallCol, light), "rgba(0,0,0,0.32)", 0.8);
  });
}
function local(cx, cy, yaw, lx, ly) {
  const c = Math.cos(yaw), s = Math.sin(yaw);
  return [cx + lx * c - ly * s, cy + lx * s + ly * c];
}

// ============================== moving things ==============================
function drawRobot(x, y, yaw, bob, t, S) {
  S = S || 1;
  ellipse3(x, y, 2.3 * S, 1.5 * S, yaw, "rgba(0,0,0,0.30)", 0.04);
  [[-1.1, -1.15], [1.1, -1.15], [-1.1, 1.15], [1.1, 1.15]].forEach(function (p) {
    const q = local(x, y, yaw, p[0] * S, p[1] * S);
    drawBox(q[0], q[1], 0.9 * S, 0.4 * S, 0.9 * S, yaw, 0, "#334155", "#1f2937", false);
  });
  drawBox(x, y, 3.4 * S, 2.2 * S, 1.0 * S, yaw, (0.55 + bob) * S, "#22d3ee", "#0e7490", false);
  const cab = local(x, y, yaw, -0.2 * S, 0);
  drawBox(cab[0], cab[1], 1.8 * S, 1.5 * S, 0.8 * S, yaw, (1.55 + bob) * S, "#a5f3fc", "#06b6d4", false);
  [-0.7, 0.7].forEach(function (ly) {
    const l = local(x, y, yaw, 1.72 * S, ly * S);
    drawBox(l[0], l[1], 0.2 * S, 0.5 * S, 0.3 * S, yaw, (0.95 + bob) * S, "#fef08a", "#facc15", false);
  });
  disc([x, y, (2.75 + bob) * S], (0.34 + 0.08 * Math.sin(t * 6)) * S, "#fb923c", "#9a3412");
}
function drawCar(x, y, yaw) {
  ellipse3(x, y, 2.9, 1.6, yaw, "rgba(0,0,0,0.26)", 0.04);
  [[-1.5, -1.1], [1.5, -1.1], [-1.5, 1.1], [1.5, 1.1]].forEach(function (p) { const q = local(x, y, yaw, p[0], p[1]); drawBox(q[0], q[1], 1.1, 0.4, 1.0, yaw, 0, "#1f2937", "#111827", false); });
  drawBox(x, y, 4.8, 2.3, 1.1, yaw, 0.5, "#ef4444", "#b91c1c", false);
  const cab = local(x, y, yaw, -0.3, 0);
  drawBox(cab[0], cab[1], 2.6, 2.0, 0.9, yaw, 1.6, "#bae6fd", "#7f1d1d", false);
  [-0.8, 0.8].forEach(function (ly) { const l = local(x, y, yaw, 2.42, ly); drawBox(l[0], l[1], 0.15, 0.5, 0.3, yaw, 0.95, "#fef9c3", "#fde047", false); });
}
function drawPed(x, y, yaw, t, shirt) {
  const bob = Math.abs(Math.sin(t * 7 + x)) * 0.12;
  ellipse3(x, y, 0.75, 0.55, 0, "rgba(0,0,0,0.25)", 0.04);
  drawBox(x, y, 0.5, 0.4, 0.5, yaw, bob, "#92400e", "#713f12", false);
  drawBox(x, y, 0.8, 0.55, 1.1, yaw, 0.45 + bob, shirt, shirt, false);
  disc([x, y, 1.95 + bob], 0.32, "#fde68a", "#854d0e");
}
function drawTree(x, y, sz) {
  const base = toCam([x, y, 0]);
  if (cam.persp && base[2] < cam.near) return;
  seg([x, y, 0], [x, y, 1.3 * sz], "#7c4a1d", Math.max(1.5, 0.35 * pxPerUnit(base)));
  disc([x, y, 2.2 * sz], 1.0 * sz, "#2f7d3a", "#1f5a29");
  disc([x - 0.2 * sz, y, 2.5 * sz], 0.6 * sz, "#4fa34f");
}
function drawSign(x, y) {
  seg([x, y, 0], [x, y, 2.6], "#64748b", 1.5);
  const b = bill([x, y, 3.0]);
  if (!b) return;
  const sz = clamp(2.0 * b.k, 9, 34);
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
    // slightly different plate under the campus so it reads as a map
    poly([[-8, -6, 0], [110, -6, 0], [110, 112, 0], [-8, 112, 0]], rgba(GROUND, 0.0), "rgba(0,0,0,0.12)", 2);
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
      quad(e.a.x, e.a.y, e.b.x, e.b.y, e.nx, e.ny, ROAD_HALF - 0.3, ROAD_HALF, 0.03, "#38bdf8");
      quad(e.a.x, e.a.y, e.b.x, e.b.y, e.nx, e.ny, -ROAD_HALF, -ROAD_HALF + 0.3, 0.03, "#38bdf8");
    } else {
      for (let s = 0.5; s < e.len; s += 2.4) {
        const s1 = Math.min(e.len, s + 1.2);
        [1, -1].forEach(function (side) {
          quad(e.a.x + e.ux * s, e.a.y + e.uy * s, e.a.x + e.ux * s1, e.a.y + e.uy * s1, e.nx, e.ny, side * (ROAD_HALF - 0.28), side * ROAD_HALF, 0.03, "#fb923c");
        });
      }
    }
    const dashLimit = follow ? 45 : 1e9;
    if (Math.hypot(e.mx - rx, e.my - ry) < dashLimit) {
      for (let s = 1.0; s < e.len - 1.0; s += 3.0) {
        quad(e.a.x + e.ux * s, e.a.y + e.uy * s, e.a.x + e.ux * (s + 1.3), e.a.y + e.uy * (s + 1.3), e.nx, e.ny, -0.1, 0.1, 0.035, e.covered ? "rgba(255,255,255,0.45)" : "rgba(255,255,255,0.75)");
      }
    }
  });
  WORLD.nodes.forEach(function (n) {
    if (follow && Math.hypot(n.x - rx, n.y - ry) > 75) return;
    ellipse3(n.x, n.y, ROAD_HALF * 1.25, ROAD_HALF * 1.25, 0, "#565b63", 0.025);
  });
}
function drawCanopies(rx, ry) {
  EDGES.forEach(function (e) {
    if (!e.covered) return;
    if (cam.persp && Math.hypot(e.mx - rx, e.my - ry) > 70) return;
    quad(e.a.x, e.a.y, e.b.x, e.b.y, e.nx, e.ny, -ROAD_HALF - 0.3, ROAD_HALF + 0.3, 3.0, cam.persp ? "rgba(56,189,248,0.09)" : "rgba(56,189,248,0.30)");
    const dirn = [e.ux, e.uy];
    for (let s = 1.5; s < e.len; s += 7.0) {
      [1, -1].forEach(function (side) {
        const px = e.a.x + dirn[0] * s + e.nx * side * ROAD_HALF, py = e.a.y + dirn[1] * s + e.ny * side * ROAD_HALF;
        seg([px, py, 0], [px, py, 3.0], "rgba(226,240,255,0.85)", 1.4);
      });
    }
  });
}
function drawFlatProps() {
  WORLD.props.forEach(function (p) {
    if (p.type === "park") {
      rect3(p.x, p.y, p.w, p.d, p.yaw, 0.03, "#7b8088", "#e5e7eb");
      for (let i = -2; i <= 2; i++) { const q = local(p.x, p.y, p.yaw, i * 2.0, 0); rect3(q[0], q[1], 0.12, p.d * 0.8, p.yaw, 0.035, "rgba(255,255,255,0.8)", null); }
    } else if (p.type === "pool") {
      rect3(p.x, p.y, p.w + 1.2, p.d + 1.2, p.yaw, 0.03, "#e2e8f0", "#94a3b8");
      rect3(p.x, p.y, p.w, p.d, p.yaw, 0.05, "#38bdf8", "#0369a1");
    } else if (p.type === "court") {
      rect3(p.x, p.y, p.w, p.d, p.yaw, 0.03, "#e08a45", "#ffffff");
      rect3(p.x, p.y, 0.15, p.d, p.yaw, 0.04, "#ffffff", null);
    } else if (p.type === "arena") {
      ellipse3(p.x, p.y, p.w / 2, p.d / 2, p.yaw, "#b4533a", 0.03, "#7f2d1a");
      ellipse3(p.x, p.y, p.w / 2 - 2.6, p.d / 2 - 2.4, p.yaw, "#58a855", 0.05, "#ffffff");
    } else if (p.type === "slope") {
      ellipse3(p.x, p.y, p.w / 2, p.d / 2, p.yaw, "#78ad5a", 0.03, null);
    }
  });
}
function drawFootpaths(rx, ry) {
  WORLD.props.forEach(function (p) {
    if (["building", "food", "hostel", "park", "pool", "court"].indexOf(p.type) < 0) return;
    const n = NODE[p.node], dx = p.x - n.x, dy = p.y - n.y, l = Math.hypot(dx, dy);
    if (l < 2 || l > 14) return;
    if (cam.persp && Math.hypot(p.x - rx, p.y - ry) > 60) return;
    quad(n.x, n.y, p.x, p.y, -dy / l, dx / l, -0.32, 0.32, 0.028, "#d9cdb2");
  });
}
function propItems(items, rx, ry) {
  WORLD.props.forEach(function (p0) {
    // follow view: buildings are lower, and the ones right next to the robot are lowered further so they never hide the road
    const near = Math.hypot(p0.x - rx, p0.y - ry);
    const HS = cam.persp ? (near < 14 ? 0.3 : 0.6) : 1;
    const p = Object.assign({}, p0, { h: p0.h * HS });
    const dep = toCam([p.x, p.y, 0])[2];
    if (p.type === "building") {
      items.push({ d: dep, f: function () {
        const win = { floors: p.floors, door: true };
        if (p.roof === "gable") {
          drawBox(p.x, p.y, p.w, p.d, p.h, p.yaw, 0, null, p.color, Object.assign({ noTop: true }, win));
          drawGable(p.x, p.y, p.w, p.d, p.h, Math.min(1.9, p.d * 0.45), p.yaw, "#b45a3c", p.color);
        } else {
          drawBox(p.x, p.y, p.w, p.d, p.h, p.yaw, 0, "#ece7df", p.color, Object.assign({ roofBits: true }, win));
        }
      } });
    } else if (p.type === "food") {
      items.push({ d: dep, f: function () {
        drawBox(p.x, p.y, p.w, p.d, p.h, p.yaw, 0, null, "#f3dcbc", { floors: 1, door: true, noTop: true });
        drawGable(p.x, p.y, p.w, p.d, p.h, 1.6, p.yaw, "#e0662c", "#f3dcbc");
        const q = local(p.x, p.y, p.yaw, 0, p.d * 0.62);
        drawBox(q[0], q[1], p.w * 0.85, 0.9, 0.25, p.yaw, 2.4, "#fb923c", "#ea580c", false);      // awning over the entrance
      } });
    } else if (p.type === "hostel") {
      [-1, 0, 1].forEach(function (k) {
        const q = local(p.x, p.y, p.yaw, k * (p.w + 0.8), 0);
        items.push({ d: toCam([q[0], q[1], 0])[2], f: () => drawBox(q[0], q[1], p.w, p.d, p.h - Math.abs(k) * 2.2, p.yaw, 0, "#eee7dc", "#d8cbb8", { floors: Math.max(2, p.floors - Math.abs(k)), door: k === 0, roofBits: true }) });
      });
    } else if (p.type === "bus") {
      items.push({ d: dep, f: function () { drawBox(p.x, p.y, p.w, p.d, 0.25, p.yaw, 2.3, "#0f766e", "#115e59", false); [-1, 1].forEach(function (s) { const q = local(p.x, p.y, p.yaw, s * p.w * 0.45, 0); seg([q[0], q[1], 0], [q[0], q[1], 2.3], "#475569", 1.6); }); } });
    }
  });
}

// ============================== labels ==============================
function labelSize(text, size) { ctx.font = "bold " + size + "px sans-serif"; return { w: ctx.measureText(text).width + 8, h: size + 5 }; }
function pill(x, y, text, size, bg, fg) {
  const m = labelSize(text, size);
  ctx.fillStyle = bg; ctx.fillRect(x - m.w / 2, y - m.h / 2, m.w, m.h);
  ctx.fillStyle = fg; ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.fillText(text, x, y + 0.5);
}
function drawLabels() {
  const propOf = {};
  WORLD.props.forEach(function (p) { propOf[p.node] = p; });
  const HS = cam.persp ? 0.55 : 1, cands = [];
  WORLD.nodes.forEach(function (n) {
    if (n.kind === "roof") return;
    const isStart = n.id === META.startId, isTarget = n.id === META.targetId;
    const z = 1.8;
    const b = bill([n.x, n.y, isStart || isTarget ? 5.0 : z]);
    if (!b) return;
    if (b.x < 30 || b.x > W - 30 || b.y < 20 || b.y > H - 20) return;
    if (cam.persp && !(isStart || isTarget) && (b.z < 7 || b.z > 45 || b.y > H - 130)) return;
    cands.push({ n: n, b: b, special: isStart || isTarget, isStart: isStart });
  });
  // the pickup / destination first, then the rest from near to far; skip a label if it would overlap one already drawn
  cands.sort(function (p, q) { return (q.special - p.special) || (cam.persp ? p.b.z - q.b.z : q.b.y - p.b.y); });
  const placed = [];
  let shown = 0;
  cands.forEach(function (c) {
    const size = cam.persp ? clamp(0.9 * c.b.k, 9, 17) : 9.5;
    if (!c.special && cam.persp && shown >= 6) return;
    const m = labelSize(c.n.name, size), h = c.special ? m.h * 2 + 2 : m.h;
    const box = { x: c.b.x, y: c.b.y, w: m.w, h: h };
    if (!c.special && placed.some(r => Math.abs(box.x - r.x) < (box.w + r.w) / 2 && Math.abs(box.y - r.y) < (box.h + r.h) / 2)) return;
    placed.push(box); if (!c.special) shown++;
    if (c.special) {
      pill(c.b.x, c.b.y - size, c.isStart ? "PICKUP" : "DESTINATION", size - 1, c.isStart ? "#ea580c" : "#0d9488", "#ffffff");
      pill(c.b.x, c.b.y + 2, c.n.name, size, "rgba(255,255,255,0.92)", "#10333a");
    } else {
      pill(c.b.x, c.b.y, c.n.name, size, "rgba(255,255,255,0.80)", "#10333a");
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
  while (logLines.length > 4) logLines.shift();
  logBox.innerHTML = logLines.map(l => '<div class="' + l.cls + '">' + l.text.replace(/</g, "&lt;") + "</div>").join("");
}
function resetLog() {
  logLines.length = 0;
  pushLog("sys", "[SYSTEM] " + META.weather + " / " + META.tod + (RAINY ? ": route should prefer sheltered paths" : ": all paths usable"));
  pushLog("sys", "[ORDER] " + META.food + " from " + NODE[META.startId].name + " to " + NODE[META.targetId].name + " (" + META.model + ")");
}
$("rwList").innerHTML = META.rewards.map(r => '<div class="rw' + (r[0] === "Goal" ? " goal" : "") + '"><span>' + r[0] + "</span><span>" + r[1] + "</span></div>").join("");
$("orderTag").innerHTML = "<b>" + META.orderId + "</b> &middot; " + META.food + " &middot; " + META.model;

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

// ============================== end card ==============================
const END_STYLE = {
  goal: ["🎉", "Delivery Successful!", "#0d9488"],
  ped_collision: ["💥", "Pedestrian Collision", "#dc2626"],
  car_collision: ["💥", "Vehicle Collision", "#dc2626"],
  battery_depleted: ["🪫", "Battery Depleted", "#dc2626"],
  timeout: ["⏱️", "Time Limit Reached", "#d97706"]
};
function fireFinish() {
  // The player lives in an iframe of the same page, so it can press the hidden Streamlit button
  // (key "player_finished"). Streamlit then reruns and opens its own "Delivery complete" dialog.
  try {
    const b = window.parent.document.querySelector(".st-key-player_finished button");
    if (b) { b.click(); return true; }
  } catch (e) { /* not allowed -> fall back to the card inside the player */ }
  return false;
}
function showEnd() {
  endShown = true;
  const last = FR[FR.length - 1], st = END_STYLE[last.outcome] || ["ℹ️", "Delivery Ended", "#475569"];
  const used = INIT.battery - last.battery;
  if (META.notify !== false && fireFinish()) {
    const t = $("toast");
    t.innerHTML = st[0] + " " + st[1] + " &middot; " + (last.score > 0 ? "+" : "") + last.score + " pts";
    t.style.display = "block";
    return;
  }
  $("endInner").innerHTML = '<div class="big">' + st[0] + '</div><h2 style="color:' + st[2] + '">' + st[1] + '</h2>' +
    '<div class="score" style="color:' + st[2] + '">' + (last.score > 0 ? "+" : "") + last.score + ' pts</div>' +
    '<div class="stats">' + FR.length + ' steps &middot; energy used ' + used + ' / ' + META.capacity + '</div>' +
    '<div class="hint">Open &ldquo;View delivery summary&rdquo; below the map for the full log.</div>' +
    '<button id="eReplay">Replay</button><button class="alt" id="eClose">Close</button>';
  $("endCard").style.display = "flex";
  $("eReplay").addEventListener("click", restart);
  $("eClose").addEventListener("click", function () { $("endCard").style.display = "none"; });
}

// ============================== main loop ==============================
let T = -0.7, playing = true, speed = 1, ended = false, endShown = false, lastTs = null;
let hdg = initialHeading(), camHdg = hdg, simTime = 0;
const obsHdg = { ped: [], car: [] };
const SHIRTS = ["#facc15", "#fb7185", "#60a5fa", "#a78bfa", "#34d399"];
const rain = [];
for (let k = 0; k < 150; k++) rain.push({ x: Math.random(), y: Math.random(), v: 0.6 + Math.random() * 0.8 });

function restart() {
  T = -0.7; ended = false; endShown = false; hudKey = ""; lastLogged = -1; hdg = initialHeading(); camHdg = hdg;
  $("endCard").style.display = "none"; $("toast").style.display = "none"; playing = true; $("bPlay").innerHTML = "&#9208;"; resetLog();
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
  drawFootpaths(rx, ry);
  drawFlatProps();

  // travelled route (cyan ribbon on the road)
  const path = [];
  for (let k = 0; k <= i; k++) { if (path.length === 0) path.push(NODE[FR[k].from]); if (FR[k].from !== FR[k].to && k < i) path.push(NODE[FR[k].to]); }
  path.push({ x: rx, y: ry });
  for (let k = 0; k + 1 < path.length; k++) {
    const a = path[k], b = path[k + 1], dx = b.x - a.x, dy = b.y - a.y, l = Math.hypot(dx, dy);
    if (l > 0.01) quad(a.x, a.y, b.x, b.y, -dy / l, dx / l, -0.55, 0.55, 0.06, "rgba(34,211,238,0.92)");
  }
  // destination ring and pickup ring
  const tg = NODE[META.targetId], sp = NODE[META.startId], pulse = 0.5 + 0.5 * Math.sin(simTime * 3);
  ellipse3(tg.x, tg.y, 3.2 + pulse, 3.2 + pulse, 0, "rgba(16,185,129,0.30)", 0.07, "#10b981");
  ellipse3(sp.x, sp.y, 2.6, 2.6, 0, "rgba(249,115,22,0.28)", 0.07, "#f97316");
  drawCanopies(rx, ry);

  // all upright things, sorted far -> near
  const items = [];
  propItems(items, rx, ry);
  WORLD.trees.forEach(function (t) { items.push({ d: toCam([t[0], t[1], 0])[2], f: () => drawTree(t[0], t[1], t[2]) }); });
  EDGES.forEach(function (e) { if (!e.covered && e.len > 8) items.push({ d: toCam([e.mx, e.my, 0])[2], f: () => drawSign(e.mx + e.nx * 2.1, e.my + e.ny * 2.1) }); });
  obstaclePositions("ped", i, u).forEach(function (o) { items.push({ d: toCam([o.x, o.y, 0])[2], f: () => drawPed(o.x, o.y, o.h, simTime, SHIRTS[o.j % SHIRTS.length]) }); });
  obstaclePositions("car", i, u).forEach(function (o) { items.push({ d: toCam([o.x, o.y, 0])[2], f: () => drawCar(o.x, o.y, o.h) }); });
  const bob = pose.wob * 0.15 + (pose.want !== null ? 0.04 * Math.sin(simTime * 14) : 0);
  if (cam.persp) items.push({ d: toCam([rx, ry, 0])[2], f: () => drawRobot(rx, ry, hdg, bob, simTime, 1) });
  items.sort((a, b) => b.d - a.d);
  items.forEach(function (it) { if (!cam.persp || it.d > cam.near) it.f(); });

  // far views: the robot is drawn last, bigger, with a pulsing ring, so it can never be hidden and is easy to follow
  if (!cam.persp) {
    const ring = 3.6 + 0.7 * Math.sin(simTime * 5);
    disc([rx, ry, 0.4], ring, "rgba(34,211,238,0.22)", "rgba(34,211,238,0.95)");
    drawRobot(rx, ry, hdg, bob, simTime, 1.9);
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
if (META.animate === false) { T = TOTAL + HOLD; }          // "Animate movement" switched off: jump straight to the end
window.__player = { frame: frame, setMode: setMode, restart: restart, state: function () { return { T: T, total: TOTAL, ended: ended, mode: camMode }; } };
requestAnimationFrame(frame);
})();
</script>
</body></html>
"""
