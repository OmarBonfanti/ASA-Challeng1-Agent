/**
 * Agent v2 - Deliveroo.js
 *
 * Main features:
 *  - BFS with actual distances (walls + arrows) and caching
 *  - Memory of out-of-sight parcels, with locally estimated rewards
 *  - "Points per step" utility for multi-parcel routes, accounting for parcel decay
 *  - Map analysis at startup to identify hunting zones near spawners
 *  - Zone switching when an area is too crowded or "dry"
 *  - Opportunistic pickup/putdown along the route
 *
 * File structure:
 *   1. Setup and utilities
 *   2. Configuration (tuning + server parameters)
 *   3. Map and graph
 *   4. Pathfinding (BFS)
 *   5. Beliefs and sensing
 *   6. Dynamic obstacles
 *   7. Route evaluation
 *   8. Hunting zones
 *   9. Deliberation
 *  10. Actions and intention execution
 *  11. Main loop
 */

import "dotenv/config";
import { DjsConnect } from "@unitn-asa/deliveroo-js-sdk/client";

const client = DjsConnect();

/* ================================================================== */
/* 1. SETUP AND UTILITIES                                               */
/* ================================================================== */

/** Signals used to interrupt an intention by throwing an exception. */
const STOP = Symbol("stopped");
const BLOCKED = Symbol("blocked by stationary agent");

/** Consecutive attempts against the same stationary obstacle before changing route. */
const BLOCKED_RETRIES = 2;
/** How long to avoid a blocked delivery tile. */
const DELIVERY_BLOCK_COOLDOWN_MS = 2500;
/** Sentinel value for "infinite distance" in BFS matrices (Uint16). */
const INF = 65535;

/** Available directions: [action, dx, dy]. */
const DIRS = [
  ["right", 1, 0],
  ["left", -1, 0],
  ["up", 0, 1],
  ["down", 0, -1],
];

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const now = () => Date.now();

/** Short pause with random jitter, used while waiting for a path to clear. */
const jitterSleep = (base = 80, spread = 120) =>
  sleep(base + Math.random() * spread);

/** Manhattan distance (coordinates are rounded). */
const manhattan = (a, b) =>
  Math.abs(Math.round(a.x) - Math.round(b.x)) +
  Math.abs(Math.round(a.y) - Math.round(b.y));

/**
 * Converts a textual duration to milliseconds.
 * Examples: "1s" -> 1000, "500ms" -> 500, "infinite" -> Infinity.
 */
function parseMs(v, dflt) {
  if (v === undefined || v === null) return dflt;
  if (typeof v === "number") return v;
  const s = String(v).trim().toLowerCase();
  if (s === "infinite" || s === "inf" || s === "-1") return Infinity;
  const m = s.match(/^(\d+(?:\.\d+)?)\s*(ms|s|m)?$/);
  if (!m) return dflt;
  const n = parseFloat(m[1]);
  return m[2] === "ms" ? n : m[2] === "m" ? n * 60000 : n * 1000;
}

/* ================================================================== */
/* 2. CONFIGURATION                                                    */
/* ================================================================== */

/** Agent tuning parameters. */
const TUNING = {
  HYSTERESIS: 1.25, // A new intention must be 25% better to replace the current one.
  K_CANDIDATES: 7, // Parcels considered during route search.
  MAX_DEPTH: 3, // Maximum parcels per route.
  AGENT_TTL: 3000, // ms: validity of stored agent/crate positions (for blocking).
  CROWD_TTL: 8000, // ms: time window for counting agents in an area.
  CROWD_LIMIT: 2, // At least this many agents makes an area "too crowded".
  COOLDOWN_MS: 10000, // ms: how long to avoid a rejected area.
  N_BASES: 6, // Candidate hunting zones.
  BASE_STICKY: 1.2, // Bonus for the current zone (prevents oscillation).
};

/** Game parameters: defaults, overridden by onConfig. */
const CFG = {
  MOVE_MS: 50, // Duration of one move.
  DECAY_MS: 1000, // Time between one-point parcel reward decreases.
  GEN_MS: 2000, // Parcel generation interval.
  MAX_PARCELS: 5,
  REWARD_AVG: 30,
  OBS_PARCELS: 5, // Parcel observation radius.
  OBS_AGENTS: 5, // Agent observation radius.
  CAPACITY: Infinity, // Maximum parcels carried at once.
  configured: false,
};

/** Measured average duration of one move (exponential moving average). */
let stepMs = CFG.MOVE_MS;

/** Reward lost by a parcel per move. */
const K = () => (Number.isFinite(CFG.DECAY_MS) ? stepMs / CFG.DECAY_MS : 0);

client.onConfig((config) => {
  const G = config.GAME ?? {};
  const pl = G.player ?? {};
  const pc = G.parcels ?? {};

  CFG.MOVE_MS = pl.movement_duration ?? CFG.MOVE_MS;
  stepMs = CFG.MOVE_MS;
  CFG.OBS_PARCELS =
    pl.parcels_observation_distance ??
    pl.observation_distance ??
    CFG.OBS_PARCELS;
  CFG.OBS_AGENTS =
    pl.agents_observation_distance ?? pl.observation_distance ?? CFG.OBS_AGENTS;
  CFG.CAPACITY =
    typeof pl.capacity === "number" && pl.capacity > 0 ? pl.capacity : Infinity;
  CFG.DECAY_MS = parseMs(pc.decaying_event, CFG.DECAY_MS);
  CFG.GEN_MS = parseMs(pc.generation_event, CFG.GEN_MS);
  CFG.MAX_PARCELS = pc.max ?? CFG.MAX_PARCELS;
  CFG.REWARD_AVG = pc.reward_avg ?? CFG.REWARD_AVG;
  CFG.configured = true;

  console.log("[config]", JSON.stringify(CFG));
});

/* ================================================================== */
/* 3. MAP AND GRAPH                                                    */
/* ================================================================== */

/** Tiles received from the server: "x,y" -> type (string). */
const tileMap = new Map();
let W = 0;
let H = 0;

/** World state derived from the map (graph, spawners, deliveries, bases). */
const world = {
  ready: false,
  N: 0, // Total number of tiles (W * H).
  types: [], // Type of each tile (undefined if missing).
  walkable: null, // 1 if the tile is traversable.
  adj: [], // Outgoing edges: [{ to, action }].
  spawners: [], // Indices of spawner tiles (type "1").
  deliveries: [], // Indices of delivery tiles (type "2").
  bases: [], // Hunting zones.
  distCache: new Map(), // Source index -> BFS distance array.
};

const idx = (x, y) => y * W + x;
const xy = (i) => ({ x: i % W, y: Math.floor(i / W) });
const inBounds = (x, y) => x >= 0 && y >= 0 && x < W && y < H;

function addTile(t) {
  if (t && Number.isFinite(t.x) && Number.isFinite(t.y))
    tileMap.set(t.x + "," + t.y, String(t.type));
}

client.onMap((w, h, tiles) => {
  const spawners = tiles.filter((t) => String(t.type) === "1").length;
  console.log(`[raw map] ${w}x${h} tiles=${tiles.length} spawners=${spawners}`);
  for (const t of tiles) addTile(t);

  // Some server versions report width/height as the last index (24x24)
  // instead of the number of columns/rows (25x25). Tile coordinates are the
  // most reliable way to include the final row and column.
  const maxX = Math.max(-1, ...tiles.map((t) => t.x));
  const maxY = Math.max(-1, ...tiles.map((t) => t.y));
  W = Math.max(w, maxX + 1);
  H = Math.max(h, maxY + 1);
  if (W !== w || H !== h)
    console.log(
      `[map dimensions] server=${w}x${h}, coordinate-based=${W}x${H}`,
    );
});

// Some SDK versions call onTile with an {x,y,type} object: accept that form,
// but a signature of (x,y,delivery) must NOT overwrite known tiles.
client.onTile((a) => {
  if (a && typeof a === "object") addTile(a);
});

/**
 * An arrow tile cannot be ENTERED from the direction opposite to its arrow.
 * An undefined `type` or "0" means a wall / missing tile.
 */
function canEnter(type, dx, dy) {
  if (type === undefined || type === "0") return false;
  if (type === "←" && dx === 1) return false;
  if (type === "→" && dx === -1) return false;
  if (type === "↓" && dy === 1) return false;
  if (type === "↑" && dy === -1) return false;
  return true;
}

/** Builds the navigation graph from the map and computes hunting zones. */
function initWorld() {
  // Fallback: derive dimensions from tile coordinates.
  if (!W || !H) {
    for (const k of tileMap.keys()) {
      const [x, y] = k.split(",").map(Number);
      W = Math.max(W, x + 1);
      H = Math.max(H, y + 1);
    }
  }

  const N = (world.N = W * H);

  // Tile types.
  world.types = new Array(N).fill(undefined);
  for (const [k, t] of tileMap) {
    const [x, y] = k.split(",").map(Number);
    if (inBounds(x, y)) world.types[idx(x, y)] = t;
  }

  // Traversable tiles.
  world.walkable = new Uint8Array(N);
  for (let i = 0; i < N; i++) {
    const t = world.types[i];
    world.walkable[i] = t !== undefined && t !== "0" ? 1 : 0;
  }

  // Edges, spawners, and deliveries.
  world.adj = new Array(N);
  world.spawners = [];
  world.deliveries = [];
  for (let i = 0; i < N; i++) {
    world.adj[i] = [];
    if (!world.walkable[i]) continue;
    if (world.types[i] === "1") world.spawners.push(i);
    if (world.types[i] === "2") world.deliveries.push(i);

    const { x, y } = xy(i);
    for (const [action, dx, dy] of DIRS) {
      const nx = x + dx;
      const ny = y + dy;
      if (!inBounds(nx, ny)) continue;
      const j = idx(nx, ny);
      if (world.walkable[j] && canEnter(world.types[j], dx, dy))
        world.adj[i].push({ to: j, action });
    }
  }

  world.distCache = new Map();
  initBases();
  world.ready = true;

  console.log(
    `[world] ${W}x${H} spawners=${world.spawners.length} deliveries=${world.deliveries.length} basi=${world.bases.length}`,
  );
  for (const b of world.bases)
    console.log(
      `   base (${b.x},${b.y}) score=${b.score.toFixed(2)} spawn visibili=${b.covered}`,
    );
}

/* ================================================================== */
/* 4. PATHFINDING (BFS)                                                 */
/* ================================================================== */

/**
 * Runs BFS from `src`. Optionally avoids tiles in `blocked` and
 * returns parents/actions for reconstructing paths.
 */
function bfs(src, blocked = null, wantParents = false) {
  const N = world.N;
  const dist = new Uint16Array(N).fill(INF);
  const parent = wantParents ? new Int32Array(N).fill(-1) : null;
  const parAct = wantParents ? new Array(N) : null;
  const q = new Int32Array(N);
  let h = 0;
  let t = 0;

  q[t++] = src;
  dist[src] = 0;
  while (h < t) {
    const u = q[h++];
    for (const e of world.adj[u]) {
      const v = e.to;
      if (dist[v] !== INF) continue;
      if (blocked && blocked.has(v)) continue;
      dist[v] = dist[u] + 1;
      if (wantParents) {
        parent[v] = u;
        parAct[v] = e.action;
      }
      q[t++] = v;
    }
  }
  return { dist, parent, parAct };
}

/** Distances from `src` to every tile, with caching. */
function distFrom(src) {
  let d = world.distCache.get(src);
  if (!d) {
    if (world.distCache.size > 4000) world.distCache.clear();
    d = bfs(src).dist;
    world.distCache.set(src, d);
  }
  return d;
}

/** Actual distance (in moves) from a to b; Infinity if unreachable. */
function D(a, b) {
  const ax = Math.round(a.x);
  const ay = Math.round(a.y);
  const bx = Math.round(b.x);
  const by = Math.round(b.y);
  if (!inBounds(ax, ay) || !inBounds(bx, by)) return Infinity;
  const v = distFrom(idx(ax, ay))[idx(bx, by)];
  return v === INF ? Infinity : v;
}

/** Actions from `from` to `to`, avoiding `blocked`; null if no path exists. */
function pathActions(from, to, blocked) {
  const s = idx(Math.round(from.x), Math.round(from.y));
  const g = idx(Math.round(to.x), Math.round(to.y));
  const { dist, parent, parAct } = bfs(s, blocked, true);
  if (dist[g] === INF) return null;

  const acts = [];
  for (let v = g; v !== s; v = parent[v]) acts.push(parAct[v]);
  return acts.reverse();
}

/** Position reached from `p` after performing `action`. */
function applyAction(p, action) {
  const [, dx, dy] = DIRS.find((d) => d[0] === action);
  return { x: p.x + dx, y: p.y + dy };
}

/** Nearest delivery from `pos`, skipping deliveries on cooldown when possible. */
function bestDeliveryFrom(pos) {
  let best = { tile: null, d: Infinity };
  for (const i of world.deliveries) {
    if ((deliveryCooldown.get(i) ?? 0) > now()) continue;
    const t = xy(i);
    const d = D(pos, t);
    if (d < best.d) best = { tile: t, d };
  }
  // If all deliveries are on cooldown, try the nearest one anyway.
  if (!best.tile)
    for (const i of world.deliveries) {
      const t = xy(i);
      const d = D(pos, t);
      if (d < best.d) best = { tile: t, d };
    }
  return best;
}

/* ================================================================== */
/* 5. BELIEFS AND SENSING                                               */
/* ================================================================== */

const me = { id: "", name: "", x: -1, y: -1, score: 0 };

const parcels = new Map(); // id -> { id, x, y, reward, carriedBy, seenAt }
const agents = new Map(); // id -> { id, x, y, seenAt }
const crates = new Map(); // id -> { id, x, y, seenAt }
const blacklist = new Map(); // Parcel ID -> timestamp until which it is ignored.
const deliveryCooldown = new Map(); // Delivery index -> timestamp until which it is avoided.

/** Current intention and flag for a scheduled reconsideration. */
let current = null;
let pending = false;

/** Estimated parcel reward at time `t`. */
const rNow = (p, t = now()) =>
  Number.isFinite(CFG.DECAY_MS)
    ? p.reward - (t - p.seenAt) / CFG.DECAY_MS
    : p.reward;

const isBlack = (id) => (blacklist.get(id) ?? 0) > now();
const carriedParcels = () =>
  [...parcels.values()].filter((p) => p.carriedBy === me.id);

/** True if `p` is within observation radius `R` of me. */
const canSee = (p, R) => me.x >= 0 && manhattan(me, p) < R;

client.onSensing((sensing) => {
  const t = now();
  const { self, parcels: sp = [], agents: sa = [], crates: sc = [] } = sensing;

  // --- self ---
  if (self) {
    me.id = self.id ?? me.id;
    me.name = self.name ?? me.name;
    me.score = self.score ?? me.score;
    // Ignore fractional coordinates (movement in progress); x=0 is valid.
    if (Number.isInteger(self.x) && Number.isInteger(self.y)) {
      me.x = self.x;
      me.y = self.y;
    }
  }

  // --- parcels: remember them and forget them only if their tile is visible and empty ---
  const seen = new Set();
  for (const p of sp) {
    seen.add(p.id);
    parcels.set(p.id, {
      id: p.id,
      x: Math.round(p.x),
      y: Math.round(p.y),
      reward: p.reward,
      carriedBy: p.carriedBy ?? null,
      seenAt: t,
    });
  }
  for (const [id, p] of parcels) {
    if (!seen.has(id) && canSee(p, CFG.OBS_PARCELS)) parcels.delete(id);
    else if (p.carriedBy && p.carriedBy !== me.id && t - p.seenAt > 4000)
      parcels.delete(id);
    else if (rNow(p, t) <= 0) parcels.delete(id);
  }

  // --- other agents ---
  const seenA = new Set();
  for (const a of sa) {
    if (a.id === me.id) continue;
    seenA.add(a.id);
    agents.set(a.id, { id: a.id, x: a.x, y: a.y, seenAt: t });
  }
  for (const [id, a] of agents) {
    if (!seenA.has(id) && canSee(a, CFG.OBS_AGENTS)) agents.delete(id);
    else if (t - a.seenAt > 20000) agents.delete(id);
  }

  // --- crates ---
  // Tiles 5 and 5! remain floor in the graph; crates temporarily block
  // access based on the latest observations.
  const seenC = new Set();
  for (const c of sc) {
    seenC.add(c.id);
    crates.set(c.id, { id: c.id, x: c.x, y: c.y, seenAt: t });
  }
  for (const [id, c] of crates) {
    if (!seenC.has(id) && canSee(c, CFG.OBS_AGENTS)) crates.delete(id);
    else if (t - c.seenAt > TUNING.AGENT_TTL) crates.delete(id);
  }

  scheduleReconsider();
});

/* ================================================================== */
/* 6. DYNAMIC OBSTACLES (AGENTS AND CRATES)                             */
/* ================================================================== */

/** True if object `o` (including mid-move) occupies tile (x, y). */
function coversTile(o, x, y) {
  return (
    new Set([Math.floor(o.x), Math.ceil(o.x)]).has(x) &&
    new Set([Math.floor(o.y), Math.ceil(o.y)]).has(y)
  );
}

/** First recently seen object in `source` occupying (x, y), or null. */
function findObstacleAt(source, x, y) {
  const t = now();
  for (const o of source.values()) {
    if (t - o.seenAt > TUNING.AGENT_TTL) continue;
    if (coversTile(o, x, y)) return o;
  }
  return null;
}

const agentBlocking = (x, y) => findObstacleAt(agents, x, y);
const crateBlocking = (x, y) => findObstacleAt(crates, x, y);

/** Tiles occupied (or about to be occupied) by recently seen agents and crates. */
function blockedSet() {
  const s = new Set();
  const t = now();
  for (const source of [agents, crates]) {
    for (const o of source.values()) {
      if (t - o.seenAt > TUNING.AGENT_TTL) continue;
      for (const x of new Set([Math.floor(o.x), Math.ceil(o.x)]))
        for (const y of new Set([Math.floor(o.y), Math.ceil(o.y)]))
          if (inBounds(x, y)) s.add(idx(x, y));
    }
  }
  if (inBounds(me.x, me.y)) s.delete(idx(me.x, me.y));
  return s;
}

/* ================================================================== */
/* 7. ROUTE EVALUATION                                                  */
/* ================================================================== */

/**
 * Parcel weight in [0,1]: the estimated probability that we can actually collect it.
 *  - A closer opponent results in a lower weight.
 *  - A parcel unseen for a while may already have been collected.
 */
function parcelWeight(p, t = now()) {
  let w = 1;
  const mine = D(me, p);
  for (const a of agents.values()) {
    if (t - a.seenAt > 4000) continue;
    const da = manhattan(a, p);
    if (da + 1 < mine) w = Math.min(w, 0.15);
    else if (da <= mine) w = Math.min(w, 0.5);
  }
  const age = t - p.seenAt;
  w *= Math.max(0.25, 1 - age / 30000);
  return w;
}

/**
 * Route utility: collect parcels `ids` in order, then deliver them.
 * All parcels (carried and to be collected) lose K() reward per move
 * until delivery.
 *   u = expected delivery value / total moves
 */
function routeValue(ids, t = now()) {
  const carried = carriedParcels();
  const k = K();
  let steps = 0;
  let cur = { x: me.x, y: me.y };
  const picks = [];

  for (const id of ids) {
    const p = parcels.get(id);
    if (!p) return { u: 0 };
    const d = D(cur, p);
    if (!Number.isFinite(d)) return { u: 0 };
    steps += d;
    cur = p;
    picks.push(p);
  }
  if (carried.length + picks.length === 0) return { u: 0 };

  const del = bestDeliveryFrom(cur);
  if (!Number.isFinite(del.d)) return { u: 0 };
  steps += del.d;

  let value = 0;
  for (const p of carried) value += Math.max(0, rNow(p, t) - k * steps);
  for (const p of picks)
    value += parcelWeight(p, t) * Math.max(0, rNow(p, t) - k * steps);

  return { u: value / Math.max(steps, 1), value, steps };
}

/**
 * Finds the best route: an optional immediate delivery, individual parcels,
 * and combinations (DFS) among the top K_CANDIDATES, up to MAX_DEPTH.
 */
function bestRoute() {
  const t = now();
  const carried = carriedParcels();
  const capLeft = CFG.CAPACITY - carried.length;
  let best = null;

  const consider = (ids) => {
    const r = routeValue(ids, t);
    if (r.u > 0 && (!best || r.u > best.u))
      best = {
        type: "route",
        ids: [...ids],
        u: r.u,
        key: "route:" + ids.join(","),
      };
    return r.u;
  };

  // Deliver carried parcels immediately.
  if (carried.length > 0) consider([]);

  if (capLeft > 0) {
    // Parcel candidates, sorted by single-parcel route utility.
    const cands = [];
    for (const p of parcels.values()) {
      if (p.carriedBy || isBlack(p.id) || rNow(p, t) <= 0) continue;
      if (!Number.isFinite(D(me, p))) continue;
      cands.push({ p, u: consider([p.id]) });
    }
    cands.sort((a, b) => b.u - a.u);
    const top = cands.slice(0, TUNING.K_CANDIDATES).map((c) => c.p.id);

    // Multi-parcel combinations.
    const depthMax = Math.min(TUNING.MAX_DEPTH, capLeft);
    const dfs = (prefix, remaining) => {
      for (const id of remaining) {
        const ids = [...prefix, id];
        if (ids.length > 1) consider(ids);
        if (ids.length < depthMax)
          dfs(
            ids,
            remaining.filter((x) => x !== id),
          );
      }
    };
    if (depthMax > 1) dfs([], top);
  }
  return best;
}

/** Current utility of an executing "route" intention; -1 if it is no longer valid. */
function evaluateRoute(intent) {
  const carriedIds = new Set(carriedParcels().map((p) => p.id));
  const left = intent.ids.filter((id) => !carriedIds.has(id));
  const t = now();
  for (const id of left) {
    const p = parcels.get(id);
    if (!p || p.carriedBy || rNow(p, t) <= 0 || isBlack(id)) return -1;
  }
  return routeValue(left, t).u;
}

/* ================================================================== */
/* 8. HUNTING ZONES                                                     */
/* ================================================================== */

/** Default hunting base used when the map has no candidates. */
const fallbackBase = () => ({
  x: me.x,
  y: me.y,
  score: 0,
  covered: 0,
  dryMs: Infinity,
  cooldownUntil: 0,
});

/** Current hunting zone (for the stability bonus). */
let currentBase = null;

/**
 * Map analysis: parcels spawn on a randomly selected free spawner tile (type 1).
 * For each candidate tile, estimate its expected return:
 *   sum, over spawners visible from that tile, of
 *   (average reward - reward lost during the trip) / trip length
 * where a trip goes from the spawner to the nearest delivery.
 * Reachable but non-visible spawners contribute one quarter of their value.
 */
function initBases() {
  const R = CFG.OBS_PARCELS;
  const S = world.spawners;
  world.bases = [];
  if (!S.length) {
    world.bases = [fallbackBase()];
    return;
  }

  const k0 = Number.isFinite(CFG.DECAY_MS) ? CFG.MOVE_MS / CFG.DECAY_MS : 0;
  const tripAfter = S.map((s) => bestDeliveryFrom(xy(s)).d);
  const stride = world.N > 1500 ? 2 : 1; // Sample every other tile on large maps.
  const cands = [];

  for (let i = 0; i < world.N; i += stride) {
    if (!world.walkable[i]) continue;
    const t = xy(i);
    const d = distFrom(i);
    let score = 0;
    let covered = 0;

    S.forEach((s, j) => {
      const dts = d[s];
      if (dts === INF || !Number.isFinite(tripAfter[j])) return;
      const trip = dts + tripAfter[j];
      const rate = Math.max(0, CFG.REWARD_AVG - k0 * trip) / (trip + 1);
      if (manhattan(t, xy(s)) < R) {
        score += rate;
        covered++;
      } else if (dts <= 2 * R) score += 0.25 * rate;
    });

    if (score > 0) cands.push({ x: t.x, y: t.y, score, covered });
  }

  // Select the best bases, progressively reducing minimum separation
  // until enough candidates are found.
  cands.sort((a, b) => b.score - a.score);
  for (const sep of [Math.max(3, R), Math.ceil(R / 2), 1]) {
    world.bases = [];
    for (const c of cands) {
      if (world.bases.length >= TUNING.N_BASES) break;
      if (world.bases.every((b) => manhattan(b, c) >= sep)) world.bases.push(c);
    }
    if (world.bases.length >= Math.min(3, cands.length)) break;
  }

  for (const b of world.bases) {
    const f = Math.max(0.05, b.covered / S.length);
    b.dryMs = Math.max(10000, (5 * CFG.GEN_MS) / f); // After this time, the zone is considered "dry".
    b.cooldownUntil = 0;
  }
  if (!world.bases.length) world.bases = [fallbackBase()];
}

/** Number of recently seen agents near a base. */
function crowdAround(b) {
  const t = now();
  let n = 0;
  for (const a of agents.values())
    if (
      t - a.seenAt < TUNING.CROWD_TTL &&
      manhattan(a, b) < CFG.OBS_PARCELS + 1
    )
      n++;
  return n;
}

/** Chooses the hunting zone with the best score adjusted for crowding, cooldown, and distance. */
function chooseBase() {
  const t = now();
  let best = null;
  let bs = -1;

  for (const b of world.bases) {
    const dm = D(me, b);
    if (!Number.isFinite(dm)) continue;

    const crowd = crowdAround(b);
    let f = 1 / (1 + crowd); // My share when there are (1 + crowd) agents.
    if (crowd >= TUNING.CROWD_LIMIT) f *= 0.3; // Too crowded: another zone is preferable.
    if (t < b.cooldownUntil) f *= 0.1; // The zone was rejected recently.

    let s = (b.score * f) / (1 + 0.03 * dm);
    if (b === currentBase) s *= TUNING.BASE_STICKY;

    if (s > bs) {
      bs = s;
      best = b;
    }
  }
  return best ?? world.bases[0];
}

/* ================================================================== */
/* 9. DELIBERATION                                                      */
/* ================================================================== */

/** True if I can keep hunting with carried parcels without letting them expire. */
function canSafelyHuntWithCargo() {
  const carried = carriedParcels();
  if (!carried.length) return false;

  const delivery = bestDeliveryFrom(me);
  if (!Number.isFinite(delivery.d)) return false;
  if (!Number.isFinite(CFG.DECAY_MS)) return true;

  // A parcel remains carried until its reward decays: use the most urgent one
  // as the limit, with a margin to avoid arriving just in time.
  const etaMs = delivery.d * stepMs;
  const safetyMs = Math.max(3000, 2 * stepMs);
  const remainingMs = Math.min(
    ...carried.map((p) => Math.max(0, rNow(p)) * CFG.DECAY_MS),
  );
  return remainingMs > etaMs + safetyMs;
}

/** Conservative estimate of points per move generated by hunting at a base. */
function expectedHuntValuePerStep(base) {
  const spawnCount = world.spawners.length;
  if (!spawnCount || !Number.isFinite(CFG.GEN_MS) || CFG.GEN_MS <= 0) return 0;

  const carried = carriedParcels().length;
  const freeCapacity = Number.isFinite(CFG.CAPACITY)
    ? Math.max(0, CFG.CAPACITY - carried)
    : 1;
  if (freeCapacity === 0) return 0;

  const spawnProbability = Math.min(1, base.covered / spawnCount);
  const crowdShare = 1 / (1 + crowdAround(base));
  const averageSpawnEfficiency = base.score / spawnCount;
  const expectedTripSteps =
    CFG.REWARD_AVG / Math.max(0.05, averageSpawnEfficiency);
  const generationSteps = CFG.GEN_MS / stepMs;
  const approachSteps = D(me, base);
  if (!Number.isFinite(approachSteps)) return 0;

  // The expected parcel loses reward on the way to delivery.
  const rewardAtDelivery = Number.isFinite(CFG.DECAY_MS)
    ? Math.max(0, CFG.REWARD_AVG - (expectedTripSteps * stepMs) / CFG.DECAY_MS)
    : CFG.REWARD_AVG;

  // One expected parcel per interval: a conservative estimate, limited by capacity.
  const expectedReward = rewardAtDelivery * spawnProbability * crowdShare;
  return expectedReward / (generationSteps + approachSteps + expectedTripSteps);
}

/** If carrying parcels and delivery is the only route, is it better to keep hunting? */
function shouldHuntInsteadOfDeliver(route, base) {
  return (
    route?.ids.length === 0 &&
    canSafelyHuntWithCargo() &&
    expectedHuntValuePerStep(base) > route.u
  );
}

/** Chooses the next intention: a collection/delivery route or hunting. */
function deliberate() {
  const route = bestRoute();
  const base = chooseBase();
  if (route && !shouldHuntInsteadOfDeliver(route, base)) return route;
  return { type: "hunt", base, u: 0, key: "hunt:" + base.x + "," + base.y };
}

/** Schedules (with debounce) a reconsideration of the current intention. */
function scheduleReconsider() {
  if (pending || !world.ready) return;
  pending = true;
  setTimeout(() => {
    pending = false;
    try {
      reconsider();
    } catch (e) {
      console.error("[reconsider]", e);
    }
  }, 40);
}

/** Interrupts the current intention if a clearly better one is available. */
function reconsider() {
  if (!current || current.stopped || !world.ready || me.x < 0) return;
  const best = deliberate();
  if (best.key === current.key) return;

  if (current.type === "hunt") {
    if (best.type === "route" || best.base !== current.base) current.stop();
    return;
  }

  // "Route" intention: hysteresis prevents oscillation.
  const cur = evaluateRoute(current);
  if (cur <= 0 || best.u > cur * TUNING.HYSTERESIS) current.stop();
}

/* ================================================================== */
/* 10. ACTIONS AND INTENTION EXECUTION                                  */
/* ================================================================== */

/* ---------- Basic actions ---------- */

/** Picks up parcels on the current tile and updates beliefs. */
async function pickup() {
  await client.emitPickup();
  for (const p of parcels.values())
    if (!p.carriedBy && p.x === me.x && p.y === me.y) p.carriedBy = me.id;
}

/** Delivers carried parcels and removes them from beliefs. */
async function putdown() {
  await client.emitPutdown();
  for (const [id, p] of parcels) if (p.carriedBy === me.id) parcels.delete(id);
}

/** Picks up / delivers parcels when already on the correct tile (zero travel cost). */
async function opportunistic() {
  const t = world.types[idx(me.x, me.y)];
  const here = [...parcels.values()].filter(
    (p) => !p.carriedBy && p.x === me.x && p.y === me.y && rNow(p) > 0,
  );
  if (here.length && carriedParcels().length < CFG.CAPACITY) await pickup();
  if (t === "2" && carriedParcels().length > 0) await putdown();
}

/* ---------- Movement ---------- */

/**
 * Walks toward (tx, ty), replanning when obstacles change.
 *  - `until`: early exit condition
 *  - throws STOP if the intention is interrupted
 *  - throws BLOCKED if a stationary obstacle does not move after BLOCKED_RETRIES attempts
 */
async function goTo(intent, tx, ty, until = null) {
  const target = { x: tx, y: ty };
  let blockedStreak = 0;
  let lastBlocker = null;
  let stationaryAttempts = 0;

  /** Waits for tile (x, y) to clear; gives up if the obstacle stays put. */
  const waitForBlocker = async (x, y) => {
    const agent = agentBlocking(x, y);
    const crate = agent ? null : crateBlocking(x, y);
    const blocker = agent ?? crate;

    if (!blocker) {
      lastBlocker = null;
      stationaryAttempts = 0;
      await jitterSleep();
      return;
    }

    const signature = `${crate ? "crate" : "agent"}:${blocker.id}:${blocker.x},${blocker.y}`;
    stationaryAttempts = signature === lastBlocker ? stationaryAttempts + 1 : 1;
    lastBlocker = signature;

    if (stationaryAttempts >= BLOCKED_RETRIES) {
      console.log(
        `[path] ${crate ? "crate" : "agent " + blocker.id} stationary at (${blocker.x},${blocker.y}): changing route`,
      );
      throw BLOCKED;
    }
    await jitterSleep();
  };

  while (true) {
    if (intent.stopped) throw STOP;
    if (until && until()) return;

    // Arrived.
    if (me.x === tx && me.y === ty) {
      await opportunistic();
      return;
    }

    // Find a path that avoids known obstacles.
    const acts = pathActions(me, target, blockedSet());

    if (!acts) {
      // No clear path: determine whether this is a temporary obstacle or an unreachable target.
      const unrestricted = pathActions(me, target, null);
      if (!unrestricted)
        throw new Error(`target (${tx},${ty}) non raggiungibile`);

      // Find the first obstructed tile along the unrestricted path.
      let pos = { x: me.x, y: me.y };
      let obstruction = null;
      for (const action of unrestricted) {
        pos = applyAction(pos, action);
        if (blockedSet().has(idx(pos.x, pos.y))) {
          obstruction = pos;
          break;
        }
      }

      if (obstruction) {
        await waitForBlocker(obstruction.x, obstruction.y);
        continue;
      }
      if (++blockedStreak > 10) throw new Error("blocked by other agents");
      await jitterSleep();
      continue;
    }
    blockedStreak = 0;

    // Follow the path one move at a time.
    for (const a of acts) {
      if (intent.stopped) throw STOP;
      if (until && until()) return;

      const next = applyAction(me, a);
      if (blockedSet().has(idx(next.x, next.y))) {
        await waitForBlocker(next.x, next.y);
        break; // Replan, or switch intentions if the obstacle remains stationary.
      }

      const t0 = now();
      const st = await client.emitMove(a);
      if (st && Number.isFinite(st.x) && Number.isFinite(st.y)) {
        me.x = Math.round(st.x);
        me.y = Math.round(st.y);
        stepMs = 0.8 * stepMs + 0.2 * Math.max(1, now() - t0); // EMA of move duration.
        await opportunistic();
      } else {
        await sleep(30 + Math.random() * 100); // Move failed: someone is in the way.
        break;
      }
    }
  }
}

/* ---------- Intentions ---------- */

/** "Route" intention: collects parcels in order, then delivers them. */
async function runRoute(intent) {
  // Collection.
  for (const id of intent.ids) {
    const p = parcels.get(id);
    if (p && p.carriedBy === me.id) continue;
    if (!p || p.carriedBy) throw new Error("pacco non più disponibile");

    try {
      await goTo(intent, p.x, p.y);
    } catch (e) {
      if (e !== STOP) blacklist.set(id, now() + 8000);
      throw e;
    }

    const q = parcels.get(id);
    if (q && !q.carriedBy && q.x === me.x && q.y === me.y) await pickup();
  }

  // Delivery: stop as soon as nothing is carried
  // (for example, after a putdown on a delivery tile along the way).
  while (carriedParcels().length > 0) {
    if (intent.stopped) throw STOP;
    const del = bestDeliveryFrom(me);
    if (!del.tile) throw new Error("nessuna delivery raggiungibile");

    try {
      await goTo(
        intent,
        del.tile.x,
        del.tile.y,
        () => carriedParcels().length === 0,
      );
      if (carriedParcels().length === 0)
        deliveryCooldown.delete(idx(me.x, me.y));
    } catch (e) {
      if (e === BLOCKED) {
        deliveryCooldown.set(
          idx(del.tile.x, del.tile.y),
          now() + DELIVERY_BLOCK_COOLDOWN_MS,
        );
        await sleep(100);
      }
      throw e;
    }
  }
}

/** True if at least one unclaimed parcel is currently visible. */
function anyFreeParcelVisible() {
  const t = now();
  for (const p of parcels.values())
    if (!p.carriedBy && t - p.seenAt < 600 && canSee(p, CFG.OBS_PARCELS))
      return true;
  return false;
}

/**
 * "Hunt" intention: patrols spawners covered by the base instead of
 * staying on a single tile. The loop continues while the area is productive;
 * if it becomes "dry", the base enters cooldown.
 */
async function runHunt(intent) {
  const b = intent.base;
  currentBase = b;
  let dryStart = null;

  const patrol = world.spawners
    .map((i) => xy(i))
    .filter(
      (s) => manhattan(b, s) < CFG.OBS_PARCELS && Number.isFinite(D(b, s)),
    )
    .sort((a, c) => D(b, a) - D(b, c));
  let patrolIndex = 0;

  while (!intent.stopped) {
    // If the remaining time approaches the delivery time, immediately
    // reconsider a route even without a new sensing event.
    if (carriedParcels().length && deliberate().type === "route") return;

    // Detect a "dry" zone.
    const t = now();
    if (dryStart === null || anyFreeParcelVisible()) dryStart = t;
    if (t - dryStart > b.dryMs) {
      b.cooldownUntil = t + TUNING.COOLDOWN_MS;
      console.log(`[hunt] zona (${b.x},${b.y}) asciutta: cerco altrove`);
      return;
    }

    // Next patrol point.
    const target = patrol.length ? patrol[patrolIndex++ % patrol.length] : b;
    if (me.x === target.x && me.y === target.y) await sleep(60);
    else await goTo(intent, target.x, target.y);
  }
  throw STOP;
}

/** Executes an intention according to its type. */
async function execute(intent) {
  if (intent.type === "hunt") return runHunt(intent);
  return runRoute(intent);
}

/* ================================================================== */
/* 11. MAIN LOOP                                                        */
/* ================================================================== */

async function main() {
  // Wait for the map, identity, position, and configuration (up to 5 seconds).
  const t0 = now();
  while (
    !(
      tileMap.size > 0 &&
      me.id &&
      me.x >= 0 &&
      (CFG.configured || now() - t0 > 5000)
    )
  )
    await sleep(50);
  await sleep(300); // Allow any delayed tiles to arrive.
  initWorld();

  // Periodic status log.
  setInterval(() => {
    console.log(
      `[status] ${me.name} pos=(${me.x},${me.y}) score=${me.score} in mano=${carriedParcels().length} pacchi noti=${parcels.size} agenti=${agents.size} intenzione=${current?.key ?? "-"}`,
    );
  }, 5000);

  // Deliberation -> execution loop.
  while (true) {
    const plan = deliberate();
    const intent = {
      ...plan,
      stopped: false,
      stop() {
        this.stopped = true;
      },
    };
    current = intent;

    try {
      await execute(intent);
    } catch (e) {
      if (e !== STOP && !intent.stopped)
        console.error("[intent fallita]", intent.key, e.message ?? e);
    }

    current = null;
    await sleep(20);
  }
}

main();
