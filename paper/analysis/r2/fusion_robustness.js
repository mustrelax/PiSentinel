// R2 -- robustness of the server-side multi-node fusion (central_server/globalTrackManager.js)
// to node dropouts and wrong associations, with known truth.
//
// The unmodified GlobalTrackManager of the release is driven with synthetic reports from the
// two deployed node positions; time is simulated (Date.now is replaced) and the server's
// periodic maintenance (mergeConverged + pruneStale(2000 ms) every 250 ms) is reproduced.
//
// Truth: three UAVs at 150-260 m from the nodes, 8-12 m/s; UAVs 1 and 2 pass each other with a
// minimum horizontal separation of ~8 m around t = 30 s (close pass), UAV 3 is separate.
// Reports: 5 Hz per node and track (the logged rate), timestamps jittered by +-40 ms,
// noise as in fusion_mc.py S1 (bearing 1 deg az/el, range 10 %), reported sigma as on the Pi.
//
// Scenarios (60 s each):
//   base         all reports delivered
//   drop3s       node B silent for 3 s (t = 20-23 s)
//   drop10s      node B silent for 10 s (t = 20-30 s)
//   disconnect   node B disconnects at t = 20 s (server removeUnit), reconnects at t = 30 s
//                with new local track ids (restarted Pi)
//   loss30       every report independently lost with p = 0.3
//   reid         node B's tracker re-creates the track of UAV 1 with a new id at t = 25 s and
//                reports the old id as LOST (server removeContributor), as the Pi does
//   reid_nolost  as reid, but the LOST message is not delivered
//   swap         node B's tracker swaps the ids of UAVs 1 and 2 at t = 31 s (after the close
//                pass) and keeps them swapped -> persistent wrong association
//   swap1s       as swap, but the ids are swapped back after 1 s (transient)
//
// Each scenario is run with the R2 contributor consistency check on and off.
// Usage: node fusion_robustness.js <central_server dir> <out json> [n_seeds]
'use strict';
const path = require('path');
const fs = require('fs');

const SERVER = path.resolve(process.argv[2]);
const OUT = path.resolve(process.argv[3]);
const N_SEEDS = parseInt(process.argv[4] || '30', 10);

const SIM = { now: 1.7e12 };
Date.now = () => Math.round(SIM.now);
const origLog = console.log;
console.log = () => {};                       // silence GTM diagnostics
const { GlobalTrackManager } = require(path.join(SERVER, 'globalTrackManager'));

// deployed geometry (fusion_mc.py)
const NODES = {
    A: { x: 0.0, y: 0.0, z: 2.5 },
    B: { x: -235.1, y: 55.4, z: -11.1 },
};
const SIG_B_DEG = 1.0, K_RANGE = 0.10, MIN_UNC = 2.0;
const T_END = 60.0, RATE = 5.0, TICK = 0.05;

// ---------- RNG (mulberry32 + Box-Muller) ----------
function rng(seed) {
    let a = seed >>> 0;
    const u = () => {
        a |= 0; a = (a + 0x6D2B79F5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const n = () => Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u());
    return { u, n };
}

// ---------- truth ----------
function truthAt(k, t, P) {
    // centre of the shared field of view
    const C = { x: -120, y: 200, z: 60 };
    if (k === 3) {
        return { x: C.x - 60 + P.v3 * Math.cos(P.h3) * t * 0.5 + 25 * Math.sin(t / 7),
                 y: C.y + 80 + P.v3 * Math.sin(P.h3) * t * 0.5, z: C.z + 15 + 5 * Math.sin(t / 5) };
    }
    // UAVs 1 and 2 fly towards each other on parallel lines offset by P.sep, closest at t = 30 s
    const s = (k === 1 ? 1 : -1);
    const d = s * P.v12 * (t - 30);
    return { x: C.x + d * Math.cos(P.h) - s * P.sep / 2 * Math.sin(P.h),
             y: C.y + d * Math.sin(P.h) + s * P.sep / 2 * Math.cos(P.h),
             z: C.z + s * 2 + 3 * Math.sin(t / 4 + k) };
}

function observe(node, p, R) {
    const dx = p.x - node.x, dy = p.y - node.y, dz = p.z - node.z;
    const r = Math.hypot(dx, dy, dz);
    const az = (Math.atan2(dx, dy) * 180 / Math.PI + 360) % 360 + SIG_B_DEG * R.n();
    const el = Math.asin(dz / r) * 180 / Math.PI + SIG_B_DEG * R.n();
    const rm = Math.max(1, r * (1 + K_RANGE * R.n()));
    const a = az * Math.PI / 180, e = el * Math.PI / 180;
    const world = { x: node.x + rm * Math.cos(e) * Math.sin(a), y: node.y + rm * Math.cos(e) * Math.cos(a),
                    z: node.z + rm * Math.sin(e) };
    const sr = Math.max(MIN_UNC, K_RANGE * rm), sb = Math.sin(SIG_B_DEG * Math.PI / 180) * rm;
    return { world, az, el, rm, sigma: Math.hypot(sr, sb) };
}

// Pi-side local track id of `node` for truth UAV k at time t under scenario `sc`
function localId(sc, node, k, t) {
    if (node === 'A') return k;
    let id = 10 + k;
    if (sc === 'disconnect' && t >= 30) id = 100 + k;
    if ((sc === 'reid' || sc === 'reid_nolost') && k === 1 && t >= 25) id = 21;
    const swapped = (sc === 'swap' && t >= 31) || (sc === 'swap1s' && t >= 31 && t < 32);
    if (swapped && (k === 1 || k === 2)) id = 10 + (3 - k);
    return id;
}

function delivered(sc, node, t, R) {
    if (sc === 'loss30' && R.u() < 0.3) return false;
    if (node !== 'B') return true;
    if (sc === 'drop3s' && t >= 20 && t < 23) return false;
    if (sc === 'drop10s' && t >= 20 && t < 30) return false;
    if (sc === 'disconnect' && t >= 20 && t < 30) return false;
    return true;
}

// Hungarian for small matrices (brute force over permutations is enough: <= 3 truths)
function bestAssign(cost) {
    const n = cost.length, m = n ? cost[0].length : 0;
    let best = { c: Infinity, a: [] };
    const used = new Array(m).fill(false), cur = [];
    (function rec(i, c) {
        if (c >= best.c) return;
        if (i === n) { best = { c, a: cur.slice() }; return; }
        cur.push(-1); rec(i + 1, c + 1e6); cur.pop();          // leave truth i unmatched
        for (let j = 0; j < m; j++) {
            if (used[j] || !(cost[i][j] < 50)) continue;          // 50 m gate for scoring
            used[j] = true; cur.push(j); rec(i + 1, c + cost[i][j]); cur.pop(); used[j] = false;
        }
    })(0, 0);
    return best.a;
}

function runOne(sc, seed, check) {
    const R = rng(1000 * seed + 7);
    const P = { h: R.u() * 2 * Math.PI, v12: 8 + 4 * R.u(), sep: 6 + 4 * R.u(),
                h3: R.u() * 2 * Math.PI, v3: 8 + 4 * R.u() };
    const gtm = new GlobalTrackManager({ consistencyCheck: check });
    const t0 = SIM.now;
    // per (node, k) next report time with a random phase
    const next = {};
    for (const node of ['A', 'B']) for (const k of [1, 2, 3]) next[node + k] = R.u() / RATE;
    let nextMaint = 0.25, nextScore = 0.2;
    const ticks = [];
    const contam = [];
    for (let t = 0; t <= T_END + 1e-9; t += TICK) {
        if (Math.abs(t - 20) < TICK / 2 && sc === 'disconnect') { SIM.now = t0 + t * 1000; gtm.removeUnit('B'); }
        if (Math.abs(t - 25) < TICK / 2 && sc === 'reid') { SIM.now = t0 + t * 1000; gtm.removeContributor('B', 11); }
        for (const node of ['A', 'B']) {
            for (const k of [1, 2, 3]) {
                const key = node + k;
                if (t + 1e-9 < next[key]) continue;
                next[key] += 1 / RATE;
                if (!delivered(sc, node, t, R)) continue;
                const p = truthAt(k, t, P);
                const o = observe(NODES[node], p, R);
                const ts = t0 + (t + 0.04 * (2 * R.u() - 1)) * 1000;
                SIM.now = Math.max(SIM.now, ts);
                const snap = gtm.ingest({
                    deviceName: node, trackId: localId(sc, node, k, t), world: o.world,
                    uncertainty_m: o.sigma, azimuth_world: o.az, elevation: o.el, range_m: o.rm,
                    track_state: 'LOCKED', unit_position: NODES[node], ts: Math.round(ts),
                });
                if (snap) contam.push({ t, gid: snap.globalId, node, k });
            }
        }
        SIM.now = t0 + t * 1000;
        if (t + 1e-9 >= nextMaint) { gtm.mergeConverged(); gtm.pruneStale(2000); nextMaint += 0.25; }
        if (t + 1e-9 >= nextScore) {
            nextScore += 0.2;
            const snaps = gtm.snapshot().filter(s => s.fused && Number.isFinite(s.fused.x));
            const truths = [1, 2, 3].map(k => truthAt(k, t, P));
            const cost = truths.map(p => snaps.map(s => Math.hypot(s.fused.x - p.x, s.fused.y - p.y, s.fused.z - p.z)));
            const a = bestAssign(cost);
            // which truth UAVs feed each global (from the last report of each contributor)
            ticks.push({
                t,
                err: a.map((j, i) => (j >= 0 ? cost[i][j] : null)),
                gid: a.map(j => (j >= 0 ? snaps[j].globalId : null)),
                ncontrib: a.map(j => (j >= 0 ? snaps[j].contributors.length : 0)),
                n_globals: snaps.length,
            });
        }
    }
    // contamination: a global that, within the last second, received reports of >= 2 truth UAVs
    const lastByGid = new Map();
    let contamTicks = 0;
    for (const tk of ticks) {
        const recent = contam.filter(c => c.t > tk.t - 1.0 && c.t <= tk.t);
        const byG = new Map();
        for (const c of recent) {
            if (!byG.has(c.gid)) byG.set(c.gid, new Set());
            byG.get(c.gid).add(c.k);
        }
        let any = false;
        for (const s of byG.values()) if (s.size >= 2) any = true;
        tk.contaminated = any;
        if (any) contamTicks++;
    }
    return { sc, seed, check, ticks, detaches: gtm.detachCount };
}

const SCEN = ['base', 'drop3s', 'drop10s', 'disconnect', 'loss30', 'reid', 'reid_nolost', 'swap', 'swap1s'];
const results = [];
for (const sc of SCEN) {
    for (const check of [false, true]) for (let s = 0; s < N_SEEDS; s++) results.push(runOne(sc, s, check));
    origLog(sc, 'done');
}
fs.writeFileSync(OUT, JSON.stringify({ n_seeds: N_SEEDS, scenarios: SCEN, results }));
origLog('written', OUT);
