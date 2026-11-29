// A fresh two-phase Rubik's Cube solver, written from scratch for this bounty.
//
// Idea (Kociemba's two-phase method, re-derived here): split the solve into
//   phase 1: reach the subgroup H = <U, D, R2, F2, L2, B2> (all edges oriented,
//   all corners oriented, the four middle-slice edges back in the middle slice),
//   phase 2: solve inside H, where only U/D quarter turns and half turns of the
//   other faces are allowed.
// Both phases are iterative-deepening depth-first searches guided by admissible
// pruning tables built at start-up by breadth-first search over small
// coordinates. The search is budgeted purely by node count, never by the clock,
// so two runs on the same input produce byte-identical output.
//
// Coordinates (all computed from a cubie cube):
//   eo   edge orientation, 0..2047          co   corner orientation, 0..2186
//   s4   which 4 of the 12 edge slots hold the middle-slice edges, 0..494
//   s24  permutation of the 4 middle-slice edges, 0..23
//   cp6  permutation of 6 of the 8 corners (URF..DLF), 0..20159
//   ep6  permutation of 6 of the 8 UD edges (UR..DF), 0..20159
//   par  corner permutation parity, 0..1
// Phase 1 tracks (eo, co, s4); phase 2 tracks (ep6, cp6, s24, par).
// Pruning tables: eo*s4, co*s4 (phase 1); ep6*s24*par, cp6*s24*par (phase 2).
//
// Input/output contract mirrors the kit's starter: MAKEFUN_INPUT_DIR (default
// /input) holds <id>/cube.txt, answers go to MAKEFUN_OUTPUT_DIR/<id>/solution.txt.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ------------------------------------------------------------------ combinatorics

const CNK = [];
for (let n = 0; n <= 12; n++) {
  CNK.push(new Array(13).fill(0));
  CNK[n][0] = 1;
  for (let k = 1; k <= n; k++) CNK[n][k] = CNK[n - 1][k - 1] + CNK[n - 1][k];
}
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040];

// Rank of a sorted k-subset of {0..n-1} (colex order): sum C(p[i], i+1).
function combRank(pos) {
  let r = 0;
  for (let i = 0; i < pos.length; i++) r += CNK[pos[i]][i + 1];
  return r;
}

// Inverse of combRank: the k-subset of {0..n-1} with the given rank.
function combUnrank(rank, k, n) {
  const pos = new Array(k);
  let r = rank;
  let top = n - 1;
  for (let i = k; i >= 1; i--) {
    let p = i - 1;
    while (p + 1 <= top && CNK[p + 1][i] <= r) p++;
    pos[i - 1] = p;
    r -= CNK[p][i];
    top = p - 1;
  }
  return pos;
}

// Lehmer rank of a permutation of 0..k-1.
function permRank(a) {
  let r = 0;
  for (let i = 0; i < a.length; i++) {
    let c = 0;
    for (let j = i + 1; j < a.length; j++) if (a[j] < a[i]) c++;
    r += c * FACT[a.length - 1 - i];
  }
  return r;
}

// Inverse of permRank.
function permUnrank(rank, k) {
  const avail = [];
  for (let i = 0; i < k; i++) avail.push(i);
  const a = new Array(k);
  let r = rank;
  for (let i = 0; i < k; i++) {
    const f = FACT[k - 1 - i];
    const idx = (r / f) | 0;
    r -= idx * f;
    a[i] = avail[idx];
    avail.splice(idx, 1);
  }
  return a;
}

// ------------------------------------------------------------------ facelets
// Facelet indices from the kit's net: faces U,R,F,D,L,B hold indices 0-8,
// 9-17, 18-26, 27-35, 36-44, 45-53. Corner/edge slots in the order
// URF UFL ULB UBR DFR DLF DBL DRB / UR UF UL UB DR DF DL DB FR FL BL BR.

const CORNER_FL = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FL = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COL = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COL = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
const FACES = 'URFDLB';

// ------------------------------------------------------------------ moves
// The six quarter turns as cubie permutations, from the kit's move spec:
// new.cp[to] = old.cp[CP[f][to]], new.co[to] = (old.co[CP[f][to]] + CO[f][to]) % 3,
// same for edges with EP/EO. Move number m = face*3 + power (0 quarter, 1 half, 2 prime).

const MV_CP = [
  [3, 0, 1, 2, 4, 5, 6, 7],
  [4, 1, 2, 0, 7, 5, 6, 3],
  [1, 5, 2, 3, 0, 4, 6, 7],
  [0, 1, 2, 3, 5, 6, 7, 4],
  [0, 2, 6, 3, 4, 1, 5, 7],
  [0, 1, 3, 7, 4, 5, 2, 6],
];
const MV_CO = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const MV_EP = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11],
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0],
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11],
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11],
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11],
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7],
];
const MV_EO = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

// A cubie cube: cp/co (8 corners), ep/eo (12 edges).
function freshCube() {
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
}
function cloneCube(c) {
  return { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
}
function applyFace(c, f) {
  const cp = MV_CP[f], co = MV_CO[f], ep = MV_EP[f], eo = MV_EO[f];
  const ncp = new Array(8), nco = new Array(8), nep = new Array(12), neo = new Array(12);
  for (let i = 0; i < 8; i++) { ncp[i] = c.cp[cp[i]]; nco[i] = (c.co[cp[i]] + co[i]) % 3; }
  for (let i = 0; i < 12; i++) { nep[i] = c.ep[ep[i]]; neo[i] = (c.eo[ep[i]] + eo[i]) % 2; }
  c.cp = ncp; c.co = nco; c.ep = nep; c.eo = neo;
}
function applyMove(c, m) {
  const f = (m / 3) | 0;
  const n = (m % 3) + 1;
  for (let k = 0; k < n; k++) applyFace(c, f);
}

// Parse a 54-letter facelet string into a cubie cube, or null.
function fromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c = freshCube();
  const seenC = new Set();
  for (let i = 0; i < 8; i++) {
    const fl = CORNER_FL[i];
    let ori = 0;
    while (ori < 3 && s[fl[ori]] !== 'U' && s[fl[ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const key = s[fl[ori]] + s[fl[(ori + 1) % 3]] + s[fl[(ori + 2) % 3]];
    const j = CORNER_COL.indexOf(key);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j;
    c.co[i] = ori;
  }
  const seenE = new Set();
  for (let i = 0; i < 12; i++) {
    const fl = EDGE_FL[i];
    const a = s[fl[0]], b = s[fl[1]];
    let j = EDGE_COL.indexOf(a + b);
    let o = 0;
    if (j < 0) { j = EDGE_COL.indexOf(b + a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j;
    c.eo[i] = o;
  }
  return c;
}

// ------------------------------------------------------------------ coordinates

function twistOf(c) {
  let v = 0;
  for (let i = 0; i < 7; i++) v = 3 * v + c.co[i];
  return v;
}
function setTwist(c, v) {
  let parity = 0;
  for (let i = 6; i >= 0; i--) { c.co[i] = v % 3; parity += c.co[i]; v = (v / 3) | 0; }
  c.co[7] = (3 - (parity % 3)) % 3;
}
function flipOf(c) {
  let v = 0;
  for (let i = 0; i < 11; i++) v = 2 * v + c.eo[i];
  return v;
}
function setFlip(c, v) {
  let parity = 0;
  for (let i = 10; i >= 0; i--) { c.eo[i] = v % 2; parity += c.eo[i]; v = (v / 2) | 0; }
  c.eo[11] = parity % 2;
}

// Slice coordinate: comb of the 4 middle-slice edge slots (0..494) * 24 + perm of
// the 4 slice edges in slot order (0..23). Total 0..11879.
function sliceOf(c) {
  const pos = [];
  const ord = [];
  for (let i = 0; i < 12; i++) if (c.ep[i] >= 8) { pos.push(i); ord.push(c.ep[i] - 8); }
  return combRank(pos) * 24 + permRank(ord);
}
function setSlice(c, v) {
  const pos = combUnrank((v / 24) | 0, 4, 12);
  const ord = permUnrank(v % 24, 4);
  const rest = [0, 1, 2, 3, 4, 5, 6, 7];
  let r = 0;
  for (let i = 0; i < 12; i++) c.ep[i] = -1;
  for (let i = 0; i < 4; i++) c.ep[pos[i]] = 8 + ord[i];
  for (let i = 0; i < 12; i++) if (c.ep[i] === -1) c.ep[i] = rest[r++];
  for (let i = 0; i < 12; i++) c.eo[i] = 0;
}

// Corner permutation of URF..DLF: comb of their 6 slots among 8 (0..27) * 720 +
// Lehmer rank of the 6 corners in slot order (0..719). Total 0..20159.
function cp6Of(c) {
  const pos = [];
  const ord = [];
  for (let i = 0; i < 8; i++) if (c.cp[i] <= 5) { pos.push(i); ord.push(c.cp[i]); }
  return combRank(pos) * 720 + permRank(ord);
}
function setCp6(c, v) {
  const pos = combUnrank((v / 720) | 0, 6, 8);
  const ord = permUnrank(v % 720, 6);
  const rest = [6, 7];
  let r = 0;
  for (let i = 0; i < 8; i++) c.cp[i] = -1;
  for (let i = 0; i < 6; i++) c.cp[pos[i]] = ord[i];
  for (let i = 0; i < 8; i++) if (c.cp[i] === -1) c.cp[i] = rest[r++];
  for (let i = 0; i < 8; i++) c.co[i] = 0;
}

// Edge permutation of UR..DF (valid while the cube is in H, i.e. the six edges
// sit in the eight UD slots): comb of their 6 slots among the 8 UD slots
// (0..27) * 720 + Lehmer rank of the 6 edges in slot order. Total 0..20159.
function ep6Of(c) {
  const pos = [];
  const ord = [];
  for (let i = 0; i < 8; i++) if (c.ep[i] <= 5) { pos.push(i); ord.push(c.ep[i]); }
  return combRank(pos) * 720 + permRank(ord);
}
function setEp6(c, v) {
  const pos = combUnrank((v / 720) | 0, 6, 8);
  const ord = permUnrank(v % 720, 6);
  const rest = [6, 7];
  let r = 0;
  for (let i = 0; i < 8; i++) c.ep[i] = -1;
  for (let i = 0; i < 6; i++) c.ep[pos[i]] = ord[i];
  for (let i = 0; i < 8; i++) if (c.ep[i] === -1) c.ep[i] = rest[r++];
  for (let i = 8; i < 12; i++) c.ep[i] = i;
  for (let i = 0; i < 12; i++) c.eo[i] = 0;
}

function parityOf(c) {
  let s = 0;
  for (let i = 7; i >= 1; i--) for (let j = i - 1; j >= 0; j--) if (c.cp[j] > c.cp[i]) s++;
  return s % 2;
}

// ------------------------------------------------------------------ tables

const N_TWIST = 2187, N_FLIP = 2048, N_SLICE4 = 495, N_SLICE24 = 24;
const N_CP6 = 20160, N_EP6 = 20160;

// Phase-2 moves: U, U2, U', R2, F2, D, D2, D', L2, B2.
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const IN_MOVES2 = new Uint8Array(18);
for (const m of MOVES2) IN_MOVES2[m] = 1;

// Moves allowed after a move of face `last` (6 = none): never the same face
// twice running, and opposite faces only in the order U D, R L, F B.
function allowedAfter(last, moves) {
  const out = [];
  for (const m of moves) {
    const f = (m / 3) | 0;
    if (last !== 6 && (f === last || (last >= 3 && f === last - 3))) continue;
    out.push(m);
  }
  return out;
}
const ALL18 = Array.from({ length: 18 }, (_, i) => i);
const NEXT1 = [];
const NEXT2 = [];
for (let last = 0; last < 7; last++) {
  NEXT1.push(allowedAfter(last, ALL18));
  NEXT2.push(allowedAfter(last, MOVES2));
}

let T_EO, T_CO, T_S4, T_S24, T_CP6, T_EP6, P_EO, P_CO, P_EP, P_CP;

// Move table for one coordinate: tab[i*18+m] = coordinate after move m.
function buildMoveTable(size, setFn, getFn, moves) {
  const tab = new Int32Array(size * 18);
  const c = freshCube();
  for (let i = 0; i < size; i++) {
    for (const m of moves) {
      setFn(c, i);
      applyMove(c, m);
      tab[i * 18 + m] = getFn(c);
    }
  }
  return tab;
}

// Breadth-first pruning table: tab[state] = distance to `start` using `moves`.
// `next(state, m)` gives the successor state.
function buildPrune(size, moves, next, start) {
  const tab = new Int8Array(size).fill(-1);
  tab[start] = 0;
  let frontier = [start];
  let depth = 0;
  while (frontier.length > 0) {
    depth++;
    const nxt = [];
    for (let s = 0; s < frontier.length; s++) {
      const st = frontier[s];
      for (let k = 0; k < moves.length; k++) {
        const t = next(st, moves[k]);
        if (tab[t] < 0) { tab[t] = depth; nxt.push(t); }
      }
    }
    frontier = nxt;
  }
  return tab;
}

function buildTables() {
  if (T_EO) return;
  T_EO = buildMoveTable(N_FLIP, setFlip, flipOf, ALL18);
  T_CO = buildMoveTable(N_TWIST, setTwist, twistOf, ALL18);
  // s4: slice-4 coordinate. Its transition needs only the slice slots, so use
  // a slice representative (perm 0) and read off the new combination.
  T_S4 = new Int32Array(N_SLICE4 * 18);
  {
    const c = freshCube();
    for (let s = 0; s < N_SLICE4; s++) {
      for (const m of ALL18) {
        setSlice(c, s * 24);
        applyMove(c, m);
        T_S4[s * 18 + m] = (sliceOf(c) / 24) | 0;
      }
    }
  }
  // s24: slice permutation. In phase 2 the slice edges stay in the slice slots,
  // so use the in-slice representative (comb 494) and read off the new perm.
  const S4_SOLVED = 494; // comb rank of slots {8,9,10,11}
  T_S24 = new Int32Array(N_SLICE24 * 18);
  {
    const c = freshCube();
    for (let p = 0; p < N_SLICE24; p++) {
      for (const m of MOVES2) {
        setSlice(c, S4_SOLVED * 24 + p);
        applyMove(c, m);
        T_S24[p * 18 + m] = sliceOf(c) % 24;
      }
    }
  }
  T_CP6 = buildMoveTable(N_CP6, setCp6, cp6Of, MOVES2);
  T_EP6 = buildMoveTable(N_EP6, setEp6, ep6Of, MOVES2);

  // Phase-1 goal is (orientation 0, slice edges in the slice slots): the
  // slice-4 coordinate of slots {8,9,10,11} is 494, so BFS starts there.
  const S4_IN_SLICE = 494;
  P_EO = buildPrune(N_FLIP * N_SLICE4, ALL18, (i, m) => {
    const eo = (i / N_SLICE4) | 0;
    const s4 = i % N_SLICE4;
    return T_EO[eo * 18 + m] * N_SLICE4 + T_S4[s4 * 18 + m];
  }, S4_IN_SLICE);
  P_CO = buildPrune(N_TWIST * N_SLICE4, ALL18, (i, m) => {
    const co = (i / N_SLICE4) | 0;
    const s4 = i % N_SLICE4;
    return T_CO[co * 18 + m] * N_SLICE4 + T_S4[s4 * 18 + m];
  }, S4_IN_SLICE);
  P_EP = buildPrune(N_EP6 * N_SLICE24 * 2, MOVES2, (i, m) => {
    const par = i % 2;
    const s24 = ((i / 2) | 0) % N_SLICE24;
    const ep = ((i / 2 / N_SLICE24) | 0);
    return (T_EP6[ep * 18 + m] * N_SLICE24 + T_S24[s24 * 18 + m]) * 2 + (par ^ (m % 3 === 1 ? 0 : 1));
  }, 0);
  P_CP = buildPrune(N_CP6 * N_SLICE24 * 2, MOVES2, (i, m) => {
    const par = i % 2;
    const s24 = ((i / 2) | 0) % N_SLICE24;
    const cp = ((i / 2 / N_SLICE24) | 0);
    return (T_CP6[cp * 18 + m] * N_SLICE24 + T_S24[s24 * 18 + m]) * 2 + (par ^ (m % 3 === 1 ? 0 : 1));
  }, 0);
}

// ------------------------------------------------------------------ search

function solveCube(start, budget) {
  const eo0 = flipOf(start);
  const co0 = twistOf(start);
  const s40 = (sliceOf(start) / 24) | 0;
  const path = new Int8Array(32);
  let best = null;
  let bestLen = 23; // we accept solutions of at most 22 moves
  let nodes = 0;
  let stop = false;

  // Phase 2: depth-first search inside H from (ep, cp, s24, par), absolute
  // depth `depth`, at most `maxDepth`. Returns true when solved.
  function dfs2(depth, maxDepth, ep, cp, s24, par, last) {
    if (stop) return false;
    nodes++;
    if (nodes > budget) { stop = true; return false; }
    if (ep === 0 && cp === 0 && s24 === 0 && par === 0) return true;
    const rem = maxDepth - depth;
    if (rem === 0) return false;
    const h = Math.max(P_EP[(ep * 24 + s24) * 2 + par], P_CP[(cp * 24 + s24) * 2 + par]);
    if (h > rem) return false;
    const moves = NEXT2[last];
    const bEp = ep * 18, bCp = cp * 18, bS = s24 * 18;
    for (let k = 0; k < moves.length; k++) {
      const m = moves[k];
      path[depth] = m;
      const par2 = par ^ (m % 3 === 1 ? 0 : 1);
      if (dfs2(depth + 1, maxDepth, T_EP6[bEp + m], T_CP6[bCp + m], T_S24[bS + m], par2, (m / 3) | 0)) return true;
      if (stop) return false;
    }
    return false;
  }

  // Recompute the cube after the phase-1 prefix path[0..d1-1] and run phase 2
  // for increasing phase-2 depths while the total stays under the best so far.
  function tryPhase2(d1) {
    const c = cloneCube(start);
    for (let i = 0; i < d1; i++) applyMove(c, path[i]);
    const ep = ep6Of(c);
    const cp = cp6Of(c);
    const s24 = sliceOf(c) % 24;
    const par = parityOf(c);
    const last = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
    const d2min = Math.max(P_EP[(ep * 24 + s24) * 2 + par], P_CP[(cp * 24 + s24) * 2 + par]);
    for (let d2 = d2min; d1 + d2 < bestLen && !stop; d2++) {
      if (dfs2(d1, d1 + d2, ep, cp, s24, par, last)) {
        best = Array.from(path.subarray(0, d1 + d2));
        bestLen = d1 + d2;
        return;
      }
    }
  }

  // Phase 1: depth-first search to depth d1, pruning with the phase-1 tables.
  function dfs1(depth, d1, eo, co, s4, last) {
    if (stop) return;
    nodes++;
    if (nodes > budget) { stop = true; return; }
    if (depth === d1) {
      if (eo === 0 && co === 0 && s4 === 494 && (d1 === 0 || !IN_MOVES2[path[d1 - 1]])) tryPhase2(d1);
      return;
    }
    const rem = d1 - depth;
    const h = Math.max(P_EO[eo * 495 + s4], P_CO[co * 495 + s4]);
    if (h > rem) return;
    const moves = NEXT1[last];
    const bEo = eo * 18, bCo = co * 18, bS = s4 * 18;
    for (let k = 0; k < moves.length; k++) {
      const m = moves[k];
      path[depth] = m;
      dfs1(depth + 1, d1, T_EO[bEo + m], T_CO[bCo + m], T_S4[bS + m], (m / 3) | 0);
      if (stop) return;
    }
  }

  for (let d1 = 0; d1 < bestLen && !stop; d1++) dfs1(0, d1, eo0, co0, s40, 6);
  return { moves: best, nodes };
}

// ------------------------------------------------------------------ whole-cube rotations
// Trying the two-phase search under several orientations of the same cube is
// worth a lot: the subgroup H is tied to the U/D axis, so a different axis is
// a genuinely different search, and each orientation is another chance at a
// short solution, all sharing the same pruning tables. A rotation is a signed
// permutation of (x, y, z); it sends facelet (position, face) to
// (rot(position), rotFace(face)) and relabels its colour letter by rotFace.
// A move on the rotated cube's face g is a move on the original cube's face
// invFace[g] (rotations preserve clockwise-ness), with the power unchanged.

// 3D cubie position of facelet index j, from the net reading convention.
function coordOf(j) {
  const face = (j / 9) | 0, k = j % 9, r = (k / 3) | 0, c = k % 3;
  switch (face) {
    case 0: return [c - 1, 1, r - 1];
    case 1: return [1, 1 - r, 1 - c];
    case 2: return [c - 1, 1 - r, 1];
    case 3: return [c - 1, -1, 1 - r];
    case 4: return [-1, 1 - r, c - 1];
    default: return [1 - c, 1 - r, -1];
  }
}
const NORMALS = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
const FACELET_KEY = new Map();
for (let j = 0; j < 54; j++) FACELET_KEY.set(coordOf(j).join(',') + ',' + ((j / 9) | 0), j);

// All 24 rotations: images a, b of the x, y axes (perpendicular unit vectors),
// image of z is a x b so the determinant is +1.
const ALL_ROTATIONS = [];
{
  const AXES = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
  for (const a of AXES) {
    for (const b of AXES) {
      if (a[0] * b[0] + a[1] * b[1] + a[2] * b[2] !== 0) continue;
      const c = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
      ALL_ROTATIONS.push((p) => [
        a[0] * p[0] + b[0] * p[1] + c[0] * p[2],
        a[1] * p[0] + b[1] * p[1] + c[1] * p[2],
        a[2] * p[0] + b[2] * p[1] + c[2] * p[2],
      ]);
    }
  }
}

// Build a rotation's facelet permutation, face permutation and inverse face map.
function makeRotation(rot) {
  const rhoFace = new Array(6);
  for (let f = 0; f < 6; f++) {
    const n = rot(NORMALS[f]);
    rhoFace[f] = NORMALS.findIndex((m) => m[0] === n[0] && m[1] === n[1] && m[2] === n[2]);
  }
  const rhoPos = new Array(54);
  for (let j = 0; j < 54; j++) {
    const n = rot(coordOf(j));
    rhoPos[j] = FACELET_KEY.get(n.join(',') + ',' + rhoFace[(j / 9) | 0]);
  }
  const invFace = new Array(6);
  for (let f = 0; f < 6; f++) invFace[rhoFace[f]] = f;
  return { rhoPos, rhoFace, invFace };
}

// The rotation sending U to face newU and F to face newF (faces as indices).
function pickOrientation(newU, newF) {
  for (const rot of ALL_ROTATIONS) {
    const R = makeRotation(rot);
    if (R.rhoFace[0] === newU && R.rhoFace[2] === newF) return R;
  }
  throw new Error('no rotation');
}

// The facelet string of the cube rotated by R.
function rotateString(s, R) {
  const out = new Array(54);
  for (let j = 0; j < 54; j++) out[R.rhoPos[j]] = FACES[R.rhoFace[FACES.indexOf(s[j])]];
  return out.join('');
}

// Orientations to try, as (newU, newF) face pairs: three axes, several spins
// about each axis. The first three are the plain axes (identity, R/L axis,
// F/B axis); the rest spin the cube about its new U axis.
const ORIENTATION_PAIRS = [
  [0, 2], [4, 2], [2, 3],
  [0, 1], [4, 0], [2, 0],
  [0, 5], [4, 5], [2, 4],
  [0, 4], [4, 3], [2, 1],
];
const ORIENTATIONS = ORIENTATION_PAIRS.map(([u, f]) => pickOrientation(u, f));

// How many of the orientations above to use, and the node budget each gets.
// The total node budget per cube is ORIENTATION_COUNT * NODES_PER_ORIENTATION.
const ORIENTATION_COUNT = 3;
const NODES_PER_ORIENTATION = 3333333;

// ------------------------------------------------------------------ driver

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

buildTables();
for (const id of readdirSync(I).sort()) {
  const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  let bestMoves = null;
  let bestLen = Infinity;
  for (let o = 0; o < ORIENTATION_COUNT; o++) {
    const R = ORIENTATIONS[o];
    const cube = fromFacelets(o === 0 ? facelets : rotateString(facelets, R));
    if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
    const { moves } = solveCube(cube, NODES_PER_ORIENTATION);
    if (moves !== null && moves.length < bestLen) {
      bestMoves = o === 0 ? moves : moves.map((m) => R.invFace[(m / 3) | 0] * 3 + (m % 3));
      bestLen = moves.length;
    }
  }
  // Fallback: if no orientation found anything (not expected), retry the
  // unrotated cube with a much larger budget so the instance is answered.
  if (bestMoves === null) {
    const cube = fromFacelets(facelets);
    let budget = NODES_PER_ORIENTATION * 8;
    for (let attempt = 0; bestMoves === null && attempt < 3; attempt++) {
      bestMoves = solveCube(cube, budget).moves;
      budget *= 4;
    }
    if (bestMoves === null) throw new Error(`no solution found for ${id}`);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), bestMoves.map((m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3]).join(' ') + '\n');
}
