// Шаг 6 порта: потоки сообщений и ассоциации — `stub_l`, `stub_r`,
// `_v_clear`, `_h_clear`, `route_ports`, `_level_clear`, `_h_segments`,
// `_corridor_conflict`, `_v_overlap`, `_nudge_verticals`, `_overlap_len`,
// `_detour_search`, `route_detour`, `message_route`, `route_message_flows`,
// `nested_boxes`, `association_lines`, `association_route`.

import {
  BAND, CONFLICT_SHIFT, CONFLICT_TRIES, DETOUR_OVERLAP, DETOUR_TURN, EPS,
  PORT, SUBPROCESS_HEADER, SUBPROCESS_PAD, VERT_SHIFT,
} from './constants.js';
import { contentBbox } from './frame.js';
import { boxHitPoint } from './geometry.js';

/** Ось левого створа элемента: `x + PORT`. */
export function stubL(box) {
  return box[0] + PORT;
}

/** Ось правого створа элемента: `x + w − PORT`. */
export function stubR(box) {
  return box[0] + box[2] - PORT;
}

/**
 * Вертикальный отрезок `x, y0..y1` не пересекает внутренности боксов;
 * `fb` — плоский список боксов-препятствий `[x0, y0, x1, y1]` (без своих
 * концов и проходимых рамок — отбор делает `messageRoute` один раз).
 */
function vClearFlat(x, y0, y1, fb) {
  const lo = y0 < y1 ? y0 : y1, hi = y0 < y1 ? y1 : y0;
  for (let k = 0; k < fb.length; k += 4) {
    if (fb[k] + EPS < x && x < fb[k + 2] - EPS &&
        lo < fb[k + 3] - EPS && hi > fb[k + 1] + EPS) return false;
  }
  return true;
}

/** Горизонтальный отрезок `y, x0..x1` не пересекает внутренности боксов (`fb`). */
function hClearFlat(x0, x1, y, fb) {
  const lo = x0 < x1 ? x0 : x1, hi = x0 < x1 ? x1 : x0;
  for (let k = 0; k < fb.length; k += 4) {
    if (fb[k + 1] + EPS < y && y < fb[k + 3] - EPS &&
        lo < fb[k + 2] - EPS && hi > fb[k] + EPS) return false;
  }
  return true;
}

/**
 * Порты линии сообщения/ассоциации: `[xs, y_s, xt, y_t, режим]`.
 * Створ выбирается по положению цели (сравнение центров по вертикали):
 * цель ниже ('down'), выше ('up') или на уровне ('level').
 */
export function routePorts(srcId, tgtId, boxes) {
  const src = boxes.get(srcId), tgt = boxes.get(tgtId);
  const [ sx, sy, sw, sh ] = src;
  const [ tx, ty, tw, th ] = tgt;
  const dy = (ty + th / 2.0) - (sy + sh / 2.0);
  if (dy > EPS) {                                // цель ниже
    return [ stubL(src), sy + sh, stubL(tgt), ty, 'down' ];
  }
  if (dy < -EPS) {                               // цель выше
    return [ stubR(src), sy, stubR(tgt), ty + th, 'up' ];
  }
  return [ stubL(src), sy + sh, stubR(tgt), ty + th, 'level' ];
}

/** Уровень коридора `Y` чист: вертикали и горизонталь свободны (`fb`). */
function levelClearFlat(xs, ys0, xt, yt, Y, fb) {
  return vClearFlat(xs, ys0, Y, fb) &&
         hClearFlat(xs, xt, Y, fb) &&
         vClearFlat(xt, Y, yt, fb);
}

/** Горизонтальные (коридорные) отрезки ломаной. */
function hSegments(wps, eps = EPS) {
  const out = [];
  for (let i = 0; i + 1 < wps.length; i += 1) {
    const a = wps[i], b = wps[i + 1];
    if (Math.abs(a[1] - b[1]) <= eps && Math.abs(a[0] - b[0]) > eps) out.push([ a, b ]);
  }
  return out;
}

/** Горизонтальные отрезки набора линий — предрасчёт на вызов маршрута. */
function hSegmentsAll(others, eps = EPS) {
  const out = new Array(others.length);
  for (let i = 0; i < others.length; i += 1) out[i] = hSegments(others[i], eps);
  return out;
}

/** Коридор новой линии накладывается на коридор уже проложенной. */
function corridorConflict(wps, othersH, eps = EPS) {
  const mine = hSegments(wps, eps);
  for (let o = 0; o < othersH.length; o += 1) {
    const ow = othersH[o];
    for (const a of mine) {
      for (const b of ow) {
        if (Math.abs(a[0][1] - b[0][1]) > eps) continue;
        const lo = Math.max(Math.min(a[0][0], a[1][0]), Math.min(b[0][0], b[1][0]));
        const hi = Math.min(Math.max(a[0][0], a[1][0]), Math.max(b[0][0], b[1][0]));
        if (hi - lo > eps) return true;
      }
    }
  }
  return false;
}

/**
 * Вертикальные отрезки набора линий — `[x, ylo, yhi]`, предрасчёт на вызов:
 * вертикаль `x, y0..y1` перекрывается с вертикалью уже проложенной линии.
 */
function verticalSegs(others, eps = EPS) {
  const out = [];
  for (const ow of others) {
    for (let i = 0; i + 1 < ow.length; i += 1) {
      const a = ow[i], b = ow[i + 1];
      if (Math.abs(a[0] - b[0]) > eps || Math.abs(a[1] - b[1]) <= eps) continue;
      out.push([ a[0], Math.min(a[1], b[1]), Math.max(a[1], b[1]) ]);
    }
  }
  return out;
}

/** Вертикаль `x, y0..y1` перекрывается с вертикалью уже проложенной линии. */
function vOverlap(x, y0, y1, vsegs, eps = EPS) {
  const lo = y0 < y1 ? y0 : y1, hi = y0 < y1 ? y1 : y0;
  for (let k = 0; k < vsegs.length; k += 1) {
    const s = vsegs[k];
    if (Math.abs(s[0] - x) > eps) continue;
    if (Math.min(hi, s[2]) - Math.max(lo, s[1]) > eps) return true;
  }
  return false;
}

/**
 * Развод вертикалей: вертикаль новой линии, наложившаяся на вертикаль уже
 * проложенной (`vsegs`), сдвигается на `VERT_SHIFT` в сторону от чужой.
 */
function nudgeVerticals(wps, vsegs, eps = EPS) {
  if (!vsegs.length) return wps;
  const xs = wps[0][0], ys0 = wps[0][1];
  const Y = wps[1][1];
  const xt = wps[wps.length - 1][0], yt = wps[wps.length - 1][1];
  const dx = xt > xs ? VERT_SHIFT : -VERT_SHIFT;
  let x0 = xs, x1 = xt;
  if (vOverlap(xs, ys0, Y, vsegs, eps)) x0 = xs + dx;
  if (vOverlap(xt, Y, yt, vsegs, eps)) x1 = xt - dx;
  if (x0 === xs && x1 === xt) return wps;
  return [ [ x0, ys0 ], [ x0, Y ], [ x1, Y ], [ x1, yt ] ];
}

/** Число элементов массива, меньших значения (аналог `bisect_left`). */
function bisectLeft(values, value) {
  let lo = 0, hi = values.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (values[mid] < value) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** Число элементов массива, не больших значения (аналог `bisect_right`). */
function bisectRight(values, value) {
  let lo = 0, hi = values.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (value < values[mid]) hi = mid;
    else lo = mid + 1;
  }
  return lo;
}

/** Длина осевого отрезка `p–q` внутри подписей — мягких препятствий. */
function labelLen(p, q, labels) {
  let tot = 0.0;
  const vertical = Math.abs(p[0] - q[0]) < EPS;
  const a0 = p[1] <= q[1] ? p[1] : q[1], a1 = p[1] <= q[1] ? q[1] : p[1];
  const b0 = p[0] <= q[0] ? p[0] : q[0], b1 = p[0] <= q[0] ? q[0] : p[0];
  for (let k = 0; k < labels.length; k += 1) {
    const r = labels[k];
    let lo, hi;
    if (vertical) {
      if (!(r[0] + EPS < p[0] && p[0] < r[0] + r[2] - EPS)) continue;
      lo = Math.max(a0, r[1]); hi = Math.min(a1, r[1] + r[3]);
    } else {
      if (!(r[1] + EPS < p[1] && p[1] < r[1] + r[3] - EPS)) continue;
      lo = Math.max(b0, r[0]); hi = Math.min(b1, r[0] + r[2]);
    }
    if (hi > lo) tot += hi - lo;
  }
  return tot;
}

/**
 * Положения створа вдоль стороны элемента — сетка x в диапазоне `[lo, hi]`.
 * Створ — не точка: в обходе линия выходит из любого места стороны выхода
 * и входит в любое место стороны входа; кандидаты — края диапазона, оси
 * полос схемы (`gridX`) и стороны чужих боксов ± `BAND`.
 */
function portXs(obs, gridX, lo, hi, base) {
  if (hi < lo) { const t = lo; lo = hi; hi = t; }
  const out = new Set();
  for (const v of gridX) out.add(v);
  out.add(lo);
  out.add(hi);
  if (base !== undefined && base !== null) out.add(base);
  for (const b of obs.values()) {
    out.add(b[0] - BAND);
    out.add(b[0] + b[2] + BAND);
  }
  return [ ...out ].filter(v => v >= lo - EPS && v <= hi + EPS)
    .sort((a, b) => a - b);
}

/**
 * Поиск обходного пути по сетке Ханана (Дейкстра по `(узел, направление)`).
 * `obs` — `Map(id → бокс)`; линия держит зазор `BAND` до чужих боксов
 * (блокируются боксы, раздвинутые на `BAND`); `opts.solid` — прямоугольники
 * без зазора (свои концы линии и рамка «чёрного ящика»); `opts.labels` —
 * подписи: не препятствия, а штраф за пересечение; `opts.gridX/gridY` —
 * линии полос схемы; `opts.startXs/goalXs` — допустимые x створа (сдвиг от
 * `xs0`/`xt` стоит `|dx|`). Возвращает waypoints или `null`.
 */
function detourSearch(obs, xs0, ys0, xt, yt, first, last, avoid, opts = {}) {
  const labels = opts.labels || [];
  const gridX = opts.gridX || [];
  const gridY = opts.gridY || [];
  const solid = opts.solid || [];
  const startXs = (opts.startXs && opts.startXs.length) ? opts.startXs : [ xs0 ];
  const goalXs = (opts.goalXs && opts.goalXs.length) ? opts.goalXs : [ xt ];
  const xset = new Set([ xs0, xt ]);
  const yset = new Set([ ys0, yt ]);
  for (const v of startXs) xset.add(v);
  for (const v of goalXs) xset.add(v);
  for (const v of gridX) xset.add(v);
  for (const v of gridY) yset.add(v);
  for (const b of obs.values()) {
    xset.add(b[0] - BAND);
    xset.add(b[0] + b[2] + BAND);
    yset.add(b[1] - BAND);
    yset.add(b[1] + b[3] + BAND);
  }
  const xs = [ ...xset ].sort((a, b) => a - b);
  const ys = [ ...yset ].sort((a, b) => a - b);
  const nx = xs.length, ny = ys.length;
  const ncell = nx * ny;
  const okp = new Uint8Array(ncell).fill(1);
  const hlen = nx > 1 ? nx - 1 : 0;
  const hok = new Uint8Array(ny * hlen).fill(1);
  const vok = new Uint8Array(ncell).fill(1);

  const blocks = [];
  for (const b of obs.values()) {
    blocks.push([ b[0] - BAND, b[1] - BAND, b[2] + 2 * BAND, b[3] + 2 * BAND ]);
  }
  for (const b of solid) blocks.push(b);
  for (const b of blocks) {
    const bx = b[0], by = b[1], bw = b[2], bh = b[3];
    const i0 = bisectRight(xs, bx + EPS);
    const i1 = bisectLeft(xs, bx + bw - EPS);
    const j0 = bisectRight(ys, by + EPS);
    const j1 = bisectLeft(ys, by + bh - EPS);
    for (let i = i0; i < i1; i += 1) {
      const row = i * ny;
      for (let j = j0; j < j1; j += 1) okp[row + j] = 0;
    }
    const ii0 = Math.max(0, i0 - 1);
    const ii1 = Math.min(nx - 2, i1 - 1);
    for (let j = j0; j < j1; j += 1) {
      const row = j * hlen;
      for (let i = ii0; i <= ii1; i += 1) hok[row + i] = 0;
    }
    const jj0 = Math.max(0, j0 - 1);
    const jj1 = Math.min(ny - 2, j1 - 1);
    for (let i = i0; i < i1; i += 1) {
      const row = i * ny;
      for (let j = jj0; j <= jj1; j += 1) vok[row + j] = 0;
    }
  }

  const sy = bisectLeft(ys, ys0);
  const gy = bisectLeft(ys, yt);
  const goalI = new Set();
  for (const x of goalXs) goalI.add(bisectLeft(xs, x));
  const goalIds = new Set();
  for (const gi of goalI) goalIds.add((gi * ny + gy) * 5 + last + 1);
  const ahead = (xv, yv) => {
    const k = bisectLeft(goalXs, xv);
    let dist = Infinity;
    if (k - 1 >= 0) dist = Math.abs(goalXs[k - 1] - xv);
    if (k < goalXs.length) {
      const d = Math.abs(goalXs[k] - xv);
      if (d < dist) dist = d;
    }
    return (dist === Infinity ? 0.0 : dist) + Math.abs(yv - yt);
  };

  // плоские списки сегментов уже проложенных линий — вход штрафа наложения
  const avVX = [], avVY0 = [], avVY1 = [];
  const avHY = [], avHX0 = [], avHX1 = [];
  if (avoid) {
    for (const wps of avoid) {
      for (let k = 0; k + 1 < wps.length; k += 1) {
        const a = wps[k], b = wps[k + 1];
        const dx = Math.abs(a[0] - b[0]), dy = Math.abs(a[1] - b[1]);
        if (dx < EPS && dy >= EPS) {
          avVX.push(a[0]);
          avVY0.push(a[1] < b[1] ? a[1] : b[1]);
          avVY1.push(a[1] < b[1] ? b[1] : a[1]);
        } else if (dy < EPS && dx >= EPS) {
          avHY.push(a[1]);
          avHX0.push(a[0] < b[0] ? a[0] : b[0]);
          avHX1.push(a[0] < b[0] ? b[0] : a[0]);
        }
      }
    }
  }
  const overlapV = (x, ylo, yhi) => {
    let tot = 0.0;
    for (let k = 0; k < avVX.length; k += 1) {
      if (Math.abs(avVX[k] - x) >= EPS) continue;
      const lo = ylo > avVY0[k] ? ylo : avVY0[k];
      const hi = yhi < avVY1[k] ? yhi : avVY1[k];
      if (hi > lo) tot += hi - lo;
    }
    return tot;
  };
  const overlapH = (y, xlo, xhi) => {
    let tot = 0.0;
    for (let k = 0; k < avHY.length; k += 1) {
      if (Math.abs(avHY[k] - y) >= EPS) continue;
      const lo = xlo > avHX0[k] ? xlo : avHX0[k];
      const hi = xhi < avHX1[k] ? xhi : avHX1[k];
      if (hi > lo) tot += hi - lo;
    }
    return tot;
  };

  // состояние (i, j, d): d + 1 — слот 0..4 (d = -1 до первого шага)
  const NS = ncell * 5;
  const best = new Float64Array(NS).fill(Infinity);
  const prev = new Int32Array(NS).fill(-1);
  const hF = [], hC = [], hI = [], hJ = [], hD = [];
  const swap = (a, b) => {
    let t = hF[a]; hF[a] = hF[b]; hF[b] = t;
    t = hC[a]; hC[a] = hC[b]; hC[b] = t;
    t = hI[a]; hI[a] = hI[b]; hI[b] = t;
    t = hJ[a]; hJ[a] = hJ[b]; hJ[b] = t;
    t = hD[a]; hD[a] = hD[b]; hD[b] = t;
  };
  // компаратор (f, cost, i, j, d) — лексикографически, как у кортежей heapq;
  // встроен в push/pop, чтобы не звать функцию на каждом сравнении
  const push = (f, c, i, j, d) => {
    hF.push(f); hC.push(c); hI.push(i); hJ.push(j); hD.push(d);
    let k = hF.length - 1;
    while (k > 0) {
      const p = (k - 1) >> 1;
      let lt;
      if (hF[k] !== hF[p]) lt = hF[k] < hF[p];
      else if (hC[k] !== hC[p]) lt = hC[k] < hC[p];
      else if (hI[k] !== hI[p]) lt = hI[k] < hI[p];
      else if (hJ[k] !== hJ[p]) lt = hJ[k] < hJ[p];
      else lt = hD[k] < hD[p];
      if (!lt) break;
      swap(k, p);
      k = p;
    }
  };
  const top = { i: 0, j: 0, c: 0, d: 0 };
  const pop = () => {
    top.c = hC[0]; top.i = hI[0]; top.j = hJ[0]; top.d = hD[0];
    const lastIdx = hF.length - 1;
    if (lastIdx > 0) {
      hF[0] = hF[lastIdx]; hC[0] = hC[lastIdx];
      hI[0] = hI[lastIdx]; hJ[0] = hJ[lastIdx]; hD[0] = hD[lastIdx];
    }
    hF.pop(); hC.pop(); hI.pop(); hJ.pop(); hD.pop();
    const n = hF.length;
    let k = 0;
    for (;;) {
      const l = k * 2 + 1, r = l + 1;
      let bi = k;
      if (l < n) {
        let lt;
        if (hF[l] !== hF[bi]) lt = hF[l] < hF[bi];
        else if (hC[l] !== hC[bi]) lt = hC[l] < hC[bi];
        else if (hI[l] !== hI[bi]) lt = hI[l] < hI[bi];
        else if (hJ[l] !== hJ[bi]) lt = hJ[l] < hJ[bi];
        else lt = hD[l] < hD[bi];
        if (lt) bi = l;
      }
      if (r < n) {
        let lt;
        if (hF[r] !== hF[bi]) lt = hF[r] < hF[bi];
        else if (hC[r] !== hC[bi]) lt = hC[r] < hC[bi];
        else if (hI[r] !== hI[bi]) lt = hI[r] < hI[bi];
        else if (hJ[r] !== hJ[bi]) lt = hJ[r] < hJ[bi];
        else lt = hD[r] < hD[bi];
        if (lt) bi = r;
      }
      if (bi === k) break;
      swap(k, bi);
      k = bi;
    }
  };

  const idOf = (i, j, d) => (i * ny + j) * 5 + d + 1;
  for (const x of startXs) {
    const i = bisectLeft(xs, x);
    if (okp[i * ny + sy] === 0) continue;
    const c0 = Math.abs(x - xs0);            // сдвиг створа источника
    const sid = idOf(i, sy, -1);
    if (best[sid] <= c0 + EPS) continue;
    best[sid] = c0;
    push(c0 + ahead(xs[i], ys[sy]), c0, i, sy, -1);
  }
  let goal = -1;
  while (hF.length) {
    pop();
    const cost = top.c, i = top.i, j = top.j, d = top.d;
    const id = idOf(i, j, d);
    if (cost > best[id] + EPS) continue;
    if (goalIds.has(id)) {
      goal = id;
      break;
    }
    const nd0 = d === -1 ? first : 0;
    const nd1 = d === -1 ? first : 3;
    for (let nd = nd0; nd <= nd1; nd += 1) {
      let ni = i, nj = j;
      if (nd === 0) {
        ni = i + 1;
        if (ni >= nx || okp[ni * ny + j] === 0 || hok[j * hlen + i] === 0) continue;
      } else if (nd === 1) {
        ni = i - 1;
        if (ni < 0 || okp[ni * ny + j] === 0 || hok[j * hlen + ni] === 0) continue;
      } else if (nd === 2) {
        nj = j + 1;
        if (nj >= ny || okp[i * ny + nj] === 0 || vok[i * ny + j] === 0) continue;
      } else {
        nj = j - 1;
        if (nj < 0 || okp[i * ny + nj] === 0 || vok[i * ny + nj] === 0) continue;
      }
      let add = Math.abs(xs[ni] - xs[i]) + Math.abs(ys[nj] - ys[j]);
      if (d !== -1 && nd !== d) add += DETOUR_TURN;
      if (nj === j) {
        if (avHY.length) {
          const xa = xs[i], xb = xs[ni];
          add += DETOUR_OVERLAP * overlapH(ys[j], xa < xb ? xa : xb, xa < xb ? xb : xa);
        }
      } else if (avVX.length) {
        const ya = ys[j], yb = ys[nj];
        add += DETOUR_OVERLAP * overlapV(xs[i], ya < yb ? ya : yb, ya < yb ? yb : ya);
      }
      if (labels.length) {
        add += DETOUR_OVERLAP * labelLen(
          [ xs[i], ys[j] ], [ xs[ni], ys[nj] ], labels);
      }
      if (nd === last && nj === gy && goalI.has(ni)) {
        add += Math.abs(xs[ni] - xt);        // сдвиг створа цели
      }
      const ncost = cost + add;
      const nid = idOf(ni, nj, nd);
      const known = best[nid];
      if (known === Infinity || ncost < known - EPS) {
        best[nid] = ncost;
        prev[nid] = id;
        push(ncost + ahead(xs[ni], ys[nj]), ncost, ni, nj, nd);
      }
    }
  }
  if (goal === -1) return null;

  const path = [];
  let at = goal;
  while (at !== -1) {
    const cell = Math.floor(at / 5);
    const i = Math.floor(cell / ny), j = cell % ny;
    path.push([ xs[i], ys[j] ]);
    at = prev[at];
  }
  path.reverse();

  const out = [ path[0] ];
  for (let k = 1; k < path.length; k += 1) {
    const p = path[k];
    const lastPt = out[out.length - 1];
    if (Math.abs(p[0] - lastPt[0]) > EPS || Math.abs(p[1] - lastPt[1]) > EPS) out.push(p);
  }
  const res = [ out[0] ];
  for (let k = 1; k < out.length - 1; k += 1) {
    const a = res[res.length - 1], b = out[k], c = out[k + 1];
    if ((Math.abs(a[0] - b[0]) < EPS && Math.abs(b[0] - c[0]) < EPS) ||
        (Math.abs(a[1] - b[1]) < EPS && Math.abs(b[1] - c[1]) < EPS)) continue;
    res.push(b);
  }
  res.push(out[out.length - 1]);
  return res.length >= 2 ? res : null;
}


/**
 * Обходной маршрут «створ → … → створ» — перебор по сетке Ханана.
 * Створ скользит по стороне элемента (`portXs`), подписи — мягкий коллидер,
 * линии полос схемы (`gridX`/`gridY`) — свободные оси сетки. Сначала поиск в
 * окне «габарит створов ± 2·BAND», не нашлось — полный перебор.
 * Возвращает waypoints `[порт источника, …, порт цели]` или `null`.
 */
export function routeDetour(srcId, tgtId, boxes, through = [], avoid = [],
                            labels = [], gridX = [], gridY = []) {
  const [ xs0, ys0, xt, yt, mode ] = routePorts(srcId, tgtId, boxes);
  const skip = new Set(through);
  const obsAll = new Map();
  for (const [ k, v ] of boxes) {
    if (skip.has(k) || k === srcId || k === tgtId) continue;
    obsAll.set(k, v);
  }
  const solid = [ boxes.get(srcId), boxes.get(tgtId) ];
  const first = (mode === 'down' || mode === 'level') ? 2 : 3;
  const last = mode === 'down' ? 2 : 3;
  const sbox = boxes.get(srcId), tbox = boxes.get(tgtId);
  const startXs = portXs(obsAll, gridX, stubL(sbox), stubR(sbox), xs0);
  const goalXs = portXs(obsAll, gridX, stubL(tbox), stubR(tbox), xt);
  const pad = 2 * BAND;
  const near = new Map();
  for (const [ k, b ] of obsAll) {
    if (b[0] < Math.max(xs0, xt) + pad && b[0] + b[2] > Math.min(xs0, xt) - pad &&
        b[1] < Math.max(ys0, yt) + pad &&
        b[1] + b[3] > Math.min(ys0, yt) - pad) {
      near.set(k, b);
    }
  }
  const opts = { labels, gridX, gridY, startXs, goalXs, solid };
  const res = detourSearch(near, xs0, ys0, xt, yt, first, last, avoid, opts);
  if (res !== null || near.size === obsAll.size) return res;
  return detourSearch(obsAll, xs0, ys0, xt, yt, first, last, avoid, opts);
}

/**
 * Падение на «чёрный ящик»: из створа элемента на край рамки ящика.
 * Прямая вертикаль в створе элемента (`down` — вниз/вверх по потоку), а
 * пересекает она чужие элементы — обход по сетке Ханана: створ элемента
 * скользит по его стороне, конец линии — любая точка края рамки ящика (не
 * ближе `PORT` к углу), рамка — препятствие без зазора, подписи — мягкий
 * коллидер. Возвращает waypoints от элемента к ящику или `null`.
 */
function dropRoute(elemId, boxId, boxes, down, options = {}) {
  const avoid = options.avoid || [];
  const labels = options.labels || [];
  const gridX = options.gridX || [];
  const gridY = options.gridY || [];
  const [ ex, ey, ew, eh ] = boxes.get(elemId);
  const [ bx, by, bw, bh ] = boxes.get(boxId);
  const below = (by + bh / 2.0) > (ey + eh / 2.0);    // ящик ниже элемента
  const x0 = down ? stubL(boxes.get(elemId)) : stubR(boxes.get(elemId));
  const ys0 = below ? ey + eh : ey;                   // край элемента к ящику
  const yt = below ? by : by + bh;                    // край ящика к элементу
  const first = below ? 2 : 3;
  const last = first;
  const obs = new Map();
  for (const [ k, v ] of boxes) {
    if (k === elemId || k === boxId) continue;
    obs.set(k, v);
  }
  const startXs = portXs(obs, gridX, stubL(boxes.get(elemId)),
    stubR(boxes.get(elemId)), x0);
  const goalXs = portXs(obs, gridX, bx + PORT, bx + bw - PORT, x0);
  return detourSearch(obs, x0, ys0, x0, yt, first, last, avoid, {
    labels, gridX, gridY, startXs, goalXs,
    solid: [ boxes.get(elemId), boxes.get(boxId) ],
  });
}

/**
 * Трасса message flow (и ассоциации «элемент ↔ элемент»): порты + коридор.
 *
 * `boxes` — `Map(id → бокс)`; `avoid` — трассы уже проложенных линий;
 * `drop` — множество id «чёрных ящиков» (у конца нет створа); `through` — id
 * рамок, которые линия проходит (вложенные структуры); `labels` — подписи
 * (мягкий коллидер обхода); `gridX`/`gridY` — линии полос схемы.
 */
export function messageRoute(srcId, tgtId, boxes, options = {}) {
  const avoid = options.avoid || [];
  const drop = options.drop || new Set();
  const through = options.through || [];
  const labels = options.labels || [];
  const gridX = options.gridX || [];
  const gridY = options.gridY || [];

  if (drop.has(srcId) !== drop.has(tgtId)) {     // элемент ↔ чёрный ящик
    const boxId = drop.has(srcId) ? srcId : tgtId;
    const elemId = boxId === srcId ? tgtId : srcId;
    const [ sx, sy, sw, sh ] = boxes.get(srcId);
    const [ tx, ty, tw, th ] = boxes.get(tgtId);
    const down = (ty + th / 2.0) - (sy + sh / 2.0) > EPS;
    const wps = dropRoute(elemId, boxId, boxes, down,
      { avoid, labels, gridX, gridY });
    if (wps !== null) return srcId === elemId ? wps : wps.slice().reverse();
    const [ ex, ey, ew, eh ] = boxes.get(elemId);   // обхода нет — прямая
    const [ bx, by, bw, bh ] = boxes.get(boxId);
    const x = down ? stubL(boxes.get(elemId)) : stubR(boxes.get(elemId));
    const boxBelow = (by + bh / 2.0) > (ey + eh / 2.0);
    const pElem = boxBelow ? [ x, ey + eh ] : [ x, ey ];   // край элемента к ящику
    const pBox = boxBelow ? [ x, by ] : [ x, by + bh ];    // край ящика к элементу
    return srcId === elemId ? [ pElem, pBox ] : [ pBox, pElem ];
  }

  const [ xs, ys0, xt, yt, mode ] = routePorts(srcId, tgtId, boxes);
  const skip = new Set([ srcId, tgtId, ...through ]);
  if (Math.abs(xs - xt) < EPS) return [ [ xt, ys0 ], [ xt, yt ] ];

  // боксы-препятствия (без своих концов и проходимых рамок) — плоскими
  // четвёрками [x0, y0, x1, y1]: отбор по skip один раз на маршрут
  const fb = [];
  for (const [ bid, box ] of boxes) {
    if (skip.has(bid)) continue;
    fb.push(box[0], box[1], box[0] + box[2], box[1] + box[3]);
  }

  const cands = new Set();
  if (mode === 'down') {                          // цель ниже: падение сверху вниз
    cands.add(ys0 + BAND);
    cands.add(yt - BAND);
  } else if (mode === 'up') {                     // цель выше
    cands.add(ys0 - BAND);
    cands.add(yt + BAND);
  } else {                                        // цель на уровне: полоса под обоими
    cands.add(Math.max(ys0, yt) + BAND);
  }
  for (let k = 0; k < fb.length; k += 4) {
    const bx = fb[k], by = fb[k + 1], bx1 = fb[k + 2], by1 = fb[k + 3];
    if (bx < xt && xt < bx1) {
      if (mode === 'down' && by1 <= yt + EPS) cands.add(by1 + BAND);
      else if (mode === 'up' && by >= yt - EPS) cands.add(by - BAND);
      else if (mode === 'level' && by >= yt - EPS) cands.add(by - BAND);
    }
  }

  // предрасчёт сегментов уже проложенных линий — один раз на маршрут
  const avoidH = avoid.length ? hSegmentsAll(avoid, EPS) : [];
  const avoidV = avoid.length ? verticalSegs(avoid, EPS) : [];

  const ys = [ ...cands ].sort((a, b) => (mode === 'up' ? b - a : a - b));
  for (const Y of ys) {
    if (mode === 'down') {
      if (Y < ys0 + BAND - EPS || Y > yt + EPS) continue;
    } else if (mode === 'up') {
      if (Y > ys0 - BAND + EPS || Y < yt - EPS) continue;
    } else if (Y < Math.max(ys0, yt) + BAND - EPS) {
      continue;
    }
    if (!levelClearFlat(xs, ys0, xt, yt, Y, fb)) continue;
    const wps = [ [ xs, ys0 ], [ xs, Y ], [ xt, Y ], [ xt, yt ] ];
    if (!corridorConflict(wps, avoidH)) {
      return nudgeVerticals(wps, avoidV);
    }
    const step = mode === 'up' ? -CONFLICT_SHIFT : CONFLICT_SHIFT;
    for (let k = 1; k <= CONFLICT_TRIES; k += 1) {
      const Y2 = Y + step * k;
      if (mode === 'down' && Y2 > yt + EPS) break;
      if (mode === 'up' && Y2 < yt - EPS) break;
      if (!levelClearFlat(xs, ys0, xt, yt, Y2, fb)) continue;
      const wps2 = [ [ xs, ys0 ], [ xs, Y2 ], [ xt, Y2 ], [ xt, yt ] ];
      if (!corridorConflict(wps2, avoidH)) return nudgeVerticals(wps2, avoidV);
    }
    return nudgeVerticals(wps, avoidV);
  }
  const detour = routeDetour(srcId, tgtId, boxes, through, avoid, labels,
    gridX, gridY);
  if (detour !== null) return detour;             // обход препятствий (перебор)
  return [ [ xs, ys0 ], [ xt, yt ] ];
}

/** Все потоки сообщений диаграммы по порядку объявления, с разводом наложений. */
export function routeMessageFlows(diagram, boxes) {
  const out = [];
  const routed = [];
  for (const fid of diagram.messageOrder) {
    const mf = diagram.message_flows.get(fid);
    const src = mf.source, tgt = mf.target;
    if (!boxes.has(src) || !boxes.has(tgt)) continue;
    const wps = messageRoute(src, tgt, boxes, { avoid: routed });
    routed.push(wps);
    out.push({
      id: fid, waypoints: wps, name: mf.name || '', source: src, target: tgt,
    });
  }
  return out;
}

/**
 * Боксы элементов, вложенных в подпроцессы структуры, в её координатах.
 * Возвращает `Map(id → [бокс, Set(рамки)])`: рамки — подпроцессы-контейнеры
 * вложенного элемента (их рамка для линии к нему проходима). Рекурсивно.
 */
const __nestedCache = new WeakMap();

export function nestedBoxes(items, boxes) {
  let groups = __nestedCache.get(items);
  if (groups === undefined) {
    groups = [];
    for (const it of items) {
      const child = it.layout;
      if (!child) continue;
      const [ cx0, cy0 ] = contentBbox(child.geom);
      const ox = SUBPROCESS_PAD - cx0, oy = SUBPROCESS_HEADER - cy0;
      const entries = [];
      for (const [ nid, nb ] of child.geom.boxes) {
        entries.push([ nid, nb[0] + ox, nb[1] + oy, nb[2], nb[3], new Set([ it.id ]) ]);
      }
      for (const [ nid, pair ] of nestedBoxes(child.items, child.geom.boxes)) {
        const [ nb, fr ] = pair;
        const frames = new Set(fr);
        frames.add(it.id);
        entries.push([ nid, nb[0] + ox, nb[1] + oy, nb[2], nb[3], frames ]);
      }
      groups.push([ it.id, entries ]);
    }
    __nestedCache.set(items, groups);
  }
  const out = new Map();
  for (let g = 0; g < groups.length; g += 1) {
    const hostId = groups[g][0];
    const b = boxes.get(hostId);
    if (!b) continue;
    const entries = groups[g][1];
    for (let k = 0; k < entries.length; k += 1) {
      const e = entries[k];
      out.set(e[0], [ [ b[0] + e[1], b[1] + e[2], e[3], e[4] ], e[5] ]);
    }
  }
  return out;
}

/**
 * Подписи вложенных структур в координатах родителя:
 * `[[id, [x, y, w, h]]]`. Подписи элементов и линий внутри подпроцессов
 * рождаются в их собственной раскладке (рекурсивный `layoutStructure`, своя
 * `geom.labels`) и в геометрию родителя не входят: для линий родителя,
 * входящих в подпроцесс (`through`), они — невидимые препятствия. Функция
 * отдаёт их в координатах структуры — тем же сдвигом, что и `nestedBoxes`
 * (`SUBPROCESS_PAD` слева, `SUBPROCESS_HEADER` сверху, как в DI).
 * Рекурсивно — для вложенных подпроцессов.
 */
const __nestedLabelCache = new WeakMap();

export function nestedLabels(items, boxes) {
  let groups = __nestedLabelCache.get(items);
  if (groups === undefined) {
    groups = [];
    for (const it of items) {
      const child = it.layout;
      if (!child) continue;
      const [ cx0, cy0 ] = contentBbox(child.geom);
      const ox = SUBPROCESS_PAD - cx0, oy = SUBPROCESS_HEADER - cy0;
      const entries = [];
      for (const lab of child.geom.labels) {
        const r = lab.rect;
        entries.push([ String(lab.id), r[0] + ox, r[1] + oy, r[2], r[3] ]);
      }
      for (const [ lid, r ] of nestedLabels(child.items, child.geom.boxes)) {
        entries.push([ lid, r[0] + ox, r[1] + oy, r[2], r[3] ]);
      }
      groups.push([ it.id, entries ]);
    }
    __nestedLabelCache.set(items, groups);
  }
  const out = [];
  for (let g = 0; g < groups.length; g += 1) {
    const b = boxes.get(groups[g][0]);
    if (!b) continue;
    const entries = groups[g][1];
    for (let k = 0; k < entries.length; k += 1) {
      const e = entries[k];
      out.push([ e[0], [ b[0] + e[1], b[1] + e[2], e[3], e[4] ] ]);
    }
  }
  return out;
}

/**
 * Линии ассоциаций по порядку объявления: `[{ id, waypoints, ... }]`.
 *
 * `places` — `Map(id элемента → [{ art, x, y }, …])`. Ассоциация
 * «элемент ↔ артефакт» — прямая от контура элемента к контуру артефакта;
 * «элемент ↔ элемент» — трасса как у потока сообщений; конец внутри
 * подпроцесса (`nested`) — та же трасса, но рамка контейнера проходима.
 * `labels` — подписи вложенных структур (`nestedLabels`): мягкий коллидер
 * обхода линии к вложенному элементу.
 */
export function associationLines(diagram, boxes, places, options = {}) {
  const avoid = options.avoid || [];
  const nested = options.nested || new Map();
  const labels = options.labels || [];
  const out = [];
  const routed = avoid.slice();
  let view = null;

  for (const aid of diagram.associationOrder) {
    const a = diagram.associations.get(aid);
    const src = a.source, tgt = a.target;
    let elem = null, art = null;

    if (boxes.has(src) && diagram.artifacts.has(tgt)) {
      elem = src; art = tgt;
    } else if (boxes.has(tgt) && diagram.artifacts.has(src)) {
      elem = tgt; art = src;
    } else if (boxes.has(src) && boxes.has(tgt) &&
               !nested.has(src) && !nested.has(tgt)) {
      // элемент ↔ элемент: геометрия как у потока сообщений
      const wps = messageRoute(src, tgt, boxes, { avoid: routed });
      routed.push(wps);
      out.push({
        id: aid, waypoints: wps, p0: wps[0], p1: wps[wps.length - 1],
        name: a.name || '', source: src, target: tgt,
      });
      continue;
    } else if ((boxes.has(src) && nested.has(tgt)) ||
               (boxes.has(tgt) && nested.has(src)) ||
               (nested.has(src) && nested.has(tgt))) {
      // конец — элемент внутри подпроцесса: рамка контейнера проходима;
      // подписи вложенных структур — мягкий коллидер обхода
      if (view === null) {
        view = new Map(boxes);
        for (const [ nid, pair ] of nested) view.set(nid, pair[0]);
      }
      const frames = new Set();
      for (const end of [ src, tgt ]) {
        if (nested.has(end)) {
          for (const f of nested.get(end)[1]) frames.add(f);
        }
      }
      const labs = labels.filter(([ lid ]) => lid !== src && lid !== tgt)
        .map(([ , r ]) => r);
      const wps = messageRoute(src, tgt, view, {
        avoid: routed, through: [ ...frames ], labels: labs,
      });
      routed.push(wps);
      out.push({
        id: aid, waypoints: wps, p0: wps[0], p1: wps[wps.length - 1],
        name: a.name || '', source: src, target: tgt,
      });
      continue;
    } else {
      continue;
    }

    let rect = null;
    for (const pl of places.get(elem) || []) {
      if (pl.art.id === art) {
        rect = [ pl.x, pl.y, pl.art.w, pl.art.h ];
        break;
      }
    }
    if (rect === null) continue;
    const [ p0, p1 ] = associationRoute(boxes.get(elem), rect);
    out.push({
      id: aid, p0, p1, waypoints: [ p0, p1 ],
      name: a.name || '', element: elem, artifact: art,
    });
  }
  return out;
}

/** Ассоциация — прямая: от контура элемента к контуру артефакта. */
export function associationRoute(elemBox, artRect) {
  const [ ex, ey, ew, eh ] = elemBox;
  const [ ax, ay, aw, ah ] = artRect;
  const ecx = ex + ew / 2.0, ecy = ey + eh / 2.0;
  const acx = ax + aw / 2.0, acy = ay + ah / 2.0;
  const p0 = boxHitPoint(elemBox, acx - ecx, acy - ecy);
  const p1 = boxHitPoint(artRect, ecx - acx, ecy - acy);
  return [ p0, p1 ];
}
