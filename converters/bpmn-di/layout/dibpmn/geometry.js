// Геометрия порта: прямоугольники, отрезки, расстояния.
//
// Бокс везде — кортеж-массив `[x, y, w, h]`, точка — `[x, y]` (как в исходнике:
// боксы и точки там тоже кортежи). Функции — по именам исходника.

import { EPS } from './constants.js';

/** Прямоугольники пересекаются (касание — не пересечение). */
export function rectsOverlap(a, b, eps = EPS) {
  const [ ax, ay, aw, ah ] = a;
  const [ bx, by, bw, bh ] = b;
  return ax + eps < bx + bw && bx + eps < ax + aw &&
         ay + eps < by + bh && by + eps < ay + ah;
}

/**
 * Отрезок пересекает внутренность прямоугольника (x, y, w, h).
 *
 * Отрезок любой ориентации: у ассоциаций (и у обходного маршрута потока
 * сообщений) звенья диагональные — габарит такого отрезка запрещал бы плашке
 * место во всём своём прямоугольнике, поэтому отрезок отсекается
 * прямоугольником (Лианг–Барски). Конец на границе (точка крепления на
 * стороне бокса) внутренность не задевает; у осевых отрезков результат тот
 * же, что у теста по габариту.
 */
export function segHitsRect(p, q, rect, eps = EPS) {
  const x = rect[0], y = rect[1];
  const x0 = x + eps, y0 = y + eps;
  const x1 = x + rect[2] - eps, y1 = y + rect[3] - eps;
  if (x1 <= x0 || y1 <= y0) return false;
  const px = p[0], py = p[1];
  const dx = q[0] - px, dy = q[1] - py;
  let t0 = 0.0, t1 = 1.0;
  if (Math.abs(dx) < eps) {                   // сторона отрезка — точка на оси:
    if (px <= x0 || px >= x1) return false;   // проходит ли она полосу?
  } else {
    let ta = (x0 - px) / dx;
    let tb = (x1 - px) / dx;
    if (ta > tb) { const tmp = ta; ta = tb; tb = tmp; }
    if (ta > t0) t0 = ta;
    if (tb < t1) t1 = tb;
    if (t0 >= t1) return false;
  }
  if (Math.abs(dy) < eps) {
    if (py <= y0 || py >= y1) return false;
  } else {
    let ta = (y0 - py) / dy;
    let tb = (y1 - py) / dy;
    if (ta > tb) { const tmp = ta; ta = tb; tb = tmp; }
    if (ta > t0) t0 = ta;
    if (tb < t1) t1 = tb;
    if (t0 >= t1) return false;
  }
  return true;
}

/** Пересекает ли отрезок p–q внутренность прямоугольника (развод A14). */
export function segCrossesRect(p, q, rect, eps = 1e-6) {
  const [ x, y, w, h ] = rect;
  const x0 = x + eps, y0 = y + eps, x1 = x + w - eps, y1 = y + h - eps;
  const sx0 = Math.min(p[0], q[0]), sx1 = Math.max(p[0], q[0]);
  const sy0 = Math.min(p[1], q[1]), sy1 = Math.max(p[1], q[1]);
  return sx0 < x1 && sx1 > x0 && sy0 < y1 && sy1 > y0;
}

/** Ориентация отрезка: 'h', 'v', null (точка) или 'd' (диагональ). */
export function segOrient(p, q) {
  if (Math.abs(p[1] - q[1]) < EPS) {
    return Math.abs(p[0] - q[0]) < EPS ? null : 'h';
  }
  if (Math.abs(p[0] - q[0]) < EPS) return 'v';
  return 'd';
}

/**
 * Осевые отрезки p–q и r–s пересекаются или накладываются.
 * Касание концом в конец (общая точка-порт) пересечением не считается:
 * пересечение/наложение — только по внутренним точкам отрезков.
 */
export function segHitsSeg(p, q, r, s, eps = EPS) {
  const h1 = Math.abs(p[1] - q[1]) < eps;
  const h2 = Math.abs(r[1] - s[1]) < eps;
  if (h1 && h2) {
    if (Math.abs(p[1] - r[1]) >= eps) return false;
    const a0 = Math.min(p[0], q[0]), a1 = Math.max(p[0], q[0]);
    const b0 = Math.min(r[0], s[0]), b1 = Math.max(r[0], s[0]);
    return Math.min(a1, b1) - Math.max(a0, b0) > eps;
  }
  if (!h1 && !h2) {
    if (Math.abs(p[0] - r[0]) >= eps) return false;
    const a0 = Math.min(p[1], q[1]), a1 = Math.max(p[1], q[1]);
    const b0 = Math.min(r[1], s[1]), b1 = Math.max(r[1], s[1]);
    return Math.min(a1, b1) - Math.max(a0, b0) > eps;
  }
  if (h1) {
    return Math.min(p[0], q[0]) + eps < r[0] &&
           r[0] < Math.max(p[0], q[0]) - eps &&
           Math.min(r[1], s[1]) + eps < p[1] &&
           p[1] < Math.max(r[1], s[1]) - eps;
  }
  return Math.min(r[0], s[0]) + eps < p[0] &&
         p[0] < Math.max(r[0], s[0]) - eps &&
         Math.min(p[1], q[1]) + eps < r[1] &&
         r[1] < Math.max(p[1], q[1]) - eps;
}

/**
 * Две стрелки сталкиваются: их отрезки пересекаются или накладываются.
 * Ствол — общий конец-порт (несколько веток из одного порта или в один
 * порт: первый выход шлюза вбок, остальные вниз и т.п.) — не столкновение.
 */
export function flowsClash(a, b) {
  return flowsClashWps(a.waypoints, b.waypoints);
}

export function flowsClashWps(wa, wb) {
  const na = wa.length, nb = wb.length;
  const a0 = wa[0], a1 = wa[na - 1], b0 = wb[0], b1 = wb[nb - 1];
  if ((Math.abs(a0[0] - b0[0]) < EPS && Math.abs(a0[1] - b0[1]) < EPS) ||
      (Math.abs(a0[0] - b1[0]) < EPS && Math.abs(a0[1] - b1[1]) < EPS) ||
      (Math.abs(a1[0] - b0[0]) < EPS && Math.abs(a1[1] - b0[1]) < EPS) ||
      (Math.abs(a1[0] - b1[0]) < EPS && Math.abs(a1[1] - b1[1]) < EPS)) {
    return false;
  }
  for (let i = 0; i + 1 < na; i += 1) {
    const p = wa[i], q = wa[i + 1];
    for (let j = 0; j + 1 < nb; j += 1) {
      if (segHitsSeg(p, q, wb[j], wb[j + 1])) return true;
    }
  }
  return false;
}

export function flowsClashes(flows) {
  const fls = flows instanceof Array ? flows : [ ...flows ];
  const wps = new Array(fls.length);
  for (let i = 0; i < fls.length; i += 1) wps[i] = fls[i].waypoints;
  return flowsClashesWps(wps);
}

export function flowsClashesWps(wpsList) {
  const n = wpsList.length;
  const bx0 = new Float64Array(n), by0 = new Float64Array(n);
  const bx1 = new Float64Array(n), by1 = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    const wps = wpsList[i];
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (let k = 0; k < wps.length; k += 1) {
      const p = wps[k];
      if (p[0] < x0) x0 = p[0];
      if (p[1] < y0) y0 = p[1];
      if (p[0] > x1) x1 = p[0];
      if (p[1] > y1) y1 = p[1];
    }
    bx0[i] = x0; by0[i] = y0; bx1[i] = x1; by1[i] = y1;
  }
  let count = 0;
  for (let i = 0; i < n; i += 1) {
    const ax0 = bx0[i], ay0 = by0[i], ax1 = bx1[i], ay1 = by1[i];
    for (let j = i + 1; j < n; j += 1) {
      if (ax0 > bx1[j] || bx0[j] > ax1 || ay0 > by1[j] || by0[j] > ay1) continue;
      if (flowsClashWps(wpsList[i], wpsList[j])) count += 1;
    }
  }
  return count;
}

/**
 * Число столкновений, когда часть ломаных переиспользована из базовой
 * геометрии (`flows[i] === baseFlows[i]` — объект той же ломаной): пары двух
 * неизменных потоков дают ровно то же, что в базе (`baseTotal`), поэтому
 * пересчитываются только пары с участием изменившихся. Возвращает полное
 * число столкновений (равно `flowsClashes(flows)`).
 */
export function flowsClashesReuse(flows, baseFlows, baseTotal) {
  const n = flows.length;
  let changed = null;
  for (let i = 0; i < n; i += 1) {
    if (flows[i] !== baseFlows[i]) {
      if (changed === null) changed = [];
      changed.push(i);
    }
  }
  if (changed === null) return baseTotal;
  const isCh = new Uint8Array(n);
  for (let k = 0; k < changed.length; k += 1) isCh[changed[k]] = 1;
  let baseCh = 0, newCh = 0;
  for (let k = 0; k < changed.length; k += 1) {
    const i = changed[k];
    const bwi = baseFlows[i].waypoints, cwi = flows[i].waypoints;
    for (let j = 0; j < n; j += 1) {
      if (j === i) continue;
      if (isCh[j] === 1 && j < i) continue;       // пара (j, i) уже посчитана
      if (flowsClashWps(bwi, baseFlows[j].waypoints)) baseCh += 1;
      if (flowsClashWps(cwi, flows[j].waypoints)) newCh += 1;
    }
  }
  return baseTotal - baseCh + newCh;
}



/** Расстояние между прямоугольником (x, y, w, h) и осевым отрезком p–q. */
export function rectSegDist(rect, p, q) {
  const [ x, y, w, h ] = rect;
  const x0 = x, y0 = y, x1 = x + w, y1 = y + h;
  const sx0 = Math.min(p[0], q[0]), sx1 = Math.max(p[0], q[0]);
  const sy0 = Math.min(p[1], q[1]), sy1 = Math.max(p[1], q[1]);
  const dx = Math.max(x0 - sx1, sx0 - x1, 0.0);
  const dy = Math.max(y0 - sy1, sy0 - y1, 0.0);
  return Math.sqrt(dx * dx + dy * dy);
}

/** Расстояние между прямоугольниками (0 — пересекаются или касаются). */
export function rectDist(a, b) {
  const [ ax, ay, aw, ah ] = a;
  const [ bx, by, bw, bh ] = b;
  const dx = Math.max(bx - (ax + aw), ax - (bx + bw), 0.0);
  const dy = Math.max(by - (ay + ah), ay - (by + bh), 0.0);
  return Math.sqrt(dx * dx + dy * dy);
}

/** Точка на контуре бокса: из центра по направлению (dx, dy). */
export function boxHitPoint(box, dx, dy) {
  const [ x, y, w, h ] = box;
  const cx = x + w / 2.0, cy = y + h / 2.0;
  const tx = Math.abs(dx) > EPS ? (w / 2.0) / Math.abs(dx) : Infinity;
  const ty = Math.abs(dy) > EPS ? (h / 2.0) / Math.abs(dy) : Infinity;
  const t = Math.min(tx, ty);
  return [cx + dx * t, cy + dy * t];
}

/** Пары соседних точек ломаной: `[[p0,p1],[p1,p2],…]`. */
export function segmentsOf(waypoints) {
  const out = [];
  for (let i = 0; i + 1 < waypoints.length; i += 1) {
    out.push([ waypoints[i], waypoints[i + 1] ]);
  }
  return out;
}

/** Копия точки (массив из двух чисел) — геометрия модели не должна алиасить расчёт. */
export function copyPoint(p) {
  return p ? [ p[0], p[1] ] : null;
}


/** Габариты отрезков ломаных: плоский массив `[x0, y0, x1, y1]` × n. */
export function segBoxes(segs) {
  const n = segs.length;
  const out = new Float64Array(n * 4);
  for (let i = 0; i < n; i += 1) {
    const p = segs[i][0], q = segs[i][1];
    const x0 = p[0] < q[0] ? p[0] : q[0], x1 = p[0] < q[0] ? q[0] : p[0];
    const y0 = p[1] < q[1] ? p[1] : q[1], y1 = p[1] < q[1] ? q[1] : p[1];
    const k = i * 4;
    out[k] = x0; out[k + 1] = y0; out[k + 2] = x1; out[k + 3] = y1;
  }
  return out;
}
