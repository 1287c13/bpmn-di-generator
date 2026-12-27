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
  const [ x, y, w, h ] = rect;
  const x0 = x + eps, y0 = y + eps, x1 = x + w - eps, y1 = y + h - eps;
  if (x1 <= x0 || y1 <= y0) return false;
  const dx = q[0] - p[0], dy = q[1] - p[1];
  let t0 = 0.0, t1 = 1.0;
  for (const [ d, lo, hi, c ] of [ [ dx, x0, x1, p[0] ], [ dy, y0, y1, p[1] ] ]) {
    if (Math.abs(d) < eps) {                  // сторона отрезка — точка на оси:
      if (c <= lo || c >= hi) return false;   // проходит ли она полосу?
      continue;
    }
    let ta = (lo - c) / d;
    let tb = (hi - c) / d;
    if (ta > tb) { const tmp = ta; ta = tb; tb = tmp; }
    t0 = Math.max(t0, ta);
    t1 = Math.min(t1, tb);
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
  const wa = a.waypoints, wb = b.waypoints;
  for (const x of [ wa[0], wa[wa.length - 1] ]) {
    for (const y of [ wb[0], wb[wb.length - 1] ]) {
      if (Math.abs(x[0] - y[0]) < EPS && Math.abs(x[1] - y[1]) < EPS) {
        return false;
      }
    }
  }
  for (let i = 0; i + 1 < wa.length; i += 1) {
    for (let j = 0; j + 1 < wb.length; j += 1) {
      if (segHitsSeg(wa[i], wa[i + 1], wb[j], wb[j + 1])) return true;
    }
  }
  return false;
}

/**
 * Число сталкивающихся пар стрелок структуры (`flowsClash`).
 * Линии — коллайдеры: сжатие (шаг 5 поэлементно, шаг 8 полосами) не
 * увеличивает это число — сдвиг не растягивает стрелки сквозь чужие и не
 * сливает их в одну линию. Столкновения, унаследованные с шага 4 (ломаная
 * там выбрана по боксам), не запрет — их сжатие, где может, разводит.
 */
export function flowsClashes(flows) {
  const fls = [ ...flows ];
  let n = 0;
  for (let i = 0; i < fls.length; i += 1) {
    for (let j = i + 1; j < fls.length; j += 1) {
      if (flowsClash(fls[i], fls[j])) n += 1;
    }
  }
  return n;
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
