// Шаг 5 порта: сжатие раскладки — `grid_flow_type`, `grid_waypoints`,
// `derive_grid`, `valid_grid`, `build_state`, `_recalc`, `try_step`,
// `_elem_at`, `_analyze`, `h_pass`, `v_pass`, `compress`.

import {
  EPS, MIN_SIZE, SPACE, VISUAL_INDENT,
} from './constants.js';
import {
  flowsClashesWps, rectsOverlap, segHitsRect, segOrient,
} from './geometry.js';
import { attachBox, boundarySlots, offsets } from './grid.js';
import { requiredCell } from './ring.js';
import { handle, zWaypoints } from './step04Flows.js';

/** Тип стрелки — заморожен с шага 4: сжатие геометрию стрелки не меняет. */
export function gridFlowType(fd, pos) {
  const t = fd.type;
  if (fd.from_boundary) return t;                 // ветка пограничного события
  const [ cs, rs ] = pos.get(fd.src);
  const [ ct, rt ] = pos.get(fd.tgt);
  if (fd.turn && rs === rt) {
    return cs < ct ? 'rl' : 'tt';                 // вертикальное звено не нужно
  }
  return t;
}

/**
 * Ломаная стрелки типа `t` (формулы A8–A9); нулевые отрезки убираются.
 * Z-тип (A15, ...+'z') — своя ломаная (`zWaypoints`).
 */
export function gridWaypoints(fd, t, boxes, ys, pos) {
  if (t.endsWith('z')) return zWaypoints(fd, t, boxes);
  const src = boxes.get(fd.src), tgt = boxes.get(fd.tgt);
  const first = handle(src, t[0]);
  const last = handle(tgt, t[1]);
  let wps;
  if (t === 'bl' || t === 'tl' || t === 'br') {
    wps = [ first, [ first[0], last[1] ], last ];
  } else if (t === 'rb' || t === 'rt') {
    wps = [ first, [ last[0], first[1] ], last ];
  } else if (t === 'bb') {
    const lower = Math.max(pos.get(fd.src)[1], pos.get(fd.tgt)[1]);
    const yb = ys[lower + 1];                     // низ нижней из строк
    wps = [ first, [ first[0], yb ], [ last[0], yb ], last ];
  } else {                                        // rl, tt
    wps = [ first, last ];
  }
  const out = [ wps[0] ];
  for (let k = 1; k < wps.length; k += 1) {
    const p = wps[k];
    const prev = out[out.length - 1];
    if (Math.abs(p[0] - prev[0]) < EPS && Math.abs(p[1] - prev[1]) < EPS) {
      continue;                                   // нулевой отрезок
    }
    out.push(p);
  }
  return out;
}

/** Боксы элементов и ломаные стрелок по текущей сетке (чистая функция). */
export function deriveGrid(state) {
  const xs = offsets(state.widths);
  const ys = offsets(state.heights);
  const boxes = new Map();
  const att = state.attached || new Map();
  for (const it of state.items) {
    if (att.has(it.id)) continue;                 // пограничное — ниже, от хозяина
    const [ ci, ri ] = state.pos.get(it.id);
    const cx = (xs[ci] + xs[ci + 1]) / 2.0;
    const cy = (ys[ri] + ys[ri + 1]) / 2.0;
    boxes.set(it.id, [ cx - it.w / 2.0, cy - it.h / 2.0, it.w, it.h ]);
  }
  const slots = att.size ? boundarySlots(state.items) : null;
  for (const it of state.items) {                 // пограничное — у хозяина
    if (att.has(it.id)) {
      const [ slot, count ] = slots.get(it.id);
      boxes.set(it.id, attachBox(boxes.get(att.get(it.id)), it.w, it.h,
        slot, count));
    }
  }
  const flows = [];
  for (const fd of state.flow_defs) {
    const t = gridFlowType(fd, state.pos);
    const wps = gridWaypoints(fd, t, boxes, ys, state.pos);
    flows.push({
      id: fd.id, kind: 'sequence', waypoints: wps,
      label: [
        wps[0][0] + VISUAL_INDENT / 2.0,
        wps[0][1] + VISUAL_INDENT / 2.0,
      ],
      name: fd.name, type: t,
    });
  }
  return [ boxes, flows ];
}

/**
 * Схема корректна: отрезки только осевые (без диагоналей), боксы элементов не
 * пересекаются, ни один отрезок не пересекает внутренность бокса элемента;
 * у ломаной с изгибом (3 точки и больше) каждый отрезок не короче SPACE —
 * колено не схлопывается (то же требование, что у `validGeo` шага 8: иначе
 * геометрия шага 5 не пройдёт его проверку и полосное сжатие не пойдёт).
 */
export function validGrid(state, boxes, flows) {
  const wpsList = new Array(flows.length);
  for (let i = 0; i < flows.length; i += 1) wpsList[i] = flows[i].waypoints;
  return validGridWps(state, boxes, wpsList);
}

export function validGridWps(state, boxes, wpsList) {
  for (let f = 0; f < wpsList.length; f += 1) {
    const wps = wpsList[f];
    for (let i = 0; i + 1 < wps.length; i += 1) {
      const o = segOrient(wps[i], wps[i + 1]);
      if (o === null || o === 'd') return false;  // нулевой/диагональный отрезок
      if (wps.length > 2 &&
          Math.abs(wps[i][0] - wps[i + 1][0]) +
          Math.abs(wps[i][1] - wps[i + 1][1]) < SPACE - EPS) {
        return false;                               // колено короче SPACE
      }
    }
  }
  const bIds = [], bR = [], bX0 = [], bY0 = [], bX1 = [], bY1 = [];
  for (const [ id, b ] of boxes) {
    bIds.push(id); bR.push(b);
    bX0.push(b[0]); bY0.push(b[1]);
    bX1.push(b[0] + b[2]); bY1.push(b[1] + b[3]);
  }
  const nb = bIds.length;
  const att = state.attached || new Map();
  for (let i = 0; i < nb; i += 1) {
    for (let j = i + 1; j < nb; j += 1) {
      if (bX0[i] + EPS < bX1[j] && bX0[j] + EPS < bX1[i] &&
          bY0[i] + EPS < bY1[j] && bY0[j] + EPS < bY1[i]) {
        if (att.get(bIds[i]) === bIds[j] || att.get(bIds[j]) === bIds[i]) continue;
        return false;
      }
    }
  }
  for (let f = 0; f < wpsList.length; f += 1) {
    const wps = wpsList[f];
    for (let i = 0; i + 1 < wps.length; i += 1) {
      const p = wps[i], q = wps[i + 1];
      const sxlo = p[0] < q[0] ? p[0] : q[0];
      const sxhi = p[0] < q[0] ? q[0] : p[0];
      const sylo = p[1] < q[1] ? p[1] : q[1];
      const syhi = p[1] < q[1] ? q[1] : p[1];
      for (let b = 0; b < nb; b += 1) {
        if (sxlo < bX1[b] - EPS && sxhi > bX0[b] + EPS &&
            sylo < bY1[b] - EPS && syhi > bY0[b] + EPS &&
            segHitsRect(p, q, bR[b])) return false;
      }
    }
  }
  return true;
}

/** Боксы и ломаные стрелок по сетке — без объектов-потоков (проверки шага 5). */
function deriveGridWps(state) {
  const xs = offsets(state.widths);
  const ys = offsets(state.heights);
  const boxes = new Map();
  const att = state.attached || new Map();
  for (const it of state.items) {
    if (att.has(it.id)) continue;
    const [ ci, ri ] = state.pos.get(it.id);
    const cx = (xs[ci] + xs[ci + 1]) / 2.0;
    const cy = (ys[ri] + ys[ri + 1]) / 2.0;
    boxes.set(it.id, [ cx - it.w / 2.0, cy - it.h / 2.0, it.w, it.h ]);
  }
  const slots = att.size ? boundarySlots(state.items) : null;
  for (const it of state.items) {
    if (att.has(it.id)) {
      const [ slot, count ] = slots.get(it.id);
      boxes.set(it.id, attachBox(boxes.get(att.get(it.id)), it.w, it.h,
        slot, count));
    }
  }
  const wpsList = new Array(state.flow_defs.length);
  for (let f = 0; f < state.flow_defs.length; f += 1) {
    const fd = state.flow_defs[f];
    const t = gridFlowType(fd, state.pos);
    wpsList[f] = gridWaypoints(fd, t, boxes, ys, state.pos);
  }
  return [ boxes, wpsList ];
}


/**
 * Начальное состояние сжатия: слоты шага 3, размеры сетки, стрелки.
 * В `flow_defs` — замороженный тип стрелки шага 4 и входы лестницы A6.
 */
export function buildState(grid, items, diagram, flows, widths, heights) {
  const pos = new Map();
  for (const it of items) pos.set(it.id, grid.slot(it.step, it.branch, it.role));
  const attached = new Map();
  for (const it of items) {
    if (it.attached) attached.set(it.id, it.attached);
  }
  for (const [ eid, host ] of attached) {          // пограничное — в ячейке хозяина
    pos.set(eid, pos.get(host));
  }
  const req = new Map();
  for (const it of items) {
    req.set(it.id, it.attached ? [ 0.0, 0.0 ] : requiredCell(it));
  }
  // дорожка (роль) элемента: верхняя строка её диапазона — выше сдвиг запрещён
  const roleTop = new Map();
  for (const it of items) roleTop.set(it.id, grid.rowIndex.get(it.role + ',1'));

  const flowDefs = [];
  for (const [ fid, fl ] of flows) {               // порядок объявления
    const f = diagram.flows.get(fid);
    const src = f.source, tgt = f.target;
    const outsS = diagram.nodes.get(src).outgoing || [];
    const outsT = diagram.nodes.get(tgt).outgoing || [];
    const type = fl.type;
    flowDefs.push({
      id: fid, type, src, tgt,
      name: fl.name || '',
      gw_src: String(src).includes('Gateway'),
      gw_tgt: String(tgt).includes('Gateway'),
      first_src: outsS.length ? outsS[0] : null,
      first_tgt: outsT.length ? outsT[0] : null,
      from_boundary: attached.has(src),
      turn: type === 'bl' || type === 'tl' || type === 'rb' || type === 'rt' ||
            type === 'br' || type.endsWith('z'),
    });
  }
  return {
    items, req, flow_defs: flowDefs,
    widths: widths.slice(), heights: heights.slice(), pos,
    role_top: roleTop, attached,
  };
}

/** Пересчёт размеров затронутых полос (столбцов или строк) по составу. */
function recalc(sizes, pos, req, axis, changed) {
  const out = sizes.slice();
  const idx = axis === 'h' ? 0 : 1;
  const c0 = changed[0], c1 = changed[1];
  for (let k = 0; k < changed.length; k += 1) out[changed[k]] = MIN_SIZE;
  for (const [ iid, cell ] of pos) {
    const c = cell[idx];
    if (c === c0 || c === c1) {
      const need = req.get(iid)[idx];
      if (need > out[c]) out[c] = need;
    }
  }
  return out;
}

/**
 * Пробный сдвиг элемента на одну колонку левее ('h') / строку выше ('v').
 * По вертикали элемент не выходит из своей дорожки (роли).
 * Сдвиг не увеличивает число столкновений стрелок (линии — коллайдеры:
 * пересечение/наложение отрезков чужих стрелок; стволы не в счёт).
 * Возвращает новое состояние, если схема после сдвига корректна, иначе null.
 */
export function tryStep(state, eid, axis) {
  const [ ci, ri ] = state.pos.get(eid);
  let newPos, changed;
  if (axis === 'h') {
    if (ci === 0) return null;
    newPos = [ ci - 1, ri ];
    changed = [ ci - 1, ci ];
  } else {
    if (ri === 0 || ri - 1 < state.role_top.get(eid)) return null;
    newPos = [ ci, ri - 1 ];
    changed = [ ri - 1, ri ];
  }
  const pos = new Map(state.pos);
  pos.set(eid, newPos);
  for (const [ a, host ] of state.attached || []) {
    if (host === eid) pos.set(a, newPos);         // пограничное едет с хозяином
  }
  const nxt = { ...state, pos };
  if (axis === 'h') {
    nxt.widths = recalc(state.widths, pos, state.req, 'h', changed);
  } else {
    nxt.heights = recalc(state.heights, pos, state.req, 'v', changed);
  }
  const [ boxes, wpsList ] = deriveGridWps(nxt);
  if (!validGridWps(nxt, boxes, wpsList)) return null;
  let base = state.clash;
  if (base === undefined) {                       // столкновения текущего состояния
    base = flowsClashesWps(deriveGridWps(state)[1]);
  }
  const clash = flowsClashesWps(wpsList);
  if (clash > base) return null;                  // сдвиг добавил пересечений линий
  nxt.clash = clash;
  return nxt;
}

/** Элемент ячейки (пограничные не считаются — они на границе хозяина). */
function elemAt(state, ci, ri) {
  const att = state.attached || new Map();
  for (const [ iid, cell ] of state.pos) {
    if (cell[0] === ci && cell[1] === ri && !att.has(iid)) return iid;
  }
  return null;
}

/**
 * Анализ элемента в ячейке (ci, ri): пробные сдвиги до первой неудачи.
 * В журнал пишутся только сдвиги (steps > 0): по ним же видно, дал ли проход
 * хоть один сдвиг (условие остановки `compress`).
 */
function analyze(state, eid, ci, ri, axis, log) {
  let trial = state;
  let steps = 0;
  for (;;) {
    const nxt = tryStep(trial, eid, axis);
    if (nxt === null) break;
    trial = nxt;
    steps += 1;
  }
  if (steps && log) {
    log.push({ el: eid, axis, cell: [ ci, ri ], to: trial.pos.get(eid), steps });
  }
  return [ trial, steps ];
}

/**
 * Горизонтальный проход: строки сверху вниз, ячейки слева направо.
 * Скан в строке идёт по широким столбцам (мелкие коридоры `g` не выделяются)
 * от первого элемента строки до последнего.
 */
function hPass(state, log) {
  let moved = 0;
  for (let ri = 0; ri < state.heights.length; ri += 1) {
    const cols = [];
    for (const cell of state.pos.values()) {
      if (cell[1] === ri) cols.push(cell[0]);
    }
    if (!cols.length) continue;                   // пустая строка — скан пропускает
    const lo = Math.min(...cols), hi = Math.max(...cols);
    for (let ci = lo; ci <= hi; ci += 1) {
      if (state.widths[ci] <= MIN_SIZE) continue; // мелкий столбец не выделяем
      const eid = elemAt(state, ci, ri);
      if (eid === null) continue;
      const [ next, steps ] = analyze(state, eid, ci, ri, 'h', log);
      state = next;
      if (steps) moved += 1;
    }
  }
  return [ state, moved ];
}

/**
 * Вертикальный проход: столбцы слева направо, ячейки сверху вниз.
 * Скан в столбце идёт по строкам от верхнего элемента столбца до нижнего.
 */
function vPass(state, log) {
  let moved = 0;
  for (let ci = 0; ci < state.widths.length; ci += 1) {
    const rows = [];
    for (const cell of state.pos.values()) {
      if (cell[0] === ci) rows.push(cell[1]);
    }
    if (!rows.length) continue;
    const lo = Math.min(...rows), hi = Math.max(...rows);
    for (let ri = lo; ri <= hi; ri += 1) {
      if (state.heights[ri] <= MIN_SIZE) continue; // мелкая строка не выделяется
      const eid = elemAt(state, ci, ri);
      if (eid === null) continue;
      const [ next, steps ] = analyze(state, eid, ci, ri, 'v', log);
      state = next;
      if (steps) moved += 1;
    }
  }
  return [ state, moved ];
}

/**
 * Сжатие: H-проходы до стабилизации, V-проходы до стабилизации, … — пока
 * очередная пара (V + H) не даст ни одного сдвига. Столбцы и строки не
 * удаляются: только сдвиги элементов — пустые полосы остаются коридорами `g`.
 *
 * Возвращает `{ state, log }`; `log` — записи о сдвигах (`steps > 0`).
 */
export function compress(state, log = null) {
  const records = log || [];
  let passNo = 0;
  let roundNo = 0;
  for (;;) {
    roundNo += 1;
    const n0 = records.length;
    for (;;) {                                    // горизонталь до стабилизации
      passNo += 1;
      const [ next, ch ] = hPass(state, records);
      state = next;
      if (!ch) break;
    }
    for (;;) {                                    // вертикаль до стабилизации
      passNo += 1;
      const [ next, ch ] = vPass(state, records);
      state = next;
      if (!ch) break;
    }
    if (records.length === n0) break;             // пара (V + H) пустая
  }
  return { state, log: records, passes: passNo, rounds: roundNo };
}
