// Шаг 4 порта: линии тока (sequence flow) и развод артефактов с линиями —
// `handle`, `first_outgoing`, `arrow_type`, `route_sequence_flows`,
// `resolve_artifacts` исходника.

import {
  ARTIFACT_GAP, ARTIFACT_RING, EPS, SPACE, VISUAL_INDENT,
} from './constants.js';
import {
  rectSegDist, rectsOverlap, segCrossesRect, segHitsRect, segOrient,
} from './geometry.js';
import { elementCenter, gridCoords, itemBoxes, offsets } from './grid.js';
import { Ring, artifactRects, requiredCell } from './ring.js';

/** Хендл (A7): середина стороны формы `[x, y, w, h]`. */
export function handle(box, side) {
  const [ x, y, w, h ] = box;
  if (side === 'r') return [ x + w, y + h / 2.0 ];
  if (side === 'l') return [ x, y + h / 2.0 ];
  if (side === 'b') return [ x + w / 2.0, y + h ];
  return [ x + w / 2.0, y ];                    // 't'
}

/** A5: первая исходящая связь узла (порядок объявления). */
export function firstOutgoing(diagram, nodeId) {
  const outs = diagram.nodes.get(nodeId).outgoing || [];
  return outs.length ? outs[0] : null;
}

/**
 * Шлюз ли элемент. В исходнике (A4) проверяется подстрока `Gateway` в id
 * элемента — в файлах bpmn.io id шлюза её содержит; здесь то же самое плюс
 * тег: разметка yarbp id по тегу не строит.
 */
function isGateway(diagram, id) {
  if (String(id).includes('Gateway')) return true;
  const node = diagram.nodes.get(id);
  return !!node && String(node.tag).includes('Gateway');
}

/**
 * A6: тип стрелки — лестница условий (первое сработавшее).
 * `src`, `tgt` — элементы с полями `id`, `c`, `r`.
 */
export function arrowType(diagram, src, tgt, flowId) {
  const right = src.c < tgt.c;
  const down = src.r < tgt.r;
  const up = src.r > tgt.r;
  const sGw = isGateway(diagram, src.id);
  const tGw = isGateway(diagram, tgt.id);
  if (right && down && sGw && flowId !== firstOutgoing(diagram, src.id)) return 'bl';
  if (right && down) return 'rt';
  if (right && up && tGw && flowId !== firstOutgoing(diagram, tgt.id)) return 'rb';
  if (right && up) return 'tl';
  if (sGw && tGw && flowId !== firstOutgoing(diagram, src.id)) return 'bb';
  if (!right) return 'tt';
  return 'rl';
}

/**
 * A1–A10: waypoints и подпись каждой sequenceFlow уровня структуры.
 * Перебор — в порядке объявления связей; связи, конец которых не в структуре
 * (внутренние связи подпроцессов), пропускаются.
 *
 * Пограничное событие стоит на границе хозяина (`attachBox`): его исходящая
 * ветка выходит из низа события вниз и идёт вбок к цели (`bl` — цель правее
 * события, `br` — левее). Если цель выше низа события, вбок от низа события к
 * ней не прийти — вертикаль вверх разрезала бы событие и хозяина; такая ветка
 * идёт обходом снизу (тип `bb`).
 *
 * Возвращает `Map(flow_id → { id, kind, waypoints, label, name, type })`
 * в порядке объявления.
 */
export function routeSequenceFlows(diagram, grid, items, widths, heights) {
  const byId = new Map();
  for (const it of items) {
    const [ c, r ] = gridCoords(grid, it);
    byId.set(it.id, { ...it, c, r });
  }
  const boxes = itemBoxes(items, grid, widths, heights);
  const ys = offsets(heights);
  const out = new Map();

  for (const fid of diagram.flowOrder) {
    const f = diagram.flows.get(fid);
    const src = byId.get(f.source);
    const tgt = byId.get(f.target);
    if (!src || !tgt) continue;
    let aType;
    if (src.attached) {
      const sb = boxes.get(src.id), tb = boxes.get(tgt.id);
      const right = (tb[0] + tb[2] / 2.0) >= (sb[0] + sb[2] / 2.0);
      // Цель выше низа события — из низа события вверх не пройти: круг
      // события стоит на нижней стороне хозяина, и вертикаль вверх
      // разрезала бы и событие, и хозяина. Такая ветка идёт обходом снизу
      // (тип bb) — под своим хозяином, как обводная ветка шлюзов.
      const above = (tb[1] + tb[3] / 2.0) < (sb[1] + sb[3]);
      aType = above ? 'bb' : (right ? 'bl' : 'br');
    } else {
      aType = arrowType(diagram, src, tgt, fid);
    }
    const first = handle(boxes.get(src.id), aType[0]);
    const last = handle(boxes.get(tgt.id), aType[1]);
    let wps;
    if (aType === 'bl' || aType === 'tl' || aType === 'br') {
      wps = [ first, [ first[0], last[1] ], last ];
    } else if (aType === 'rb' || aType === 'rt') {
      wps = [ first, [ last[0], first[1] ], last ];
    } else if (aType === 'bb') {
      // пограничное событие своей ячейки не занимает (едет с хозяином):
      // его строка для обхода — строка хозяина
      const host = src.attached;
      const rSrc = (host && byId.has(host)) ? byId.get(host).r : src.r;
      const lowerRow = Math.max(rSrc, tgt.r);
      const yBb = ys[lowerRow];                   // нижняя граница строки lower_row
      wps = [ first, [ first[0], yBb ], [ last[0], yBb ], last ];
    } else {                                      // rl, tt
      wps = [ first, last ];
    }
    const label = [
      first[0] + VISUAL_INDENT / 2.0,
      first[1] + VISUAL_INDENT / 2.0,
    ];
    out.set(fid, {
      id: fid, kind: 'sequence', waypoints: wps, label,
      name: f.name || '', type: aType,
    });
  }
  const attached = new Map();
  for (const it of items) {
    if (it.attached) attached.set(it.id, it.attached);
  }
  resolvePortConflicts(out, diagram, boxes, attached);   // A15
  return out;
}

// --- A15. Порт: вход и выход на одной стороне -------------------------------

/**
 * A15: X вертикали Z-стрелки — середина свободного коридора у выхода.
 *
 * Коридор — от точки выхода вбок до ближайшего препятствия на пути
 * вертикали (бокс, пересекающий её по y: его ближняя к источнику сторона)
 * или до края цели. Выход направо — коридор вправо от правого края
 * источника (до левого края цели), налево — влево от левого края.
 * Середина коридора — всегда, и когда коридор пуст (край цели не дальше
 * края источника): ломаная Z-типа остаётся трёхзвенной, а нулевое или
 * короткое звено отбрасывает кандидата (`routeOk`) и сдвиг (`validGeo`:
 * колено не короче `SPACE`) — стрелка не вырождается в линию вдоль
 * границы своих элементов.
 */
export function zBendX(side, first, last, srcId, tgtId, boxes) {
  const y0 = Math.min(first[1], last[1]);
  const y1 = Math.max(first[1], last[1]);
  let lo, hi;
  if (side === 'r') {
    lo = first[0];
    hi = last[0];
    for (const [ bid, b ] of boxes) {
      if (bid === srcId || bid === tgtId) continue;
      if (b[1] + EPS < y1 && b[1] + b[3] > y0 + EPS &&
          b[0] > lo + EPS && b[0] < hi) {
        hi = b[0];
      }
    }
  } else {                                        // 'l'
    lo = last[0];
    hi = first[0];
    for (const [ bid, b ] of boxes) {
      if (bid === srcId || bid === tgtId) continue;
      if (b[1] + EPS < y1 && b[1] + b[3] > y0 + EPS &&
          b[0] + b[2] > lo && b[0] + b[2] < hi - EPS) {
        lo = b[0] + b[2];
      }
    }
  }
  return (lo + hi) / 2.0;
}

/**
 * A15: ломаная Z-стрелки: тип `t` — выход (r/l), вход, 'z' (лишнее звено).
 * Выход из бокового джойнта, вертикаль по середине свободного коридора,
 * вход в тот же джойнт цели: `[first, (X, y_first), (X, y_last), last]`.
 * Звенья не убираются (в отличие от L-ломаных): пустой или узкий коридор
 * даёт нулевое/короткое звено, и геометрия невалидна (колено короче
 * `SPACE`) — стрелка остаётся трёхзвенной и не вырождается в линию вдоль
 * границы своих элементов.
 */
export function zWaypoints(fd, t, boxes) {
  const src = boxes.get(fd.src), tgt = boxes.get(fd.tgt);
  const first = handle(src, t[0]);
  const last = handle(tgt, t[1]);
  const x = zBendX(t[0], first, last, fd.src, fd.tgt, boxes);
  return [ first, [ x, first[1] ], [ x, last[1] ], last ];
}

/**
 * A15: кандидат ломаной стрелки геометрически корректен (как `validGeo`).
 * Отрезки осевые; внутренность боксов (всех — и своих концов тоже) не
 * пересекается; к чужим боксам (кроме своих концов и их пограничных
 * событий) — не ближе `SPACE`; колено ломаной с изгибом — не короче
 * `SPACE`. Те же требования, что у `validGeo` шага 8: иначе геометрия
 * шага 4 не пройдёт его проверку, и сжатие полос не пойдёт.
 */
export function routeOk(fd, wps, boxes, attached = new Map()) {
  const att = attached || new Map();
  const skip = new Set([ fd.src, fd.tgt, att.get(fd.src), att.get(fd.tgt) ]);
  for (const id of att.keys()) skip.add(id);
  for (let i = 0; i + 1 < wps.length; i += 1) {
    const p = wps[i], q = wps[i + 1];
    const o = segOrient(p, q);
    if (o === null || o === 'd') return false;
    if (wps.length > 2 &&
        Math.abs(p[0] - q[0]) + Math.abs(p[1] - q[1]) < SPACE - EPS) {
      return false;
    }
    for (const [ bid, box ] of boxes) {
      if (segHitsRect(p, q, box)) return false;
      if (!skip.has(bid) && rectSegDist(box, p, q) < SPACE - EPS) return false;
    }
  }
  return true;
}

/**
 * A15: порт элемента — не вход и выход разом.
 *
 * Если на сторону элемента входит стрелка (её последняя точка — хендл
 * стороны) и с той же стороны выходит другая (первая точка — тот же
 * хендл), выходящая стрелка уходит из бокового джойнта в сторону цели:
 * правого, если цель правее источника, иначе левого. Кандидаты — первый
 * подошедший (геометрия корректна по `routeOk`, порт выхода не занят
 * входом другой стрелки):
 *   1) тот же джойнт входа цели, +1 звено — Z-ломаная: вбок от выхода,
 *      вертикаль по середине свободного коридора, вбок в джойнт входа
 *      (тип s+t+'z', s ∈ {r, l}, t ∈ {l, r});
 *   2) ближний вертикальный джойнт цели — низ, если цель выше, верх,
 *      если ниже: вбок, вертикаль — без лишнего звена (тип rb/rt);
 * затем то же от противоположного бокового джойнта. Не подошёл ни один
 * кандидат — остаётся прежняя ломаная.
 *
 * Правка — только здесь, на шаге 4: геометрия стрелки выбирается один раз
 * и дальше (шаги 5, 8, 9) заморожена.
 */
export function resolvePortConflicts(flows, diagram, boxes, attached = new Map()) {
  const keyOf = (p) => Math.round(p[0] * 1e4) + ':' + Math.round(p[1] * 1e4);
  const ports = new Map();
  const slot = (k) => {
    let s = ports.get(k);
    if (!s) {
      s = { out: [], in: [] };
      ports.set(k, s);
    }
    return s;
  };
  for (const [ fid, fl ] of flows) {
    const wps = fl.waypoints;
    slot(keyOf(wps[0])).out.push(fid);
    slot(keyOf(wps[wps.length - 1])).in.push(fid);
  }
  const todo = [];
  for (const uses of ports.values()) {
    if (uses.out.length && uses.in.length) todo.push(...uses.out);
  }
  for (const fid of todo) {
    const fl = flows.get(fid);
    const f = diagram.flows.get(fid);
    const srcId = f.source, tgtId = f.target;
    const sb = boxes.get(srcId), tb = boxes.get(tgtId);
    const entry = fl.type[1];
    const side = (tb[0] + tb[2] / 2.0) > (sb[0] + sb[2] / 2.0) ? 'r' : 'l';
    const near = (tb[1] + tb[3] / 2.0) < (sb[1] + sb[3] / 2.0) ? 'b' : 't';
    const cands = [];
    for (const s of [ side, side === 'r' ? 'l' : 'r' ]) {
      if (entry === 'l' || entry === 'r') cands.push(s + entry + 'z');
      cands.push(s + near);
    }
    const fd = { src: srcId, tgt: tgtId };
    for (const nt of cands) {
      const hp = handle(sb, nt[0]);
      const uses = ports.get(keyOf(hp));
      if (uses && uses.in.length) continue;        // порт выхода занят входом
      let wps;
      if (nt.endsWith('z')) {
        wps = zWaypoints(fd, nt, boxes);
      } else {
        const first = handle(sb, nt[0]);
        const last = handle(tb, nt[1]);
        const raw = [ first, [ last[0], first[1] ], last ];
        wps = raw.filter((p, i) => i === 0 ||
          Math.abs(p[0] - raw[i - 1][0]) > EPS ||
          Math.abs(p[1] - raw[i - 1][1]) > EPS);
      }
      if (wps.length >= 2 && routeOk(fd, wps, boxes, attached)) {
        fl.type = nt;
        fl.waypoints = wps;
        fl.label = [
          wps[0][0] + VISUAL_INDENT / 2.0,
          wps[0][1] + VISUAL_INDENT / 2.0,
        ];
        break;
      }
    }
  }
}

/** Габарит артефакта мешает линиям: пересекают или подходят ближе `space`. */
function artBlocked(rect, segs, space = SPACE) {
  for (const [ p, q ] of segs) {
    if (segCrossesRect(p, q, rect) || rectSegDist(rect, p, q) < space - EPS) {
      return true;
    }
  }
  return false;
}

/** Габарит наезжает хоть на один из уже поставленных прямоугольников. */
function artRectsHit(rect, rects) {
  for (const r of rects) {
    if (rectsOverlap(rect, r)) return true;
  }
  return false;
}

/**
 * A14: развод артефактов с линиями — линия пересекла, артефакт в сторону.
 *
 * Артефакт лежит в нижней полосе кольца **своего элемента** (собственная
 * минимальная ячейка `required_cell`, центрированная на нём). Если линии
 * задевают габарит, артефакт сдвигается вдоль полосы (по x) на минимальный
 * сдвиг; если места нет — переносится в другую полосу кольца ('l', 't', 'r')
 * при условии, что полоса вмещает его по толщине и свободна; иначе остаётся.
 *
 * `flows` — `Map(flow_id → { waypoints })`; `slots` — `Map(id → [ci, ri])`
 * слоты после сжатия (шаг 5), если они уже не совпадают с сеткой шага 3.
 * Возвращает `Map(id элемента → [{ art, x, y }, …])` в координатах сетки.
 */
export function resolveArtifacts(grid, items, widths, heights, flows, slots = null) {
  const segs = [];
  for (const fl of flows.values()) {
    const wps = fl.waypoints;
    for (let i = 0; i + 1 < wps.length; i += 1) segs.push([ wps[i], wps[i + 1] ]);
  }
  const out = new Map();
  for (const it of items) {
    const arts = it.artifacts || [];
    if (!arts.length) continue;
    let ci, ri;
    if (slots !== null && slots.has(it.id)) {
      [ ci, ri ] = slots.get(it.id);
    } else {
      [ ci, ri ] = grid.slot(it.step, it.branch, it.role);
    }
    const [ cx, cy ] = elementCenter(widths, heights, ci, ri);
    const [ rw, rh ] = requiredCell(it);
    const ring = new Ring(cx - rw / 2.0, cy - rh / 2.0, rw, rh,
      it.ring === undefined ? ARTIFACT_RING : it.ring);
    const places = artifactRects(it, ring.x0, ring.y0, ring.w, ring.h);
    const taken = [];
    const todo = [];
    for (const pl of places) {
      const art = pl.art;
      const rect = [ pl.x, pl.y, art.w, art.h ];
      if (artBlocked(rect, segs)) todo.push(pl);
      else taken.push(rect);
    }
    for (const pl of todo) {
      const art = pl.art;
      const [ w, h ] = [ art.w, art.h ];
      const [ x, y ] = [ pl.x, pl.y ];
      // 1) сдвиг вдоль своей (нижней) полосы кольца: свободный отрезок
      // вне конфликтных зон (span), а если в нём места нет — до края
      // полосы (GAP от края): тесной геометрии не бывает — артефакт
      // уходит от линии, пока в полосе есть хоть какое-то место
      let [ lo, hi ] = ring.span('b', w, h);
      lo = Math.min(lo, ring.x0 + Ring.GAP);
      hi = Math.max(hi, ring.x0 + ring.w - Ring.GAP - w);
      let best = null;
      if (hi >= lo - 1e-9) {
        const cands = new Set([ lo, hi ]);
        for (const [ p, q ] of segs) {
          cands.add(Math.min(p[0], q[0]) - w);
          cands.add(Math.max(p[0], q[0]));
        }
        const sorted = [ ...cands ].sort((a, b) =>
          (Math.abs(a - x) - Math.abs(b - x)) || (a - b));
        for (const c of sorted) {
          if (c < lo - 1e-9 || c > hi + 1e-9) continue;
          const rect = [ c, y, w, h ];
          if (!artBlocked(rect, segs) && !artRectsHit(rect, taken)) {
            best = c;
            break;
          }
        }
      }
      if (best !== null) {
        pl.x = best;
        taken.push([ pl.x, pl.y, w, h ]);
        continue;
      }
      // 2) другая полоса кольца: левее, выше, правее
      for (const nb of [ 'l', 't', 'r' ]) {
        const across = (nb === 'l' || nb === 'r') ? w : h;
        if (ring.r < across + 2 * ARTIFACT_GAP - EPS) continue;
        const cand = ring.center(nb, w, h);
        const rect = [ cand[0], cand[1], w, h ];
        if (!artBlocked(rect, segs) && !artRectsHit(rect, taken)) {
          pl.x = cand[0];
          pl.y = cand[1];
          break;
        }
      }
      taken.push([ pl.x, pl.y, w, h ]);
    }
    out.set(it.id, places);
  }
  return out;
}
