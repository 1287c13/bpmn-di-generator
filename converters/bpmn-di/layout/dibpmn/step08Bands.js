// Шаг 8 порта: полосные сжатия — `flow_type_geo`, `waypoints_geo`,
// `derive_geo`, `artifact_offsets`, `art_rects`, `valid_geo`, `capture`,
// `shift_limit`, `_shift_boxes`, `_max_valid`, `lane_bands`, `lane_gap_ok`,
// `_lane_limit`, `compact`, `_bands_gap`, `align_gaps`, `move_artifacts`,
// `label_geo`, `LabelNoPlace`, `place_labels_geo`, `_band_span`,
// `_band_of_point`, `_grow_label_band`, `_place_labels_at`,
// `_labels_placeable`, `geometry_geo`.

import {
  ARTIFACT_RING, EPS, EPS_SEG, MAX_PASSES, MAX_ROUNDS, LINE_BAND, SPACE,
} from './constants.js';
import {
  flowsClashes, flowsClashesReuse, rectDist, rectSegDist, rectsOverlap, segBoxes,
  segHitsRect, segOrient,
} from './geometry.js';
import { handle, zWaypoints } from './step04Flows.js';
import {
  associationLines, nestedBoxes, nestedLabels, routeMessageFlows,
} from './step06MessageFlows.js';
import { candidates, collectLabels, valid } from './step07Labels.js';

/** Тип стрелки — заморожен с шага 4 (то же правило, что `gridFlowType`). */
export function flowTypeGeo(fd, boxes) {
  const t = fd.type;
  if (fd.from_boundary) return t;
  const bs = boxes.get(fd.src), bt = boxes.get(fd.tgt);
  const cyS = bs[1] + bs[3] / 2.0;
  const cyT = bt[1] + bt[3] / 2.0;
  if (fd.turn && Math.abs(cyS - cyT) < EPS) {
    return (bs[0] + bs[2] / 2.0) < (bt[0] + bt[2] / 2.0) ? 'rl' : 'tt';
  }
  return t;
}

/**
 * Ломаная типа `t` по боксам (формулы A8–A9); нулевые отрезки убираются.
 * Z-тип (A15, ...+'z') — своя ломаная (`zWaypoints`).
 * `bb` — горизонталь под всеми, кого ветка обходит: под боксами и
 * габаритами артефактов (`arts`: `[[хозяин, [x, y, w, h]], …]`), что
 * пересекают её по x и стоят выше линии обхода (`top < y`), — с запасом
 * `max(LINE_BAND + ARTIFACT_RING, SPACE)`; кто ниже общего низа концов, но
 * на пути линии (артефакт в кольце под задачей), — тоже в створе: линия
 * уходит и под него, пока не станет ниже всех.
 */
export function waypointsGeo(fd, t, boxes, arts = []) {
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
    const gwBottom = Math.max(src[1] + src[3], tgt[1] + tgt[3]);
    const x0 = Math.min(first[0], last[0]);
    const x1 = Math.max(first[0], last[0]);
    const reserve = Math.max(LINE_BAND + ARTIFACT_RING, SPACE);
    let yb = gwBottom + reserve;
    for (;;) {                        // под всеми, кто в створе и выше линии
      let bot = gwBottom;             // боксы и габариты артефактов
      for (const [ id, other ] of boxes) {
        if (id === fd.src || id === fd.tgt) continue;
        if (other[0] < x1 && other[0] + other[2] > x0 && other[1] < yb) {
          bot = Math.max(bot, other[1] + other[3]);
        }
      }
      for (const [ , rect ] of arts) {
        if (rect[0] < x1 && rect[0] + rect[2] > x0 && rect[1] < yb) {
          bot = Math.max(bot, rect[1] + rect[3]);
        }
      }
      if (bot + reserve <= yb + EPS) break;
      yb = bot + reserve;
    }
    wps = [ first, [ first[0], yb ], [ last[0], yb ], last ];
  } else {
    wps = [ first, last ];
  }
  const out = [ wps[0] ];
  for (let k = 1; k < wps.length; k += 1) {
    const p = wps[k];
    const prev = out[out.length - 1];
    if (Math.abs(p[0] - prev[0]) < EPS_SEG && Math.abs(p[1] - prev[1]) < EPS_SEG) {
      continue;
    }
    out.push(p);
  }
  return out;
}

/**
 * Линии тока по чистым координатам: `[{ id, kind, waypoints, name, type }]`.
 * `arts` — габариты артефактов `[[хозяин, [x, y, w, h]], …]` (как `artRects`):
 * обводная ветка `bb` идёт под ними, как под боксами.
 */
export function deriveGeo(fds, boxes, arts = []) {
  const out = [];
  for (const fd of fds) {
    const t = flowTypeGeo(fd, boxes);
    out.push({
      id: fd.id, kind: 'sequence', waypoints: waypointsGeo(fd, t, boxes, arts),
      name: fd.name || '', type: t,
    });
  }
  return out;
}

/**
 * `deriveGeo` с переиспользованием: ломаная потока, не `bb`/`z`, зависит
 * только от боксов своих концов — концы не сдвинулись, ломаная та же.
 */
function deriveGeoReuse(fds, baseFlows, baseBoxes, boxes, arts = []) {
  const out = new Array(fds.length);
  for (let i = 0; i < fds.length; i += 1) {
    const fd = fds[i];
    const bf = baseFlows[i];
    const bt = bf.type;
    if (bt !== 'bb' && !bt.endsWith('z')) {
      const s0 = baseBoxes.get(fd.src), s1 = boxes.get(fd.src);
      const e0 = baseBoxes.get(fd.tgt), e1 = boxes.get(fd.tgt);
      if (s0 === s1 && e0 === e1) {
        out[i] = bf;
        continue;
      }
    }
    const t = flowTypeGeo(fd, boxes);
    out[i] = {
      id: fd.id, kind: 'sequence', waypoints: waypointsGeo(fd, t, boxes, arts),
      name: fd.name || '', type: t,
    };
  }
  return out;
}

/**
 * Смещения габаритов артефактов относительно своего элемента:
 * `[[host, [dx, dy, w, h]], …]` — габарит едет вместе с элементом.
 */
export function artifactOffsets(places, boxes) {
  const out = [];
  for (const [ host, pls ] of places) {
    const b = boxes.get(host);
    for (const pl of pls) {
      // [x, y, w, h, x0, y0]: место при базовых боксах и сам базовый угол.
      // artRects считает сдвиг той же арифметикой, что moveArtifacts
      // (`pl.x + (b[0] − b0[0])`), — числа совпадают бит в бит, и ломаные,
      // посчитанные по artRects и по placeRects, взаимозаменяемы.
      out.push([ host, [ pl.x, pl.y, pl.art.w, pl.art.h, b[0], b[1] ] ]);
    }
  }
  return out;
}

/** Габариты артефактов при данных боксах: `[[host, [x, y, w, h]], …]`. */
export function artRects(arts, boxes) {
  const out = [];
  for (const [ host, rel ] of arts) {
    const b = boxes.get(host);
    out.push([ host, [ rel[0] + (b[0] - rel[4]), rel[1] + (b[1] - rel[5]),
                      rel[2], rel[3] ] ]);
  }
  return out;
}

/**
 * Габариты артефактов по их местам (`moveArtifacts`): `[[host, [x, y, w, h]], …]`
 * — тот же формат, что у `artRects`, для `deriveGeo`.
 */
export function placeRects(places) {
  const out = [];
  for (const [ host, pls ] of places) {
    for (const pl of pls) {
      out.push([ host, [ pl.x, pl.y, pl.art.w, pl.art.h ] ]);
    }
  }
  return out;
}

/**
 * Геометрия корректна (как шаг 5, плюс минимальные расстояния): отрезки
 * осевые и не короче `EPS_SEG`, колено стрелки не короче `space`, боксы
 * попарно не пересекаются, отрезки не пересекают и не подходят ближе `space`
 * к чужим боксам и габаритам артефактов. Возвращает `null` или причину.
 */
export function validGeo(fds, boxes, flows, arts = [], space = SPACE, attached = new Map()) {
  const att = attached;
  const own = ownOf(fds);
  for (const fl of flows) {
    const wps = fl.waypoints;
    if (wps.length < 2) return 'degenerate ' + fl.id;
    for (let i = 0; i + 1 < wps.length; i += 1) {
      const p = wps[i], q = wps[i + 1];
      const o = segOrient(p, q);
      const len = Math.abs(p[0] - q[0]) + Math.abs(p[1] - q[1]);
      if (o === null || o === 'd' || len < EPS_SEG) {
        return 'segment ' + fl.id;
      }
      if (wps.length > 2 && len < space - EPS) {
        return 'knee ' + fl.id;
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
  for (let i = 0; i < nb; i += 1) {
    for (let j = i + 1; j < nb; j += 1) {
      if (bX0[i] + EPS < bX1[j] && bX0[j] + EPS < bX1[i] &&
          bY0[i] + EPS < bY1[j] && bY0[j] + EPS < bY1[i]) {
        if (att.get(bIds[i]) === bIds[j] || att.get(bIds[j]) === bIds[i]) continue;
        return 'boxes ' + bIds[i] + ' ' + bIds[j];
      }
    }
  }
  const aHost = [], aR = [], aX0 = [], aY0 = [], aX1 = [], aY1 = [];
  for (let k = 0; k < arts.length; k += 1) {
    const host = arts[k][0], r = arts[k][1];
    aHost.push(host); aR.push(r);
    aX0.push(r[0]); aY0.push(r[1]);
    aX1.push(r[0] + r[2]); aY1.push(r[1] + r[3]);
  }
  const na = aHost.length;
  const isAtt = new Uint8Array(nb);
  for (let i = 0; i < nb; i += 1) if (att.has(bIds[i])) isAtt[i] = 1;

  for (const fl of flows) {
    const pair = own.get(fl.id) || [ null, null ];
    const src = pair[0], tgt = pair[1];
    const hostS = src ? att.get(src) : null;
    const hostT = tgt ? att.get(tgt) : null;
    const wps = fl.waypoints;
    for (let i = 0; i + 1 < wps.length; i += 1) {
      const p = wps[i], q = wps[i + 1];
      const sxlo = p[0] < q[0] ? p[0] : q[0];
      const sxhi = p[0] < q[0] ? q[0] : p[0];
      const sylo = p[1] < q[1] ? p[1] : q[1];
      const syhi = p[1] < q[1] ? q[1] : p[1];
      for (let b = 0; b < nb; b += 1) {
        if (sxlo < bX1[b] - EPS && sxhi > bX0[b] + EPS &&
            sylo < bY1[b] - EPS && syhi > bY0[b] + EPS &&
            segHitsRect(p, q, bR[b])) {
          return 'segment ' + fl.id + ' x ' + bIds[b];
        }
        const bid = bIds[b];
        if (bid === src || bid === tgt || bid === hostS || bid === hostT ||
            isAtt[b] === 1) continue;
        const dx = Math.max(bX0[b] - sxhi, sxlo - bX1[b], 0.0);
        const dy = Math.max(bY0[b] - syhi, sylo - bY1[b], 0.0);
        if (Math.sqrt(dx * dx + dy * dy) < space - EPS) {
          return 'clearance ' + fl.id + ' x ' + bid;
        }
      }
      for (let a = 0; a < na; a += 1) {
        if (segHitsRect(p, q, aR[a])) {
          return 'artifact ' + fl.id + ' x ' + aHost[a];
        }
        const dx = Math.max(aX0[a] - sxhi, sxlo - aX1[a], 0.0);
        const dy = Math.max(aY0[a] - syhi, sylo - aY1[a], 0.0);
        if (Math.sqrt(dx * dx + dy * dy) < space - EPS) {
          return 'artifact ' + fl.id + ' x ' + aHost[a];
        }
      }
    }
  }
  for (let b = 0; b < nb; b += 1) {
    if (isAtt[b] === 1) continue;
    for (let a = 0; a < na; a += 1) {
      if (aHost[a] === bIds[b]) continue;
      if (bX0[b] + EPS < aX1[a] && aX0[a] + EPS < bX1[b] &&
          bY0[b] + EPS < aY1[a] && aY0[a] + EPS < bY1[b]) {
        return 'artifact-box ' + aHost[a] + ' x ' + bIds[b];
      }
      const dx = Math.max(aX0[a] - bX1[b], bX0[b] - aX1[a], 0.0);
      const dy = Math.max(aY0[a] - bY1[b], bY0[b] - aY1[a], 0.0);
      if (Math.sqrt(dx * dx + dy * dy) < space - EPS) {
        return 'artifact-box ' + aHost[a] + ' x ' + bIds[b];
      }
    }
  }
  return null;
}

const __ownCache = new WeakMap();
function ownOf(fds) {
  let m = __ownCache.get(fds);
  if (m === undefined) {
    m = new Map(fds.map(fd => [ fd.id, [ fd.src, fd.tgt ] ]));
    __ownCache.set(fds, m);
  }
  return m;
}


/**
 * `validGeo` для пробы, отличающейся от **валидной** базовой геометрии
 * (`baseWhy === null`) только сдвигом полосы: всё, чего сдвиг не коснулся,
 * проверено в базе. Перепроверяется только то, что могло измениться —
 * изменившиеся ломаные (по всем боксам), сдвинутые боксы и сдвинутые
 * артефакты. Результат (`null` или причина) тот же, что у `validGeo`.
 *
 * `arts`/`baseArts` — габариты артефактов пробы и базы (как их отдаёт
 * `artRects`), `baseFlows` — базовые ломаные (`flows[i] === baseFlows[i]` —
 * ломаная не изменилась, те же точки).
 */
function validGeoDelta(fds, boxes, flows, baseFlows, baseBoxes, arts, baseArts,
                       space, attached) {
  const att = attached;
  const own = ownOf(fds);
  const nf = flows.length;
  // 1) проверки уровня ломаной — только у изменившихся потоков
  for (let f = 0; f < nf; f += 1) {
    if (flows[f] === baseFlows[f]) continue;
    const fl = flows[f];
    const wps = fl.waypoints;
    if (wps.length < 2) return 'degenerate ' + fl.id;
    for (let i = 0; i + 1 < wps.length; i += 1) {
      const p = wps[i], q = wps[i + 1];
      const o = segOrient(p, q);
      const len = Math.abs(p[0] - q[0]) + Math.abs(p[1] - q[1]);
      if (o === null || o === 'd' || len < EPS_SEG) return 'segment ' + fl.id;
      if (wps.length > 2 && len < space - EPS) return 'knee ' + fl.id;
    }
  }
  // 2) плоские боксы пробы и признаки «бокс сдвинулся»
  const bIds = [], bR = [], bX0 = [], bY0 = [], bX1 = [], bY1 = [];
  const moved = [];
  for (const [ id, b ] of boxes) {
    bIds.push(id); bR.push(b);
    bX0.push(b[0]); bY0.push(b[1]);
    bX1.push(b[0] + b[2]); bY1.push(b[1] + b[3]);
    const bb = baseBoxes.get(id);
    moved.push(bb === b || (bb !== undefined && bb[0] === b[0] && bb[1] === b[1] &&
      bb[2] === b[2] && bb[3] === b[3]) ? 0 : 1);
  }
  const nb = bIds.length;
  // 3) пары боксов — только с участием сдвинутых
  for (let i = 0; i < nb; i += 1) {
    for (let j = i + 1; j < nb; j += 1) {
      if (moved[i] === 0 && moved[j] === 0) continue;
      if (bX0[i] + EPS < bX1[j] && bX0[j] + EPS < bX1[i] &&
          bY0[i] + EPS < bY1[j] && bY0[j] + EPS < bY1[i]) {
        if (att.get(bIds[i]) === bIds[j] || att.get(bIds[j]) === bIds[i]) continue;
        return 'boxes ' + bIds[i] + ' ' + bIds[j];
      }
    }
  }
  // 4) плоские артефакты пробы и признаки «артефакт сдвинулся»
  const aHost = [], aR = [], aX0 = [], aY0 = [], aX1 = [], aY1 = [];
  const aMoved = [];
  for (let k = 0; k < arts.length; k += 1) {
    const host = arts[k][0], r = arts[k][1];
    aHost.push(host); aR.push(r);
    aX0.push(r[0]); aY0.push(r[1]);
    aX1.push(r[0] + r[2]); aY1.push(r[1] + r[3]);
    const br = baseArts[k] === undefined ? null : baseArts[k][1];
    aMoved.push(br !== null && br[0] === r[0] && br[1] === r[1] && br[2] === r[2] &&
      br[3] === r[3] ? 0 : 1);
  }
  const na = aHost.length;
  const isAtt = new Uint8Array(nb);
  for (let i = 0; i < nb; i += 1) if (att.has(bIds[i])) isAtt[i] = 1;
  // 5) звенья ломаных: изменившийся поток — по всем боксам и артефактам,
  //    неизменный — только по сдвинутым
  for (let f = 0; f < nf; f += 1) {
    const fl = flows[f];
    const ch = fl !== baseFlows[f];
    const pair = own.get(fl.id) || [ null, null ];
    const src = pair[0], tgt = pair[1];
    const hostS = src ? att.get(src) : null;
    const hostT = tgt ? att.get(tgt) : null;
    const wps = fl.waypoints;
    for (let i = 0; i + 1 < wps.length; i += 1) {
      const p = wps[i], q = wps[i + 1];
      const sxlo = p[0] < q[0] ? p[0] : q[0];
      const sxhi = p[0] < q[0] ? q[0] : p[0];
      const sylo = p[1] < q[1] ? p[1] : q[1];
      const syhi = p[1] < q[1] ? q[1] : p[1];
      for (let b = 0; b < nb; b += 1) {
        if (!ch && moved[b] === 0) continue;
        if (sxlo < bX1[b] - EPS && sxhi > bX0[b] + EPS &&
            sylo < bY1[b] - EPS && syhi > bY0[b] + EPS &&
            segHitsRect(p, q, bR[b])) {
          return 'segment ' + fl.id + ' x ' + bIds[b];
        }
        const bid = bIds[b];
        if (bid === src || bid === tgt || bid === hostS || bid === hostT ||
            isAtt[b] === 1) continue;
        const dx = Math.max(bX0[b] - sxhi, sxlo - bX1[b], 0.0);
        const dy = Math.max(bY0[b] - syhi, sylo - bY1[b], 0.0);
        if (Math.sqrt(dx * dx + dy * dy) < space - EPS) {
          return 'clearance ' + fl.id + ' x ' + bid;
        }
      }
      for (let a = 0; a < na; a += 1) {
        if (!ch && aMoved[a] === 0) continue;
        if (segHitsRect(p, q, aR[a])) return 'artifact ' + fl.id + ' x ' + aHost[a];
        const dx = Math.max(aX0[a] - sxhi, sxlo - aX1[a], 0.0);
        const dy = Math.max(aY0[a] - syhi, sylo - aY1[a], 0.0);
        if (Math.sqrt(dx * dx + dy * dy) < space - EPS) {
          return 'artifact ' + fl.id + ' x ' + aHost[a];
        }
      }
    }
  }
  // 6) бокс ↔ артефакт — только пары, где сдвинут хотя бы один
  for (let b = 0; b < nb; b += 1) {
    if (isAtt[b] === 1) continue;
    for (let a = 0; a < na; a += 1) {
      if (moved[b] === 0 && aMoved[a] === 0) continue;
      if (aHost[a] === bIds[b]) continue;
      if (bX0[b] + EPS < aX1[a] && aX0[a] + EPS < bX1[b] &&
          bY0[b] + EPS < aY1[a] && aY0[a] + EPS < bY1[b]) {
        return 'artifact-box ' + aHost[a] + ' x ' + bIds[b];
      }
      const dx = Math.max(aX0[a] - bX1[b], bX0[b] - aX1[a], 0.0);
      const dy = Math.max(aY0[a] - bY1[b], bY0[b] - aY1[a], 0.0);
      if (Math.sqrt(dx * dx + dy * dy) < space - EPS) {
        return 'artifact-box ' + aHost[a] + ' x ' + bIds[b];
      }
    }
  }
  return null;
}


/**
 * Захват полос по сеточным идентификаторам: столбец и строка слота элемента
 * (`state.pos`). Возвращает `[Map(столбец → [id…]), Map(строка → [id…])]`.
 */
export function capture(state, items) {
  const cols = new Map();
  const rows = new Map();
  for (const it of items) {
    const [ ci, ri ] = state.pos.get(it.id);
    if (!cols.has(ci)) cols.set(ci, []);
    cols.get(ci).push(it.id);
    if (!rows.has(ri)) rows.set(ri, []);
    rows.get(ri).push(it.id);
  }
  return [ cols, rows ];
}

/**
 * Предел сдвига полосы влево ('h', axis 0) / вверх ('v', axis 1) по элементам:
 * зазор до соседнего статичного элемента не меньше `space`, плюс расстояние
 * до границы 0.
 */
export function shiftLimit(boxes, ids, axis, space = SPACE) {
  let lim = Math.min(...ids.map(i => boxes.get(i)[axis]));
  for (const m of ids) {
    const bm = boxes.get(m);
    for (const [ s, bs ] of boxes) {
      if (ids.includes(s)) continue;
      if (axis === 0) {
        if (bm[1] + EPS < bs[1] + bs[3] && bs[1] + EPS < bm[1] + bm[3]) {
          if (bs[0] + bs[2] <= bm[0] + EPS) {
            lim = Math.min(lim, bm[0] - (bs[0] + bs[2]) - space);
          }
        }
      } else if (bm[0] + EPS < bs[0] + bs[2] && bs[0] + EPS < bm[0] + bm[2]) {
        if (bs[1] + bs[3] <= bm[1] + EPS) {
          lim = Math.min(lim, bm[1] - (bs[1] + bs[3]) - space);
        }
      }
    }
  }
  return Math.max(lim, 0.0);
}

/** Новые боксы: полоса сдвинута на `delta` по оси (< 0 — влево/вверх). */
export function shiftBoxes(boxes, ids, axis, delta) {
  const out = new Map(boxes);
  for (const i of ids) {
    const v = boxes.get(i);
    const nv = [ v[0], v[1], v[2], v[3] ];
    nv[axis] += delta;
    out.set(i, nv);
  }
  return out;
}

/**
 * Максимальный сдвиг `|delta| ≤ lim` (влево/вверх), при котором геометрия
 * корректна (`validGeo`), подписи размещаются (`labelsOk`) и число
 * столкновений стрелок не растёт (линии — коллайдеры: пересечение/наложение
 * отрезков чужих стрелок; стволы не в счёт). Сначала проверяется сам предел;
 * если он ломает геометрию — деление пополам: 40 итераций — точность
 * `lim / 2^40` (≈ 1e-9 ед.) при допуске сверки 1e-6; это предохранитель
 * точности поиска границы, число проходов/раундов алгоритма не меняется.
 * Возвращает `[delta, причина отказа | null]`.
 */
export function maxValid(fds, boxes, ids, axis, lim, arts = [], space = SPACE, labelsOk = null, attached = new Map()) {
  const baseAr = artRects(arts, boxes);
  const baseFlows = deriveGeo(fds, boxes, baseAr);
  const base = flowsClashes(baseFlows);
  // базовая геометрия валидна — проба проверяется инкрементально (только
  // то, что задел сдвиг); иначе — полный validGeo, как раньше
  const baseWhy = validGeo(fds, boxes, baseFlows, baseAr, space, attached);
  const ok = (nb) => {
    const ar = artRects(arts, nb);
    const flows = deriveGeoReuse(fds, baseFlows, boxes, nb, ar);
    const why = baseWhy === null
      ? validGeoDelta(fds, nb, flows, baseFlows, boxes, ar, baseAr, space, attached)
      : validGeo(fds, nb, flows, ar, space, attached);
    if (why !== null) return why;
    if (flowsClashesReuse(flows, baseFlows, base) > base) return 'clash';
    if (labelsOk !== null && !labelsOk(nb, flows)) return 'labels';
    return null;
  };

  let nb = shiftBoxes(boxes, ids, axis, -lim);
  if (ok(nb) === null) return [ lim, null ];
  let lo = 0.0, hi = lim;
  for (let i = 0; i < 40; i += 1) {
    const mid = (lo + hi) / 2.0;
    nb = shiftBoxes(boxes, ids, axis, -mid);
    if (ok(nb) === null) lo = mid;
    else hi = mid;
  }
  nb = shiftBoxes(boxes, ids, axis, -(lo + 1e-4));
  return [ lo, ok(nb) ];
}

/**
 * Диапазоны содержимого дорожек (ролей) по вертикали: `Map(роль → [top, bottom])`.
 * Содержимое дорожки — то, что видно на схеме: боксы элементов, габариты их
 * артефактов и подписи элементов (`labels` — записи `placeLabelsGeo`). Та же
 * полоса роли, что у `poolShapes`: граница соседних дорожек — середина зазора.
 */
const __roleOfCache = new WeakMap();

function roleOfItems(items) {
  let m = __roleOfCache.get(items);
  if (m === undefined) {
    m = new Map(items.map(it => [ it.id, it.role ]));
    __roleOfCache.set(items, m);
  }
  return m;
}

export function laneBands(items, boxes, places, labels) {
  const bands = new Map();
  for (const it of items) {
    const b = boxes.get(it.id);
    if (!b) continue;
    if (!bands.has(it.role)) bands.set(it.role, [ b[1], b[1] + b[3] ]);
    const band = bands.get(it.role);
    band[0] = Math.min(band[0], b[1]);
    band[1] = Math.max(band[1], b[1] + b[3]);
    const pls = places.get(it.id);
    if (pls !== undefined) {
      for (let k = 0; k < pls.length; k += 1) {
        const pl = pls[k];
        band[0] = Math.min(band[0], pl.y);
        band[1] = Math.max(band[1], pl.y + pl.art.h);
      }
    }
  }
  const roleOf = roleOfItems(items);
  for (const lab of labels) {                     // подписи элементов — в дорожку
    if (lab.kind !== 'element' || !roleOf.has(lab.id)) continue;
    const band = bands.get(roleOf.get(lab.id));
    if (!band) continue;
    const r = lab.rect;
    band[0] = Math.min(band[0], r[1]);
    band[1] = Math.max(band[1], r[1] + r[3]);
  }
  return bands;
}

/**
 * Зазор между содержимым дорожек не меньше `laneGap` (`LANE_GAP`): то же
 * правило, что у `laneLimit` — дорожка с большей ролью не ближе `laneGap` к
 * низу содержимого дорожек с меньшим номером роли (боксы, габариты артефактов
 * и подписи элементов, `laneBands`). Тогда линия-разделитель дорожек (середина
 * зазора) отстоит от содержимого не меньше чем на `POOL_PAD` и не пересекает
 * ни форму, ни подпись.
 */
export function laneGapOk(items, boxes, places, labels, laneGap) {
  const bands = laneBands(items, boxes, places, labels);
  let bottom = null;
  for (const role of [ ...bands.keys() ].sort((a, b) => a - b)) {
    const band = bands.get(role);
    if (bottom !== null && band[0] - bottom < laneGap - EPS) return false;
    bottom = bottom === null ? band[1] : Math.max(bottom, band[1]);
  }
  return true;
}

/**
 * Предел подъёма полосы по дорожкам: не заходить в дорожки выше — полоса
 * поднимается не выше, чем на `laneGap` от низа содержимого дорожек с меньшим
 * номером роли: содержимое — боксы, габариты их артефактов и подписи элементов
 * (`labels` — записи `placeLabelsGeo` на этой геометрии, как в `laneBands`).
 * `null` — дорожек выше нет.
 */
export function laneLimit(boxes, ids, arts, roles, laneGap, labels = null) {
  const role = roles.get(ids[0]);
  const rects = artRects(arts, boxes);
  const labRects = new Map();
  for (const lab of labels || []) {
    if (lab.kind === 'element') labRects.set(lab.id, lab.rect);
  }
  let top = Math.min(...ids.map(i => boxes.get(i)[1]));
  for (const [ host, r ] of rects) {
    if (ids.includes(host)) top = Math.min(top, r[1]);
  }
  for (const eid of ids) {
    if (labRects.has(eid)) top = Math.min(top, labRects.get(eid)[1]);
  }
  let bottom = null;
  for (const [ eid, rl ] of roles) {
    if (rl >= role) continue;
    const b = boxes.get(eid);
    let val = b[1] + b[3];
    for (const [ host, r ] of rects) {
      if (host === eid) val = Math.max(val, r[1] + r[3]);
    }
    if (labRects.has(eid)) {
      val = Math.max(val, labRects.get(eid)[1] + labRects.get(eid)[3]);
    }
    bottom = bottom === null ? val : Math.max(bottom, val);
  }
  if (bottom === null) return null;
  return top - bottom - laneGap;
}

/**
 * Полосное сжатие раскладки: горизонтальный проход (столбцы слева направо,
 * полоса сдвигается влево) до стабилизации, затем вертикальный (строки
 * сверху вниз, полоса вверх) до стабилизации; внешний цикл — пока пара
 * проходов даёт сдвиги. Возвращает `[boxes, log]`.
 *
 * `options.roles` — `Map(id → роль)` (дорожка элемента), `options.laneGap` —
 * мин. зазор между содержимым соседних дорожек: вертикальный проход не
 * поднимает полосу выше, чем на `laneGap` от низа содержимого дорожек с
 * меньшим номером роли (`laneLimit`). Содержимое дорожки — боксы, габариты
 * артефактов и подписи элементов: `options.laneLabels(boxes)` отдаёт подписи
 * элементов на этой геометрии (как `placeLabelsGeo`; `null` — подписи не
 * учитываются, только боксы и артефакты).
 */
export function compact(fds, boxes0, cols, rows, arts = [], options = {}) {
  const space = options.space === undefined ? SPACE : options.space;
  const maxRounds = options.maxRounds === undefined ? MAX_ROUNDS : options.maxRounds;
  const roles = options.roles || null;
  const laneGap = options.laneGap === undefined ? 0.0 : options.laneGap;
  const labelsOk = options.labelsOk || null;
  const attached = options.attached || new Map();
  const laneLabels = options.laneLabels || null;

  let boxes = new Map();
  for (const [ k, v ] of boxes0) boxes.set(k, [ v[0], v[1], v[2], v[3] ]);
  const log = [];
  let rnd = 0;
  let cachedBox = null, cachedLabels = null;
  while (rnd < maxRounds) {
    rnd += 1;
    const n0 = log.length;
    for (;;) {                                     // горизонталь: слева направо
      let moved = 0;
      for (const k of [ ...cols.keys() ].sort((a, b) => a - b)) {
        const ids = cols.get(k);
        const lim = shiftLimit(boxes, ids, 0, space);
        if (lim <= EPS) continue;
        const [ d, why ] = maxValid(fds, boxes, ids, 0, lim, arts, space,
          labelsOk, attached);
        if (d <= EPS) continue;
        boxes = shiftBoxes(boxes, ids, 0, -d);
        moved += 1;
        log.push({ axis: 'h', band: k, ids: ids.slice(), delta: d, why, boxes });
      }
      if (!moved) break;
    }
    for (;;) {                                     // вертикаль: сверху вниз
      let moved = 0;
      for (const k of [ ...rows.keys() ].sort((a, b) => a - b)) {
        const ids = rows.get(k);
        let lim = shiftLimit(boxes, ids, 1, space);
        if (roles !== null && lim > EPS) {
          let labels = null;
          if (laneLabels !== null) {                 // подписи на этой геометрии
            if (boxes !== cachedBox) {
              cachedBox = boxes;
              cachedLabels = laneLabels(boxes);
            }
            labels = cachedLabels;
          }
          const laneLim = laneLimit(boxes, ids, arts, roles, laneGap, labels);
          if (laneLim !== null) lim = Math.min(lim, laneLim);
        }
        if (lim <= EPS) continue;
        const [ d, why ] = maxValid(fds, boxes, ids, 1, lim, arts, space,
          labelsOk, attached);
        if (d <= EPS) continue;
        boxes = shiftBoxes(boxes, ids, 1, -d);
        moved += 1;
        log.push({ axis: 'v', band: k, ids: ids.slice(), delta: d, why, boxes });
      }
      if (!moved) break;
    }
    if (log.length === n0) break;
  }
  return [ boxes, log ];
}

/**
 * Минимальный зазор между соседними полосами (prev → cur) по оси: пары —
 * элементы с перекрытием проекций на другую ось, где элемент предыдущей полосы
 * левее (выше). `null` — таких пар нет.
 */
function bandsGap(boxes, prevIds, ids, axis) {
  let best = null;
  for (const m of ids) {
    const bm = boxes.get(m);
    for (const s of prevIds) {
      const bs = boxes.get(s);
      if (axis === 0) {
        if (bm[1] + EPS < bs[1] + bs[3] && bs[1] + EPS < bm[1] + bm[3] &&
            bs[0] + bs[2] <= bm[0] + EPS) {
          const gap = bm[0] - (bs[0] + bs[2]);
          best = best === null ? gap : Math.min(best, gap);
        }
      } else if (bm[0] + EPS < bs[0] + bs[2] && bs[0] + EPS < bm[0] + bm[2] &&
                 bs[1] + bs[3] <= bm[1] + EPS) {
        const gap = bm[1] - (bs[1] + bs[3]);
        best = best === null ? gap : Math.min(best, gap);
      }
    }
  }
  return best;
}

/**
 * Выравнивание зазоров после сжатия: тесный зазор (0 < gap < SPACE) между
 * видимыми объектами соседних полос раздвигается до SPACE — полоса и все
 * следующие сдвигаются вправо (столбцы) / вниз (строки).
 */
export function alignGaps(boxes0, cols, rows, space = SPACE) {
  const boxes = new Map();
  for (const [ k, v ] of boxes0) boxes.set(k, [ v[0], v[1], v[2], v[3] ]);
  for (const [ axis, maps ] of [ [ 0, cols ], [ 1, rows ] ]) {
    const keys = [ ...maps.keys() ].sort((a, b) => a - b);
    for (let i = 1; i < keys.length; i += 1) {
      let gap = null;
      for (let j = 0; j < i; j += 1) {
        const g = bandsGap(boxes, maps.get(keys[j]), maps.get(keys[i]), axis);
        if (g !== null && g > EPS) gap = gap === null ? g : Math.min(gap, g);
      }
      if (gap === null) continue;                  // соседних пар нет
      if (gap >= space - EPS) continue;            // уже не меньше SPACE
      const delta = space - gap;
      for (const kk of keys.slice(i)) {
        for (const eid of maps.get(kk)) boxes.get(eid)[axis] += delta;
      }
    }
  }
  return boxes;
}

/** Артефакты едут со своим элементом: смещение = смещению элемента. */
export function moveArtifacts(places, boxes0, boxes) {
  const out = new Map();
  for (const [ host, pls ] of places) {
    const dx = boxes.get(host)[0] - boxes0.get(host)[0];
    const dy = boxes.get(host)[1] - boxes0.get(host)[1];
    out.set(host, pls.map(pl => ({ art: pl.art, x: pl.x + dx, y: pl.y + dy })));
  }
  return out;
}

/**
 * Геометрия для подписей шага 7 по чистым координатам: тот же словарь, что
 * `geometry`, но без сетки.
 */
export function labelGeo(boxes, flows, msgFlows, assoc, places) {
  const segs = [];
  const add = (wps) => {
    for (let i = 0; i + 1 < wps.length; i += 1) segs.push([ wps[i], wps[i + 1] ]);
  };
  for (const f of flows) add(f.waypoints);
  for (const f of msgFlows) add(f.waypoints);
  for (const a of assoc) add(a.waypoints);
  const arts = [];
  for (const pls of places.values()) {
    for (const pl of pls) arts.push([ pl.x, pl.y, pl.art.w, pl.art.h ]);
  }
  let W = -Infinity, H = -Infinity;
  for (const b of boxes.values()) {
    if (b[0] + b[2] > W) W = b[0] + b[2];
    if (b[1] + b[3] > H) H = b[1] + b[3];
  }
  for (let i = 0; i < arts.length; i += 1) {
    const a = arts[i];
    if (a[0] + a[2] > W) W = a[0] + a[2];
    if (a[1] + a[3] > H) H = a[1] + a[3];
  }
  if (W === -Infinity) W = 0.0;
  if (H === -Infinity) H = 0.0;
  const boxIds = [];
  const boxF = new Float64Array(boxes.size * 4);
  let bk = 0;
  for (const [ id, b ] of boxes) {
    boxIds.push(id);
    boxF[bk] = b[0]; boxF[bk + 1] = b[1];
    boxF[bk + 2] = b[0] + b[2]; boxF[bk + 3] = b[1] + b[3];
    bk += 4;
  }
  const artF = new Float64Array(arts.length * 4);
  for (let i = 0; i < arts.length; i += 1) {
    const a = arts[i];
    artF[i * 4] = a[0]; artF[i * 4 + 1] = a[1];
    artF[i * 4 + 2] = a[0] + a[2]; artF[i * 4 + 3] = a[1] + a[3];
  }
  return {
    boxes, flows, msg_flows: msgFlows, assoc, places, segs, arts, W, H,
    segBox: segBoxes(segs), boxIds, boxF, artF,
  };
}

/** Подпись не находит места на чистой геометрии (шаг 8). */
export class LabelNoPlace extends Error {
  constructor(lab) {
    super('labels: no place for ' + lab.id + ' ' + JSON.stringify(lab.text));
    this.lab = lab;
  }
}

/**
 * Подписи на чистой геометрии: те же сбор и кандидаты шага 7 (`collectLabels`,
 * `candidates`); берётся первый валидный кандидат (без проверки «в сетке»).
 * Если ни один кандидат не валиден — `LabelNoPlace`: вызывающий
 * (`geometryGeo`) раздвигает полосу подписи и повторяет проход.
 */
export function placeLabelsGeo(diagram, items, geo, kinds = null) {
  const placed = new Map();
  const out = [];
  for (const lab of collectLabels(diagram, items, geo)) {
    if (kinds !== null && !kinds.includes(lab.kind)) continue;
    let chosen = null;
    for (const [ name, rect ] of candidates(lab, geo)) {
      const [ ok ] = valid(rect, geo, placed, false);
      if (ok) {
        chosen = [ name, rect ];
        break;
      }
    }
    if (chosen === null) throw new LabelNoPlace(lab);
    placed.set(lab.id, chosen[1]);
    out.push({
      kind: lab.kind, id: lab.id, text: lab.text, w: lab.w, h: lab.h,
      lines: lab.lines, rect: chosen[1], place: chosen[0],
    });
  }
  return out;
}

/** Протяжённость полосы по оси (0 — X, 1 — Y): max(конец) − min(начало). */
export function bandSpan(ids, boxes, axis) {
  if (!ids || !ids.length) return 0.0;
  const lo = Math.min(...ids.map(i => boxes.get(i)[axis]));
  const hi = Math.max(...ids.map(i => boxes.get(i)[axis] + boxes.get(i)[axis + 2]));
  return hi - lo;
}

/** Полоса, в которую попадает координата `value` (или ближайшая к ней). */
export function bandOfPoint(idsMap, boxes, axis, value) {
  let best = null;
  let bestDist = null;
  for (const [ k, ids ] of idsMap) {
    const lo = Math.min(...ids.map(i => boxes.get(i)[axis]));
    const hi = Math.max(...ids.map(i => boxes.get(i)[axis] + boxes.get(i)[axis + 2]));
    if (lo - EPS <= value && value <= hi + EPS) return k;
    const dist = value < lo ? lo - value : value - hi;
    if (bestDist === null || dist < bestDist) {
      best = k;
      bestDist = dist;
    }
  }
  return best;
}

/**
 * Раздвинуть полосу под подпись, которой не нашлось места (`LabelNoPlace`):
 * берётся первый кандидат подписи, его центр попадает в полосу — полоса
 * растёт до размера плашки, все следующие полосы сдвигаются. `granted` —
 * уже выданные размеры полос (`'h,<k>'` → размер). `null` — растить нечего.
 */
export function growLabelBand(lab, geo, boxes, cols, rows, granted) {
  const cand = candidates(lab, geo);
  if (!cand.length) return null;
  const rect = cand[0][1];
  const cx = rect[0] + rect[2] / 2.0;
  const cy = rect[1] + rect[3] / 2.0;
  const axes = [
    [ 0, 'h', cols, cx, lab.w ],
    [ 1, 'v', rows, cy, lab.h ],
  ];
  for (const [ axis, key, maps, value, need ] of axes) {
    if (!maps || !maps.size) continue;
    const k = bandOfPoint(maps, boxes, axis, value);
    if (k === null) continue;
    const span = Math.max(bandSpan(maps.get(k), boxes, axis),
      granted.get(key + ',' + k) || 0.0);
    if (need <= span + EPS) continue;
    const delta = need - span;
    granted.set(key + ',' + k, need);
    const out = new Map();
    for (const [ i, b ] of boxes) out.set(i, [ b[0], b[1], b[2], b[3] ]);
    for (const [ kk, ids ] of maps) {
      if (kk <= k) continue;
      for (const i of ids) out.get(i)[axis] += delta;
    }
    return out;
  }
  return null;
}

/**
 * Подписи шага 7 на геометрии `boxes` (чистые координаты): как
 * `placeLabelsGeo` — `[подписи, места артефактов]` или `null` (не находят
 * места). `kinds` — какие виды подписей ставить (`null` — все); `lines` —
 * считать ли трассы потоков сообщений и ассоциаций (они — препятствия).
 */
export function placeLabelsAt(diagram, items, fds, boxes, places0, boxes0, kinds = null, lines = true, flowsIn = null) {
  try {
    const places = moveArtifacts(places0, boxes0, boxes);
    // ломаные уже посчитаны вызывающим (проба maxValid): artRects и placeRects
    // сведены к одной арифметике — числа те же бит в бит
    const flows = flowsIn !== null && flowsIn !== undefined
      ? flowsIn
      : deriveGeo(fds, boxes, placeRects(places));
    let msg = [], assoc = [];
    if (lines) {
      msg = routeMessageFlows(diagram, boxes);
      assoc = associationLines(diagram, boxes, places, {
        avoid: msg.map(f => f.waypoints),
        nested: nestedBoxes(items, boxes),
      });
    }
    const geo = labelGeo(boxes, flows, msg, assoc, places);
    return [ placeLabelsGeo(diagram, items, geo, kinds), places ];
  } catch (error) {
    if (error instanceof LabelNoPlace) return null;
    throw error;
  }
}

/**
 * Размещаются ли подписи на геометрии `boxes` (шаг 8): линии тока заново,
 * при `lines` — потоки сообщений и ассоциации, затем `placeLabelsGeo`.
 * `LabelNoPlace` — подписи места нет.
 *
 * `options.laneGap` — зазор между содержимым соседних дорожек (`LANE_GAP`):
 * подписи элементов — часть содержимого дорожки (`laneBands`), поэтому сдвиг,
 * после которого плашка пересекает линию-разделитель дорожек, недопустим
 * (`laneGapOk`); `null` — дорожки не проверяются.
 */
export function labelsPlaceable(diagram, items, fds, boxes, places0, boxes0, options = {}) {
  const kinds = options.kinds || null;
  const lines = options.lines !== false;
  const laneGap = options.laneGap === undefined ? null : options.laneGap;
  const res = placeLabelsAt(diagram, items, fds, boxes, places0, boxes0,
    kinds, lines, options.flows || null);
  if (res === null) return false;
  const [ labels, places ] = res;
  if (laneGap !== null && !laneGapOk(items, boxes, places, labels, laneGap)) {
    return false;
  }
  return true;
}

/**
 * Финальная геометрия структуры по чистым координатам: линии тока, потоки
 * сообщений, ассоциации и подписи. Если подпись не находит места —
 * раздвигается её полоса (`growLabelBand`) и проход повторяется.
 */
export function geometryGeo(diagram, items, fds, boxes0, places0, baseBoxes, cols = null, rows = null, maxPasses = MAX_PASSES) {
  let boxes = new Map();
  for (const [ k, v ] of boxes0) boxes.set(k, [ v[0], v[1], v[2], v[3] ]);
  const granted = new Map();
  for (let pass = 0; pass < maxPasses; pass += 1) {
    const places = moveArtifacts(places0, baseBoxes, boxes);
    const flows = deriveGeo(fds, boxes, placeRects(places));
    const msg = routeMessageFlows(diagram, boxes);
    const assoc = associationLines(diagram, boxes, places, {
      avoid: msg.map(f => f.waypoints),
      nested: nestedBoxes(items, boxes),
      labels: nestedLabels(items, boxes),
    });
    const geo = labelGeo(boxes, flows, msg, assoc, places);
    let labels;
    try {
      labels = placeLabelsGeo(diagram, items, geo);
    } catch (error) {
      if (!(error instanceof LabelNoPlace)) throw error;
      const grown = growLabelBand(error.lab, geo, boxes, cols, rows, granted);
      if (grown === null) throw error;
      boxes = grown;
      continue;
    }
    return {
      boxes, flows, msg_flows: msg, assoc, places, labels,
    };
  }
  throw new Error('labels: no stabilization in ' + maxPasses + ' passes');
}
