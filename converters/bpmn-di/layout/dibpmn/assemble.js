// Сборка DI-слоя схемы: порт `pool_shapes`, `scheme_blocks`,
// `route_cross_message_flows`, `place_cross_message_labels`, `build_di_layer`.

import {
  BLACKBOX_H, CHAR_W, POOL_GAP, POOL_HEADER, POOL_LABEL_LINES, POOL_PAD,
} from './constants.js';
import { addStructureDi } from './convertDi.js';
import { poolParticipant } from './diagram.js';
import { contentBbox } from './frame.js';
import { candidates, valid } from './step07Labels.js';
import { laneBands } from './step08Bands.js';
import { messageRoute, nestedLabels } from './step06MessageFlows.js';
import { plateSize, wrapWords } from './textMetrics.js';

/** Прямоугольник в словарь `{ x, y, w, h }` со смещением (ox, oy). */
export function rectDict(rect, ox = 0.0, oy = 0.0) {
  return { x: rect[0] + ox, y: rect[1] + oy, w: rect[2], h: rect[3] };
}

/**
 * Длина имени участника вдоль высоты пула (полоса шапки пула).
 *
 * Имя участника рисуется в шапке пула повёрнутым на четверть оборота:
 * строки идут вдоль высоты пула, а поперёк шапки их помещается
 * `POOL_LABEL_LINES` строк (`POOL_HEADER / LINE_H`). Имя набивается в это
 * число строк жадно (слово не рвётся) при наименьшей ёмкости строки; длина —
 * самая длинная строка по метрике подписей шага 7 (`CHAR_W`).
 */
export function poolNameExtent(name) {
  const words = String(name === null || name === undefined ? '' : name)
    .split(/\s+/).filter(Boolean);
  if (!words.length) return 0.0;
  let cap = Math.max(...words.map(word => word.length));
  let lines = wrapWords(words, cap);
  while (lines.length > POOL_LABEL_LINES) {
    cap += 1;
    lines = wrapWords(words, cap);
  }
  return Math.max(...lines.map(line => line.length)) * CHAR_W;
}

/**
 * Рамки пула и дорожек структуры по её финальной раскладке:
 * `Map(id пула/дорожки → { x, y, w, h })`. Содержимое отстоит от линий пула и
 * дорожек на `POOL_PAD`, границы дорожек — по середине зазора.
 *
 * Процесс без дорожек (в `laneSet` нет ни одной дорожки — пул без дорожек):
 * дорожек в DI нет, но пул свою рамку получает — она вокруг содержимого с тем
 * же полем `POOL_PAD` и шапкой `POOL_HEADER` (роль у всех элементов одна — 1).
 *
 * Пул не ниже своего имени: имя участника рисуется в шапке пула
 * (`POOL_LABEL_LINES` строк вдоль высоты пула, `poolNameExtent`) — не
 * помещается по высоте, пул растёт вниз (содержимое остаётся вверху: поле
 * `POOL_PAD` со всех сторон, центрирования по вертикали нет).
 */
export function poolShapes(diagram, items, geom, processId = null) {
  const pid = processId === null ? diagram.processes[0] : processId;
  const lanes = diagram.lanes_by_process.get(pid) || [];
  const pool = poolParticipant(diagram, pid);
  if (!lanes.length && pool === null) return new Map();
  const roles = laneBands(items, geom.boxes, geom.places, geom.labels);
  const [ xs0, ys0, xs1, ys1 ] = contentBbox(geom);
  const n = lanes.length;
  const bands = [];
  for (let k = 1; k <= n; k += 1) {
    if (roles.has(k)) {
      bands.push(roles.get(k).slice());
    } else {                                      // пустая дорожка — нулевой высоты
      const edge = bands.length ? bands[bands.length - 1][1] : ys0;
      bands.push([ edge, edge ]);
    }
  }
  const bounds = [ ys0 - POOL_PAD ];
  for (let k = 0; k < n - 1; k += 1) {
    bounds.push((bands[k][1] + bands[k + 1][0]) / 2.0);
  }
  bounds.push(ys1 + POOL_PAD);
  if (pool !== null) {                            // пул не ниже своего имени
    const participant = diagram.participants.get(pool);
    const need = poolNameExtent(participant && participant.name) + 2 * POOL_PAD;
    bounds[bounds.length - 1] = Math.max(bounds[bounds.length - 1],
      bounds[0] + need);
  }
  const laneX = xs0 - POOL_PAD;
  const laneW = (xs1 - xs0) + 2 * POOL_PAD;
  const out = new Map();
  if (pool !== null) {
    out.set(pool, {
      x: laneX - POOL_HEADER, y: bounds[0],
      w: laneW + POOL_HEADER, h: bounds[bounds.length - 1] - bounds[0],
    });
  }
  lanes.forEach((lane, k) => {
    out.set(lane.id, {
      x: laneX, y: bounds[k], w: laneW, h: bounds[k + 1] - bounds[k],
    });
  });
  return out;
}

/**
 * Блоки схемы: процессы со своими раскладками и смещениями, их пулы и
 * дорожки — рамками, «чёрные ящики» — пустыми рамками. Порядок — порядок
 * участников collaboration, затем оставшиеся процессы.
 */
export function schemeBlocks(diagram, layoutFn) {
  const layouts = new Map();
  for (const pid of diagram.processes) layouts.set(pid, layoutFn(diagram, pid));

  const order = [];
  const used = new Set();
  for (const partId of diagram.participantOrder) {
    const part = diagram.participants.get(partId);
    const pref = part.processRef;
    if (pref && layouts.has(pref) && !used.has(pref)) {
      used.add(pref);
      order.push({ kind: 'process', process: pref, pool: partId });
    } else if (!pref || !layouts.has(pref)) {      // чёрный ящик (или чужой процесс)
      order.push({ kind: 'box', participant: partId });
    }
  }
  for (const pid of diagram.processes) {
    if (!used.has(pid)) order.push({ kind: 'process', process: pid, pool: null });
  }
  const single = order.length === 1 && order[0].kind === 'process';

  for (const b of order) {
    if (b.kind !== 'process') continue;
    const lay = layouts.get(b.process);
    b.layout = lay;
    const shapes = poolShapes(diagram, lay.items, lay.geom, b.process);
    b.shapesLocal = shapes;
    const pool = b.pool ? shapes.get(b.pool) : undefined;
    let frame;
    if (pool) {
      frame = pool;
    } else if (shapes.size) {                      // дорожки без пула
      const xs0 = Math.min(...[ ...shapes.values() ].map(r => r.x));
      const ys0 = Math.min(...[ ...shapes.values() ].map(r => r.y));
      const xs1 = Math.max(...[ ...shapes.values() ].map(r => r.x + r.w));
      const ys1 = Math.max(...[ ...shapes.values() ].map(r => r.y + r.h));
      frame = { x: xs0, y: ys0, w: xs1 - xs0, h: ys1 - ys0 };
    } else {                                       // без пула и дорожек — контент
      const [ x0, y0, x1, y1 ] = contentBbox(lay.geom);
      frame = { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
    }
    b.frameLocal = frame;
  }

  let pools = order
    .filter(b => b.kind === 'process' && b.pool && b.shapesLocal.has(b.pool))
    .map(b => b.frameLocal);
  if (!pools.length) {
    pools = order.filter(b => b.kind === 'process').map(b => b.frameLocal);
  }
  let big = null;
  for (const r of pools) {
    if (big === null || r.w * r.h > big.w * big.h) big = r;
  }
  const boxW = big ? big.w : 0.0;                 // ширина — по самому большому пулу
  const boxH = BLACKBOX_H;                        // высота — фиксированная

  let cursor = 0.0;
  for (const b of order) {
    if (b.kind === 'process') {
      const fr = b.frameLocal;
      if (single) {                                // одна структура — как есть
        b.ox = 0.0;
        b.oy = 0.0;
      } else {                                     // пулы — по левому краю схемы
        b.ox = -fr.x;
        b.oy = cursor - fr.y;
      }
      b.frame = { x: fr.x + b.ox, y: fr.y + b.oy, w: fr.w, h: fr.h };
      b.shapes = new Map();
      for (const [ sid, r ] of b.shapesLocal) {
        b.shapes.set(sid, { x: r.x + b.ox, y: r.y + b.oy, w: r.w, h: r.h });
      }
      cursor = b.frame.y + fr.h + POOL_GAP;
    } else {                                       // чёрный ящик — по левому краю
      b.rect = { x: 0.0, y: cursor, w: boxW, h: boxH };
      cursor += boxH + POOL_GAP;
    }
  }
  return order;
}

/**
 * Потоки сообщений между процессами и на пул: трассы в общей системе
 * координат. Элементы — боксы своих процессов, пулы и «чёрные ящики» —
 * рамки (конец линии, не препятствие). **Подписи процессов** (шаг 7 — они
 * уже расставлены, раньше этих линий) — мягкий коллидер: не препятствие, а
 * штраф за пересечение в обходе; подпись своего конца линии штрафа не даёт.
 * **Линии полос схемы** — границы дорожек и пулов — свободные оси обхода.
 * «Чёрный ящик» — конец без створа: линия падает на его рамку со стороны
 * элемента (прямая вертикаль, а пересекает она чужие элементы — обход).
 * Уже проложенные линии (потоки сообщений, линии тока и ассоциации) —
 * в `avoid`.
 */
export function routeCrossMessageFlows(diagram, blocks) {
  const boxes = new Map();
  const labels = [];
  const routed = [];
  const done = new Set();
  const gridX = new Set();
  const gridY = new Set();
  for (const b of blocks) {
    if (b.kind !== 'process') continue;
    const ox = b.ox, oy = b.oy;
    for (const [ eid, box ] of b.layout.geom.boxes) {
      boxes.set(eid, [ box[0] + ox, box[1] + oy, box[2], box[3] ]);
    }
    for (const lab of b.layout.geom.labels) {
      const r = lab.rect;
      labels.push([ String(lab.id), [ r[0] + ox, r[1] + oy, r[2], r[3] ] ]);
    }
    for (const [ lid, r ] of nestedLabels(b.layout.items, b.layout.geom.boxes)) {
      labels.push([ lid, [ r[0] + ox, r[1] + oy, r[2], r[3] ] ]);
    }
    for (const f of b.layout.geom.flows) {
      routed.push(f.waypoints.map(p => [ p[0] + ox, p[1] + oy ]));
    }
    for (const f of b.layout.geom.msg_flows) {
      done.add(f.id);
      routed.push(f.waypoints.map(p => [ p[0] + ox, p[1] + oy ]));
    }
    for (const f of b.layout.geom.assoc) {
      routed.push(f.waypoints.map(p => [ p[0] + ox, p[1] + oy ]));
    }
    for (const r of (b.shapes ? b.shapes.values() : [])) {   // пул и дорожки
      gridX.add(r.x);
      gridX.add(r.x + r.w);
      gridY.add(r.y);
      gridY.add(r.y + r.h);
      routed.push([ [ r.x, r.y ], [ r.x + r.w, r.y ],
        [ r.x + r.w, r.y + r.h ], [ r.x, r.y + r.h ], [ r.x, r.y ] ]);
    }
  }
  const pools = new Map();
  for (const b of blocks) {
    if (b.kind === 'process') {
      if (b.pool && b.shapes && b.shapes.has(b.pool)) {
        const r = b.shapes.get(b.pool);
        pools.set(b.pool, [ r.x, r.y, r.w, r.h ]);
      }
    } else {
      const r = b.rect;
      pools.set(b.participant, [ r.x, r.y, r.w, r.h ]);
      gridX.add(r.x);
      gridX.add(r.x + r.w);
      gridY.add(r.y);
      gridY.add(r.y + r.h);
      routed.push([ [ r.x, r.y ], [ r.x + r.w, r.y ],
        [ r.x + r.w, r.y + r.h ], [ r.x, r.y + r.h ], [ r.x, r.y ] ]);
    }
  }
  const out = [];
  const black = new Set(blocks.filter(b => b.kind === 'box').map(b => b.participant));
  const gx = [ ...gridX ];
  const gy = [ ...gridY ];
  for (const fid of diagram.messageOrder) {
    if (done.has(fid)) continue;
    const mf = diagram.message_flows.get(fid);
    const src = mf.source, tgt = mf.target;
    const view = new Map(boxes);
    if (pools.has(src)) view.set(src, pools.get(src));
    if (pools.has(tgt)) view.set(tgt, pools.get(tgt));
    if (!view.has(src) || !view.has(tgt)) continue;
    const labs = labels.filter(([ lid ]) => lid !== src && lid !== tgt)
      .map(([ , r ]) => r);
    const wps = messageRoute(src, tgt, view, {
      avoid: routed, drop: black, labels: labs, gridX: gx, gridY: gy,
    });
    routed.push(wps);
    out.push({
      id: fid, waypoints: wps, name: mf.name || '', source: src, target: tgt,
    });
  }
  return out;
}

/**
 * Подписи межпроцессных потоков сообщений: геометрия схемы целиком —
 * боксы, линии тока, потоки сообщений, ассоциации и артефакты всех процессов
 * (со смещениями), плюс уже расставленные подписи.
 */
export function placeCrossMessageLabels(diagram, blocks, cross) {
  const geo = { boxes: new Map(), segs: [], arts: [], W: 0.0, H: 0.0 };
  const placed = new Map();
  for (const b of blocks) {
    if (b.kind !== 'process') continue;
    const ox = b.ox, oy = b.oy;
    const geom = b.layout.geom;
    for (const [ eid, box ] of geom.boxes) {
      geo.boxes.set(eid, [ box[0] + ox, box[1] + oy, box[2], box[3] ]);
    }
    const addSegs = (wps) => {
      for (let i = 0; i + 1 < wps.length; i += 1) {
        geo.segs.push([ wps[i], wps[i + 1] ]);
      }
    };
    for (const f of geom.flows) {
      addSegs(f.waypoints.map(p => [ p[0] + ox, p[1] + oy ]));
    }
    for (const f of geom.msg_flows) {
      addSegs(f.waypoints.map(p => [ p[0] + ox, p[1] + oy ]));
    }
    for (const a of geom.assoc) {
      addSegs(a.waypoints.map(p => [ p[0] + ox, p[1] + oy ]));
    }
    for (const pls of geom.places.values()) {
      for (const pl of pls) {
        geo.arts.push([ pl.x + ox, pl.y + oy, pl.art.w, pl.art.h ]);
      }
    }
    for (const lab of geom.labels) {
      const r = lab.rect;
      placed.set(lab.id, [ r[0] + ox, r[1] + oy, r[2], r[3] ]);
    }
  }
  for (const f of cross) {
    for (let i = 0; i + 1 < f.waypoints.length; i += 1) {
      geo.segs.push([ f.waypoints[i], f.waypoints[i + 1] ]);
    }
  }
  const out = [];
  for (const f of cross) {
    const name = String(f.name || '').trim();
    if (!name) continue;
    const plate = plateSize(name);
    const lab = {
      kind: 'message', id: f.id, text: name,
      w: plate.w, h: plate.h, lines: plate.lines, waypoints: f.waypoints,
    };
    let chosen = null;
    for (const [ cname, rect ] of candidates(lab, geo)) {
      const [ ok ] = valid(rect, geo, placed, false);
      if (ok) {
        chosen = [ cname, rect ];
        break;
      }
    }
    if (chosen === null) {
      throw new Error('labels: no place for ' + f.id + ' ' + JSON.stringify(name));
    }
    placed.set(f.id, chosen[1]);
    out.push({
      kind: 'message', id: f.id, text: name,
      w: plate.w, h: plate.h, lines: plate.lines,
      rect: chosen[1], place: chosen[0],
    });
  }
  return out;
}

/**
 * DI-словарь по блокам схемы: `{ shapes: Map, edges: Map }`.
 *
 * `shapes` — фигуры: элементы (боксы) и подписи, рамки групп, артефакты
 * (форма и подпись), пул и дорожки; `edges` — рёбра: линии тока, потоки
 * сообщений (внутри процессов и межпроцессные), ассоциации и их подписи.
 * Подпроцессы — рекурсивно (`addStructureDi`).
 */
export function buildDiLayer(diagram, blocks) {
  const shapes = new Map();
  const edges = new Map();
  for (const b of blocks) {
    if (b.kind === 'process') {
      addStructureDi(b.layout, b.ox, b.oy, shapes, edges);
      for (const [ sid, r ] of b.shapes) {
        shapes.set(sid, { x: r.x, y: r.y, w: r.w, h: r.h });
      }
    } else {                                       // чёрный ящик — пустая рамка
      const r = b.rect;
      shapes.set(b.participant, { x: r.x, y: r.y, w: r.w, h: r.h });
    }
  }
  const cross = routeCrossMessageFlows(diagram, blocks);
  for (const f of cross) {
    edges.set(f.id, { waypoints: f.waypoints.map(p => [ p[0], p[1] ]) });
  }
  for (const lab of placeCrossMessageLabels(diagram, blocks, cross)) {
    const edge = edges.get(lab.id);
    if (edge) edge.label = rectDict(lab.rect);
  }
  return { shapes, edges };
}
