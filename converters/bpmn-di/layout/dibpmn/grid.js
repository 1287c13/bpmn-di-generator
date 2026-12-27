// Шаги 2–3 порта: сеть (столбцы «шаг × ветка» × строки «роль × ветка»),
// размеры и размещение элементов — `class Grid`, `build_network`,
// `placement_order`, `offsets`, `place`, `element_center`, `element_box`,
// `attach_box`, `item_boxes`, `grid_coords` исходника.

import {
  BOUNDARY_INSET, CORRIDOR_MIN, GROUP_PAD,
} from './constants.js';
import { requiredCell, ringThickness } from './ring.js';
import {
  assignRoles, elementArtifacts, elementGroups, elementSize,
} from './sizes.js';
import {
  assignBranches, assignSteps, structureElements,
} from './step01Branches.js';

/** Сеть структуры: столбцы (шаг, ветка) × строки (роль, ветка). */
export class Grid {
  constructor(nSteps, nBranches, nRoles) {
    this.nSteps = nSteps;
    this.nBranches = nBranches;
    this.nRoles = nRoles;
    this.cols = [];
    for (let s = 1; s <= nSteps; s += 1) {
      for (let b = 1; b <= nBranches; b += 1) this.cols.push([ s, b ]);
    }
    this.rows = [];
    for (let r = 1; r <= nRoles; r += 1) {
      for (let b = 1; b <= nBranches; b += 1) this.rows.push([ r, b ]);
    }
    this.colIndex = new Map(this.cols.map((key, i) => [ key.join(','), i ]));
    this.rowIndex = new Map(this.rows.map((key, i) => [ key.join(','), i ]));
    this.widths = new Array(this.cols.length).fill(CORRIDOR_MIN);
    this.heights = new Array(this.rows.length).fill(CORRIDOR_MIN);
  }

  /** Индексы (столбец, строка) слота элемента: ячейка (b, b) тайла. */
  slot(step, branch, role) {
    return [
      this.colIndex.get(step + ',' + branch),
      this.rowIndex.get(role + ',' + branch),
    ];
  }
}

/**
 * Сеть структуры: элементы с позициями (ветка/шаг/роль/размер) и сетка.
 * Координаты и размеры ячеек пока базовые — сетка получает размеры по мере
 * размещения (`place`). `spId` — id процесса или подпроцесса.
 */
export function buildNetwork(diagram, spId, layoutStructure, subprocessSize) {
  let id = spId;
  if (id === null || id === undefined) id = diagram.processes[0];
  const isProcess = diagram.processes.includes(id);
  const elems = structureElements(diagram, id);
  const branch = assignBranches(diagram, elems);
  const step = assignSteps(diagram, elems);
  const roles = isProcess
    ? assignRoles(diagram, elems, branch)
    : new Map(elems.map(eid => [ eid, 1 ]));      // подпроцесс — одна роль
  const artifacts = elementArtifacts(diagram, elems);
  const groups = elementGroups(diagram, elems);

  const items = [];
  elems.forEach((eid, xmlIdx) => {
    const size = elementSize(diagram, eid, layoutStructure, subprocessSize);
    let label = size.label === undefined ? null : size.label;
    if (label !== null) label = { ...label, text: diagram.nodes.get(eid).name };
    const arts = artifacts.get(eid) || [];
    const grps = groups.get(eid) || [];
    const ring = ringThickness(arts, grps.map(() => GROUP_PAD));
    items.push({
      id: eid,
      tag: diagram.nodes.get(eid).tag,
      attached: diagram.nodes.get(eid).attached,
      branch: branch.get(eid),
      step: step.get(eid),
      role: roles.get(eid),
      w: size.w,
      h: size.h,                                   // габарит = форма (шаг 3)
      shape: size.shape,
      label,
      ring,
      artifacts: arts,
      groups: grps,                                // группы элемента (рамка)
      xml_idx: xmlIdx,
      layout: size.layout || null,                 // раскладка структуры подпроцесса
    });
  });

  // пустая структура (процесс/подпроцесс без элементов) — законный случай
  let nBranches = 0, nSteps = 0, maxRole = 0;
  for (const it of items) {
    nBranches = Math.max(nBranches, it.branch);
    nSteps = Math.max(nSteps, it.step);
    maxRole = Math.max(maxRole, it.role);
  }
  const lanes = diagram.lanes_by_process.get(id) || [];
  const nRoles = isProcess ? (lanes.length || maxRole) : 1;
  return { grid: new Grid(nSteps, nBranches, nRoles), items };
}

/** Порядок постановки: по шагам, внутри шага — по номерам веток. */
const __orderCache = new WeakMap();

export function placementOrder(items) {
  let out = __orderCache.get(items);
  if (out === undefined) {
    out = items.slice().sort((a, b) =>
      (a.step - b.step) || (a.branch - b.branch) ||
      (a.role - b.role) || (a.xml_idx - b.xml_idx));
    __orderCache.set(items, out);
  }
  return out;
}

/** Накопленные координаты границ ячеек: `sizes.length + 1` значений. */
export function offsets(sizes) {
  const out = [ 0.0 ];
  for (const size of sizes) out.push(out[out.length - 1] + size);
  return out;
}

/**
 * Новая геометрия сетки после постановки элемента (без мутации `grid`).
 * Пограничное событие своей ячейки не занимает — место в сетке не растит.
 */
export function place(grid, item, widths = null, heights = null) {
  const w = (widths === null ? grid.widths : widths).slice();
  const h = (heights === null ? grid.heights : heights).slice();
  if (item.attached) return [ w, h ];
  const [ ci, ri ] = grid.slot(item.step, item.branch, item.role);
  const [ reqW, reqH ] = requiredCell(item);
  w[ci] = Math.max(w[ci], reqW);
  h[ri] = Math.max(h[ri], reqH);
  return [ w, h ];
}

/** Центр ячейки слота: центр габарита = центр формы элемента. */
export function elementCenter(widths, heights, colIdx, rowIdx) {
  const xs = offsets(widths);
  const ys = offsets(heights);
  return [
    (xs[colIdx] + xs[colIdx + 1]) / 2,
    (ys[rowIdx] + ys[rowIdx + 1]) / 2,
  ];
}

/** Габарит элемента `[x, y, w, h]`: центр — центр его ячейки-слота. */
export function elementBox(it, grid, widths, heights) {
  const [ ci, ri ] = grid.slot(it.step, it.branch, it.role);
  const [ cx, cy ] = elementCenter(widths, heights, ci, ri);
  return [ cx - it.w / 2.0, cy - it.h / 2.0, it.w, it.h ];
}

/**
 * Место граничного события в ряду граничных событий своего хозяина:
 * `Map(id события → [номер, всего])`. Номер — порядок объявления (порядок
 * items = порядок XML); у хозяина с одним граничным событием — `[0, 1]`.
 * Несколько граничных событий одного хозяина разводятся по его нижней
 * стороне равномерно (`attachBox`).
 */
const __slotCache = new WeakMap();

export function boundarySlots(items) {
  let out = __slotCache.get(items);
  if (out !== undefined) return out;
  const total = new Map();
  for (const it of items) {
    if (it.attached) total.set(it.attached, (total.get(it.attached) || 0) + 1);
  }
  const seen = new Map();
  out = new Map();
  for (const it of items) {
    if (it.attached) {
      const slot = seen.get(it.attached) || 0;
      seen.set(it.attached, slot + 1);
      out.set(it.id, [ slot, total.get(it.attached) ]);
    }
  }
  __slotCache.set(items, out);
  return out;
}

/**
 * Габарит пограничного события: центр — на нижней стороне хозяина.
 * Один граничный — в `BOUNDARY_INSET` от его правого угла; несколько
 * граничных событий одного хозяина — равномерно по нижней стороне: первое
 * (порядок XML) у правого угла, последнее — у левого (тот же
 * `BOUNDARY_INSET`), остальные на равных интервалах. Своей ячейки нет.
 */
export function attachBox(hostBox, w, h, slot = 0, count = 1) {
  const [ hx, hy, hw, hh ] = hostBox;
  let cx;
  if (count > 1) {
    const span = hw - 2.0 * BOUNDARY_INSET;
    cx = hx + hw - BOUNDARY_INSET - slot * span / (count - 1);
  } else {
    cx = hx + hw - BOUNDARY_INSET;
  }
  const cy = hy + hh;
  return [ cx - w / 2.0, cy - h / 2.0, w, h ];
}

/** Габариты элементов структуры: обычный — центр слота, boundary — у хозяина. */
export function itemBoxes(items, grid, widths, heights) {
  const boxes = new Map();
  for (const it of items) {
    if (!it.attached) boxes.set(it.id, elementBox(it, grid, widths, heights));
  }
  let slots = null;
  for (const it of items) {
    if (it.attached) {
      if (slots === null) slots = boundarySlots(items);
      const [ slot, count ] = slots.get(it.id);
      boxes.set(it.id, attachBox(boxes.get(it.attached), it.w, it.h, slot, count));
    }
  }
  return boxes;
}

/** c, r — номера столбца и строки сетки (1-based), как в прототипе. */
export function gridCoords(grid, it) {
  return [
    grid.colIndex.get(it.step + ',' + it.branch) + 1,
    grid.rowIndex.get(it.role + ',' + it.branch) + 1,
  ];
}
