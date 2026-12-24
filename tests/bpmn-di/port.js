// РџСЂРѕРіРѕРЅ РїРѕСЂС‚Р° РїРѕ РјРѕРґРµР»Рё (С„РёРєСЃС‚СѓСЂРµ) вЂ” РґР»СЏ СЃРІРµСЂРєРё СЃ РїСЂРѕС‚РѕС‚РёРїРѕРј.
//
// РџРѕРІС‚РѕСЂСЏРµС‚ РѕСЂРєРµСЃС‚СЂРѕРІРєСѓ `layout_structure` С€Р°РіРѕРІ 1вЂ“5 Рё РѕС‚РґР°С‘С‚ С‚Сѓ Р¶Рµ РіРµРѕРјРµС‚СЂРёСЋ,
// С‡С‚Рѕ РїРµС‡Р°С‚Р°РµС‚ `tests/bpmn-di/reference.py`.

import { buildDiagram } from '../../converters/bpmn-di/layout/dibpmn/diagram.js';
import { BpmnDiLayoutGenerator } from '../../converters/bpmn-di/layout/dibpmn/BpmnDiLayoutGenerator.js';
import {
  buildNetwork, place, placementOrder,
} from '../../converters/bpmn-di/layout/dibpmn/grid.js';
import { subprocessSize } from '../../converters/bpmn-di/layout/dibpmn/frame.js';
import { layoutStructure } from '../../converters/bpmn-di/layout/dibpmn/structure.js';
import {
  resolveArtifacts, routeSequenceFlows,
} from '../../converters/bpmn-di/layout/dibpmn/step04Flows.js';
import {
  buildState, compress, deriveGrid,
} from '../../converters/bpmn-di/layout/dibpmn/step05Compress.js';
import { geometry, placeLabels } from '../../converters/bpmn-di/layout/dibpmn/step07Labels.js';

function placessToJson(places) {
  const out = {};
  for (const [ id, pls ] of places) {
    out[id] = pls.map(pl => ({
      art: pl.art.id, x: pl.x, y: pl.y, w: pl.art.w, h: pl.art.h,
    }));
  }
  return out;
}

export function runModel(model) {
  const diagram = buildDiagram(model);
  const spId = diagram.processes[0];
  const { grid, items } = buildNetwork(diagram, spId, layoutStructure, subprocessSize);

  let widths = grid.widths.slice();
  let heights = grid.heights.slice();
  for (const item of placementOrder(items)) {
    [ widths, heights ] = place(grid, item, widths, heights);
  }
  const flows = routeSequenceFlows(diagram, grid, items, widths, heights);
  const state0 = buildState(grid, items, diagram, flows, widths, heights);
  const { state } = compress(state0);
  const [ boxes, flowsAfter ] = deriveGrid(state);
  const flowMap = new Map(flowsAfter.map(f => [ f.id, f ]));
  const places = resolveArtifacts(grid, items, state.widths, state.heights,
    flowMap, state.pos);

  const pos = {};
  for (const [ id, cell ] of state.pos) pos[id] = [ cell[0], cell[1] ];
  const boxMap = {};
  for (const [ id, b ] of boxes) boxMap[id] = [ b[0], b[1], b[2], b[3] ];

  return {
    items: items.map(it => ({
      id: it.id, tag: it.tag, branch: it.branch, step: it.step, role: it.role,
      w: it.w, h: it.h, ring: it.ring, attached: it.attached || null,
    })),
    grid: { widths: state0.widths, heights: state0.heights,
            cols: grid.cols, rows: grid.rows },
    placed: { widths, heights },
    flows: [ ...flows.values() ].map(f => ({
      id: f.id, type: f.type, waypoints: f.waypoints,
    })),
    state: { widths: state.widths, heights: state.heights, pos },
    boxes: boxMap,
    flows_after: flowsAfter.map(f => ({
      id: f.id, type: f.type, waypoints: f.waypoints,
    })),
    places: placessToJson(places),
  };
}

/** Отладка шага 7: состояние сетки до/после подписей по процессу `spId`. */
export function debugStep7(model, spId) {
  const diagram = buildDiagram(model);
  const { grid, items } = buildNetwork(diagram, spId, layoutStructure, subprocessSize);
  let widths = grid.widths.slice();
  let heights = grid.heights.slice();
  for (const item of placementOrder(items)) {
    [ widths, heights ] = place(grid, item, widths, heights);
  }
  const flows = routeSequenceFlows(diagram, grid, items, widths, heights);
  const state0 = buildState(grid, items, diagram, flows, widths, heights);
  const { state: stateC } = compress(state0);
  const out = {
    placed: { widths, heights },
    compressed: { widths: stateC.widths, heights: stateC.heights },
    items: items.map(it => ({
      id: it.id, tag: it.tag, w: it.w, h: it.h, ring: it.ring,
      branch: it.branch, step: it.step, role: it.role,
      arts: (it.artifacts || []).map(a => ({ id: a.id, w: a.w, h: a.h })),
      groups: (it.groups || []).map(g => g.id),
    })),
  };
  try {
    const placed = placeLabels(stateC, diagram, grid, items, { geometry });
    out.after = { widths: placed.state.widths, heights: placed.state.heights };
    out.labels = placed.labels.map(l => ({
      kind: l.kind, id: l.id, rect: l.rect, place: l.place,
    }));
  } catch (error) {
    out.error = String(error && error.message || error);
  }
  return out;
}

/** Итоговый DI-словарь порта по модели — та же форма, что у прототипа. */
export function runDi(model) {
  new BpmnDiLayoutGenerator(model, {}).generate();
  const shapes = {};
  const edges = {};

  const putShape = (id, bounds, labelPos) => {
    if (!bounds) return;
    const shape = { x: bounds.x, y: bounds.y, w: bounds.width, h: bounds.height };
    if (labelPos) {
      shape.label = {
        x: labelPos.x, y: labelPos.y, w: labelPos.width, h: labelPos.height,
      };
    }
    shapes[id] = shape;
  };
  const putEdge = (id, flow) => {
    if (!flow || !flow.waypoints) return;
    const edge = {
      waypoints: flow.waypoints.map(p => [ p[0], p[1] ]),
    };
    if (flow.labelPos) {
      edge.label = {
        x: flow.labelPos.x, y: flow.labelPos.y,
        w: flow.labelPos.width, h: flow.labelPos.height,
      };
    }
    edges[id] = edge;
  };
  const walk = (nodes) => {
    for (const node of nodes || []) {
      putShape(node.id, node.bounds, node.labelPos);
      for (const flow of node.sequenceFlows || []) putEdge(flow.id, flow);
      for (const assoc of node.dataInputAssocs || []) putEdge(assoc.id, assoc);
      for (const assoc of node.dataOutputAssocs || []) putEdge(assoc.id, assoc);
      walk(node.children);
    }
  };

  for (const process of model.processes || []) {
    for (const lane of process.lanes || []) putShape(lane.id, lane.bounds, null);
    walk(process.flowNodes);
    for (const flow of process.sequenceFlows || []) putEdge(flow.id, flow);
    for (const assoc of process.associations || []) putEdge(assoc.id, assoc);
    for (const ref of process.dataObjectRefs || []) putShape(ref.id, ref.bounds, ref.labelPos);
    for (const ref of process.dataStores || []) putShape(ref.id, ref.bounds, ref.labelPos);
    for (const group of process.groups || []) putShape(group.id, group.bounds, group.labelPos);
  }
  const collab = model.collaboration;
  if (collab) {
    for (const participant of collab.participants || []) {
      putShape(participant.id, participant.bounds, null);
    }
    for (const ta of collab.textAnnotations || []) putShape(ta.id, ta.bounds, ta.labelPos);
    for (const assoc of collab.associations || []) putEdge(assoc.id, assoc);
    for (const flow of collab.messageFlows || []) putEdge(flow.id, flow);
  }
  return { shapes, edges };
}

/** Прогон генератора (контракт раскладки): геометрия пишется в модель. */
export function runGenerator(model) {
  new BpmnDiLayoutGenerator(model, {}).generate();
  const nodes = [];
  const flows = [];
  const walk = (list) => {
    for (const node of list || []) {
      nodes.push({
        id: node.id,
        bounds: node.bounds || null,
        labelPos: node.labelPos || null,
      });
      walk(node.children);
    }
  };
  for (const process of model.processes || []) {
    walk(process.flowNodes);
    for (const flow of process.sequenceFlows || []) {
      flows.push({ id: flow.id, waypoints: flow.waypoints || null });
    }
  }
  return { nodes, flows };
}
