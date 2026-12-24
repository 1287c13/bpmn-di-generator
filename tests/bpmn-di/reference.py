"""Эталон порта: модель yarbp из .bpmn + геометрия шагов 1–5 из прототипа.

Скрипт готовит фикстуры для сверки порта (`converters/bpmn-di/layout/dibpmn`)
с прототипом `bpmn-di-generator.py`:

    python tests/bpmn-di/reference.py examples/2/2.bpmn

печатает JSON: `model` — модель в форме `BpmnDefinitions` (её строит в yarbp
`shared/bpmnModel/buildModel.js`; здесь она собирается из XML) и `reference` —
геометрия шагов 1–5, посчитанная самим прототипом.
"""

import importlib.util
import json
import os
import sys
import xml.etree.ElementTree as ElementTree

NS = {
    'bpmn': 'http://www.omg.org/spec/BPMN/20100524/MODEL',
    'bpmndi': 'http://www.omg.org/spec/BPMN/20100524/DI',
    'dc': 'http://www.omg.org/spec/DD/20100524/DC',
    'di': 'http://www.omg.org/spec/DD/20100524/DI',
}

CONTAINER_TAGS = {'subProcess', 'transaction', 'adHocSubProcess'}
FLOW_NODE_TAGS = {
    'startEvent', 'endEvent', 'task', 'userTask', 'serviceTask', 'scriptTask',
    'businessRuleTask', 'manualTask', 'sendTask', 'receiveTask',
    'callActivity', 'subProcess', 'transaction', 'adHocSubProcess',
    'exclusiveGateway', 'parallelGateway', 'inclusiveGateway',
    'eventBasedGateway', 'complexGateway', 'intermediateCatchEvent',
    'intermediateThrowEvent', 'boundaryEvent', 'implicitThrowEvent',
}

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROTO = os.path.join(ROOT, 'bpmn-di-generator.py')


def load_prototype():
    spec = importlib.util.spec_from_file_location('bdi', PROTO)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _local(tag):
    return tag.split('}')[-1]


def _flow_refs(node, name):
    return [r.text.strip() for r in node.findall('bpmn:%s' % name, NS) if r.text]


def _di_shapes(root):
    shapes = {}
    for el in root.iter():
        if _local(el.tag) != 'BPMNShape':
            continue
        ref = el.get('bpmnElement')
        bounds = el.find('dc:Bounds', NS)
        if bounds is None or ref is None:
            continue
        size = {
            'width': float(bounds.get('width')),
            'height': float(bounds.get('height')),
        }
        expanded = el.get('isExpanded')
        if expanded is not None:
            size['isExpanded'] = expanded
        shapes[ref] = size
    return shapes


def _event_definitions(node):
    out = []
    for child in node:
        tag = _local(child.tag)
        if not tag.endswith('EventDefinition'):
            continue
        body = {}
        if tag == 'linkEventDefinition':
            body['linkName'] = child.get('name') or ''
        out.append({'definition': tag, 'body': body})
    return out


def _data_assocs(node):
    """Привязки данными активности: (dataInputAssocs, dataOutputAssocs).

    `dataInputAssociation` — артефакт-источник (`sourceRef`), приёмник — сам
    элемент; `dataOutputAssociation` — артефакт-адресат (`targetRef`).
    """
    inputs, outputs = [], []
    for child in node:
        tag = _local(child.tag)
        if tag == 'dataInputAssociation':
            src = child.findtext('bpmn:sourceRef', default=None, namespaces=NS)
            if src:
                inputs.append({'id': child.get('id'),
                               'sourceRef': src.strip(),
                               'name': child.get('name') or None})
        elif tag == 'dataOutputAssociation':
            tgt = child.findtext('bpmn:targetRef', default=None, namespaces=NS)
            if tgt:
                outputs.append({'id': child.get('id'),
                                'targetRef': tgt.strip(),
                                'name': child.get('name') or None})
    return inputs, outputs


def _parse_flownodes(container, shapes):
    """Узлы контейнера (процесса/подпроцесса) рекурсивно, с их связями."""
    nodes = []
    for child in container:
        tag = _local(child.tag)
        if tag not in FLOW_NODE_TAGS:
            continue
        node = {
            'id': child.get('id'),
            'tag': tag,
            'name': child.get('name') or '',
            'incoming': _flow_refs(child, 'incoming'),
            'outgoing': _flow_refs(child, 'outgoing'),
            'attachedToRef': child.get('attachedToRef'),
            'eventDefinitions': _event_definitions(child),
            'triggeredByEvent': (child.get('triggeredByEvent') or '').lower() == 'true',
            'isExpanded': None,
            'laneId': None,
            'children': [],
            'sequenceFlows': [],
            'dataInputAssocs': [],
            'dataOutputAssocs': [],
            'bounds': shapes.get(child.get('id')),
        }
        node['dataInputAssocs'], node['dataOutputAssocs'] = _data_assocs(child)
        node['categories'] = [r.text.strip() for r in child.findall(
            'bpmn:categoryValueRef', NS) if r.text]
        if child.get('isExpanded') is not None:
            node['isExpanded'] = child.get('isExpanded') != 'false'
        # Свёрнутость контейнера в bpmn.io живёт в DI (`BPMNShape
        # isExpanded="false"`), а не в самом элементе — прототип читает её
        # оттуда же (`is_collapsed`).
        expanded = (shapes.get(child.get('id')) or {}).get('isExpanded')
        if expanded is not None:
            node['isExpanded'] = expanded != 'false'
        if tag in CONTAINER_TAGS:
            node['children'], node['sequenceFlows'] = _parse_flownodes(child, shapes)
        nodes.append(node)
    flows = []
    for child in container:
        if _local(child.tag) == 'sequenceFlow':
            flows.append({
                'id': child.get('id'),
                'sourceRef': child.get('sourceRef'),
                'targetRef': child.get('targetRef'),
                'name': child.get('name') or None,
            })
    return nodes, flows


def _iter_nodes(nodes):
    for node in nodes:
        yield node
        for child in _iter_nodes(node.get('children') or []):
            yield child


def _collect_groups(root, processes):
    """Группы и категории: `<bpmn:group categoryValueRef>` + значения категорий.

    В модели yarbp у группы список владельцев (`owners`) — узлы с тем же
    `<bpmn:categoryValueRef>`; имя группы — значение категории. Группа лежит в
    процессе своих владельцев.
    """
    categories = {}
    for el in root.iter():
        if _local(el.tag) == 'categoryValue' and el.get('id'):
            categories[el.get('id')] = el.get('value') or ''
    for el in root.iter():
        if _local(el.tag) != 'group':
            continue
        gid = el.get('id')
        if not gid:
            continue
        category = el.get('categoryValueRef')
        name = el.get('name') or categories.get(category, '')
        for process in processes:
            owners = [node['id'] for node in _iter_nodes(process['flowNodes'])
                      if category in (node.get('categories') or [])]
            if owners:
                process['groups'].append({
                    'id': gid, 'name': name, 'owners': owners,
                })


def build_model(path):
    """Модель в форме `BpmnDefinitions` из `.bpmn`-файла."""
    root = ElementTree.parse(path).getroot()
    shapes = _di_shapes(root)
    processes = []
    process_annotations = []
    for proc in root.findall('bpmn:process', NS):
        lanes = []
        for lane in proc.findall('.//bpmn:lane', NS):
            lanes.append({
                'id': lane.get('id'),
                'name': lane.get('name') or '',
                'flowNodeRefs': [r.text.strip() for r in lane.findall(
                    'bpmn:flowNodeRef', NS) if r.text],
                'bounds': shapes.get(lane.get('id')),
            })
        lane_of = {}
        for lane in lanes:
            for ref in lane['flowNodeRefs']:
                lane_of[ref] = lane['id']
        nodes, flows = _parse_flownodes(proc, shapes)

        def stamp(items):
            for node in items:
                node['laneId'] = lane_of.get(node['id'])
                stamp(node['children'])
        stamp(nodes)

        artifacts, data_objects, data_stores, associations = [], [], [], []
        annotations = []
        # Артефакты и ассоциации — на любой глубине процесса (в подпроцессах
        # тоже): прототип обходит контейнеры рекурсивно, модель yarbp держит
        # их на процессе.
        for child in list(proc.iter())[1:]:
            tag = _local(child.tag)
            if tag == 'textAnnotation':
                text_el = child.find('bpmn:text', NS)
                annotations.append({
                    'id': child.get('id'),
                    'text': (text_el.text or '') if text_el is not None else '',
                    'bounds': shapes.get(child.get('id')),
                })
            elif tag == 'dataObjectReference':
                artifacts.append({
                    'id': child.get('id'),
                    'name': child.get('name') or '',
                    'bounds': shapes.get(child.get('id')),
                })
            elif tag == 'dataObject':
                data_objects.append({'id': child.get('id'),
                                     'name': child.get('name') or ''})
            elif tag == 'dataStoreReference':
                data_stores.append({
                    'id': child.get('id'),
                    'name': child.get('name') or '',
                    'bounds': shapes.get(child.get('id')),
                })
            elif tag == 'association':
                associations.append({
                    'id': child.get('id'),
                    'name': child.get('name') or '',
                    'sourceRef': child.get('sourceRef'),
                    'targetRef': child.get('targetRef'),
                })
        processes.append({
            'id': proc.get('id'),
            'name': proc.get('name') or None,
            'lanes': lanes,
            'flowNodes': nodes,
            'sequenceFlows': flows,
            'dataObjects': data_objects,
            'dataObjectRefs': artifacts,
            'dataStores': data_stores,
            'groups': [],
            'associations': associations,
        })
        process_annotations.append(annotations)

    collaboration = None
    colls = root.findall('bpmn:collaboration', NS)
    if colls:
        coll = colls[0]
        participants, message_flows, annotations, associations = [], [], [], []
        for child in coll:
            tag = _local(child.tag)
            if tag == 'participant':
                participants.append({
                    'id': child.get('id'),
                    'name': child.get('name') or '',
                    'processRef': child.get('processRef'),
                })
            elif tag == 'messageFlow':
                message_flows.append({
                    'id': child.get('id'),
                    'name': child.get('name') or '',
                    'sourceRef': child.get('sourceRef'),
                    'targetRef': child.get('targetRef'),
                })
            elif tag == 'textAnnotation':
                text_el = child.find('bpmn:text', NS)
                annotations.append({
                    'id': child.get('id'),
                    'text': (text_el.text or '') if text_el is not None else '',
                    'bounds': shapes.get(child.get('id')),
                })
            elif tag == 'association':
                associations.append({
                    'id': child.get('id'),
                    'name': child.get('name') or '',
                    'sourceRef': child.get('sourceRef'),
                    'targetRef': child.get('targetRef'),
                })
        collaboration = {
            'id': coll.get('id'),
            'participants': participants,
            'messageFlows': message_flows,
            'textAnnotations': annotations,
            'associations': associations,
        }

    # Сноски процессов в модели yarbp живут в collaboration
    # (`buildModel` переносит `process._pendingArtifacts.textAnnotations`).
    _collect_groups(root, processes)

    # Сноски процессов в модели yarbp живут в collaboration
    # (`buildModel` переносит `process._pendingArtifacts.textAnnotations`).
    moved = [item for items in process_annotations for item in items]
    if moved:
        if collaboration is None:
            collaboration = {'id': None, 'participants': [], 'messageFlows': [],
                             'textAnnotations': [], 'associations': []}
        collaboration['textAnnotations'] = moved + collaboration['textAnnotations']

    return {'id': root.get('id'), 'processes': processes,
            'collaboration': collaboration}


def reference(path):
    """Геометрия шагов 1–5 первого процесса по прототипу."""
    bdi = load_prototype()
    diagram = bdi.Diagram(path=path)
    sp_id = diagram.processes[0]
    grid, items = bdi.build_network(diagram, sp_id)
    widths, heights = list(grid.widths), list(grid.heights)
    for item in bdi.placement_order(items):
        widths, heights = bdi.place(grid, item, widths, heights)
    flows = bdi.route_sequence_flows(diagram, grid, items, widths, heights)
    state0 = bdi.build_state(grid, items, diagram, flows, widths, heights)
    state_c, _log5 = bdi.compress(state0)
    boxes, flows_after = bdi.derive_grid(state_c)
    flow_map = {f['id']: f for f in flows_after}
    places = bdi.resolve_artifacts(grid, items, state_c['widths'],
                                   state_c['heights'], flow_map,
                                   slots=state_c['pos'])
    return {
        'items': [{
            'id': it['id'], 'tag': it['tag'], 'branch': it['branch'],
            'step': it['step'], 'role': it['role'], 'w': it['w'], 'h': it['h'],
            'ring': it['ring'], 'attached': it.get('attached'),
        } for it in items],
        'grid': {'widths': state0['widths'], 'heights': state0['heights'],
                 'cols': [list(c) for c in grid.cols],
                 'rows': [list(r) for r in grid.rows]},
        'placed': {'widths': widths, 'heights': heights},
        'flows': [{'id': f['id'], 'type': f['type'],
                   'waypoints': f['waypoints']} for f in flows.values()],
        'state': {
            'widths': state_c['widths'], 'heights': state_c['heights'],
            'pos': {k: list(v) for k, v in state_c['pos'].items()},
        },
        'boxes': {k: list(v) for k, v in boxes.items()},
        'flows_after': [{'id': f['id'], 'type': f['type'],
                         'waypoints': f['waypoints']} for f in flows_after],
        'places': {k: [{'art': pl['art']['id'], 'x': pl['x'], 'y': pl['y'],
                        'w': pl['art']['w'], 'h': pl['art']['h']}
                       for pl in v] for k, v in places.items()},
    }


def di_layer(path):
    """Итоговый DI-словарь прототипа: `{'shapes': {...}, 'edges': {...}}`.

    Его отдаёт `BpmnLayoutGenerator.generate_di_layer` — то, что прототип
    переписывает в DI-слой `.bpmn`. Эталон «пиксель в пиксель» для порта.
    """
    import io
    bdi = load_prototype()
    xml = io.open(path, encoding='utf-8').read()
    return bdi.BpmnLayoutGenerator().generate_di_layer(xml)


def main():
    if len(sys.argv) < 2:
        print('usage: reference.py <file.bpmn> [out.json]')
        return 2
    path = sys.argv[1]
    payload = {
        'model': build_model(path),
        'reference': reference(path),
        'di': di_layer(path),
    }
    text = json.dumps(payload, ensure_ascii=False)
    if len(sys.argv) > 2:
        import io
        with io.open(sys.argv[2], 'w', encoding='utf-8') as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
