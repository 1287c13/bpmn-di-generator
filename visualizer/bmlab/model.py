"""Разбор BPMN-файла: структура процесса + исходный DI-слой."""
import xml.etree.ElementTree as ET

NS = {
    'bpmn': 'http://www.omg.org/spec/BPMN/20100524/MODEL',
    'bpmndi': 'http://www.omg.org/spec/BPMN/20100524/DI',
    'dc': 'http://www.omg.org/spec/DD/20100524/DC',
    'di': 'http://www.omg.org/spec/DD/20100524/DI',
}

FLOW_NODE_TAGS = {
    'startEvent', 'endEvent', 'task', 'userTask', 'serviceTask', 'scriptTask',
    'manualTask', 'sendTask', 'receiveTask', 'subProcess', 'callActivity',
    'exclusiveGateway', 'parallelGateway', 'inclusiveGateway',
    'eventBasedGateway', 'complexGateway', 'intermediateCatchEvent',
    'intermediateThrowEvent', 'boundaryEvent',
}

# артефакты схемы (то же в прототипе, bpmn-di-generator.py: ARTIFACT_TAGS):
# сноска, объект данных, хранилище данных
ARTIFACT_TAGS = {'textAnnotation', 'dataObjectReference',
                 'dataStoreReference'}


def _local(tag):
    return tag.split('}')[-1]


def _flow_refs(node, name):
    """Ссылки <bpmn:incoming>/<bpmn:outgoing> в порядке их объявления."""
    return [r.text.strip() for r in node.findall('bpmn:%s' % name, NS)
            if r.text]


class Diagram:
    def __init__(self, path=None, xml_text=None):
        if xml_text is None:
            with open(path, 'r', encoding='utf-8') as f:
                xml_text = f.read()
        root = ET.fromstring(xml_text)
        self.nodes = {}
        self.flows = {}
        self.message_flows = {}
        self.lanes = []
        self.associations = {}
        self.artifacts = {}
        self.di_shapes = {}
        self.di_lanes = {}
        self.di_edges = {}
        self.participants = {}
        self._parse_process(root)
        self._parse_collaboration(root)
        self._parse_message_flows(root)
        self._parse_participants(root)
        self._parse_di(root)
        self._order_lanes()

    def _parse_process(self, root):
        process = root.find('bpmn:process', NS)
        if process is None:
            raise ValueError('no <bpmn:process> in file')
        self.process_id = process.get('id')

        def walk(node, parent_id):
            for child in node:
                tag = _local(child.tag)
                if tag in FLOW_NODE_TAGS:
                    nid = child.get('id')
                    self.nodes[nid] = {
                        'id': nid, 'tag': tag,
                        'name': child.get('name') or '',
                        'parent': parent_id,
                        'incoming': _flow_refs(child, 'incoming'),
                        'outgoing': _flow_refs(child, 'outgoing'),
                    }
                    if tag == 'subProcess':
                        walk(child, nid)
                    self._parse_data_associations(child, nid)
                elif tag == 'sequenceFlow':
                    fid = child.get('id')
                    self.flows[fid] = {
                        'id': fid,
                        'name': child.get('name') or '',
                        'source': child.get('sourceRef'),
                        'target': child.get('targetRef'),
                    }
                elif tag == 'association' or tag in ARTIFACT_TAGS:
                    self._parse_artifact(child)
                elif tag == 'laneSet':
                    for lane in child.findall('bpmn:lane', NS):
                        refs = [r.text.strip()
                                for r in lane.findall('bpmn:flowNodeRef', NS)
                                if r.text]
                        self.lanes.append({
                            'id': lane.get('id'),
                            'name': lane.get('name') or '',
                            'nodes': refs,
                        })

        walk(process, None)
        self.lane_ids = {lane['id'] for lane in self.lanes}

    def _parse_artifact(self, child):
        """Артефакт (`ARTIFACT_TAGS`) или ассоциация → запись в модель.

        То же правило, что в прототипе (`Diagram._parse_artifact`): сноска
        (текст в `<bpmn:text>`), объект данных, хранилище данных (имя в
        `name`) и ассоциация «элемент ↔ артефакт».
        """
        tag = _local(child.tag)
        aid = child.get('id')
        if tag == 'association':
            self.associations[aid] = {
                'id': aid,
                'name': child.get('name') or '',
                'source': child.get('sourceRef'),
                'target': child.get('targetRef'),
            }
            return
        text_el = child.find('bpmn:text', NS)
        self.artifacts[aid] = {
            'id': aid, 'tag': tag,
            'name': child.get('name') or '',
            'text': (text_el.text or '') if text_el is not None else '',
        }

    def _parse_collaboration(self, root):
        """Артефакты и ассоциации из <bpmn:collaboration>.

        В схеме с пулами часть артефактов лежит не в <bpmn:process>, а в
        <bpmn:collaboration> (общая доска схемы) — разбор тот же, что в
        процессе (`Diagram._parse_collaboration` в прототипе).
        """
        for coll in root.findall('bpmn:collaboration', NS):
            for child in coll:
                tag = _local(child.tag)
                if tag == 'association' or tag in ARTIFACT_TAGS:
                    self._parse_artifact(child)

    def _parse_data_associations(self, node, owner_id):
        """Привязки артефактов данными: dataInput/dataOutputAssociation.

        То же правило, что в прототипе (`Diagram._parse_data_associations`):
        `dataOutputAssociation` — элемент отдаёт данные (артефакт — адресат
        `<targetRef>`, источник по умолчанию — сам элемент),
        `dataInputAssociation` — получает (артефакт — источник `<sourceRef>`,
        приёмник по умолчанию — сам элемент). Для раскладки это такая же
        привязка артефакта к элементу, как `<bpmn:association>`.
        """
        for child in node:
            tag = _local(child.tag)
            if tag not in ('dataInputAssociation', 'dataOutputAssociation'):
                continue
            aid = child.get('id')
            if not aid:
                continue
            src = child.findtext('bpmn:sourceRef', default=None, namespaces=NS)
            tgt = child.findtext('bpmn:targetRef', default=None, namespaces=NS)
            if tag == 'dataOutputAssociation':
                src = src or owner_id
            else:
                tgt = tgt or owner_id
            if not src or not tgt:
                continue
            self.associations[aid] = {
                'id': aid, 'name': child.get('name') or '',
                'source': src.strip(), 'target': tgt.strip(),
            }

    def _parse_message_flows(self, root):
        """Потоки сообщений — в <bpmn:collaboration> (порядок XML)."""
        for el in root.iter():
            if _local(el.tag) == 'messageFlow':
                fid = el.get('id')
                self.message_flows[fid] = {
                    'id': fid,
                    'name': el.get('name') or '',
                    'source': el.get('sourceRef'),
                    'target': el.get('targetRef'),
                }

    def _parse_participants(self, root):
        """Участники (пулы) из <bpmn:collaboration>: id → processRef."""
        for el in root.iter():
            if _local(el.tag) == 'participant':
                pid = el.get('id')
                if pid is None:
                    continue
                self.participants[pid] = {
                    'id': pid,
                    'name': el.get('name') or '',
                    'processRef': el.get('processRef'),
                }
        self.participant_ids = set(self.participants)

    def _parse_di(self, root):
        for el in root.iter():
            tag = _local(el.tag)
            if tag == 'BPMNShape':
                ref = el.get('bpmnElement')
                bounds = el.find('dc:Bounds', NS)
                if bounds is None or ref is None:
                    continue
                data = {
                    'x': float(bounds.get('x')),
                    'y': float(bounds.get('y')),
                    'w': float(bounds.get('width')),
                    'h': float(bounds.get('height')),
                }
                label = el.find('bpmndi:BPMNLabel', NS)
                if label is not None:
                    lb = label.find('dc:Bounds', NS)
                    if lb is not None:
                        data['label_x'] = float(lb.get('x'))
                        data['label_y'] = float(lb.get('y'))
                        data['label_w'] = float(lb.get('width'))
                        data['label_h'] = float(lb.get('height'))
                if ref in self.lane_ids or ref in self.participant_ids:
                    self.di_lanes[ref] = data
                else:
                    self.di_shapes[ref] = data
            elif tag == 'BPMNEdge':
                ref = el.get('bpmnElement')
                if ref is None:
                    continue
                waypoints = []
                for wp in el.findall('di:waypoint', NS):
                    waypoints.append((float(wp.get('x')), float(wp.get('y'))))
                self.di_edges[ref] = {'waypoints': waypoints}

    def _order_lanes(self):
        """Дорожки — в порядке геометрии исходной схемы: сверху вниз по DI.

        Роль (строка сетки) — дорожка, как она нарисована в исходнике: порядок
        <bpmn:lane> в laneSet произволен (экспортёр вправе перечислить дорожки
        снизу вверх), поэтому дорожки упорядочиваются по y фигуры дорожки в DI
        (устойчиво: при равных y — порядок laneSet). Геометрии дорожек в DI
        нет — остаётся порядок laneSet. После сортировки пересобирается
        индекс «узел → дорожка».
        """
        ys = [self.di_lanes.get(lane['id'], {}).get('y')
              for lane in self.lanes]
        if len(self.lanes) > 1 and all(y is not None for y in ys):
            order = sorted(range(len(self.lanes)), key=lambda i: (ys[i], i))
            self.lanes = [self.lanes[i] for i in order]
        self._node_lane = {}
        for idx, lane in enumerate(self.lanes):
            for nid in lane['nodes']:
                self._node_lane[nid] = idx

    def lane_index(self, node_id):
        """Индекс дорожки (0-based) для узла, либо None."""
        return self._node_lane.get(node_id)

    def nodes_in_subprocess(self, sp_id):
        return [nid for nid, n in self.nodes.items() if n['parent'] == sp_id]
