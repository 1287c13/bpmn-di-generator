"""BPMN DI generator — автоматическая раскладка BPMN-схемы.

Алгоритм — «пересборка по шагам» (readme.md, pseudocode/):

    шаг 1     ветки и шаги (обход в ширину);
    шаг 2–3   модель сетки, размеры и размещение элементов и артефактов;
    шаг 4     линии тока (sequence flow);
    шаг 5     сжатие раскладки;
    шаг 6     потоки сообщений и ассоциации;
    шаг 7     подписи;
    шаг 8     полосные сжатия;
    шаг 9     финальный сдвиг изолированных фрагментов (ловящие ссылки).

Запуск: python bpmn-di-generator.py (нужен Python 3.8+).
Окно: «Выбрать файл» → «Пересчитать di слой» → «Сохранить файл»;
рядом с исходным появляется файл с постфиксом -autolayout — в нём
переписан DI-слой: фигуры элементов, артефакты, дорожки, рёбра линий
тока, сообщений и ассоциаций, подписи.

Файл организован по шагам алгоритма: разделы «Шаг 1» … «Шаг 9», затем
конвейер раскладки, запись DI-слоя и окно. В docstring каждой функции —
ссылка на правила (readme.md, «Алгоритм: пересборка по шагам»).
"""
import bisect
import heapq
import os.path
import re
import xml.etree.ElementTree as ElementTree

import tkinter as tk
from tkinter import filedialog, ttk


# ============================================================================
# Константы шагов (значения — из readme.md и pseudocode/)
# ============================================================================

# --- шаг 2–3: резервы ячейки сетки ----------------------------------------
ARTIFACT_RING = 10.0    # R — кольцо резерва артефактов (по всем сторонам)
LINE_BAND = 8.0         # L — полоса резерва линий (над и под элементом)
ARTIFACT_GAP = 20.0     # G — мин. зазор между артефактом и объектом (и
                        # длина стрелки ассоциации: зазор «элемент → артефакт»
                        # = LINE_BAND + G = 28)
CORRIDOR_MIN = 8.0      # g — пустой коридор (базовый размер ячейки сетки)
GROUP_PAD = 10.0        # отступ рамки группы от её элементов: рамка группы —
                        # такой же объект кольца резерва, как артефакт
                        # (см. Ring.need_frame)
BOUNDARY_INSET = 13.0   # пограничное событие: центр — на нижней стороне
                        # хозяина, в 13 от его правого угла (как в исходных
                        # схемах bpmn.io: круг на границе задачи)

# --- шаг 3: размеры по тексту ------------------------------------------------
TEXT_PAD = 10.0           # поле вокруг имени задачи внутри фигуры
ARTIFACT_TEXT_PAD = 8.0   # поле вокруг текста сноски внутри рамки
ARTIFACT_LABEL_GAP = 4.0  # зазор между фигурой объекта данных и подписью
# Метрика текста — по кеглю, которым bpmn.io рисует текст (Arial): внутри
# фигур (задачи, сноски, дорожки, пул) — 12px, внешние подписи (BPMNLabel) —
# 11px (externalStyle = fontSize − 1); шаг строки — line-height 1.2 кегля.
# Замер рендера bpmn.io по 307 строкам примеров (кириллица): средняя ширина
# символа 0.53 кегля.
#   * CHAR_W — средняя ширина символа текста внутри фигур: по ней перенос
#     строк имён и сносок (рендер переносит текст по фактическим ширинам) и
#     ширина рамки сноски — рамка наш бокс, в неё рендер верстает текст:
#     перенос и ширина — одна метрика (иначе рендер набивает в строку больше
#     слов и строк выходит меньше, чем в модели);
#   * ширины плашек подписей — тоже CHAR_W: для внешней подписи (11px) это
#     запас на широкие буквы — нарисованный текст не вылезает за плашку;
#   * LABEL_CHAR_W — средняя ширина символа внешней подписи (11px): по ней
#     перенос строк подписи, LABEL_LINE_H — её шаг строки (13.2).
TEXT_FONT = 12.0              # кегль текста внутри фигур (Arial), ед. сетки
CHAR_W = 0.53 * TEXT_FONT     # 6.36 — средняя ширина символа (перенос, рамки)
LINE_H = 1.20 * TEXT_FONT     # 14.4 — шаг строки (line-height 1.2)
LABEL_FONT = TEXT_FONT - 1.0  # 11 — кегль внешней подписи (externalStyle =
                              # fontSize − 1)
LABEL_CHAR_W = 0.53 * LABEL_FONT  # 5.83 — средняя ширина символа подписи:
                              # перенос по окну LABEL_MAX_W: cap = 15
LABEL_LINE_H = 1.20 * LABEL_FONT  # 13.2 — шаг строки подписи
LABEL_MAX_W = 90.0            # макс. ширина строки и плашки подписи (как в
                              # bpmn.io: окно внешней подписи — 90 × 30;
                              # перенос по словам на этой ширине)
# активности с именем ВНУТРИ фигуры (все подтипы Task по спецификации BPMN +
# callActivity; у подпроцессов/transaction/adHocSubProcess имя — в полосе
# заголовка, её считает subprocess_size, см. CONTAINER_TAGS)
TEXT_INSIDE_TAGS = {'task', 'userTask', 'serviceTask', 'scriptTask',
                    'businessRuleTask', 'manualTask', 'sendTask',
                    'receiveTask', 'callActivity'}

# --- шаг 4: линии тока -----------------------------------------------------
VISUAL_INDENT = 12.5    # v прототипа (поле ячейки); подпись first + (v/2, v/2)

# --- шаг 6: потоки сообщений и ассоциации ----------------------------------
L = LINE_BAND           # полоса резерва линий — базовая единица шага
PORT = 2 * L            # 16 — отступ порта (створа) от края бокса
BAND = 2 * L            # 16 — отступ оси коридора от стороны бокса: коридор
                        # для прохода стрелок шире полосы резерва (L), иначе
                        # линия идёт вплотную к задаче рядом с каналом
CONFLICT_SHIFT = 2 * L  # 16 — шаг сдвига уровня коридора при наложении
VERT_SHIFT = 2 * L      # 16 — шаг развода вертикалей при наложении
CONFLICT_TRIES = 16     # максимум шагов сдвига коридора

# --- шаг 7: подписи --------------------------------------------------------
# метрика текста (CHAR_W, LINE_H — текст в фигурах; LABEL_CHAR_W,
# LABEL_LINE_H — внешние подписи; LABEL_MAX_W) — см. раздел «шаг 3: размеры
# по тексту»
OFFSET = 10.0           # отступ подписи от точки выхода/маркера/элемента
FLOW_LABEL_GAP = 2.0    # подпись ветки у изгиба стрелки — вплотную к waypoint
MAX_PASSES = 100        # предохранитель цикла стабилизации шага 7

# --- шаг 8: полосные сжатия ------------------------------------------------
SPACE = 32.0            # запас пространства, остающийся между объектами
                        # (ширина коридора: зазор после сдвига md + SPACE,
                        # клиренс линий до чужих боксов и артефактов)
EPS_SEG = 1e-3          # отрезок короче — нулевой (вырожденный)
MAX_ROUNDS = 25         # предохранитель внешнего цикла

# --- подпроцесс: рекурсивная раскладка (шаг 3) -----------------------------
SUBPROCESS_PAD = 20.0                    # поле рамки: слева, справа, снизу
SUBPROCESS_HEADER = 2 * OFFSET + LINE_H  # полоса имени сверху (33.2)

# --- прочее -----------------------------------------------------------------
EPS = 1e-6              # порог сравнения координат
MIN_SIZE = CORRIDOR_MIN  # g — пустой коридор (шаг 5)
POOL_HEADER = 30.0      # ширина шапки пула (полоса Participant слева)
POOL_LABEL_LINES = int(POOL_HEADER // LINE_H)  # 2 — строк имени участника
                        # в шапке пула: имя рисуется в шапке повёрнутым на
                        # четверть оборота, поперёк шапки помещается столько
                        # строк LINE_H, строки идут вдоль высоты пула
POOL_PAD = 20.0         # отступ содержимого от линий пула и дорожек
LANE_GAP = 2 * POOL_PAD  # мин. зазор между содержимым соседних дорожек
POOL_GAP = 40.0         # зазор между пулами процессов по вертикали
                        # (пулы идут друг под другом в порядке разметки)
BLACKBOX_H = 60.0       # высота «чёрного ящика» — участника без процесса:
                        # пустая рамка фиксированной высоты (ширина — по
                        # самому большому пулу схемы; высота пула не
                        # наследуется — она зависит от его содержимого)

# ============================================================================
# Модель схемы: разбор BPMN XML — структура процесса и исходный DI-слой
# ============================================================================

NS = {
    'bpmn': 'http://www.omg.org/spec/BPMN/20100524/MODEL',
    'bpmndi': 'http://www.omg.org/spec/BPMN/20100524/DI',
    'dc': 'http://www.omg.org/spec/DD/20100524/DC',
    'di': 'http://www.omg.org/spec/DD/20100524/DI',
}

# подпроцессы-контейнеры BPMN (SubProcess и его подтипы AdHocSubProcess,
# Transaction): внутри — своя структура процесса (как у subProcess),
# разбирается и раскладывается рекурсивно
CONTAINER_TAGS = {'subProcess', 'transaction', 'adHocSubProcess'}

# FlowNode BPMN 2.0 — полный список тегов по спецификации (Activity + Event +
# Gateway; сверено с дескриптором bpmn-moddle 17.11.1: Task — task, userTask,
# serviceTask, scriptTask, businessRuleTask, manualTask, sendTask,
# receiveTask; Activity — + callActivity, subProcess, transaction,
# adHocSubProcess; Event — startEvent, endEvent, intermediateCatchEvent,
# intermediateThrowEvent, boundaryEvent, implicitThrowEvent; Gateway —
# exclusive, parallel, inclusive, eventBased, complex)
FLOW_NODE_TAGS = {
    'startEvent', 'endEvent', 'task', 'userTask', 'serviceTask', 'scriptTask',
    'businessRuleTask', 'manualTask', 'sendTask', 'receiveTask',
    'callActivity', 'subProcess', 'transaction', 'adHocSubProcess',
    'exclusiveGateway', 'parallelGateway', 'inclusiveGateway',
    'eventBasedGateway', 'complexGateway', 'intermediateCatchEvent',
    'intermediateThrowEvent', 'boundaryEvent', 'implicitThrowEvent',
}

# артефакты схемы — то, что ставится в кольцо ячейки и привязывается к
# элементу ассоциацией или привязкой данными: сноска (textAnnotation —
# рамка по тексту), объект данных (dataObjectReference) и хранилище данных
# (dataStoreReference — значок из исходного DI, подпись по имени)
ARTIFACT_TAGS = {'textAnnotation', 'dataObjectReference',
                 'dataStoreReference'}


def _local(tag):
    return tag.split('}')[-1]


def _flow_refs(node, name):
    """Ссылки <bpmn:incoming>/<bpmn:outgoing> в порядке их объявления."""
    return [r.text.strip() for r in node.findall('bpmn:%s' % name, NS)
            if r.text]


class Diagram:
    """Разбор BPMN-файла: структура процесса + исходный DI-слой."""

    def __init__(self, path=None, xml_text=None):
        if xml_text is None:
            with open(path, 'r', encoding='utf-8') as f:
                xml_text = f.read()
        root = ElementTree.fromstring(xml_text)
        self.nodes = {}
        self.flows = {}
        self.message_flows = {}
        self.processes = []
        self.lanes_by_process = {}
        self.associations = {}
        self.artifacts = {}
        self.groups = {}
        self.category_values = {}
        self.di_shapes = {}
        self.di_lanes = {}
        self.di_edges = {}
        self.participants = {}
        self._parse_process(root)
        self._parse_collaboration(root)
        self._parse_message_flows(root)
        self._parse_participants(root)
        self._parse_groups(root)
        self._parse_di(root)
        self._order_lanes()

    def _parse_process(self, root):
        """Все <bpmn:process> в порядке XML — каждый своей структурой.

        Процессов на схеме может быть сколько угодно: каждый раскладывается
        своим прогоном (как подпроцесс — «своя структура»), в порядке XML.
        У узлов верхнего уровня parent — None, `process` — id процесса;
        дорожки — свои у каждого процесса (`lanes_by_process`).
        """
        procs = root.findall('bpmn:process', NS)
        if not procs:
            raise ValueError('no <bpmn:process> in file')
        self.processes = []
        self.lanes_by_process = {}
        for process in procs:
            pid = process.get('id')
            self.processes.append(pid)
            lanes = []

            def walk(node, parent_id):
                for child in node:
                    tag = _local(child.tag)
                    if tag in FLOW_NODE_TAGS:
                        nid = child.get('id')
                        self.nodes[nid] = {
                            'id': nid, 'tag': tag,
                            'name': child.get('name') or '',
                            'parent': parent_id,
                            'process': pid,
                            'incoming': _flow_refs(child, 'incoming'),
                            'outgoing': _flow_refs(child, 'outgoing'),
                        }
                        cats = [r.text.strip() for r in child.findall(
                            'bpmn:categoryValueRef', NS) if r.text]
                        if cats:            # членство в группах (шаг 3)
                            self.nodes[nid]['categories'] = cats
                        if tag == 'boundaryEvent':
                            # хозяин граничного события (attachedToRef)
                            self.nodes[nid]['attached'] = \
                                child.get('attachedToRef')
                        if tag in ('intermediateCatchEvent',
                                   'intermediateThrowEvent'):
                            # link-событие: имя linkEventDefinition — ключ
                            # связывания throw → catch (шаг 1)
                            link = child.find('bpmn:linkEventDefinition', NS)
                            if link is not None:
                                self.nodes[nid]['link'] = \
                                    link.get('name') or ''
                        if tag in CONTAINER_TAGS and (child.get(
                                'triggeredByEvent') or '').lower() == 'true':
                            # событийный подпроцесс: запускается событием,
                            # входящих связей потока у него нет — корень
                            # изолированного фрагмента (шаг 9)
                            self.nodes[nid]['triggered_by_event'] = True
                        self._parse_data_associations(child, nid)
                        if tag in CONTAINER_TAGS:
                            walk(child, nid)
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
                            refs = [r.text.strip() for r in lane.findall(
                                'bpmn:flowNodeRef', NS) if r.text]
                            lanes.append({
                                'id': lane.get('id'),
                                'name': lane.get('name') or '',
                                'nodes': refs,
                            })

            walk(process, None)
            self.lanes_by_process[pid] = lanes
        self.process_id = self.processes[0]   # первый процесс (по умолчанию)
        self.lane_ids = {lane['id']
                         for lanes in self.lanes_by_process.values()
                         for lane in lanes}

    def _parse_groups(self, root):
        """Группы и категории: <bpmn:categoryValue id value> и
        <bpmn:group id categoryValueRef> (в процессе и в collaboration).

        Группа захватывает свои элементы — узлы с тем же
        <bpmn:categoryValueRef> (`node['categories']`); имя группы — значение
        категории. Рамка группы — объект кольца резерва (шаг 3, Ring).
        """
        for el in root.iter():
            tag = _local(el.tag)
            if tag == 'categoryValue':
                cid = el.get('id')
                if cid:
                    self.category_values[cid] = el.get('value') or ''
            elif tag == 'group':
                gid = el.get('id')
                if gid is None:
                    continue
                self.groups[gid] = {
                    'id': gid,
                    'category': el.get('categoryValueRef'),
                    'name': el.get('name') or '',
                }
        for g in self.groups.values():
            if not g['name']:
                g['name'] = self.category_values.get(g['category'], '')

    def _parse_artifact(self, child):
        """Артефакт (`ARTIFACT_TAGS`) или ассоциация → запись в модель.

        Артефакт: сноска (`textAnnotation` — текст в `<bpmn:text>`), объект
        данных (`dataObjectReference`) или хранилище данных
        (`dataStoreReference`) — имя в `name`; форма объекта и хранилища
        берётся из исходного DI (`artifact_size`). Ассоциация — привязка
        «элемент ↔ артефакт» (вместе с привязками данными,
        `_parse_data_associations`).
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
        <bpmn:collaboration> — это та же доска схемы: сноска и ассоциация
        «элемент процесса ↔ сноска» описаны там. Разбор тот же, что в
        процессе; к какой структуре относится артефакт, решает привязка
        (`element_artifacts`) — артефакт чужого процесса (его хозяина в
        раскладываемой структуре нет) в раскладку не попадёт.
        """
        for coll in root.findall('bpmn:collaboration', NS):
            for child in coll:
                tag = _local(child.tag)
                if tag == 'association' or tag in ARTIFACT_TAGS:
                    self._parse_artifact(child)

    def _parse_data_associations(self, node, owner_id):
        """Привязки артефактов данными: dataInput/dataOutputAssociation.

        BPMN: `dataOutputAssociation` — элемент отдаёт данные (артефакт —
        адресат, `<targetRef>`; источник по умолчанию — сам элемент),
        `dataInputAssociation` — получает (артефакт — источник,
        `<sourceRef>`; приёмник по умолчанию — сам элемент). Для раскладки
        это такая же привязка артефакта к элементу, как `<bpmn:association>`
        (артефакт — в кольцо элемента, линия — ассоциация): кладём в
        `associations` под своим id — DI-писатель находит ребро по
        `bpmnElement` (у data-ассоциаций в DI своё ребро).
        Отсутствующая сторона берётся по умолчанию (владелец); нет ни одной
        стороны — привязки нет.

        Ссылка на `<bpmn:property>` внутри элемента (заглушка экспортёра
        bpmn-js: `__targetRef_placeholder` и т.п.) — это сам элемент-владелец
        этой заглушки: dataInputAssociation `<targetRef>Property_x` так же
        привязывает артефакт к элементу, как `<targetRef>Element_id>`.
        Без этого артефакт оставался ни к чему не привязанным и «висел» в
        схеме неразложенным.
        """
        props = {p.get('id') for p in node.findall('bpmn:property', NS)}
        for child in node:
            tag = _local(child.tag)
            if tag not in ('dataInputAssociation', 'dataOutputAssociation'):
                continue
            aid = child.get('id')
            if not aid:
                continue
            src = child.findtext('bpmn:sourceRef', default=None, namespaces=NS)
            tgt = child.findtext('bpmn:targetRef', default=None, namespaces=NS)
            if src is not None and src.strip() in props:
                src = owner_id                 # property-заглушка элемента
            if tgt is not None and tgt.strip() in props:
                tgt = owner_id
            if tag == 'dataOutputAssociation':
                src = src or owner_id          # по умолчанию — сам элемент
            else:                              # dataInputAssociation
                tgt = tgt or owner_id          # по умолчанию — сам элемент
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
                expanded = el.get('isExpanded')   # подпроцесс: свёрнут/развёрнут
                if expanded is not None:
                    data['isExpanded'] = expanded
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
                data = {'waypoints': waypoints}
                label = el.find('bpmndi:BPMNLabel', NS)
                if label is not None:
                    lb = label.find('dc:Bounds', NS)
                    if lb is not None:
                        data['label'] = {
                            'x': float(lb.get('x')), 'y': float(lb.get('y')),
                            'w': float(lb.get('width')),
                            'h': float(lb.get('height')),
                        }
                self.di_edges[ref] = data

    def _order_lanes(self):
        """Дорожки — в порядке геометрии исходной схемы: сверху вниз по DI.

        Роль (строка сетки) — дорожка, как она нарисована в исходнике: порядок
        <bpmn:lane> в laneSet произволен (экспортёр вправе перечислить дорожки
        снизу вверх), поэтому дорожки упорядочиваются по y фигуры дорожки в DI
        (устойчиво: при равных y — порядок laneSet). Геометрии дорожек в DI
        нет — остаётся порядок laneSet. Порядок — свой у каждого процесса
        (роли считаются per-процесс); после сортировки пересобирается индекс
        «узел → дорожка» (номер дорожки внутри своего процесса).
        """
        self._node_lane = {}
        for pid, lanes in self.lanes_by_process.items():
            ys = [self.di_lanes.get(lane['id'], {}).get('y') for lane in lanes]
            if len(lanes) > 1 and all(y is not None for y in ys):
                order = sorted(range(len(lanes)), key=lambda i: (ys[i], i))
                lanes = [lanes[i] for i in order]
                self.lanes_by_process[pid] = lanes
            for idx, lane in enumerate(lanes):
                for nid in lane['nodes']:
                    self._node_lane[nid] = idx

    def pool_participant(self, process_id=None):
        """Участник (пул) процесса — по processRef в collaboration.

        В collaboration участников может быть несколько (по пулу на процесс и
        «чёрные ящики» без процесса); рамку пула получает участник,
        ссылающийся на процесс (process_id; по умолчанию — первый процесс).
        Нет такого участника — пула в DI не будет, дорожки пишутся как есть.
        """
        pid = self.process_id if process_id is None else process_id
        for part_id, part in self.participants.items():
            if part.get('processRef') == pid:
                return part_id
        return None

    def lane_index(self, node_id):
        """Индекс дорожки (0-based) для узла, либо None."""
        return self._node_lane.get(node_id)

    def nodes_in_subprocess(self, sp_id):
        return [nid for nid, n in self.nodes.items() if n['parent'] == sp_id]


# ============================================================================
# Шаг 1. Ветки и шаги (обход в ширину) — pseudocode/step-01
# ============================================================================

def outgoing(diagram, eid):
    """Цели исходящих связей в порядке <bpmn:outgoing> элемента (XML)."""
    return [diagram.flows[f]['target']
            for f in diagram.nodes[eid]['outgoing'] if f in diagram.flows]


def incoming(diagram, eid):
    """Источники входящих связей в порядке <bpmn:incoming> элемента."""
    return [diagram.flows[f]['source']
            for f in diagram.nodes[eid]['incoming'] if f in diagram.flows]


def structure_elements(diagram, sp_id=None):
    """Элементы структуры: процесс (sp_id — id процесса; None — первый
    процесс) или подпроцесс sp_id.

    Порядок — порядок объявления в XML (узлы подпроцесса сюда не попадают:
    у них другой parent, это отдельная структура со своей нумерацией).
    Узлы верхнего уровня процесса: parent None, process — id процесса.
    """
    if sp_id is None:
        sp_id = diagram.processes[0]
    if sp_id in diagram.processes:
        return [nid for nid, n in diagram.nodes.items()
                if n['parent'] is None and n['process'] == sp_id]
    return [nid for nid, n in diagram.nodes.items() if n['parent'] == sp_id]


def link_pairs(diagram, elems):
    """Пары link-событий структуры по имени linkEventDefinition: {throw: catch}.

    BPMN: link throw передаёт управление link catch с тем же именем —
    ловящая ссылка «ловит» генерирующую; для обхода шага 1 это продолжение
    ветки, как исходящая связь (шаг +1). Одноимённые — первые в порядке XML.
    """
    throws, catches = {}, {}
    for eid in elems:
        node = diagram.nodes[eid]
        name = node.get('link')
        if not name:
            continue
        if node['tag'] == 'intermediateThrowEvent':
            throws.setdefault(name, eid)
        elif node['tag'] == 'intermediateCatchEvent':
            catches.setdefault(name, eid)
    return {t: catches[n] for n, t in throws.items() if n in catches}


def boundary_children(diagram, eid, elems):
    """Граничные события, прикреплённые к элементу eid (attachedToRef)."""
    return [e for e in elems
            if diagram.nodes[e]['tag'] == 'boundaryEvent'
            and diagram.nodes[e].get('attached') == eid]


def _root_elements(diagram, elems):
    """Корни обхода шага 1 — элементы без входящих связей (стартовые события
    и прочие начала веток: компенсация, end без входа, event subprocess,
    link catch без пары). Не корни: boundary — ветка своего хозяина (связка
    «хозяин + boundary» делит поток на две ветки, как шлюз); link catch с
    парой — продолжение link throw (ловит генерирующую).
    """
    pairs = link_pairs(diagram, elems)
    caught = set(pairs.values())
    hosts = set(elems)
    out = []
    for eid in elems:
        node = diagram.nodes[eid]
        if node['tag'] == 'boundaryEvent' and node.get('attached') in hosts:
            continue
        if eid in caught:
            continue
        if incoming(diagram, eid):
            continue
        out.append(eid)
    return out


def assign_branches(diagram, elems):
    """Ветки — обход со стеком (LIFO); псевдокод шага 1a.

    Корни обхода — элементы без входящих связей (`_root_elements`).
    Первая исходящая связь продолжает ветку элемента, остальные
    откладываются в стек и получают следующий номер после конца цепочки
    (стек разбирается с конца). Уже размеченный узел (слияние) остаётся
    в своей ветке; цепочка идёт сквозь него.
    Link throw → link catch (по имени linkEventDefinition) — продолжение
    ветки, как исходящая связь. Граничное событие — отложенная ветка своего
    хозяина (связка «хозяин + boundary» делит поток на две ветки, как шлюз).
    """
    pairs = link_pairs(diagram, elems)
    branch = {}
    stack = []

    def walk(e, num):
        cur = e
        while True:
            tg = outgoing(diagram, cur)
            if cur in pairs:
                tg = tg + [pairs[cur]]   # link throw → catch: продолжение
            stack.extend(tg[1:])        # остальные — отложенные начала ветвей
            stack.extend(boundary_children(diagram, cur, elems))
            if not tg:
                return
            nxt = tg[0]                 # первая связь — продолжение ветки
            if nxt not in branch:
                branch[nxt] = num
            cur = nxt                   # уже размеченный идём насквозь

    counter = 0
    for s in _root_elements(diagram, elems):
        if s not in branch:
            counter += 1
            branch[s] = counter
            walk(s, counter)
        while stack:                    # разбор стека с конца (LIFO)
            x = stack.pop()
            if x not in branch:
                counter += 1
                branch[x] = counter
                walk(x, counter)
    return branch


def assign_steps(diagram, elems):
    """Шаги — волна в ширину, слияние ждёт все входы; псевдокод шага 1b.

    Корни — элементы без входящих связей (`_root_elements`): шаг 1; шаг
    элемента — 1 + максимум по входам. Виртуальные входы: у link catch —
    link throw пары (продолжение, шаг +1); у boundary — его хозяин
    (attachedToRef): шаг boundary — шаг хозяина + 1.
    """
    pairs = link_pairs(diagram, elems)
    back = {c: t for t, c in pairs.items()}

    def sources(e):
        src = incoming(diagram, e)
        if e in back:                   # link catch ловит link throw
            src = src + [back[e]]
        host = diagram.nodes[e].get('attached')
        if host:                        # хозяин граничного события
            src = src + [host]
        return src

    def targets(e):
        tg = outgoing(diagram, e)
        if e in pairs:                  # link throw → catch
            tg = tg + [pairs[e]]
        return tg + boundary_children(diagram, e, elems)

    step = {}
    wave = list(_root_elements(diagram, elems))
    delayed = []
    k = 1
    while wave:
        next_wave = []
        for e in wave:
            if e in step:
                continue
            src = sources(e)
            if len(src) < 2:            # старт или обычное продолжение
                step[e] = k
                next_wave.extend(targets(e))
            elif e not in delayed:      # слияние — ждём все входы
                delayed.append(e)
        for e in list(delayed):         # в порядке добавления в очередь
            if e in step:
                delayed.remove(e)
                continue
            src = sources(e)
            if all(s in step for s in src) and \
                    not any(step.get(s) == k for s in src):
                step[e] = k
                next_wave.extend(targets(e))
                delayed.remove(e)
        wave = next_wave
        k += 1
    return step


# ============================================================================
# Шаг 3. Размеры элементов и размещение в сети — pseudocode/step-03
# ============================================================================

def element_size(diagram, eid):
    """Размер элемента — его форма из DI-слоя (габарит = форма).

    Внешняя подпись (BPMNLabel из DI) в габарит не входит: место под неё
    в ячейке не резервируется. Подписи событий и шлюзов расставляет шаг 7
    (рядом с элементом, первая свободная сторона), а стрелки шага 4
    цепляются к серединам сторон формы — габарит равен форме.

    Подпроцесс-контейнер (subProcess, transaction, adHocSubProcess —
    CONTAINER_TAGS): оценка размера рекурсивно вызывает раскладку его
    структуры (layout_structure — та же функция, из которой сюда и пришли):
    размер подпроцесса — габарит содержимого его раскладки плюс рамка
    (subprocess_size); сама раскладка возвращается в 'layout' и потом
    встаёт внутренностями в бокс подпроцесса (build_di_layer).

    Задача (имя внутри фигуры): ширина — стандартная, форма из DI, не
    меняется никогда (стандартный размер bpmn.io); по тексту растёт только
    высота: имя переносится по словам в ширину фигуры (минус поле TEXT_PAD
    с каждой стороны), строки × LINE_H плюс поле; фигура не становится
    меньше формы из DI: h = max(h_DI, строки·LINE_H + 2·TEXT_PAD).
    У событий и шлюзов имя — внешняя подпись (её ставит шаг 7), их размер —
    форма из DI; подписи стрелок в расчёт не входят.

    Свёрнутый подпроцесс (isExpanded="false" в исходном DI) — не структура,
    а форма: ширина — из DI (стандартная, не меняется), высота — по имени
    внутри фигуры (как у задачи). Его внутренности не раскладываются —
    собственная структура есть только у развёрнутого контейнера.
    """
    node = diagram.nodes[eid]
    tag = node['tag']
    if tag in CONTAINER_TAGS and not is_collapsed(diagram, eid):
        child = layout_structure(diagram, eid)       # рекурсия: стек вызовов
        size = subprocess_size(child['geom'])
        size['layout'] = child
        return size
    b = diagram.di_shapes[eid]
    w, h = b['w'], b['h']
    # имя внутри фигуры: задача или свёрнутый подпроцесс; у развёрнутого
    # контейнера имя — в полосе заголовка (её считает subprocess_size)
    name_inside = tag in TEXT_INSIDE_TAGS or tag in CONTAINER_TAGS
    if name_inside and (node['name'] or '').strip():
        lines = text_lines(node['name'].strip(), w - 2 * TEXT_PAD)
        h = max(h, len(lines) * LINE_H + 2 * TEXT_PAD)
    return {
        'w': w, 'h': h,
        'shape': {'dx': 0.0, 'dy': 0.0, 'w': w, 'h': h},
        'label': None,
    }


def is_collapsed(diagram, eid):
    """Подпроцесс-контейнер свёрнут в исходном DI (isExpanded="false").

    Свёрнутый подпроцесс рисуется формой (как задача) и своей структуры не
    разворачивает; его размер считает element_size, как у задачи.
    """
    return diagram.di_shapes.get(eid, {}).get('isExpanded') == 'false'


def role_of(diagram, eid):
    """Роль элемента — номер его дорожки (с 1): дорожки упорядочены по
    геометрии исходника сверху вниз (см. Diagram._order_lanes).

    Элемент вне дорожек (в процессе нет laneSet — пул без дорожек, или
    элемент не попал в flowNodeRef дорожек) — роль 1: у структуры одна
    дорожка, как у подпроцесса.
    """
    idx = diagram.lane_index(eid)
    return 1 if idx is None else idx + 1


def assign_roles(diagram, elems, branch):
    """Роли (дорожки) элементов структуры — правило P4 (шаг 4).

    База — дорожка (своя по flowNodeRef; дорожки упорядочены сверху вниз по
    геометрии исходника — Diagram._order_lanes).
    Шлюзы переназначаются: если ветка шлюза совпадает с веткой ПЕРВОГО
    входящего источника (<bpmn:incoming> в порядке XML), роль = роль этого
    источника (из кэша — если источник сам переназначен, — иначе его
    дорожка); значение кэшируется и передаётся дальше по цепочке. Иначе —
    своя дорожка. Обход — в порядке XML.

    События остаются в СВОЕЙ дорожке (laneSet, как нарисовано в исходнике):
    роль события не переназначается — событие принадлежит своей дорожке
    (в т.ч. приём link-пары «Блок расчёта»).
    """
    cache = {}
    roles = {}
    for eid in elems:                      # порядок XML
        node = diagram.nodes[eid]
        base = role_of(diagram, eid)
        role = base
        if 'Gateway' in node['tag']:
            srcs = [diagram.flows[f]['source'] for f in node['incoming']
                    if f in diagram.flows]
            if srcs and branch.get(eid) is not None \
                    and branch.get(eid) == branch.get(srcs[0]):
                src_role = cache.get(srcs[0]) or role_of(diagram, srcs[0])
                if src_role is not None:
                    role = src_role
                    cache[eid] = role
        roles[eid] = role
    return roles


def artifact_size(diagram, aid):
    """Габарит артефакта (форма + подпись) по тексту — для кольца резерва.

    * сноска (textAnnotation): рамка = текст плюс поле ARTIFACT_TEXT_PAD со
      всех сторон; текст — метрикой текста внутри фигур (Arial 12px: перенос
      по средней ширине CHAR_W и по LABEL_MAX_W, шаг строки LINE_H), и ширина
      рамки — той же метрикой (maxlen·CHAR_W): рамка — наш бокс, в него
      рендер верстает текст; перенос и ширина одной метрикой — тогда строк в
      модели столько же, сколько рисует bpmn.io (шире рамка — рендер набивает
      в строку больше слов и строк выходит меньше); подписи-метки нет —
      текст внутри;
    * объект данных (dataObjectReference) и хранилище данных
      (dataStoreReference): фигура — из DI (значок),
      подпись — имя по тексту (plate_size), по центру под фигурой с
      зазором ARTIFACT_LABEL_GAP.
    Возвращает {'w', 'h', 'shape': {dx, dy, w, h}, 'label': {dx, dy, w, h}|None}.
    """
    art = diagram.artifacts[aid]
    b = diagram.di_shapes[aid]
    if art['tag'] == 'textAnnotation':
        text = (art.get('text') or '').strip()
        if text:
            lines = text_lines(text, LABEL_MAX_W)
            # ширина рамки — той же метрикой, что и перенос (CHAR_W): рамка
            # наш бокс, рендер верстает в него текст, и перенос в модели
            # совпадает с переносом рендера
            sw = max(len(ln) for ln in lines) * CHAR_W \
                + 2 * ARTIFACT_TEXT_PAD
            sh = len(lines) * LINE_H + 2 * ARTIFACT_TEXT_PAD
        else:                             # пустая сноска — как в DI
            sw, sh = b['w'], b['h']
        return {'w': sw, 'h': sh,
                'shape': {'dx': 0.0, 'dy': 0.0, 'w': sw, 'h': sh},
                'label': None}
    sw, sh = b['w'], b['h']               # значок объекта данных — из DI
    name = (art.get('name') or '').strip()
    if not name:
        return {'w': sw, 'h': sh,
                'shape': {'dx': 0.0, 'dy': 0.0, 'w': sw, 'h': sh},
                'label': None}
    lw, lh, _lines = plate_size(name)
    ldx = (sw - lw) / 2.0                 # подпись — по центру под фигурой
    ldy = sh + ARTIFACT_LABEL_GAP
    x0 = min(0.0, ldx)
    w = max(sw, ldx + lw) - x0
    h = ldy + lh
    return {'w': w, 'h': h,
            'shape': {'dx': -x0, 'dy': 0.0, 'w': sw, 'h': sh},
            'label': {'dx': ldx - x0, 'dy': ldy, 'w': lw, 'h': lh}}


def element_artifacts(diagram, elems):
    """Артефакты структуры, привязанные ассоциациями к её элементам.

    Возвращает {id элемента: [артефакт, ...]}. Артефакт — словарь с габаритом
    ('w', 'h', 'shape', 'label'), тегом, текстом/именем и ориентацией:
    'horizontal' — вдоль длинной стороны, 'thickness' — толщина для кольца
    резерва артефактов.
    """
    hosts = set(elems)
    out = {}
    for assoc in diagram.associations.values():
        src, tgt = assoc['source'], assoc['target']
        if src in hosts and tgt in diagram.artifacts:
            host, aid = src, tgt
        elif tgt in hosts and src in diagram.artifacts:
            host, aid = tgt, src
        else:
            continue
        art = dict(diagram.artifacts[aid])
        art.update(artifact_size(diagram, aid))
        if art['label'] is not None:
            art['label'] = dict(art['label'], text=art['name'])
        art['horizontal'] = art['w'] >= art['h']
        art['thickness'] = art['h'] if art['horizontal'] else art['w']
        out.setdefault(host, []).append(art)
    return out


def element_groups(diagram, elems):
    """Группы структуры: {id элемента: [группа, ...]}.

    Группа (`<bpmn:group categoryValueRef=...>`) захватывает все свои
    элементы — узлы структуры с тем же `<bpmn:categoryValueRef>`
    (`node['categories']`); имя группы — значение категории
    (`Diagram.category_values`).
    """
    by_cat = {}
    for g in diagram.groups.values():
        by_cat.setdefault(g.get('category'), []).append(g)
    out = {}
    for eid in elems:
        cats = diagram.nodes[eid].get('categories') or ()
        gs = [g for c in cats for g in by_cat.get(c, ())]
        if gs:
            out[eid] = gs
    return out


def group_frames(items, boxes):
    """Рамки групп: габарит элементов группы плюс GROUP_PAD по сторонам.

    Группа рисуется поверх схемы, захватывая все свои элементы: рамка —
    общий габарит боксов её элементов (чистые координаты шага 8),
    раздвинутый на GROUP_PAD. Кольцо резерва элементов группы под рамку
    вырастает (Ring.need_frame) — рамка лежит в кольце, а не поверх соседей.
    Подпись группы — имя категории — плашкой plate_size сверху по центру
    рамки (как в исходной схеме). Возвращает [{'id', 'x', 'y', 'w', 'h',
    'label'?}].
    """
    bb = {}
    for it in items:
        for g in it.get('groups', ()):
            acc = bb.setdefault(g['id'], {'name': g.get('name', ''),
                                          'x0': 1e18, 'y0': 1e18,
                                          'x1': -1e18, 'y1': -1e18})
            b = boxes[it['id']]
            acc['x0'] = min(acc['x0'], b[0])
            acc['y0'] = min(acc['y0'], b[1])
            acc['x1'] = max(acc['x1'], b[0] + b[2])
            acc['y1'] = max(acc['y1'], b[1] + b[3])
    out = []
    for gid, acc in bb.items():
        rect = {'id': gid,
                'x': acc['x0'] - GROUP_PAD, 'y': acc['y0'] - GROUP_PAD,
                'w': (acc['x1'] - acc['x0']) + 2 * GROUP_PAD,
                'h': (acc['y1'] - acc['y0']) + 2 * GROUP_PAD}
        name = (acc['name'] or '').strip()
        if name:
            w, h, _lines = plate_size(name)
            rect['label'] = {'x': rect['x'] + (rect['w'] - w) / 2.0,
                             'y': rect['y'], 'w': w, 'h': h}
        out.append(rect)
    return out


class Ring:
    """Кольцо резерва ячейки (шаг 2–3) — полоса по периметру ячейки.

    Ячейка слота (шаг 2): резерв элемента в центре, полосы резерва линий L
    над и под ним, кольцо резерва артефактов R по периметру. В кольце живут
    «объекты кольца» — всё, что привязано к элементу и лежит вокруг него:
    артефакты (сноска, объект данных, хранилище данных) и рамки групп.
    Кольцо у всех объектов элемента одно; его толщина R — максимум
    требований объектов кольца (`thickness`). Кольца соседних ячеек
    стыкуются по границам ячеек — кольца ячеек образуют сеть, поэтому
    обвести (рамкой группы, артефактом) можно что угодно.

    Кольцо задаётся прямоугольником ячейки (x0, y0, w, h) и толщиной r.
    Полосы кольца — стороны: 'b' (низ), 'r' (право), 't' (верх), 'l' (лево);
    артефакты встают в нижнюю и правую полосы, развод A14 — по всем.
    Методы:
      * thickness(arts, group_pads) — толщина кольца: R_min и требования
        объектов кольца (`need_artifact`, `need_frame`);
      * span(band, obj_w, obj_h) — свободный отрезок полосы (вне
        конфликтных зон: gap = max(L, G) от углов ячейки);
      * center(band, obj_w, obj_h) — левый верхний угол объекта в центре
        полосы (развод A14 по полосам кольца);
      * row(band, objs) — ряд объектов в полосе (по центру свободного
        отрезка, через gap);
      * span_need(band, objs, r) — какой длины должна быть ячейка, чтобы
        ряд объектов влез в полосу (для `required_cell`).
    """

    GAP = max(LINE_BAND, ARTIFACT_GAP)   # отступ от углов (конфликтных зон)

    def __init__(self, x0, y0, w, h, r):
        self.x0, self.y0, self.w, self.h = x0, y0, w, h
        self.r = r

    # --- требования объектов кольца к его толщине -------------------------

    @staticmethod
    def need_artifact(art):
        """Кольцо под артефакт: его высота (размер поперёк нижней полосы)
        и зазор G с двух сторон.

        Все артефакты элемента лежат рядком в нижней полосе кольца, поэтому
        толщина кольца — по самому высокому из них.
        """
        return art['h'] + 2 * ARTIFACT_GAP

    @staticmethod
    def need_frame(pad):
        """Кольцо под рамку группы: отступ рамки от элемента плюс зазор G."""
        return pad + ARTIFACT_GAP

    @staticmethod
    def thickness(arts=(), group_pads=()):
        """Толщина кольца ячейки: R_min и требования объектов кольца."""
        need = ARTIFACT_RING
        for art in arts:
            need = max(need, Ring.need_artifact(art))
        for pad in group_pads:
            need = max(need, Ring.need_frame(pad))
        return need

    # --- геометрия полос кольца -------------------------------------------

    def span(self, band, obj_w, obj_h):
        """Свободный отрезок полосы (lo, hi) — продольная координата начала
        объекта obj_w × obj_h вне конфликтных зон (gap от углов ячейки).

        Для 'b'/'t' — по x (ширина объекта), для 'l'/'r' — по y (высота).
        """
        if band in ('b', 't'):
            return (self.x0 + self.r + self.GAP,
                    self.x0 + self.w - self.r - self.GAP - obj_w)
        return (self.y0 + self.r + self.GAP,
                self.y0 + self.h - self.r - self.GAP - obj_h)

    def center(self, band, obj_w, obj_h):
        """Левый верхний угол объекта obj_w × obj_h в центре полосы."""
        if band == 'b':
            return (self.x0 + (self.w - obj_w) / 2.0,
                    self.y0 + self.h - self.r + (self.r - obj_h) / 2.0)
        if band == 't':
            return (self.x0 + (self.w - obj_w) / 2.0,
                    self.y0 + (self.r - obj_h) / 2.0)
        if band == 'r':
            return (self.x0 + self.w - self.r + (self.r - obj_w) / 2.0,
                    self.y0 + (self.h - obj_h) / 2.0)
        return (self.x0 + (self.r - obj_w) / 2.0,
                self.y0 + (self.h - obj_h) / 2.0)            # 'l'

    def row(self, band, objs):
        """Ряд объектов в полосе: по центру свободного отрезка, через GAP.

        Возвращает [{'art': объект, 'x', 'y'}] — левый верхний угол объекта
        в координатах ячейки.
        """
        out = []
        if not objs:
            return out
        horiz = band in ('b', 't')
        total = sum(o['w' if horiz else 'h'] for o in objs) \
            + self.GAP * (len(objs) - 1)
        lo, hi = self.span(band, 0.0, 0.0)
        cur = lo + max(0.0, (hi - lo - total) / 2.0)
        for o in objs:
            if horiz:
                y = (self.y0 + self.h - self.r + (self.r - o['h']) / 2.0
                     if band == 'b' else self.y0 + (self.r - o['h']) / 2.0)
                out.append({'art': o, 'x': cur, 'y': y})
                cur += o['w'] + self.GAP
            else:
                x = (self.x0 + self.w - self.r + (self.r - o['w']) / 2.0
                     if band == 'r' else self.x0 + (self.r - o['w']) / 2.0)
                out.append({'art': o, 'x': x, 'y': cur})
                cur += o['h'] + self.GAP
        return out

    @classmethod
    def span_need(cls, band, objs, r):
        """Длина ячейки вдоль полосы под ряд объектов: сумма длин +
        gap·(n+1) + 2·r (по краям — gap до конфликтных зон и толщина кольца).
        """
        if not objs:
            return 0.0
        horiz = band in ('b', 't')
        total = sum(o['w' if horiz else 'h'] for o in objs)
        return total + cls.GAP * (len(objs) + 1) + 2 * r


class Grid:
    """Сеть структуры: столбцы (шаг, ветка) × строки (роль, ветка)."""

    def __init__(self, n_steps, n_branches, n_roles):
        self.n_steps = n_steps
        self.n_branches = n_branches
        self.n_roles = n_roles
        self.cols = [(s, b) for s in range(1, n_steps + 1)
                     for b in range(1, n_branches + 1)]
        self.rows = [(r, b) for r in range(1, n_roles + 1)
                     for b in range(1, n_branches + 1)]
        self.col_index = {key: i for i, key in enumerate(self.cols)}
        self.row_index = {key: i for i, key in enumerate(self.rows)}
        self.widths = [CORRIDOR_MIN] * len(self.cols)
        self.heights = [CORRIDOR_MIN] * len(self.rows)

    def slot(self, step, branch, role):
        """Индексы (столбец, строка) слота элемента: ячейка (b, b) тайла."""
        return (self.col_index[(step, branch)],
                self.row_index[(role, branch)])


def required_cell(item):
    """Требуемый размер ячейки: габарит элемента + резервы + объекты кольца.

    Кольцо резерва R — по требованиям объектов кольца (Ring.thickness):
    артефакт центрируется в полосе кольца и отстоит от резерва элемента и
    от края ячейки не меньше чем на G; рамка группы — отступ GROUP_PAD от
    элемента плюс G. Все артефакты элемента лежат **рядком в нижней полосе**
    кольца (`Ring.row`, вне конфликтных зон — отступ gap = max(L, G) от
    углов), поэтому ячейка растёт под длину рядка (`Ring.span_need`) —
    по горизонтали; толщина кольца — по самому высокому артефакту.
    """
    ring = item.get('ring', ARTIFACT_RING)
    w = item['w'] + 2 * ring
    h = item['h'] + 2 * LINE_BAND + 2 * ring
    arts = list(item.get('artifacts', ()))
    w = max(w, Ring.span_need('b', arts, ring))    # рядок в нижней полосе
    return w, h


def build_network(diagram, sp_id=None):
    """Сеть структуры: элементы с позициями (ветка/шаг/роль/размер) и сетка.

    Координаты и размеры ячеек пока базовые — сетка получает размеры по
    мере размещения элементов (place). sp_id — id процесса (None — первый
    процесс) или подпроцесс (у подпроцесса одна роль: внутренности
    подпроцесса — вне дорожек laneSet). Дорожки процесса — свои
    (`Diagram.lanes_by_process`). Размер подпроцесса считает element_size —
    рекурсивным вызовом раскладки его структуры; она же кладётся в
    item['layout'].

    Кольцо резерва ячейки (`ring`) — по требованиям объектов кольца
    (Ring.thickness): артефакты и рамки групп (item['groups']).
    """
    if sp_id is None:
        sp_id = diagram.processes[0]
    is_process = sp_id in diagram.processes
    elems = structure_elements(diagram, sp_id)
    branch = assign_branches(diagram, elems)
    step = assign_steps(diagram, elems)
    if is_process:
        roles = assign_roles(diagram, elems, branch)
    else:                       # внутренности подпроцесса — одна дорожка
        roles = {eid: 1 for eid in elems}
    artifacts = element_artifacts(diagram, elems)
    groups = element_groups(diagram, elems)
    items = []
    for xml_idx, eid in enumerate(elems):
        size = element_size(diagram, eid)
        label = size['label']
        if label is not None:
            label = dict(label, text=diagram.nodes[eid]['name'])
        arts = artifacts.get(eid, [])
        grps = groups.get(eid, [])
        ring = Ring.thickness(arts, [GROUP_PAD] * len(grps))
        items.append({
            'id': eid,
            'tag': diagram.nodes[eid]['tag'],
            'attached': diagram.nodes[eid].get('attached'),
            'branch': branch[eid],
            'step': step[eid],
            'role': roles[eid],
            'w': size['w'], 'h': size['h'],     # габарит = форма (шаг 3)
            'shape': size['shape'],
            'label': label,
            'ring': ring,                       # толщина кольца резерва
            'artifacts': arts,
            'groups': grps,                     # группы элемента (рамка)
            'xml_idx': xml_idx,
            'layout': size.get('layout'),       # раскладка структуры подпроцесса
        })
    # пустая структура (процесс/подпроцесс без элементов) — законный случай:
    # сетка без столбцов и строк, шаги 3–8 над пустым набором ничего не делают
    n_branches = max((it['branch'] for it in items), default=0)
    n_steps = max((it['step'] for it in items), default=0)
    if is_process:
        n_roles = len(diagram.lanes_by_process.get(sp_id, [])) \
            or max((it['role'] for it in items), default=0)
    else:                       # структура подпроцесса — одна роль
        n_roles = 1
    return Grid(n_steps, n_branches, n_roles), items


def placement_order(items):
    """Порядок постановки: по шагам, внутри шага — по номерам веток."""
    return sorted(items, key=lambda it: (it['step'], it['branch'],
                                         it['role'], it['xml_idx']))


def offsets(sizes):
    """Накопленные координаты границ ячеек: len(sizes)+1 значений."""
    out = [0.0]
    for size in sizes:
        out.append(out[-1] + size)
    return out


def place(grid, item, widths=None, heights=None):
    """Новая геометрия сетки после постановки элемента (без мутации grid).

    Элемент занимает слот (step, branch, role): столбец (step, branch) и
    строка (role, branch) — коридоры ветки — обязаны стать не меньше
    требуемой ячейки элемента (max по уже размещённым).

    Пограничное событие своей ячейки не занимает — оно стоит на границе
    хозяина (attach_box): место в сетке его не растит.
    """
    widths = list(grid.widths if widths is None else widths)
    heights = list(grid.heights if heights is None else heights)
    if item.get('attached'):
        return widths, heights
    ci, ri = grid.slot(item['step'], item['branch'], item['role'])
    req_w, req_h = required_cell(item)
    widths[ci] = max(widths[ci], req_w)
    heights[ri] = max(heights[ri], req_h)
    return widths, heights


def element_center(widths, heights, col_idx, row_idx):
    """Центр ячейки слота: центр габарита = центр формы элемента."""
    xs = offsets(widths)
    ys = offsets(heights)
    return ((xs[col_idx] + xs[col_idx + 1]) / 2,
            (ys[row_idx] + ys[row_idx + 1]) / 2)


def artifact_rects(item, x0, y0, cell_w, cell_h):
    """Где лежат артефакты элемента в кольце его ячейки (координаты сетки).

    Кольцо (шаг 2–3, Ring): **все** артефакты элемента — рядком в нижней
    полосе кольца ('b'); полоса центрируется по свободному отрезку (вне
    конфликтных зон: отступ gap = max(L, G) от углов кольца) — Ring.row.
    Возвращает [{'art', 'x', 'y'}] — левый верхний угол габарита артефакта
    в координатах сетки.
    """
    ring = Ring(x0, y0, cell_w, cell_h, item.get('ring', ARTIFACT_RING))
    return ring.row('b', list(item.get('artifacts', ())))


# ============================================================================
# Шаг 4. Линии тока (sequence flow) — pseudocode/step-04
# ============================================================================

def handle(box, side):
    """Хендл (A7): середина стороны формы (x, y, w, h); у шлюза — вершина."""
    x, y, w, h = box
    if side == 'r':
        return (x + w, y + h / 2.0)
    if side == 'l':
        return (x, y + h / 2.0)
    if side == 'b':
        return (x + w / 2.0, y + h)
    return (x + w / 2.0, y)              # 't'


def element_box(it, grid, widths, heights):
    """Габарит элемента (x, y, w, h): центр — центр его ячейки-слота."""
    ci, ri = grid.slot(it['step'], it['branch'], it['role'])
    cx, cy = element_center(widths, heights, ci, ri)
    return (cx - it['w'] / 2.0, cy - it['h'] / 2.0, it['w'], it['h'])


def boundary_slots(items):
    """Место граничного события в ряду граничных событий своего хозяина.

    Возвращает {id события: (номер, всего)}. Номер — порядок объявления
    (порядок items = порядок XML); у хозяина с одним граничным событием —
    (0, 1). Несколько граничных событий одного хозяина разводятся по его
    нижней стороне равномерно (`attach_box`).
    """
    total = {}
    for it in items:
        if it.get('attached'):
            host = it['attached']
            total[host] = total.get(host, 0) + 1
    seen = {}
    out = {}
    for it in items:
        if it.get('attached'):
            host = it['attached']
            slot = seen.get(host, 0)
            seen[host] = slot + 1
            out[it['id']] = (slot, total[host])
    return out


def attach_box(host_box, w, h, slot=0, count=1):
    """Габарит пограничного события: центр — на нижней стороне хозяина.

    Один граничный — в BOUNDARY_INSET от его правого угла (круг на границе
    задачи, как в исходных схемах bpmn.io). Несколько граничных событий
    одного хозяина — равномерно по нижней стороне: первое (порядок XML) у
    правого угла, последнее — у левого (тот же BOUNDARY_INSET), остальные
    на равных интервалах. Своей ячейки у события нет."""
    hx, hy, hw, hh = host_box
    if count > 1:
        span = hw - 2.0 * BOUNDARY_INSET
        cx = hx + hw - BOUNDARY_INSET - slot * span / (count - 1)
    else:
        cx = hx + hw - BOUNDARY_INSET
    cy = hy + hh
    return (cx - w / 2.0, cy - h / 2.0, w, h)


def item_boxes(items, grid, widths, heights):
    """Габариты элементов структуры: обычный элемент — центр своей
    ячейки-слота; пограничное событие — на границе хозяина (attach_box)."""
    boxes = {}
    for it in items:
        if not it.get('attached'):
            boxes[it['id']] = element_box(it, grid, widths, heights)
    slots = boundary_slots(items)
    for it in items:
        if it.get('attached'):
            slot, count = slots[it['id']]
            boxes[it['id']] = attach_box(boxes[it['attached']],
                                         it['w'], it['h'], slot, count)
    return boxes


def grid_coords(grid, it):
    """A2: c, r — номера столбца и строки сетки (1-based), как в прототипе."""
    return (grid.col_index[(it['step'], it['branch'])] + 1,
            grid.row_index[(it['role'], it['branch'])] + 1)


def first_outgoing(diagram, node_id):
    """A5: первая исходящая связь узла (порядок XML)."""
    outs = diagram.nodes[node_id]['outgoing']
    return outs[0] if outs else None


def arrow_type(diagram, src, tgt, flow_id):
    """A6: тип стрелки — лестница условий (первое сработавшее).

    src, tgt — элементы с полями id, c, r. Шлюз — по подстроке 'Gateway'
    в id (A4); «верхняя ветка» — первая исходящая связь шлюза (A5).
    """
    right = src['c'] < tgt['c']
    down = src['r'] < tgt['r']
    up = src['r'] > tgt['r']
    s_gw = 'Gateway' in src['id']
    t_gw = 'Gateway' in tgt['id']
    if right and down and s_gw and flow_id != first_outgoing(diagram, src['id']):
        return 'bl'
    if right and down:
        return 'rt'
    if right and up and t_gw and flow_id != first_outgoing(diagram, tgt['id']):
        return 'rb'
    if right and up:
        return 'tl'
    if s_gw and t_gw and flow_id != first_outgoing(diagram, src['id']):
        return 'bb'
    if not right:
        return 'tt'
    return 'rl'


def route_sequence_flows(diagram, grid, items, widths, heights):
    """A1–A10: waypoints и подпись каждой sequenceFlow уровня процесса.

    Перебор — в порядке XML (diagram.flows хранит связи в порядке
    документа); связи, конец которых не в структуре (внутренние связи
    подпроцессов), пропускаются. Возвращает {flow_id: {'id', 'kind',
    'waypoints', 'label', 'name', 'type'}}; порядок ключей — порядок XML.

    Пограничное событие стоит на границе хозяина (`attach_box`): его
    исходящая ветка выходит из низа события вниз и идёт вбок к цели
    ('bl' — цель правее события, 'br' — левее) — как в исходных схемах.
    Если цель выше низа события, вбок от низа события к ней не прийти —
    вертикаль вверх разрезала бы событие и хозяина; такая ветка идёт
    обходом снизу (тип 'bb': вниз до низа своей строки, вбок, вверх в низ
    цели) — тем же типом, что обводная ветка шлюзов.
    """
    ext = []
    for it in items:
        e = dict(it)
        e['c'], e['r'] = grid_coords(grid, it)
        ext.append(e)
    by_id = {e['id']: e for e in ext}
    boxes = item_boxes(items, grid, widths, heights)
    ys = offsets(heights)
    out = {}
    for fid, f in diagram.flows.items():
        src = by_id.get(f['source'])
        tgt = by_id.get(f['target'])
        if src is None or tgt is None:
            continue
        if src.get('attached'):
            sb = boxes[src['id']]
            tb = boxes[tgt['id']]
            right = (tb[0] + tb[2] / 2.0) >= (sb[0] + sb[2] / 2.0)
            # Цель выше низа события — из низа события вверх не пройти: круг
            # события стоит на нижней стороне хозяина, и вертикаль вверх
            # разрезала бы и событие, и хозяина. Такая ветка идёт обходом
            # снизу (тип bb) — под своим хозяином, как обводная ветка шлюзов.
            above = (tb[1] + tb[3] / 2.0) < (sb[1] + sb[3])
            a_type = 'bb' if above else ('bl' if right else 'br')
        else:
            a_type = arrow_type(diagram, src, tgt, fid)
        first = handle(boxes[src['id']], a_type[0])
        last = handle(boxes[tgt['id']], a_type[1])
        if a_type in ('bl', 'tl', 'br'):
            wps = [first, (first[0], last[1]), last]
        elif a_type in ('rb', 'rt'):
            wps = [first, (last[0], first[1]), last]
        elif a_type == 'bb':
            # пограничное событие своей ячейки не занимает (едет с хозяином):
            # его строка для обхода — строка хозяина
            host = src.get('attached')
            r_src = by_id[host]['r'] if host in by_id else src['r']
            lower_row = max(r_src, tgt['r'])
            y_bb = ys[lower_row]           # нижняя граница строки lower_row
            wps = [first, (first[0], y_bb), (last[0], y_bb), last]
        else:                              # rl, tt
            wps = [first, last]
        label = (first[0] + VISUAL_INDENT / 2.0,
                 first[1] + VISUAL_INDENT / 2.0)
        out[fid] = {'id': fid, 'kind': 'sequence', 'waypoints': wps,
                    'label': label, 'name': f.get('name', ''), 'type': a_type}
    attached = {it['id']: it['attached'] for it in items
                if it.get('attached')}
    resolve_port_conflicts(out, diagram, boxes, attached)   # A15
    return out


# --- A15. Порт: вход и выход на одной стороне -------------------------------

def z_bend_x(side, first, last, src_id, tgt_id, boxes):
    """X вертикали Z-стрелки — середина свободного коридора у выхода.

    Коридор — от точки выхода вбок до ближайшего препятствия на пути
    вертикали (бокс, пересекающий её по y: его ближняя к источнику сторона)
    или до края цели. Выход направо — коридор вправо от правого края
    источника (до левого края цели), налево — влево от левого края.
    Середина коридора — всегда, и когда коридор пуст (край цели не дальше
    края источника): ломаная Z-типа остаётся трёхзвенной, а нулевое или
    короткое звено отбрасывает кандидата (`route_ok`) и сдвиг (`valid_geo`:
    колено не короче SPACE) — стрелка не вырождается в линию вдоль границы
    своих элементов.
    """
    y0, y1 = sorted((first[1], last[1]))
    if side == 'r':
        lo, hi = first[0], last[0]
        for bid, b in boxes.items():
            if bid == src_id or bid == tgt_id:
                continue
            if b[1] + EPS < y1 and b[1] + b[3] > y0 + EPS \
                    and lo + EPS < b[0] < hi:
                hi = b[0]
    else:                                     # 'l'
        lo, hi = last[0], first[0]
        for bid, b in boxes.items():
            if bid == src_id or bid == tgt_id:
                continue
            if b[1] + EPS < y1 and b[1] + b[3] > y0 + EPS \
                    and lo < b[0] + b[2] < hi - EPS:
                lo = b[0] + b[2]
    return (lo + hi) / 2.0


def z_waypoints(fd, t, boxes):
    """Ломаная Z-стрелки: тип `t` — выход (r/l), вход, 'z' (лишнее звено).

    Выход из бокового джойнта, вертикаль по середине свободного коридора,
    вход в тот же джойнт цели: [first, (X, y_first), (X, y_last), last].
    Звенья не убираются (в отличие от L-ломаных): пустой или узкий коридор
    даёт нулевое/короткое звено, и геометрия невалидна (колено короче
    SPACE) — стрелка остаётся трёхзвенной и не вырождается в линию вдоль
    границы своих элементов.
    """
    src, tgt = boxes[fd['src']], boxes[fd['tgt']]
    first = handle(src, t[0])
    last = handle(tgt, t[1])
    x = z_bend_x(t[0], first, last, fd['src'], fd['tgt'], boxes)
    return [first, (x, first[1]), (x, last[1]), last]


def route_ok(fd, wps, boxes, attached=None):
    """Кандидат ломаной стрелки геометрически корректен (как valid_geo).

    Отрезки осевые; внутренность боксов (всех — и своих концов тоже) не
    пересекается; к чужим боксам (кроме своих концов и их пограничных
    событий) — не ближе SPACE; колено ломаной с изгибом — не короче SPACE.
    Те же требования, что у valid_geo шага 8: иначе геометрия шага 4 не
    пройдёт его проверку, и сжатие полос не пойдёт.
    """
    att = attached or {}
    skip = {fd['src'], fd['tgt'], att.get(fd['src']), att.get(fd['tgt'])}
    skip.update(att)
    for p, q in zip(wps, wps[1:]):
        if _seg_orient(p, q) in (None, 'd'):
            return False
        if len(wps) > 2 \
                and abs(p[0] - q[0]) + abs(p[1] - q[1]) < SPACE - EPS:
            return False
        for bid, box in boxes.items():
            if _seg_hits_rect(p, q, box):
                return False
            if bid not in skip and rect_seg_dist(box, p, q) < SPACE - EPS:
                return False
    return True


def resolve_port_conflicts(flows, diagram, boxes, attached):
    """A15. Порт элемента — не вход и выход разом.

    Если на сторону элемента входит стрелка (её последняя точка — хендл
    стороны) и с той же стороны выходит другая (первая точка — тот же
    хендл), выходящая стрелка уходит из бокового джойнта в сторону цели:
    правого, если цель правее источника, иначе левого. Кандидаты — первый
    подошедший (геометрия корректна по `route_ok`, порт выхода не занят
    входом другой стрелки):
      1) тот же джойнт входа цели, +1 звено — Z-ломаная: вбок от выхода,
         вертикаль по середине свободного коридора, вбок в джойнт входа
         (тип s+t+'z', s ∈ {r, l}, t ∈ {l, r});
      2) ближний вертикальный джойнт цели — низ, если цель выше, верх,
         если ниже: вбок, вертикаль — без лишнего звена (тип rb/rt);
    затем то же от противоположного бокового джойнта. Не подошёл ни один
    кандидат — остаётся прежняя ломаная.

    Правка — только здесь, на шаге 4: геометрия стрелки выбирается один
    раз и дальше (шаги 5, 8, 9) заморожена.
    """
    ports = {}
    for fid, fl in flows.items():
        wps = fl['waypoints']
        k0 = (round(wps[0][0], 4), round(wps[0][1], 4))
        k1 = (round(wps[-1][0], 4), round(wps[-1][1], 4))
        ports.setdefault(k0, {'out': [], 'in': []})['out'].append(fid)
        ports.setdefault(k1, {'out': [], 'in': []})['in'].append(fid)
    todo = []
    for uses in ports.values():
        if uses['out'] and uses['in']:
            todo.extend(uses['out'])
    for fid in todo:
        fl = flows[fid]
        f = diagram.flows[fid]
        src_id, tgt_id = f['source'], f['target']
        sb, tb = boxes[src_id], boxes[tgt_id]
        entry = fl['type'][1]
        side = 'r' if (tb[0] + tb[2] / 2.0) > (sb[0] + sb[2] / 2.0) else 'l'
        near = 'b' if (tb[1] + tb[3] / 2.0) < (sb[1] + sb[3] / 2.0) else 't'
        cands = []
        for s in (side, 'l' if side == 'r' else 'r'):
            if entry in ('l', 'r'):
                cands.append(s + entry + 'z')
            cands.append(s + near)
        fd = {'src': src_id, 'tgt': tgt_id}
        for nt in cands:
            hp = handle(sb, nt[0])
            uses = ports.get((round(hp[0], 4), round(hp[1], 4)))
            if uses and uses['in']:
                continue                       # порт выхода занят входом
            if nt.endswith('z'):
                wps = z_waypoints(fd, nt, boxes)
            else:
                first = handle(sb, nt[0])
                last = handle(tb, nt[1])
                wps = [first, (last[0], first[1]), last]
                wps = [p for i, p in enumerate(wps)
                       if i == 0 or abs(p[0] - wps[i - 1][0]) > EPS
                       or abs(p[1] - wps[i - 1][1]) > EPS]
            if len(wps) >= 2 and route_ok(fd, wps, boxes, attached):
                fl['type'] = nt
                fl['waypoints'] = wps
                fl['label'] = (wps[0][0] + VISUAL_INDENT / 2.0,
                               wps[0][1] + VISUAL_INDENT / 2.0)
                break


# --- A14. Развод артефактов с линиями --------------------------------------

def _seg_crosses_rect(p, q, rect, eps=1e-6):
    """Пересекает ли отрезок p–q внутренность прямоугольника (x, y, w, h)."""
    x, y, w, h = rect
    x0, y0, x1, y1 = x + eps, y + eps, x + w - eps, y + h - eps
    sx0, sx1 = min(p[0], q[0]), max(p[0], q[0])
    sy0, sy1 = min(p[1], q[1]), max(p[1], q[1])
    return sx0 < x1 and sx1 > x0 and sy0 < y1 and sy1 > y0


def _art_blocked(rect, segs, space=SPACE):
    """Габарит артефакта мешает линиям: пересекают или подходят ближе space.

    Тот же клиренс, что у `valid_geo` шага 8 (SPACE): развод A14 обязан
    отодвинуть артефакт от линии на SPACE — иначе геометрия после шага 4
    не проходит valid шага 8, и полосное сжатие не идёт вовсе.
    """
    for p, q in segs:
        if _seg_crosses_rect(p, q, rect) \
                or rect_seg_dist(rect, p, q) < space - EPS:
            return True
    return False


def _art_rects_hit(rect, rects):
    """Габарит наезжает хоть на один из уже поставленных прямоугольников."""
    for r in rects:
        if _rects_overlap(rect, r):
            return True
    return False


def resolve_artifacts(grid, items, widths, heights, flows, slots=None):
    """A14: развод артефактов с линиями — линия пересекла, артефакт в сторону.

    Артефакт лежит в нижней полосе кольца **своего элемента**: кольцо
    артефактов — это собственная (минимальная) ячейка элемента
    (`required_cell`), центрированная на нём (`Ring`); фактическая ячейка
    сетки может быть больше (общие столбец и строка) — лишнее поле остаётся
    пустым, артефакты к нему не привязаны.
    `slots` — {id элемента: (ci, ri)}: слоты после сжатия (шаг 5), если
    геометрия уже не совпадает с сеткой шага 3; по умолчанию — grid.slot.
    После расчёта линий для каждого артефакта:
      1) если ни один сегмент линии не пересекает его габарит (и не подходит
         ближе `SPACE`) и он не наезжает на уже поставленный артефакт этого
         элемента — остаётся;
      2) иначе сдвигается вдоль своей полосы (по x) на минимальный сдвиг,
         освобождающий от всех линий и соседей (при равной близости —
         левее); сдвиг не выходит за свободный отрезок полосы (вне
         конфликтных зон: `[R+gap, W−R−gap]`, `gap = max(L, G)`);
      3) если в полосе места нет — переносится в другую полосу кольца:
         левее ('l'), затем выше ('t'), затем правее ('r') — только если
         полоса вмещает артефакт по толщине (`ring ≥ размер поперёк + 2·G`)
         и свободна;
      4) если свободного места нет нигде — остаётся на месте.

    `flows` — {flow_id: {'waypoints': [...]}} (маршруты sequence flow).
    Возвращает {id элемента: [{'art', 'x', 'y'}, ...]} в координатах сетки.
    """
    xs = offsets(widths)
    ys = offsets(heights)
    segs = []
    for fl in flows.values():
        wps = fl['waypoints']
        segs.extend(zip(wps, wps[1:]))
    out = {}
    for it in items:
        arts = list(it.get('artifacts', ()))
        if not arts:
            continue
        if slots is not None:
            ci, ri = slots[it['id']]
        else:
            ci, ri = grid.slot(it['step'], it['branch'], it['role'])
        cx, cy = element_center(widths, heights, ci, ri)
        rw, rh = required_cell(it)
        ring = Ring(cx - rw / 2.0, cy - rh / 2.0, rw, rh,
                    it.get('ring', ARTIFACT_RING))
        places = artifact_rects(it, ring.x0, ring.y0, ring.w, ring.h)
        taken = []
        todo = []
        for pl in places:
            art = pl['art']
            rect = (pl['x'], pl['y'], art['w'], art['h'])
            if _art_blocked(rect, segs):
                todo.append(pl)
            else:
                taken.append(rect)
        for pl in todo:
            art = pl['art']
            w, h = art['w'], art['h']
            x, y = pl['x'], pl['y']
            # 1) сдвиг вдоль своей (нижней) полосы кольца: свободный отрезок
            # вне конфликтных зон (span), а если в нём места нет — до края
            # полосы (GAP от края): тесной геометрии не бывает — артефакт
            # уходит от линии, пока в полосе есть хоть какое-то место
            # (ближайшее к текущему положение — первым)
            lo, hi = ring.span('b', w, h)
            lo = min(lo, ring.x0 + ring.GAP)
            hi = max(hi, ring.x0 + ring.w - ring.GAP - w)
            best = None
            if hi >= lo - 1e-9:
                cands = {lo, hi}
                for p, q in segs:
                    cands.add(min(p[0], q[0]) - w)
                    cands.add(max(p[0], q[0]))
                for c in sorted(cands, key=lambda t: (abs(t - x), t)):
                    if c < lo - 1e-9 or c > hi + 1e-9:
                        continue
                    rect = (c, y, w, h)
                    if not _art_blocked(rect, segs) \
                            and not _art_rects_hit(rect, taken):
                        best = c
                        break
            if best is not None:
                pl['x'] = best
                taken.append((pl['x'], pl['y'], w, h))
                continue
            # 2) другая полоса кольца: левее, выше, правее
            for nb in ('l', 't', 'r'):
                across = w if nb in ('l', 'r') else h
                if ring.r < across + 2 * ARTIFACT_GAP - EPS:
                    continue
                cand = ring.center(nb, w, h)
                rect = (cand[0], cand[1], w, h)
                if not _art_blocked(rect, segs) \
                        and not _art_rects_hit(rect, taken):
                    pl['x'], pl['y'] = cand
                    break
            taken.append((pl['x'], pl['y'], w, h))
        out[it['id']] = places
    return out


# ============================================================================
# Шаг 5. Сжатие раскладки — pseudocode/step-05
# ============================================================================

def _seg_orient(p, q):
    """Ориентация отрезка: 'h', 'v', None (точка) или 'd' (диагональ)."""
    if abs(p[1] - q[1]) < EPS:
        return None if abs(p[0] - q[0]) < EPS else 'h'
    if abs(p[0] - q[0]) < EPS:
        return 'v'
    return 'd'


def _rects_overlap(a, b, eps=EPS):
    """Прямоугольники пересекаются (касание — не пересечение)."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return (ax + eps < bx + bw and bx + eps < ax + aw and
            ay + eps < by + bh and by + eps < ay + ah)


def _seg_hits_rect(p, q, rect, eps=EPS):
    """Отрезок пересекает внутренность прямоугольника (x, y, w, h).

    Отрезок любой ориентации: у ассоциаций (и у обходного маршрута потока
    сообщений) звенья диагональные — габарит такого отрезка запрещал бы
    плашке место во всём своём прямоугольнике, поэтому отрезок отсекается
    прямоугольником (Лианг–Барски). Конец на границе (точка крепления на
    стороне бокса) внутренность не задевает; у осевых отрезков результат
    тот же, что у теста по габариту.
    """
    x, y, w, h = rect
    x0, y0, x1, y1 = x + eps, y + eps, x + w - eps, y + h - eps
    if x1 <= x0 or y1 <= y0:
        return False
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for d, lo, hi, c in ((dx, x0, x1, p[0]), (dy, y0, y1, p[1])):
        if abs(d) < eps:                # сторона отрезка — точка на оси:
            if c <= lo or c >= hi:      # проходит ли она полосу?
                return False
            continue
        ta = (lo - c) / d
        tb = (hi - c) / d
        if ta > tb:
            ta, tb = tb, ta
        t0 = max(t0, ta)
        t1 = min(t1, tb)
        if t0 >= t1:
            return False
    return True


def _seg_hits_seg(p, q, r, s, eps=EPS):
    """Осевые отрезки p–q и r–s пересекаются или накладываются.

    Касание концом в конец (общая точка-порт) пересечением не считается:
    пересечение/наложение — только по внутренним точкам отрезков.
    """
    h1 = abs(p[1] - q[1]) < eps
    h2 = abs(r[1] - s[1]) < eps
    if h1 and h2:
        if abs(p[1] - r[1]) >= eps:
            return False
        a0, a1 = sorted((p[0], q[0]))
        b0, b1 = sorted((r[0], s[0]))
        return min(a1, b1) - max(a0, b0) > eps
    if not h1 and not h2:
        if abs(p[0] - r[0]) >= eps:
            return False
        a0, a1 = sorted((p[1], q[1]))
        b0, b1 = sorted((r[1], s[1]))
        return min(a1, b1) - max(a0, b0) > eps
    if h1:
        return (min(p[0], q[0]) + eps < r[0] < max(p[0], q[0]) - eps
                and min(r[1], s[1]) + eps < p[1] < max(r[1], s[1]) - eps)
    return (min(r[0], s[0]) + eps < p[0] < max(r[0], s[0]) - eps
            and min(p[1], q[1]) + eps < r[1] < max(p[1], q[1]) - eps)


def _flows_clash(a, b):
    """Две стрелки сталкиваются: их отрезки пересекаются или накладываются.

    Ствол — общий конец-порт (несколько веток из одного порта или в один
    порт: первый выход шлюза вбок, остальные вниз и т.п.) — не столкновение.
    """
    wa, wb = a['waypoints'], b['waypoints']
    for x in (wa[0], wa[-1]):
        for y in (wb[0], wb[-1]):
            if abs(x[0] - y[0]) < EPS and abs(x[1] - y[1]) < EPS:
                return False
    for p, q in zip(wa, wa[1:]):
        for r, s in zip(wb, wb[1:]):
            if _seg_hits_seg(p, q, r, s):
                return True
    return False


def flows_clashes(flows):
    """Число сталкивающихся пар стрелок структуры (`_flows_clash`).

    Линии — коллайдеры: сжатие (шаг 5 поэлементно, шаг 8 полосами) не
    увеличивает это число — сдвиг не растягивает стрелки сквозь чужие и не
    сливает их в одну линию. Столкновения, унаследованные с шага 4 (ломаная
    там выбрана по боксам), не запрет — их сжатие, где может, разводит.
    """
    fls = list(flows)
    n = 0
    for i in range(len(fls)):
        for j in range(i + 1, len(fls)):
            if _flows_clash(fls[i], fls[j]):
                n += 1
    return n


def grid_flow_type(fd, pos):
    """Тип стрелки — заморожен с шага 4: сжатие не меняет геометрию стрелки.

    Тип (`fd['type']`) и ломаная — те же, что посчитал шаг 4 (лестница A6 и
    хендлы сторон, `route_sequence_flows`): сдвиг элемента двигает только
    его точку крепления, форма стрелки остаётся прежней.

    Единственное допустимое изменение — удаление вертикального звена при
    вертикальном сжатии: цель пришла в строку источника (`r(s) == r(t)`),
    вертикаль не нужна — стрелка становится прямой (`rl` вправо, `tt`
    иначе). Это же — для Z-стрелки (тип ...+'z', A15). Любое другое
    изменение геометрии (новый излом, другая сторона крепления) —
    невалидный шаг сжатия: каноническая ломаная замороженного типа даёт
    диагональ или задевает бокс, и сдвиг отбрасывает `valid_grid`.
    """
    t = fd['type']
    if fd.get('from_boundary'):
        return t                   # ветка пограничного события — своя форма
    cs, rs = pos[fd['src']]
    ct, rt = pos[fd['tgt']]
    if (t in ('bl', 'tl', 'rb', 'rt', 'br') or t.endswith('z')) and rs == rt:
        return 'rl' if cs < ct else 'tt'
    return t


def grid_waypoints(fd, t, boxes, ys, pos):
    """Ломаная стрелки типа t (формулы A8-A9); t — из grid_flow_type.

    Z-тип (A15, ...+'z') — своя ломаная (`z_waypoints`): выход из бокового
    джойнта, вертикаль по середине свободного коридора, вход в джойнт.
    Нулевые отрезки (совпавшие соседние точки) убираются: если последний
    отрезок стал равен нулю — он просто исчезает. У Z-типа звенья не
    убираются: пустой коридор — невалидная геометрия (колено).
    """
    if t.endswith('z'):
        return z_waypoints(fd, t, boxes)
    src, tgt = boxes[fd['src']], boxes[fd['tgt']]
    first = handle(src, t[0])
    last = handle(tgt, t[1])
    if t in ('bl', 'tl', 'br'):
        wps = [first, (first[0], last[1]), last]
    elif t in ('rb', 'rt'):
        wps = [first, (last[0], first[1]), last]
    elif t == 'bb':
        lower = max(pos[fd['src']][1], pos[fd['tgt']][1])
        yb = ys[lower + 1]                        # низ нижней из строк
        wps = [first, (first[0], yb), (last[0], yb), last]
    else:                                          # rl, tt
        wps = [first, last]
    out = [wps[0]]
    for p in wps[1:]:
        if abs(p[0] - out[-1][0]) < EPS and abs(p[1] - out[-1][1]) < EPS:
            continue                               # нулевой отрезок
        out.append(p)
    return out


def derive_grid(state):
    """Боксы элементов и ломаные стрелок по текущей сетке (чистая функция).

    Тип каждой стрелки — замороженный тип шага 4 (`grid_flow_type`): форма
    стрелки при сжатии не меняется, кроме удаления вертикального звена,
    когда цель пришла в строку источника.
    """
    xs = offsets(state['widths'])
    ys = offsets(state['heights'])
    boxes = {}
    att = state.get('attached', {})
    for it in state['items']:
        if it['id'] in att:
            continue                   # пограничное — ниже, от хозяина
        ci, ri = state['pos'][it['id']]
        cx = (xs[ci] + xs[ci + 1]) / 2.0
        cy = (ys[ri] + ys[ri + 1]) / 2.0
        boxes[it['id']] = (cx - it['w'] / 2.0, cy - it['h'] / 2.0,
                           it['w'], it['h'])
    slots = boundary_slots(state['items']) if att else {}
    for it in state['items']:          # пограничное — на границе хозяина
        if it['id'] in att:
            slot, count = slots[it['id']]
            boxes[it['id']] = attach_box(boxes[att[it['id']]],
                                         it['w'], it['h'], slot, count)
    flows = []
    for fd in state['flow_defs']:
        t = grid_flow_type(fd, state['pos'])
        wps = grid_waypoints(fd, t, boxes, ys, state['pos'])
        flows.append({
            'id': fd['id'], 'kind': 'sequence', 'waypoints': wps,
            'label': (wps[0][0] + VISUAL_INDENT / 2.0,
                      wps[0][1] + VISUAL_INDENT / 2.0),
            'name': fd['name'], 'type': t,
        })
    return boxes, flows


def valid_grid(state, boxes, flows):
    """Схема корректна: отрезки только осевые (без диагоналей), боксы
    элементов не пересекаются, ни один отрезок не пересекает внутренность
    бокса элемента; у ломаной с изгибом (3 точки и больше) каждый отрезок
    не короче SPACE — колено не схлопывается (то же требование, что у
    valid_geo шага 8: иначе геометрия шага 5 не пройдёт его проверку и
    полосное сжатие не пойдёт)."""
    for fl in flows:
        wps = fl['waypoints']
        for p, q in zip(wps, wps[1:]):
            o = _seg_orient(p, q)
            if o in (None, 'd'):
                return False            # нулевой/диагональный отрезок
            if len(wps) > 2 \
                    and abs(p[0] - q[0]) + abs(p[1] - q[1]) < SPACE - EPS:
                return False            # колено короче запаса пространства
    ids = list(boxes)
    att = state.get('attached', {})
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if _rects_overlap(boxes[ids[i]], boxes[ids[j]]):
                if att.get(ids[i]) == ids[j] or att.get(ids[j]) == ids[i]:
                    continue               # пограничное на границе хозяина
                return False
    for fl in flows:
        wps = fl['waypoints']
        for p, q in zip(wps, wps[1:]):
            for box in boxes.values():
                if _seg_hits_rect(p, q, box):
                    return False
    return True


def build_state(grid, items, diagram, flows, widths, heights):
    """Начальное состояние сжатия: слоты шага 3, размеры сетки, стрелки.

    В flow_defs — замороженный тип стрелки шага 4 (`type`; сжатие геометрию
    стрелки не меняет — `grid_flow_type`) и входы лестницы A6 для справки:
    шлюз ли конец (`gw_*`) и его первая исходящая связь (`first_*`,
    «верхняя ветка»).
    """
    pos = {}
    for it in items:
        pos[it['id']] = grid.slot(it['step'], it['branch'], it['role'])
    attached = {it['id']: it['attached'] for it in items
                if it.get('attached')}
    for eid, host in attached.items():       # пограничное — в ячейке хозяина
        pos[eid] = pos[host]
    req = {}
    for it in items:
        req[it['id']] = (0.0, 0.0) if it.get('attached') \
            else required_cell(it)
    # дорожка (роль) элемента: верхняя строка её диапазона — выше сдвиг
    # запрещён (элемент не может поменять дорожку)
    role_top = {}
    for it in items:
        role_top[it['id']] = grid.row_index[(it['role'], 1)]
    flow_defs = []
    for fid, fl in flows.items():          # порядок XML
        f = diagram.flows[fid]
        src, tgt = f['source'], f['target']
        outs_s = diagram.nodes[src]['outgoing']
        outs_t = diagram.nodes[tgt]['outgoing']
        flow_defs.append({
            'id': fid, 'type': fl['type'], 'src': src, 'tgt': tgt,
            'name': fl.get('name', ''),
            'gw_src': 'Gateway' in src, 'gw_tgt': 'Gateway' in tgt,
            'first_src': outs_s[0] if outs_s else None,
            'first_tgt': outs_t[0] if outs_t else None,
            'from_boundary': src in attached,
        })
    return {
        'items': items, 'req': req, 'flow_defs': flow_defs,
        'widths': list(widths), 'heights': list(heights), 'pos': pos,
        'role_top': role_top, 'attached': attached,
    }


def _recalc(sizes, pos, req, axis, changed):
    """Пересчёт размеров затронутых полос (столбцов или строк) по составу."""
    out = list(sizes)
    idx = 0 if axis == 'h' else 1
    for k in changed:
        out[k] = MIN_SIZE
    for iid, cell in pos.items():
        if cell[idx] in changed:
            out[cell[idx]] = max(out[cell[idx]], req[iid][idx])
    return out


def try_step(state, eid, axis):
    """Пробный сдвиг элемента на одну колонку левее ('h') / строку выше ('v').

    По вертикали элемент не выходит из своей дорожки (роли): выше верхней
    строки диапазона роли — нельзя (элемент не меняет дорожку).
    Сдвиг не увеличивает число столкновений стрелок (линии — коллайдеры:
    пересечение/наложение отрезков чужих стрелок; стволы не в счёт).
    Возвращает новое состояние (с пересчитанной сеткой), если после сдвига
    схема корректна, иначе None.
    """
    ci, ri = state['pos'][eid]
    if axis == 'h':
        if ci == 0:
            return None
        new_pos = (ci - 1, ri)
        changed = (ci - 1, ci)
    else:
        if ri == 0 or ri - 1 < state['role_top'][eid]:
            return None
        new_pos = (ci, ri - 1)
        changed = (ri - 1, ri)
    pos = dict(state['pos'])
    pos[eid] = new_pos
    for a, host in state.get('attached', {}).items():
        if host == eid:
            pos[a] = new_pos           # пограничное едет со своим хозяином
    nxt = dict(state)
    nxt['pos'] = pos
    if axis == 'h':
        nxt['widths'] = _recalc(state['widths'], pos, state['req'], 'h',
                                changed)
    else:
        nxt['heights'] = _recalc(state['heights'], pos, state['req'], 'v',
                                 changed)
    boxes, flows = derive_grid(nxt)
    if not valid_grid(nxt, boxes, flows):
        return None
    base = state.get('clash')
    if base is None:                   # число столкновений текущего состояния
        base = flows_clashes(derive_grid(state)[1])
    clash = flows_clashes(flows)
    if clash > base:
        return None                    # сдвиг добавил пересечений линий
    nxt['clash'] = clash
    return nxt


def _elem_at(state, ci, ri):
    """Элемент ячейки (пограничные не считаются — они на границе хозяина)."""
    att = state.get('attached', {})
    for iid, cell in state['pos'].items():
        if cell == (ci, ri) and iid not in att:
            return iid
    return None


def _analyze(state, eid, ci, ri, axis, log, info):
    """Анализ элемента в ячейке (ci, ri): пробные сдвиги до первой неудачи.

    В журнал пишется КАЖДАЯ ячейка сканирования — и со сдвигом, и без
    (steps = 0): по журналу строится анимация сканирования.
    """
    trial = state
    steps = 0
    while True:
        nxt = try_step(trial, eid, axis)
        if nxt is None:
            break
        trial = nxt
        steps += 1
    log.append({'el': eid, 'axis': axis, 'cell': (ci, ri), 'from': (ci, ri),
                'to': trial['pos'][eid], 'steps': steps,
                'pass': info['pass'], 'round': info['round'],
                'state': trial if steps else None})
    return trial, steps


def _scan(log, ci, ri, axis, info):
    """Пустая ячейка, которую проходит скан (без элемента) — для анимации."""
    log.append({'el': None, 'axis': axis, 'cell': (ci, ri), 'steps': 0,
                'pass': info['pass'], 'round': info['round']})


def h_pass(state, log, info):
    """Горизонтальный проход: строки сверху вниз, ячейки слева направо.

    Скан в строке идёт по широким столбцам (мелкие коридоры g не
    выделяются) от первого элемента строки до последнего; в журнал
    попадает каждая такая ячейка — пустая (скан) и с элементом (анализ).
    """
    moved = 0
    for ri in range(len(state['heights'])):
        cols = [c for c, r in state['pos'].values() if r == ri]
        if not cols:
            continue                         # пустая строка — скан пропускает
        lo, hi = min(cols), max(cols)
        for ci in range(lo, hi + 1):
            if state['widths'][ci] <= MIN_SIZE:
                continue                     # мелкий столбец не выделяем
            eid = _elem_at(state, ci, ri)
            if eid is None:
                _scan(log, ci, ri, 'h', info)
                continue
            state, steps = _analyze(state, eid, ci, ri, 'h', log, info)
            if steps:
                moved += 1
    return state, moved


def v_pass(state, log, info):
    """Вертикальный проход: столбцы слева направо, ячейки сверху вниз.

    Скан в столбце идёт по строкам от верхнего элемента столбца до
    нижнего; мелкие строки (коридоры g) не выделяются.
    """
    moved = 0
    for ci in range(len(state['widths'])):
        rows = [r for c, r in state['pos'].values() if c == ci]
        if not rows:
            continue
        lo, hi = min(rows), max(rows)
        for ri in range(lo, hi + 1):
            if state['heights'][ri] <= MIN_SIZE:
                continue                     # мелкая строка не выделяется
            eid = _elem_at(state, ci, ri)
            if eid is None:
                _scan(log, ci, ri, 'v', info)
                continue
            state, steps = _analyze(state, eid, ci, ri, 'v', log, info)
            if steps:
                moved += 1
    return state, moved


def compress(state, log=None):
    """Сжатие: H-проходы до стабилизации, V-проходы до стабилизации, ... —
    пока очередная пара (V + H) не даст ни одного сдвига.

    Столбцы и строки не удаляются (никакой свёртки таблицы): только
    сдвиги элементов — пустые полосы остаются коридорами g.
    """
    if log is None:
        log = []
    pass_no = 0
    round_no = 0
    while True:
        round_no += 1
        n0 = len(log)
        while True:                        # горизонталь до стабилизации
            pass_no += 1
            state, ch = h_pass(state, log,
                               {'pass': pass_no, 'round': round_no})
            if not ch:
                break
        while True:                        # вертикаль до стабилизации
            pass_no += 1
            state, ch = v_pass(state, log,
                               {'pass': pass_no, 'round': round_no})
            if not ch:
                break
        if not any(e['steps'] for e in log[n0:]):  # пара (V + H) пустая
            break
    return state, log


# ============================================================================
# Шаг 6. Потоки сообщений и ассоциации — pseudocode/step-06
# ============================================================================

def stub_l(box):
    """Ось левого створа элемента: x + PORT."""
    return box[0] + PORT


def stub_r(box):
    """Ось правого створа элемента: x + w − PORT."""
    return box[0] + box[2] - PORT


def _v_clear(x, y0, y1, boxes, skip):
    """Вертикальный отрезок x, y0..y1 не пересекает внутренности боксов."""
    lo, hi = (y0, y1) if y0 <= y1 else (y1, y0)
    for bid, (bx, by, bw, bh) in boxes.items():
        if bid in skip:
            continue
        if bx + EPS < x < bx + bw - EPS \
                and lo < by + bh - EPS and hi > by + EPS:
            return False
    return True


def _h_clear(x0, x1, y, boxes, skip):
    """Горизонтальный отрезок y, x0..x1 не пересекает внутренности боксов."""
    lo, hi = (x0, x1) if x0 <= x1 else (x1, x0)
    for bid, (bx, by, bw, bh) in boxes.items():
        if bid in skip:
            continue
        if by + EPS < y < by + bh - EPS \
                and lo < bx + bw - EPS and hi > bx + EPS:
            return False
    return True


def route_ports(src_id, tgt_id, boxes):
    """Порты линии сообщения/ассоциации: (xs, y_s, xt, y_t, режим).

    У элемента четыре створа (модель ячейки задачи, шаг 2): два исходящих —
    сверху и снизу, два входящих — сверху и снизу. Створ выбирается по
    положению цели (сравнение центров по вертикали):
      * цель ниже ('down') — выход снизу слева (исходящий нижний), вход
        сверху слева (входящий верхний);
      * цель выше ('up') — выход сверху справа (исходящий верхний), вход
        снизу справа (входящий нижний);
      * цель на уровне ('level') — выход вниз из исходящего нижнего створа
        (снизу слева), вход снизу в входящий нижний створ (снизу справа):
        линия обходит оба элемента по полосе под ними.
    """
    sx, sy, sw, sh = boxes[src_id]
    tx, ty, tw, th = boxes[tgt_id]
    dy = (ty + th / 2.0) - (sy + sh / 2.0)
    if dy > EPS:                                       # цель ниже
        return (stub_l(boxes[src_id]), sy + sh,        # низ, слева
                stub_l(boxes[tgt_id]), ty, 'down')      # верх, слева
    if dy < -EPS:                                      # цель выше
        return (stub_r(boxes[src_id]), sy,             # верх, справа
                stub_r(boxes[tgt_id]), ty + th, 'up')   # низ, справа
    return (stub_l(boxes[src_id]), sy + sh,             # на уровне: низ, слева
            stub_r(boxes[tgt_id]), ty + th, 'level')    # вход снизу, справа


def _level_clear(xs, ys0, xt, yt, Y, boxes, skip):
    """Уровень коридора Y чист: вертикали источника/цели и горизонталь
    не пересекают внутренности боксов."""
    return (_v_clear(xs, ys0, Y, boxes, skip)
            and _h_clear(xs, xt, Y, boxes, skip)
            and _v_clear(xt, Y, yt, boxes, skip))


def _h_segments(wps, eps=EPS):
    """Горизонтальные (коридорные) отрезки ломаной."""
    return [s for s in zip(wps, wps[1:])
            if abs(s[0][1] - s[1][1]) <= eps and abs(s[0][0] - s[1][0]) > eps]


def _corridor_conflict(wps, others, eps=EPS):
    """Коридор новой линии накладывается на коридор уже проложенной:
    тот же уровень и перекрытие по x."""
    mine = _h_segments(wps, eps)
    for ow in others:
        for a in mine:
            for b in _h_segments(ow, eps):
                if abs(a[0][1] - b[0][1]) > eps:
                    continue
                lo = max(min(a[0][0], a[1][0]), min(b[0][0], b[1][0]))
                hi = min(max(a[0][0], a[1][0]), max(b[0][0], b[1][0]))
                if hi - lo > eps:
                    return True
    return False


def _v_overlap(x, y0, y1, others, eps=EPS):
    """Вертикаль x, y0..y1 перекрывается с вертикалью уже проложенной линии."""
    lo, hi = (y0, y1) if y0 <= y1 else (y1, y0)
    for ow in others:
        for a, b in zip(ow, ow[1:]):
            if abs(a[0] - b[0]) > eps or abs(a[1] - b[1]) <= eps:
                continue                      # не вертикаль
            if abs(a[0] - x) > eps:
                continue
            olo, ohi = (a[1], b[1]) if a[1] <= b[1] else (b[1], a[1])
            if min(hi, ohi) - max(lo, olo) > eps:
                return True
    return False


def _nudge_verticals(wps, others, eps=EPS):
    """Развод вертикалей: вертикаль новой линии, наложившаяся на вертикаль
    уже проложенной, сдвигается на шаг VERT_SHIFT (2·L, как и CONFLICT_SHIFT
    коридора) в сторону от чужой вертикали: выход — к створу цели, падение —
    навстречу (к створу источника). Порт конца переезжает вместе с вертикалью
    — сдвиг точки порта на приёмнике допускается.
    """
    if not others:
        return wps
    (xs, ys0), Y, (xt, yt) = wps[0], wps[1][1], wps[-1]
    dx = VERT_SHIFT if xt > xs else -VERT_SHIFT
    x0, x1 = xs, xt
    if _v_overlap(xs, ys0, Y, others, eps):
        x0 = xs + dx
    if _v_overlap(xt, Y, yt, others, eps):
        x1 = xt - dx
    if (x0, x1) == (xs, xt):
        return wps
    return [(x0, ys0), (x0, Y), (x1, Y), (x1, yt)]


DETOUR_TURN = 100.0      # штраф обходного маршрута за излом (шаг 6)
DETOUR_OVERLAP = 4.0     # штраф за пиксель наложения на уже проложенную линию


def _overlap_len(p, q, avoid):
    """Длина наложения осевого отрезка p–q на уже проложенные линии."""
    tot = 0.0
    for wps in avoid or ():
        for a, b in zip(wps, wps[1:]):
            if abs(p[0] - q[0]) < EPS and abs(a[0] - b[0]) < EPS \
                    and abs(p[0] - a[0]) < EPS:          # обе вертикали
                lo = max(min(p[1], q[1]), min(a[1], b[1]))
                hi = min(max(p[1], q[1]), max(a[1], b[1]))
            elif abs(p[1] - q[1]) < EPS and abs(a[1] - b[1]) < EPS \
                    and abs(p[1] - a[1]) < EPS:          # обе горизонтали
                lo = max(min(p[0], q[0]), min(a[0], b[0]))
                hi = min(max(p[0], q[0]), max(a[0], b[0]))
            else:
                continue
            if hi > lo:
                tot += hi - lo
    return tot


def _label_len(p, q, labels):
    """Длина осевого отрезка p–q внутри подписей — мягких препятствий."""
    tot = 0.0
    vertical = abs(p[0] - q[0]) < EPS
    a0, a1 = (p[1], q[1]) if p[1] <= q[1] else (q[1], p[1])
    b0, b1 = (p[0], q[0]) if p[0] <= q[0] else (q[0], p[0])
    for rx, ry, rw, rh in labels:
        if vertical:
            if not (rx + EPS < p[0] < rx + rw - EPS):
                continue
            lo, hi = max(a0, ry), min(a1, ry + rh)
        else:
            if not (ry + EPS < p[1] < ry + rh - EPS):
                continue
            lo, hi = max(b0, rx), min(b1, rx + rw)
        if hi > lo:
            tot += hi - lo
    return tot


def _port_xs(obs, grid_x, lo, hi, base=None):
    """Положения створа вдоль стороны элемента — сетка x в диапазоне [lo, hi].

    Створ элемента — не точка: в обходе линия выходит из любого места
    стороны выхода и входит в любое место стороны входа (створ по умолчанию —
    `route_ports`, base). Кандидаты — края диапазона, оси полос схемы
    (grid_x) и стороны чужих боксов ± BAND.
    """
    if hi < lo:
        lo, hi = hi, lo
    cand = set(grid_x)
    cand.update((lo, hi))
    if base is not None:
        cand.add(base)
    for b in obs.values():
        cand.add(b[0] - BAND)
        cand.add(b[0] + b[2] + BAND)
    return sorted(v for v in cand if lo - EPS <= v <= hi + EPS)


def _detour_search(obs, xs0, ys0, xt, yt, first, last, avoid, labels=(),
                   grid_x=(), grid_y=(), start_xs=None, goal_xs=None,
                   solid=()):
    """Поиск обходного пути по сетке Ханана (Дейкстра по (узел, направление)).

    obs — {id: бокс} препятствия; линия держит зазор BAND до чужих боксов:
    блокируются боксы, раздвинутые на BAND, оси сетки — их стороны ± BAND
    (и линии полос схемы grid_x/grid_y — границы дорожек и пулов: по
    построению свободны). solid — прямоугольники-препятствия без зазора:
    свои концы линии и рамка «чёрного ящика» (край — цель линии).
    labels — подписи: не препятствия, а штраф за пересечение (DETOUR_OVERLAP
    за пиксель). Створ скользит по стороне: start_xs — допустимые x выхода,
    goal_xs — допустимые x входа (по умолчанию створы xs0/xt); сдвиг створа
    стоит |dx|. Стоимость — длина + штраф за излом + штраф за наложение
    (avoid). Возвращает waypoints или None.
    """
    start_xs = list(start_xs) if start_xs else [xs0]
    goal_xs = list(goal_xs) if goal_xs else [xt]
    xs = sorted({xs0, xt} | set(start_xs) | set(goal_xs) | set(grid_x)
                | {v for b in obs.values()
                   for v in (b[0] - BAND, b[0] + b[2] + BAND)})
    ys = sorted({ys0, yt} | set(grid_y)
                | {v for b in obs.values()
                   for v in (b[1] - BAND, b[1] + b[3] + BAND)})
    nx, ny = len(xs), len(ys)
    okp = [[True] * ny for _ in range(nx)]        # точка вне боксов
    hok = [[True] * (nx - 1) for _ in range(ny)]  # шаг по x (i → i+1)
    vok = [[True] * ny for _ in range(nx)]        # шаг по y (j → j+1)
    blocks = [(b[0] - BAND, b[1] - BAND, b[2] + 2 * BAND, b[3] + 2 * BAND)
              for b in obs.values()]
    blocks.extend(solid)
    for bx, by, bw, bh in blocks:
        i0 = bisect.bisect_right(xs, bx + EPS)
        i1 = bisect.bisect_left(xs, bx + bw - EPS)
        j0 = bisect.bisect_right(ys, by + EPS)
        j1 = bisect.bisect_left(ys, by + bh - EPS)
        for i in range(i0, i1):
            row = okp[i]
            for j in range(j0, j1):
                row[j] = False
        ii0 = max(0, i0 - 1)
        ii1 = min(nx - 2, i1 - 1)
        for j in range(j0, j1):
            row = hok[j]
            for i in range(ii0, ii1 + 1):
                row[i] = False
        jj0 = max(0, j0 - 1)
        jj1 = min(ny - 2, j1 - 1)
        for i in range(i0, i1):
            col = vok[i]
            for j in range(jj0, jj1 + 1):
                col[j] = False
    xi = {v: i for i, v in enumerate(xs)}
    yi = {v: j for j, v in enumerate(ys)}
    gy = yi[yt]
    goals = {(xi[x], gy, last) for x in goal_xs}
    goal_i = {g[0] for g in goals}

    def ahead(xv, yv):
        """Эвристика: до ближайшего допустимого x цели плюс |y − yt|."""
        k = bisect.bisect_left(goal_xs, xv)
        dist = None
        for kk in (k - 1, k):
            if 0 <= kk < len(goal_xs):
                d = abs(goal_xs[kk] - xv)
                if dist is None or d < dist:
                    dist = d
        return (dist or 0.0) + abs(yv - yt)


    def step(i, j, d):
        if d == 0:                       # +x
            ni = i + 1
            return (ni, j) if ni < nx and okp[ni][j] and hok[j][i] else None
        if d == 1:                       # -x
            ni = i - 1
            return (ni, j) if ni >= 0 and okp[ni][j] and hok[j][ni] else None
        if d == 2:                       # +y (вниз)
            nj = j + 1
            return (i, nj) if nj < ny and okp[i][nj] and vok[i][j] else None
        nj = j - 1                       # -y (вверх)
        return (i, nj) if nj >= 0 and okp[i][nj] and vok[i][nj] else None

    best = {}
    prev = {}
    heap = []
    for x in start_xs:
        i, j = xi[x], yi[ys0]
        if not okp[i][j]:
            continue
        c0 = abs(x - xs0)               # сдвиг створа источника
        best[(i, j, -1)] = c0
        heapq.heappush(heap, (c0 + ahead(xs[i], ys[j]), c0, i, j, -1))
    goal = None
    while heap:
        f, cost, i, j, d = heapq.heappop(heap)
        if cost > best.get((i, j, d), 1e18) + EPS:
            continue
        if (i, j, d) in goals:
            goal = (i, j, d)
            break
        for nd in ((first,) if d == -1 else range(4)):
            res = step(i, j, nd)
            if res is None:
                continue
            ni, nj = res
            add = abs(xs[ni] - xs[i]) + abs(ys[nj] - ys[j])
            if d != -1 and nd != d:
                add += DETOUR_TURN
            if avoid:
                add += DETOUR_OVERLAP * _overlap_len(
                    (xs[i], ys[j]), (xs[ni], ys[nj]), avoid)
            if labels:
                add += DETOUR_OVERLAP * _label_len(
                    (xs[i], ys[j]), (xs[ni], ys[nj]), labels)
            if nd == last and nj == gy and ni in goal_i:
                add += abs(xs[ni] - xt)     # сдвиг створа цели
            ncost = cost + add
            if ncost < best.get((ni, nj, nd), 1e18) - EPS:
                best[(ni, nj, nd)] = ncost
                prev[(ni, nj, nd)] = (i, j, d)
                heapq.heappush(heap, (ncost + ahead(xs[ni], ys[nj]),
                                      ncost, ni, nj, nd))
    if goal is None:
        return None
    path = []
    cur = goal
    while cur in prev:
        path.append((xs[cur[0]], ys[cur[1]]))
        cur = prev[cur]
    path.append((xs[cur[0]], ys[cur[1]]))
    path.reverse()
    out = [path[0]]
    for p in path[1:]:
        if abs(p[0] - out[-1][0]) > EPS or abs(p[1] - out[-1][1]) > EPS:
            out.append(p)
    res = [out[0]]
    for k in range(1, len(out) - 1):
        a, b, c = res[-1], out[k], out[k + 1]
        if (abs(a[0] - b[0]) < EPS and abs(b[0] - c[0]) < EPS) \
                or (abs(a[1] - b[1]) < EPS and abs(b[1] - c[1]) < EPS):
            continue                    # промежуточная точка на прямой
        res.append(b)
    res.append(out[-1])
    return res if len(res) >= 2 else None


def route_detour(src_id, tgt_id, boxes, through=(), avoid=(), labels=(),
                 grid_x=(), grid_y=()):
    """Обходной маршрут «створ → ... → створ» — перебор по сетке Ханана.

    Случай сложный: прямой коридор не нашёлся (`message_route` не нашёл
    уровня Y). Путь ищется перебором с анализом коллизий: узлы — пересечения
    осей «стороны препятствий ± BAND», линий полос схемы (grid_x/grid_y —
    границы дорожек и пулов: по построению свободны) и створов; переход — по
    свободному отрезку (внутренность боксов не пересекается, до чужих боксов
    — зазор BAND; собственные концы — тоже препятствия); стоимость — длина +
    штраф за излом + штраф за наложение на уже проложенные линии (avoid) +
    штраф за пересечение подписей (labels: подпись — мягкий коллидер, не
    препятствие); поиск — Дейкстра по состояниям (узел, направление входа).
    Створ скользит по стороне элемента: выйти можно из любого места стороны
    выхода, войти — в любое место стороны входа (`_port_xs`; сдвиг от
    канонического створа стоит |dx|). Первый отрезок — из створа источника
    наружу (вниз, если цель ниже или на уровне; вверх, если выше), последний
    — в створ цели снаружи. through — рамки, которые линия проходит
    (вложенные структуры: элемент внутри подпроцесса).

    Сначала поиск в окне «габарит створов ± 2·BAND» (препятствия вне окна
    не мешают — сетка меньше и быстрее); не нашлось — полный перебор.
    Возвращает waypoints [порт источника, ..., порт цели] или None.
    """
    xs0, ys0, xt, yt, mode = route_ports(src_id, tgt_id, boxes)
    skip = set(through)
    obs_all = {k: v for k, v in boxes.items()
               if k not in skip and k != src_id and k != tgt_id}
    solid = (boxes[src_id], boxes[tgt_id])
    first = 2 if mode in ('down', 'level') else 3   # из створа: вниз / вверх
    last = 2 if mode == 'down' else 3               # в створ: сверху / снизу
    sbox, tbox = boxes[src_id], boxes[tgt_id]
    start_xs = _port_xs(obs_all, grid_x, stub_l(sbox), stub_r(sbox), xs0)
    goal_xs = _port_xs(obs_all, grid_x, stub_l(tbox), stub_r(tbox), xt)
    pad = 2 * BAND
    near = {k: b for k, b in obs_all.items()
            if b[0] < max(xs0, xt) + pad and b[0] + b[2] > min(xs0, xt) - pad
            and b[1] < max(ys0, yt) + pad
            and b[1] + b[3] > min(ys0, yt) - pad}
    opts = {'labels': labels, 'grid_x': grid_x, 'grid_y': grid_y,
            'start_xs': start_xs, 'goal_xs': goal_xs, 'solid': solid}
    res = _detour_search(near, xs0, ys0, xt, yt, first, last, avoid, **opts)
    if res is not None or len(near) == len(obs_all):
        return res
    return _detour_search(obs_all, xs0, ys0, xt, yt, first, last, avoid, **opts)


def _drop_route(elem_id, box_id, boxes, down, avoid=(), labels=(),
                grid_x=(), grid_y=()):
    """Падение на «чёрный ящик»: из створа элемента на край рамки ящика.

    У чёрного ящика (участник без процесса) нет створа — линия падает на
    его рамку со стороны элемента. Базовый маршрут — прямая вертикаль в
    створе элемента (вниз — левый створ, вверх — правый, как `route_ports`);
    она пересекает чужие элементы — путь ищется обходом (сетка Ханана, как
    `route_detour`): створ элемента скользит по его стороне, конец линии —
    любая точка края рамки ящика (не ближе PORT к углу), сама рамка —
    препятствие без зазора (внутренность непроходима), подписи — мягкий
    коллидер. Возвращает waypoints от элемента к ящику или None.
    """
    ex, ey, ew, eh = boxes[elem_id]
    bx, by, bw, bh = boxes[box_id]
    below = (by + bh / 2.0) > (ey + eh / 2.0)      # ящик ниже элемента
    x0 = stub_l(boxes[elem_id]) if down else stub_r(boxes[elem_id])
    ys0 = ey + eh if below else ey                 # край элемента к ящику
    yt = by if below else by + bh                  # край ящика к элементу
    first = last = 2 if below else 3
    obs = {k: v for k, v in boxes.items() if k not in (elem_id, box_id)}
    start_xs = _port_xs(obs, grid_x, stub_l(boxes[elem_id]),
                        stub_r(boxes[elem_id]), x0)
    goal_xs = _port_xs(obs, grid_x, bx + PORT, bx + bw - PORT, x0)
    return _detour_search(obs, x0, ys0, x0, yt, first, last, avoid,
                          labels=labels, grid_x=grid_x, grid_y=grid_y,
                          start_xs=start_xs, goal_xs=goal_xs,
                          solid=(boxes[elem_id], boxes[box_id]))


def message_route(src_id, tgt_id, boxes, avoid=(), drop=(), through=(),
                  labels=(), grid_x=(), grid_y=()):
    """Трасса message flow (и ассоциации «элемент ↔ элемент»): порты + коридор.

    boxes — {id: (x, y, w, h)} габариты элементов раскладки.
    avoid — трассы уже проложенных линий (порядок XML): если коридор новой
    линии накладывается на коридор уже проложенной, уровень коридора
    сдвигается на CONFLICT_SHIFT в сторону от источника (вниз для цели ниже
    и для цели на уровне, вверх для цели выше) — пока наложения нет.
    drop — id «чёрных ящиков» (участники без процесса): у такого конца нет
    створа — линия падает на его рамку со стороны элемента (`_drop_route`:
    прямая вертикаль в створе элемента, а пересекает она чужие элементы —
    обход по сетке Ханана, конец — любая точка края рамки).
    through — id рамок, которые линия проходит (вложенные структуры: конец —
    элемент внутри подпроцесса, его рамка — не препятствие).
    labels — подписи (мягкий коллидер обхода: прямоугольники подписей, мимо
    которых линия идёт; подписи концов линии сюда не входят) — штраф за
    пересечение, не запрет. grid_x/grid_y — линии полос схемы (границы
    дорожек и пулов) — дополнительные свободные оси обхода.

    Цель на уровне (centers по вертикали равны): створы — исходящий нижний у
    источника и входящий нижний у цели (см. route_ports), коридор — полоса
    под обоими створами (max(низ источника, низ цели) + BAND).

    Прямого коридора нет (случай сложный) — обходной маршрут перебором по
    сетке Ханана (`route_detour`); не нашёлся и он — прямая (игнорируя
    коллизии).
    """
    if (src_id in drop) != (tgt_id in drop):     # элемент ↔ чёрный ящик
        box_id = src_id if src_id in drop else tgt_id
        elem_id = tgt_id if box_id == src_id else src_id
        sx, sy, sw, sh = boxes[src_id]
        tx, ty, tw, th = boxes[tgt_id]
        down = (ty + th / 2.0) - (sy + sh / 2.0) > EPS   # цель ниже
        wps = _drop_route(elem_id, box_id, boxes, down, avoid=avoid,
                          labels=labels, grid_x=grid_x, grid_y=grid_y)
        if wps is None:                    # обхода нет — прямая (как было)
            ex, ey, ew, eh = boxes[elem_id]
            bx, by, bw, bh = boxes[box_id]
            x = stub_l(boxes[elem_id]) if down else stub_r(boxes[elem_id])
            box_below = (by + bh / 2.0) > (ey + eh / 2.0)
            p_elem = (x, ey + eh) if box_below else (x, ey)
            p_box = (x, by) if box_below else (x, by + bh)
            wps = [p_elem, p_box]
        return wps if src_id == elem_id else list(reversed(wps))
    xs, ys0, xt, yt, mode = route_ports(src_id, tgt_id, boxes)
    skip = (src_id, tgt_id) + tuple(through)
    if abs(xs - xt) < EPS:
        return [(xt, ys0), (xt, yt)]       # отход в бок = 0: падает по прямой
    if mode == 'down':                     # цель ниже: падение сверху вниз
        cands = {ys0 + BAND, yt - BAND}
    elif mode == 'up':                     # цель выше
        cands = {ys0 - BAND, yt + BAND}
    else:                                  # цель на уровне: полоса под обоими
        base = max(ys0, yt)
        cands = {base + BAND}
    for bid, (bx, by, bw, bh) in boxes.items():
        if bid in skip:
            continue
        if bx < xt < bx + bw:
            if mode == 'down' and by + bh <= yt + EPS:
                cands.add(by + bh + BAND)   # полоса под препятствием
            elif mode == 'up' and by >= yt - EPS:
                cands.add(by - BAND)        # полоса над препятствием
            elif mode == 'level' and by >= yt - EPS:
                cands.add(by - BAND)        # полоса над препятствием ниже
    for Y in sorted(cands, reverse=(mode == 'up')):
        if mode == 'down':
            if Y < ys0 + BAND - EPS or Y > yt + EPS:
                continue
        elif mode == 'up':
            if Y > ys0 - BAND + EPS or Y < yt - EPS:
                continue
        else:
            if Y < max(ys0, yt) + BAND - EPS:
                continue
        if not _level_clear(xs, ys0, xt, yt, Y, boxes, skip):
            continue
        wps = [(xs, ys0), (xs, Y), (xt, Y), (xt, yt)]
        if not avoid or not _corridor_conflict(wps, avoid):
            return _nudge_verticals(wps, avoid)
        step = -CONFLICT_SHIFT if mode == 'up' else CONFLICT_SHIFT
        for k in range(1, CONFLICT_TRIES + 1):
            Y2 = Y + step * k
            if mode == 'down' and Y2 > yt + EPS:
                break
            if mode == 'up' and Y2 < yt - EPS:
                break
            if not _level_clear(xs, ys0, xt, yt, Y2, boxes, skip):
                continue
            wps2 = [(xs, ys0), (xs, Y2), (xt, Y2), (xt, yt)]
            if not _corridor_conflict(wps2, avoid):
                return _nudge_verticals(wps2, avoid)
        return _nudge_verticals(wps, avoid)
    detour = route_detour(src_id, tgt_id, boxes, through, avoid, labels,
                          grid_x, grid_y)
    if detour is not None:
        return detour                      # обход препятствий (перебор)
    return [(xs, ys0), (xt, yt)]


def route_message_flows(diagram, boxes):
    """Все потоки сообщений диаграммы по порядку XML, с разводом наложений.

    boxes — {id: (x, y, w, h)} габариты элементов раскладки; потоки, концы
    которых не в раскладке, пропускаются. Возвращает [{'id', 'waypoints',
    'name', 'source', 'target'}] в порядке XML (avoid — уже проложенные).
    """
    out = []
    routed = []
    for fid, mf in diagram.message_flows.items():
        src, tgt = mf['source'], mf['target']
        if src not in boxes or tgt not in boxes:
            continue
        wps = message_route(src, tgt, boxes, avoid=routed)
        routed.append(wps)
        out.append({'id': fid, 'waypoints': wps, 'name': mf.get('name', ''),
                    'source': src, 'target': tgt})
    return out


def nested_boxes(items, boxes):
    """Боксы элементов, вложенных в подпроцессы структуры, в её координатах.

    Содержимое подпроцесса ставится в его бокс с отступом рамки
    (SUBPROCESS_PAD слева, SUBPROCESS_HEADER сверху) — как в DI
    (`_add_structure_di`). Возвращает {id: (бокс, рамки)}: бокс — габарит
    вложенного элемента в координатах структуры; рамки — множество его
    подпроцессов-контейнеров (их рамка для линии к нему проходима).
    Рекурсивно — для вложенных подпроцессов.
    """
    out = {}
    for it in items:
        child = it.get('layout')
        b = boxes.get(it['id'])
        if not child or b is None:
            continue
        cx0, cy0, _x1, _y1 = content_bbox(child['geom'])
        dx = b[0] + SUBPROCESS_PAD - cx0
        dy = b[1] + SUBPROCESS_HEADER - cy0
        sub = {}
        for nid, nb in child['geom']['boxes'].items():
            sub[nid] = ((nb[0] + dx, nb[1] + dy, nb[2], nb[3]), set())
        for nid, (nb, fr) in nested_boxes(child['items'],
                                          child['geom']['boxes']).items():
            sub[nid] = ((nb[0] + dx, nb[1] + dy, nb[2], nb[3]), set(fr))
        for nid, (nb, fr) in sub.items():
            out[nid] = (nb, fr | {it['id']})
    return out


def nested_labels(items, boxes):
    """Подписи вложенных структур в координатах родителя: [(id, бокс)].

    Подписи элементов и линий внутри подпроцессов рождаются в их собственной
    раскладке (рекурсивный `layout_structure`, своя `geom['labels']`) и в
    геометрию родителя не входят: для линий родителя, входящих в подпроцесс
    (`through`), они — невидимые препятствия. Функция отдаёт их в координатах
    структуры — тем же сдвигом, что и `nested_boxes` (`SUBPROCESS_PAD` слева,
    `SUBPROCESS_HEADER` сверху, как в DI). Рекурсивно — для вложенных
    подпроцессов.
    """
    out = []
    for it in items:
        child = it.get('layout')
        b = boxes.get(it['id'])
        if not child or b is None:
            continue
        cx0, cy0, _x1, _y1 = content_bbox(child['geom'])
        dx = b[0] + SUBPROCESS_PAD - cx0
        dy = b[1] + SUBPROCESS_HEADER - cy0
        for lab in child['geom']['labels']:
            r = lab['rect']
            out.append((str(lab['id']),
                        (r[0] + dx, r[1] + dy, r[2], r[3])))
        for lid, r in nested_labels(child['items'], child['geom']['boxes']):
            out.append((lid, (r[0] + dx, r[1] + dy, r[2], r[3])))
    return out


def association_lines(diagram, boxes, places, avoid=(), nested=None,
                      labels=()):
    """Линии ассоциаций по порядку XML: [{id, waypoints, ...}].

    places — {id элемента: [{'art', 'x', 'y'}, ...]} (размещение артефактов
    в кольцах ячеек, resolve_artifacts).
      * ассоциация «элемент ↔ артефакт» — прямая: от контура элемента к
        контуру артефакта ({'p0', 'p1'}, waypoints = [p0, p1]);
      * ассоциация «элемент ↔ элемент» (оба конца — элементы структуры,
        например задача → подпроцесс) — трасса как у потока сообщений
        (message_route): по каналу резерва линий, выход вниз из исходящего
        нижнего створа, вход снизу в входящий нижний створ, со сдвигом
        относительно уже проложенных линий (avoid — трассы потоков сообщений
        и ранее проложенных таких же ассоциаций);
      * конец — элемент внутри подпроцесса (`nested`, `nested_boxes`):
        трасса та же, но рамка контейнера проходима (through), а остальные
        вложенные элементы — препятствия; нет прямого коридора — обход
        перебором (`route_detour`). Подписи вложенных структур (`labels`,
        `nested_labels`) — мягкий коллидер обхода: линия к вложенному
        элементу идёт мимо них (подпись своего конца штрафа не даёт).
    """
    nested = nested or {}
    out = []
    routed = list(avoid)
    for aid, a in diagram.associations.items():
        src, tgt = a['source'], a['target']
        if src in boxes and tgt in diagram.artifacts:
            elem, art = src, tgt
        elif tgt in boxes and src in diagram.artifacts:
            elem, art = tgt, src
        elif src in boxes and tgt in boxes and src not in nested \
                and tgt not in nested:
            # элемент ↔ элемент: геометрия как у потока сообщений
            wps = message_route(src, tgt, boxes, avoid=routed)
            routed.append(wps)
            out.append({'id': aid, 'waypoints': wps,
                        'p0': wps[0], 'p1': wps[-1],
                        'name': a.get('name', ''),
                        'source': src, 'target': tgt})
            continue
        elif (src in boxes and tgt in nested) \
                or (tgt in boxes and src in nested) \
                or (src in nested and tgt in nested):
            # конец — элемент внутри подпроцесса: рамка контейнера проходима,
            # все вложенные элементы — препятствия (как и свои); подписи
            # вложенных структур — мягкий коллидер обхода
            view = dict(boxes)
            for nid, (nb, _fr) in nested.items():
                view[nid] = nb
            frames = set()
            for end in (src, tgt):
                if end in nested:
                    frames |= nested[end][1]
            labs = [r for lid, r in labels if lid not in (src, tgt)]
            wps = message_route(src, tgt, view, avoid=routed, through=frames,
                                labels=labs)
            routed.append(wps)
            out.append({'id': aid, 'waypoints': wps,
                        'p0': wps[0], 'p1': wps[-1],
                        'name': a.get('name', ''),
                        'source': src, 'target': tgt})
            continue
        else:
            continue

        rect = None
        for pl in places.get(elem, ()):
            if pl['art']['id'] == art:
                ad = pl['art']
                rect = (pl['x'], pl['y'], ad['w'], ad['h'])
                break
        if rect is None:
            continue
        p0, p1 = association_route(boxes[elem], rect)
        out.append({'id': aid, 'p0': p0, 'p1': p1,
                    'waypoints': [p0, p1],
                    'name': a.get('name', ''), 'element': elem,
                    'artifact': art})
    return out


def _box_hit_point(box, dx, dy):
    """Точка на контуре бокса: из центра по направлению (dx, dy)."""
    x, y, w, h = box
    cx, cy = x + w / 2.0, y + h / 2.0
    tx = (w / 2.0) / abs(dx) if abs(dx) > EPS else float('inf')
    ty = (h / 2.0) / abs(dy) if abs(dy) > EPS else float('inf')
    t = min(tx, ty)
    return (cx + dx * t, cy + dy * t)


def association_route(elem_box, art_rect):
    """Ассоциация — прямая: от контура элемента к контуру артефакта."""
    ex, ey, ew, eh = elem_box
    ax, ay, aw, ah = art_rect
    ecx, ecy = ex + ew / 2.0, ey + eh / 2.0
    acx, acy = ax + aw / 2.0, ay + ah / 2.0
    p0 = _box_hit_point(elem_box, acx - ecx, acy - ecy)
    p1 = _box_hit_point(art_rect, ecx - acx, ecy - acy)
    return p0, p1


# ============================================================================
# Шаг 7. Подписи — pseudocode/step-07, docs/step-07-labels.md
# ============================================================================

def wrap_words(words, cap):
    """Разбить слова на строки не длиннее cap символов (слово не рвётся)."""
    lines, cur = [], ''
    for word in words:
        trial = (cur + ' ' + word).strip()
        if cur and len(trial) > cap:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def plate_size(text):
    """Размер плашки подписи: (w, h, lines).

    Ширина плашки ограничена константой LABEL_MAX_W: слова набиваются в
    строку жадно — слово, которое «заехало» за константу (не влезло в
    остаток строки), переносится на следующую; слово не разрывается (слово
    длиннее константы занимает строку целиком). Перенос — по метрике
    внешней подписи (render 11px: LABEL_CHAR_W, cap = int(90 / 5.83) = 15),
    высота строки — LABEL_LINE_H; w — ширина самой длинной строки по CHAR_W
    (у подписи 11px это запас на широкие буквы — нарисованный текст не
    вылезает за плашку), h — число строк · LABEL_LINE_H.
    """
    words = text.split()
    if not words:
        return 0.0, 0.0, []
    cap = int(LABEL_MAX_W / LABEL_CHAR_W)
    lines = wrap_words(words, cap)
    w = max(len(line) for line in lines) * CHAR_W
    h = len(lines) * LABEL_LINE_H
    return w, h, lines


def text_lines(text, max_w):
    """Строки текста, свёрнутые по ширине max_w (перенос по словам).

    Слово не рвётся; cap — сколько символов влезает в max_w по общей
    метрике текста (CHAR_W). Для имени задачи внутри фигуры:
    max_w = ширина фигуры − 2·TEXT_PAD.
    """
    words = text.split()
    if not words:
        return []
    cap = max(1, int(max_w / CHAR_W))
    return wrap_words(words, cap)


def geometry(state, diagram, grid, items):
    """Вся геометрия раскладки шага 6 по текущей сетке (state).

    Возвращает словарь: боксы элементов, линии тока (derive_grid),
    потоки сообщений (msg6), ассоциации (msg6), артефакты в кольцах
    (resolve_artifacts), отрезки всех линий, прямоугольники артефактов,
    границы сетки.
    """
    boxes, flows = derive_grid(state)
    flow_map = {f['id']: f for f in flows}
    places = resolve_artifacts(grid, items, state['widths'], state['heights'],
                               flow_map, slots=state['pos'])
    msg_flows = route_message_flows(diagram, boxes)
    assoc = association_lines(diagram, boxes, places,
                              avoid=[f['waypoints'] for f in msg_flows],
                              nested=nested_boxes(items, boxes))
    segs = []
    for f in flows:
        wps = f['waypoints']
        for p, q in zip(wps, wps[1:]):
            segs.append(('seq:' + f['id'], p, q))
    for f in msg_flows:
        wps = f['waypoints']
        for p, q in zip(wps, wps[1:]):
            segs.append(('msg:' + f['id'], p, q))
    for a in assoc:
        for p, q in zip(a['waypoints'], a['waypoints'][1:]):
            segs.append(('assoc:' + a['id'], p, q))
    arts = []
    for pls in places.values():
        for pl in pls:
            art = pl['art']
            arts.append((pl['x'], pl['y'], art['w'], art['h']))
    xs = offsets(state['widths'])
    ys = offsets(state['heights'])
    return {'boxes': boxes, 'flows': flows, 'msg_flows': msg_flows,
            'assoc': assoc, 'places': places, 'segs': segs, 'arts': arts,
            'xs': xs, 'ys': ys, 'W': xs[-1], 'H': ys[-1]}


def collect_labels(diagram, items, geo):
    """Подписи шага: размер (plate_size), вид, текст, якорь.

    Порядок: элементы (события и шлюзы — их внешние подписи-имена; порядок
    постановки шага 3) → линии тока (XML) → потоки сообщений (XML) →
    ассоциации (XML). Подписи задач/подпроцессов не собираются — у задач
    в BPMN внешней подписи нет (имя — внутри фигуры).
    """
    out = []
    for it in placement_order(items):
        tag = it['tag']
        if 'Event' not in tag and 'Gateway' not in tag:
            continue                    # у задач внешней подписи нет
        name = (diagram.nodes[it['id']]['name'] or '').strip()
        if not name:
            continue
        w, h, lines = plate_size(name)
        out.append({'kind': 'element', 'id': it['id'], 'text': name,
                    'w': w, 'h': h, 'lines': lines,
                    'attached': bool(it.get('attached'))})
    for f in geo['flows']:
        name = (f.get('name') or '').strip()
        if not name:
            continue
        src = diagram.flows[f['id']]['source']
        outs = diagram.nodes[src]['outgoing']
        first = bool(outs) and outs[0] == f['id']
        w, h, lines = plate_size(name)
        out.append({'kind': 'flow', 'id': f['id'], 'text': name, 'w': w,
                    'h': h, 'lines': lines, 'first': first,
                    'waypoints': f['waypoints']})
    for f in geo['msg_flows']:
        name = (f.get('name') or '').strip()
        if not name:
            continue
        w, h, lines = plate_size(name)
        out.append({'kind': 'message', 'id': f['id'], 'text': name, 'w': w,
                    'h': h, 'lines': lines, 'waypoints': f['waypoints']})
    return out


def exit_candidates(p, q, w, h):
    """Кандидаты «рядом с выходом»: p — точка выхода, q — следующая точка.

    Горизонтальный выход: подпись под линией у выхода (вправо/влево от
    точки); запасной — над линией. Вертикальный выход: подпись сбоку от
    линии над (вверх) или под (вниз) точкой выхода; запасной — с другой
    стороны линии. От линии — OFFSET; вдоль линии — OFFSET, но не дальше
    середины отрезка: у короткой стрелки подпись встаёт по центру и не
    наезжает на блок-цель.
    """
    out = []
    if abs(p[1] - q[1]) < EPS:                      # горизонтальный выход
        along = min(OFFSET, max(0.0, (abs(q[0] - p[0]) - w) / 2.0))
        if q[0] > p[0]:                             # вправо
            out.append(('exit-r-dn', (p[0] + along, p[1] + OFFSET, w, h)))
            out.append(('exit-r-up', (p[0] + along, p[1] - OFFSET - h, w, h)))
        else:                                       # влево
            out.append(('exit-l-dn', (p[0] - along - w, p[1] + OFFSET, w, h)))
            out.append(('exit-l-up', (p[0] - along - w, p[1] - OFFSET - h,
                                      w, h)))
    else:                                           # вертикальный выход
        along = min(OFFSET, max(0.0, (abs(q[1] - p[1]) - h) / 2.0))
        if q[1] < p[1]:                             # вверх
            out.append(('exit-u-r', (p[0] + OFFSET, p[1] - along - h, w, h)))
            out.append(('exit-u-l', (p[0] - OFFSET - w, p[1] - along - h,
                                     w, h)))
        else:                                       # вниз
            out.append(('exit-d-r', (p[0] + OFFSET, p[1] + along, w, h)))
            out.append(('exit-d-l', (p[0] - OFFSET - w, p[1] + along, w, h)))
    return out


def bend_candidates(b, w, h):
    """Кандидаты «рядом со вторым waypoint» (первый изгиб стрелки).

    Четыре угла вокруг точки изгиба b: вниз-вправо (внутрь угла), вниз-
    влево, вверх-вправо, вверх-влево — вплотную к waypoint (FLOW_LABEL_GAP):
    подпись ложится в угол изгиба, как в исходных схемах.
    """
    g = FLOW_LABEL_GAP
    return [('bend-rd', (b[0] + g, b[1] + g, w, h)),
            ('bend-ld', (b[0] - g - w, b[1] + g, w, h)),
            ('bend-ru', (b[0] + g, b[1] - g - h, w, h)),
            ('bend-lu', (b[0] - g - w, b[1] - g - h, w, h))]


def msg_candidates(wps, w, h):
    """Кандидаты подписи сообщения: рядом со входящей стрелкой (у маркера),
    затем вдоль линии — середина последнего отрезка и середина
    горизонтального коридора.
    """
    out = []
    p, q = wps[-1], wps[-2]                        # последний отрезок — падение
    down = p[1] > q[1]
    ty = p[1] - OFFSET - h if down else p[1] + OFFSET
    out.append(('arrow-r', (p[0] + OFFSET, ty, w, h)))
    out.append(('arrow-l', (p[0] - OFFSET - w, ty, w, h)))
    mx, my = (p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0
    out.append(('mid-last-r', (mx + OFFSET, my - h / 2.0, w, h)))
    out.append(('mid-last-l', (mx - OFFSET - w, my - h / 2.0, w, h)))
    for a, b in zip(wps, wps[1:]):                 # середина коридора
        if abs(a[1] - b[1]) < EPS and abs(a[0] - b[0]) > EPS:
            mx = (a[0] + b[0]) / 2.0
            out.append(('mid-h-dn', (mx - w / 2.0, a[1] + OFFSET, w, h)))
            out.append(('mid-h-up', (mx - w / 2.0, a[1] - OFFSET - h, w, h)))
    return out


def assoc_candidates(p0, p1, w, h):
    """Кандидаты подписи ассоциации: середина прямой, сбоку от линии."""
    mx, my = (p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0
    out = [('mid-r', (mx + OFFSET, my - h / 2.0, w, h)),
           ('mid-l', (mx - OFFSET - w, my - h / 2.0, w, h)),
           ('mid-dn', (mx - w / 2.0, my + OFFSET, w, h)),
           ('mid-up', (mx - w / 2.0, my - OFFSET - h, w, h))]
    return out


def candidates(lab, geo):
    """Кандидаты места подписи (по виду) — список (имя, прямоугольник).

    Подпись элемента (событие, шлюз) — рядом с формой: снизу по центру,
    сверху, справа, слева (первая свободная сторона); зазор OFFSET.
    """
    kind = lab['kind']
    w, h = lab['w'], lab['h']
    if kind == 'element':
        bx = geo['boxes'][lab['id']]
        cx = bx[0] + bx[2] / 2.0
        cy = bx[1] + bx[3] / 2.0
        if lab.get('attached'):
            # пограничное событие стоит на границе хозяина, ветка идёт
            # вертикалью вниз из низа события: подпись — сбоку от ветки
            # (справа от вертикали, затем слева), затем общие стороны
            return [('branch-r', (cx + OFFSET, bx[1] + bx[3] + OFFSET,
                                  w, h)),
                    ('branch-l', (cx - OFFSET - w, bx[1] + bx[3] + OFFSET,
                                  w, h)),
                    ('bottom', (cx - w / 2.0, bx[1] + bx[3] + OFFSET, w, h)),
                    ('top', (cx - w / 2.0, bx[1] - OFFSET - h, w, h)),
                    ('right', (bx[0] + bx[2] + OFFSET, cy - h / 2.0, w, h)),
                    ('left', (bx[0] - OFFSET - w, cy - h / 2.0, w, h))]
        return [('bottom', (cx - w / 2.0, bx[1] + bx[3] + OFFSET, w, h)),
                ('top', (cx - w / 2.0, bx[1] - OFFSET - h, w, h)),
                ('right', (bx[0] + bx[2] + OFFSET, cy - h / 2.0, w, h)),
                ('left', (bx[0] - OFFSET - w, cy - h / 2.0, w, h))]
    if kind == 'flow':
        wps = lab['waypoints']
        if lab['first'] or len(wps) == 2:           # без изгиба — как первая
            return exit_candidates(wps[0], wps[1], w, h)
        return bend_candidates(wps[1], w, h)
    if kind == 'message':
        return msg_candidates(lab['waypoints'], w, h)
    if len(lab.get('waypoints') or ()) > 2:      # ассоциация — трасса как у сообщения
        return msg_candidates(lab['waypoints'], w, h)
    return assoc_candidates(lab['p0'], lab['p1'], w, h)


def _cell_of(state, x, y):
    """Ячейка сетки (столбец, строка), в которую попадает точка (x, y)."""
    xs = offsets(state['widths'])
    ys = offsets(state['heights'])
    ci = len(state['widths']) - 1
    for i in range(len(state['widths'])):
        if xs[i] <= x < xs[i + 1]:
            ci = i
            break
    ri = len(state['heights']) - 1
    for i in range(len(state['heights'])):
        if ys[i] <= y < ys[i + 1]:
            ri = i
            break
    return ci, ri


def _in_grid(geo, rect):
    """Прямоугольник внутри габарита сетки (0…W, 0…H)."""
    return (rect[0] >= -EPS and rect[1] >= -EPS
            and rect[0] + rect[2] <= geo['W'] + EPS
            and rect[1] + rect[3] <= geo['H'] + EPS)


def _valid(rect, geo, placed, bounded=True):
    """Кандидат валиден: не пересекает линии, боксы, артефакты, подписи.

    bounded — проверять «в пределах сетки» (шаг 7: сетка есть); на шаге 8
    сетки уже нет — плашка может выходить за габарит содержимого (он сам
    потом учитывает подписи: content_bbox).

    На шаге 7 «вне сетки» — не приговор: подпись у края растит свою ячейку
    (`place_labels` проверяет габарит сам, после решения о росте).
    """
    if bounded and not _in_grid(geo, rect):
        return False, 'outside'
    for name, p, q in geo['segs']:
        if _seg_hits_rect(p, q, rect):
            return False, 'line:' + name
    for bid, b in geo['boxes'].items():
        if _rects_overlap(rect, b):
            return False, 'box:' + bid
    for a in geo['arts']:
        if _rects_overlap(rect, a):
            return False, 'art'
    for pid, pr in placed.items():
        if _rects_overlap(rect, pr):
            return False, 'label:' + pid
    return True, 'ok'


def _conflict_growth(rect, geo, state):
    """Ячейки, которые надо вырастить, чтобы ушёл наезд плашки.

    Плашка наезжает на содержимое (бокс элемента, артефакт) — растить надо
    ячейку блокирующего прямоугольника b: он центрирован в своей ячейке,
    поэтому столбец b, выросший на Δ, двигает его вправо на Δ/2 (строка —
    вниз на Δ/2). Значит нужный рост — удвоенный наезд плашки:
    dw := 2·(правый край плашки − b.x), если центр плашки левее центра b;
    dh := 2·(низ плашки − b.y), если выше (плашка правее/ниже — ростом не
    лечится). Возвращает [(ci, ri, dw, dh, from_w, from_h, to_w, to_h)] —
    по ячейкам блокирующих прямоугольников.
    """
    rx1 = rect[0] + rect[2]
    ry1 = rect[1] + rect[3]
    rcx = rect[0] + rect[2] / 2.0
    rcy = rect[1] + rect[3] / 2.0
    grows = {}
    for b in list(geo['boxes'].values()) + list(geo['arts']):
        if not _rects_overlap(rect, b):
            continue
        bcx = b[0] + b[2] / 2.0
        bcy = b[1] + b[3] / 2.0
        dw = 2.0 * (rx1 - b[0]) if rcx < bcx else 0.0
        dh = 2.0 * (ry1 - b[1]) if rcy < bcy else 0.0
        if dw <= EPS and dh <= EPS:
            continue
        ci, ri = _cell_of(state, bcx, bcy)
        acc = grows.setdefault((ci, ri), [0.0, 0.0])
        acc[0] = max(acc[0], dw)
        acc[1] = max(acc[1], dh)
    out = []
    for (ci, ri), (dw, dh) in grows.items():
        cw = state['widths'][ci]
        ch = state['heights'][ri]
        out.append((ci, ri, dw, dh, cw, ch, cw + dw, ch + dh))
    return out


def _lab_in_geo(lab, geo):
    """Копия подписи со свежими якорями из геометрии geo.

    Кандидаты подписи линии (`flow`/`message`/`assoc`) считаются от её
    waypoints: при перепроверке на изменённой геометрии якорь надо брать
    заново из geo, иначе кандидат считается по старой ломаной.
    """
    kind = lab['kind']
    if kind == 'flow':
        for f in geo['flows']:
            if f['id'] == lab['id']:
                return dict(lab, waypoints=f['waypoints'])
    elif kind == 'message':
        for f in geo['msg_flows']:
            if f['id'] == lab['id']:
                return dict(lab, waypoints=f['waypoints'])
    elif kind == 'assoc':
        for a in geo['assoc']:
            if a['id'] == lab['id']:
                return dict(lab, p0=a['p0'], p1=a['p1'],
                            waypoints=a['waypoints'])
    return lab


def _grow_to_fit(lab, name, rect, state, diagram, grid, items, geo):
    """Кандидат невалиден — вылечит ли его рост ячейки?

    Плашка шире своей ячейки (столбец/строка по центру кандидата) — ячейка
    растёт до размера плашки (то же правило, что для валидного кандидата:
    `width[c] := max(width[c], w)`, `height[r] := max(height[r], h)`), сетка
    пересчитывается заново; кандидат берётся тем же именем в новой геометрии
    (`candidates`) и проверяется заново (со свежими якорями — `_lab_in_geo`).
    Валиден — рост принимается (проход начинается сначала, геометрия
    согласована); невалиден — None.

    Кандидат выходит за габарит сетки (подпись у верхнего/нижнего/бокового
    края) — ячейка растёт, пока он не войдёт в габарит: элемент центрирован
    в ячейке, рост на Δ двигает его на Δ/2, поэтому рост — удвоенный вылет
    кандидата за край (`out_w`, `out_h`).

    Ячейка уже не меньше плашки, но плашка наезжает на содержимое — растут
    ячейки блокирующих прямоугольников (`_conflict_growth`: удвоенный наезд;
    бокс может стоять и в чужой ячейке — тогда растёт его ячейка), дальше
    так же: геометрия заново, кандидат проверяется заново.

    Так подпись у края сетки (плашка шире крайней колонки: выходит за край
    или наезжает на соседнюю колонку, или просто не помещается над/под
    элементом в верхней/нижней строке) и подпись первой ветки шлюза (зазор
    до цели меньше плашки) раздвигают сетку, а не остаются без места;
    кандидат, который пересекает линию, отбрасывается: у перебора есть и
    другие кандидаты, а если места нет совсем — ячейка растёт в
    `place_labels` (`_no_place_growth`).
    """
    cx = rect[0] + rect[2] / 2.0
    cy = rect[1] + rect[3] / 2.0
    out_w = max(0.0, -rect[0], rect[0] + rect[2] - geo['W'])   # вылет за край
    out_h = max(0.0, -rect[1], rect[1] + rect[3] - geo['H'])
    if not _in_grid(geo, (cx, cy, 0.0, 0.0)):
        if out_w <= EPS and out_h <= EPS:
            return None                 # центра нет в сетке — ячейки нет
        cx = min(max(cx, 0.0), geo['W'])    # крайняя ячейка — та, что у края
        cy = min(max(cy, 0.0), geo['H'])
    ci, ri = _cell_of(state, cx, cy)
    cw = state['widths'][ci]
    ch = state['heights'][ri]
    add_w = max(0.0, lab['w'] - cw)     # ячейка меньше плашки — растём до неё
    add_h = max(0.0, lab['h'] - ch)
    options = []
    if add_w > EPS or add_h > EPS:
        options.append({(ci, ri): (cw + add_w, ch + add_h)})
        if add_w > EPS and add_h > EPS:  # оба направления — пробуем по одному
            options.append({(ci, ri): (cw + add_w, ch)})
            options.append({(ci, ri): (cw, ch + add_h)})
    if out_w > EPS or out_h > EPS:      # кандидат за габаритом — ячейка
        options.append({(ci, ri): (cw + add_w + 2.0 * out_w,  # растёт, пока
                                   ch + add_h + 2.0 * out_h)})  # он не войдёт
    if add_w <= EPS and add_h <= EPS:   # растут ячейки блокирующих объектов
        conflict = _conflict_growth(rect, geo, state)
        if conflict:
            together = {}
            for cci, cri, _dw, _dh, _fw, _fh, tw, th in conflict:
                together[(cci, cri)] = (tw, th)
            options.append(together)
            if len(conflict) > 1:       # и по одной — если вместе не вышло
                for cci, cri, _dw, _dh, _fw, _fh, tw, th in conflict:
                    options.append({(cci, cri): (tw, th)})
    if not options:
        return None
    for cells in options:
        grown = dict(state)
        wl = list(state['widths'])
        hl = list(state['heights'])
        for (cci, cri), (nw, nh) in cells.items():
            wl[cci] = max(wl[cci], nw)
            hl[cri] = max(hl[cri], nh)
        grown['widths'] = wl
        grown['heights'] = hl
        geo2 = geometry(grown, diagram, grid, items)
        lab2 = _lab_in_geo(lab, geo2)
        for name2, rect2 in candidates(lab2, geo2):
            if name2 != name:
                continue
            if _valid(rect2, geo2, {})[0]:
                cci, cri = next(iter(cells))
                return {'id': lab['id'], 'kind': lab['kind'],
                        'text': lab['text'], 'place': name,
                        'cell': (cci, cri),
                        'from': (state['widths'][cci],
                                 state['heights'][cri]),
                        'to': cells[(cci, cri)],
                        'cells': cells}
            break
    return None


def _no_place_growth(lab, geo, state):
    """Места нет ни у одного кандидата — ячейка подписи растёт на плашку.

    «Нет места» — не приговор: если перебор кандидатов не дал ни одного
    валидного и рост по конфликту не нашёлся (`_grow_to_fit` вернул None),
    в этом же проходе растёт ячейка, в которой подпись встала бы: у подписи
    элемента — ячейка его бокса, у подписи линии — ячейка центра первого
    кандидата. Столбец и строка растут на размер плашки (w, h), сетка
    пересчитывается заново, проход начинается сначала — как при любом
    другом росте; предохранитель цикла — MAX_PASSES. None — расти нечего
    (якоря нет вовсе).
    """
    anchor = None
    if lab['kind'] == 'element':
        bx = geo['boxes'].get(lab['id'])
        if bx:
            anchor = (bx[0] + bx[2] / 2.0, bx[1] + bx[3] / 2.0)
    else:
        cands = candidates(lab, geo)
        if cands:
            r = cands[0][1]
            anchor = (r[0] + r[2] / 2.0, r[1] + r[3] / 2.0)
    if anchor is None:
        return None
    ax = min(max(anchor[0], 0.0), geo['W'])     # якорь у края — крайняя ячейка
    ay = min(max(anchor[1], 0.0), geo['H'])
    ci, ri = _cell_of(state, ax, ay)
    cw = state['widths'][ci]
    ch = state['heights'][ri]
    nw = cw + lab['w']
    nh = ch + lab['h']
    return {'id': lab['id'], 'kind': lab['kind'], 'text': lab['text'],
            'place': 'grow', 'cell': (ci, ri), 'from': (cw, ch),
            'to': (nw, nh), 'cells': {(ci, ri): (nw, nh)}}


def place_labels(state, diagram, grid, items):
    """Подписи шага 7: цикл до стабилизации (пересчёт сетки при росте ячеек).

    Проход: геометрия заново → подписи по порядку → для каждой перебор
    кандидатов: невалидный (пересекает линии/боксы/артефакты/подписи)
    пропускается; у первого валидного проверяется ячейка — если она меньше
    подписи (столбец уже ширины или строка ниже высоты), в столбец и строку
    добавляется недостающее (ширина столбца := ширина подписи, высота
    строки := высота подписи), проход начинается заново с пересчётом
    геометрии; иначе кандидат принят.

    Габарит сетки проверяется ПОСЛЕ решения о росте: плашка шире своей
    ячейки (подпись элемента у края сетки — центрированная плашка выходит
    за край) растит ячейку, как и любая другая, и на новой сетке
    проверяется заново. Кандидат за габаритом (подпись не помещается над
    элементом верхней строки) растит ячейку, пока не войдёт в габарит
    (`_grow_to_fit`). Если места нет ни у одного кандидата — ячейка подписи
    растёт на размер плашки (`_no_place_growth`) и проход начинается заново:
    «нет места» не бывает.

    Возвращает (state, labels, log):
      * state — итоговая сетка (widths/heights с учётом роста);
      * labels — итоговые подписи: {kind, id, text, w, h, lines, rect,
        place, cell} (rect — (x, y, w, h) в координатах сетки);
      * log — {'passes': [{'placed': [...], 'grow': {...} | None}, ...],
        'grows': число ростов} — проходы размещения (для анимации).
    """
    state = dict(state)
    passes = []
    grows = 0
    for _pass_no in range(MAX_PASSES):
        geo = geometry(state, diagram, grid, items)
        labels = collect_labels(diagram, items, geo)
        placed = {}
        records = []
        grow = None
        for lab in labels:
            chosen = None
            for name, rect in candidates(lab, geo):
                ok, _why = _valid(rect, geo, placed)
                if ok:
                    cx = rect[0] + rect[2] / 2.0
                    cy = rect[1] + rect[3] / 2.0
                    ci, ri = _cell_of(state, cx, cy)
                    cw = state['widths'][ci]
                    ch = state['heights'][ri]
                    if lab['w'] > cw + EPS or lab['h'] > ch + EPS:
                        grow = {'id': lab['id'], 'kind': lab['kind'],
                                'text': lab['text'], 'place': name,
                                'cell': (ci, ri), 'from': (cw, ch),
                                'to': (max(cw, lab['w']), max(ch, lab['h'])),
                                'cells': {(ci, ri): (max(cw, lab['w']),
                                                     max(ch, lab['h']))}}
                        break              # ячейка мала — растёт, проход заново
                    chosen = (name, rect, (ci, ri))
                    break
                grow = _grow_to_fit(lab, name, rect, state, diagram, grid,
                                    items, geo)
                if grow is not None:
                    break                  # невалиден, но рост ячейки его лечит
            if grow is not None:
                break
            if chosen is None:
                grow = _no_place_growth(lab, geo, state)   # места нет — растёт
                if grow is None:                           # ячейка подписи
                    raise ValueError('labels: no place for %s %r'
                                     % (lab['id'], lab['text']))
                break
            name, rect, cell = chosen
            placed[lab['id']] = rect
            records.append({'kind': lab['kind'], 'id': lab['id'],
                            'text': lab['text'], 'w': lab['w'], 'h': lab['h'],
                            'lines': lab['lines'], 'rect': rect,
                            'place': name, 'cell': cell})
        passes.append({'placed': records, 'grow': grow})
        if grow is None:
            return state, records, {'passes': passes, 'grows': grows}
        state = dict(state)                # освободить место: растут ячейки
        wl = list(state['widths'])
        hl = list(state['heights'])
        for (ci, ri), (nw, nh) in grow['cells'].items():
            wl[ci] = max(wl[ci], nw)
            hl[ri] = max(hl[ri], nh)
        state['widths'] = wl
        state['heights'] = hl
        grows += 1
    raise ValueError('labels: no stabilization in %d passes' % MAX_PASSES)


# ============================================================================
# Шаг 8. Полосные сжатия — pseudocode/step-08
# ============================================================================

def flow_type_geo(fd, boxes):
    """Тип стрелки — заморожен с шага 4 (то же правило, что `grid_flow_type`).

    Аналог `grid_flow_type` в чистых координатах: сжатие полос не меняет
    геометрию стрелки; единственное допустимое изменение — удаление
    вертикального звена, когда концы легли на одну горизонталь (центры
    боксов совпали по y) — стрелка становится прямой (`rl` вправо, `tt`
    иначе). Это же — для Z-стрелки (тип ...+'z', A15).
    """
    t = fd['type']
    if fd.get('from_boundary'):
        return t                   # ветка пограничного события — своя форма
    bs, bt = boxes[fd['src']], boxes[fd['tgt']]
    cy_s = bs[1] + bs[3] / 2.0
    cy_t = bt[1] + bt[3] / 2.0
    if (t in ('bl', 'tl', 'rb', 'rt', 'br') or t.endswith('z')) \
            and abs(cy_s - cy_t) < EPS:
        return 'rl' if (bs[0] + bs[2] / 2.0) < (bt[0] + bt[2] / 2.0) else 'tt'
    return t


def waypoints_geo(fd, t, boxes, arts=()):
    """Ломаная типа t по боксам (формулы A8–A9); нулевые отрезки убираются.

    Z-тип (A15, ...+'z') — своя ломаная (`z_waypoints`): выход из бокового
    джойнта, вертикаль по середине свободного коридора, вход в джойнт.
    bb (обводная ветка между шлюзами): горизонталь идёт под всеми, кого
    ветка обходит, — под боксами и габаритами артефактов (arts: [(хозяин,
    (x, y, w, h))]), что пересекают её по x и стоят выше линии обхода
    (top < y), — с запасом вниз max(LINE_BAND + ARTIFACT_RING, SPACE) от
    самого нижнего: резерв ячейки, но не меньше клиренса шага 8 (линия не
    ближе SPACE к чужому боксу и габариту артефакта — иначе геометрия
    невалидна и сжатие полос не идёт). Кто стоит ниже общего низа концов,
    но на пути линии (артефакт в кольце под задачей), — тоже в створе:
    линия уходит и под него, пока не станет ниже всех.
    """
    if t.endswith('z'):
        return z_waypoints(fd, t, boxes)
    src, tgt = boxes[fd['src']], boxes[fd['tgt']]
    first = handle(src, t[0])
    last = handle(tgt, t[1])
    if t in ('bl', 'tl', 'br'):
        wps = [first, (first[0], last[1]), last]
    elif t in ('rb', 'rt'):
        wps = [first, (last[0], first[1]), last]
    elif t == 'bb':
        gw_bottom = max(src[1] + src[3], tgt[1] + tgt[3])
        x0, x1 = sorted((first[0], last[0]))
        reserve = max(LINE_BAND + ARTIFACT_RING, SPACE)
        yb = gw_bottom + reserve
        while True:                       # под всеми, кто в створе и выше
            bot = gw_bottom               # линии: боксы и габариты артефактов
            for other in boxes.values():
                if other is src or other is tgt:
                    continue
                if other[0] < x1 and other[0] + other[2] > x0 \
                        and other[1] < yb:
                    bot = max(bot, other[1] + other[3])
            for _host, rect in arts:
                if rect[0] < x1 and rect[0] + rect[2] > x0 \
                        and rect[1] < yb:
                    bot = max(bot, rect[1] + rect[3])
            if bot + reserve <= yb + EPS:
                break
            yb = bot + reserve
        wps = [first, (first[0], yb), (last[0], yb), last]
    else:
        wps = [first, last]
    out = [wps[0]]
    for p in wps[1:]:
        if abs(p[0] - out[-1][0]) < EPS_SEG \
                and abs(p[1] - out[-1][1]) < EPS_SEG:
            continue
        out.append(p)
    return out


def derive_geo(fds, boxes, arts=()):
    """Линии тока по чистым координатам: [{id, kind, waypoints, name, type}].

    fds — flow_defs состояния шага 5 (порядок XML; входы лестницы gw_*/first_*).
    arts — габариты артефактов [(хозяин, (x, y, w, h))] (как `art_rects`):
    обводная ветка `bb` идёт под ними, как под боксами.
    """
    out = []
    for fd in fds:
        t = flow_type_geo(fd, boxes)
        out.append({'id': fd['id'], 'kind': 'sequence',
                    'waypoints': waypoints_geo(fd, t, boxes, arts),
                    'name': fd.get('name', ''), 'type': t})
    return out


def rect_seg_dist(rect, p, q):
    """Расстояние между прямоугольником (x, y, w, h) и осевым отрезком p–q."""
    x, y, w, h = rect
    x0, y0, x1, y1 = x, y, x + w, y + h
    sx0, sx1 = min(p[0], q[0]), max(p[0], q[0])
    sy0, sy1 = min(p[1], q[1]), max(p[1], q[1])
    dx = max(x0 - sx1, sx0 - x1, 0.0)
    dy = max(y0 - sy1, sy0 - y1, 0.0)
    return (dx * dx + dy * dy) ** 0.5


def rect_dist(a, b):
    """Расстояние между прямоугольниками (0 — пересекаются или касаются)."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    dx = max(bx - (ax + aw), ax - (bx + bw), 0.0)
    dy = max(by - (ay + ah), ay - (by + bh), 0.0)
    return (dx * dx + dy * dy) ** 0.5


def artifact_offsets(places, boxes):
    """Смещения габаритов артефактов относительно своего элемента.

    places — {id элемента: [{'art', 'x', 'y'}]} (раскладка шагов 6–7);
    boxes — боксы входной раскладки. Возвращает [(host, (dx, dy, w, h))] —
    габарит артефакта (форма + подпись) едет вместе с элементом.
    """
    out = []
    for host, pls in places.items():
        b = boxes[host]
        for pl in pls:
            art = pl['art']
            out.append((host, (pl['x'] - b[0], pl['y'] - b[1],
                               art['w'], art['h'])))
    return out


def art_rects(arts, boxes):
    """Габариты артефактов при данных боксах: [(host, (x, y, w, h))]."""
    out = []
    for host, (dx, dy, w, h) in arts:
        b = boxes[host]
        out.append((host, (b[0] + dx, b[1] + dy, w, h)))
    return out


def place_rects(places):
    """Габариты артефактов по их местам: [(host, (x, y, w, h))].

    places — {id элемента: [{'art', 'x', 'y'}]} (move_artifacts шага 6–8);
    тот же формат габаритов, что у `art_rects`, — для `derive_geo`.
    """
    return [(host, (pl['x'], pl['y'], pl['art']['w'], pl['art']['h']))
            for host, pls in places.items() for pl in pls]


def valid_geo(fds, boxes, flows, arts=(), space=SPACE, attached=None):
    """Геометрия корректна (как шаг 5, плюс минимальные расстояния).

    * отрезки ломаных только осевые и не короче EPS_SEG;
    * **колено стрелки — не короче запаса пространства**: у ломаной с
      изгибом (три точки и больше) каждый отрезок не короче space —
      вэйпойнты ломаной взаимные коллайдеры, колено не схлопывается в
      точку (иначе стрелка идёт вдоль границы своего бокса и «прилипает»
      к элементу);
    * боксы элементов попарно не пересекаются;
    * ни один отрезок не пересекает внутренность бокса — и подходит к
      чужому (не своему концу) боксу не ближе space;
    * габариты артефактов (форма + подпись) — тоже объекты: отрезок не
      пересекает и не подходит ближе space, чужой бокс — тоже.
    arts — [(host_id, (x, y, w, h)), ...]; возвращает None или причину.

    attached — {пограничное событие: хозяин}: событие стоит НА границе
    хозяина — пересечение с его боксом допустимо, отрезки его ветки не
    проверяются на клиренс к боксу хозяина; клиренс до самого пограничного
    тоже не проверяется (линии хозяина проходят у его границы; пересечение
    по-прежнему запрещено); сам он не «чужой бокс» для артефактов.
    """
    att = attached or {}
    own = {fd['id']: (fd['src'], fd['tgt']) for fd in fds}
    for fl in flows:
        wps = fl['waypoints']
        if len(wps) < 2:
            return 'degenerate ' + fl['id']
        for p, q in zip(wps, wps[1:]):
            if _seg_orient(p, q) in (None, 'd') \
                    or abs(p[0] - q[0]) + abs(p[1] - q[1]) < EPS_SEG:
                return 'segment ' + fl['id']
            if len(wps) > 2 \
                    and abs(p[0] - q[0]) + abs(p[1] - q[1]) < space - EPS:
                return 'knee ' + fl['id']
    ids = list(boxes)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if _rects_overlap(boxes[ids[i]], boxes[ids[j]]):
                if att.get(ids[i]) == ids[j] or att.get(ids[j]) == ids[i]:
                    continue             # пограничное на границе хозяина
                return 'boxes %s %s' % (ids[i], ids[j])
    for fl in flows:
        src, tgt = own.get(fl['id'], (None, None))
        host_s = att.get(src) if src else None
        host_t = att.get(tgt) if tgt else None
        wps = fl['waypoints']
        for p, q in zip(wps, wps[1:]):
            for bid, box in boxes.items():
                if _seg_hits_rect(p, q, box):
                    return 'segment %s x %s' % (fl['id'], bid)
                if bid != src and bid != tgt and bid != host_s \
                        and bid != host_t and bid not in att \
                        and rect_seg_dist(box, p, q) < space - EPS:
                    return 'clearance %s x %s' % (fl['id'], bid)
            for host, rect in arts:
                if _seg_hits_rect(p, q, rect) \
                        or rect_seg_dist(rect, p, q) < space - EPS:
                    return 'artifact %s x %s' % (fl['id'], host)
    for bid, box in boxes.items():
        if bid in att:
            continue                  # пограничное — на хозяине, не чужой
        for host, rect in arts:
            if host == bid:
                continue
            if _rects_overlap(box, rect) \
                    or rect_dist(box, rect) < space - EPS:
                return 'artifact-box %s x %s' % (host, bid)
    return None


def capture(state, items):
    """Захват полос по сеточным идентификаторам — единственное место, где
    используется сетка: столбец и строка слота элемента (state['pos']).

    Возвращает ({столбец: [id, ...]}, {строка: [id, ...]}).
    """
    cols, rows = {}, {}
    for it in items:
        ci, ri = state['pos'][it['id']]
        cols.setdefault(ci, []).append(it['id'])
        rows.setdefault(ri, []).append(it['id'])
    return cols, rows


def shift_limit(boxes, ids, axis, space=SPACE):
    """Предел сдвига полосы влево ('h') / вверх ('v') по элементам.

    Зазор между элементом полосы и соседним статичным элементом (перекрытие
    проекций на другую ось) не становится меньше константы SPACE — коридора
    для прохода стрелок; плюс расстояние до границы 0 (крайняя полоса встаёт
    в 0). Если предел ≤ 0 — полоса не двигается.

    Коллайдер — то, что видно на схеме (форма элемента, габарит артефакта,
    плашка подписи); пустой резерв ячейки (кольцо, полоса линий) коллайдером
    не считается. Поэтому по вертикали и по горизонтали зазор одинаковый —
    SPACE: форма элемента — весь его габарит (шаг 3), а фактическое
    содержимое кольца (артефакты) и подписи проверяются в `valid_geo` /
    `labels_ok` там, где оно есть.
    """
    lim = min(boxes[i][axis] for i in ids)          # до границы 0
    for m in ids:
        bm = boxes[m]
        for s, bs in boxes.items():
            if s in ids:
                continue
            if axis == 0:
                if bm[1] + EPS < bs[1] + bs[3] and bs[1] + EPS < bm[1] + bm[3]:
                    if bs[0] + bs[2] <= bm[0] + EPS:
                        lim = min(lim, bm[0] - (bs[0] + bs[2]) - space)
            else:
                if bm[0] + EPS < bs[0] + bs[2] and bs[0] + EPS < bm[0] + bm[2]:
                    if bs[1] + bs[3] <= bm[1] + EPS:
                        lim = min(lim, bm[1] - (bs[1] + bs[3]) - space)
    return max(lim, 0.0)


def _shift_boxes(boxes, ids, axis, delta):
    """Новые боксы: полоса сдвинута на delta по оси (< 0 — влево/вверх)."""
    out = {k: list(v) for k, v in boxes.items()}
    for i in ids:
        out[i][axis] += delta
    return out


def _max_valid(fds, boxes, ids, axis, lim, arts=(), space=SPACE,
               labels_ok=None, attached=None):
    """Максимальный сдвиг |delta| ≤ lim (влево/вверх), при котором valid.

    valid — геометрия корректна (valid_geo), подписи размещаются
    (labels_ok, если задан) и число столкновений стрелок не растёт
    (линии — коллайдеры: пересечение/наложение отрезков чужих стрелок;
    стволы не в счёт): сжатие полос не создаёт геометрию, в которой подписи
    шага 7 не находят места или стрелки идут сквозь/вдоль чужих. Сначала
    проверяется сам предел; если он ломает геометрию — деление пополам.
    Возвращает (delta, причина отказа | None).
    """
    base = flows_clashes(derive_geo(fds, boxes, art_rects(arts, boxes)))

    def ok(nb):
        flows = derive_geo(fds, nb, art_rects(arts, nb))
        why = valid_geo(fds, nb, flows, art_rects(arts, nb), space, attached)
        if why is not None:
            return why
        if flows_clashes(flows) > base:
            return 'clash'
        if labels_ok is not None and not labels_ok(nb):
            return 'labels'
        return None

    nb = _shift_boxes(boxes, ids, axis, -lim)
    if ok(nb) is None:
        return lim, None
    lo, hi = 0.0, lim
    for _ in range(60):
        mid = (lo + hi) / 2.0
        nb = _shift_boxes(boxes, ids, axis, -mid)
        if ok(nb) is None:
            lo = mid
        else:
            hi = mid
    nb = _shift_boxes(boxes, ids, axis, -(lo + 1e-4))
    return lo, ok(nb)


def lane_bands(items, boxes, places, labels):
    """Диапазоны содержимого дорожек (ролей) по вертикали: {роль: [top, bottom]}.

    Содержимое дорожки — то, что видно на схеме: боксы элементов, габариты
    их артефактов и подписи элементов (`labels` — записи place_labels_geo).
    Та же полоса роли, что у pool_shapes: граница соседних дорожек — середина
    зазора между диапазонами.
    """
    bands = {}
    for it in items:
        b = boxes[it['id']]
        band = bands.setdefault(it['role'], [b[1], b[1] + b[3]])
        band[0] = min(band[0], b[1])
        band[1] = max(band[1], b[1] + b[3])
        for pl in places.get(it['id'], ()):
            band[0] = min(band[0], pl['y'])
            band[1] = max(band[1], pl['y'] + pl['art']['h'])
    role_of = {it['id']: it['role'] for it in items}
    for lab in labels:
        if lab['kind'] == 'element' and lab['id'] in role_of:
            r = lab['rect']
            band = bands[role_of[lab['id']]]
            band[0] = min(band[0], r[1])
            band[1] = max(band[1], r[1] + r[3])
    return bands


def lane_gap_ok(items, boxes, places, labels, lane_gap):
    """Зазор между содержимым дорожек не меньше lane_gap (`LANE_GAP`).

    То же правило, что у `_lane_limit`: дорожка с большей ролью не ближе
    lane_gap к низу содержимого дорожек с меньшим номером роли — боксов,
    габаритов артефактов и подписей элементов (`lane_bands`). Тогда
    линия-разделитель дорожек (середина зазора) отстоит от содержимого не
    меньше чем на POOL_PAD и не пересекает ни форму, ни подпись.
    """
    bands = lane_bands(items, boxes, places, labels)
    bottom = None
    for role in sorted(bands):
        if bottom is not None and bands[role][0] - bottom < lane_gap - EPS:
            return False
        bottom = bands[role][1] if bottom is None \
            else max(bottom, bands[role][1])
    return True


def _lane_limit(boxes, ids, arts, roles, lane_gap, labels=None):
    """Предел подъёма полосы по дорожкам: не заходить в дорожки выше.

    Полоса (все элементы одной строки слота — одной роли) поднимается не
    выше, чем на lane_gap от низа содержимого дорожек с меньшим номером
    роли: содержимое — боксы, габариты их артефактов и подписи элементов
    (`labels` — записи place_labels_geo на этой геометрии, как в
    `lane_bands`). Линия-разделитель дорожек проходит посередине зазора и
    не пересекает ни формы, ни подписи. None — дорожек выше нет.
    """
    role = roles[ids[0]]
    rects = art_rects(arts, boxes)
    lab_rects = {}
    for lab in labels or ():
        if lab['kind'] == 'element':
            lab_rects[lab['id']] = lab['rect']
    top = min(boxes[i][1] for i in ids)
    for host, r in rects:
        if host in ids:
            top = min(top, r[1])
    for eid in ids:
        if eid in lab_rects:
            top = min(top, lab_rects[eid][1])
    bottom = None
    for eid, rl in roles.items():
        if rl >= role:
            continue
        b = boxes[eid]
        val = b[1] + b[3]
        for host, r in rects:
            if host == eid:
                val = max(val, r[1] + r[3])
        if eid in lab_rects:
            val = max(val, lab_rects[eid][1] + lab_rects[eid][3])
        bottom = val if bottom is None else max(bottom, val)
    if bottom is None:
        return None
    return top - bottom - lane_gap


def compact(fds, boxes, cols, rows, arts=(), space=SPACE,
            max_rounds=MAX_ROUNDS, roles=None, lane_gap=0.0,
            labels_ok=None, attached=None, lane_labels=None):
    """Полосное сжатие раскладки.

    Горизонтальный проход: столбцы по очереди слева направо, полоса
    сдвигается влево; повторять до стабилизации. Вертикальный: строки
    сверху вниз, полоса сдвигается вверх; до стабилизации. Внешний цикл —
    пока пара проходов даёт сдвиги.

    boxes — {id: [x, y, w, h]} (чистые координаты входной раскладки);
    cols, rows — полосы (capture); arts — габариты артефактов
    относительно своих элементов (artifact_offsets); space — константа
    SPACE (зазор между видимыми объектами — коридор для прохода стрелок).

    roles — {id: роль} (дорожка элемента), lane_gap — мин. зазор между
    содержимым соседних дорожек: вертикальный проход не поднимает полосу
    выше, чем на lane_gap от низа содержимого дорожек с меньшим номером
    роли (_lane_limit) — дорожки остаются разделимыми. Содержимое дорожки —
    боксы, габариты артефактов и подписи элементов: lane_labels(boxes)
    отдаёт подписи элементов на этой геометрии (как place_labels_geo; None —
    подписи не учитываются, только боксы и артефакты).

    labels_ok — проверка «подписи размещаются» (шаг 7): сдвиг полосы,
    после которого подпись не находит места, недопустим — сжатие не
    создаёт тесную геометрию (см. _max_valid).

    Возвращает (boxes, log): log — [{'axis' ('h'|'v'), 'band', 'ids',
    'delta', 'why', 'boxes'}] — 'boxes' после сдвига (для анимации).
    """
    boxes = {k: list(v) for k, v in boxes.items()}
    log = []
    rnd = 0
    cached_box, cached_labels = None, None
    while rnd < max_rounds:
        rnd += 1
        n0 = len(log)
        while True:                            # горизонталь: слева направо
            moved = 0
            for k in sorted(cols):
                ids = cols[k]
                lim = shift_limit(boxes, ids, 0, space)
                if lim <= EPS:
                    continue
                d, why = _max_valid(fds, boxes, ids, 0, lim, arts, space,
                                    labels_ok, attached)
                if d <= EPS:
                    continue
                boxes = _shift_boxes(boxes, ids, 0, -d)
                moved += 1
                log.append({'axis': 'h', 'band': k, 'ids': list(ids),
                            'delta': d, 'why': why, 'boxes': boxes})
            if not moved:
                break
        while True:                            # вертикаль: сверху вниз
            moved = 0
            for k in sorted(rows):
                ids = rows[k]
                lim = shift_limit(boxes, ids, 1, space)
                if roles is not None and lim > EPS:
                    labels = None
                    if lane_labels:            # подписи на этой геометрии
                        if boxes is not cached_box:
                            cached_box, cached_labels = boxes, lane_labels(boxes)
                        labels = cached_labels
                    lane_lim = _lane_limit(boxes, ids, arts, roles, lane_gap,
                                           labels)
                    if lane_lim is not None:
                        lim = min(lim, lane_lim)
                if lim <= EPS:
                    continue
                d, why = _max_valid(fds, boxes, ids, 1, lim, arts, space,
                                    labels_ok, attached)
                if d <= EPS:
                    continue
                boxes = _shift_boxes(boxes, ids, 1, -d)
                moved += 1
                log.append({'axis': 'v', 'band': k, 'ids': list(ids),
                            'delta': d, 'why': why, 'boxes': boxes})
            if not moved:
                break
        if len(log) == n0:
            break
    return boxes, log


def _bands_gap(boxes, prev_ids, ids, axis):
    """Минимальный зазор между соседними полосами (prev → cur) по оси.

    Пары — элементы с перекрытием проекций на другую ось, где элемент
    предыдущей полосы слева (сверху). None — таких пар нет.
    """
    best = None
    for m in ids:
        bm = boxes[m]
        for s in prev_ids:
            bs = boxes[s]
            if axis == 0:
                if bm[1] + EPS < bs[1] + bs[3] and bs[1] + EPS < bm[1] + bm[3] \
                        and bs[0] + bs[2] <= bm[0] + EPS:
                    gap = bm[0] - (bs[0] + bs[2])
                    best = gap if best is None else min(best, gap)
            else:
                if bm[0] + EPS < bs[0] + bs[2] and bs[0] + EPS < bm[0] + bm[2] \
                        and bs[1] + bs[3] <= bm[1] + EPS:
                    gap = bm[1] - (bs[1] + bs[3])
                    best = gap if best is None else min(best, gap)
    return best


def align_gaps(boxes, cols, rows, space=SPACE):
    """Выравнивание зазоров после сжатия (шаг 8): тесные — раздвинуть.

    Сдвиги идут только к началу (влево/вверх), поэтому полоса, которую
    нельзя подтянуть (зазор до полосы выше уже меньше SPACE), «примерзает»
    с тесным зазором — например, полоса из сетки пришла с зазором меньше
    SPACE. Зазор между видимыми объектами соседних полос должен быть не
    меньше SPACE: тесный (0 < gap < SPACE) раздвигается до SPACE — полоса
    (и все следующие) сдвигаются вправо (столбцы) / вниз (строки) на
    недостающее. Сравнение — со всеми предыдущими полосами (не только с
    соседней по индексу: полоса выше может не иметь элементов в этой части
    схемы).
    """
    boxes = {k: list(v) for k, v in boxes.items()}
    for axis, maps in ((0, cols), (1, rows)):
        keys = sorted(maps)
        for i in range(1, len(keys)):
            gap = None
            for j in range(i):               # зазоры до всех предыдущих полос
                g = _bands_gap(boxes, maps[keys[j]], maps[keys[i]], axis)
                if g is not None and g > EPS:
                    gap = g if gap is None else min(gap, g)
            if gap is None:
                continue                     # соседних пар нет
            if gap >= space - EPS:
                continue                     # уже не меньше SPACE
            delta = space - gap
            for kk in keys[i:]:
                for eid in maps[kk]:
                    boxes[eid][axis] += delta
    return boxes


def move_artifacts(places, boxes0, boxes):
    """Артефакты едут со своим элементом: смещение = смещению элемента."""
    out = {}
    for host, pls in places.items():
        dx = boxes[host][0] - boxes0[host][0]
        dy = boxes[host][1] - boxes0[host][1]
        out[host] = [{'art': pl['art'], 'x': pl['x'] + dx, 'y': pl['y'] + dy}
                     for pl in pls]
    return out


def label_geo(boxes, flows, msg_flows, assoc, places):
    """Геометрия для подписей шага 7 по чистым координатам: тот же словарь,
    что geometry, но без сетки."""
    segs = []
    for f in flows:
        for p, q in zip(f['waypoints'], f['waypoints'][1:]):
            segs.append(('seq:' + f['id'], p, q))
    for f in msg_flows:
        for p, q in zip(f['waypoints'], f['waypoints'][1:]):
            segs.append(('msg:' + f['id'], p, q))
    for a in assoc:
        for p, q in zip(a['waypoints'], a['waypoints'][1:]):
            segs.append(('assoc:' + a['id'], p, q))
    arts = [(pl['x'], pl['y'], pl['art']['w'], pl['art']['h'])
            for pls in places.values() for pl in pls]
    W = max([b[0] + b[2] for b in boxes.values()]
            + [a[0] + a[2] for a in arts], default=0.0)   # пустая структура
    H = max([b[1] + b[3] for b in boxes.values()]
            + [a[1] + a[3] for a in arts], default=0.0)
    return {'boxes': boxes, 'flows': flows, 'msg_flows': msg_flows,
            'assoc': assoc, 'places': places, 'segs': segs, 'arts': arts,
            'W': W, 'H': H}


class LabelNoPlace(ValueError):
    """Подпись не находит места на чистой геометрии (шаг 8, 8e)."""

    def __init__(self, lab):
        super().__init__('labels: no place for %s %r'
                         % (lab['id'], lab['text']))
        self.lab = lab


def place_labels_geo(diagram, items, geo, kinds=None):
    """Подписи на чистой геометрии: те же сбор и кандидаты шага 7
    (collect_labels, candidates); берётся первый валидный кандидат.

    Если ни один кандидат не валиден — LabelNoPlace (лаб): вызывающий
    (geometry_geo) раздвигает полосу подписи и повторяет проход — тесная
    геометрия раздвигается (как рост ячейки шага 7).

    kinds — какие виды подписей ставить/проверять ({'element', 'flow',
    'message', 'assoc'}); None — все. Шаг 9 проверяет сдвиг фрагмента без
    линий сообщений и ассоциаций (`_labels_placeable`, kinds=('element',
    'flow')): их трассы и подписи после сдвига считаются заново.

    Возвращает [{kind, id, text, w, h, lines, rect, place}] — как labels7.
    """
    placed = {}
    out = []
    for lab in collect_labels(diagram, items, geo):
        if kinds is not None and lab['kind'] not in kinds:
            continue
        chosen = None
        for name, rect in candidates(lab, geo):
            ok, _why = _valid(rect, geo, placed, bounded=False)
            if ok:
                chosen = (name, rect)
                break
        if chosen is None:
            raise LabelNoPlace(lab)
        placed[lab['id']] = chosen[1]
        out.append({'kind': lab['kind'], 'id': lab['id'],
                    'text': lab['text'], 'w': lab['w'], 'h': lab['h'],
                    'lines': lab['lines'], 'rect': chosen[1],
                    'place': chosen[0]})
    return out


def _band_span(ids, boxes, axis):
    """Протяжённость полосы по оси (0 — X, 1 — Y): max(конец) − min(начало)."""
    if not ids:
        return 0.0
    lo = min(boxes[i][axis] for i in ids)
    hi = max(boxes[i][axis] + boxes[i][axis + 2] for i in ids)
    return hi - lo


def _band_of_point(ids_map, boxes, axis, value):
    """Полоса (столбец/строка), в чей интервал попадает координата.

    Интервал полосы — [min, max(конец)] её элементов по оси. Если точка вне
    всех интервалов — ближайшая полоса.
    """
    best = None
    best_dist = None
    for k, ids in ids_map.items():
        lo = min(boxes[i][axis] for i in ids)
        hi = max(boxes[i][axis] + boxes[i][axis + 2] for i in ids)
        if lo - EPS <= value <= hi + EPS:
            return k
        dist = lo - value if value < lo else value - hi
        if best_dist is None or dist < best_dist:
            best, best_dist = k, dist
    return best


def _grow_label_band(lab, geo, boxes, cols, rows, granted):
    """Раздвинуть тесную геометрию под подпись (шаг 8, как рост ячейки 7).

    Правило шага 7 «подпись помещается в свою ячейку: width[c] ≥ w,
    height[r] ≥ h» на чистой координатах: полоса подписи (столбец/строка,
    куда попадает центр её предпочтительного кандидата) должна быть не уже
    подписи; если уже — полоса расширяется до подписи: все полосы правее
    (ниже) сдвигаются на недостающее. granted — уже выданные полосам
    размеры ({('h'|'v', полоса): размер}), чтобы полоса не росла дважды.

    Возвращает раздвинутые boxes | None (раздвигать некуда — полоса и так
    не уже подписи: место занято линиями/боксами, не шириной полосы).
    """
    cand = candidates(lab, geo)
    if not cand:
        return None
    rect = cand[0][1]
    cx, cy = rect[0] + rect[2] / 2.0, rect[1] + rect[3] / 2.0
    for axis, key, maps, value, need in (
            (0, 'h', cols, cx, lab['w']),
            (1, 'v', rows, cy, lab['h'])):
        if not maps:
            continue
        k = _band_of_point(maps, boxes, axis, value)
        if k is None:
            continue
        span = max(_band_span(maps[k], boxes, axis), granted.get((key, k), 0.0))
        if need <= span + EPS:
            continue
        delta = need - span
        granted[(key, k)] = need
        out = {i: list(b) for i, b in boxes.items()}
        for kk, ids in maps.items():
            if kk <= k:
                continue
            for i in ids:
                out[i][axis] += delta
        return out
    return None


def _place_labels_at(diagram, items, fds, boxes, places0, boxes0,
                     kinds=None, lines=True):
    """Подписи шага 7 на геометрии boxes (чистые координаты): как
    place_labels_geo — (подписи, места артефактов) | None (не находят места).

    kinds — какие виды подписей ставить ({'element', 'flow', 'message',
    'assoc'}); None — все. lines — считать ли трассы потоков сообщений и
    ассоциаций (они — препятствия для подписей); False — не считать вовсе.
    """
    try:
        bt = {k: tuple(v) for k, v in boxes.items()}
        places = move_artifacts(places0, boxes0, boxes)
        flows = derive_geo(fds, boxes, place_rects(places))
        if lines:
            msg = route_message_flows(diagram, bt)
            assoc = association_lines(diagram, bt, places,
                                      avoid=[f['waypoints'] for f in msg],
                                      nested=nested_boxes(items, boxes))
        else:
            msg, assoc = [], []
        geo = label_geo(bt, flows, msg, assoc, places)
        return place_labels_geo(diagram, items, geo, kinds=kinds), places
    except LabelNoPlace:
        return None


def _labels_placeable(diagram, items, fds, boxes, places0, boxes0,
                      kinds=None, lines=True, lane_gap=None):
    """Подписи шага 8 размещаются на этой геометрии (без раздвижения).

    Проверка для сжатия (compact, labels_ok): сдвиг полосы, после которого
    подпись шага 7 не находит валидного кандидата, недопустим — сжатие не
    создаёт тесную геометрию.

    kinds — какие виды подписей проверять ({'element', 'flow', 'message',
    'assoc'}); None — все. lines — считать ли трассы потоков сообщений и
    ассоциаций (они — препятствия для подписей); False — не считать вовсе.
    Шаг 9 (сдвиг изолированного фрагмента) проверяет подписи элементов и
    линий тока (kinds=('element', 'flow')) без линий сообщений и
    ассоциаций (lines=False): это не коллайдеры фрагмента, после сдвига
    они прокладываются заново.

    lane_gap — зазор между содержимым соседних дорожек (`LANE_GAP`):
    подписи элементов — часть содержимого дорожки (`lane_bands`), поэтому
    сдвиг, после которого плашка пересекает линию-разделитель дорожек,
    недопустим (lane_gap_ok); None — дорожки не проверяются.
    """
    res = _place_labels_at(diagram, items, fds, boxes, places0, boxes0,
                           kinds=kinds, lines=lines)
    if res is None:
        return False
    labels, places = res
    if lane_gap is not None and not lane_gap_ok(items, boxes, places,
                                                labels, lane_gap):
        return False
    return True


def geometry_geo(diagram, items, fds, boxes, places0, boxes0,
                 cols=None, rows=None, max_passes=MAX_PASSES):
    """Полная геометрия раскладки по чистым координатам (для DI-слоя):

    линии тока (derive_geo), артефакты (едут со своим элементом),
    потоки сообщений и ассоциации (шаг 6), подписи (заново, как шаг 7).

    Подписи ставятся по правилам шага 7 — с раздвижением: если подпись не
    находит валидного кандидата, полоса подписи расширяется до её ширины
    (высоты), полосы правее (ниже) сдвигаются, геометрия пересчитывается
    и проход повторяется до стабилизации. cols, rows — полосы (capture,
    шаг 8); без них раздвигать нечем — ошибка подписи пробрасывается.
    """
    boxes = {k: list(v) for k, v in boxes.items()}
    granted = {}
    for _ in range(max_passes):
        bt = {k: tuple(v) for k, v in boxes.items()}
        places = move_artifacts(places0, boxes0, boxes)
        flows = derive_geo(fds, boxes, place_rects(places))
        msg = route_message_flows(diagram, bt)
        assoc = association_lines(diagram, bt, places,
                                  avoid=[f['waypoints'] for f in msg],
                                  nested=nested_boxes(items, boxes),
                                  labels=nested_labels(items, boxes))
        geo = label_geo(bt, flows, msg, assoc, places)
        try:
            labels = place_labels_geo(diagram, items, geo)
        except LabelNoPlace as exc:
            grown = _grow_label_band(exc.lab, geo, boxes, cols, rows, granted)
            if grown is None:
                raise
            boxes = grown
            continue
        return {'boxes': bt, 'flows': flows, 'msg_flows': msg,
                'assoc': assoc, 'places': places, 'labels': labels}
    raise ValueError('labels: no stabilization in %d passes' % max_passes)


# ============================================================================
# Шаг 9. Финальный сдвиг изолированных фрагментов — pseudocode/step-09
# ============================================================================

def link_catch_roots(diagram, elems):
    """Корни изолированных фрагментов — ловящие ссылки (link catch).

    Событие-ссылка «ловит» одноимённый выброс (`link_pairs` шага 1): выброс
    остаётся в своей ветке, а с ловящей ссылки начинается отдельный поток
    структуры — кандидат в изолированный фрагмент. Порядок — порядок XML.
    """
    return [eid for eid in elems
            if diagram.nodes[eid]['tag'] == 'intermediateCatchEvent'
            and diagram.nodes[eid].get('link')]


def link_fragment(diagram, root, elems):
    """Фрагмент потока от корня root: обход по связям потока структуры.

    Обход в ширину от ловящей ссылки: исходящие связи (`outgoing`),
    граничные события элемента (`boundary_children`) и пара link-выброса
    (выброс → его ловящая). Возвращает (ids, isolated):

      * ids — элементы фрагмента (порядок обхода, все — из elems);
      * isolated — фрагмент изолирован: ни одна связь потока не входит в
        него извне (у корня-ловящей входящих связей нет) и ни одна не
        выходит наружу: link-выброс фрагмента ловит ловящая из фрагмента,
        граничное событие стоит на хозяине из фрагмента.
    """
    pairs = link_pairs(diagram, elems)
    back = {c: t for t, c in pairs.items()}
    inside = {root}
    order = [root]
    i = 0
    while i < len(order):
        e = order[i]
        i += 1
        tg = outgoing(diagram, e) + boundary_children(diagram, e, elems)
        if e in pairs:
            tg = tg + [pairs[e]]            # выброс → его ловящая
        for t in tg:
            if t not in inside:
                inside.add(t)
                order.append(t)
    isolated = not incoming(diagram, root)
    for e in order:
        if e != root and any(s not in inside for s in incoming(diagram, e)):
            isolated = False                # вход в фрагмент извне
        if e != root and e in back and back[e] not in inside:
            isolated = False                # ловит выброс снаружи
        if e in pairs and pairs[e] not in inside:
            isolated = False                # выброс ведёт наружу
        host = diagram.nodes[e].get('attached')
        if host and host not in inside:
            isolated = False                # граничное без хозяина внутри
    return order, isolated


def shift_isolated_fragments(diagram, items, fds, boxes, arts=(), space=SPACE,
                             labels_ok=None, attached=None):
    """Шаг 9: финальный сдвиг изолированных фрагментов влево.

    Корни — ловящие ссылки структуры (`link_catch_roots`): обход по связям
    потока (`link_fragment`) даёт фрагмент; изолированный фрагмент
    двигается целиком влево. Правила те же, что у полосы шага 8, только
    «полоса» здесь — набор элементов фрагмента, а не столбец сетки:

      * предел — видимые коллайдеры (`shift_limit`): зазор до соседнего
        объекта не меньше SPACE, до края схемы — 0;
      * максимальный сдвиг — `_max_valid`: геометрия корректна (`valid_geo`:
        боксы, линии тока, габариты артефактов и их клиренс) и подписи
        размещаются (`labels_ok`, только виды 'element' и 'flow' — подписи
        элементов и линий тока).

    Линии сообщений и ассоциаций фрагмента — не коллайдеры: они не
    входят в проверку сдвига. После сдвига они уничтожаются и рисуются
    заново по правилам шага 6 на новой геометрии (geometry_geo), подписи
    ставятся заново по правилам шага 7 — поэтому правила отрисовки этих
    линий и их подписей проверяются на каждой сдвинутой раскладке, а не
    подстраиваются под сдвиг.

    Фрагменты обходятся слева направо (по левому краю) — как столбцы шага
    8: сдвиг левого освобождает место правому. Проход один, без
    стабилизации: фрагменты изолированы, связей потока между ними нет.

    Возвращает (boxes, log); log — [{'frag', 'ids', 'delta', 'why',
    'boxes'}] (имя корня, элементы, сдвиг, причина отказа, боксы после).
    """
    boxes = {k: list(v) for k, v in boxes.items()}
    log = []
    elems = [it['id'] for it in items]
    frags = []
    for root in link_catch_roots(diagram, elems):
        ids, isolated = link_fragment(diagram, root, elems)
        if isolated:
            frags.append((min(boxes[i][0] for i in ids), root, ids))
    for _left, root, ids in sorted(frags):
        lim = shift_limit(boxes, ids, 0, space)
        if lim <= EPS:
            continue
        d, why = _max_valid(fds, boxes, ids, 0, lim, arts, space,
                            labels_ok, attached)
        if d <= EPS:
            continue
        boxes = _shift_boxes(boxes, ids, 0, -d)
        log.append({'frag': root, 'ids': list(ids), 'delta': d,
                    'why': why, 'boxes': boxes})
    return boxes, log


def event_subprocess_roots(diagram, elems):
    """Корни изолированных фрагментов — событийные подпроцессы.

    `triggeredByEvent="true"`: подпроцесс запускается событием, входящих
    связей потока у него нет — поток структуры начинается с него, как с
    ловящей ссылки. Порядок — порядок XML.
    """
    return [eid for eid in elems
            if diagram.nodes[eid].get('triggered_by_event')]


def _frag_rects(boxes, ids):
    """Габарит фрагмента (x0, y0, x1, y1) по его боксам."""
    xs0 = min(boxes[i][0] for i in ids)
    ys0 = min(boxes[i][1] for i in ids)
    xs1 = max(boxes[i][0] + boxes[i][2] for i in ids)
    ys1 = max(boxes[i][1] + boxes[i][3] for i in ids)
    return xs0, ys0, xs1, ys1


def _role_band(boxes, arts, roles, role):
    """Полоса дорожки (роли) по содержимому — (top, bottom).

    Как в pool_shapes: диапазон по боксам элементов роли и габаритам их
    артефактов. Фрагмент, вставший внутрь полосы, высоту дорожки не
    меняет.
    """
    top = bottom = None
    for eid, b in boxes.items():
        if roles.get(eid) != role:
            continue
        top = b[1] if top is None else min(top, b[1])
        bottom = b[1] + b[3] if bottom is None else max(bottom,
                                                        b[1] + b[3])
    for host, r in art_rects(arts, boxes):
        if roles.get(host) != role:
            continue
        top = r[1] if top is None else min(top, r[1])
        bottom = r[1] + r[3] if bottom is None else max(bottom,
                                                        r[1] + r[3])
    return top, bottom


def _frag_free(boxes, ids, arts, space):
    """Место фрагмента свободно: до чужих боксов и чужих габаритов
    артефактов — не ближе space; габариты артефактов фрагмента — тоже."""
    rects = art_rects(arts, boxes)
    own = [boxes[i] for i in ids] + [r for h, r in rects if h in ids]
    other = [b for k, b in boxes.items() if k not in ids] \
        + [r for h, r in rects if h not in ids]
    for a in own:
        for b in other:
            if rect_dist(a, b) < space - EPS:
                return False
    return True


def _others_span(boxes, ids, arts):
    """Горизонтальный габарит чужих — (xmin, xmax) по боксам и габаритам
    артефактов всего, что не входит в фрагмент.

    Место событийного подпроцесса обязано в него входить: створ сам по себе
    (пересечение x-диапазона с элементом другой роли) не мешает месту
    вылезти за край схемы — тогда схема растёт по ширине (27.12.2026).
    """
    rects = [b for k, b in boxes.items() if k not in ids] \
        + [r for h, r in art_rects(arts, boxes) if h not in ids]
    return min(r[0] for r in rects), max(r[0] + r[2] for r in rects)


def _place_ok(cand, boxes, x, y, fds, arts, roles, space, labels_ok,
              attached):
    """Место фрагмента в (x, y) корректно: полоса роли, габарит чужих,
    створ, зазор, геометрия и подписи."""
    fx0, fy0, fx1, fy1 = _frag_rects(boxes, cand['ids'])
    w, h = cand['w'], cand['h']
    role, ids = cand['role'], cand['ids']
    top, bottom = _role_band(boxes, arts, roles, role)
    if y < top - EPS or y + h > bottom + EPS:
        return False
    xmin, xmax = _others_span(boxes, ids, arts)
    if x < xmin - EPS or x + w > xmax + EPS:
        return False            # место вылезло за габарит чужих — схема растёт
    ox0, oy0, ox1, oy1 = cand.get('orig', (fx0, fy0, fx1, fy1))
    if not (x >= ox1 + EPS or x + w <= ox0 - EPS):
        return False
    others = [e for e in boxes if e not in ids]
    if not any(roles.get(e) != role and boxes[e][0] < x + w
               and x < boxes[e][0] + boxes[e][2] for e in others):
        return False
    nb = {k: list(v) for k, v in boxes.items()}
    for i in ids:
        nb[i][0] += x - fx0
        nb[i][1] += y - fy0
    if not _frag_free(nb, ids, arts, space):
        return False
    if valid_geo(fds, nb, derive_geo(fds, nb, art_rects(arts, nb)),
                 art_rects(arts, nb), space, attached) is not None:
        return False
    if labels_ok is not None and not labels_ok(nb):
        return False
    return True



def find_event_places(diagram, items, fds, boxes, arts, roles, space=SPACE,
                      labels_ok=None, attached=None):
    """Шаг 9 (событийные подпроцессы): поиск места — кандидата переноса.

    Событийный подпроцесс — тоже изолированный фрагмент (от корня —
    `event_subprocess_roots`, обход и изолированность — `link_fragment`),
    но его не сдвигают влево: он корень своей ветки и держит свою колонку.
    Фрагмент переносится целиком — **по координатам, без анализа сетки** —
    в свободное место своей дорожки (роли), лежащее **в створе чужих
    элементов**: x-диапазон места пересекается с x-диапазоном элементов
    других дорожек и не выходит за габарит чужих по x (`_others_span`) —
    тогда схема не растёт ни по ширине, ни по высоте.

    Кандидаты — от краёв чужих боксов: x — правый край чужого бокса плюс
    space (и левый минус space и ширина фрагмента), y — край чужого бокса
    плюс-минус space и высота фрагмента, плюс верх полосы своей роли.
    **По вертикали первым идёт текущее положение фрагмента**: поместился
    сдвигом по X — переносится только по X (схема ровнее); другие y полосы
    роли — лишь если по X места не нашлось. Перебор — по y, внутри y — по
    x возрастанию; требования к кандидату — `_place_ok` (полоса роли;
    габарит чужих по x; x-диапазон вне своего прежнего; створ чужих
    элементов; зазор space до чужих боксов и габаритов артефактов;
    `valid_geo`; `labels_ok`).

    Место ищется по той геометрии, что передана: у событийного подпроцесса
    поиск идёт дважды — по раскладке до компакции (фрагмент выводится из
    своей колонки, `layout_structure`) и по скомпактированной (края чужих
    боксов и полосы переехали — место ищется заново, по тем же правилам).
    Места нет — фрагмента в планах нет, он остаётся как есть.

    Возвращает [{'frag', 'ids', 'w', 'h', 'role', 'orig', 'x', 'y'}] — по
    элементу на корень.
    """
    plans = []
    elems = [it['id'] for it in items]
    for root in event_subprocess_roots(diagram, elems):
        ids, isolated = link_fragment(diagram, root, elems)
        if not isolated:
            continue
        fx0, fy0, fx1, fy1 = _frag_rects(boxes, ids)
        w, h = fx1 - fx0, fy1 - fy0
        role = roles.get(root)
        top, bottom = _role_band(boxes, arts, roles, role)
        others = [e for e in boxes if e not in ids]
        xs, ys = set(), set()
        for e in others:
            b = boxes[e]
            xs.add((b[0] + b[2] + space, ('right', e)))   # справа от бокса
            xs.add((b[0] - space - w, ('left', e)))       # слева от него
            ys.add((b[1] + b[3] + space, ('below', e)))   # ниже
            ys.add((b[1] - space - h, ('above', e)))      # выше
        ys.add((top, ('band', None)))
        # створ чужих элементов, габарит чужих по x и вне своего прежнего
        # x-диапазона
        xmin, xmax = _others_span(boxes, ids, arts)
        xs = [(x, a) for x, a in sorted(xs)
              if (x >= fx1 + EPS or x + w <= fx0 - EPS)
              and x >= xmin - EPS and x + w <= xmax + EPS
              and any(roles.get(e) != role and boxes[e][0] < x + w
                      and x < boxes[e][0] + boxes[e][2] for e in others)]
        # по вертикали — сначала текущее положение фрагмента (только X)
        ys_rest = sorted((y, a) for y, a in ys
                         if y >= top - EPS and y + h <= bottom + EPS
                         and abs(y - fy0) > EPS)
        ys = [(fy0, None)] + ys_rest
        chosen = None
        for y, _ya in ys:
            for x, _xa in xs:
                cand = {'frag': root, 'ids': list(ids), 'w': w, 'h': h,
                        'role': role, 'x': x, 'y': y,
                        'orig': (fx0, fy0, fx1, fy1)}
                if _place_ok(cand, boxes, x, y, fds, arts, roles, space,
                             labels_ok, attached):
                    chosen = cand
                    break
            if chosen is not None:
                break
        if chosen is not None:
            plans.append(chosen)
    return plans


def apply_event_places(plans, boxes, fds, arts, roles, space=SPACE,
                       labels_ok=None, attached=None):
    """Шаг 9: перенос событийных фрагментов в найденное место (по планам).

    Место берётся из плана (`x`, `y` — по той геометрии, на которой план
    найден) и проверяется заново (`_place_ok`); не прошло — фрагмент
    остаётся на месте (вызывающий видит это по log).

    Возвращает (boxes, log); log — [{'kind': 'event', 'frag', 'ids', 'dx',
    'dy', 'to', 'boxes'}].
    """
    boxes = {k: list(v) for k, v in boxes.items()}
    log = []
    for cand in plans:
        x, y = cand['x'], cand['y']
        if not _place_ok(cand, boxes, x, y, fds, arts, roles, space,
                         labels_ok, attached):
            continue
        fx0, fy0, fx1, fy1 = _frag_rects(boxes, cand['ids'])
        nb = {k: list(v) for k, v in boxes.items()}
        for i in cand['ids']:              # перенос целиком
            nb[i][0] += x - fx0
            nb[i][1] += y - fy0
        boxes = nb
        log.append({'kind': 'event', 'frag': cand['frag'],
                    'ids': list(cand['ids']), 'dx': x - fx0, 'dy': y - fy0,
                    'to': (x, y), 'boxes': boxes})
    return boxes, log


# ============================================================================
# Конвейер раскладки: шаги 1–9 → геометрия финала
# ============================================================================

def content_bbox(geom):
    """Габарит содержимого раскладки (x0, y0, x1, y1): боксы, артефакты,
    подписи и линии (waypoints потоков и ассоциаций) — всё, что видно в
    рамке (обходная ветка идёт ниже боксов — рамка держит и её). Пустая
    раскладка (пустая структура) — габарит 0×0 в начале координат."""
    xs0, ys0, xs1, ys1 = 1e18, 1e18, -1e18, -1e18
    for b in geom['boxes'].values():
        xs0, ys0 = min(xs0, b[0]), min(ys0, b[1])
        xs1, ys1 = max(xs1, b[0] + b[2]), max(ys1, b[1] + b[3])
    for pls in geom['places'].values():
        for pl in pls:
            art = pl['art']
            xs0, ys0 = min(xs0, pl['x']), min(ys0, pl['y'])
            xs1 = max(xs1, pl['x'] + art['w'])
            ys1 = max(ys1, pl['y'] + art['h'])
    for lab in geom['labels']:
        r = lab['rect']
        xs0, ys0 = min(xs0, r[0]), min(ys0, r[1])
        xs1, ys1 = max(xs1, r[0] + r[2]), max(ys1, r[1] + r[3])
    for key in ('flows', 'msg_flows', 'assoc'):
        for f in geom.get(key, ()):
            for p in f['waypoints']:
                xs0, ys0 = min(xs0, p[0]), min(ys0, p[1])
                xs1, ys1 = max(xs1, p[0]), max(ys1, p[1])
    if xs1 < xs0:                        # содержимого нет — пустая структура
        return 0.0, 0.0, 0.0, 0.0
    return xs0, ys0, xs1, ys1


def subprocess_size(geom):
    """Размер подпроцесса — рекурсивно по раскладке его структуры.

    Габарит содержимого внутренней раскладки плюс рамка: поле
    SUBPROCESS_PAD слева, справа и снизу и полоса имени SUBPROCESS_HEADER
    сверху (имя подпроцесса рисуется внутри фигуры, у верхнего края).
    Пустая структура развёрнутого подпроцесса — габарит содержимого 0×0,
    размер — сама рамка (2·SUBPROCESS_PAD × SUBPROCESS_HEADER + SUBPROCESS_PAD
    = 40 × 53.2). Свёрнутый подпроцесс (isExpanded="false") сюда не попадает:
    его размер считает element_size как форму (см. is_collapsed).
    """
    x0, y0, x1, y1 = content_bbox(geom)
    w = (x1 - x0) + 2 * SUBPROCESS_PAD
    h = (y1 - y0) + SUBPROCESS_HEADER + SUBPROCESS_PAD
    return {'w': w, 'h': h,
            'shape': {'dx': 0.0, 'dy': 0.0, 'w': w, 'h': h},
            'label': None}


def layout_structure(diagram, sp_id=None):
    """Полная раскладка структуры (процесс или подпроцесс): шаги 1–8.

    Процесс раскладывается «как есть»; когда оценка размера (element_size)
    встречает подпроцесс, она рекурсивно вызывает эту же функцию для его
    структуры — стек вызовов растёт сам собой, и первыми раскладываются
    самые вложенные подпроцессы. Размер подпроцесса — габарит внутренней
    раскладки плюс рамка (subprocess_size); внутренности потом ставятся в
    бокс подпроцесса с тем же отступом (build_di_layer).

    Возвращает {'geom', 'items', 'parts'}:
      * geom  — финальная геометрия структуры в локальных координатах
        содержимого: {'boxes', 'flows', 'msg_flows', 'assoc', 'places',
        'labels'};
      * items — элементы структуры (шаг 3);
      * parts — {id подпроцесса: раскладка его структуры} (рекурсивно).
    """
    grid, items = build_network(diagram, sp_id)
    widths, heights = list(grid.widths), list(grid.heights)
    for item in placement_order(items):            # шаг 3: элементы в сеть
        widths, heights = place(grid, item, widths, heights)
    flows = route_sequence_flows(diagram, grid, items, widths, heights)  # 4
    state0 = build_state(grid, items, diagram, flows, widths, heights)
    state_c, _log5 = compress(state0)              # шаг 5: сжатие сетки
    state_f, _labs, _log7 = place_labels(state_c, diagram, grid, items)  # 7

    boxes0, _flows = derive_grid(state_f)          # шаг 8: чистые координаты
    boxes0 = {k: list(v) for k, v in boxes0.items()}
    fds = state_f['flow_defs']
    cols, rows = capture(state_f, items)
    places0 = geometry(state_f, diagram, grid, items)['places']
    arts = artifact_offsets(places0, boxes0)
    roles_of = {it['id']: it['role'] for it in items}
    attached_of = {it['id']: it['attached'] for it in items
                   if it.get('attached')}

    def labels_ok(nb):
        return _labels_placeable(diagram, items, fds, nb, places0, boxes0,
                                 lane_gap=LANE_GAP)

    def labels_ok_frag(nb):
        # шаг 9: линии сообщений и ассоциаций — не коллайдеры фрагмента
        return _labels_placeable(diagram, items, fds, nb, places0, boxes0,
                                 kinds=('element', 'flow'), lines=False,
                                 lane_gap=LANE_GAP)

    def lane_labels(nb):
        # содержимое дорожки — боксы, артефакты и подписи элементов: предел
        # подъёма полосы (_lane_limit) берёт подписи на этой геометрии
        res = _place_labels_at(diagram, items, fds, nb, places0, boxes0,
                               kinds=('element',))
        return res[0] if res is not None else None

    boxes_f, _log8 = compact(
        fds, boxes0, cols, rows, arts,
        roles=roles_of, lane_gap=LANE_GAP,
        labels_ok=labels_ok, attached=attached_of, lane_labels=lane_labels)
    boxes_f = align_gaps(boxes_f, cols, rows)   # тесные зазоры — до SPACE
    # шаг 9: финальный сдвиг изолированных фрагментов (ловящие ссылки)
    boxes_f, _log9 = shift_isolated_fragments(
        diagram, items, fds, boxes_f, arts, space=SPACE,
        labels_ok=labels_ok_frag, attached=attached_of)
    # шаг 9: событийные подпроцессы — сначала ищем место (кандидата) по
    # текущей геометрии; затем фрагменты выводятся из своих полос (в
    # найденное место) и компакция сжимает освободившуюся колонку; после
    # неё место ищется заново по скомпактированной геометрии (края чужих
    # боксов и полосы переехали — те же правила, другая геометрия)
    plans = find_event_places(
        diagram, items, fds, boxes_f, arts, roles_of, space=SPACE,
        labels_ok=labels_ok_frag, attached=attached_of)
    cols_f, rows_f = cols, rows
    if plans:
        moved = set(i for p in plans for i in p['ids'])
        cols_f = {k: [i for i in v if i not in moved]
                  for k, v in cols.items()}
        rows_f = {k: [i for i in v if i not in moved]
                  for k, v in rows.items()}
        cols_f = {k: v for k, v in cols_f.items() if v}
        rows_f = {k: v for k, v in rows_f.items() if v}
        boxes_tmp, log_pre = apply_event_places(
            plans, boxes_f, fds, arts, roles_of, space=SPACE,
            labels_ok=labels_ok_frag, attached=attached_of)
        if len(log_pre) == len(plans):     # фрагменты выведены — компакция
            got, _log8b = compact(
                fds, boxes_tmp, cols_f, rows_f, arts,
                roles=roles_of, lane_gap=LANE_GAP,
                labels_ok=labels_ok, attached=attached_of,
                lane_labels=lane_labels)
            got = align_gaps(got, cols_f, rows_f)
            plans = find_event_places(     # место — заново на скомпакти-
                diagram, items, fds, got, arts, roles_of, space=SPACE,
                labels_ok=labels_ok_frag, attached=attached_of)  # рованной
            got2, log9e = apply_event_places(
                plans, got, fds, arts, roles_of, space=SPACE,
                labels_ok=labels_ok_frag, attached=attached_of)
            boxes_f = got2 if len(log9e) == len(plans) else got
        else:                              # не вышло — ни компакции, ни переноса
            cols_f, rows_f = cols, rows
    # подписи шага 8 — с раздвижением: подпись не помещается — полоса
    # расширяется до подписи, полосы правее/ниже сдвигаются (как рост 7)
    geom = geometry_geo(diagram, items, fds, boxes_f, places0, boxes0,
                        cols=cols_f, rows=rows_f)
    parts = {it['id']: it['layout'] for it in items if it.get('layout')}
    return {'geom': geom, 'items': items, 'parts': parts}


def _rect_dict(rect, ox=0.0, oy=0.0):
    """Прямоугольник (x, y, w, h) → словарь DI-геометрии (со смещением)."""
    return {'x': rect[0] + ox, 'y': rect[1] + oy, 'w': rect[2], 'h': rect[3]}


def pool_name_extent(name):
    """Длина имени участника вдоль высоты пула (полоса шапки пула).

    Имя участника рисуется в шапке пула повёрнутым на четверть оборота:
    строки идут вдоль высоты пула, а поперёк шапки их помещается
    POOL_LABEL_LINES строк (шапка шириной POOL_HEADER вмещает
    POOL_HEADER / LINE_H строк). Имя набивается в это число строк жадно
    (слово не рвётся) при наименьшей ёмкости строки; длина — самая длинная
    строка по общей метрике текста (CHAR_W).
    """
    words = (name or '').split()
    if not words:
        return 0.0
    cap = max(len(word) for word in words)
    lines = wrap_words(words, cap)
    while len(lines) > POOL_LABEL_LINES:
        cap += 1
        lines = wrap_words(words, cap)
    return max(len(line) for line in lines) * CHAR_W


def pool_shapes(diagram, items, geom, process_id=None):
    """Пул (Participant) и дорожки процесса — рамка вокруг его раскладки.

    Пул и дорожки — отдельная тема (в шаги 1–8 не входит; TODO —
    полноценный шаг «пул и дорожки»). Рамка по финальной раскладке процесса
    (`process_id`; по умолчанию — первый процесс; у каждого процесса свои
    дорожки и свой участник):
      * дорожка роли — вертикальный диапазон её содержимого (`lane_bands`:
        боксы, артефакты, подписи элементов); граница соседних дорожек —
        середина зазора между диапазонами (зазор ≥ LANE_GAP обеспечен шагом
        8: `_lane_limit` и `lane_gap_ok` не пускают полосу в чужие дорожки
        вместе с подписями);
      * содержимое отстоит от линий пула и дорожек на POOL_PAD: рамка
        дорожек — габарит содержимого плюс POOL_PAD со всех сторон;
      * пул — рамка дорожек плюс шапка POOL_HEADER слева (полоса имени
        участника, как в исходных схемах); рамку пула получает участник
        этого процесса (pool_participant) — пулы других процессов и
        «чёрные ящики» — свои блоки схемы (scheme_blocks);
      * процесс без дорожек (в laneSet нет ни одной дорожки — пул без
        дорожек): дорожек в DI нет, но пул свою рамку получает — она вокруг
        содержимого с тем же полем POOL_PAD и шапкой POOL_HEADER (роль у
        всех элементов одна — 1, см. role_of);
      * пул не ниже своего имени: имя участника рисуется в шапке пула
        (POOL_LABEL_LINES строк вдоль высоты пула, pool_name_extent) — не
        помещается по высоте, пул растёт вниз (содержимое остаётся вверху:
        поле POOL_PAD со всех сторон, центрирования по вертикали нет).
    Возвращает {id участника: {...}, lane_id: {...}} — ключи совпадают с
    bpmnElement фигур DI-слоя (generate_di_layer_xml).
    """
    pid = diagram.process_id if process_id is None else process_id
    lanes = diagram.lanes_by_process.get(pid, [])
    pool = diagram.pool_participant(pid)
    if not lanes and pool is None:
        return {}
    roles = lane_bands(items, geom['boxes'], geom['places'], geom['labels'])
    xs0, ys0, xs1, ys1 = content_bbox(geom)
    n = len(lanes)
    bands = []
    for k in range(1, n + 1):
        if k in roles:
            bands.append(list(roles[k]))
        else:                     # пустая дорожка — нулевой высоты
            bands.append([bands[-1][1] if bands else ys0] * 2)
    bounds = [ys0 - POOL_PAD]
    for k in range(n - 1):
        bounds.append((bands[k][1] + bands[k + 1][0]) / 2.0)
    bounds.append(ys1 + POOL_PAD)
    if pool is not None:                      # пул не ниже своего имени
        need = pool_name_extent(diagram.participants[pool].get('name')) \
            + 2 * POOL_PAD
        bounds[-1] = max(bounds[-1], bounds[0] + need)
    lane_x = xs0 - POOL_PAD
    lane_w = (xs1 - xs0) + 2 * POOL_PAD
    out = {}
    if pool is not None:
        out[pool] = {'x': lane_x - POOL_HEADER, 'y': bounds[0],
                     'w': lane_w + POOL_HEADER,
                     'h': bounds[-1] - bounds[0]}
    for k, lane in enumerate(lanes):
        out[lane['id']] = {'x': lane_x, 'y': bounds[k],
                           'w': lane_w, 'h': bounds[k + 1] - bounds[k]}
    return out


def scheme_blocks(diagram):
    """Блоки схемы сверху вниз: процессы и чёрные ящики.

    Процессов на схеме может быть сколько угодно; каждый раскладывается
    своим независимым прогоном (layout_structure), в порядке XML. Пулы
    встают друг под другом в порядке появления в разметке — участники
    collaboration по порядку XML; процессы без участника — следом, в
    порядке XML. Зазор между блоками — константа POOL_GAP.

    «Чёрный ящик» — участник без processRef: пустая рамка **фиксированной
    высоты** (`BLACKBOX_H`) и ширины самого большого пула схемы (по
    площади), выровненная по нему (та же левая граница и та же ширина);
    высота чужого пула не наследуется — она зависит от его содержимого.

    Возвращает блоки:
      {'kind': 'process', 'process': pid, 'pool': participant_id | None,
       'layout': раскладка процесса, 'shapes': рамки пула и дорожек (в
       координатах схемы), 'ox', 'oy' — смещение раскладки процесса,
       'frame_local'/'frame' — рамка блока (пул или габарит содержимого)};
      {'kind': 'box', 'participant': participant_id, 'rect': {...}}.
    """
    layouts = {pid: layout_structure(diagram, pid)
               for pid in diagram.processes}
    order = []
    used = set()
    for part_id, part in diagram.participants.items():
        pref = part.get('processRef')
        if pref in layouts and pref not in used:
            used.add(pref)
            order.append({'kind': 'process', 'process': pref, 'pool': part_id})
        elif pref not in layouts:          # чёрный ящик (или чужой процесс)
            order.append({'kind': 'box', 'participant': part_id})
    for pid in diagram.processes:
        if pid not in used:
            order.append({'kind': 'process', 'process': pid, 'pool': None})
    single = len(order) == 1 and order[0]['kind'] == 'process'
    for b in order:
        if b['kind'] != 'process':
            continue
        lay = layouts[b['process']]
        b['layout'] = lay
        shapes = pool_shapes(diagram, lay['items'], lay['geom'], b['process'])
        b['shapes_local'] = shapes
        pool = shapes.get(b['pool']) if b['pool'] else None
        if pool is not None:
            frame = pool
        elif shapes:                       # дорожки без пула
            xs0 = min(r['x'] for r in shapes.values())
            ys0 = min(r['y'] for r in shapes.values())
            xs1 = max(r['x'] + r['w'] for r in shapes.values())
            ys1 = max(r['y'] + r['h'] for r in shapes.values())
            frame = {'x': xs0, 'y': ys0, 'w': xs1 - xs0, 'h': ys1 - ys0}
        else:                              # без пула и дорожек — контент
            x0, y0, x1, y1 = content_bbox(lay['geom'])
            frame = {'x': x0, 'y': y0, 'w': x1 - x0, 'h': y1 - y0}
        b['frame_local'] = frame
    pools = [b['frame_local'] for b in order
             if b['kind'] == 'process' and b['pool']
             and b['pool'] in b['shapes_local']]
    if not pools:                          # пулов нет — по габариту блока
        pools = [b['frame_local'] for b in order if b['kind'] == 'process']
    big = max(pools, key=lambda r: r['w'] * r['h']) if pools else None
    box_w = big['w'] if big else 0.0      # ширина — по самому большому пулу
    box_h = BLACKBOX_H                    # высота — фиксированная
    cursor = 0.0
    for b in order:
        if b['kind'] == 'process':
            fr = b['frame_local']
            if single:                     # одна структура — как есть
                b['ox'], b['oy'] = 0.0, 0.0
            else:                          # пулы — по левому краю схемы
                b['ox'] = -fr['x']
                b['oy'] = cursor - fr['y']
            b['frame'] = {'x': fr['x'] + b['ox'], 'y': fr['y'] + b['oy'],
                          'w': fr['w'], 'h': fr['h']}
            b['shapes'] = {sid: {'x': r['x'] + b['ox'],
                                 'y': r['y'] + b['oy'],
                                 'w': r['w'], 'h': r['h']}
                           for sid, r in b['shapes_local'].items()}
            cursor = b['frame']['y'] + fr['h'] + POOL_GAP
        else:                              # чёрный ящик — по левому краю
            b['rect'] = {'x': 0.0, 'y': cursor, 'w': box_w, 'h': box_h}
            cursor += box_h + POOL_GAP
    return order


def route_cross_message_flows(diagram, blocks):
    """Потоки сообщений между процессами и на пулы — шаг 6 в общей схеме.

    В раскладке одного процесса прокладываются только потоки, у которых оба
    конца — элементы этого процесса (`route_message_flows`). Потоки между
    элементами разных процессов и потоки на участника (пул) прокладываются
    здесь — по тем же правилам шага 6, в общей системе координат: боксы —
    элементы всех процессов, участник — его рамка (пул — конец линии, не
    препятствие). **Подписи процессов** (шаг 7 — они уже расставлены, раньше
    этих линий) — мягкий коллидер: не препятствие, а штраф за пересечение в
    обходе (`labels`); подпись своего конца линии (элемента-конца) штрафа не
    даёт — линия к элементу идёт мимо неё. **Линии полос схемы** — границы
    дорожек и пулов — свободные оси обхода (`grid_x`/`grid_y`: содержимое
    отстоит от них на `POOL_PAD`). Чёрный ящик (участник без процесса) —
    конец без створа: линия падает на его рамку со стороны элемента
    (`message_route`, drop → `_drop_route`: прямая вертикаль в створе
    элемента, а пересекает она чужие элементы — обход по сетке Ханана).
    Порядок — XML; уже проложенные линии (потоки сообщений, линии тока и
    ассоциации, в том числе внутри процессов) разводятся теми же правилами
    (avoid).

    Возвращает [{'id', 'waypoints', 'name', 'source', 'target'}] в порядке
    XML — только новые (не проложенные внутри процессов) потоки.
    """
    boxes = {}
    labs = []
    routed = []
    done = set()
    grid_x, grid_y = set(), set()
    for b in blocks:
        if b['kind'] != 'process':
            continue
        ox, oy = b['ox'], b['oy']
        for eid, box in b['layout']['geom']['boxes'].items():
            boxes[eid] = (box[0] + ox, box[1] + oy, box[2], box[3])
        for lab in b['layout']['geom']['labels']:
            r = lab['rect']
            labs.append((str(lab['id']),
                         (r[0] + ox, r[1] + oy, r[2], r[3])))
        for lid, r in nested_labels(b['layout']['items'],
                                    b['layout']['geom']['boxes']):
            labs.append((lid, (r[0] + ox, r[1] + oy, r[2], r[3])))
        for f in b['layout']['geom']['flows']:
            routed.append([(p[0] + ox, p[1] + oy) for p in f['waypoints']])
        for f in b['layout']['geom']['msg_flows']:
            done.add(f['id'])
            routed.append([(p[0] + ox, p[1] + oy) for p in f['waypoints']])
        for f in b['layout']['geom']['assoc']:
            routed.append([(p[0] + ox, p[1] + oy) for p in f['waypoints']])
        for r in b.get('shapes', {}).values():   # пул и дорожки — полосы
            grid_x.update((r['x'], r['x'] + r['w']))
            grid_y.update((r['y'], r['y'] + r['h']))
            routed.append([(r['x'], r['y']), (r['x'] + r['w'], r['y']),
                           (r['x'] + r['w'], r['y'] + r['h']),
                           (r['x'], r['y'] + r['h']), (r['x'], r['y'])])
    pools = {}
    for b in blocks:
        if b['kind'] == 'process':
            if b.get('pool') and b['pool'] in b.get('shapes', {}):
                r = b['shapes'][b['pool']]
                pools[b['pool']] = (r['x'], r['y'], r['w'], r['h'])
        else:
            r = b['rect']
            pools[b['participant']] = (r['x'], r['y'], r['w'], r['h'])
            grid_x.update((r['x'], r['x'] + r['w']))
            grid_y.update((r['y'], r['y'] + r['h']))
            routed.append([(r['x'], r['y']), (r['x'] + r['w'], r['y']),
                           (r['x'] + r['w'], r['y'] + r['h']),
                           (r['x'], r['y'] + r['h']), (r['x'], r['y'])])
    out = []
    black = {b['participant'] for b in blocks if b['kind'] == 'box'}
    for fid, mf in diagram.message_flows.items():
        if fid in done:
            continue
        src, tgt = mf['source'], mf['target']
        view = dict(boxes)
        if src in pools:
            view[src] = pools[src]
        if tgt in pools:
            view[tgt] = pools[tgt]
        if src not in view or tgt not in view:
            continue
        labels = [rect for lid, rect in labs if lid not in (src, tgt)]
        wps = message_route(src, tgt, view, avoid=routed, drop=black,
                            labels=labels, grid_x=grid_x, grid_y=grid_y)
        routed.append(wps)
        out.append({'id': fid, 'waypoints': wps,
                    'name': mf.get('name', ''),
                    'source': src, 'target': tgt})
    return out


def place_cross_message_labels(diagram, blocks, cross):
    """Подписи потоков сообщений, проложенных вне процессов (шаг 7).

    Кандидаты — по правилам шага 7 (`msg_candidates`: у маркера, середина
    последнего отрезка, середина коридоров); проверка — `_valid` на общей
    геометрии схемы: боксы всех процессов, все отрезки линий (включая
    межпроцессные потоки), артефакты, уже размещённые подписи (всех
    процессов и этих потоков). Сетки вне процесса нет — «в пределах сетки»
    не проверяется (как шаг 8). Возвращает [{'kind': 'message', 'id',
    'rect', 'place', ...}].
    """
    geo = {'boxes': {}, 'segs': [], 'arts': [], 'W': 0.0, 'H': 0.0}
    placed = {}
    for b in blocks:
        if b['kind'] != 'process':
            continue
        ox, oy = b['ox'], b['oy']
        geom = b['layout']['geom']
        for eid, box in geom['boxes'].items():
            geo['boxes'][eid] = (box[0] + ox, box[1] + oy, box[2], box[3])
        for f in geom['flows']:
            wps = [(p[0] + ox, p[1] + oy) for p in f['waypoints']]
            for p, q in zip(wps, wps[1:]):
                geo['segs'].append(('seq:' + f['id'], p, q))
        for f in geom['msg_flows']:
            wps = [(p[0] + ox, p[1] + oy) for p in f['waypoints']]
            for p, q in zip(wps, wps[1:]):
                geo['segs'].append(('msg:' + f['id'], p, q))
        for a in geom['assoc']:
            for p, q in zip(a['waypoints'], a['waypoints'][1:]):
                geo['segs'].append(('assoc:' + a['id'],
                                    (p[0] + ox, p[1] + oy),
                                    (q[0] + ox, q[1] + oy)))
        for pls in geom['places'].values():
            for pl in pls:
                art = pl['art']
                geo['arts'].append((pl['x'] + ox, pl['y'] + oy,
                                    art['w'], art['h']))
        for lab in geom['labels']:
            r = lab['rect']
            placed[lab['id']] = (r[0] + ox, r[1] + oy, r[2], r[3])
    for f in cross:
        wps = f['waypoints']
        for p, q in zip(wps, wps[1:]):
            geo['segs'].append(('msg:' + f['id'], p, q))
    out = []
    for f in cross:
        name = (f.get('name') or '').strip()
        if not name:
            continue
        w, h, lines = plate_size(name)
        lab = {'kind': 'message', 'id': f['id'], 'text': name, 'w': w,
               'h': h, 'lines': lines, 'waypoints': f['waypoints']}
        chosen = None
        for cname, rect in candidates(lab, geo):
            ok, _why = _valid(rect, geo, placed, bounded=False)
            if ok:
                chosen = (cname, rect)
                break
        if chosen is None:
            raise ValueError('labels: no place for %s %r' % (f['id'], name))
        placed[f['id']] = chosen[1]
        out.append({'kind': 'message', 'id': f['id'], 'text': name,
                    'w': w, 'h': h, 'lines': lines,
                    'rect': chosen[1], 'place': chosen[0]})
    return out


def _add_structure_di(layout, ox, oy, shapes, edges):
    """DI-записи одной структуры (со смещением ox, oy) и её подпроцессов.

    ox, oy — куда в координатах схемы встаёт левый верхний угол содержимого
    структуры. Фигуры — боксы элементов, подписи событий и шлюзов, рамки
    групп (до артефактов и подписей), артефакты (форма и подпись); рёбра —
    линии тока, потоки сообщений, ассоциации и их подписи. Вложенные
    подпроцессы — рекурсивно: содержимое их структуры ставится в бокс
    подпроцесса с отступом рамки (SUBPROCESS_PAD слева, SUBPROCESS_HEADER
    сверху).
    """
    geom = layout['geom']
    for eid, b in geom['boxes'].items():
        shapes[eid] = {'x': b[0] + ox, 'y': b[1] + oy, 'w': b[2], 'h': b[3]}
    for g in group_frames(layout['items'], geom['boxes']):
        shapes[g['id']] = {'x': g['x'] + ox, 'y': g['y'] + oy,
                           'w': g['w'], 'h': g['h']}
        if g.get('label'):
            lb = g['label']
            shapes[g['id']]['label'] = {'x': lb['x'] + ox,
                                        'y': lb['y'] + oy,
                                        'w': lb['w'], 'h': lb['h']}
    for lab in geom['labels']:
        if lab['kind'] == 'element':
            shapes[lab['id']]['label'] = _rect_dict(lab['rect'], ox, oy)
    for host, pls in geom['places'].items():
        for pl in pls:
            art = pl['art']
            sh = art['shape']
            shapes[art['id']] = {
                'x': pl['x'] + ox + sh['dx'], 'y': pl['y'] + oy + sh['dy'],
                'w': sh['w'], 'h': sh['h']}
            lb = art.get('label')
            if lb:
                shapes[art['id']]['label'] = {
                    'x': pl['x'] + ox + lb['dx'],
                    'y': pl['y'] + oy + lb['dy'],
                    'w': lb['w'], 'h': lb['h']}
    for f in geom['flows']:
        edges[f['id']] = {'waypoints': [(x + ox, y + oy)
                                        for x, y in f['waypoints']]}
    for f in geom['msg_flows']:
        edges[f['id']] = {'waypoints': [(x + ox, y + oy)
                                        for x, y in f['waypoints']]}
    for a in geom['assoc']:
        edges[a['id']] = {'waypoints': [(p[0] + ox, p[1] + oy)
                                        for p in a['waypoints']]}
    for lab in geom['labels']:
        if lab['kind'] in ('flow', 'message', 'assoc'):
            edges[lab['id']]['label'] = _rect_dict(lab['rect'], ox, oy)
    for eid, child in layout['parts'].items():
        b = geom['boxes'][eid]
        cx0, cy0, _cx1, _cy1 = content_bbox(child['geom'])
        _add_structure_di(child,
                          ox + b[0] + SUBPROCESS_PAD - cx0,
                          oy + b[1] + SUBPROCESS_HEADER - cy0,
                          shapes, edges)


def build_di_layer(diagram, blocks):
    """DI-словарь по блокам схемы: {'shapes': {...}, 'edges': {...}}.

    blocks — блоки схемы (`scheme_blocks`): процессы своими раскладками со
    смещениями (ox, oy), их пулы и дорожки — рамками, чёрные ящики —
    пустыми рамками. shapes — фигуры: элементы (боксы), подписи событий и
    шлюзов, рамки групп, артефакты (форма и подпись), пул и дорожки; edges —
    рёбра: линии тока, потоки сообщений (внутри процессов и межпроцессные —
    `route_cross_message_flows`), ассоциации и их подписи. Подпроцессы —
    рекурсивно: их содержимое встаёт в бокс подпроцесса (см.
    _add_structure_di).
    """
    shapes = {}
    edges = {}
    for b in blocks:
        if b['kind'] == 'process':
            _add_structure_di(b['layout'], b['ox'], b['oy'], shapes, edges)
            for sid, r in b['shapes'].items():
                shapes[sid] = {'x': r['x'], 'y': r['y'],
                               'w': r['w'], 'h': r['h']}
        else:                           # чёрный ящик — пустая рамка
            shapes[b['participant']] = dict(b['rect'])
    cross = route_cross_message_flows(diagram, blocks)
    for f in cross:
        edges[f['id']] = {'waypoints': list(f['waypoints'])}
    for lab in place_cross_message_labels(diagram, blocks, cross):
        edges[lab['id']]['label'] = _rect_dict(lab['rect'])
    return {'shapes': shapes, 'edges': edges}


# ============================================================================
# Автоматическая раскладка: XML → DI-словарь
# ============================================================================

class BpmnLayoutGenerator:
    """Автоматическая раскладка BPMN-схемы: шаги 1–8 (см. readme.md).

    generate_di_layer(xml_text) → DI-словарь {'shapes', 'edges'} для
    BpmnXmlManager.generate_di_layer_xml.
    """

    def generate_di_layer(self, xml_text):
        diagram = Diagram(xml_text=xml_text)
        blocks = scheme_blocks(diagram)
        return build_di_layer(diagram, blocks)


# ============================================================================
# Запись DI-слоя: переписать геометрию фигур и рёбер в XML
# ============================================================================

def _num(value):
    """Число для XML: до 2 знаков, без хвостовых нулей."""
    return ('%.2f' % value).rstrip('0').rstrip('.')


class BpmnXmlManager:
    """Чтение BPMN XML и запись в него пересчитанного DI-слоя."""

    def __init__(self):
        self.namespaces = dict(NS)
        self.input_xml = None
        self.root = None

    def set_input_xml(self, input_xml):
        self.input_xml = input_xml
        self.root = ElementTree.ElementTree(
            ElementTree.fromstring(input_xml)).getroot()

    def _set_bounds(self, element, rect):
        bounds = element.find('dc:Bounds', self.namespaces)
        if bounds is None:
            return
        bounds.attrib['x'] = _num(rect['x'])
        bounds.attrib['y'] = _num(rect['y'])
        bounds.attrib['width'] = _num(rect['w'])
        bounds.attrib['height'] = _num(rect['h'])

    def _set_label(self, owner, rect):
        """Подпись (BPMNLabel) фигуры или ребра: Bounds = плашка подписи."""
        label = owner.find('bpmndi:BPMNLabel', self.namespaces)
        if label is None:
            label = ElementTree.SubElement(
                owner, '{%s}BPMNLabel' % self.namespaces['bpmndi'])
        bounds = label.find('dc:Bounds', self.namespaces)
        if bounds is None:
            bounds = ElementTree.SubElement(
                label, '{%s}Bounds' % self.namespaces['dc'])
        bounds.set('x', _num(rect['x']))
        bounds.set('y', _num(rect['y']))
        bounds.set('width', _num(rect['w']))
        bounds.set('height', _num(rect['h']))

    def generate_di_layer_xml(self, di_layer):
        """Применить DI-словарь и вернуть XML (текст).

        di_layer = {'shapes': {id: {x, y, w, h, label?}}, 'edges': {id:
        {waypoints, label?}}}; ключи фигур — bpmnElement как в XML (элементы,
        артефакты, пул — Participant раскладываемого процесса, дорожки).
        Фигуры, которых нет в di_layer (пулы других процессов, второй
        процесс), остаются со старыми координатами.
        Для фигур обновляются dc:Bounds и (если задана) BPMNLabel; для
        рёбер — waypoints (перед BPMNLabel) и подпись.
        """
        for k, v in self.namespaces.items():
            ElementTree.register_namespace(k, v)
        ns = self.namespaces
        for shape in self.root.findall('.//bpmndi:BPMNShape', ns):
            ref = shape.attrib['bpmnElement']
            data = di_layer['shapes'].get(ref)
            if data is None:
                continue
            self._set_bounds(shape, data)
            if data.get('label') is not None:
                self._set_label(shape, data['label'])
        for edge in self.root.findall('.//bpmndi:BPMNEdge', ns):
            ref = edge.get('bpmnElement')
            data = di_layer['edges'].get(ref)
            if data is None:
                continue
            label = edge.find('bpmndi:BPMNLabel', ns)
            for wp in edge.findall('di:waypoint', ns):
                edge.remove(wp)
            pos = list(edge).index(label) if label is not None else len(edge)
            for i, point in enumerate(data['waypoints']):
                waypoint = ElementTree.Element('{%s}waypoint' % ns['di'])
                waypoint.set('x', _num(point[0]))
                waypoint.set('y', _num(point[1]))
                edge.insert(pos + i, waypoint)
            if data.get('label') is not None:
                self._set_label(edge, data['label'])
        return '<?xml version="1.0" encoding="UTF-8"?>\n' + \
            ElementTree.tostring(self.root, encoding='unicode',
                                 method='xml').strip()


# ============================================================================
# Окно: выбор файла → «Пересчитать di слой» → «Сохранить файл»
# ============================================================================

class BpmnDiEditorGui(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('BPMN Viewer')

        self.entry_file = None
        self.chk_var = None
        self.text_xml = None

        self.bg_color = '#2B2B2B'
        self.text_bg_color = '#1E1E1E'
        self.button_bg_color = '#3D59AB'
        self.button_fg_color = '#CCCCCC'
        self.scrollbar_color = '#333333'
        self.toolbar_bg_color = '#2B2B2B'
        self.border_color = '#444444'
        self.checkbox_bg_color = '#2B2B2B'
        self.checkbox_fg_color = '#BBBBBB'
        self.checkbox_ind_color = '#FFBBBB'

        self.configure(bg=self.bg_color)
        style = ttk.Style()
        style.theme_use('clam')
        style.map('TCheckbutton', background=[('', self.checkbox_bg_color)],
                  foreground=[('', self.checkbox_fg_color)],
                  indicatorcolor=[('', self.checkbox_ind_color)])
        style.map('TScrollbar', background=[('', self.scrollbar_color)],
                  troughcolor=[('', self.scrollbar_color)],
                  darkcolor=[('', self.scrollbar_color)],
                  lightcolor=[('', self.scrollbar_color)],
                  sliderrelief=[('', 'flat')])

        self.create_top_panel()
        self.create_text_area()

        self.processor = BpmnXmlManager()
        self.layout_generator = BpmnLayoutGenerator()
        self.highlighter = XMLHighlighter(self.text_xml)

    def create_top_panel(self):
        toolbar_frame = tk.Frame(self, bg=self.toolbar_bg_color)
        toolbar_frame.pack(fill=tk.X, side=tk.TOP, padx=10, pady=10)

        self.entry_file = tk.Entry(toolbar_frame, width=50,
                                   fg=self.button_fg_color,
                                   bg=self.text_bg_color,
                                   bd=2, relief=tk.SOLID,
                                   insertbackground=self.button_fg_color,
                                   highlightthickness=0,
                                   highlightbackground=self.border_color)
        self.entry_file.pack(side=tk.LEFT)
        self.entry_file.insert(tk.END, '/diagram.bpmn')

        btn_select_file = tk.Button(toolbar_frame, text="Выбрать файл",
                                    command=self.select_file,
                                    bg=self.button_bg_color,
                                    fg=self.button_fg_color,
                                    activebackground=self.button_bg_color,
                                    activeforeground=self.button_fg_color,
                                    bd=2, relief=tk.RIDGE,
                                    highlightthickness=0,
                                    highlightbackground=self.border_color)
        btn_select_file.pack(side=tk.LEFT, padx=5)

        btn_calculate_di = tk.Button(toolbar_frame,
                                     text="Пересчитать di слой",
                                     command=self.convert_xml,
                                     bg=self.button_bg_color,
                                     fg=self.button_fg_color,
                                     activebackground=self.button_bg_color,
                                     activeforeground=self.button_fg_color,
                                     bd=2, relief=tk.RIDGE,
                                     highlightthickness=0,
                                     highlightbackground=self.border_color)
        btn_calculate_di.pack(side=tk.LEFT, padx=5)

        btn_save_file = tk.Button(toolbar_frame, text="Сохранить файл",
                                  command=self.save_file,
                                  bg=self.button_bg_color,
                                  fg=self.button_fg_color,
                                  activebackground=self.button_bg_color,
                                  activeforeground=self.button_fg_color,
                                  bd=2, relief=tk.RIDGE,
                                  highlightthickness=0,
                                  highlightbackground=self.border_color)
        btn_save_file.pack(side=tk.LEFT, padx=5)


    def create_text_area(self):
        text_frame = tk.Frame(self, bg=self.bg_color)
        text_frame.pack(fill=tk.BOTH, expand=True)

        self.chk_var = tk.BooleanVar(value=False)
        check_button = ttk.Checkbutton(text_frame, text="Включить подсветку",
                                       variable=self.chk_var,
                                       command=self.toggle_highlight)
        check_button.pack(side=tk.BOTTOM, anchor=tk.E)

        scrollbar_y = ttk.Scrollbar(text_frame, orient=tk.VERTICAL)
        scrollbar_x = ttk.Scrollbar(text_frame, orient=tk.HORIZONTAL)
        self.text_xml = tk.Text(text_frame, height=20, width=80, wrap=tk.NONE,
                                yscrollcommand=scrollbar_y.set,
                                xscrollcommand=scrollbar_x.set,
                                fg=self.button_fg_color,
                                bg=self.text_bg_color,
                                insertbackground=self.button_fg_color,
                                font=("Consolas", 12))
        scrollbar_y.config(command=self.text_xml.yview)
        scrollbar_x.config(command=self.text_xml.xview)
        scrollbar_y.pack(side=tk.RIGHT, fill=tk.Y)
        scrollbar_x.pack(side=tk.BOTTOM, fill=tk.X)
        self.text_xml.pack(expand=True, fill=tk.BOTH)

    def toggle_highlight(self):
        self.highlighter.is_enabled = not self.highlighter.is_enabled
        if self.highlighter.is_enabled:
            self.chk_var.set(True)
            self.highlighter.highlight()
        else:
            self.chk_var.set(False)
            for tag_type in self.highlighter.tags.keys():
                self.text_xml.tag_remove(tag_type, "1.0", tk.END)

    def select_file(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("BPMN files", "*.bpmn")])
        if file_path:
            self.entry_file.delete(0, tk.END)
            self.entry_file.insert(tk.END, file_path)
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    self.text_xml.delete('1.0', tk.END)
                    self.text_xml.insert(tk.END, f.read())
                    self.highlighter.highlight()
            except Exception as e:
                print(f'Ошибка чтения файла {file_path}: {e}')

    def save_file(self):
        current_filename = self.entry_file.get().strip()
        base, ext = os.path.splitext(current_filename)
        new_filename = f'{base}-autolayout{ext}'
        try:
            with open(new_filename, 'w', encoding='utf-8') as f:
                f.write(self.text_xml.get("1.0", tk.END))
            print(f'Файл успешно сохранён: {new_filename}')
        except Exception as e:
            print(f'Ошибка записи файла: {e}')

    def on_focus_out(self, event):
        self.highlighter.highlight()

    def convert_xml(self):
        input_xml = self.text_xml.get('1.0', tk.END).strip()
        try:
            self.processor.set_input_xml(input_xml)
            di_layer = self.layout_generator.generate_di_layer(input_xml)
            di_layer_xml = self.processor.generate_di_layer_xml(di_layer)
            self.text_xml.delete('1.0', tk.END)
            self.text_xml.insert(tk.END, di_layer_xml)
        except ElementTree.ParseError:
            self.text_xml.insert(tk.END, 'XML is not valid')


class XMLHighlighter:
    def __init__(self, text_widget):
        self.text_widget = text_widget
        self.is_enabled = False
        self.tags = {
            "open_tag": {"pattern": r'<[\w:]+(?=[^>]*(>|/>))',
                         "color": "#FF6F00"},
            "close_tag": {"pattern": r'</[\w:]+>', "color": "#555555"},
            "special_char": {
                "pattern": r'[<>=/?":]|bpmn|xml|xmlns|bpmndi|dc|di',
                "color": "#555555"},
            "attr_name": {"pattern": r'\w+(?=\s*=)', "color": "#1DA1F2"},
            "attr_value": {"pattern": r'"[^"]+"', "color": "#7ddba3"}}
        self.setup_tags()

    def setup_tags(self):
        for tag_type, config in self.tags.items():
            self.text_widget.tag_configure(tag_type,
                                           foreground=config["color"])

    def convert_to_tkindex(self, position):
        widget = self.text_widget
        cursor_position = widget.index(f"1.0+{position}c")
        return cursor_position

    def highlight(self):
        if not self.is_enabled:
            return
        content = self.text_widget.get("1.0", tk.END)
        for tag_type, config in self.tags.items():
            matches = [(m.start(), m.end()) for m in
                       re.finditer(config['pattern'], content)]
            for start, end in matches:
                char_start = self.convert_to_tkindex(start)
                char_end = self.convert_to_tkindex(end)
                self.text_widget.tag_add(tag_type, char_start, char_end)


if __name__ == '__main__':
    app = BpmnDiEditorGui()
    app.mainloop()


