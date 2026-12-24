"""Шаг 1: GIF «обход в ширину — ветки и шаги» на examples/1.

Разметка берётся из исходного алгоритма прототипа:
  * ветка (branch) — обход со стеком (LIFO): первая исходящая продолжает
    ветку, остальные откладываются и разбираются с конца;
  * шаг (step = col) — волна обхода в ширину: шаг = 1 + максимум по входам,
    слияние ждёт все входы.
Кадры без шапки и подписей. Финальный кадр сохраняется отдельным PNG.
"""
import os
import sys
import tempfile
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bmlab import proto
from bmlab.gifs import prepare_frames, save_gif
from bmlab.model import NS
from bmlab.palette import color_of
from bmlab.webshots import Shooter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))   # visualizer
REPO_ROOT = os.path.dirname(SCRIPT_DIR)                   # корень репозитория
WEB = os.path.join(SCRIPT_DIR, 'web')
EX2 = os.path.join(REPO_ROOT, 'examples', '2', '2.bpmn')
IMAGES = os.path.join(REPO_ROOT, 'docs', 'images', 'example-2')

# промежуточные кадры и состояния — вне репозитория (системный temp)
WORK = os.environ.get('BPMN_VIZ_WORK') or os.path.join(
    tempfile.gettempdir(), 'bpmn-layout-viz')
STATES = os.path.join(WORK, 'states')
SHOTS = os.path.join(WORK, 'shots')

STEP_COLOR = '#20262E'
GIF_WIDTH = 1100

GIF_NAME = 'step-01-bfs-branches.gif'
PNG_NAME = 'step-01-bfs-branches.png'


class Node(dict):
    """dict-обёртка: логирует присвоение 'col' (порядок назначения шагов)."""

    def __init__(self, data, on_set):
        super().__init__(data)
        self._on_set = on_set

    def __setitem__(self, key, value):
        if key == 'col':
            self._on_set(key, value)
        super().__setitem__(key, value)


def strip_names(xml_text):
    """Убрать все подписи-имена (name=...) из BPMN-XML: схема без текста."""
    for prefix, uri in NS.items():
        ET.register_namespace(prefix, uri)
    root = ET.fromstring(xml_text)
    for el in root.iter():
        el.attrib.pop('name', None)
        if el.tag.split('}')[-1] == 'textAnnotation':
            for child in el:
                child.text = None          # текст сноски — тоже подпись
    return ET.tostring(root, encoding='unicode')


def attach_col_log(run, structs):
    """Подменяет узлы структур обёртками, пишущими журнал присвоения col."""
    events = []

    def on_set(idx, eid, key, value):
        events.append((idx, eid, value))

    for idx, st in enumerate(structs):
        for k in list(st.keys()):
            node = st[k]
            if not isinstance(node, dict) or isinstance(node, Node):
                continue
            st[k] = Node(
                node, lambda key, value, i=idx, e=k: on_set(i, e, key, value))
    return events


def structure_offsets(structs):
    """Смещение палитры на структуру: ветки подпроцессов — другие цвета."""
    offsets = []
    total = 0
    for st in structs:
        offsets.append(total)
        branches = [v['branch'] for v in st.values()
                    if isinstance(v, dict) and v.get('branch') is not None]
        total += max(branches) if branches else 0
    return offsets


def collect_events(run):
    """События шага: (шаг, ветка, цвет) в порядке присвоения шагов."""
    run.pass_branches()          # ветки: обход со стеком (LIFO)
    structs = list(run.structures())   # процесс + найденные подпроцессы
    col_log = attach_col_log(run, structs)
    run.pass_columns()           # шаги: волна обхода в ширину (col)

    offsets = structure_offsets(structs)
    events = []
    for idx, eid, step in col_log:
        branch = structs[idx][eid]['branch']
        events.append({
            'id': eid,
            'branch': branch,
            'step': step,
            'struct': idx,
            'color': offsets[idx] + branch - 1,
        })
    return events


def _markup(events):
    badges, colors = {}, {}
    for ev in events:
        nid = ev['id']
        fill, stroke = color_of(ev['color'])
        badges[nid] = [
            {'text': str(ev['branch']), 'color': stroke},
            {'text': str(ev['step']), 'color': STEP_COLOR},
        ]
        colors[nid] = {'fill': fill, 'stroke': stroke}
    return badges, colors


def build_states(run, events, hide_labels=None, xml=None):
    """Кадр — один логический шаг одной структуры.

    Сначала все шаги процесса (1…N), затем подпроцессов: их обход не связан
    с обходом процесса и нумеруется самостоятельно (1…M).
    """
    hide_labels = hide_labels or []
    xml = xml or run.source_xml
    states = [{'xml': xml, 'hide_labels': hide_labels}]
    shown = []
    for struct in sorted({ev['struct'] for ev in events}):
        struct_events = [ev for ev in events if ev['struct'] == struct]
        for step in sorted({ev['step'] for ev in struct_events}):
            shown.extend(ev for ev in struct_events if ev['step'] == step)
            badges, colors = _markup(shown)
            states.append({
                'xml': xml,
                'badges': badges,
                'colors': colors,
                'hide_labels': hide_labels,
            })
    return states


def main(probe=False):
    os.makedirs(IMAGES, exist_ok=True)
    os.makedirs(SHOTS, exist_ok=True)
    run = proto.StepRun(EX2)
    events = collect_events(run)
    # имена событий лишние — скрываем подписи стартовых/конечных событий
    event_tags = {'startEvent', 'endEvent', 'intermediateCatchEvent',
                  'intermediateThrowEvent', 'boundaryEvent'}
    hide_labels = [nid for nid, n in run.pdiagram.nodes.items()
                   if n['tag'] in event_tags]
    states = build_states(run, events, hide_labels,
                          strip_names(run.source_xml))
    print('events:', len(events), 'frames:', len(states))

    shooter = Shooter(WEB, STATES, width=1500, height=950, dpr=2)
    shots = []
    try:
        todo = [len(states) - 1] if probe else range(len(states))
        for i in todo:
            out = os.path.join(SHOTS, 'step1-%02d.png' % i)
            shooter.shoot_state(states[i], out)
            shots.append(out)
            print('frame %d/%d' % (i + 1, len(states)))
    finally:
        shooter.close()

    if probe:
        print('probe:', shots)
        return

    frames = prepare_frames(shots, width=GIF_WIDTH)
    durations = [1500] + [500] * (len(frames) - 2) + [12000]
    gif = save_gif(frames, os.path.join(IMAGES, GIF_NAME), durations)
    png = os.path.join(IMAGES, PNG_NAME)
    frames[-1].save(png)
    print('gif:', gif)
    print('png:', png)


if __name__ == '__main__':
    main(probe='--probe' in sys.argv)
