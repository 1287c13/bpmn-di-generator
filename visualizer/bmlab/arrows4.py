"""Шаг 4: маршруты стрелок — линии тока (sequence flow).

Правила — readme.md, «Шаг 4. Линии тока (sequence flow)», псевдокод —
pseudocode/step-04-arrow-routes.md. Координаты — в единицах сетки шага 3
(до масштабирования в кадр).

Геометрия перенесена из прототипа bpmn-di-generator.py один к одному
(calc_edges): тип стрелки — лестница из 7 типов по c/r источника и цели,
хендлы — середины сторон габарита, ломаные по типу, подпись — от точки
выхода. c и r — номера столбца (шаг, ветка) и строки (роль, ветка) сетки
шага 3; роль считается по правилам прототипа (grid3.assign_roles: laneSet +
переназначение дорожек событиям и шлюзам).

Сдвиги прототипа (optimize_layout) в нашей модели не выполняются: сетка
шага 3 плотная (столбец — max требуемого размера ячейки, пустой коридор —
g), а порог прототипа 2·visual_indent = 25 меньше обязательных резервов
модели (кольцо R по сторонам, коридоры g) — сжимать нечего.

Потоки сообщений и ассоциации на этом шаге не считаются и не рисуются.
"""
from . import grid3

VISUAL_INDENT = 12.5             # v прототипа (поле ячейки); 2·v = 25


# --- A. Линии тока (sequence flow) — правила прототипа как есть ---------------

def handle(box, side):
    """A7: хендл — середина стороны габарита (x, y, w, h)."""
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
    cx, cy = grid3.element_center(widths, heights, ci, ri)
    return (cx - it['w'] / 2.0, cy - it['h'] / 2.0, it['w'], it['h'])


def grid_coords(grid, it):
    """A2: c, r — номера столбца и строки сетки (1-based), как в прототипе."""
    return (grid.col_index[(it['step'], it['branch'])] + 1,
            grid.row_index[(it['role'], it['branch'])] + 1)


def first_outgoing(diagram, node_id):
    """A5: первая исходящая связь узла (порядок XML)."""
    outs = diagram.nodes[node_id]['outgoing']
    return outs[0] if outs else None


def arrow_type(diagram, src, tgt, flow_id):
    """A6: тип стрелки — лестница условий прототипа (первое сработавшее).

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
    """A1–A10: waypoints и подпись каждой sequenceFlow структуры процесса.

    Перебор — в порядке XML (diagram.flows хранит связи в порядке документа);
    связи, конец которых не в структуре (внутренние связи подпроцессов),
    пропускаются. Возвращает {flow_id: {'id', 'kind', 'waypoints', 'label',
    'name', 'type'}}; порядок ключей — порядок XML.
    """
    ext = []
    for it in items:
        e = dict(it)
        e['c'], e['r'] = grid_coords(grid, it)
        ext.append(e)
    by_id = {e['id']: e for e in ext}
    ys = grid3.offsets(heights)
    out = {}
    for fid, f in diagram.flows.items():
        src = by_id.get(f['source'])
        tgt = by_id.get(f['target'])
        if src is None or tgt is None:
            continue
        a_type = arrow_type(diagram, src, tgt, fid)
        first = handle(element_box(src, grid, widths, heights), a_type[0])
        last = handle(element_box(tgt, grid, widths, heights), a_type[1])
        if a_type in ('bl', 'tl'):
            wps = [first, (first[0], last[1]), last]
        elif a_type in ('rb', 'rt'):
            wps = [first, (last[0], first[1]), last]
        elif a_type == 'bb':
            lower_row = max(src['r'], tgt['r'])
            y_bb = ys[lower_row]           # нижняя граница строки lower_row
            wps = [first, (first[0], y_bb), (last[0], y_bb), last]
        else:                              # rl, tt
            wps = [first, last]
        label = (first[0] + VISUAL_INDENT / 2.0,
                 first[1] + VISUAL_INDENT / 2.0)
        out[fid] = {'id': fid, 'kind': 'sequence', 'waypoints': wps,
                    'label': label, 'name': f.get('name', ''), 'type': a_type}
    return out
