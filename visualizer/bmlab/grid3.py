"""Шаг 3 (сеть, размеры, постановка) — функции прототипа + анимация постановки.

Алгоритм — прототип `bpmn-di-generator.py` (импорт через `bmlab.proto`);
здесь только то, чего у прототипа нет и что нужно кадрам: `placement_states`
(линейная интерполяция геометрии сетки между постановками элементов).
"""
from .proto import load_prototype

_P = load_prototype()

outgoing = _P.outgoing
incoming = _P.incoming
structure_elements = _P.structure_elements
link_pairs = _P.link_pairs
boundary_children = _P.boundary_children
assign_branches = _P.assign_branches
assign_steps = _P.assign_steps
element_size = _P.element_size
role_of = _P.role_of
assign_roles = _P.assign_roles
artifact_size = _P.artifact_size
element_artifacts = _P.element_artifacts
element_groups = _P.element_groups
Ring = _P.Ring
Grid = _P.Grid
required_cell = _P.required_cell
build_network = _P.build_network
placement_order = _P.placement_order
offsets = _P.offsets
place = _P.place
element_center = _P.element_center
artifact_rects = _P.artifact_rects
attach_box = _P.attach_box
item_boxes = _P.item_boxes


def placement_states(grid, items, interp=3):
    """Состояния анимации: сетка появляется, элементы ставятся по одному.

    Кадр — словарь {'widths', 'heights', 'placed', 'hold'}: размеры
    столбцов/строк, список размещённых элементов и признак «пауза» (кадр,
    пришедший на смену скачку). Переход геометрии между постановками
    разбит на interp шагов линейной интерполяции.
    """
    widths = list(grid.widths)
    heights = list(grid.heights)
    placed = []
    states = [{'widths': widths, 'heights': heights, 'placed': [],
               'hold': True}]
    for item in placement_order(items):
        old_w, old_h = widths, heights
        widths, heights = place(grid, item, widths, heights)
        placed = placed + [item]
        for k in range(1, interp + 1):
            t = k / float(interp)
            states.append({
                'widths': [a + (b - a) * t for a, b in zip(old_w, widths)],
                'heights': [a + (b - a) * t for a, b in zip(old_h, heights)],
                'placed': placed,
                'hold': k == interp,
            })
    return states
