"""Шаг 4: маршруты стрелок — линии тока (sequence flow).

Правила — readme.md, «Шаг 4. Линии тока (sequence flow)», псевдокод —
pseudocode/step-04-arrow-routes.md. Координаты — в единицах сетки шага 3
(до масштабирования в кадр).

Геометрия перенесена из прототипа bpmn-di-generator.py один к одному
(calc_edges): тип стрелки — лестница из 7 типов по c/r источника и цели,
хендлы — середины сторон формы (габарит = форма, шаг 3), ломаные по типу,
подпись — от точки выхода. c и r — номера столбца (шаг, ветка) и строки
(роль, ветка) сетки шага 3; роль считается по правилам прототипа
(grid3.assign_roles: дорожка — сверху вниз по геометрии исходника +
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


# --- A14. Развод артефактов с линиями ----------------------------------------

def _seg_crosses_rect(p, q, rect, eps=1e-6):
    """Пересекает ли отрезок p–q внутренность прямоугольника (x, y, w, h)."""
    x, y, w, h = rect
    x0, y0, x1, y1 = x + eps, y + eps, x + w - eps, y + h - eps
    sx0, sx1 = min(p[0], q[0]), max(p[0], q[0])
    sy0, sy1 = min(p[1], q[1]), max(p[1], q[1])
    return sx0 < x1 and sx1 > x0 and sy0 < y1 and sy1 > y0


def _art_hits(rect, segs):
    return any(_seg_crosses_rect(p, q, rect) for p, q in segs)


def resolve_artifacts(grid, items, widths, heights, flows, slots=None):
    """A14: развод артефактов с линиями — линия пересекла, артефакт в сторону.

    Артефакт лежит в полосе кольца своей ячейки (`grid3.artifact_rects`).
    `slots` — {id элемента: (ci, ri)}: слоты после сжатия (шаг 5), если
    геометрия уже не совпадает с сеткой шага 3; по умолчанию — grid.slot.
    После расчёта линий для каждого артефакта:
      1) если ни один сегмент линии не пересекает его габарит — остаётся;
      2) иначе сдвигается вдоль своей полосы (горизонтальный — по x,
         вертикальный — по y) на минимальный сдвиг, освобождающий от всех
         линий; сдвиг не выходит за свободный отрезок полосы (вне
         конфликтных зон: `[R+gap, W−R−gap]` / `[R+gap, H−R−gap]`,
         `gap = max(L, G)`);
      3) если в своей полосе места нет — переносится в следующую полосу
         кольца по периметру (по часовой: правая → нижняя → левая → верхняя)
         и центрируется в её свободном отрезке;
      4) если свободного места нет нигде — остаётся на месте.

    `flows` — {flow_id: {'waypoints': [...]}} (маршруты sequence flow).
    Возвращает {id элемента: [{'art', 'x', 'y'}, ...]} в координатах сетки.
    """
    xs = grid3.offsets(widths)
    ys = grid3.offsets(heights)
    segs = []
    for fl in flows.values():
        wps = fl['waypoints']
        segs.extend(zip(wps, wps[1:]))
    gap = max(grid3.LINE_BAND, grid3.ARTIFACT_GAP)
    out = {}
    for it in items:
        if slots is not None:
            ci, ri = slots[it['id']]
        else:
            ci, ri = grid.slot(it['step'], it['branch'], it['role'])
        x0, y0 = xs[ci], ys[ri]
        W, H = xs[ci + 1] - x0, ys[ri + 1] - y0
        places = grid3.artifact_rects(it, x0, y0, W, H)
        if not places:
            continue
        ring = it.get('ring', grid3.ARTIFACT_RING)
        for pl in places:
            art = pl['art']
            w, h = art['w'], art['h']
            x, y = pl['x'], pl['y']
            if not _art_hits((x, y, w, h), segs):
                continue
            horiz = art['horizontal']
            # 1) сдвиг вдоль своей полосы
            if horiz:
                lo = x0 + ring + gap
                hi = x0 + W - ring - gap - w
                cur = x
            else:
                lo = y0 + ring + gap
                hi = y0 + H - ring - gap - h
                cur = y
            best = None
            if hi >= lo - 1e-9:
                cands = {lo, hi}
                for p, q in segs:
                    if horiz:
                        cands.add(min(p[0], q[0]) - w)
                        cands.add(max(p[0], q[0]))
                    else:
                        cands.add(min(p[1], q[1]) - h)
                        cands.add(max(p[1], q[1]))
                for c in sorted(cands, key=lambda t: abs(t - cur)):
                    if c < lo - 1e-9 or c > hi + 1e-9:
                        continue
                    rect = (c, y, w, h) if horiz else (x, c, w, h)
                    if not _art_hits(rect, segs):
                        best = c
                        break
            if best is not None:
                if horiz:
                    pl['x'] = best
                else:
                    pl['y'] = best
                continue
            # 2) другая полоса кольца — по часовой от текущей
            band = 'b' if horiz else 'r'
            order = ['r', 'b', 'l', 't']
            k = order.index(band)
            for nb in order[k + 1:] + order[:k]:
                if nb == 'b':
                    cand = (x0 + (W - w) / 2.0,
                            y0 + H - ring + (ring - h) / 2.0)
                elif nb == 't':
                    cand = (x0 + (W - w) / 2.0, y0 + (ring - h) / 2.0)
                elif nb == 'r':
                    cand = (x0 + W - ring + (ring - w) / 2.0,
                            y0 + (H - h) / 2.0)
                else:                       # 'l'
                    cand = (x0 + (ring - w) / 2.0, y0 + (H - h) / 2.0)
                if not _art_hits((cand[0], cand[1], w, h), segs):
                    pl['x'], pl['y'] = cand
                    break
        out[it['id']] = places
    return out
