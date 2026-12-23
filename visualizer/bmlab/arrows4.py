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


def _art_rects_hit(rect, rects):
    """Габарит наезжает хоть на один из уже поставленных прямоугольников."""
    for r in rects:
        if (rect[0] < r[0] + r[2] and r[0] < rect[0] + rect[2]
                and rect[1] < r[1] + r[3] and r[1] < rect[1] + rect[3]):
            return True
    return False


def resolve_artifacts(grid, items, widths, heights, flows, slots=None):
    """A14: развод артефактов с линиями — линия пересекла, артефакт в сторону.

    Артефакт лежит в нижней полосе кольца **своего элемента**: кольцо
    артефактов — это собственная (минимальная) ячейка элемента
    (`grid3.required_cell`), центрированная на нём; фактическая ячейка сетки
    может быть больше (общие столбец и строка) — лишнее поле остаётся пустым.
    `slots` — {id элемента: (ci, ri)}: слоты после сжатия (шаг 5), если
    геометрия уже не совпадает с сеткой шага 3; по умолчанию — grid.slot.
    После расчёта линий для каждого артефакта:
      1) если ни один сегмент линии не пересекает его габарит и он не
         наезжает на уже поставленный артефакт этого элемента — остаётся;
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
    segs = []
    for fl in flows.values():
        wps = fl['waypoints']
        segs.extend(zip(wps, wps[1:]))
    gap = max(grid3.LINE_BAND, grid3.ARTIFACT_GAP)
    out = {}
    for it in items:
        arts = list(it.get('artifacts', ()))
        if not arts:
            continue
        if slots is not None:
            ci, ri = slots[it['id']]
        else:
            ci, ri = grid.slot(it['step'], it['branch'], it['role'])
        cx, cy = grid3.element_center(widths, heights, ci, ri)
        rw, rh = grid3.required_cell(it)
        x0, y0, W, H = cx - rw / 2.0, cy - rh / 2.0, rw, rh
        ring = it.get('ring', grid3.ARTIFACT_RING)
        places = grid3.artifact_rects(it, x0, y0, W, H)
        taken = []
        todo = []
        for pl in places:
            art = pl['art']
            rect = (pl['x'], pl['y'], art['w'], art['h'])
            if _art_hits(rect, segs):
                todo.append(pl)
            else:
                taken.append(rect)
        for pl in todo:
            art = pl['art']
            w, h = art['w'], art['h']
            x, y = pl['x'], pl['y']
            # 1) сдвиг вдоль своей (нижней) полосы кольца
            lo, hi = x0 + ring + gap, x0 + W - ring - gap - w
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
                    if not _art_hits(rect, segs) \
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
                if ring < across + 2 * grid3.ARTIFACT_GAP - 1e-9:
                    continue
                if nb == 't':
                    cand = (x0 + (W - w) / 2.0, y0 + (ring - h) / 2.0)
                elif nb == 'r':
                    cand = (x0 + W - ring + (ring - w) / 2.0,
                            y0 + (H - h) / 2.0)
                else:                       # 'l'
                    cand = (x0 + (ring - w) / 2.0, y0 + (H - h) / 2.0)
                rect = (cand[0], cand[1], w, h)
                if not _art_hits(rect, segs) \
                        and not _art_rects_hit(rect, taken):
                    pl['x'], pl['y'] = cand
                    break
            taken.append((pl['x'], pl['y'], w, h))
        out[it['id']] = places
    return out
