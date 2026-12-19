"""Шаг 4: маршруты стрелок — линии тока (A), потоки сообщений (B).

Правила — readme.md, «Шаг 4. Маршруты стрелок» (реестры A и B), псевдокод —
pseudocode/step-04-arrow-routes.md. Координаты — в единицах сетки шага 3
(до масштабирования в кадр).

Линии тока (sequence flow) — A1–A10: перенос правил прототипа
bpmn-di-generator.py как есть (calc_edges): тип стрелки, хендлы, ломаная,
подпись. Сдвиги прототипа (A11) в нашей модели не выполняются: сетка шага 3
плотная (столбец — max требуемого размера ячейки, пустой коридор — g), а
порог прототипа 2·visual_indent = 25 меньше обязательных резервов модели
(кольцо R по сторонам, коридоры g) — сжимать нечего.

Потоки сообщений (message flow) — B1–B7: ортогональный путь по каналам
сетки (оси строк/столбцов); выход из источника «вниз» (цель ниже) или
«Г» вверх-влево; вход в цель зеркально; занятые слоты — препятствия.
Ассоциации (C) — после всей автораскладки, здесь не считаются.
"""
import heapq

from . import grid3

VISUAL_INDENT = 12.5             # v прототипа (поле ячейки); 2·v = 25
BAND = grid3.LINE_BAND           # L — полоса резерва линий (8)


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


# --- B. Потоки сообщений (message flow) — новые правила -----------------------

DIRS = {'r': (1, 0), 'l': (-1, 0), 'd': (0, 1), 'u': (0, -1)}


def _clean(points):
    """Убрать повторы и коллинеарные середины у ортогональной ломаной."""
    out = []
    for p in points:
        if out and abs(out[-1][0] - p[0]) < 1e-9 \
                and abs(out[-1][1] - p[1]) < 1e-9:
            continue
        while len(out) >= 2:
            a, b = out[-2], out[-1]
            if ((abs(a[0] - b[0]) < 1e-9 and abs(b[0] - p[0]) < 1e-9) or
                    (abs(a[1] - b[1]) < 1e-9 and abs(b[1] - p[1]) < 1e-9)):
                out.pop()
            else:
                break
        out.append(p)
    return out


def channel_path(blocked, start, goal, start_dir, col_cx, row_cy):
    """B5: путь по клеткам сетки — сначала минимум поворотов, затем длина.

    Узлы — клетки (ci, ri); рёбра — переход в соседнюю клетку по оси канала
    (центры строк/столбцов). Занятые клетки (слоты с элементами) — препятствия;
    цель проходима (вход в неё — финальный шаг). start_dir — направление
    выхода из источника ('d' — вниз, 'l' — влево). Возвращает список клеток
    [start, ..., goal] либо None.
    """
    n_c, n_r = len(col_cx), len(row_cy)

    def dist(a, b, nd):
        if nd in ('r', 'l'):
            return abs(col_cx[a[0]] - col_cx[b[0]])
        return abs(row_cy[a[1]] - row_cy[b[1]])

    start_state = (start[0], start[1], start_dir)
    best = {start_state: (0, 0.0)}
    prev = {}
    heap = [(0, 0.0, start_state)]
    goal_state = None
    while heap:
        turns, length, st = heapq.heappop(heap)
        if best.get(st) != (turns, length):
            continue
        ci, ri, d = st
        if (ci, ri) == goal:
            goal_state = st
            break
        for nd, (dx, dy) in DIRS.items():
            nci, nri = ci + dx, ri + dy
            if not (0 <= nci < n_c and 0 <= nri < n_r):
                continue
            if (nci, nri) in blocked and (nci, nri) != goal:
                continue
            nt = turns + (0 if nd == d else 1)
            nl = length + dist((ci, ri), (nci, nri), nd)
            nst = (nci, nri, nd)
            if nst not in best or (nt, nl) < best[nst]:
                best[nst] = (nt, nl)
                prev[nst] = st
                heapq.heappush(heap, (nt, nl, nst))
    if goal_state is None:
        return None
    path = []
    st = goal_state
    while st is not None:
        path.append((st[0], st[1]))
        st = prev.get(st)
    path.reverse()
    return path


def _message_waypoints(src, tgt, grid, widths, heights, path, exit_dir,
                       xs, ys, col_cx, row_cy):
    """B3–B5: ломаная message flow: выход → центры клеток канала → вход."""
    sx, sy, sw, sh = element_box(src, grid, widths, heights)
    scx, scy = sx + sw / 2.0, sy + sh / 2.0
    tx, ty, tw, th = element_box(tgt, grid, widths, heights)
    tcx, tcy = tx + tw / 2.0, ty + th / 2.0

    if len(path) == 1:
        # стартовая клетка канала — она же цель (цель вплотную: клетка под
        # или слева от источника): выходим и входим через общую границу
        if exit_dir == 'd':
            x_out_s = scx + sw / 2.0 - BAND / 2.0
            x_out_t = tcx + tw / 2.0 - BAND / 2.0
            yb = ys[path[0][1]]                # верх цели = низ источника
            pts = [(x_out_s, scy + sh / 2.0), (x_out_s, yb)]
            if abs(x_out_t - x_out_s) > 1e-9:
                pts.append((x_out_t, yb))
            pts.append((x_out_t, tcy - th / 2.0))
            return pts
        y_band_s = scy - sh / 2.0 - BAND / 2.0
        y_band_t = tcy - th / 2.0 - BAND / 2.0
        xb = xs[path[0][0] + 1]                # право цели = лево источника
        pts = [(scx, scy - sh / 2.0), (scx, y_band_s), (xb, y_band_s)]
        if abs(y_band_t - y_band_s) > 1e-9:
            pts.append((xb, y_band_t))
        pts.append((tcx, y_band_t))
        pts.append((tcx, tcy - th / 2.0))
        return pts

    pts = []
    if exit_dir == 'd':
        # B3 «вниз»: из низа резерва по вертикальной конфликтной полосе
        x_out = scx + sw / 2.0 - BAND / 2.0
        pts.append((x_out, scy + sh / 2.0))
        pts.append((x_out, row_cy[path[0][1]]))
    else:
        # B3 «Г» вверх-влево: верх → ось верхней полосы → влево до края ячейки
        y_band = scy - sh / 2.0 - BAND / 2.0
        pts.append((scx, scy - sh / 2.0))
        pts.append((scx, y_band))
        pts.append((xs[path[0][0] + 1], y_band))   # правый край стартовой клетки

    # до центра стартовой клетки канала
    c0 = (col_cx[path[0][0]], row_cy[path[0][1]])
    px, py = pts[-1]
    if abs(px - c0[0]) > 1e-9 and abs(py - c0[1]) > 1e-9:
        pts.append((c0[0], py))
    pts.append(c0)
    # центры клеток пути (кроме первой и цели)
    for cell in path[1:-1]:
        pts.append((col_cx[cell[0]], row_cy[cell[1]]))

    # B4: вход в цель — зеркально выходу; направление — последний шаг пути
    if len(path) >= 2:
        pcell, gcell = path[-2], path[-1]
        dci, dri = gcell[0] - pcell[0], gcell[1] - pcell[1]
        came = 'r' if dci > 0 else 'l' if dci < 0 else 'd' if dri > 0 else 'u'
        px, py = col_cx[pcell[0]], row_cy[pcell[1]]
    else:                                    # стартовая клетка = цель
        came = exit_dir
        px, py = pts[-1]
    if came in ('d', 'u'):
        x_out = tcx + tw / 2.0 - BAND / 2.0
        pts.append((x_out, py))
        pts.append((x_out, tcy - th / 2.0 if came == 'd'
                    else tcy + th / 2.0))
    else:                                    # сбоку: по верхней полосе
        y_band = tcy - th / 2.0 - BAND / 2.0
        pts.append((px, y_band))
        pts.append((tcx, y_band))
        pts.append((tcx, tcy - th / 2.0))
    return pts


def route_message_flows(diagram, grid, items, widths, heights):
    """B1–B7: waypoints и подпись каждого messageFlow (порядок XML)."""
    by_id = {}
    for it in items:
        e = dict(it)
        e['c'], e['r'] = grid_coords(grid, it)
        by_id[e['id']] = e
    xs = grid3.offsets(widths)
    ys = grid3.offsets(heights)
    col_cx = [xs[i] + widths[i] / 2.0 for i in range(len(widths))]
    row_cy = [ys[i] + heights[i] / 2.0 for i in range(len(heights))]
    blocked = set()
    for it in items:
        blocked.add(grid.slot(it['step'], it['branch'], it['role']))

    out = {}
    for mid, mf in diagram.message_flows.items():
        src = by_id.get(mf['source'])
        tgt = by_id.get(mf['target'])
        if src is None or tgt is None:
            continue
        ci_s, ri_s = grid.slot(src['step'], src['branch'], src['role'])
        ci_t, ri_t = grid.slot(tgt['step'], tgt['branch'], tgt['role'])
        # B3: выход из источника — по положению цели (сравнение r, как A3)
        exit_dir = 'd' if src['r'] < tgt['r'] else 'l'
        if exit_dir == 'd' and ri_s + 1 >= len(row_cy):
            exit_dir = 'l'
        if exit_dir == 'l' and ci_s == 0:
            exit_dir = 'd'
        start = ((ci_s, ri_s + 1) if exit_dir == 'd' else (ci_s - 1, ri_s))
        if not (0 <= start[0] < len(col_cx) and 0 <= start[1] < len(row_cy)):
            continue
        if start in blocked:
            continue                            # канал занят — крайний случай
        path = channel_path(blocked, start, (ci_t, ri_t), exit_dir,
                            col_cx, row_cy)
        if path is None:
            continue                            # пути нет — крайний случай
        wps = _clean(_message_waypoints(src, tgt, grid, widths, heights,
                                        path, exit_dir, xs, ys,
                                        col_cx, row_cy))
        label = (wps[0][0] + VISUAL_INDENT / 2.0,
                 wps[0][1] + VISUAL_INDENT / 2.0)
        out[mid] = {'id': mid, 'kind': 'message', 'waypoints': wps,
                    'label': label, 'name': mf.get('name', ''),
                    'type': 'msg'}
    return out
