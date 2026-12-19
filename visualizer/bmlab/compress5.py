"""Шаг 5: сжатие раскладки — новый алгоритм (не прототип).

После расчёта линий (шаг 4) схема сжимается двумя проходами: горизонтальным
и вертикальным. Горизонтальный проход: строки таблицы сверху вниз, в строке
ячейки второго уровня слева направо; если в ячейке есть элемент — он
сдвигается на одну колонку левее, если это возможно, и так до первой
неудачи; по итогам анализа сдвигаем элемент на последний удавшийся сдвиг.
Вертикальный проход — то же самое по столбцам (сверху вниз).

Сдвиг возможен, если после него (с пересчётом размеров столбцов/строк сетки
по новому составу) схема остаётся корректной:

  * боксы элементов не пересекаются;
  * ни один отрезок ломаной не пересекает внутренность бокса элемента;
  * стрелки, связанные со сдвигаемым элементом, меняются только в точке
    крепления к нему: пространственная ориентация отрезков ломаной
    сохраняется; если последний отрезок стал нулевым — он убирается.

Геометрия стрелок восстанавливается из замороженного на шаге 4 типа
(`rl`/`bl`/`tl`/`rb`/`rt`/`bb`/`tt`): формула ломаной — та же, что в
`arrows4.route_sequence_flows` (хендлы сторон бокса), поэтому при сдвиге
элемента едет только его точка крепления.

Порядок: горизонтальный проход повторяется до стабилизации (до=после),
затем вертикальный — до стабилизации; затем снова горизонтальный и
вертикальный; остановка — когда очередная пара (вертикаль + горизонталь)
не дала ни одного сдвига.
"""
from . import grid3
from .arrows4 import VISUAL_INDENT

EPS = 1e-6
MIN_SIZE = grid3.CORRIDOR_MIN         # g — пустой коридор


# --- геометрия: боксы, хендлы, ломаные по типу ------------------------------

def _handle(box, side):
    """Хендл — середина стороны бокса (как arrows4.handle)."""
    x, y, w, h = box
    if side == 'r':
        return (x + w, y + h / 2.0)
    if side == 'l':
        return (x, y + h / 2.0)
    if side == 'b':
        return (x + w / 2.0, y + h)
    return (x + w / 2.0, y)          # 't'


def flow_type(fd, pos):
    """Тип стрелки — лестница A6 по текущим c/r (как шаг 4, по прототипу).

    Тип не заморожен: при сдвиге взаимное положение концов меняется, и
    стрелка берёт каноническую форму для нового положения (пример:
    `?10 → Task_9` после подъёма Task_9 в одну строку со шлюзом — уже
    `rl`, а не `bl`: `bl` уводил бы вертикаль вверх внутрь бокса шлюза).
    """
    cs, rs = pos[fd['src']]
    ct, rt = pos[fd['tgt']]
    right = cs < ct
    down = rs < rt
    up = rs > rt
    if right and down and fd['gw_src'] and fd['id'] != fd['first_src']:
        return 'bl'
    if right and down:
        return 'rt'
    if right and up and fd['gw_tgt'] and fd['id'] != fd['first_tgt']:
        return 'rb'
    if right and up:
        return 'tl'
    if fd['gw_src'] and fd['gw_tgt'] and fd['id'] != fd['first_src']:
        return 'bb'
    if not right:
        return 'tt'
    return 'rl'


def _waypoints(fd, t, boxes, ys, pos):
    """Ломаная стрелки типа t (формулы A8-A9); t — из flow_type.

    Нулевые отрезки (совпавшие соседние точки) убираются: если последний
    отрезок стал равен нулю — он просто исчезает.
    """
    src, tgt = boxes[fd['src']], boxes[fd['tgt']]
    first = _handle(src, t[0])
    last = _handle(tgt, t[1])
    if t in ('bl', 'tl'):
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


def _seg_orient(p, q):
    """Ориентация отрезка: 'h', 'v', None (точка) или 'd' (диагональ)."""
    if abs(p[1] - q[1]) < EPS:
        return None if abs(p[0] - q[0]) < EPS else 'h'
    if abs(p[0] - q[0]) < EPS:
        return 'v'
    return 'd'


def _rects_overlap(a, b, eps=EPS):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return (ax + eps < bx + bw and bx + eps < ax + aw and
            ay + eps < by + bh and by + eps < ay + ah)


def _seg_hits_rect(p, q, rect, eps=EPS):
    """Отрезок пересекает внутренность прямоугольника (x, y, w, h).

    Отрезки только осевые, поэтому bbox-тест точен; конец на границе
    (точка крепления на стороне бокса) внутренность не задевает.
    """
    x, y, w, h = rect
    x0, y0, x1, y1 = x + eps, y + eps, x + w - eps, y + h - eps
    sx0, sx1 = min(p[0], q[0]), max(p[0], q[0])
    sy0, sy1 = min(p[1], q[1]), max(p[1], q[1])
    return sx0 < x1 and sx1 > x0 and sy0 < y1 and sy1 > y0



# --- состояние раскладки ----------------------------------------------------

def derive(state):
    """Боксы элементов и ломаные стрелок по текущей сетке (чистая функция).

    Тип каждой стрелки — лестница A6 по текущим c/r (flow_type); на
    исходной раскладке он совпадает с типом шага 4.
    """
    xs = grid3.offsets(state['widths'])
    ys = grid3.offsets(state['heights'])
    boxes = {}
    for it in state['items']:
        ci, ri = state['pos'][it['id']]
        cx = (xs[ci] + xs[ci + 1]) / 2.0
        cy = (ys[ri] + ys[ri + 1]) / 2.0
        boxes[it['id']] = (cx - it['w'] / 2.0, cy - it['h'] / 2.0,
                           it['w'], it['h'])
    flows = []
    for fd in state['flow_defs']:
        t = flow_type(fd, state['pos'])
        wps = _waypoints(fd, t, boxes, ys, state['pos'])
        flows.append({
            'id': fd['id'], 'kind': 'sequence', 'waypoints': wps,
            'label': (wps[0][0] + VISUAL_INDENT / 2.0,
                      wps[0][1] + VISUAL_INDENT / 2.0),
            'name': fd['name'], 'type': t,
        })
    return boxes, flows


def valid(state, boxes, flows):
    """Схема корректна: отрезки только осевые (без диагоналей), боксы
    элементов не пересекаются, ни один отрезок не пересекает внутренность
    бокса элемента."""
    for fl in flows:
        wps = fl['waypoints']
        for p, q in zip(wps, wps[1:]):
            o = _seg_orient(p, q)
            if o in (None, 'd'):
                return False            # нулевой/диагональный отрезок
    ids = list(boxes)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if _rects_overlap(boxes[ids[i]], boxes[ids[j]]):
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

    В flow_defs — входы лестницы A6: шлюз ли конец (`gw_*`) и его первая
    исходящая связь (`first_*`, «верхняя ветка»).
    """
    pos = {}
    for it in items:
        pos[it['id']] = grid.slot(it['step'], it['branch'], it['role'])
    req = {}
    for it in items:
        req[it['id']] = grid3.required_cell(it)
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
        })
    return {
        'items': items, 'req': req, 'flow_defs': flow_defs,
        'widths': list(widths), 'heights': list(heights), 'pos': pos,
        'role_top': role_top,
    }


# --- пробный сдвиг на один шаг ----------------------------------------------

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
    nxt = dict(state)
    nxt['pos'] = pos
    if axis == 'h':
        nxt['widths'] = _recalc(state['widths'], pos, state['req'], 'h',
                                changed)
    else:
        nxt['heights'] = _recalc(state['heights'], pos, state['req'], 'v',
                                 changed)
    boxes, flows = derive(nxt)
    if not valid(nxt, boxes, flows):
        return None
    return nxt


def _elem_at(state, ci, ri):
    for iid, cell in state['pos'].items():
        if cell == (ci, ri):
            return iid
    return None


# --- проходы ----------------------------------------------------------------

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


def collapse(state):
    """Убрать пустые столбцы и строки: после стабилизации в них уже ничего
    не попадёт — сетка сжимается вплотную к содержимому."""
    used_c = sorted({c for c, r in state['pos'].values()})
    used_r = sorted({r for c, r in state['pos'].values()})
    cmap = {c: i for i, c in enumerate(used_c)}
    rmap = {r: i for i, r in enumerate(used_r)}
    out = dict(state)
    out['widths'] = [state['widths'][c] for c in used_c]
    out['heights'] = [state['heights'][r] for r in used_r]
    out['pos'] = {eid: (cmap[c], rmap[r])
                  for eid, (c, r) in state['pos'].items()}
    return out


def compress(state, log=None, collapse_empties=True):
    """Сжатие: H-проходы до стабилизации, V-проходы до стабилизации, ... —
    пока очередная пара (V + H) не даст ни одного сдвига; затем пустые
    столбцы и строки убираются (`collapse`)."""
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
    if collapse_empties:
        state = collapse(state)
    return state, log
