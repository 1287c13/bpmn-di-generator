"""Шаг 8: полосные сжатия — новый шаг (не прототип).

После шага 7 раскладка сжимается полосами: внутри алгоритма сетки всех
уровней игнорируются — работаем только с чистыми координатами (боксы
элементов, ломаные линий тока); сетка нужна лишь как идентификатор для
«захвата» полос (`state['pos']`: столбец и строка элемента).

Полоса — все элементы одного столбца (вертикальная) или одной строки
(горизонтальная) сетки. Полоса движется целиком — элементы на одну и ту же
величину, поэтому выравнивание и геометрия внутри колонок/строк не меняются.

Проходы (как шаг 5):
  * горизонтальный: столбцы по очереди слева направо, сдвиг влево;
  * вертикальный: строки по очереди сверху вниз, сдвиг вверх;
  * проход повторяется до стабилизации; внешний цикл — пока пара проходов
    (горизонтальный + вертикальный) даёт сдвиги.

Предел сдвига полосы:
  * по элементам — минимальный зазор между элементом полосы и соседним
    статичным элементом (перекрытие проекций на другую ось) минус
    минимальное расстояние схемы по этой оси (`min_gap` — минимальный зазор
    между соседними элементами входной раскладки: X = 20, Y = 36);
  * по границе 0 — крайняя полоса встаёт в 0 (внешнее поле убирается);
  * по геометрии — после сдвига (типы и ломаные стрелок — по новым
    координатам, лестница A6) боксы не пересекаются, отрезки только осевые
    и не пересекают внутренность боксов; максимальный корректный сдвиг
    ищется делением пополам.

После сжатия артефакты едут со своими элементами, линии сообщений и
ассоциации проводятся заново (msg6), подписи размещаются заново теми же
кандидатами и проверками шага 7 (labels7) — без роста ячеек (сетки уже нет).
"""
from . import compress5, grid3, labels7, msg6
from .arrows4 import VISUAL_INDENT

EPS = 1e-6
MAX_ROUNDS = 25                 # предохранитель внешнего цикла


# --- 8a. Чистые координаты: лестница типов и ломаные по координатам -----------

def flow_type(fd, boxes):
    """A6 по чистым координатам: right/down/up — по центрам боксов.

    Та же лестница, что шаг 5 (compress5.flow_type), но c/r-номера сетки
    заменены сравнением координат.
    """
    bs, bt = boxes[fd['src']], boxes[fd['tgt']]
    cx_s, cx_t = bs[0] + bs[2] / 2.0, bt[0] + bt[2] / 2.0
    cy_s, cy_t = bs[1] + bs[3] / 2.0, bt[1] + bt[3] / 2.0
    right = cx_s < cx_t
    down = cy_s < cy_t
    up = cy_s > cy_t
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


def waypoints(fd, t, boxes):
    """Ломаная типа t по боксам (формулы A8–A9); нулевые отрезки убираются.

    bb в примере не встречается; в чистой геометрии y_bb — низ нижнего из
    концов плюс запас резерва ячейки (LINE_BAND + ARTIFACT_RING = 18).
    """
    src, tgt = boxes[fd['src']], boxes[fd['tgt']]
    first = compress5._handle(src, t[0])
    last = compress5._handle(tgt, t[1])
    if t in ('bl', 'tl'):
        wps = [first, (first[0], last[1]), last]
    elif t in ('rb', 'rt'):
        wps = [first, (last[0], first[1]), last]
    elif t == 'bb':
        yb = max(src[1] + src[3], tgt[1] + tgt[3]) \
            + grid3.LINE_BAND + grid3.ARTIFACT_RING
        wps = [first, (first[0], yb), (last[0], yb), last]
    else:
        wps = [first, last]
    out = [wps[0]]
    for p in wps[1:]:
        if abs(p[0] - out[-1][0]) < EPS and abs(p[1] - out[-1][1]) < EPS:
            continue
        out.append(p)
    return out


def derive(fds, boxes):
    """Линии тока по чистым координатам: [{id, kind, waypoints, name, type}].

    fds — flow_defs состояния шага 5 (порядок XML; входы лестницы gw_*/first_*).
    """
    out = []
    for fd in fds:
        t = flow_type(fd, boxes)
        out.append({'id': fd['id'], 'kind': 'sequence',
                    'waypoints': waypoints(fd, t, boxes),
                    'name': fd.get('name', ''), 'type': t})
    return out


def valid(boxes, flows):
    """Геометрия корректна (как шаг 5): отрезки только осевые и ненулевые,
    боксы попарно не пересекаются, ни один отрезок не пересекает
    внутренность бокса. Возвращает None или причину первого нарушения.
    """
    for fl in flows:
        wps = fl['waypoints']
        if len(wps) < 2:
            return 'degenerate ' + fl['id']
        for p, q in zip(wps, wps[1:]):
            if compress5._seg_orient(p, q) in (None, 'd'):
                return 'segment ' + fl['id']
    ids = list(boxes)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if compress5._rects_overlap(boxes[ids[i]], boxes[ids[j]]):
                return 'boxes %s %s' % (ids[i], ids[j])
    for fl in flows:
        wps = fl['waypoints']
        for p, q in zip(wps, wps[1:]):
            for bid, box in boxes.items():
                if compress5._seg_hits_rect(p, q, box):
                    return 'segment %s x %s' % (fl['id'], bid)
    return None


def min_gap(boxes, axis):
    """Минимальный зазор между соседними элементами по оси (0 — X, 1 — Y).

    Соседние — элементы с перекрытием проекций на другую ось; зазор —
    расстояние между обращёнными сторонами. Это «минимальное расстояние»
    схемы: сдвиг полосы не делает зазор меньше него.
    """
    best = None
    ids = list(boxes)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = boxes[ids[i]], boxes[ids[j]]
            if axis == 0:       # X: перекрытие по Y
                if a[1] + EPS < b[1] + b[3] and b[1] + EPS < a[1] + a[3]:
                    g = max(a[0], b[0]) - min(a[0] + a[2], b[0] + b[2])
                    if g > EPS:
                        best = g if best is None else min(best, g)
            else:               # Y: перекрытие по X
                if a[0] + EPS < b[0] + b[2] and b[0] + EPS < a[0] + a[2]:
                    g = max(a[1], b[1]) - min(a[1] + a[3], b[1] + b[3])
                    if g > EPS:
                        best = g if best is None else min(best, g)
    return best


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


# --- 8b. Предел сдвига полосы и проверка --------------------------------------

def shift_limit(boxes, ids, axis, md):
    """Предел сдвига полосы влево ('h') / вверх ('v') по элементам.

    Минимальный зазор между элементом полосы и соседним статичным элементом
    (перекрытие проекций на другую ось) минус минимальное расстояние схемы
    md; плюс расстояние до границы 0 (крайняя полоса встаёт в 0). Если
    предел ≤ 0 — полоса не двигается.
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
                        lim = min(lim, bm[0] - (bs[0] + bs[2]) - md)
            else:
                if bm[0] + EPS < bs[0] + bs[2] and bs[0] + EPS < bm[0] + bm[2]:
                    if bs[1] + bs[3] <= bm[1] + EPS:
                        lim = min(lim, bm[1] - (bs[1] + bs[3]) - md)
    return max(lim, 0.0)


def _shift(boxes, ids, axis, delta):
    """Новые боксы: полоса сдвинута на delta по оси (< 0 — влево/вверх)."""
    out = {k: list(v) for k, v in boxes.items()}
    for i in ids:
        out[i][axis] += delta
    return out


def _max_valid(fds, boxes, ids, axis, lim):
    """Максимальный сдвиг |delta| ≤ lim (влево/вверх), при котором valid.

    Сначала проверяется сам предел; если он ломает геометрию — деление
    пополам. Возвращает (delta, причина отказа у границы | None).
    """
    nb = _shift(boxes, ids, axis, -lim)
    if valid(nb, derive(fds, nb)) is None:
        return lim, None
    lo, hi = 0.0, lim
    for _ in range(60):
        mid = (lo + hi) / 2.0
        nb = _shift(boxes, ids, axis, -mid)
        if valid(nb, derive(fds, nb)) is None:
            lo = mid
        else:
            hi = mid
    nb = _shift(boxes, ids, axis, -(lo + 1e-4))
    return lo, valid(nb, derive(fds, nb))


# --- 8c. Проходы и внешний цикл -----------------------------------------------

def compact(fds, boxes, cols, rows, md_x, md_y, max_rounds=MAX_ROUNDS):
    """Полосное сжатие раскладки.

    Горизонтальный проход: столбцы по очереди слева направо, полоса
    сдвигается влево; повторять до стабилизации. Вертикальный: строки
    сверху вниз, полоса сдвигается вверх; до стабилизации. Внешний цикл —
    пока пара проходов даёт сдвиги.

    boxes — {id: [x, y, w, h]} (чистые координаты входной раскладки);
    cols, rows — полосы (bands8.capture); md_x, md_y — минимальные
    расстояния схемы (bands8.min_gap по входной раскладке).

    Возвращает (boxes, log): log — [{'axis' ('h'|'v'), 'band', 'ids',
    'delta', 'why', 'boxes'}] — 'boxes' после сдвига (для анимации).
    """
    boxes = {k: list(v) for k, v in boxes.items()}
    log = []
    rnd = 0
    while rnd < max_rounds:
        rnd += 1
        n0 = len(log)
        while True:                            # горизонталь: слева направо
            moved = 0
            for k in sorted(cols):
                ids = cols[k]
                lim = shift_limit(boxes, ids, 0, md_x)
                if lim <= EPS:
                    continue
                d, why = _max_valid(fds, boxes, ids, 0, lim)
                if d <= EPS:
                    continue
                boxes = _shift(boxes, ids, 0, -d)
                moved += 1
                log.append({'axis': 'h', 'band': k, 'ids': list(ids),
                            'delta': d, 'why': why, 'boxes': boxes})
            if not moved:
                break
        while True:                            # вертикаль: сверху вниз
            moved = 0
            for k in sorted(rows):
                ids = rows[k]
                lim = shift_limit(boxes, ids, 1, md_y)
                if lim <= EPS:
                    continue
                d, why = _max_valid(fds, boxes, ids, 1, lim)
                if d <= EPS:
                    continue
                boxes = _shift(boxes, ids, 1, -d)
                moved += 1
                log.append({'axis': 'v', 'band': k, 'ids': list(ids),
                            'delta': d, 'why': why, 'boxes': boxes})
            if not moved:
                break
        if len(log) == n0:
            break
    return boxes, log


# --- 8d. После сжатия: артефакты, линии, подписи ------------------------------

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
    что labels7.geometry, но без сетки."""
    segs = []
    for f in flows:
        for p, q in zip(f['waypoints'], f['waypoints'][1:]):
            segs.append(('seq:' + f['id'], p, q))
    for f in msg_flows:
        for p, q in zip(f['waypoints'], f['waypoints'][1:]):
            segs.append(('msg:' + f['id'], p, q))
    for a in assoc:
        segs.append(('assoc:' + a['id'], a['p0'], a['p1']))
    arts = [(pl['x'], pl['y'], pl['art']['w'], pl['art']['h'])
            for pls in places.values() for pl in pls]
    W = max([b[0] + b[2] for b in boxes.values()]
            + [a[0] + a[2] for a in arts])
    H = max([b[1] + b[3] for b in boxes.values()]
            + [a[1] + a[3] for a in arts])
    return {'boxes': boxes, 'flows': flows, 'msg_flows': msg_flows,
            'assoc': assoc, 'places': places, 'segs': segs, 'arts': arts,
            'W': W, 'H': H}


def place_labels(diagram, items, geo):
    """Подписи на чистой геометрии: те же сбор и кандидаты шага 7 (labels7),
    без роста ячеек — сетки уже нет; берётся первый валидный кандидат.

    Возвращает [{kind, id, text, w, h, lines, rect, place}] — как labels7.
    """
    placed = {}
    out = []
    for lab in labels7.collect_labels(diagram, items, geo):
        chosen = None
        for name, rect in labels7.candidates(lab, geo):
            ok, _why = labels7._valid(rect, geo, placed)
            if ok:
                chosen = (name, rect)
                break
        if chosen is None:
            raise ValueError('labels: no place for %s %r'
                             % (lab['id'], lab['text']))
        placed[lab['id']] = chosen[1]
        out.append({'kind': lab['kind'], 'id': lab['id'],
                    'text': lab['text'], 'w': lab['w'], 'h': lab['h'],
                    'lines': lab['lines'], 'rect': chosen[1],
                    'place': chosen[0]})
    return out


def geometry(diagram, items, fds, boxes, places0, boxes0):
    """Полная геометрия раскладки по чистым координатам (для рендера):
    линии тока, артефакты (едут со своим элементом), потоки сообщений и
    ассоциации (msg6), подписи (заново, как шаг 7).
    """
    bt = {k: tuple(v) for k, v in boxes.items()}
    flows = derive(fds, boxes)
    places = move_artifacts(places0, boxes0, boxes)
    msg = msg6.route_message_flows(diagram, bt)
    assoc = msg6.association_lines(diagram, bt, places)
    geo = label_geo(bt, flows, msg, assoc, places)
    labels = place_labels(diagram, items, geo)
    return {'boxes': bt, 'flows': flows, 'msg_flows': msg,
            'assoc': assoc, 'places': places, 'labels': labels}
