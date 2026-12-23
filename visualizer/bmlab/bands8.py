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
    минимальное расстояние схемы по этой оси (`min_gap` с rings: резерв
    пары — кольцо по X, полоса линий плюс кольцо по Y; для examples/1
    X = 20, Y = 36) минус константа SPACE = 32 — пространство, остающееся
    между элементами;
  * по границе 0 — крайняя полоса встаёт в 0 (внешнее поле убирается);
  * по геометрии — после сдвига (типы и ломаные стрелок — по новым
    координатам, лестница A6) корректность `valid`: боксы не пересекаются;
    отрезки только осевые и не короче EPS_SEG; линия не пересекает и не
    подходит ближе SPACE к чужому (не своему концу) боксу и к габариту
    артефакта (форма + подпись — тоже объект анализа); чужой бокс — то же
    к габариту артефакта. Максимальный корректный сдвиг — делением пополам.

После сжатия артефакты едут со своими элементами, линии сообщений и
ассоциации проводятся заново (msg6), подписи размещаются заново теми же
кандидатами и проверками шага 7 (labels7) — без роста ячеек (сетки уже нет):
каждая плашка подписи проверяется на пересечение с линиями, боксами,
артефактами и другими плашками; подписи артефактов входят в их габариты.
"""
from . import compress5, grid3, labels7, msg6
from .arrows4 import VISUAL_INDENT

EPS = 1e-6
EPS_SEG = 1e-3                  # отрезок короче — нулевой (вырожденный)
SPACE = 32.0                    # минимальное расстояние между объектами
                                # (элементы, линии, артефакты) после сжатия —
                                # ширина коридора: зазор после сдвига md + SPACE,
                                # клиренс линий до чужих боксов и артефактов
MAX_ROUNDS = 25                 # предохранитель внешнего цикла


# --- 8a. Чистые координаты: лестница типов и ломаные по координатам -----------

def flow_type(fd, boxes):
    """Тип стрелки — заморожен с шага 4 (то же правило, что compress5.flow_type).

    Сжатие полос геометрию стрелки не меняет; единственное допустимое
    изменение — удаление вертикального звена, когда концы легли на одну
    горизонталь (центры боксов совпали по y) — стрелка становится прямой
    (`rl` вправо, `tt` иначе).
    """
    t = fd['type']
    bs, bt = boxes[fd['src']], boxes[fd['tgt']]
    cy_s = bs[1] + bs[3] / 2.0
    cy_t = bt[1] + bt[3] / 2.0
    if t in ('bl', 'tl', 'rb', 'rt') and abs(cy_s - cy_t) < EPS:
        return 'rl' if (bs[0] + bs[2] / 2.0) < (bt[0] + bt[2] / 2.0) else 'tt'
    return t


def waypoints(fd, t, boxes):
    """Ломаная типа t по боксам (формулы A8–A9); нулевые отрезки убираются.

    bb в примере не встречается; в чистой геометрии обводная ветка идёт
    под всеми, кого обходит, — с запасом max(LINE_BAND + ARTIFACT_RING,
    SPACE) от самого нижнего (резерв ячейки, но не меньше клиренса шага 8:
    линия не ближе SPACE к чужому боксу).
    """
    src, tgt = boxes[fd['src']], boxes[fd['tgt']]
    first = compress5._handle(src, t[0])
    last = compress5._handle(tgt, t[1])
    if t in ('bl', 'tl'):
        wps = [first, (first[0], last[1]), last]
    elif t in ('rb', 'rt'):
        wps = [first, (last[0], first[1]), last]
    elif t == 'bb':
        # обводная ветка: горизонталь — под всеми, кого обходит (боксы,
        # пересекающие её по x и стоящие выше общего низа концов)
        gw_bottom = max(src[1] + src[3], tgt[1] + tgt[3])
        x0, x1 = sorted((first[0], last[0]))
        bot = gw_bottom
        for other in boxes.values():
            if other is src or other is tgt:
                continue
            if other[0] < x1 and other[0] + other[2] > x0 \
                    and other[1] < gw_bottom:
                bot = max(bot, other[1] + other[3])
        yb = bot + max(grid3.LINE_BAND + grid3.ARTIFACT_RING, SPACE)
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


def valid(fds, boxes, flows, arts=(), space=SPACE):
    """Геометрия корректна (как шаг 5, плюс минимальные расстояния).

    * отрезки ломаных только осевые и не короче EPS_SEG;
    * боксы элементов попарно не пересекаются;
    * ни один отрезок не пересекает внутренность бокса — и подходит к
      чужому (не своему концу) боксу не ближе space;
    * габариты артефактов (форма + подпись) — тоже объекты: отрезок не
      пересекает и не подходит ближе space, чужой бокс — тоже.
    arts — [(host_id, (x, y, w, h)), ...]; возвращает None или причину.
    """
    own = {fd['id']: (fd['src'], fd['tgt']) for fd in fds}
    for fl in flows:
        wps = fl['waypoints']
        if len(wps) < 2:
            return 'degenerate ' + fl['id']
        for p, q in zip(wps, wps[1:]):
            if compress5._seg_orient(p, q) in (None, 'd') \
                    or abs(p[0] - q[0]) + abs(p[1] - q[1]) < EPS_SEG:
                return 'segment ' + fl['id']
    ids = list(boxes)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if compress5._rects_overlap(boxes[ids[i]], boxes[ids[j]]):
                return 'boxes %s %s' % (ids[i], ids[j])
    for fl in flows:
        src, tgt = own.get(fl['id'], (None, None))
        wps = fl['waypoints']
        for p, q in zip(wps, wps[1:]):
            for bid, box in boxes.items():
                if compress5._seg_hits_rect(p, q, box):
                    return 'segment %s x %s' % (fl['id'], bid)
                if bid != src and bid != tgt \
                        and rect_seg_dist(box, p, q) < space - EPS:
                    return 'clearance %s x %s' % (fl['id'], bid)
            for host, rect in arts:
                if compress5._seg_hits_rect(p, q, rect) \
                        or rect_seg_dist(rect, p, q) < space - EPS:
                    return 'artifact %s x %s' % (fl['id'], host)
    for bid, box in boxes.items():
        for host, rect in arts:
            if host == bid:
                continue
            if compress5._rects_overlap(box, rect) \
                    or rect_dist(box, rect) < space - EPS:
                return 'artifact-box %s x %s' % (host, bid)
    return None


def min_gap(boxes, axis, rings=None):
    """Минимальное расстояние схемы по оси (0 — X, 1 — Y).

    Соседние элементы — пары с перекрытием проекций на другую ось. С
    `rings` ({id: толщина кольца резерва}, шаг 3) — расстояние, которое
    модель резервирует соседним элементам: сумма ИХ СОБСТВЕННЫХ резервов по
    оси (`required_cell`): по X — кольцо с каждой стороны (`ring(a) +
    ring(b)`), по Y — полоса резерва линий плюс кольцо
    (`2·LINE_BAND + ring(a) + ring(b)`). Без `rings` — фактический
    минимальный зазор входной раскладки между обращёнными сторонами (для
    сверки).

    Фактический зазор как «минимальное расстояние схемы» не годится: строка
    и столбец сетки общие для всех элементов полосы, и кольцо артефакта
    одного элемента растягивает всю полосу — зазор между двумя ветками
    подпроцесса оказывается раздут этим кольцом (md_y = 133.2 при резерве
    пары 36), после чего правило «зазор ≥ md + SPACE» запрещает нижней ветке
    подняться, хотя между ветками пусто. Резерв — свойство самой пары
    сближаемых элементов, а не соседей по общей полосе сетки.
    """
    best = None
    ids = list(boxes)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = boxes[ids[i]], boxes[ids[j]]
            if axis == 0:       # X: перекрытие по Y
                if not (a[1] + EPS < b[1] + b[3]
                        and b[1] + EPS < a[1] + a[3]):
                    continue
            else:               # Y: перекрытие по X
                if not (a[0] + EPS < b[0] + b[2]
                        and b[0] + EPS < a[0] + a[2]):
                    continue
            if rings is not None:            # резерв пары (шаг 3)
                ra = rings.get(ids[i])
                rb = rings.get(ids[j])
                if ra is None or rb is None:
                    continue
                g = ra + rb if axis == 0 else 2 * grid3.LINE_BAND + ra + rb
            else:                            # фактический зазор
                if axis == 0:
                    g = max(a[0], b[0]) - min(a[0] + a[2], b[0] + b[2])
                else:
                    g = max(a[1], b[1]) - min(a[1] + a[3], b[1] + b[3])
                if g <= EPS:
                    continue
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

def shift_limit(boxes, ids, axis, md, space=SPACE):
    """Предел сдвига полосы влево ('h') / вверх ('v') по элементам.

    Минимальный зазор между элементом полосы и соседним статичным элементом
    (перекрытие проекций на другую ось) минус минимальное расстояние схемы
    md минус константа SPACE (пространство, остающееся между элементами);
    плюс расстояние до границы 0 (крайняя полоса встаёт в 0). Если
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
                        lim = min(lim, bm[0] - (bs[0] + bs[2]) - md - space)
            else:
                if bm[0] + EPS < bs[0] + bs[2] and bs[0] + EPS < bm[0] + bm[2]:
                    if bs[1] + bs[3] <= bm[1] + EPS:
                        lim = min(lim, bm[1] - (bs[1] + bs[3]) - md - space)
    return max(lim, 0.0)


def _shift(boxes, ids, axis, delta):
    """Новые боксы: полоса сдвинута на delta по оси (< 0 — влево/вверх)."""
    out = {k: list(v) for k, v in boxes.items()}
    for i in ids:
        out[i][axis] += delta
    return out


def _max_valid(fds, boxes, ids, axis, lim, arts=(), space=SPACE,
               labels_ok=None):
    """Максимальный сдвиг |delta| ≤ lim (влево/вверх), при котором valid.

    valid — геометрия корректна (valid) И подписи размещаются (labels_ok,
    если задан): сжатие не создаёт геометрию, в которой подписи шага 7 не
    находят места. Сначала проверяется сам предел; если он ломает
    геометрию — деление пополам. Возвращает (delta, причина отказа | None).
    """
    def ok(nb):
        why = valid(fds, nb, derive(fds, nb), art_rects(arts, nb), space)
        if why is not None:
            return why
        if labels_ok is not None and not labels_ok(nb):
            return 'labels'
        return None

    nb = _shift(boxes, ids, axis, -lim)
    if ok(nb) is None:
        return lim, None
    lo, hi = 0.0, lim
    for _ in range(60):
        mid = (lo + hi) / 2.0
        nb = _shift(boxes, ids, axis, -mid)
        if ok(nb) is None:
            lo = mid
        else:
            hi = mid
    nb = _shift(boxes, ids, axis, -(lo + 1e-4))
    return lo, ok(nb)


# --- 8c. Проходы и внешний цикл -----------------------------------------------

LANE_GAP = 40.0                 # мин. зазор между содержимым соседних дорожек
                                # (2·POOL_PAD): линия-разделитель дорожек идёт
                                # по середине зазора и не пересекает элементы


def _lane_limit(boxes, ids, arts, roles, lane_gap):
    """Предел подъёма полосы по дорожкам: не заходить в дорожки выше.

    Полоса (все элементы одной строки слота — одной роли) поднимается не
    выше, чем на lane_gap от низа содержимого дорожек с меньшим номером
    роли (боксы и габариты их артефактов). None — дорожек выше нет.
    """
    role = roles[ids[0]]
    rects = art_rects(arts, boxes)
    top = min(boxes[i][1] for i in ids)
    for host, r in rects:
        if host in ids:
            top = min(top, r[1])
    bottom = None
    for eid, rl in roles.items():
        if rl >= role:
            continue
        b = boxes[eid]
        val = b[1] + b[3]
        for host, r in rects:
            if host == eid:
                val = max(val, r[1] + r[3])
        bottom = val if bottom is None else max(bottom, val)
    if bottom is None:
        return None
    return top - bottom - lane_gap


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


def _align(boxes, cols, rows, md_x, md_y, space, log):
    """Выравнивание зазоров после сжатия: «примерзшие» — раздвинуть.

    Полоса, которую нельзя двигать (зазор до полосы выше уже меньше
    md + SPACE), «примерзает» с промежуточным зазором: полоса выше ушла,
    зазор вырос с md до md + 18, а полоса не может ни подойти (зазор
    станет меньше md + SPACE), ни отойти (сдвиги только к началу). Зазор
    между полосами — либо исходный md, либо md + SPACE: промежуточный
    (md < gap < md + SPACE) раздвигается до md + SPACE — полоса (и все
    следующие) сдвигаются вправо (столбцы) / вниз (строки) на недостающее.
    Сравнение — со всеми предыдущими полосами (не только с соседней по
    индексу: полоса выше может не иметь элементов в этой части схемы).
    """
    for axis, maps, md in ((0, cols, md_x), (1, rows, md_y)):
        keys = sorted(maps)
        for i in range(1, len(keys)):
            gap = None
            for j in range(i):               # зазоры до всех предыдущих полос
                g = _bands_gap(boxes, maps[keys[j]], maps[keys[i]], axis)
                if g is not None and g > md + EPS:
                    gap = g if gap is None else min(gap, g)
            if gap is None:
                continue                     # исходных зазоров (≤ md) нет
            target = md + space
            if gap >= target - EPS:
                continue                     # уже не меньше md + SPACE
            delta = target - gap
            ids = []
            for kk in keys[i:]:
                ids.extend(maps[kk])
            boxes = _shift(boxes, ids, axis, delta)
            log.append({'axis': 'h' if axis == 0 else 'v',
                        'band': keys[i], 'ids': list(maps[keys[i]]),
                        'delta': delta, 'why': 'align', 'boxes': boxes})
    return boxes


def compact(fds, boxes, cols, rows, md_x, md_y, arts=(), space=SPACE,
            max_rounds=MAX_ROUNDS, labels_ok=None, roles=None, lane_gap=0.0):
    """Полосное сжатие раскладки.

    Горизонтальный проход: столбцы по очереди слева направо, полоса
    сдвигается влево; повторять до стабилизации. Вертикальный: строки
    сверху вниз, полоса сдвигается вверх; до стабилизации. Внешний цикл —
    пока пара проходов даёт сдвиги. После проходов — выравнивание зазоров
    (`_align`): «примерзшие» зазоры (между md и md + SPACE) раздвигаются
    до md + SPACE.

    boxes — {id: [x, y, w, h]} (чистые координаты входной раскладки);
    cols, rows — полосы (bands8.capture); md_x, md_y — минимальные
    расстояния схемы (bands8.min_gap с rings: резерв пары — кольцо по X,
    полоса линий плюс кольцо по Y); arts — габариты
    артефактов относительно своих элементов (bands8.artifact_offsets);
    space — константа SPACE (запас пространства между объектами).

    labels_ok — проверка «подписи размещаются» (шаг 7): сдвиг полосы,
    после которого подпись не находит места, недопустим — сжатие не
    создаёт тесную геометрию (см. _max_valid).

    roles — {id: роль} (дорожка элемента), lane_gap — мин. зазор между
    содержимым соседних дорожек: вертикальный проход не поднимает полосу
    выше, чем на lane_gap от низа содержимого дорожек с меньшим номером
    роли (_lane_limit) — дорожки остаются разделимыми.

    Возвращает (boxes, log): log — [{'axis' ('h'|'v'), 'band', 'ids',
    'delta', 'why', 'boxes'}] — 'boxes' после сдвига (для анимации);
    why = 'align' — сдвиг выравнивания зазоров.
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
                lim = shift_limit(boxes, ids, 0, md_x, space)
                if lim <= EPS:
                    continue
                d, why = _max_valid(fds, boxes, ids, 0, lim, arts, space,
                                    labels_ok)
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
                lim = shift_limit(boxes, ids, 1, md_y, space)
                if roles is not None:
                    lane_lim = _lane_limit(boxes, ids, arts, roles, lane_gap)
                    if lane_lim is not None:
                        lim = min(lim, lane_lim)
                if lim <= EPS:
                    continue
                d, why = _max_valid(fds, boxes, ids, 1, lim, arts, space,
                                    labels_ok)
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
    boxes = _align(boxes, cols, rows, md_x, md_y, space, log)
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
        for p, q in zip(a['waypoints'], a['waypoints'][1:]):
            segs.append(('assoc:' + a['id'], p, q))
    arts = [(pl['x'], pl['y'], pl['art']['w'], pl['art']['h'])
            for pls in places.values() for pl in pls]
    W = max([b[0] + b[2] for b in boxes.values()]
            + [a[0] + a[2] for a in arts])
    H = max([b[1] + b[3] for b in boxes.values()]
            + [a[1] + a[3] for a in arts])
    return {'boxes': boxes, 'flows': flows, 'msg_flows': msg_flows,
            'assoc': assoc, 'places': places, 'segs': segs, 'arts': arts,
            'W': W, 'H': H}


class LabelNoPlace(ValueError):
    """Подпись не находит места на чистой геометрии (шаг 8, 8e)."""

    def __init__(self, lab):
        super().__init__('labels: no place for %s %r'
                         % (lab['id'], lab['text']))
        self.lab = lab


def place_labels(diagram, items, geo):
    """Подписи на чистой геометрии: те же сбор и кандидаты шага 7 (labels7);
    берётся первый валидный кандидат.

    Если ни один кандидат не валиден — LabelNoPlace (лаб): вызывающий
    (geometry) раздвигает полосу подписи и повторяет проход — тесная
    геометрия раздвигается (как рост ячейки шага 7).

    Возвращает [{kind, id, text, w, h, lines, rect, place}] — как labels7.
    """
    placed = {}
    out = []
    for lab in labels7.collect_labels(diagram, items, geo):
        chosen = None
        for name, rect in labels7.candidates(lab, geo):
            ok, _why = labels7._valid(rect, geo, placed, bounded=False)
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

    Интервал полосы — [min, max(конец)] её элементов по оси; точка вне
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
    размеры, чтобы полоса не росла дважды.

    Возвращает раздвинутые boxes | None (полоса и так не уже подписи —
    место занято линиями/боксами, не шириной полосы).
    """
    cand = labels7.candidates(lab, geo)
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
        span = max(_band_span(maps[k], boxes, axis),
                   granted.get((key, k), 0.0))
        if need <= span + EPS:
            continue
        delta = need - span
        granted[(key, k)] = need
        ids = []
        for kk in sorted(maps):
            if kk > k:
                ids.extend(maps[kk])
        return _shift(boxes, ids, axis, delta)
    return None


def geometry(diagram, items, fds, boxes, places0, boxes0, cols=None, rows=None,
             max_passes=labels7.MAX_PASSES):
    """Полная геометрия раскладки по чистым координатам (для рендера):
    линии тока, артефакты (едут со своим элементом), потоки сообщений и
    ассоциации (msg6), подписи (заново, как шаг 7).

    Подписи ставятся по правилам шага 7 — с раздвижением: если подпись не
    находит валидного кандидата, полоса подписи расширяется до её ширины
    (высоты), полосы правее (ниже) сдвигаются, геометрия пересчитывается и
    проход повторяется до стабилизации. cols, rows — полосы (capture).
    """
    boxes = {k: list(v) for k, v in boxes.items()}
    granted = {}
    for _ in range(max_passes):
        bt = {k: tuple(v) for k, v in boxes.items()}
        flows = derive(fds, boxes)
        places = move_artifacts(places0, boxes0, boxes)
        msg = msg6.route_message_flows(diagram, bt)
        assoc = msg6.association_lines(diagram, bt, places,
                                       avoid=[f['waypoints'] for f in msg])
        geo = label_geo(bt, flows, msg, assoc, places)
        try:
            labels = place_labels(diagram, items, geo)
        except LabelNoPlace as exc:
            grown = _grow_label_band(exc.lab, geo, boxes, cols, rows, granted)
            if grown is None:
                raise
            boxes = grown
            continue
        return {'boxes': bt, 'flows': flows, 'msg_flows': msg,
                'assoc': assoc, 'places': places, 'labels': labels}
    raise ValueError('labels: no stabilization in %d passes' % max_passes)


def _labels_ok(diagram, items, fds, boxes, places0, boxes0):
    """Подписи шага 8 размещаются на этой геометрии (без раздвижения).

    Проверка для сжатия (compact, labels_ok): сдвиг полосы, после которого
    подпись не находит кандидата, недопустим — сжатие не создаёт тесную
    геометрию.
    """
    try:
        bt = {k: tuple(v) for k, v in boxes.items()}
        flows = derive(fds, boxes)
        places = move_artifacts(places0, boxes0, boxes)
        msg = msg6.route_message_flows(diagram, bt)
        assoc = msg6.association_lines(diagram, bt, places,
                                       avoid=[f['waypoints'] for f in msg])
        geo = label_geo(bt, flows, msg, assoc, places)
        place_labels(diagram, items, geo)
        return True
    except LabelNoPlace:
        return False
