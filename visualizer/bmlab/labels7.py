"""Шаг 7: подписи — размеры, координаты, рост ячеек сетки.

Правила — readme.md «Шаг 7. Подписи», полное описание —
docs/step-07-labels.md, псевдокод — pseudocode/step-07-labels.md.

Вход — финальная раскладка шага 6: сетка (столбцы × строки), слоты
элементов (state['pos']), боксы, линии тока, потоки сообщений, ассоциации,
артефакты в кольцах. Всё считается по правилам шагов 1–6.

Что размещается (подписи):
  * элемента — имя события или шлюза (внешняя подпись-метка BPMN):
    рядом с элементом — снизу, сверху, справа или слева (первое свободное);
  * ветки шлюза — имя sequence flow, исходящего из шлюза: первая ветка
    (первая исходящая связь в XML) — рядом с выходом из шлюза; не первая —
    рядом со вторым waypoint (первый изгиб стрелки); если изгиба нет
    (прямая, два waypoint) — как первая ветка;
  * потока сообщения — вдоль линии, ближе к маркеру стрелки (у конца
    линии), затем середина линии, затем середина коридора;
  * ассоциации — вдоль линии (в BPMN имя ассоциации не предусмотрено;
    правило — на случай, если имя задано).

Подписи задач и подпроцессов не размещаются: в BPMN имя задачи — внутри
фигуры, внешней подписи (метки) у задач нет. Габарит элемента — его форма
(шаг 3); тексты артефактов рисуются с артефактом.

Размер подписи — `plate_size(text)`: ширина плашки ограничена константой
LABEL_MAX_W (150 ед. = 22 символа); слова набиваются в строку жадно, слово,
не влезающее в остаток строки, переносится на следующую (слово не рвётся).

Размещение — цикл до стабилизации. Для каждой подписи в порядке (линии
тока в порядке XML → потоки сообщений в порядке XML → ассоциации в порядке
XML) перебираются кандидаты; берётся первый валидный: его прямоугольник не
пересекает отрезки линий (все виды), боксы элементов, артефакты и уже
размещённые подписи и лежит внутри сетки. Ячейка подписи — столбец и
строка, в которые попадает её центр: если ширина столбца меньше ширины
подписи или высота строки меньше высоты подписи — подпись не помещается:
в столбец и строку добавляется недостающее (ширина столбца := ширина
подписи, высота строки := высота подписи), сетка пересчитывается (боксы,
линии, сообщения, артефакты — заново), проход повторяется.
"""
from . import compress5, grid3, msg6
from .arrows4 import resolve_artifacts

LABEL_FONT = 12.0                # кегль подписи, ед. сетки (bpmn.io рисует
                                 # Arial 11px — метрика ниже снята с рендера)
CHAR_W = 0.50 * LABEL_FONT       # ширина символа — 6.0
LINE_H = 1.10 * LABEL_FONT       # высота строки — 13.2
LABEL_MAX_W = 90.0               # макс. ширина плашки подписи (15 символов —
                                 # как в bpmn.io: перенос совпадает с рендером)
OFFSET = 10.0                    # отступ от точки выхода/маркера/элемента (зазор до линии)
FLOW_LABEL_GAP = 2.0             # подпись ветки у изгиба — вплотную к waypoint
EPS = 1e-6
MAX_PASSES = 100                 # предохранитель цикла стабилизации


# --- 7a. Размер подписи: плашка ограниченной ширины (перенос по словам) -----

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
    длиннее константы занимает строку целиком). w — ширина самой длинной
    строки, h — число строк · LINE_H.
    """
    words = text.split()
    if not words:
        return 0.0, 0.0, []
    cap = int(LABEL_MAX_W / CHAR_W)
    lines = wrap_words(words, cap)
    w = max(len(line) for line in lines) * CHAR_W
    h = len(lines) * LINE_H
    return w, h, lines


# --- 7b. Геометрия раскладки и сбор подписей ---------------------------------

def _seg_hits_rect(p, q, rect, eps=EPS):
    """Отрезок p–q пересекает внутренность прямоугольника (x, y, w, h)."""
    x, y, w, h = rect
    x0, y0, x1, y1 = x + eps, y + eps, x + w - eps, y + h - eps
    sx0, sx1 = min(p[0], q[0]), max(p[0], q[0])
    sy0, sy1 = min(p[1], q[1]), max(p[1], q[1])
    return sx0 < x1 and sx1 > x0 and sy0 < y1 and sy1 > y0


def _rects_overlap(a, b, eps=EPS):
    """Прямоугольники пересекаются (касание — не пересечение)."""
    return (a[0] + eps < b[0] + b[2] and b[0] + eps < a[0] + a[2] and
            a[1] + eps < b[1] + b[3] and b[1] + eps < a[1] + a[3])


def geometry(state, diagram, grid, items):
    """Вся геометрия раскладки шага 6 по текущей сетке (state).

    Возвращает словарь: боксы элементов, линии тока (compress5.derive),
    потоки сообщений (msg6), ассоциации (msg6), артефакты в кольцах
    (arrows4.resolve_artifacts), отрезки всех линий, прямоугольники
    артефактов, границы сетки.
    """
    boxes, flows = compress5.derive(state)
    flow_map = {f['id']: f for f in flows}
    places = resolve_artifacts(grid, items, state['widths'], state['heights'],
                               flow_map, slots=state['pos'])
    msg_flows = msg6.route_message_flows(diagram, boxes)
    assoc = msg6.association_lines(diagram, boxes, places,
                                   avoid=[f['waypoints'] for f in msg_flows])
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
    xs = grid3.offsets(state['widths'])
    ys = grid3.offsets(state['heights'])
    return {'boxes': boxes, 'flows': flows, 'msg_flows': msg_flows,
            'assoc': assoc, 'places': places, 'segs': segs, 'arts': arts,
            'xs': xs, 'ys': ys, 'W': xs[-1], 'H': ys[-1]}


def collect_labels(diagram, items, geo):
    """Подписи шага: размер (plate_size), вид, текст, якорь.

    Порядок: элементы (события и шлюзы — их внешние подписи-имена; порядок
    постановки шага 3) → линии тока (XML) → потоки сообщений (XML) →
    ассоциации (XML). Подписи задач/подпроцессов не собираются — у задач в
    BPMN внешней подписи нет (имя — внутри фигуры).
    """
    out = []
    for it in grid3.placement_order(items):
        tag = it['tag']
        if 'Event' not in tag and 'Gateway' not in tag:
            continue                    # у задач внешней подписи нет
        name = (diagram.nodes[it['id']]['name'] or '').strip()
        if not name:
            continue
        w, h, lines = plate_size(name)
        out.append({'kind': 'element', 'id': it['id'], 'text': name,
                    'w': w, 'h': h, 'lines': lines})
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
    for a in geo['assoc']:
        name = (a.get('name') or '').strip()
        if not name:
            continue
        w, h, lines = plate_size(name)
        out.append({'kind': 'assoc', 'id': a['id'], 'text': name, 'w': w,
                    'h': h, 'lines': lines, 'p0': a['p0'], 'p1': a['p1'],
                    'waypoints': a['waypoints']})
    return out


# --- 7c. Кандидаты места подписи ---------------------------------------------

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
    """Кандидаты подписи сообщения: у маркера стрелки, затем вдоль линии.

    «Вдоль линии» — середина отрезка сбоку от него: сначала горизонтальные
    участки (под/над), затем вертикальные (справа/слева). Горизонтали идут
    первыми — существующие раскладки не меняются; вертикали — запасной
    вариант для трасс, у которых свободного места у горизонталей нет.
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
    for a, b in zip(wps, wps[1:]):                 # середина вертикали
        if abs(a[0] - b[0]) < EPS and abs(a[1] - b[1]) > EPS:
            my = (a[1] + b[1]) / 2.0
            out.append(('mid-v-r', (a[0] + OFFSET, my - h / 2.0, w, h)))
            out.append(('mid-v-l', (a[0] - OFFSET - w, my - h / 2.0, w, h)))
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


# --- 7d. Проверка и размещение (цикл до стабилизации) -----------------------

def _cell_of(state, x, y):
    """Ячейка сетки (столбец, строка), в которую попадает точка (x, y)."""
    xs = grid3.offsets(state['widths'])
    ys = grid3.offsets(state['heights'])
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
    сетки уже нет — плашка может выходить за габарит содержимого (W/H geo).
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


def _conflict_growth(rect, geo):
    """На сколько вырастить столбец/строку ячейки, чтобы ушёл наезд плашки.

    То же правило, что в прототипе (`_conflict_growth` в bpmn-di-generator.py):
    элемент ячейки центрирован в ней, поэтому столбец, выросший на Δ, двигает
    его вправо на Δ/2 (строка — вниз на Δ/2) — нужный рост равен удвоенному
    наезду плашки на блокирующий прямоугольник (бокс, артефакт), если плашка
    левее/выше него.
    """
    rx1 = rect[0] + rect[2]
    ry1 = rect[1] + rect[3]
    rcx = rect[0] + rect[2] / 2.0
    rcy = rect[1] + rect[3] / 2.0
    dw = 0.0
    dh = 0.0
    for b in list(geo['boxes'].values()) + list(geo['arts']):
        if not _rects_overlap(rect, b):
            continue
        if rcx < b[0] + b[2] / 2.0:
            dw = max(dw, 2.0 * (rx1 - b[0]))
        if rcy < b[1] + b[3] / 2.0:
            dh = max(dh, 2.0 * (ry1 - b[1]))
    return dw, dh


def _grow_to_fit(lab, name, rect, state, diagram, grid, items, geo):
    """Кандидат невалиден — вылечит ли его рост ячейки?

    То же правило, что в прототипе (`_grow_to_fit` в bpmn-di-generator.py):
    плашка шире своей ячейки (столбец/строка по центру кандидата) — ячейка
    растёт до размера плашки; ячейка уже не меньше плашки, но плашка наезжает
    на содержимое своей ячейки — ячейка растёт под конфликт (`_conflict_growth`).
    Сетка пересчитывается заново, кандидат берётся тем же именем в новой
    геометрии и проверяется заново. Валиден — рост принимается (проход
    начинается сначала); иначе — None.
    """
    cx = rect[0] + rect[2] / 2.0
    cy = rect[1] + rect[3] / 2.0
    if not _in_grid(geo, (cx, cy, 0.0, 0.0)):
        return None                     # центра нет в сетке — ячейки нет
    ci, ri = _cell_of(state, cx, cy)
    cw = state['widths'][ci]
    ch = state['heights'][ri]
    add_w = max(0.0, lab['w'] - cw)     # ячейка меньше плашки — растём до неё
    add_h = max(0.0, lab['h'] - ch)
    if add_w <= EPS and add_h <= EPS:
        add_w, add_h = _conflict_growth(rect, geo)   # ячейка мала под конфликт
        if add_w <= EPS and add_h <= EPS:
            return None
    options = [(add_w, add_h)]
    if add_w > EPS and add_h > EPS:     # оба направления — пробуем по одному
        options += [(add_w, 0.0), (0.0, add_h)]
    for dw, dh in options:
        grown = dict(state)
        wl = list(state['widths'])
        hl = list(state['heights'])
        wl[ci] = cw + dw
        hl[ri] = ch + dh
        grown['widths'] = wl
        grown['heights'] = hl
        geo2 = geometry(grown, diagram, grid, items)
        for name2, rect2 in candidates(lab, geo2):
            if name2 != name:
                continue
            if _valid(rect2, geo2, {})[0]:
                return {'id': lab['id'], 'kind': lab['kind'],
                        'text': lab['text'], 'place': name,
                        'cell': (ci, ri), 'from': (cw, ch),
                        'to': (wl[ci], hl[ri])}
            break
    return None


def place_labels(state, diagram, grid, items):
    """Подписи шага 7: цикл до стабилизации (пересчёт сетки при росте ячеек).

    Проход: геометрия заново → подписи по порядку → для каждой перебор
    кандидатов: невалидный (пересекает линии/боксы/артефакты/подписи или
    вне сетки) пропускается, если только его не вылечит рост ячейки
    (`_grow_to_fit`: плашка шире своей ячейки — ячейка растёт до плашки,
    проход заново); у первого валидного проверяется ячейка —
    если она меньше подписи (столбец уже ширины или строка ниже высоты),
    в столбец и строку добавляется недостающее (ширина столбца := ширина
    подписи, высота строки := высота подписи), проход начинается заново с
    пересчётом геометрии; иначе кандидат принят.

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
                                'to': (max(cw, lab['w']), max(ch, lab['h']))}
                        break
                    chosen = (name, rect, (ci, ri))
                    break
                grow = _grow_to_fit(lab, name, rect, state, diagram, grid,
                                    items, geo)
                if grow is not None:
                    break
            if grow is not None:
                break
            if chosen is None:
                raise ValueError('labels: no place for %s %r'
                                 % (lab['id'], lab['text']))
            name, rect, cell = chosen
            placed[lab['id']] = rect
            records.append({'kind': lab['kind'], 'id': lab['id'],
                            'text': lab['text'], 'w': lab['w'], 'h': lab['h'],
                            'lines': lab['lines'], 'rect': rect,
                            'place': name, 'cell': cell})
        passes.append({'placed': records, 'grow': grow})
        if grow is None:
            return state, records, {'passes': passes, 'grows': grows}
        ci, ri = grow['cell']              # освободить место: столбец и строка
        state = dict(state)
        wl = list(state['widths'])
        hl = list(state['heights'])
        wl[ci] = grow['to'][0]
        hl[ri] = grow['to'][1]
        state['widths'] = wl
        state['heights'] = hl
        grows += 1
    raise ValueError('labels: no stabilization in %d passes' % MAX_PASSES)

