"""Шаг 6: линии сообщений (message flow) и ассоциаций (association).

Правила — readme.md «Шаг 6. Потоки сообщений и ассоциации», псевдокод —
pseudocode/step-06-message-association.md. Опора — модель ячейки задачи
шага 2: резерв линий (полосы над/под элементом + створы конфликтных зон);
отступы линий от объектов — константы шага (от базовой полосы L = LINE_BAND):

    L = LINE_BAND = 8   — полоса резерва линий (шаг 2, базовая единица)
    PORT = 2·L = 16     — отступ порта (створа) от края бокса
    BAND = L = 8        — отступ оси коридора от стороны бокса
    CONFLICT_SHIFT = 2·L = 16  — шаг развода коридоров (уровень Y)
    VERT_SHIFT = 2·L = 16      — шаг развода вертикалей (ось X)

Порты (створы) элемента с габаритом box = (x, y, w, h):
    ось левого створа  stub_l = x + PORT
    ось правого створа stub_r = x + w − PORT

Выход из источника (по положению цели):
    цель ниже               -> низ, левый створ:  (stub_l, bottom) вниз
    цель выше или на уровне -> верх, правый створ: (stub_r, top)    вверх
Вход в цель (зеркально):
    цель ниже               -> верх, левый створ:  (stub_l, top)    сверху
    цель выше или на уровне -> низ, правый створ:  (stub_r, bottom) снизу

Маршрут: из створа вертикально до уровня коридора, по коридору
(горизонтально) до створа цели и падение в её порт. Уровень коридора —
ближайший к источнику, с которого падение на цель свободно; канал — ось
полосы резерва линий (низ/верх бокса ± BAND). Частный случай: створы на
одной вертикали (цель строго под/над источником и того же размера) —
отход в бок равен нулю, линия падает по прямой.

Развод при наложении: линии сообщений прокладываются по порядку XML; если
коридор (горизонтальный участок) новой линии накладывается на коридор уже
проложенной (тот же уровень, перекрытие по x), уровень коридора сдвигается
на шаг CONFLICT_SHIFT в сторону от источника (вниз для цели ниже, вверх для
цели выше) — пока наложения нет (уровень при этом обязан быть чист по
боксам).

Вертикальный участок, наложившийся на чужую вертикаль (та же ось x,
перекрытие по y), сдвигается на шаг VERT_SHIFT в сторону от неё: выход — к
створу цели, падение — навстречу (к створу источника). Порт конца
переезжает вместе с вертикалью — сдвиг точки порта на приёмнике
допускается. Шаги развода у вертикали и у коридора одинаковы (2·L),
поэтому соседние линии идут ровно на 2·L — конкурирующие стрелки
различимы визуально.

Ассоциация — прямая линия от контура элемента к контуру артефакта.
"""
from . import grid3

L = grid3.LINE_BAND             # 8 — полоса резерва линий (шаг 2)
PORT = 2 * L                    # 16 — отступ порта (створа) от края бокса
BAND = 2 * L                    # 16 — отступ оси коридора от стороны бокса:
                                # коридор для прохода стрелок шире полосы
                                # резерва (L), иначе линия идёт вплотную к
                                # задаче рядом с каналом
EPS = 1e-6
CONFLICT_SHIFT = 2 * L          # 16 — шаг сдвига уровня коридора
VERT_SHIFT = 2 * L              # 16 — шаг развода вертикалей
CONFLICT_TRIES = 16             # максимум шагов сдвига


def stub_l(box):
    """Ось левого створа элемента: x + PORT."""
    return box[0] + PORT


def stub_r(box):
    """Ось правого створа элемента: x + w − PORT."""
    return box[0] + box[2] - PORT


def _v_clear(x, y0, y1, boxes, skip):
    """Вертикальный отрезок x, y0..y1 не пересекает внутренности боксов."""
    lo, hi = (y0, y1) if y0 <= y1 else (y1, y0)
    for bid, (bx, by, bw, bh) in boxes.items():
        if bid in skip:
            continue
        if bx + EPS < x < bx + bw - EPS \
                and lo < by + bh - EPS and hi > by + EPS:
            return False
    return True


def _h_clear(x0, x1, y, boxes, skip):
    """Горизонтальный отрезок y, x0..x1 не пересекает внутренности боксов."""
    lo, hi = (x0, x1) if x0 <= x1 else (x1, x0)
    for bid, (bx, by, bw, bh) in boxes.items():
        if bid in skip:
            continue
        if by + EPS < y < by + bh - EPS \
                and lo < bx + bw - EPS and hi > bx + EPS:
            return False
    return True


def route_ports(src_id, tgt_id, boxes):
    """Порты линии сообщения/ассоциации: (xs, y_s, xt, y_t, режим).

    У элемента четыре створа (модель ячейки задачи, шаг 2): два исходящих —
    сверху и снизу, два входящих — сверху и снизу. Створ выбирается по
    положению цели (сравнение центров по вертикали):
      * цель ниже ('down') — выход снизу слева (исходящий нижний), вход
        сверху слева (входящий верхний);
      * цель выше ('up') — выход сверху справа (исходящий верхний), вход
        снизу справа (входящий нижний);
      * цель на уровне ('level') — выход вниз из исходящего нижнего створа
        (снизу слева), вход снизу в входящий нижний створ (снизу справа):
        линия обходит оба элемента по полосе под ними.
    """
    sx, sy, sw, sh = boxes[src_id]
    tx, ty, tw, th = boxes[tgt_id]
    dy = (ty + th / 2.0) - (sy + sh / 2.0)
    if dy > EPS:                                       # цель ниже
        return (stub_l(boxes[src_id]), sy + sh,        # низ, слева
                stub_l(boxes[tgt_id]), ty, 'down')      # верх, слева
    if dy < -EPS:                                      # цель выше
        return (stub_r(boxes[src_id]), sy,             # верх, справа
                stub_r(boxes[tgt_id]), ty + th, 'up')   # низ, справа
    return (stub_l(boxes[src_id]), sy + sh,             # на уровне: низ, слева
            stub_r(boxes[tgt_id]), ty + th, 'level')    # вход снизу, справа


def _level_clear(xs, ys0, xt, yt, Y, boxes, skip):
    """Уровень коридора Y чист: вертикали источника/цели и горизонталь
    не пересекают внутренности боксов."""
    return (_v_clear(xs, ys0, Y, boxes, skip)
            and _h_clear(xs, xt, Y, boxes, skip)
            and _v_clear(xt, Y, yt, boxes, skip))


def _h_segments(wps, eps=EPS):
    """Горизонтальные (коридорные) отрезки ломаной."""
    return [s for s in zip(wps, wps[1:])
            if abs(s[0][1] - s[1][1]) <= eps and abs(s[0][0] - s[1][0]) > eps]


def _corridor_conflict(wps, others, eps=EPS):
    """Коридор новой линии накладывается на коридор уже проложенной:
    тот же уровень и перекрытие по x."""
    mine = _h_segments(wps, eps)
    for ow in others:
        for a in mine:
            for b in _h_segments(ow, eps):
                if abs(a[0][1] - b[0][1]) > eps:
                    continue
                lo = max(min(a[0][0], a[1][0]), min(b[0][0], b[1][0]))
                hi = min(max(a[0][0], a[1][0]), max(b[0][0], b[1][0]))
                if hi - lo > eps:
                    return True
    return False


def _v_overlap(x, y0, y1, others, eps=EPS):
    """Вертикаль x, y0..y1 перекрывается с вертикалью уже проложенной линии."""
    lo, hi = (y0, y1) if y0 <= y1 else (y1, y0)
    for ow in others:
        for a, b in zip(ow, ow[1:]):
            if abs(a[0] - b[0]) > eps or abs(a[1] - b[1]) <= eps:
                continue                      # не вертикаль
            if abs(a[0] - x) > eps:
                continue
            olo, ohi = (a[1], b[1]) if a[1] <= b[1] else (b[1], a[1])
            if min(hi, ohi) - max(lo, olo) > eps:
                return True
    return False


def _nudge_verticals(wps, others, eps=EPS):
    """Развод вертикалей: вертикаль новой линии, наложившаяся на вертикаль
    уже проложенной, сдвигается на шаг VERT_SHIFT (2·L, как и CONFLICT_SHIFT
    коридора) в сторону от чужой вертикали: выход — к створу цели, падение —
    навстречу (к створу источника). Порт конца переезжает вместе с вертикалью
    — сдвиг точки порта на приёмнике допускается.
    """
    if not others:
        return wps
    (xs, ys0), Y, (xt, yt) = wps[0], wps[1][1], wps[-1]
    dx = VERT_SHIFT if xt > xs else -VERT_SHIFT
    x0, x1 = xs, xt
    if _v_overlap(xs, ys0, Y, others, eps):
        x0 = xs + dx
    if _v_overlap(xt, Y, yt, others, eps):
        x1 = xt - dx
    if (x0, x1) == (xs, xt):
        return wps
    return [(x0, ys0), (x0, Y), (x1, Y), (x1, yt)]


def message_route(src_id, tgt_id, boxes, avoid=()):
    """Трасса message flow (и ассоциации «элемент ↔ элемент»): порты + коридор.

    boxes — {id: (x, y, w, h)} габариты элементов раскладки.
    avoid — трассы уже проложенных линий (порядок XML): если коридор новой
    линии накладывается на коридор уже проложенной, уровень коридора
    сдвигается на CONFLICT_SHIFT в сторону от источника (вниз для цели ниже
    и для цели на уровне, вверх для цели выше) — пока наложения нет.

    Цель на уровне (центры по вертикали равны): створы — исходящий нижний у
    источника и входящий нижний у цели (см. route_ports), коридор — полоса
    под обоими створами (max(низ источника, низ цели) + BAND).
    """
    xs, ys0, xt, yt, mode = route_ports(src_id, tgt_id, boxes)
    skip = (src_id, tgt_id)
    if abs(xs - xt) < EPS:
        return [(xt, ys0), (xt, yt)]       # отход в бок = 0: падает по прямой
    if mode == 'down':                     # цель ниже: падение сверху вниз
        cands = {ys0 + BAND, yt - BAND}
    elif mode == 'up':                     # цель выше
        cands = {ys0 - BAND, yt + BAND}
    else:                                  # цель на уровне: полоса под обоими
        base = max(ys0, yt)
        cands = {base + BAND}
    for bid, (bx, by, bw, bh) in boxes.items():
        if bid in skip:
            continue
        if bx < xt < bx + bw:
            if mode == 'down' and by + bh <= yt + EPS:
                cands.add(by + bh + BAND)   # полоса под препятствием
            elif mode == 'up' and by >= yt - EPS:
                cands.add(by - BAND)        # полоса над препятствием
            elif mode == 'level' and by >= yt - EPS:
                cands.add(by - BAND)        # полоса над препятствием ниже
    for Y in sorted(cands, reverse=(mode == 'up')):
        if mode == 'down':
            if Y < ys0 + BAND - EPS or Y > yt + EPS:
                continue
        elif mode == 'up':
            if Y > ys0 - BAND + EPS or Y < yt - EPS:
                continue
        else:
            if Y < max(ys0, yt) + BAND - EPS:
                continue
        if not _level_clear(xs, ys0, xt, yt, Y, boxes, skip):
            continue
        wps = [(xs, ys0), (xs, Y), (xt, Y), (xt, yt)]
        if not avoid or not _corridor_conflict(wps, avoid):
            return _nudge_verticals(wps, avoid)
        step = -CONFLICT_SHIFT if mode == 'up' else CONFLICT_SHIFT
        for k in range(1, CONFLICT_TRIES + 1):
            Y2 = Y + step * k
            if mode == 'down' and Y2 > yt + EPS:
                break
            if mode == 'up' and Y2 < yt - EPS:
                break
            if not _level_clear(xs, ys0, xt, yt, Y2, boxes, skip):
                continue
            wps2 = [(xs, ys0), (xs, Y2), (xt, Y2), (xt, yt)]
            if not _corridor_conflict(wps2, avoid):
                return _nudge_verticals(wps2, avoid)
        return _nudge_verticals(wps, avoid)
    return [(xs, ys0), (xt, yt)]


def route_message_flows(diagram, boxes):
    """Все потоки сообщений диаграммы по порядку XML, с разводом наложений.

    boxes — {id: (x, y, w, h)} габариты элементов раскладки; потоки, концы
    которых не в раскладке, пропускаются. Возвращает [{'id', 'waypoints',
    'name', 'source', 'target'}] в порядке XML (avoid — уже проложенные).
    """
    out = []
    routed = []
    for fid, mf in diagram.message_flows.items():
        src, tgt = mf['source'], mf['target']
        if src not in boxes or tgt not in boxes:
            continue
        wps = message_route(src, tgt, boxes, avoid=routed)
        routed.append(wps)
        out.append({'id': fid, 'waypoints': wps, 'name': mf.get('name', ''),
                    'source': src, 'target': tgt})
    return out


def association_lines(diagram, boxes, places, avoid=()):
    """Линии ассоциаций по порядку XML: [{id, waypoints, ...}].

    places — {id элемента: [{'art', 'x', 'y'}, ...]} (размещение артефактов
    в кольцах ячеек, arrows4.resolve_artifacts).
      * ассоциация «элемент ↔ артефакт» — прямая: от контура элемента к
        контуру артефакта ({'p0', 'p1'}, waypoints = [p0, p1]);
      * ассоциация «элемент ↔ элемент» (оба конца — элементы структуры,
        например задача → подпроцесс) — трасса как у потока сообщений
        (message_route): по каналу резерва линий, выход вниз из исходящего
        нижнего створа, вход снизу в входящий нижний створ, со сдвигом
        относительно уже проложенных линий (avoid — трассы потоков сообщений
        и ранее проложенных таких же ассоциаций).
    """
    out = []
    routed = list(avoid)
    for aid, a in diagram.associations.items():
        src, tgt = a['source'], a['target']
        if src in boxes and tgt in diagram.artifacts:
            elem, art = src, tgt
        elif tgt in boxes and src in diagram.artifacts:
            elem, art = tgt, src
        elif src in boxes and tgt in boxes:
            # элемент ↔ элемент: геометрия как у потока сообщений
            wps = message_route(src, tgt, boxes, avoid=routed)
            routed.append(wps)
            out.append({'id': aid, 'waypoints': wps,
                        'p0': wps[0], 'p1': wps[-1],
                        'name': a.get('name', ''),
                        'source': src, 'target': tgt})
            continue
        else:
            continue
        rect = None
        for pl in places.get(elem, ()):
            if pl['art']['id'] == art:
                ad = pl['art']
                rect = (pl['x'], pl['y'], ad['w'], ad['h'])
                break
        if rect is None:
            continue
        p0, p1 = association_route(boxes[elem], rect)
        out.append({'id': aid, 'p0': p0, 'p1': p1, 'waypoints': [p0, p1],
                    'name': a.get('name', ''), 'element': elem, 'artifact': art})
    return out


def _box_hit_point(box, dx, dy):
    """Точка на контуре бокса: из центра по направлению (dx, dy)."""
    x, y, w, h = box
    cx, cy = x + w / 2.0, y + h / 2.0
    tx = (w / 2.0) / abs(dx) if abs(dx) > EPS else float('inf')
    ty = (h / 2.0) / abs(dy) if abs(dy) > EPS else float('inf')
    t = min(tx, ty)
    return (cx + dx * t, cy + dy * t)


def association_route(elem_box, art_rect):
    """Ассоциация — прямая: от контура элемента к контуру артефакта."""
    ex, ey, ew, eh = elem_box
    ax, ay, aw, ah = art_rect
    ecx, ecy = ex + ew / 2.0, ey + eh / 2.0
    acx, acy = ax + aw / 2.0, ay + ah / 2.0
    p0 = _box_hit_point(elem_box, acx - ecx, acy - ecy)
    p1 = _box_hit_point(art_rect, ecx - acx, ecy - acy)
    return p0, p1
