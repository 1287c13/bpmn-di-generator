"""Шаг 6: линии сообщений (message flow) и ассоциаций (association).

Правила — readme.md «Шаг 6. Потоки сообщений и ассоциации», псевдокод —
pseudocode/step-06-message-association.md. Опора — модель ячейки задачи
шага 2: резерв линий (полосы над/под элементом + створы конфликтных зон).

Порты (створы) элемента с габаритом box = (x, y, w, h), L = LINE_BAND:
    ось левого створа  stub_l = x + L/2
    ось правого створа stub_r = x + w - L/2

Выход из источника (по положению цели):
    цель ниже               -> низ, левый створ:  (stub_l, bottom) вниз
    цель выше или на уровне -> верх, правый створ: (stub_r, top)    вверх
Вход в цель (зеркально):
    цель ниже               -> верх, левый створ:  (stub_l, top)    сверху
    цель выше или на уровне -> низ, правый створ:  (stub_r, bottom) снизу

Маршрут: из створа вертикально до уровня коридора, по коридору
(горизонтально) до створа цели и падение в её порт. Уровень коридора —
ближайший к источнику, с которого падение на цель свободно; канал — ось
полосы резерва линий (низ/верх бокса ± L/2). Частный случай: створы на
одной вертикали (цель строго под/над источником и того же размера) —
отход в бок равен нулю, линия падает по прямой.

Ассоциация — прямая линия от контура элемента к контуру артефакта.
"""
from . import grid3

L = grid3.LINE_BAND             # L — полоса резерва линий (ширина створа)
EPS = 1e-6


def stub_l(box):
    """Ось левого створа элемента: x + L/2."""
    return box[0] + L / 2.0


def stub_r(box):
    """Ось правого створа элемента: x + w − L/2."""
    return box[0] + box[2] - L / 2.0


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
    """Порты message flow: (xs, y_s, xt, y_t, вниз?). Створы по положению цели."""
    sx, sy, sw, sh = boxes[src_id]
    tx, ty, tw, th = boxes[tgt_id]
    down = (ty + th / 2.0) > (sy + sh / 2.0) + EPS      # цель ниже
    if down:
        return (stub_l(boxes[src_id]), sy + sh,        # низ, слева
                stub_l(boxes[tgt_id]), ty, True)       # верх, слева
    return (stub_r(boxes[src_id]), sy,                 # верх, справа
            stub_r(boxes[tgt_id]), ty + th, False)     # низ, справа


def message_route(src_id, tgt_id, boxes):
    """Трасса message flow: waypoints от створа источника к створу цели.

    boxes — {id: (x, y, w, h)} габариты элементов раскладки.
    """
    xs, ys0, xt, yt, down = route_ports(src_id, tgt_id, boxes)
    skip = (src_id, tgt_id)
    if abs(xs - xt) < EPS:
        return [(xt, ys0), (xt, yt)]       # отход в бок = 0: падает по прямой
    if down:                                # цель ниже: падение сверху вниз
        cands = {ys0 + L / 2.0, yt - L / 2.0}
        for bid, (bx, by, bw, bh) in boxes.items():
            if bid in skip:
                continue
            if bx < xt < bx + bw and by + bh <= yt + EPS:
                cands.add(by + bh + L / 2.0)   # полоса под препятствием
        for Y in sorted(cands):
            if Y < ys0 + L / 2.0 - EPS or Y > yt + EPS:
                continue
            if not _v_clear(xs, ys0, Y, boxes, skip):
                continue
            if not _h_clear(xs, xt, Y, boxes, skip):
                continue
            if not _v_clear(xt, Y, yt, boxes, skip):
                continue
            return [(xs, ys0), (xs, Y), (xt, Y), (xt, yt)]
    else:                                   # цель выше / на уровне
        cands = {ys0 - L / 2.0, yt + L / 2.0}
        for bid, (bx, by, bw, bh) in boxes.items():
            if bid in skip:
                continue
            if bx < xt < bx + bw and by >= yt - EPS:
                cands.add(by - L / 2.0)        # полоса над препятствием
        for Y in sorted(cands, reverse=True):
            if Y > ys0 - L / 2.0 + EPS or Y < yt - EPS:
                continue
            if not _v_clear(xs, ys0, Y, boxes, skip):
                continue
            if not _h_clear(xs, xt, Y, boxes, skip):
                continue
            if not _v_clear(xt, Y, yt, boxes, skip):
                continue
            return [(xs, ys0), (xs, Y), (xt, Y), (xt, yt)]
    return [(xs, ys0), (xt, yt)]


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
