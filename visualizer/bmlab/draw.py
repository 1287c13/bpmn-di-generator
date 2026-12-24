"""Рисование элементов кадра (ч/б «чертёж») — общее для шагов 3–8.

Формы — по типу BPMN: события (круг; конечное — толстый; промежуточные и
граничные — двойной круг), шлюзы (ромб + маркер), задачи и контейнеры
(скруглённый прямоугольник; свёрнутый подпроцесс — «+»; transaction —
двойная рамка; callActivity — толстая рамка), артефакты (сноска, объект
данных, хранилище данных). Штрихи масштабируются k (1.0 — кадр GIF,
2.0 — увеличенный финальный PNG).
"""
from html import escape

INK = '#111111'
ELEM_SW = 1.15
LABEL_MIN_FONT = 7.0

EVENTS = ('startEvent', 'endEvent', 'intermediateCatchEvent',
          'intermediateThrowEvent', 'boundaryEvent')


def wrap_text(text, max_w, char_w):
    """Перенос текста по словам под ширину max_w (оценка ширины символа)."""
    lines, cur = [], ''
    for word in text.split():
        trial = (cur + ' ' + word).strip()
        if cur and len(trial) * char_w > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def fit_text(text, box_w, box_h, max_font=7.0, min_font=3.0):
    """Подобрать кегль и переносы, чтобы текст влез в бокс."""
    font = max_font
    while True:
        lines = wrap_text(text, box_w, 0.56 * font)
        if font <= min_font or len(lines) * font * 1.16 <= box_h:
            return font, lines
        font -= 0.25


def text_block(lines, font, x, y, box_h, anchor='start'):
    """Строки текста, отцентрованные по вертикали в боксе."""
    lead = font * 1.16
    ty = y + (box_h - len(lines) * lead) / 2.0 + font * 0.88
    return ''.join(
        '<text x="%.2f" y="%.2f" font-family="Segoe UI, Arial, sans-serif" '
        'font-size="%.2f" fill="%s" text-anchor="%s">%s</text>'
        % (x, ty + i * lead, font, INK, anchor, escape(line))
        for i, line in enumerate(lines))


def _double_circle(cx, cy, w, h, k):
    """Промежуточное / граничное событие: двойной круг."""
    r = min(w, h) / 2.0
    return ('<circle cx="%.2f" cy="%.2f" r="%.2f" fill="#FFFFFF" '
            'stroke="%s" stroke-width="%.2f"/>'
            '<circle cx="%.2f" cy="%.2f" r="%.2f" fill="none" '
            'stroke="%s" stroke-width="%.2f"/>'
            % (cx, cy, r, INK, ELEM_SW * k,
               cx, cy, r - 2.6 * k, INK, ELEM_SW * 0.8 * k))


def shape_svg(tag, x, y, w, h, k=1.0):
    """Форма элемента в кадре (ч/б): контур по типу BPMN, заливка белая."""
    cx, cy = x + w / 2.0, y + h / 2.0
    elem_sw = ELEM_SW * k
    if tag in EVENTS:
        if tag in ('startEvent', 'endEvent'):
            sw = (2.5 if tag == 'endEvent' else ELEM_SW) * k
            return ('<circle cx="%.2f" cy="%.2f" r="%.2f" fill="#FFFFFF" '
                    'stroke="%s" stroke-width="%.2f"/>'
                    % (cx, cy, min(w, h) / 2.0, INK, sw))
        return _double_circle(cx, cy, w, h, k)
    if 'Gateway' in tag:
        pts = '%.2f,%.2f %.2f,%.2f %.2f,%.2f %.2f,%.2f' % (
            cx, y, x + w, cy, cx, y + h, x, cy)
        out = ['<polygon points="%s" fill="#FFFFFF" stroke="%s" '
               'stroke-width="%.2f"/>' % (pts, INK, elem_sw)]
        q = 0.27 * min(w, h)
        if 'exclusive' in tag or 'complex' in tag:
            out.append('<path d="M%.2f %.2fL%.2f %.2fM%.2f %.2fL%.2f %.2f" '
                       'fill="none" stroke="%s" stroke-width="%.2f"/>'
                       % (cx - q, cy - q, cx + q, cy + q,
                          cx - q, cy + q, cx + q, cy - q, INK, elem_sw * 0.9))
        if 'complex' in tag:
            out.append('<path d="M%.2f %.2fH%.2fM%.2f %.2fV%.2f" fill="none" '
                       'stroke="%s" stroke-width="%.2f"/>'
                       % (cx - q, cy, cx + q, cx, cy - q, cy + q, INK,
                          elem_sw * 0.9))
        if 'inclusive' in tag:
            out.append('<circle cx="%.2f" cy="%.2f" r="%.2f" fill="none" '
                       'stroke="%s" stroke-width="%.2f"/>'
                       % (cx, cy, 0.30 * min(w, h), INK, elem_sw * 0.9))
        if 'eventBased' in tag:
            out.append('<circle cx="%.2f" cy="%.2f" r="%.2f" fill="none" '
                       'stroke="%s" stroke-width="%.2f"/>'
                       % (cx, cy, 0.30 * min(w, h), INK, elem_sw * 0.9))
        return ''.join(out)
    rx = min(6.0, 0.16 * min(w, h))
    sw = (2.4 if tag == 'callActivity' else 1.0) * elem_sw
    out = ['<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" rx="%.2f" '
           'fill="#FFFFFF" stroke="%s" stroke-width="%.2f"/>'
           % (x, y, w, h, rx, INK, sw)]
    if tag == 'transaction':                       # двойная рамка
        d = 3.0 * k
        out.append('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" '
                   'rx="%.2f" fill="none" stroke="%s" stroke-width="%.2f"/>'
                   % (x + d, y + d, w - 2 * d, h - 2 * d,
                      max(1.0, rx - d), INK, elem_sw * 0.8))
    if tag in ('subProcess', 'adHocSubProcess'):   # маркер «+» внизу
        m = max(7.0, min(13.0, 0.12 * h)) * k
        bx, by = cx - m / 2.0, y + h - m - 1.5 * k
        out.append('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" '
                   'fill="#FFFFFF" stroke="%s" stroke-width="%.2f"/>'
                   % (bx, by, m, m, INK, 0.9 * k))
        out.append('<path d="M%.2f %.2fH%.2fM%.2f %.2fV%.2f" fill="none" '
                   'stroke="%s" stroke-width="%.2f"/>'
                   % (bx + 2.2 * k, by + m / 2.0, bx + m - 2.2 * k,
                      bx + m / 2.0, by + 2.2 * k, by + m - 2.2 * k, INK,
                      0.9 * k))
    return ''.join(out)


def element_svg(it, cx, cy, s, k=1.0):
    """Элемент (форма; внешняя подпись в габарит не входит — её ставит шаг 7)
    по центру (cx, cy). k — масштаб штрихов/шрифтов."""
    fx = cx - it['w'] * s / 2.0
    fy = cy - it['h'] * s / 2.0
    sh = it['shape']
    parts = [shape_svg(it['tag'], fx + sh['dx'] * s, fy + sh['dy'] * s,
                       sh['w'] * s, sh['h'] * s, k)]
    lb = it.get('label')
    if lb:
        lx, ly = fx + lb['dx'] * s, fy + lb['dy'] * s
        lw, lh = lb['w'] * s, lb['h'] * s
        fs = max(lh * 0.80, LABEL_MIN_FONT * k)
        parts.append(
            '<text x="%.2f" y="%.2f" font-family="Segoe UI, Arial, '
            'sans-serif" font-size="%.2f" fill="%s" text-anchor="middle" '
            'dominant-baseline="central">%s</text>'
            % (lx + lw / 2.0, ly + lh / 2.0, fs, INK, escape(lb['text'])))
    return ''.join(parts)


def artifact_svg(art, fx, fy, s, k=1.0):
    """Артефакт в кадре (ч/б): сноска, объект данных, хранилище данных.

    fx, fy — левый верхний угол габарита артефакта (в кольце резерва
    артефактов ячейки); габарит включает собственную подпись артефакта.
    """
    sh = art['shape']
    sx, sy = fx + sh['dx'] * s, fy + sh['dy'] * s
    sw, shh = sh['w'] * s, sh['h'] * s
    elem_sw = ELEM_SW * k
    if art['tag'] == 'textAnnotation':
        out = ['<path d="M%.2f %.2fH%.2fV%.2fH%.2f" fill="none" stroke="%s" '
               'stroke-width="%.2f"/>'
               % (sx + sw, sy, sx, sy + shh, sx + sw, INK, elem_sw)]
        text = (art.get('text') or '').strip()
        if text:
            font, lines = fit_text(text, max(1.0, sw - 5.0 * k),
                                   max(1.0, shh - 3.0 * k))
            out.append(text_block(lines, font, sx + 2.5 * k, sy, shh))
        return ''.join(out)
    if art['tag'] == 'dataStoreReference':
        # хранилище данных: цилиндр
        ry = min(0.28 * shh, 0.32 * sw)
        out = ['<path d="M%.2f %.2fV%.2fA%.2f %.2f 0 0 0 %.2f %.2fV%.2f" '
               'fill="#FFFFFF" stroke="%s" stroke-width="%.2f"/>'
               % (sx, sy + ry, sy + shh - ry, sw / 2.0, ry, sx + sw,
                  sy + shh - ry, sy + ry, INK, elem_sw),
               '<ellipse cx="%.2f" cy="%.2f" rx="%.2f" ry="%.2f" '
               'fill="#FFFFFF" stroke="%s" stroke-width="%.2f"/>'
               % (sx + sw / 2.0, sy + ry, sw / 2.0, ry, INK, elem_sw)]
    else:
        # объект данных: «документ» с загнутым углом
        fold = 0.30 * min(sw, shh)
        out = ['<path d="M%.2f %.2fH%.2fL%.2f %.2fV%.2fH%.2fZ" '
               'fill="#FFFFFF" stroke="%s" stroke-width="%.2f" '
               'stroke-linejoin="round"/>'
               % (sx, sy, sx + sw - fold, sx + sw, sy + fold, sy + shh, sx,
                  INK, elem_sw),
               '<path d="M%.2f %.2fV%.2fH%.2f" fill="none" stroke="%s" '
               'stroke-width="%.2f"/>'
               % (sx + sw - fold, sy, sy + fold, sx + sw, INK,
                  elem_sw * 0.85)]
    lb = art.get('label')
    if lb and lb.get('text'):
        lx, ly = fx + lb['dx'] * s, fy + lb['dy'] * s
        lw, lh = lb['w'] * s, lb['h'] * s
        font, lines = fit_text(lb['text'], max(1.0, lw), max(1.0, lh))
        out.append(text_block(lines, font, lx + lw / 2.0, ly, lh,
                              anchor='middle'))
    return ''.join(out)
