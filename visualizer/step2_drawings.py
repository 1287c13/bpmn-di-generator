"""Чертежи модели сетки (шаг 2): 4 квадратных листа 1200×1200, ч/б графика.

Без шапки и без легенды внизу: пояснения — сносками у выносок (пузырёк
с номером + текст + линия к элементу), общая подпись — по центру снизу.

Лист 1 — сеть: роли × шаги (фрагмент шагов 1…6).
Лист 2 — ячейка 1-го уровня: подсеть ветвей, диагональ, коридоры ветки.
Лист 3 — внутренняя ячейка задачи: резервы и выход линий.
Лист 4 — вложенность уровней (сборка).
"""
import tempfile
from pathlib import Path
from html import escape

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'docs' / 'images'
WORK = Path(tempfile.gettempdir()) / 'bpmn-layout-viz' / 'step2-drawings'
W, H, DPR = 1200, 1200, 2

INK = '#111111'
GREY = '#4F4F4F'
AUX = '#7C7C7C'
FILL_L = '#E7E7E7'
FILL_XL = '#F3F3F3'


def esc(s):
    return escape(str(s))


def t(x, y, s, size=14, fill=INK, anchor='start', weight='400',
      center=False):
    a = ('x="%.1f" y="%.1f" font-family="Segoe UI, Arial, sans-serif" '
         'font-size="%.1f" fill="%s" text-anchor="%s" font-weight="%s"'
         % (x, y, size, fill, anchor, weight))
    if center:
        a += ' dominant-baseline="central"'
    return '<text %s>%s</text>' % (a, esc(s))


def r(x, y, w, h, fill='none', stroke=INK, sw=1.0, rx=0.0, dash=None):
    a = ('x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="%s" '
         'stroke="%s" stroke-width="%.2f"' % (x, y, w, h, fill, stroke, sw))
    if rx:
        a += ' rx="%.1f"' % rx
    if dash:
        a += ' stroke-dasharray="%s"' % dash
    return '<rect %s/>' % a


def ln(x1, y1, x2, y2, stroke=INK, sw=1.0, dash=None):
    a = ('x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" '
         'stroke-width="%.2f"' % (x1, y1, x2, y2, stroke, sw))
    if dash:
        a += ' stroke-dasharray="%s"' % dash
    return '<line %s/>' % a


def circ(cx, cy, rad, fill='none', stroke=INK, sw=1.2):
    return ('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="%s" stroke="%s" '
            'stroke-width="%.2f"/>' % (cx, cy, rad, fill, stroke, sw))


def pp(d, stroke=INK, sw=1.4, fill='none', dash=None, marker=None):
    a = ('d="%s" fill="%s" stroke="%s" stroke-width="%.2f" '
         'stroke-linejoin="round"' % (d, fill, stroke, sw))
    if dash:
        a += ' stroke-dasharray="%s"' % dash
    if marker:
        a += ' marker-end="url(#%s)"' % marker
    return '<path %s/>' % a


def ahead(x, y, dx, dy, s=9.0):
    px, py = -dy, dx
    bx, by = x - dx * s, y - dy * s
    return ('<path d="M %.1f %.1f L %.1f %.1f L %.1f %.1f z" fill="%s"/>'
            % (x, y, bx + px * s * 0.42, by + py * s * 0.42,
               bx - px * s * 0.42, by - py * s * 0.42, INK))


def mid_label(x, y, s, size=13, weight='400', fill=INK):
    w = 0.60 * size * len(s) + 10
    return (r(x - w / 2, y - size * 0.82, w, size * 1.30, fill='#FFFFFF',
              stroke='none', sw=0) +
            t(x, y, s, size, fill, 'middle', weight))


def dim_h(x1, x2, y, s, size=13, ticks=True):
    out = []
    if ticks:
        out.append(ln(x1, y - 9, x1, y + 4, AUX, 0.8))
        out.append(ln(x2, y - 9, x2, y + 4, AUX, 0.8))
    out.append(ln(x1 + 5, y, x2 - 5, y, INK, 0.9))
    out.append(ahead(x1 + 1, y, -1, 0))
    out.append(ahead(x2 - 1, y, 1, 0))
    out.append(mid_label((x1 + x2) / 2, y - 7, s, size))
    return ''.join(out)


def dim_v(y1, y2, x, s, size=13, ticks=True, label_y=None):
    out = []
    if ticks:
        out.append(ln(x - 9, y1, x + 4, y1, AUX, 0.8))
        out.append(ln(x - 9, y2, x + 4, y2, AUX, 0.8))
    out.append(ln(x, y1 + 5, x, y2 - 5, INK, 0.9))
    out.append(ahead(x, y1 + 1, 0, -1))
    out.append(ahead(x, y2 - 1, 0, 1))
    ly = (y1 + y2) / 2 if label_y is None else label_y
    out.append(mid_label(x, ly + 4, s, size))
    return ''.join(out)


BRANCH, STEP = '3', '5'


def task_full(x, y, w, h, rx=None, sw=2.0, br=9.0, dx=None, size=None):
    """Задача: скруглённый прямоугольник; шильдики (ветка/шаг) — ВНУТРИ."""
    rx = rx if rx is not None else max(4.0, 0.16 * min(w, h))
    dx = dx if dx is not None else br * 1.15
    size = size if size is not None else br * 1.18
    out = [r(x, y, w, h, fill='#FFFFFF', rx=rx, sw=sw)]
    cx, cy = x + w / 2, y + 5 + br
    out.append(circ(cx - dx, cy, br, fill='#FFFFFF', stroke=INK, sw=1.5))
    out.append(t(cx - dx, cy, BRANCH, size, INK, 'middle', '700',
                 center=True))
    out.append(circ(cx + dx, cy, br, fill=INK, stroke=INK, sw=1))
    out.append(t(cx + dx, cy, STEP, size, '#FFFFFF', 'middle', '700',
                 center=True))
    return ''.join(out)


def note(num, bx, by, tx, ty, text, size=13.0):
    """Сноска: пузырёк с номером + текст рядом + линия-выноска к точке."""
    out = [ln(bx, by, tx, ty, INK, 0.9),
           circ(tx, ty, 2.4, fill=INK, stroke='none'),
           circ(bx, by, 12, fill='#FFFFFF', stroke=INK, sw=1.4),
           t(bx, by, str(num), 14.5, INK, 'middle', '700', center=True)]
    if text:
        out.append(t(bx + 20, by, text, size, INK, 'start', '400',
                     center=True))
    return ''.join(out)


def caption(num, name, subtitle):
    """Нижние подписи-легенды на листах не рисуем: текст идёт в статью.

    (Шапка/легенда были убраны раньше; здесь оставлены только данные,
    если понадобится вернуть подпись — True.)
    """
    if False:
        lines = list(subtitle) if isinstance(subtitle, (list, tuple)) \
            else [subtitle]
        out = []
        for i, line in enumerate(reversed(lines)):
            out.append(t(W / 2, H - 34 - i * 21, line, 14.0, GREY,
                         'middle'))
        name_y = H - 34 - (len(lines) - 1) * 21 - 30
        out.append(t(W / 2, name_y, 'Рис. %d. %s' % (num, name), 20, INK,
                     'middle', '700'))
        return ''.join(out)
    return ''


def defs_svg():
    return ('<defs>'
            '<pattern id="pCorr" width="7" height="7" '
            'patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
            '<line x1="0" y1="0" x2="0" y2="7" stroke="#585858" '
            'stroke-width="1.4"/></pattern>'
            '<pattern id="pLine" width="5.4" height="5.4" '
            'patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">'
            '<line x1="0" y1="0" x2="0" y2="5.4" stroke="#484848" '
            'stroke-width="1.5"/></pattern>'
            '<pattern id="pArt" width="12" height="12" '
            'patternUnits="userSpaceOnUse">'
            '<circle cx="3.2" cy="3.2" r="1.35" fill="#4f4f4f"/>'
            '<circle cx="9.2" cy="9.2" r="1.35" fill="#4f4f4f"/></pattern>'
            '<marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" '
            'markerWidth="6.5" markerHeight="6.5" orient="auto">'
            '<path d="M0,0 L10,5 L0,10 z" fill="#111111"/></marker>'
            '</defs>')


def svg_doc(content):
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
            'viewBox="0 0 %d %d">%s<rect x="0" y="0" width="%d" height="%d" '
            'fill="#FFFFFF" stroke="none"/>%s</svg>'
            % (W, H, W, H, defs_svg(), W, H, content))


# --- Рис. 1. Сеть: роли × шаги (фрагмент 1…6) ---------------------------------

def drawing_net():
    out = []
    x0, y0 = 110.0, 170.0
    cw, rh, ncol, nrow = 124.0, 210.0, 6, 3
    x1, y1 = x0 + cw * ncol, y0 + rh * nrow       # 854, 845
    out.append(r(x0 + 4 * cw, y0, cw, rh * nrow, fill=FILL_XL,
                 stroke='none', sw=0))
    # выбранная строка (роль 2) — та же светлая заливка, что и столбец
    out.append(r(x0, y0 + 1 * rh, cw * ncol, rh, fill=FILL_XL,
                 stroke='none', sw=0))
    for i in range(nrow + 1):
        out.append(ln(x0, y0 + i * rh, x1, y0 + i * rh, INK, 1.9))
    for j in range(1, ncol):
        out.append(ln(x0 + j * cw, y0, x0 + j * cw, y1, AUX, 0.85, '4 3'))
    out.append(ln(x0, y0, x0, y1, INK, 1.9))
    out.append(ln(x1, y0, x1, y1, INK, 1.9))
    cx0, cy0 = x0 + 4 * cw, y0 + 1 * rh
    out.append(r(cx0, cy0, cw, rh, fill='#DEDEDE', stroke=INK, sw=2.4))
    for i in range(nrow):
        yc = y0 + (i + 0.5) * rh
        ch = (i == 1)
        out.append(t(x0 - 14, yc, 'роль %d' % (i + 1), 16 if ch else 14,
                     INK if ch else GREY, 'end',
                     '700' if ch else '400', center=True))
    for j in range(ncol):
        xc = x0 + (j + 0.5) * cw
        ch = (j == 4)
        out.append(t(xc, y0 - 24, 'шаг 5' if ch else str(j + 1),
                     15 if ch else 13, INK if ch else GREY, 'middle',
                     '700' if ch else '400'))
    # сноски справа (порядок — по высоте цели, чтобы линии не пересекались)
    bx = 890.0
    out.append(note(2, bx, 300, cx0 + cw / 2, y0 + 22,
                    'шаг — столбец сетки (s)'))
    out.append(note(1, bx, 560, cx0 + cw - 8, cy0 + 24,
                    'ячейка 1-го уровня: (шаг s, роль r)'))
    out.append(note(3, bx, 800, x1 - 8, cy0 + rh / 2,
                    'роль — строка сетки (r)'))
    out.append(caption(1, 'Сеть: роли × шаги',
                       'верхний уровень модели: сеть собирается как '
                       'произведение ролей (строки) и шагов (столбцы); '
                       'пересечение — ячейка 1-го уровня'))
    return ''.join(out)


# --- Рис. 2. Ячейка 1-го уровня: подсеть ветвей --------------------------------

def drawing_subnet():
    out = []
    n, b = 6, 3
    sc = 130.0
    cs = sc * n
    x0, y0 = 60.0, 140.0
    x1, y1 = x0 + cs, y0 + cs                 # 788, 878
    for i in range(n):                        # диагональ подсети
        out.append(r(x0 + i * sc, y0 + i * sc, sc, sc, fill=FILL_L,
                     stroke='none', sw=0))
    out.append(r(x0, y0 + (b - 1) * sc, cs, sc, fill='url(#pCorr)',
                 stroke='none', sw=0))
    out.append(r(x0 + (b - 1) * sc, y0, sc, cs, fill='url(#pCorr)',
                 stroke='none', sw=0))
    for j in range(1, n):
        out.append(ln(x0 + j * sc, y0, x0 + j * sc, y1, AUX, 0.8))
        out.append(ln(x0, y0 + j * sc, x1, y0 + j * sc, AUX, 0.8))
    out.append(r(x0, y0, cs, cs, stroke=INK, sw=2.0))
    for i in range(n):
        ch = (i + 1 == b)
        out.append(t(x0 + (i + 0.5) * sc, y0 - 22, str(i + 1),
                     15 if ch else 13, INK if ch else GREY, 'middle',
                     '700' if ch else '400'))
        out.append(t(x0 - 18, y0 + (i + 0.5) * sc, str(i + 1),
                     15 if ch else 13, INK if ch else GREY, 'end',
                     '700' if ch else '400', center=True))
        out.append(t(x0 + i * sc + 10, y0 + i * sc + 18,
                     '%d,%d' % (i + 1, i + 1), 11.5, AUX))
    sx, sy = x0 + (b - 1) * sc, y0 + (b - 1) * sc
    out.append(r(sx, sy, sc, sc, stroke=INK, sw=2.4))
    tw, th = 72.0, 52.0
    tcx, tcy = sx + sc / 2, sy + sc / 2
    out.append(task_full(tcx - tw / 2, tcy - th / 2 + 3, tw, th,
                         rx=8, sw=2.0, br=9.0))
    out.append(dim_h(x0, x1, 72, 'n = 6 веток (подсеть n × n)'))
    out.append(dim_h(x0, x0 + (b - 0.5) * sc, y1 + 30, 'ветка 3'))
    bx = 880.0
    out.append(note(3, bx, 260, x0 + (b - 0.5) * sc, y0 - 10,
                    'номера веток по осям подсети (1…n)'))
    out.append(note(1, bx, 430, sx + sc - 10, sy + 10,
                    'диагональ: слот ветки 3 — ячейка (3, 3)'))
    out.append(note(2, bx, 620, x0 + 4.6 * sc, y0 + 2.5 * sc,
                    'коридоры ветки 3 — строка 3 и столбец 3'))
    out.append(caption(2, 'Ячейка 1-го уровня: подсеть ветвей',
                       'внутри ячейки — матрица n × n по числу веток; слот '
                       'ветки 3 стоит на диагонали (3, 3); коридоры ветки 3 — '
                       'строка 3 и столбец 3'))
    return ''.join(out)


# --- Рис. 3. Внутренняя ячейка задачи -----------------------------------------

def _bracket(cx, cy, hw, hh, sw=2.2):
    return pp('M %.1f %.1f H %.1f V %.1f H %.1f'
              % (cx + hw, cy - hh, cx - hw, cy + hh, cx + hw),
              stroke=GREY, sw=sw)


def task_cell_elems(x1c, y1c, C):
    """Содержимое ячейки задачи: резервы, конфликтные квадраты, линии."""
    out = []
    x2c, y2c = x1c + C, y1c + C
    k = C / 220.0
    R, Lb = 30.0 * k, 26.0 * k
    xin1, xin2 = x1c + R, x2c - R
    yin1, yin2 = y1c + R, y2c - R
    ey1, ey2 = yin1 + Lb, yin2 - Lb
    ecy = (ey1 + ey2) / 2
    cx = (x1c + x2c) / 2
    # кольцо артефактов: сплошной периметр, разреженный горошек
    for rx, ry, rw, rh in ((x1c, y1c, C, R), (x1c, y2c - R, C, R),
                           (x1c, y1c, R, C), (x2c - R, y1c, R, C)):
        out.append(r(rx, ry, rw, rh, fill='url(#pArt)', stroke='none', sw=0))
    # резерв линий: полосы сообщений/ассоциаций над/под элементом
    out.append(r(xin1, yin1, xin2 - xin1, Lb, fill='url(#pLine)',
                 stroke='none', sw=0))
    out.append(r(xin1, ey2, xin2 - xin1, Lb, fill='url(#pLine)',
                 stroke='none', sw=0))
    # конфликтные квадраты: продолжение полос в кольцо артефактов
    # (штриховка поверх горошка) — по два в каждом углу ячейки
    for bx, by in ((x1c, yin1), (xin2, yin1), (x1c, ey2), (xin2, ey2)):
        out.append(r(bx, by, R, Lb, fill='url(#pLine)', stroke='none', sw=0))
    for bx, by in ((xin1, y1c), (xin2 - Lb, y1c),
                   (xin1, y2c - R), (xin2 - Lb, y2c - R)):
        out.append(r(bx, by, Lb, R, fill='url(#pLine)', stroke='none', sw=0))
    # резерв элемента и задача (занимает весь резерв; шильдики внутри)
    out.append(task_full(xin1, ey1, xin2 - xin1, ey2 - ey1,
                         rx=C * 0.04, sw=2.6, br=C * 0.05))
    # артефакт снизу — вне конфликтных зон, в свободной части кольца
    hw, hh = 10.0 * k, 9.0 * k
    ax = x1c + 0.35 * C
    ay = y2c - R / 2
    out.append(_bracket(ax, ay, hw, hh))
    # линии (модель линий — правка по разметке пользователя от 19.12.2026,
    # см. readme «Шаг 2» и pseudocode 2c):
    #   sequence flow — строго прямо, из середины стороны элемента: слева и
    #     сверху — вход (стрелка у элемента), справа и снизу — выход;
    #   message flow — по резерву линий: полосы над/под элементом идут во
    #     всю ширину ячейки (выходы влево/вправо за боковые края), а по
    #     створам конфликтных зон над концами элемента — выходы вверх/вниз
    #     за верхний и нижний край; вход — теми же путями (показан в верхнем
    #     левом и нижнем правом створах);
    #   association — по прямой к артефакту.
    outm = 0.06 * C
    band_t = yin1 + Lb / 2
    band_b = ey2 + Lb / 2
    stub_l = xin1 + Lb / 2
    stub_r = xin2 - Lb / 2
    # sequence flow: вход слева и сверху, выход справа и снизу
    out.append(ln(x1c - outm, ecy, xin1, ecy, INK, 2.0) +
               ahead(xin1, ecy, 1, 0))
    out.append(ln(xin2, ecy, x2c + outm, ecy, INK, 2.0) +
               ahead(x2c + outm, ecy, 1, 0))
    out.append(ln(cx, y1c - outm, cx, ey1, INK, 2.0) +
               ahead(cx, ey1, 0, 1))
    out.append(ln(cx, ey2, cx, y2c + outm, INK, 2.0) +
               ahead(cx, y2c + outm, 0, 1))
    # message flow: полосы резерва линий — во всю ширину ячейки, выходы
    # влево/вправо за боковые края
    for band_y in (band_t, band_b):
        out.append(ln(x1c - outm, band_y, x2c + outm, band_y, INK, 2.0,
                      '9 6') +
                   ahead(x1c - outm, band_y, -1, 0) +
                   ahead(x2c + outm, band_y, 1, 0))
    # створы конфликтных зон: вход сверху слева, выход вверх справа,
    # выход вниз слева, вход снизу справа
    out.append(ln(stub_l, y1c - outm, stub_l, ey1, INK, 2.0, '9 6') +
               ahead(stub_l, ey1, 0, 1))
    out.append(ln(stub_r, ey1, stub_r, y1c - outm, INK, 2.0, '9 6') +
               ahead(stub_r, y1c - outm, 0, -1))
    out.append(ln(stub_l, ey2, stub_l, y2c + outm, INK, 2.0, '9 6') +
               ahead(stub_l, y2c + outm, 0, 1))
    out.append(ln(stub_r, y2c + outm, stub_r, ey2, INK, 2.0, '9 6') +
               ahead(stub_r, ey2, 0, -1))
    # association к артефакту — по прямой
    out.append(ln(ax, ey2, ax, ay - hh - 3, INK, 1.8, '2.5 5'))
    return out, dict(x1c=x1c, y1c=y1c, C=C, x2c=x2c, y2c=y2c, R=R, Lb=Lb,
                     xin1=xin1, xin2=xin2, yin1=yin1, yin2=yin2,
                     ey1=ey1, ey2=ey2, ecy=ecy, cx=cx, ax=ax, ay=ay,
                     band_t=band_t, band_b=band_b, stub_l=stub_l,
                     stub_r=stub_r, outm=outm)


def drawing_task_cell():
    x1c, y1c, C = 170.0, 180.0, 600.0
    elems, g = task_cell_elems(x1c, y1c, C)
    out = list(elems)
    bx = 880.0
    out.append(note(2, bx, 240, g['stub_r'] + 18, g['band_t'],
                    'резерв линий — сообщения и ассоциации'))
    out.append(note(1, bx, 380, g['xin1'] + 48, g['ey1'] + 138,
                    'резерв элемента — контент задачи'))
    out.append(note(4, bx, 520, g['x2c'] + 0.035 * C, g['ecy'],
                    'sequence flow — прямо, из центра стороны'))
    out.append(note(3, bx, 660, g['x2c'] - g['R'] / 3, g['ecy'],
                    'резерв артефактов — сплошной периметр'))
    out.append(note(6, bx, 790, g['ax'], g['ey2'] + 44,
                    'association — по прямой к артефакту'))
    out.append(note(5, bx, 900, g['stub_r'] + 2, g['y2c'] + 10,
                    'message flow — по резерву линий'))
    out.append(caption(3, 'Внутренняя ячейка задачи', [
        'диагональный слот (b, b) изнутри: периметр — резерв артефактов, '
        'полосы над/под элементом — резерв линий (сообщения и ассоциации), '
        'центр — контент задачи',
        'в углах — конфликтные зоны: продолжение полос линий в кольцо '
        'артефактов (штриховка поверх горошка); артефакты туда не ставятся',
    ]))
    return ''.join(out)


# --- Рис. 4. Вложенность уровней ----------------------------------------------

def drawing_assembly():
    out = []
    # уровень 1: мини-сеть (6 шагов × 3 роли)
    ax, ay, acw, arh = 70.0, 110.0, 56.0, 84.0
    a1x, a1y = ax + 6 * acw, ay + 3 * arh          # 406, 362
    out.append(r(ax + 4 * acw, ay, acw, 3 * arh, fill=FILL_XL,
                 stroke='none', sw=0))
    for i in range(4):
        out.append(ln(ax, ay + i * arh, a1x, ay + i * arh, INK, 1.6))
    for j in range(1, 6):
        out.append(ln(ax + j * acw, ay, ax + j * acw, a1y, AUX, 0.8, '4 3'))
    out.append(ln(ax, ay, ax, a1y, INK, 1.6))
    out.append(ln(a1x, ay, a1x, a1y, INK, 1.6))
    out.append(r(ax + 4 * acw, ay + arh, acw, arh, fill='#DEDEDE',
                 stroke=INK, sw=2.2))
    for j in range(6):
        out.append(t(ax + (j + 0.5) * acw, ay - 12, str(j + 1), 11.5,
                     INK if j == 4 else GREY, 'middle',
                     '700' if j == 4 else '400'))
    # уровень 2: подсеть 6×6
    bx0, by0, bsc = 520.0, 300.0, 54.0
    bcs = bsc * 6                                  # 324
    b1x, b1y = bx0 + bcs, by0 + bcs                # 844, 624
    for i in range(6):
        out.append(r(bx0 + i * bsc, by0 + i * bsc, bsc, bsc, fill=FILL_L,
                     stroke='none', sw=0))
    out.append(r(bx0, by0 + 2 * bsc, bcs, bsc, fill='url(#pCorr)',
                 stroke='none', sw=0))
    out.append(r(bx0 + 2 * bsc, by0, bsc, bcs, fill='url(#pCorr)',
                 stroke='none', sw=0))
    for j in range(1, 6):
        out.append(ln(bx0 + j * bsc, by0, bx0 + j * bsc, b1y, AUX, 0.7))
        out.append(ln(bx0, by0 + j * bsc, b1x, by0 + j * bsc, AUX, 0.7))
    out.append(r(bx0, by0, bcs, bcs, stroke=INK, sw=1.8))
    sbx, sby = bx0 + 2 * bsc, by0 + 2 * bsc       # 628, 408
    out.append(r(sbx, sby, bsc, bsc, stroke=INK, sw=2.2))
    out.append(r(sbx + 7, sby + 10, bsc - 14, bsc - 22, fill='#FFFFFF',
                 rx=5, sw=1.8))
    # уровень 3: ячейка задачи — тот же рендер, что на Рис. 3
    cx0, cy0, cside = 790.0, 700.0, 240.0
    c1x, c1y = cx0 + cside, cy0 + cside            # 1030, 940
    ccx = (cx0 + c1x) / 2
    elems, _cg = task_cell_elems(cx0, cy0, cside)
    out.extend(elems)
    # проекционные линии
    out.append(ln(ax + 5 * acw, ay + arh, bx0, by0, AUX, 0.9, '5 4'))
    out.append(ln(ax + 5 * acw, ay + 2 * arh, bx0, b1y, AUX, 0.9, '5 4'))
    out.append(ln(sbx + bsc, sby, cx0, cy0, AUX, 0.9, '5 4'))
    out.append(ln(sbx + bsc, sby + bsc, cx0, c1y, AUX, 0.9, '5 4'))
    # подписи уровней
    for xc, yc, name_, sub in (
            ((ax + a1x) / 2, 400, 'Уровень 1 — сеть',
             ['шаги (столбцы) × роли (строки)']),
            (580, 658, 'Уровень 2 — подсеть ветвей',
             ['слот ветки 3 — на диагонали (3, 3),',
              'штрихованные коридоры — выделены',
              'по всей сети для линий тока ветки 3']),
            (ccx, 1004, 'Уровень 3 — ячейка задачи',
             ['резервы: артефакты · линии · контент'])):
        out.append(t(xc, yc, name_, 15.5, INK, 'middle', '700'))
        for li, line in enumerate(sub):
            out.append(t(xc, yc + 20 + li * 18, line, 12.5, GREY, 'middle'))
    out.append(caption(4, 'Вложенность уровней сетки',
                       'каждый следующий уровень — устройство одной ячейки '
                       'предыдущего: сеть → ячейка (шаг, роль) → подсеть '
                       'ветвей → слот (b, b) → резервы задачи'))
    return ''.join(out)


# --- рендер ------------------------------------------------------------------

PAGE = ('<!DOCTYPE html><html><head><meta charset="utf-8"><style>'
        'html,body{margin:0;padding:0;background:#fff;overflow:hidden}'
        '</style></head><body><div id="root"></div></body></html>')

WAIT = ('const done = arguments[arguments.length - 1];'
        'requestAnimationFrame(function () { requestAnimationFrame(done); });')


def tight_square(im, pad=12, square=True):
    """Обрезка по содержимому (без белых полей); square — добить до квадрата."""
    from PIL import ImageChops
    bg = Image.new('RGB', im.size, (255, 255, 255))
    diff = ImageChops.difference(im.convert('RGB'), bg).convert('L')
    mask = diff.point(lambda v: 255 if v > 10 else 0)
    box = mask.getbbox()
    if not box:
        return im
    l, t, rr, bb = box
    l = max(0, l - pad)
    t = max(0, t - pad)
    rr = min(im.width, rr + pad)
    bb = min(im.height, bb + pad)
    crop = im.crop((l, t, rr, bb))
    if not square:
        return crop
    side = max(crop.width, crop.height)
    canvas = Image.new('RGB', (side, side), (255, 255, 255))
    canvas.paste(crop, ((side - crop.width) // 2,
                        (side - crop.height) // 2))
    return canvas


def render():
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    page = WORK / 'drawings.html'
    page.write_text(PAGE, encoding='utf-8')
    items = [
        ('step-02-grid-1-network', drawing_net()),
        ('step-02-grid-2-subnet', drawing_subnet()),
        ('step-02-grid-3-task-cell', drawing_task_cell()),
        ('step-02-grid-4-assembly', drawing_assembly()),
    ]
    opts = Options()
    opts.add_argument('--headless=new')
    opts.add_argument('--disable-gpu')
    opts.add_argument('--hide-scrollbars')
    opts.add_argument('--force-device-scale-factor=%d' % DPR)
    opts.add_argument('--window-size=%d,%d' % (W + 80, H + 300))
    d = webdriver.Chrome(options=opts)
    try:
        d.set_window_size(W + 80, H + 300)
        d.get(page.as_uri())
        for name, content in items:
            d.execute_script(
                'document.getElementById("root").innerHTML = arguments[0];',
                svg_doc(content))
            d.execute_async_script(WAIT)
            raw = WORK / (name + '-raw.png')
            d.save_screenshot(str(raw))
            im = Image.open(raw).crop((0, 0, W * DPR, H * DPR))
            im = im.resize((W, H), Image.LANCZOS)
            im = tight_square(im, square=(not name.endswith('1-network')))
            im.save(OUT / (name + '.png'))
            print('drawing:', OUT / (name + '.png'), im.size)
    finally:
        d.quit()


if __name__ == '__main__':
    render()
