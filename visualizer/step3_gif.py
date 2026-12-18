"""Шаг 3: размеры элементов и размещение их в сети — GIF на examples/1.

Сетка — модель шага 2: сеть (столбцы «шаг × ветка» × строки «роль × ветка»).
В сетку по одной ставятся элементы процесса: постановка расширяет столбец и
строку ветки (коридоры) до резерва элемента, сетка плавно пересчитывается.
Габарит элемента — форма вместе с внешней подписью (DI), симметричный
относительно формы: подпись входит в резерв элемента и в размер ячейки и
рисуется с элементом, а сам элемент (форма) стоит ровно в центре ячейки.
Размеры — заглушки из DI-слоя (TODO см. bmlab/grid3.py).
Кадры ч/б; стрелки — следующий шаг.
"""
import os
import shutil
import sys
import tempfile
from html import escape
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bmlab import grid3
from bmlab.gifs import prepare_frames, save_gif
from bmlab.model import Diagram

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))   # visualizer
REPO_ROOT = os.path.dirname(SCRIPT_DIR)                   # корень репозитория
EX1 = os.path.join(REPO_ROOT, 'examples', '1', '1.bpmn')
IMAGES = os.path.join(REPO_ROOT, 'docs', 'images')
WORK = Path(tempfile.gettempdir()) / 'bpmn-layout-viz' / 'step3'
FRAMES = WORK / 'frames'

FW = 1200                       # ширина кадра GIF, px
PNG_FW = 2400                   # ширина финального PNG (2x от кадра GIF), px
MARGIN = 22.0                   # поля кадра, px
DPR = 2                         # рендер в 2x и уменьшение (сглаживание)
INTERP = 3                      # кадров интерполяции на одну постановку
START_HOLD, MOVE, HOLD, END_HOLD = 1500, 120, 450, 2200   # мс

INK = '#111111'
NETWORK = '#3E3E3E'             # основная сеть (границы шагов/ролей) — ярче
NETWORK_SW = 0.50
SUBNET = '#A6A6A6'              # подсеть ветвей — тоньше и светлее
SUBNET_SW = 0.28
BORDER_SW = 0.85                # рамка сетки
ELEM_SW = 1.15                  # контур элемента
LABEL_MIN_FONT = 7.0            # нижний предел шрифта подписи в кадре, px

GIF_NAME = 'step-03-grid-placement.gif'
PNG_NAME = 'step-03-grid-placement.png'


def shape_svg(tag, x, y, w, h, k=1.0):
    """Форма элемента в кадре (ч/б): контур по типу BPMN, заливка белая.

    k — масштаб штрихов (1.0 — кадр GIF; 2.0 — увеличенный финальный PNG).
    """
    cx, cy = x + w / 2, y + h / 2
    elem_sw = ELEM_SW * k
    if tag in ('startEvent', 'endEvent'):
        sw = (2.5 if tag == 'endEvent' else ELEM_SW) * k
        return ('<circle cx="%.2f" cy="%.2f" r="%.2f" fill="#FFFFFF" '
                'stroke="%s" stroke-width="%.2f"/>'
                % (cx, cy, min(w, h) / 2, INK, sw))
    if 'Gateway' in tag:
        pts = '%.2f,%.2f %.2f,%.2f %.2f,%.2f %.2f,%.2f' % (
            cx, y, x + w, cy, cx, y + h, x, cy)
        out = ['<polygon points="%s" fill="#FFFFFF" stroke="%s" '
               'stroke-width="%.2f"/>' % (pts, INK, elem_sw)]
        if 'exclusive' in tag:
            q = 0.27 * min(w, h)
            out.append('<path d="M%.2f %.2fL%.2f %.2fM%.2f %.2fL%.2f %.2f" '
                       'fill="none" stroke="%s" stroke-width="%.2f"/>'
                       % (cx - q, cy - q, cx + q, cy + q,
                          cx - q, cy + q, cx + q, cy - q, INK, elem_sw * 0.9))
        return ''.join(out)
    rx = min(6.0, 0.16 * min(w, h))
    out = ['<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" rx="%.2f" '
           'fill="#FFFFFF" stroke="%s" stroke-width="%.2f"/>'
           % (x, y, w, h, rx, INK, elem_sw)]
    if tag == 'subProcess':
        m = max(7.0, min(13.0, 0.12 * h)) * k   # маркер «+» внизу по центру
        bx, by = cx - m / 2, y + h - m - 1.5 * k
        out.append('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" '
                   'fill="#FFFFFF" stroke="%s" stroke-width="%.2f"/>'
                   % (bx, by, m, m, INK, 0.9 * k))
        out.append('<path d="M%.2f %.2fH%.2fM%.2f %.2fV%.2f" fill="none" '
                   'stroke="%s" stroke-width="%.2f"/>'
                   % (bx + 2.2 * k, by + m / 2, bx + m - 2.2 * k,
                      bx + m / 2, by + 2.2 * k, by + m - 2.2 * k, INK,
                      0.9 * k))
    return ''.join(out)


def element_svg(it, cx, cy, s, k=1.0):
    """Элемент целиком (габарит: форма + внешняя подпись) по центру (cx, cy).

    Габарит симметричен относительно формы, поэтому центр габарита (cx, cy)
    — это и центр формы: элемент центрирован по собственной геометрии.
    Подпись рисуется там, где задана в DI (относительно формы), и входит в
    габарит, по которому считается ячейка. k — масштаб штрихов/шрифтов.
    """
    fx = cx - it['w'] * s / 2
    fy = cy - it['h'] * s / 2
    sh = it['shape']
    parts = [shape_svg(it['tag'], fx + sh['dx'] * s, fy + sh['dy'] * s,
                       sh['w'] * s, sh['h'] * s, k)]
    lb = it.get('label')
    if lb:
        lx, ly = fx + lb['dx'] * s, fy + lb['dy'] * s
        lw, lh = lb['w'] * s, lb['h'] * s
        fs = max(lh * 0.80, LABEL_MIN_FONT * k)   # в кадре — читаемо, не пыль
        parts.append(
            '<text x="%.2f" y="%.2f" font-family="Segoe UI, Arial, '
            'sans-serif" font-size="%.2f" fill="%s" text-anchor="middle" '
            'dominant-baseline="central">%s</text>'
            % (lx + lw / 2, ly + lh / 2, fs, INK, escape(lb['text'])))
    return ''.join(parts)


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


def artifact_svg(art, fx, fy, s, k=1.0):
    """Артефакт в кадре (ч/б): сноска (скобка + текст) или объект данных.

    fx, fy — левый верхний угол габарита артефакта (в кольце резерва
    артефактов ячейки); габарит включает собственную подпись артефакта.
    k — масштаб штрихов (1.0 — GIF, 2.0 — увеличенный финальный PNG).
    """
    sh = art['shape']
    sx, sy = fx + sh['dx'] * s, fy + sh['dy'] * s
    sw, shh = sh['w'] * s, sh['h'] * s
    elem_sw = ELEM_SW * k
    if art['tag'] == 'textAnnotation':
        # сноска: скобка «[» (открыта вправо), внутри — текст сноски
        out = ['<path d="M%.2f %.2fH%.2fV%.2fH%.2f" fill="none" stroke="%s" '
               'stroke-width="%.2f"/>'
               % (sx + sw, sy, sx, sy + shh, sx + sw, INK, elem_sw)]
        text = (art.get('text') or '').strip()
        if text:
            font, lines = fit_text(text, max(1.0, sw - 5.0 * k),
                                   max(1.0, shh - 3.0 * k))
            out.append(text_block(lines, font, sx + 2.5 * k, sy, shh))
        return ''.join(out)
    # объект данных: «документ» с загнутым углом + подпись под ним
    fold = 0.30 * min(sw, shh)
    out = ['<path d="M%.2f %.2fH%.2fL%.2f %.2fV%.2fH%.2fZ" fill="#FFFFFF" '
           'stroke="%s" stroke-width="%.2f" stroke-linejoin="round"/>'
           % (sx, sy, sx + sw - fold, sx + sw, sy + fold, sy + shh, sx,
              INK, elem_sw),
           '<path d="M%.2f %.2fV%.2fH%.2f" fill="none" stroke="%s" '
           'stroke-width="%.2f"/>'
           % (sx + sw - fold, sy, sy + fold, sx + sw, INK, elem_sw * 0.85)]
    lb = art.get('label')
    if lb and lb.get('text'):
        lx, ly = fx + lb['dx'] * s, fy + lb['dy'] * s
        lw, lh = lb['w'] * s, lb['h'] * s
        font, lines = fit_text(lb['text'], max(1.0, lw), max(1.0, lh))
        out.append(text_block(lines, font, lx + lw / 2.0, ly, lh,
                              anchor='middle'))
    return ''.join(out)


def make_plan(grid, items, width=FW, margin=MARGIN):
    """Масштаб/размер кадра по финальной геометрии + слоты элементов.

    width/margin — размер и поля кадра: для GIF — FW/MARGIN, для финального
    PNG — крупнее (PNG_FW); штрихи и шрифты масштабируются k = width / FW.
    """
    widths, heights = list(grid.widths), list(grid.heights)
    for item in grid3.placement_order(items):
        widths, heights = grid3.place(grid, item, widths, heights)
    final_w, final_h = sum(widths), sum(heights)
    scale = (width - 2 * margin) / final_w
    fh = int(round(final_h * scale + 2 * margin))
    slots = {}
    for it in items:
        slots[it['id']] = grid.slot(it['step'], it['branch'], it['role'])
    return {'scale': scale, 'fw': width, 'fh': fh, 'k': width / float(FW),
            'slots': slots, 'n_branches': grid.n_branches,
            'final_w': final_w, 'final_h': final_h}


def svg_frame(state, plan):
    """SVG-кадр: сетка (двух тонов) и размещённые элементы с артефактами."""
    s, fw = plan['scale'], plan['fw']
    fh, k = plan['fh'], plan['k']
    n = plan['n_branches']
    xs = grid3.offsets(state['widths'])
    ys = grid3.offsets(state['heights'])
    W, H = xs[-1], ys[-1]
    ox = (fw - W * s) / 2
    oy = (fh - H * s) / 2

    def X(x):
        return ox + x * s

    def Y(y):
        return oy + y * s

    # границы тайлов (шаг × роль) — основная сеть; внутри тайла — подсеть ветвей
    main, sub = [], []
    for i in range(1, len(xs) - 1):
        d = 'M%.2f %.2fV%.2f' % (X(xs[i]), Y(0), Y(H))
        (main if i % n == 0 else sub).append(d)
    for i in range(1, len(ys) - 1):
        d = 'M%.2f %.2fH%.2f' % (X(0), Y(ys[i]), X(W))
        (main if i % n == 0 else sub).append(d)

    def path(items, color, sw):
        if not items:
            return ''
        return ('<path d="%s" fill="none" stroke="%s" stroke-width="%.2f"/>'
                % (''.join(items), color, sw))

    parts = [path(sub, SUBNET, SUBNET_SW * k),
             path(main, NETWORK, NETWORK_SW * k)]
    parts.append('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" '
                 'fill="none" stroke="%s" stroke-width="%.2f"/>'
                 % (X(0), Y(0), W * s, H * s, INK, BORDER_SW * k))
    for it in state['placed']:
        ci, ri = plan['slots'][it['id']]
        x0, x1 = xs[ci], xs[ci + 1]
        y0, y1 = ys[ri], ys[ri + 1]
        parts.append(element_svg(it, X((x0 + x1) / 2), Y((y0 + y1) / 2), s, k))
        # артефакты элемента — в кольце резерва артефактов его ячейки
        for place in grid3.artifact_rects(it, x0, y0, x1 - x0, y1 - y0):
            parts.append(artifact_svg(place['art'], X(place['x']),
                                      Y(place['y']), s, k))
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
            'viewBox="0 0 %d %d"><rect x="0" y="0" width="%d" height="%d" '
            'fill="#FFFFFF"/>%s</svg>'
            % (fw, fh, fw, fh, fw, fh, ''.join(parts)))


def build_states(grid, items):
    """Кадры и их длительности: сетка → постановки элементов → финальный."""
    states = grid3.placement_states(grid, items, interp=INTERP)
    durations = [START_HOLD if i == 0 else (HOLD if st['hold'] else MOVE)
                 for i, st in enumerate(states)]
    durations[-1] += END_HOLD        # финальный кадр держится дольше
    return states, durations


PAGE = ('<!DOCTYPE html><html><head><meta charset="utf-8"><style>'
        'html,body{margin:0;padding:0;background:#fff;overflow:hidden}'
        '</style></head><body><div id="root"></div></body></html>')

WAIT = ('const done = arguments[arguments.length - 1];'
        'requestAnimationFrame(function () { requestAnimationFrame(done); });')


def shoot_frames(svgs, fh, fw=FW, out_dir=None):
    """Снять кадры headless Chrome: SVG → скриншот → уменьшить до 1x.

    fw/fh — размер кадра в px; out_dir — куда сложить PNG-кадры (по умолчанию
    FRAMES; для финального PNG — WORK / 'png').
    """
    from PIL import Image
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    out_dir = Path(out_dir) if out_dir else FRAMES
    WORK.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    page = WORK / 'frame.html'
    page.write_text(PAGE, encoding='utf-8')
    opts = Options()
    opts.add_argument('--headless=new')
    opts.add_argument('--disable-gpu')
    opts.add_argument('--hide-scrollbars')
    opts.add_argument('--force-device-scale-factor=%d' % DPR)
    opts.add_argument('--window-size=%d,%d' % (fw + 80, fh + 300))
    driver = webdriver.Chrome(options=opts)
    paths = []
    try:
        driver.set_window_size(fw + 80, fh + 300)
        driver.get(page.as_uri())
        for i, svg in enumerate(svgs):
            driver.execute_script(
                'document.getElementById("root").innerHTML = arguments[0];',
                svg)
            driver.execute_async_script(WAIT)
            raw = out_dir / ('%03d-raw.png' % i)
            driver.save_screenshot(str(raw))
            im = Image.open(raw)
            im = im.crop((0, 0, fw * DPR, fh * DPR)).resize((fw, fh),
                                                           Image.LANCZOS)
            out = out_dir / ('%03d.png' % i)
            im.save(out)
            im.close()
            raw.unlink()
            paths.append(str(out))
            if i % 10 == 0:
                print('frame %d/%d' % (i + 1, len(svgs)), flush=True)
    finally:
        driver.quit()
    return paths


def probe(grid, items, plan):
    """Печать модели шага 3 (для сверки чисел, без рендера)."""
    print('steps: %d, branches: %d, roles: %d -> columns: %d, rows: %d'
          % (grid.n_steps, grid.n_branches, grid.n_roles,
             len(grid.cols), len(grid.rows)))
    print('final geometry: %.0f x %.0f (scale %.4f, frame %d x %d)'
          % (plan['final_w'], plan['final_h'], plan['scale'], FW, plan['fh']))
    print('%-26s %-16s %2s %2s %2s %6s %6s %5s  %s'
          % ('id', 'tag', 'st', 'br', 'ro', 'w', 'h', 'ring', 'slot cell'))
    for it in grid3.placement_order(items):
        ci, ri = grid.slot(it['step'], it['branch'], it['role'])
        print('%-26s %-16s %2d %2d %2d %6.0f %6.0f %5.0f  col %2d, row %2d'
              % (it['id'], it['tag'], it['step'], it['branch'], it['role'],
                 it['w'], it['h'], it.get('ring', 0), ci + 1, ri + 1))
    for it in grid3.placement_order(items):
        for art in it.get('artifacts', ()):
            print('  artifact %-22s of %-18s %-5s %4.0f x %4.0f  (ring %.0f)'
                  % (art['id'], it['id'],
                     'horiz' if art['horizontal'] else 'vert',
                     art['w'], art['h'], it['ring']))


def main(probe_only=False):
    diagram = Diagram(path=EX1)
    grid, items = grid3.build_network(diagram)
    plan = make_plan(grid, items)
    if probe_only:
        probe(grid, items, plan)
        return
    states, durations = build_states(grid, items)
    svgs = [svg_frame(st, plan) for st in states]
    print('elements:', len(items), 'frames:', len(svgs), flush=True)
    paths = shoot_frames(svgs, plan['fh'])
    frames = prepare_frames(paths, crop=False)
    os.makedirs(IMAGES, exist_ok=True)
    gif = save_gif(frames, os.path.join(IMAGES, GIF_NAME), durations,
                   colors=32)
    # финальный кадр — отдельным PNG в повышенном разрешении (PNG_FW):
    # тот же кадр, но крупнее; штрихи и шрифты масштабируются k = PNG_FW / FW
    kpng = PNG_FW / float(FW)
    hi_plan = make_plan(grid, items, width=PNG_FW, margin=MARGIN * kpng)
    hi_path = shoot_frames([svg_frame(states[-1], hi_plan)], hi_plan['fh'],
                           hi_plan['fw'], WORK / 'png')[0]
    png = os.path.join(IMAGES, PNG_NAME)
    shutil.copyfile(hi_path, png)
    print('gif:', gif)
    print('png:', png, hi_plan['fw'], 'x', hi_plan['fh'])


if __name__ == '__main__':
    main(probe_only='--probe' in sys.argv)
