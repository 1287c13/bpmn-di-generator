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
MARGIN = 22.0                   # поля кадра, px
DPR = 2                         # рендер в 2x и уменьшение (сглаживание)
INTERP = 3                      # кадров интерполяции на одну постановку
START_HOLD, MOVE, HOLD, END_HOLD = 1500, 120, 450, 2200   # мс

INK = '#111111'
GRID = '#8E8E8E'
GRID_SW = 0.32                  # сетка — очень тонкие линии
BORDER_SW = 0.85                # рамка сетки
ELEM_SW = 1.15                  # контур элемента
LABEL_MIN_FONT = 7.0            # нижний предел шрифта подписи в кадре, px

GIF_NAME = 'step-03-grid-placement.gif'
PNG_NAME = 'step-03-grid-placement.png'


def shape_svg(tag, x, y, w, h):
    """Форма элемента в кадре (ч/б): контур по типу BPMN, заливка белая."""
    cx, cy = x + w / 2, y + h / 2
    if tag in ('startEvent', 'endEvent'):
        sw = 2.5 if tag == 'endEvent' else ELEM_SW
        return ('<circle cx="%.2f" cy="%.2f" r="%.2f" fill="#FFFFFF" '
                'stroke="%s" stroke-width="%.2f"/>'
                % (cx, cy, min(w, h) / 2, INK, sw))
    if 'Gateway' in tag:
        pts = '%.2f,%.2f %.2f,%.2f %.2f,%.2f %.2f,%.2f' % (
            cx, y, x + w, cy, cx, y + h, x, cy)
        out = ['<polygon points="%s" fill="#FFFFFF" stroke="%s" '
               'stroke-width="%.2f"/>' % (pts, INK, ELEM_SW)]
        if 'exclusive' in tag:
            k = 0.27 * min(w, h)
            out.append('<path d="M%.2f %.2fL%.2f %.2fM%.2f %.2fL%.2f %.2f" '
                       'fill="none" stroke="%s" stroke-width="%.2f"/>'
                       % (cx - k, cy - k, cx + k, cy + k,
                          cx - k, cy + k, cx + k, cy - k, INK, ELEM_SW * 0.9))
        return ''.join(out)
    rx = min(6.0, 0.16 * min(w, h))
    out = ['<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" rx="%.2f" '
           'fill="#FFFFFF" stroke="%s" stroke-width="%.2f"/>'
           % (x, y, w, h, rx, INK, ELEM_SW)]
    if tag == 'subProcess':
        m = max(7.0, min(13.0, 0.12 * h))       # маркер «+» внизу по центру
        bx, by = cx - m / 2, y + h - m - 1.5
        out.append('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" '
                   'fill="#FFFFFF" stroke="%s" stroke-width="0.9"/>'
                   % (bx, by, m, m, INK))
        out.append('<path d="M%.2f %.2fH%.2fM%.2f %.2fV%.2f" fill="none" '
                   'stroke="%s" stroke-width="0.9"/>'
                   % (bx + 2.2, by + m / 2, bx + m - 2.2,
                      bx + m / 2, by + 2.2, by + m - 2.2, INK))
    return ''.join(out)


def element_svg(it, cx, cy, s):
    """Элемент целиком (габарит: форма + внешняя подпись) по центру (cx, cy).

    Габарит симметричен относительно формы, поэтому центр габарита (cx, cy)
    — это и центр формы: элемент центрирован по собственной геометрии.
    Подпись рисуется там, где задана в DI (относительно формы), и входит в
    габарит, по которому считается ячейка.
    """
    fx = cx - it['w'] * s / 2
    fy = cy - it['h'] * s / 2
    sh = it['shape']
    parts = [shape_svg(it['tag'], fx + sh['dx'] * s, fy + sh['dy'] * s,
                       sh['w'] * s, sh['h'] * s)]
    lb = it.get('label')
    if lb:
        lx, ly = fx + lb['dx'] * s, fy + lb['dy'] * s
        lw, lh = lb['w'] * s, lb['h'] * s
        fs = max(lh * 0.80, LABEL_MIN_FONT)   # в кадре — читаемо, не пыль
        parts.append(
            '<text x="%.2f" y="%.2f" font-family="Segoe UI, Arial, '
            'sans-serif" font-size="%.2f" fill="%s" text-anchor="middle" '
            'dominant-baseline="central">%s</text>'
            % (lx + lw / 2, ly + lh / 2, fs, INK, escape(lb['text'])))
    return ''.join(parts)


def make_plan(grid, items):
    """Масштаб/размер кадра по финальной геометрии + слоты элементов."""
    widths, heights = list(grid.widths), list(grid.heights)
    for item in grid3.placement_order(items):
        widths, heights = grid3.place(grid, item, widths, heights)
    final_w, final_h = sum(widths), sum(heights)
    scale = (FW - 2 * MARGIN) / final_w
    fh = int(round(final_h * scale + 2 * MARGIN))
    slots = {}
    for it in items:
        slots[it['id']] = grid.slot(it['step'], it['branch'], it['role'])
    return {'scale': scale, 'fh': fh, 'slots': slots,
            'final_w': final_w, 'final_h': final_h}


def svg_frame(state, plan):
    """SVG-кадр: тонкая сетка и размещённые элементы (ч/б чертёж)."""
    s, fh = plan['scale'], plan['fh']
    xs = grid3.offsets(state['widths'])
    ys = grid3.offsets(state['heights'])
    W, H = xs[-1], ys[-1]
    ox = (FW - W * s) / 2
    oy = (fh - H * s) / 2

    def X(x):
        return ox + x * s

    def Y(y):
        return oy + y * s

    parts = []
    v = ''.join('M%.2f %.2fV%.2f' % (X(x), Y(0), Y(H)) for x in xs[1:-1])
    h = ''.join('M%.2f %.2fH%.2f' % (X(0), Y(y), X(W)) for y in ys[1:-1])
    parts.append('<path d="%s" fill="none" stroke="%s" stroke-width="%.2f"/>'
                 % (v, GRID, GRID_SW))
    parts.append('<path d="%s" fill="none" stroke="%s" stroke-width="%.2f"/>'
                 % (h, GRID, GRID_SW))
    parts.append('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" '
                 'fill="none" stroke="%s" stroke-width="%.2f"/>'
                 % (X(0), Y(0), W * s, H * s, INK, BORDER_SW))
    for it in state['placed']:
        ci, ri = plan['slots'][it['id']]
        cx = (xs[ci] + xs[ci + 1]) / 2
        cy = (ys[ri] + ys[ri + 1]) / 2
        parts.append(element_svg(it, X(cx), Y(cy), s))
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
            'viewBox="0 0 %d %d"><rect x="0" y="0" width="%d" height="%d" '
            'fill="#FFFFFF"/>%s</svg>'
            % (FW, fh, FW, fh, FW, fh, ''.join(parts)))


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


def shoot_frames(svgs, fh):
    """Снять кадры headless Chrome: SVG → скриншот → уменьшить до 1x."""
    from PIL import Image
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    WORK.mkdir(parents=True, exist_ok=True)
    FRAMES.mkdir(parents=True, exist_ok=True)
    page = WORK / 'frame.html'
    page.write_text(PAGE, encoding='utf-8')
    opts = Options()
    opts.add_argument('--headless=new')
    opts.add_argument('--disable-gpu')
    opts.add_argument('--hide-scrollbars')
    opts.add_argument('--force-device-scale-factor=%d' % DPR)
    opts.add_argument('--window-size=%d,%d' % (FW + 80, fh + 300))
    driver = webdriver.Chrome(options=opts)
    paths = []
    try:
        driver.set_window_size(FW + 80, fh + 300)
        driver.get(page.as_uri())
        for i, svg in enumerate(svgs):
            driver.execute_script(
                'document.getElementById("root").innerHTML = arguments[0];',
                svg)
            driver.execute_async_script(WAIT)
            raw = FRAMES / ('%03d-raw.png' % i)
            driver.save_screenshot(str(raw))
            im = Image.open(raw)
            im = im.crop((0, 0, FW * DPR, fh * DPR)).resize((FW, fh),
                                                           Image.LANCZOS)
            out = FRAMES / ('%03d.png' % i)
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
    print('%-26s %-16s %2s %2s %2s %6s %6s  %s'
          % ('id', 'tag', 'st', 'br', 'ro', 'w', 'h', 'slot cell'))
    for it in grid3.placement_order(items):
        ci, ri = grid.slot(it['step'], it['branch'], it['role'])
        print('%-26s %-16s %2d %2d %2d %6.0f %6.0f  col %2d, row %2d'
              % (it['id'], it['tag'], it['step'], it['branch'], it['role'],
                 it['w'], it['h'], ci + 1, ri + 1))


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
    png = os.path.join(IMAGES, PNG_NAME)
    frames[-1].save(png)
    print('gif:', gif)
    print('png:', png)


if __name__ == '__main__':
    main(probe_only='--probe' in sys.argv)
