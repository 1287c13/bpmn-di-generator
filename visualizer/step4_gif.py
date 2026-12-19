"""Шаг 4: маршруты стрелок — GIF на examples/1.

Линии тока (sequence flow) — правила прототипа как есть (реестр A):
типы стрелок (rl/rt/tl/bl/rb/bb/tt), хендлы, ломаные, подпись.
Потоки сообщений (message flow) — новые правила (реестр B): ортогональный
путь по каналам сетки (оси строк/столбцов), выход «вниз» / «Г» вверх-влево,
вход зеркально; занятые слоты — препятствия.
Сдвиги прототипа (A11) не выполняются: сетка шага 3 плотная (см. arrows4).
Ассоциации (C) — после всей автораскладки, на этом этапе не рисуются.

Кадры ч/б: сетка двух тонов + элементы с артефактами (раскладка шага 3);
стрелки появляются по одной в порядке XML (сначала sequence flow, затем
message flow — пунктиром). Финальный кадр — отдельным PNG в 2x разрешении.
"""
import math
import os
import shutil
import sys
import tempfile
from html import escape
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bmlab import grid3
from bmlab.arrows4 import route_message_flows, route_sequence_flows
from bmlab.gifs import prepare_frames, save_gif
from bmlab.model import Diagram
from step3_gif import artifact_svg, element_svg

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))   # visualizer
REPO_ROOT = os.path.dirname(SCRIPT_DIR)                   # корень репозитория
EX1 = os.path.join(REPO_ROOT, 'examples', '1', '1.bpmn')
IMAGES = os.path.join(REPO_ROOT, 'docs', 'images')
WORK = Path(tempfile.gettempdir()) / 'bpmn-layout-viz' / 'step4'
FRAMES = WORK / 'frames'

FW = 1200                       # ширина кадра GIF, px
PNG_FW = 2400                   # ширина финального PNG (2x от кадра GIF), px
MARGIN = 22.0                   # поля кадра, px
DPR = 2                         # рендер в 2x и уменьшение (сглаживание)
START_HOLD, STEP_HOLD, END_HOLD = 1500, 420, 2200   # мс

INK = '#111111'
NETWORK = '#3E3E3E'             # основная сеть (границы шагов/ролей) — ярче
NETWORK_SW = 0.50
SUBNET = '#A6A6A6'              # подсеть ветвей — тоньше и светлее
SUBNET_SW = 0.28
BORDER_SW = 0.85                # рамка сетки
LINE_SW = 0.95                  # штрих линии стрелки
DASH = (5.0, 3.5)               # штрих message flow
ARROW = 6.5                     # длина наконечника стрелки
FLOW_LABEL_FONT = 8.0           # шрифт подписи стрелки (до масштаба кадра)

GIF_NAME = 'step-04-arrow-routes.gif'
PNG_NAME = 'step-04-arrow-routes.png'


def arrow_head_svg(a, b, k):
    """Наконечник стрелки: треугольник в точке b по направлению a → b."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy) or 1.0
    ux, uy = dx / length, dy / length
    s = ARROW * k
    bx, by = b[0] - ux * s, b[1] - uy * s
    px, py = -uy, ux
    return ('<path d="M%.2f %.2f L%.2f %.2f L%.2f %.2f z" fill="%s"/>'
            % (b[0], b[1], bx + px * s * 0.42, by + py * s * 0.42,
               bx - px * s * 0.42, by - py * s * 0.42, INK))


def flow_svg(fl, X, Y, s, k):
    """Ломаная стрелки (в координатах кадра) + наконечник + подпись."""
    pts = [(X(x), Y(y)) for x, y in fl['waypoints']]
    d = 'M%.2f %.2f' % pts[0] + ''.join('L%.2f %.2f' % p for p in pts[1:])
    attrs = ('d="%s" fill="none" stroke="%s" stroke-width="%.2f" '
             'stroke-linejoin="round"' % (d, INK, LINE_SW * k))
    if fl['kind'] == 'message':
        attrs += ' stroke-dasharray="%.1f %.1f"' % (DASH[0] * k, DASH[1] * k)
    out = ['<path %s/>' % attrs, arrow_head_svg(pts[-2], pts[-1], k)]
    name = (fl.get('name') or '').strip()
    if name:
        lx, ly = X(fl['label'][0]), Y(fl['label'][1])
        fs = FLOW_LABEL_FONT * k
        out.append('<text x="%.2f" y="%.2f" font-family="Segoe UI, Arial, '
                   'sans-serif" font-size="%.2f" fill="%s">%s</text>'
                   % (lx, ly + fs * 0.55, fs, INK, escape(name)))
    return ''.join(out)


def svg_frame(state, plan):
    """SVG-кадр: сетка двух тонов, элементы с артефактами, видимые стрелки."""
    s, fw = plan['scale'], plan['fw']
    fh, k = plan['fh'], plan['k']
    n = plan['n_branches']
    xs, ys = plan['xs'], plan['ys']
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
    for it in plan['order']:
        ci, ri = plan['slots'][it['id']]
        x0, x1 = xs[ci], xs[ci + 1]
        y0, y1 = ys[ri], ys[ri + 1]
        parts.append(element_svg(it, X((x0 + x1) / 2), Y((y0 + y1) / 2), s, k))
        for place in grid3.artifact_rects(it, x0, y0, x1 - x0, y1 - y0):
            parts.append(artifact_svg(place['art'], X(place['x']),
                                      Y(place['y']), s, k))
    for fl in plan['seq_flows'][:state['n_seq']]:
        parts.append(flow_svg(fl, X, Y, s, k))
    for fl in plan['msg_flows'][:state['n_msg']]:
        parts.append(flow_svg(fl, X, Y, s, k))
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
            'viewBox="0 0 %d %d"><rect x="0" y="0" width="%d" height="%d" '
            'fill="#FFFFFF"/>%s</svg>'
            % (fw, fh, fw, fh, fw, fh, ''.join(parts)))


def make_plan(grid, items, seq_flows, msg_flows, width=FW, margin=MARGIN):
    """Масштаб/размер кадра по финальной геометрии + слоты и стрелки."""
    widths, heights = list(grid.widths), list(grid.heights)
    for item in grid3.placement_order(items):
        widths, heights = grid3.place(grid, item, widths, heights)
    xs = grid3.offsets(widths)
    ys = grid3.offsets(heights)
    final_w, final_h = xs[-1], ys[-1]
    scale = (width - 2 * margin) / final_w
    fh = int(round(final_h * scale + 2 * margin))
    slots = {it['id']: grid.slot(it['step'], it['branch'], it['role'])
             for it in items}
    return {'scale': scale, 'fw': width, 'fh': fh, 'k': width / float(FW),
            'slots': slots, 'n_branches': grid.n_branches,
            'xs': xs, 'ys': ys, 'final_w': final_w, 'final_h': final_h,
            'order': grid3.placement_order(items),
            'seq_flows': seq_flows, 'msg_flows': msg_flows}


def build_states(seq_flows, msg_flows):
    """Кадры: раскладка шага 3 → стрелки sequence flow → message flow."""
    states = [{'n_seq': 0, 'n_msg': 0}]
    for i in range(1, len(seq_flows) + 1):
        states.append({'n_seq': i, 'n_msg': 0})
    for j in range(1, len(msg_flows) + 1):
        states.append({'n_seq': len(seq_flows), 'n_msg': j})
    durations = [START_HOLD] + [STEP_HOLD] * (len(states) - 1)
    durations[-1] += END_HOLD        # финальный кадр держится дольше
    return states, durations


PAGE = ('<!DOCTYPE html><html><head><meta charset="utf-8"><style>'
        'html,body{margin:0;padding:0;background:#fff;overflow:hidden}'
        '</style></head><body><div id="root"></div></body></html>')

WAIT = ('const done = arguments[arguments.length - 1];'
        'requestAnimationFrame(function () { requestAnimationFrame(done); });')


def shoot_frames(svgs, fh, fw=FW, out_dir=None):
    """Снять кадры headless Chrome: SVG → скриншот → уменьшить до 1x."""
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


def probe(plan):
    """Печать модели шага 4 (для сверки, без рендера)."""
    from collections import Counter
    seq, msg = plan['seq_flows'], plan['msg_flows']
    print('elements: %d, sequence flows: %d, message flows: %d'
          % (len(plan['order']), len(seq), len(msg)))
    print('final geometry: %.0f x %.0f (scale %.4f, frame %d x %d)'
          % (plan['final_w'], plan['final_h'], plan['scale'], FW, plan['fh']))
    print('sequence types:', dict(Counter(fl['type'] for fl in seq)))
    for fl in seq:
        print('%-14s %-3s %s' % (fl['id'], fl['type'],
                                 ' '.join('(%.0f,%.0f)' % p
                                          for p in fl['waypoints'])))
    for fl in msg:
        print('%-14s %-3s %s' % (fl['id'], fl['type'],
                                 ' '.join('(%.0f,%.0f)' % p
                                          for p in fl['waypoints'])))


def build_flows(diagram, grid, items):
    """Маршруты стрелок на финальной раскладке шага 3 (порядок XML)."""
    widths, heights = list(grid.widths), list(grid.heights)
    for item in grid3.placement_order(items):
        widths, heights = grid3.place(grid, item, widths, heights)
    seq = route_sequence_flows(diagram, grid, items, widths, heights)
    msg = route_message_flows(diagram, grid, items, widths, heights)
    return [seq[k] for k in seq], [msg[k] for k in msg]


def main(probe_only=False):
    diagram = Diagram(path=EX1)
    grid, items = grid3.build_network(diagram)
    seq_flows, msg_flows = build_flows(diagram, grid, items)
    plan = make_plan(grid, items, seq_flows, msg_flows)
    if probe_only:
        probe(plan)
        return
    states, durations = build_states(seq_flows, msg_flows)
    svgs = [svg_frame(st, plan) for st in states]
    print('frames:', len(svgs), flush=True)
    paths = shoot_frames(svgs, plan['fh'])
    frames = prepare_frames(paths, crop=False)
    os.makedirs(IMAGES, exist_ok=True)
    gif = save_gif(frames, os.path.join(IMAGES, GIF_NAME), durations,
                   colors=32)
    # финальный кадр — отдельным PNG в повышенном разрешении (PNG_FW)
    kpng = PNG_FW / float(FW)
    hi_plan = make_plan(grid, items, seq_flows, msg_flows, width=PNG_FW,
                        margin=MARGIN * kpng)
    hi_path = shoot_frames([svg_frame(states[-1], hi_plan)], hi_plan['fh'],
                           hi_plan['fw'], WORK / 'png')[0]
    png = os.path.join(IMAGES, PNG_NAME)
    shutil.copyfile(hi_path, png)
    print('gif:', gif)
    print('png:', png, hi_plan['fw'], 'x', hi_plan['fh'])


if __name__ == '__main__':
    main(probe_only='--probe' in sys.argv)
