"""Шаг 5: сжатие раскладки — GIF на examples/1.

Новый алгоритм (не прототип). После линий тока (шаг 4) схема сжимается:
горизонтальный проход — строки сверху вниз, ячейки слева направо: элемент
сдвигается на колонку левее, пока это возможно (пересчёт размеров столбцов
по новому составу и локальная адаптация стрелок); затем вертикальный;
проходы повторяются, пока пара (вертикаль + горизонталь) не перестанет
менять схему. Типы стрелок заморожены (шаг 4): при сдвиге элемента едет
только его точка крепления, ориентация отрезков сохраняется; нулевой
последний отрезок убирается.

Кадры ч/б: сетка двух тонов (границы шагов/ролей — дорожки — темнее и
толще, как на шаге 4), на каждом сдвиге светло-серым подсвечен крест
«строка × столбец» анализируемой ячейки (откуда сдвигается элемент),
элементы с артефактами, стрелки; каждый сдвиг — плавная интерполяция
геометрии. Финальный кадр — чистый (без подсветки), отдельным PNG в 2x
разрешении.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bmlab import compress5, grid3
from bmlab.arrows4 import VISUAL_INDENT, resolve_artifacts, route_sequence_flows
from bmlab.gifs import prepare_frames, save_gif
from bmlab.model import Diagram
from step3_gif import artifact_svg, element_svg
from step4_gif import flow_svg

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))   # visualizer
REPO_ROOT = os.path.dirname(SCRIPT_DIR)                   # корень репозитория
EX1 = os.path.join(REPO_ROOT, 'examples', '1', '1.bpmn')
IMAGES = os.path.join(REPO_ROOT, 'docs', 'images')
WORK = Path(tempfile.gettempdir()) / 'bpmn-layout-viz' / 'step5'
FRAMES = WORK / 'frames'

FW = 1200                       # ширина кадра GIF, px
PNG_FW = 2400                   # ширина финального PNG (2x от кадра GIF), px
MARGIN = 22.0                   # поля кадра, px
DPR = 2                         # рендер в 2x и уменьшение (сглаживание)
INTERP = 2                      # кадров интерполяции на один сдвиг
START_HOLD, MOVE, HOLD, END_HOLD = 1500, 130, 420, 2200   # мс

INK = '#111111'
NETWORK = '#3E3E3E'             # основная сеть (границы шагов/ролей — дорожки)
NETWORK_SW = 0.50
SUBNET = '#A6A6A6'              # подсеть ветвей — тоньше и светлее
SUBNET_SW = 0.28
BORDER_SW = 0.85                # рамка сетки
CROSS = '#E9E9E9'               # крест «строка × столбец» анализируемой ячейки

GIF_NAME = 'step-05-compression.gif'
PNG_NAME = 'step-05-compression.png'


def geom_of(state, grid, items):
    """Геометрия кадра: размеры сетки, боксы, стрелки, артефакты (A14)."""
    widths, heights = list(state['widths']), list(state['heights'])
    boxes, flows = compress5.derive(state)
    flow_map = {f['id']: f for f in flows}
    places = resolve_artifacts(grid, items, widths, heights, flow_map,
                               slots=state['pos'])
    return {'widths': widths, 'heights': heights, 'boxes': boxes,
            'flows': flows, 'places': places}


def _lerp(a, b, t):
    return a + (b - a) * t


def _lerp_boxes(b0, b1, t):
    return tuple(_lerp(a, b, t) for a, b in zip(b0, b1))


def _lerp_flows(fl0, fl1, t):
    """Ломаные: точки интерполируются (число точек то же — формулы те же)."""
    out = []
    for f0, f1 in zip(fl0, fl1):
        w0, w1 = f0['waypoints'], f1['waypoints']
        f = dict(f1)
        if len(w0) == len(w1):
            wps = [(_lerp(p[0], q[0], t), _lerp(p[1], q[1], t))
                   for p, q in zip(w0, w1)]
            f['waypoints'] = wps
            f['label'] = (wps[0][0] + VISUAL_INDENT / 2.0,
                          wps[0][1] + VISUAL_INDENT / 2.0)
        out.append(f)
    return out


def _lerp_places(p0, p1, t):
    out = {}
    for eid, places0 in p0.items():
        places1 = p1.get(eid, [])
        if len(places0) != len(places1):
            out[eid] = places1 or places0
            continue
        lst = []
        for a, b in zip(places0, places1):
            pl = dict(b)
            pl['x'] = _lerp(a['x'], b['x'], t)
            pl['y'] = _lerp(a['y'], b['y'], t)
            lst.append(pl)
        out[eid] = lst
    return out


def lerp_geom(g0, g1, t):
    """Промежуточная геометрия между состояниями (для плавного сдвига)."""
    boxes = {k: _lerp_boxes(g0['boxes'][k], g1['boxes'][k], t)
             for k in g0['boxes']}
    return {
        'widths': [_lerp(a, b, t) for a, b in zip(g0['widths'], g1['widths'])],
        'heights': [_lerp(a, b, t)
                    for a, b in zip(g0['heights'], g1['heights'])],
        'boxes': boxes,
        'flows': _lerp_flows(g0['flows'], g1['flows'], t),
        'places': _lerp_places(g0['places'], g1['places'], t),
    }


def make_plan(max_w, max_h, n_branches, width=FW, margin=MARGIN):
    """Масштаб и размер кадра — по максимальной геометрии анимации."""
    scale = (width - 2 * margin) / max_w
    fh = int(round(max_h * scale + 2 * margin))
    return {'scale': scale, 'fw': width, 'fh': fh, 'k': width / float(FW),
            'n_branches': n_branches}


def svg_frame(geom, plan, items, cross=None):
    """SVG-кадр: сетка двух тонов (дорожки/шаги — основная сеть ярче),
    подсветка креста «строка × столбец» (cross = (ci, ri) или None),
    элементы с артефактами, стрелки."""
    s, fw = plan['scale'], plan['fw']
    fh, k = plan['fh'], plan['k']
    n = plan['n_branches']
    xs = grid3.offsets(geom['widths'])
    ys = grid3.offsets(geom['heights'])
    W, H = xs[-1], ys[-1]
    ox = (fw - W * s) / 2
    oy = (fh - H * s) / 2

    def X(x):
        return ox + x * s

    def Y(y):
        return oy + y * s

    parts = []
    if cross is not None:
        ci, ri = cross
        parts.append('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" '
                     'fill="%s"/>'
                     % (X(xs[ci]), Y(0), (xs[ci + 1] - xs[ci]) * s, H * s,
                        CROSS))
        parts.append('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" '
                     'fill="%s"/>'
                     % (X(0), Y(ys[ri]), W * s, (ys[ri + 1] - ys[ri]) * s,
                        CROSS))
    # границы тайлов (шаг × роль — дорожки) — основная сеть; внутри — подсеть
    main, sub = [], []
    for i in range(1, len(xs) - 1):
        d = 'M%.2f %.2fV%.2f' % (X(xs[i]), Y(0), Y(H))
        (main if i % n == 0 else sub).append(d)
    for i in range(1, len(ys) - 1):
        d = 'M%.2f %.2fH%.2f' % (X(0), Y(ys[i]), X(W))
        (main if i % n == 0 else sub).append(d)

    def path(items_, color, sw):
        if not items_:
            return ''
        return ('<path d="%s" fill="none" stroke="%s" stroke-width="%.2f"/>'
                % (''.join(items_), color, sw))

    parts.append(path(sub, SUBNET, SUBNET_SW * k))
    parts.append(path(main, NETWORK, NETWORK_SW * k))
    parts.append('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" '
                 'fill="none" stroke="%s" stroke-width="%.2f"/>'
                 % (X(0), Y(0), W * s, H * s, INK, BORDER_SW * k))
    for it in items:
        bx = geom['boxes'][it['id']]
        parts.append(element_svg(it, X(bx[0] + bx[2] / 2),
                                 Y(bx[1] + bx[3] / 2), s, k))
        for place in geom['places'].get(it['id'], ()):
            parts.append(artifact_svg(place['art'], X(place['x']),
                                      Y(place['y']), s, k))
    for fl in geom['flows']:
        parts.append(flow_svg(fl, X, Y, s, k))
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
            'viewBox="0 0 %d %d"><rect x="0" y="0" width="%d" height="%d" '
            'fill="#FFFFFF"/>%s</svg>'
            % (fw, fh, fw, fh, fw, fh, ''.join(parts)))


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


def build_motion(state0, log, grid, items):
    """Геометрии кадров, длительности и подсветка креста «строка × столбец».

    Старт — без подсветки (кадр шага 4). Каждый сдвиг — крест на ячейке,
    которую анализирует алгоритм (откуда сдвигается элемент); кадры сдвига
    плавные (интерполяция геометрии). Финал — чистый кадр без подсветки.
    """
    geoms = [geom_of(state0, grid, items)]
    durs = [START_HOLD]
    crosses = [None]
    prev = geoms[0]
    for e in log:
        if e.get('state') is None:
            continue
        g1 = geom_of(e['state'], grid, items)
        for kk in range(1, INTERP + 1):
            t = kk / float(INTERP)
            geoms.append(g1 if kk == INTERP else lerp_geom(prev, g1, t))
            durs.append(HOLD if kk == INTERP else MOVE)
            # анализ — в исходной ячейке (from); после сдвига крест на той
            # колонке, куда элемент приехал (to): старая колонка пустеет и
            # сжимается до коридора — её подсветка была бы с волосок
            crosses.append(e['from'] if kk < INTERP else e['to'])
        prev = g1
    geoms.append(prev)                 # финальный кадр — без подсветки
    durs.append(END_HOLD)
    crosses.append(None)
    return geoms, durs, crosses


def probe(state, width0, height0, log, geoms, durs):
    """Печать модели шага 5 (для сверки, без рендера)."""
    moves = [e for e in log if e.get('state') is not None]
    print('elements: %d, moves: %d, frames: %d'
          % (len(state['items']), len(moves), len(geoms)))
    print('geometry: %g x %g -> %g x %g'
          % (width0, height0, sum(state['widths']), sum(state['heights'])))
    print('total duration: %.1f s' % (sum(durs) / 1000.0))
    for e in moves:
        print('  %-8s %-22s %s -> %s  steps=%d' % (
            e['axis'], e['el'], e['from'], e['to'], e['steps']))


def main(probe_only=False):
    diagram = Diagram(path=EX1)
    grid, items = grid3.build_network(diagram)
    widths, heights = list(grid.widths), list(grid.heights)
    for item in grid3.placement_order(items):
        widths, heights = grid3.place(grid, item, widths, heights)
    flows = route_sequence_flows(diagram, grid, items, widths, heights)
    state0 = compress5.build_state(grid, items, diagram, flows, widths, heights)
    state, log = compress5.compress(state0)
    width0, height0 = sum(state0['widths']), sum(state0['heights'])
    geoms, durs, crosses = build_motion(state0, log, grid, items)

    if probe_only:
        probe(state, width0, height0, log, geoms, durs)
        return

    plan = make_plan(width0, height0, grid.n_branches)
    svgs = [svg_frame(g, plan, items, c) for g, c in zip(geoms, crosses)]
    print('frames:', len(svgs), flush=True)
    paths = shoot_frames(svgs, plan['fh'])
    frames = prepare_frames(paths, crop=False)
    os.makedirs(IMAGES, exist_ok=True)
    gif = save_gif(frames, os.path.join(IMAGES, GIF_NAME), durs, colors=32)
    # финальный кадр — отдельным PNG в повышенном разрешении (PNG_FW)
    kpng = PNG_FW / float(FW)
    hi_plan = make_plan(sum(state['widths']), sum(state['heights']),
                        grid.n_branches, width=PNG_FW,
                        margin=MARGIN * kpng)
    hi_path = shoot_frames([svg_frame(geoms[-1], hi_plan, items)],
                           hi_plan['fh'], hi_plan['fw'], WORK / 'png')[0]
    png = os.path.join(IMAGES, PNG_NAME)
    shutil.copyfile(hi_path, png)
    print('gif:', gif)
    print('png:', png, hi_plan['fw'], 'x', hi_plan['fh'])


if __name__ == '__main__':
    main(probe_only='--probe' in sys.argv)
