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
толще, как на шаге 4), элементы с артефактами, стрелки. Анимация — это
сканирование: каждая анализируемая ячейка (с элементом) получает кадр с
подсветкой светло-серым креста «строка × столбец»; пустые ячейки и мелкие
столбцы не кадрируются. Сдвиг элемента — плавная интерполяция геометрии,
крест при этом остаётся на ячейке анализа (за элементом не едет). Финал:
чистая раскладка без подсветки, затем свёрнутая таблица — пустые столбцы и
строки убраны (основные линии — только границы дорожек-ролей). Финальный
кадр — отдельным PNG в 2x разрешении.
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
INTERP = 2                      # шагов интерполяции на сдвиг (кадров INTERP−1)
START_HOLD, SCAN, MOVE, PAUSE, END_HOLD = 1500, 200, 120, 500, 2200   # мс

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


def lane_bounds(state, items):
    """Границы дорожек (ролей) в свёрнутой таблице: номера границ между
    строками, где меняется роль элемента."""
    role_of_row = {}
    for it in items:
        role_of_row[state['pos'][it['id']][1]] = it['role']
    out = []
    for i in range(1, len(state['heights'])):
        if role_of_row.get(i) != role_of_row.get(i - 1):
            out.append(i)
    return out


def svg_frame(geom, plan, items, cross=None, lane_rows=None):
    """SVG-кадр: сетка двух тонов, подсветка креста «строка × столбец»
    (cross = (ci, ri) или None), элементы с артефактами, стрелки.

    lane_rows — границы дорожек свёрнутой таблицы (после collapse): если
    заданы, основная сеть — только они (горизонтальные линии ролей;
    вертикальных основных линий нет — шагов в таблице больше нет).
    """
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
        if lane_rows is None:
            (main if i % n == 0 else sub).append(d)
        else:
            sub.append(d)
    for i in range(1, len(ys) - 1):
        d = 'M%.2f %.2fH%.2f' % (X(0), Y(ys[i]), X(W))
        if lane_rows is None:
            (main if i % n == 0 else sub).append(d)
        else:
            (main if i in lane_rows else sub).append(d)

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


def show_events(log):
    """События сканирования для анимации: все проходы, где были сдвиги,
    плюс первый вертикальный проход (сканирование по столбцам показываем,
    даже если он ничего не сдвинул); полностью пустые проходы пропускаем."""
    by_pass = {}
    for e in log:
        by_pass.setdefault(e['pass'], []).append(e)
    first_v = None
    for p in sorted(by_pass):
        if by_pass[p] and by_pass[p][0]['axis'] == 'v':
            first_v = p
            break
    out = []
    for p in sorted(by_pass):
        es = by_pass[p]
        if any(e['steps'] for e in es) or p == first_v:
            out.extend(es)
    return out


def build_motion(state0, log, grid, items, collapsed):
    """Геометрии кадров, длительности и подсветка креста «строка × столбец».

    Старт — кадр шага 4 (без подсветки). Сканирование: каждая анализируемая
    ячейка (с элементом) — кадр с крестом на ней (и со сдвигом, и без);
    пустые ячейки и мелкие столбцы не кадрируются. Сдвиг — плавная
    интерполяция геометрии, крест при этом НЕ едет за элементом — стоит на
    ячейке анализа. Финал: чистая раскладка → свёрнутая таблица.
    """
    geoms = [geom_of(state0, grid, items)]
    durs = [START_HOLD]
    crosses = [None]
    prev = geoms[0]
    for e in show_events(log):
        geoms.append(prev)                 # кадр сканирования: ячейка from
        durs.append(SCAN)
        crosses.append(e['from'])
        if not e['steps']:
            continue
        g1 = geom_of(e['state'], grid, items)
        for kk in range(1, INTERP):
            t = kk / float(INTERP)
            geoms.append(lerp_geom(prev, g1, t))
            durs.append(MOVE)
            crosses.append(e['from'])      # фокус остаётся на ячейке анализа
        prev = g1
    geoms.append(prev)                     # финал без подсветки
    durs.append(PAUSE)
    crosses.append(None)
    geoms.append(geom_of(collapsed, grid, items))   # свёрнутая таблица
    durs.append(END_HOLD)
    crosses.append(None)
    return geoms, durs, crosses


def probe(state, width0, height0, log, geoms, durs):
    """Печать модели шага 5 (для сверки, без рендера)."""
    moves = [e for e in log if e['steps']]
    events = show_events(log)
    print('elements: %d, scan cells: %d (shown %d), moves: %d, frames: %d'
          % (len(state['items']), len(log), len(events), len(moves),
             len(geoms)))
    print('geometry: %g x %g -> %g x %g (collapsed)'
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
    state, log = compress5.compress(state0)     # state — после свёртки
    width0, height0 = sum(state0['widths']), sum(state0['heights'])
    geoms, durs, crosses = build_motion(state0, log, grid, items, state)

    if probe_only:
        probe(state, width0, height0, log, geoms, durs)
        return

    lanes = lane_bounds(state, items)
    plan = make_plan(width0, height0, grid.n_branches)
    svgs = [svg_frame(g, plan, items, c) for g, c in zip(geoms, crosses)]
    svgs[-1] = svg_frame(geoms[-1], plan, items, None, lane_rows=lanes)
    print('frames:', len(svgs), flush=True)
    paths = shoot_frames(svgs, plan['fh'])
    frames = prepare_frames(paths, crop=False)
    os.makedirs(IMAGES, exist_ok=True)
    gif = save_gif(frames, os.path.join(IMAGES, GIF_NAME), durs, colors=16)
    # финальный кадр — отдельным PNG в повышенном разрешении (PNG_FW)
    kpng = PNG_FW / float(FW)
    hi_plan = make_plan(sum(state['widths']), sum(state['heights']),
                        grid.n_branches, width=PNG_FW,
                        margin=MARGIN * kpng)
    hi_path = shoot_frames([svg_frame(geoms[-1], hi_plan, items, None,
                                      lane_rows=lanes)],
                           hi_plan['fh'], hi_plan['fw'], WORK / 'png')[0]
    png = os.path.join(IMAGES, PNG_NAME)
    shutil.copyfile(hi_path, png)
    print('gif:', gif)
    print('png:', png, hi_plan['fw'], 'x', hi_plan['fh'])


if __name__ == '__main__':
    main(probe_only='--probe' in sys.argv)
