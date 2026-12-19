"""Шаг 5: сжатие раскладки — GIF на examples/1.

Новый алгоритм (не прототип). После линий тока (шаг 4) схема сжимается:
горизонтальный проход — строки сверху вниз, ячейки слева направо: элемент
сдвигается на колонку левее, пока это возможно (пересчёт размеров столбцов
по новому составу); затем вертикальный — на строку выше, но только в
пределах своей дорожки (роль элемент не меняет); проходы повторяются, пока
пара (вертикаль + горизонталь) не перестанет менять схему. Тип стрелки —
лестница A6 по текущим c/r (как шаг 4), ломаная — по формулам типа; после
сдвига стрелка берёт каноническую форму для нового положения концов.

Кадры ч/б: сетка двух тонов (границы шагов/ролей — дорожки — темнее и
толще, как на шаге 4), элементы с артефактами, стрелки. Анимация — только
сдвинувшиеся элементы: на каждый сдвиг два кадра — до и после; крест
«строка × столбец» стоит на анализируемой ячейке (за элементом не едет).
Финал: чистая раскладка без подсветки, затем свёрнутая таблица (пустые
столбцы/строки убраны) — финальный кадр рисуется как БПМН-схема: клетчатой
сетки нет, только горизонтальные линии дорожек (границы ролей). Финальный
кадр — отдельным PNG в 2x разрешении.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bmlab import compress5, grid3
from bmlab.arrows4 import resolve_artifacts, route_sequence_flows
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
START_HOLD, BEFORE, AFTER, PAUSE, END_HOLD = \
    750, 90, 165, 250, 1100         # мс: старт, кадр «до сдвига», «после»,
                                    # пауза перед свёрткой, финальный кадр
                                    # (вдвое короче — просьба пользователя)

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


def svg_frame(geom, plan, items, cross=None, lane_rows=None, clean=False):
    """SVG-кадр: сетка двух тонов, подсветка креста «строка × столбец»
    (cross = (ci, ri) или None), элементы с артефактами, стрелки.

    lane_rows — границы дорожек свёрнутой таблицы (после collapse): если
    заданы, основная сеть — только они (горизонтальные линии ролей;
    вертикальных основных линий нет — шагов в таблице больше нет).

    clean — финальный кадр «как БПМН-схема»: клетчатой сетки нет совсем,
    только горизонтальные линии дорожек (границы ролей) во всю ширину.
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

    def path(items_, color, sw):
        if not items_:
            return ''
        return ('<path d="%s" fill="none" stroke="%s" stroke-width="%.2f"/>'
                % (''.join(items_), color, sw))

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
    if clean:
        # чистая схема: только линии дорожек (границы ролей) во всю ширину
        lines = ['M%.2f %.2fH%.2f' % (X(0), Y(ys[i]), X(W))
                 for i in (lane_rows or ())]
        parts.append(path(lines, NETWORK, NETWORK_SW * k))
    else:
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


def build_motion(state0, log, grid, items, collapsed):
    """Кадры анимации: старт → на каждый сдвиг ДВА кадра (до и после) →
    чистый финал → свёрнутая таблица.

    Показываются только сдвинувшиеся элементы (по журналу сжатия). Крест
    «строка × столбец» стоит на анализируемой ячейке (`cell`) и на обоих
    кадрах сдвига не двигается — за элементом не едет.
    """
    geoms = [geom_of(state0, grid, items)]
    durs = [START_HOLD]
    crosses = [None]
    prev = geoms[0]
    for e in log:
        if not e['steps']:
            continue
        geoms.append(prev)                 # кадр «до сдвига»
        durs.append(BEFORE)
        crosses.append(e['cell'])
        g1 = geom_of(e['state'], grid, items)
        geoms.append(g1)                   # кадр «после сдвига»
        durs.append(AFTER)
        crosses.append(e['cell'])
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
    print('elements: %d, moves: %d, frames: %d'
          % (len(state['items']), len(moves), len(geoms)))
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
    svgs[-1] = svg_frame(geoms[-1], plan, items, None, lane_rows=lanes,
                         clean=True)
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
                                      lane_rows=lanes, clean=True)],
                           hi_plan['fh'], hi_plan['fw'], WORK / 'png')[0]
    png = os.path.join(IMAGES, PNG_NAME)
    shutil.copyfile(hi_path, png)
    print('gif:', gif)
    print('png:', png, hi_plan['fw'], 'x', hi_plan['fh'])


if __name__ == '__main__':
    main(probe_only='--probe' in sys.argv)
