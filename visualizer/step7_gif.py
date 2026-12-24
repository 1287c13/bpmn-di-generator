"""Шаг 7: подписи — GIF на examples/1.

Финальная раскладка шага 6 (сетка двух тонов, элементы с артефактами,
линии тока, потоки сообщений, ассоциации) — без подписей линий: подписи
расставляются по правилам шага 7 (bmlab/labels7.py): размер — наименьшая
плашка (перенос по словам, минимальная площадь), ветка шлюза — у выхода
(первая) или у первого изгиба (не первая), сообщение — у маркера стрелки;
у задач внешней подписи нет (имя — внутри фигуры) — подписи задач не
ставятся; подпись не пересекает линии, боксы, артефакты и другие подписи;
если не помещается в ячейку — в столбец и строку добавляется недостающее,
сетка пересчитывается.

Кадры: старт — раскладка шага 6 без подписей линий; затем подписи
появляются по одной (ветки → сообщения), подсвечивается ячейка сетки
(столбец × строка), в которой стоит подпись; при росте ячейки кадры
показывают пересчёт сетки (до/после); финал — все подписи без подсветки,
отдельным PNG в 2x разрешении.
"""
import os
import shutil
import sys
import tempfile
from html import escape
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bmlab import compress5, grid3, labels7
from bmlab.arrows4 import route_sequence_flows
from bmlab.gifs import prepare_frames, save_gif
from bmlab.model import Diagram
from step3_gif import artifact_svg, element_svg
from step4_gif import flow_svg
from step5_gif import (BORDER_SW, CROSS, INK, NETWORK, NETWORK_SW, SUBNET,
                       SUBNET_SW, make_plan)
from step6_gif import assoc_svg

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))   # visualizer
REPO_ROOT = os.path.dirname(SCRIPT_DIR)                   # корень репозитория
EX2 = os.path.join(REPO_ROOT, 'examples', '2', '2.bpmn')
IMAGES = os.path.join(REPO_ROOT, 'docs', 'images', 'example-2')
WORK = Path(tempfile.gettempdir()) / 'bpmn-layout-viz' / 'step7'
FRAMES = WORK / 'frames'

FW = 1200                       # ширина кадра GIF, px
PNG_FW = 2400                   # ширина финального PNG (2x от кадра GIF), px
MARGIN = 22.0                   # поля кадра, px
DPR = 2                         # рендер в 2x и уменьшение (сглаживание)
START_HOLD, STEP_HOLD, END_HOLD = 1500, 450, 2400   # мс

GIF_NAME = 'step-07-labels.gif'
PNG_NAME = 'step-07-labels.png'


def label_svg(lab, X, Y, s, k):
    """Подпись в кадре: строки текста, вписанные в плашку (rect).

    Кегль подбирается так, чтобы текст помещался в плашку: по высоте
    (строка = h / n, кегль 0.80 от строки) и по ширине (самая длинная
    строка: len · 0.56 · fs ≤ w); текст центрируется по плашке.
    """
    x, y, w, h = lab['rect']
    lines = lab['lines']
    n = max(1, len(lines))
    max_len = max(1, max(len(line) for line in lines))
    fs_h = (h * s / n) * 0.80
    fs_w = (w * s) / (max_len * 0.56)
    fs = min(fs_h, fs_w)
    pitch = h * s / n
    top = Y(y) + (h * s - pitch * n) / 2.0
    out = []
    for i, line in enumerate(lines):
        out.append('<text x="%.2f" y="%.2f" font-family="Segoe UI, Arial, '
                   'sans-serif" font-size="%.2f" fill="%s" text-anchor="middle" '
                   'dominant-baseline="central">%s</text>'
                   % (X(x + w / 2.0), top + pitch * (i + 0.5), fs, INK,
                      escape(line)))
    return ''.join(out)


def geom_of(state, diagram, grid, items):
    """Геометрия кадра по состоянию сетки (боксы, линии, сообщения, артефакты)."""
    geo = labels7.geometry(state, diagram, grid, items)
    return {'widths': state['widths'], 'heights': state['heights'],
            'boxes': geo['boxes'], 'flows': geo['flows'],
            'msg_flows': geo['msg_flows'], 'assoc': geo['assoc'],
            'places': geo['places']}


def _unnamed(flows, kind):
    """Копии линий для отрисовки без имён (подписи рисует шаг 7)."""
    return [{'id': f['id'], 'kind': kind, 'waypoints': f['waypoints'],
             'name': ''} for f in flows]


def svg_frame(geom, plan, items, labels, cross=None):
    """SVG-кадр: сетка двух тонов, элементы с артефактами, все линии,
    подписи шага (labels) и подсветка ячейки (cross = (ci, ri) — столбец,
    строка ячейки подписи)."""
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
    if cross is not None:                  # подсветка ячейки подписи
        ci, ri = cross
        parts.append('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" '
                     'fill="%s"/>'
                     % (X(xs[ci]), Y(ys[ri]), (xs[ci + 1] - xs[ci]) * s,
                        (ys[ri + 1] - ys[ri]) * s, CROSS))
    main, sub = [], []
    for i in range(1, len(xs) - 1):
        d = 'M%.2f %.2fV%.2f' % (X(xs[i]), Y(0), Y(H))
        (main if i % n == 0 else sub).append(d)
    for i in range(1, len(ys) - 1):
        d = 'M%.2f %.2fH%.2f' % (X(0), Y(ys[i]), X(W))
        (main if i % n == 0 else sub).append(d)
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
    for fl in _unnamed(geom['flows'], 'sequence'):        # линии тока
        parts.append(flow_svg(fl, X, Y, s, k))
    for fl in _unnamed(geom['msg_flows'], 'message'):     # сообщения
        parts.append(flow_svg(fl, X, Y, s, k))
    for a in geom['assoc']:                               # ассоциации
        parts.append(assoc_svg(a['waypoints'], X, Y, s, k))
    for lab in labels:                                    # подписи шага
        parts.append(label_svg(lab, X, Y, s, k))
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
            'viewBox="0 0 %d %d"><rect x="0" y="0" width="%d" height="%d" '
            'fill="#FFFFFF"/>%s</svg>'
            % (fw, fh, fw, fh, fw, fh, ''.join(parts)))


def build_frames(llog):
    """Кадры анимации: [(g, labels, cross)].

    g — номер геометрии: 0 — раскладка шага 6 (до ростов), p — геометрия
    после p ростов (проход p идёт на сетке после p ростов); labels —
    подписи, видимые в кадре; cross — ячейка (столбец, строка)
    анализируемой подписи или None. Первый кадр — без подписей; подписи
    появляются по одной; после роста геометрия меняется (кадры следующего
    прохода — на новой сетке); последний кадр — чистый финал.
    """
    passes = llog['passes']
    frames = [(0, [], None)]
    shown = 0
    for p, cur in enumerate(passes):
        placed = cur['placed']
        for k in range(shown, len(placed)):
            frames.append((p, placed[:k + 1], placed[k]['cell']))
        shown = len(placed)
    frames.append((len(passes) - 1, passes[-1]['placed'], None))
    return frames


def pass_states(state_c, state_f, llog):
    """Состояния сетки по проходам: [до ростов, после 1-го, ..., итоговое]."""
    states = [state_c]
    for cur in llog['passes'][:-1]:
        g = cur['grow']
        st = dict(states[-1])
        wl = list(st['widths'])
        hl = list(st['heights'])
        ci, ri = g['cell']
        wl[ci] = g['to'][0]
        hl[ri] = g['to'][1]
        st['widths'] = wl
        st['heights'] = hl
        states.append(st)
    states[-1] = state_f
    return states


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


def probe(labels, llog, state_c, state_f):
    """Печать модели шага 7 (для сверки, без рендера)."""
    kinds = {}
    for lb in labels:
        kinds[lb['kind']] = kinds.get(lb['kind'], 0) + 1
    print('labels: %d %s' % (len(labels), kinds))
    print('geometry: %g x %g -> %g x %g'
          % (sum(state_c['widths']), sum(state_c['heights']),
             sum(state_f['widths']), sum(state_f['heights'])))
    print('passes: %d, grows: %d' % (len(llog['passes']), llog['grows']))
    for p in llog['passes']:
        g = p['grow']
        print('  pass: placed %d, grow: %s'
              % (len(p['placed']),
                 ('%s cell=%s %g->%g x %g->%g' % (g['id'], g['cell'],
                                                  g['from'][0], g['to'][0],
                                                  g['from'][1], g['to'][1]))
                 if g else '-'))
    for lb in labels:
        r = lb['rect']
        print('  %-8s %-22s %-9s (%7.1f,%7.1f,%6.1f,%5.1f) cell=%s %r'
              % (lb['kind'], lb['id'], lb['place'], r[0], r[1], r[2], r[3],
                 lb['cell'], lb['text'][:28]))


def main(probe_only=False):
    diagram = Diagram(path=EX2)
    grid, items = grid3.build_network(diagram)
    widths, heights = list(grid.widths), list(grid.heights)
    for item in grid3.placement_order(items):
        widths, heights = grid3.place(grid, item, widths, heights)
    flows = route_sequence_flows(diagram, grid, items, widths, heights)
    state0 = compress5.build_state(grid, items, diagram, flows, widths, heights)
    state_c, _log = compress5.compress(state0)
    state_f, labels, llog = labels7.place_labels(state_c, diagram, grid, items)
    if probe_only:
        probe(labels, llog, state_c, state_f)
        return
    states = pass_states(state_c, state_f, llog)
    geoms = [geom_of(st, diagram, grid, items) for st in states]
    geom_f = geoms[-1]
    total_w, total_h = sum(state_f['widths']), sum(state_f['heights'])
    plan = make_plan(total_w, total_h, grid.n_branches)
    frames = build_frames(llog)
    svgs = [svg_frame(geoms[g], plan, items, labs, cross)
            for g, labs, cross in frames]
    print('frames:', len(svgs), flush=True)
    paths = shoot_frames(svgs, plan['fh'])
    imgs = prepare_frames(paths, crop=False)
    durations = [START_HOLD] + [STEP_HOLD] * (len(imgs) - 2) + [END_HOLD]
    os.makedirs(IMAGES, exist_ok=True)
    gif = save_gif(imgs, os.path.join(IMAGES, GIF_NAME), durations, colors=32)
    kpng = PNG_FW / float(FW)
    hi_plan = make_plan(total_w, total_h, grid.n_branches, width=PNG_FW,
                        margin=MARGIN * kpng)
    hi_svg = svg_frame(geom_f, hi_plan, items, llog['passes'][-1]['placed'],
                       None)
    hi_path = shoot_frames([hi_svg], hi_plan['fh'], hi_plan['fw'],
                           WORK / 'png')[0]
    png = os.path.join(IMAGES, PNG_NAME)
    shutil.copyfile(hi_path, png)
    print('gif:', gif)
    print('png:', png, hi_plan['fw'], 'x', hi_plan['fh'])


if __name__ == '__main__':
    main(probe_only='--probe' in sys.argv)

