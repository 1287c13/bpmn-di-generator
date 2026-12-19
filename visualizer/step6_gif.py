"""Шаг 6: линии сообщений (message flow) и ассоциаций (association) — GIF на examples/1.

Финал раскладки шага 5 (после сжатия): сетка двух тонов, элементы с
артефактами, линии тока (sequence flow, пересчитаны по финалу). Поверх —
линии шага: сообщения (пунктир; порты — створы резерва линий, маршрут по
коридорам, правила — bmlab/msg6.py) и ассоциации (точки, прямая к
артефакту). Кадры: старт (без линий шага), затем линии появляются по одной —
сначала сообщения, затем ассоциации (порядок XML); финальный кадр — отдельным
PNG в 2x разрешении.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bmlab import compress5, grid3, msg6
from bmlab.arrows4 import (VISUAL_INDENT, resolve_artifacts,
                           route_sequence_flows)
from bmlab.gifs import prepare_frames, save_gif
from bmlab.model import Diagram
from step3_gif import artifact_svg, element_svg
from step4_gif import flow_svg
from step5_gif import (BORDER_SW, INK, NETWORK, NETWORK_SW, SUBNET, SUBNET_SW,
                       make_plan)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))   # visualizer
REPO_ROOT = os.path.dirname(SCRIPT_DIR)                   # корень репозитория
EX1 = os.path.join(REPO_ROOT, 'examples', '1', '1.bpmn')
IMAGES = os.path.join(REPO_ROOT, 'docs', 'images')
WORK = Path(tempfile.gettempdir()) / 'bpmn-layout-viz' / 'step6'
FRAMES = WORK / 'frames'

FW = 1200                       # ширина кадра GIF, px
PNG_FW = 2400                   # ширина финального PNG (2x от кадра GIF), px
MARGIN = 22.0                   # поля кадра, px
DPR = 2                         # рендер в 2x и уменьшение (сглаживание)
START_HOLD, STEP_HOLD, END_HOLD = 1500, 700, 2400   # мс

ASSOC_SW = 0.9                  # штрих линии ассоциации
ASSOC_DASH = (2.0, 3.4)         # точки ассоциации

GIF_NAME = 'step-06-message-association.gif'
PNG_NAME = 'step-06-message-association.png'


def assoc_svg(p0, p1, X, Y, s, k):
    """Линия ассоциации: прямая пунктиром-точками (без наконечника)."""
    d = 'M%.2f %.2fL%.2f %.2f' % (X(p0[0]), Y(p0[1]), X(p1[0]), Y(p1[1]))
    return ('<path d="%s" fill="none" stroke="%s" stroke-width="%.2f" '
            'stroke-dasharray="%.1f %.1f" stroke-linecap="round"/>'
            % (d, INK, ASSOC_SW * k, ASSOC_DASH[0] * k, ASSOC_DASH[1] * k))


def svg_frame(geom, plan, items, msg_flows, n_msg, assoc_lines, n_assoc):
    """SVG-кадр: сетка двух тонов, элементы с артефактами, линии тока,
    видимые линии сообщений (n_msg) и ассоциаций (n_assoc)."""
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
    for fl in geom['flows']:                        # линии тока
        parts.append(flow_svg(fl, X, Y, s, k))
    for fl in msg_flows[:n_msg]:                    # сообщения
        parts.append(flow_svg(fl, X, Y, s, k))
    for a in assoc_lines[:n_assoc]:                 # ассоциации
        parts.append(assoc_svg(a['p0'], a['p1'], X, Y, s, k))
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
            'viewBox="0 0 %d %d"><rect x="0" y="0" width="%d" height="%d" '
            'fill="#FFFFFF"/>%s</svg>'
            % (fw, fh, fw, fh, fw, fh, ''.join(parts)))


def build_message_flows(diagram, boxes):
    """Линии сообщений: waypoints по правилам msg6 (порядок XML).

    Линии прокладываются по порядку XML; при наложении коридоров линия,
    которая прокладывается второй, сдвигает свой уровень (см. msg6:
    `message_route(..., avoid=...)`). Подпись — у стрелки (конец линии),
    сбоку от последнего отрезка: над стрелкой, если линия падает вниз, и
    под ней, если поднимается вверх.
    """
    out = []
    routed = []
    for fid, mf in diagram.message_flows.items():
        src, tgt = mf['source'], mf['target']
        if src not in boxes or tgt not in boxes:
            continue
        wps = msg6.message_route(src, tgt, boxes, avoid=routed)
        routed.append(wps)
        dx = VISUAL_INDENT / 2.0
        if wps[-1][1] > wps[-2][1]:            # падение вниз (цель ниже)
            label = (wps[-1][0] + dx, wps[-1][1] - 20.0)
        else:                                  # подъём вверх (цель выше)
            label = (wps[-1][0] + dx, wps[-1][1] + 24.0)
        out.append({
            'id': fid, 'kind': 'message', 'waypoints': wps,
            'label': label, 'name': mf.get('name', ''),
        })
    return out


def build_associations(diagram, boxes, places):
    """Линии ассоциаций: прямая от элемента к его артефакту (порядок XML)."""
    out = []
    for aid, a in diagram.associations.items():
        src, tgt = a['source'], a['target']
        if src in boxes and tgt in diagram.artifacts:
            elem, art = src, tgt
        elif tgt in boxes and src in diagram.artifacts:
            elem, art = tgt, src
        else:
            continue
        rect = None
        for pl in places.get(elem, ()):
            if pl['art']['id'] == art:
                ad = pl['art']
                rect = (pl['x'], pl['y'], ad['w'], ad['h'])
                break
        if rect is None:
            continue
        p0, p1 = msg6.association_route(boxes[elem], rect)
        out.append({'id': aid, 'p0': p0, 'p1': p1})
    return out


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


def probe(msg_flows, assoc_lines):
    """Печать модели шага 6 (для сверки, без рендера)."""
    print('message flows: %d, associations: %d'
          % (len(msg_flows), len(assoc_lines)))
    for fl in msg_flows:
        print('  %-14s %-8s %s' % (fl['id'], fl['name'],
                                   ' '.join('(%.1f,%.1f)' % p
                                            for p in fl['waypoints'])))
    for a in assoc_lines:
        print('  %-14s %.1f,%.1f -> %.1f,%.1f'
              % (a['id'], a['p0'][0], a['p0'][1], a['p1'][0], a['p1'][1]))


def main(probe_only=False):
    diagram = Diagram(path=EX1)
    grid, items = grid3.build_network(diagram)
    widths, heights = list(grid.widths), list(grid.heights)
    for item in grid3.placement_order(items):
        widths, heights = grid3.place(grid, item, widths, heights)
    flows = route_sequence_flows(diagram, grid, items, widths, heights)
    state0 = compress5.build_state(grid, items, diagram, flows, widths, heights)
    state, log = compress5.compress(state0)
    boxes, sflows = compress5.derive(state)
    flow_map = {f['id']: f for f in sflows}
    places = resolve_artifacts(grid, items, state['widths'], state['heights'],
                               flow_map, slots=state['pos'])
    msg_flows = build_message_flows(diagram, boxes)
    assoc_lines = build_associations(diagram, boxes, places)
    if probe_only:
        probe(msg_flows, assoc_lines)
        return
    geom = {'widths': state['widths'], 'heights': state['heights'],
            'boxes': boxes, 'places': places, 'flows': sflows}
    total_w, total_h = sum(state['widths']), sum(state['heights'])
    plan = make_plan(total_w, total_h, grid.n_branches)
    states = [(0, 0)]
    states += [(i + 1, 0) for i in range(len(msg_flows))]
    states += [(len(msg_flows), j + 1) for j in range(len(assoc_lines))]
    durations = [START_HOLD] + [STEP_HOLD] * (len(states) - 1)
    durations[-1] += END_HOLD
    svgs = [svg_frame(geom, plan, items, msg_flows, nm, assoc_lines, na)
            for nm, na in states]
    print('frames:', len(svgs), flush=True)
    paths = shoot_frames(svgs, plan['fh'])
    frames = prepare_frames(paths, crop=False)
    os.makedirs(IMAGES, exist_ok=True)
    gif = save_gif(frames, os.path.join(IMAGES, GIF_NAME), durations,
                   colors=32)
    kpng = PNG_FW / float(FW)
    hi_plan = make_plan(total_w, total_h, grid.n_branches, width=PNG_FW,
                        margin=MARGIN * kpng)
    nm, na = states[-1]
    hi_path = shoot_frames(
        [svg_frame(geom, hi_plan, items, msg_flows, nm, assoc_lines, na)],
        hi_plan['fh'], hi_plan['fw'], WORK / 'png')[0]
    png = os.path.join(IMAGES, PNG_NAME)
    shutil.copyfile(hi_path, png)
    print('gif:', gif)
    print('png:', png, hi_plan['fw'], 'x', hi_plan['fh'])


if __name__ == '__main__':
    main(probe_only='--probe' in sys.argv)
