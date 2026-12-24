"""Шаг 6: потоки сообщений и ассоциации — GIF на examples/2.

Кадр — схема целиком (пулы и «чёрный ящик»): рамки пулов и дорожек, элементы
(контейнеры — с внутренностями), артефакты, линии тока шага 4. Поверх — линии
шага: сообщения (пунктир; створы резерва линий, коридор, развод наложений;
внутри процесса и межпроцессные — вплоть до потока на пул и «чёрный ящик») и
ассоциации (точки: к артефакту и «элемент ↔ элемент», в т.ч. с концом внутри
подпроцесса). Кадры: старт (без линий шага), затем линии появляются по одной —
сначала сообщения, затем ассоциации; финальный кадр — отдельным PNG в 2x.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bmlab import model
from bmlab.gifs import prepare_frames, save_gif
from bmlab.model import Diagram
from step3_gif import artifact_svg, element_svg
from step4_gif import flow_svg

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))   # visualizer
REPO_ROOT = os.path.dirname(SCRIPT_DIR)                   # корень репозитория
EX2 = os.path.join(REPO_ROOT, 'examples', '2', '2.bpmn')
IMAGES = os.path.join(REPO_ROOT, 'docs', 'images', 'example-2')
WORK = Path(tempfile.gettempdir()) / 'bpmn-layout-viz' / 'step6'
FRAMES = WORK / 'frames'

FW = 1200                       # ширина кадра GIF, px
PNG_FW = 2400                   # ширина финального PNG (2x от кадра GIF), px
MARGIN = 22.0                   # поля кадра, px
DPR = 2                         # рендер в 2x и уменьшение (сглаживание)
START_HOLD, STEP_HOLD, END_HOLD = 1500, 700, 2400   # мс

INK = '#111111'
POOL_INK = '#3E3E3E'            # рамка пула
LANE_INK = '#8C8C8C'            # границы дорожек
POOL_SW = 1.0
LANE_SW = 0.5
ASSOC_SW = 0.9                  # штрих линии ассоциации
ASSOC_DASH = (2.0, 3.4)         # точки ассоциации

GIF_NAME = 'step-06-message-association.gif'
PNG_NAME = 'step-06-message-association.png'


def assoc_svg(wps, X, Y, s, k):
    """Линия ассоциации: ломаная пунктиром-точками (без наконечника)."""
    d = 'M' + 'L'.join('%.2f %.2f' % (X(p[0]), Y(p[1])) for p in wps)
    return ('<path d="%s" fill="none" stroke="%s" stroke-width="%.2f" '
            'stroke-dasharray="%.1f %.1f" stroke-linecap="round"/>'
            % (d, INK, ASSOC_SW * k, ASSOC_DASH[0] * k, ASSOC_DASH[1] * k))


def shift(wps, ox, oy):
    return [(p[0] + ox, p[1] + oy) for p in wps]


def collect(diagram):
    """Блоки схемы + все линии шага 6 (в координатах схемы).

    Возвращает {'blocks', 'msgs', 'assocs', 'bbox'}: blocks — как у
    `scheme_blocks` (процессы с ox/oy и рамками пулов/дорожек, «чёрные
    ящики»); msgs — все потоки сообщений (внутри процессов, затем
    межпроцессные); assocs — все ассоциации процессов; bbox — габарит схемы.
    """
    blocks = model.scheme_blocks(diagram)
    msgs, assocs = [], []
    xs0 = ys0 = 1e18
    xs1 = ys1 = -1e18
    for b in blocks:
        if b['kind'] != 'process':
            continue
        ox, oy = b['ox'], b['oy']
        geom = b['layout']['geom']
        for f in geom['msg_flows']:
            msgs.append({'id': f['id'], 'kind': 'message',
                         'waypoints': shift(f['waypoints'], ox, oy),
                         'name': f.get('name', ''), 'label': (0, 0)})
        for a in geom['assoc']:
            assocs.append({'id': a['id'],
                           'waypoints': shift(a['waypoints'], ox, oy)})
        for eid, box in geom['boxes'].items():
            xs0, ys0 = min(xs0, box[0] + ox), min(ys0, box[1] + oy)
            xs1 = max(xs1, box[0] + box[2] + ox)
            ys1 = max(ys1, box[1] + box[3] + oy)
        for r in b.get('shapes', {}).values():
            xs0, ys0 = min(xs0, r['x']), min(ys0, r['y'])
            xs1, ys1 = max(xs1, r['x'] + r['w']), max(ys1, r['y'] + r['h'])
    for f in model.route_cross_message_flows(diagram, blocks):
        msgs.append({'id': f['id'], 'kind': 'message',
                     'waypoints': list(f['waypoints']),
                     'name': f.get('name', ''), 'label': (0, 0)})
        for px, py in f['waypoints']:
            xs0, ys0 = min(xs0, px), min(ys0, py)
            xs1, ys1 = max(xs1, px), max(ys1, py)
    for b in blocks:
        if b['kind'] != 'box':
            continue
        r = b['rect']
        xs0, ys0 = min(xs0, r['x']), min(ys0, r['y'])
        xs1, ys1 = max(xs1, r['x'] + r['w']), max(ys1, r['y'] + r['h'])
    return {'blocks': blocks, 'msgs': msgs, 'assocs': assocs,
            'bbox': (xs0, ys0, xs1, ys1)}


def make_plan(bbox, width=FW, margin=MARGIN):
    """Масштаб и размер кадра по габариту схемы."""
    bx0, by0, bx1, by1 = bbox
    bw, bh = bx1 - bx0, by1 - by0
    scale = (width - 2 * margin) / bw
    fh = int(round(bh * scale + 2 * margin))
    return {'scale': scale, 'fw': width, 'fh': fh, 'k': width / float(FW),
            'ox': margin, 'oy': margin, 'bw': bw, 'bh': bh}


def draw_layout(layout, ox, oy, X, Y, s, k):
    """Структура в кадре: элементы, артефакты, рамки групп, линии тока,
    контейнеры — рекурсивно (внутренности в рамке подпроцесса)."""
    geom = layout['geom']
    items = {it['id']: it for it in layout['items']}
    parts = []
    for g in model.group_frames(layout['items'], geom['boxes']):
        parts.append('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" '
                     'fill="none" stroke="%s" stroke-width="%.2f" '
                     'stroke-dasharray="%.1f %.1f"/>'
                     % (X(g['x'] + ox), Y(g['y'] + oy), g['w'] * s,
                        g['h'] * s, LANE_INK, 0.6 * k, 4.0 * k, 3.0 * k))
    for eid, box in geom['boxes'].items():
        it = items.get(eid)
        if it is None:
            continue
        parts.append(element_svg(it, X(box[0] + ox + box[2] / 2.0),
                                 Y(box[1] + oy + box[3] / 2.0), s, k))
    for pls in geom['places'].values():
        for pl in pls:
            parts.append(artifact_svg(pl['art'], X(pl['x'] + ox),
                                      Y(pl['y'] + oy), s, k))
    for f in geom['flows']:
        fl = dict(f, waypoints=shift(f['waypoints'], ox, oy))
        fl.setdefault('label', (0.0, 0.0))
        parts.append(flow_svg(fl, X, Y, s, k))
    for eid, child in layout.get('parts', {}).items():
        b = geom['boxes'][eid]
        cx0, cy0, _x1, _y1 = model.content_bbox(child['geom'])
        parts += draw_layout(child, ox + b[0] + model.SUBPROCESS_PAD - cx0,
                             oy + b[1] + model.SUBPROCESS_HEADER - cy0,
                             X, Y, s, k)
    return parts


def rect_svg(r, X, Y, s, color, sw):
    return ('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="none" '
            'stroke="%s" stroke-width="%.2f"/>'
            % (X(r['x']), Y(r['y']), r['w'] * s, r['h'] * s, color, sw))


def svg_frame(scheme, plan, n_msg, n_assoc):
    """SVG-кадр схемы: пулы/дорожки, элементы, линии тока, n_msg сообщений,
    n_assoc ассоциаций."""
    s, fw, fh, k = plan['scale'], plan['fw'], plan['fh'], plan['k']
    bx0, by0 = scheme['bbox'][0], scheme['bbox'][1]

    def X(x):
        return plan['ox'] + (x - bx0) * s

    def Y(y):
        return plan['oy'] + (y - by0) * s

    parts = []
    pools = []
    for b in scheme['blocks']:
        if b['kind'] == 'box':
            pools.append(rect_svg(b['rect'], X, Y, s, POOL_INK, POOL_SW * k))
            continue
        shapes = b.get('shapes', {})
        for sid, r in shapes.items():
            if b.get('pool') and sid == b['pool']:
                pools.append(rect_svg(r, X, Y, s, POOL_INK, POOL_SW * k))
            else:
                parts.append(rect_svg(r, X, Y, s, LANE_INK, LANE_SW * k))
    parts = pools + parts
    for b in scheme['blocks']:
        if b['kind'] != 'process':
            continue
        parts += draw_layout(b['layout'], b['ox'], b['oy'], X, Y, s, k)
    for fl in scheme['msgs'][:n_msg]:
        parts.append(flow_svg(fl, X, Y, s, k))
    for a in scheme['assocs'][:n_assoc]:
        parts.append(assoc_svg(a['waypoints'], X, Y, s, k))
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


def probe(scheme, plan):
    """Печать модели шага 6 (для сверки, без рендера)."""
    print('message flows: %d, associations: %d'
          % (len(scheme['msgs']), len(scheme['assocs'])))
    print('scheme geometry: %.0f x %.0f (scale %.4f, frame %d x %d)'
          % (plan['bw'], plan['bh'], plan['scale'], FW, plan['fh']))
    for fl in scheme['msgs']:
        print('  msg  %-14s %s' % (fl['id'], ' '.join('(%.1f,%.1f)' % p
                                                      for p in fl['waypoints'])))
    for a in scheme['assocs']:
        print('  assoc %-20s %s' % (a['id'], ' '.join('(%.1f,%.1f)' % p
                                                      for p in a['waypoints'])))


def main(probe_only=False):
    diagram = Diagram(path=EX2)
    scheme = collect(diagram)
    plan = make_plan(scheme['bbox'])
    if probe_only:
        probe(scheme, plan)
        return
    n_msg, n_assoc = len(scheme['msgs']), len(scheme['assocs'])
    states = [(0, 0)]
    states += [(i + 1, 0) for i in range(n_msg)]
    states += [(n_msg, j + 1) for j in range(n_assoc)]
    durations = [START_HOLD] + [STEP_HOLD] * (len(states) - 1)
    durations[-1] += END_HOLD
    svgs = [svg_frame(scheme, plan, nm, na) for nm, na in states]
    print('frames:', len(svgs), flush=True)
    paths = shoot_frames(svgs, plan['fh'])
    frames = prepare_frames(paths, crop=False)
    os.makedirs(IMAGES, exist_ok=True)
    gif = save_gif(frames, os.path.join(IMAGES, GIF_NAME), durations,
                   colors=32)
    kpng = PNG_FW / float(FW)
    hi_plan = make_plan(scheme['bbox'], width=PNG_FW, margin=MARGIN * kpng)
    nm, na = states[-1]
    hi_path = shoot_frames([svg_frame(scheme, hi_plan, nm, na)],
                           hi_plan['fh'], hi_plan['fw'], WORK / 'png')[0]
    png = os.path.join(IMAGES, PNG_NAME)
    shutil.copyfile(hi_path, png)
    print('gif:', gif)
    print('png:', png, hi_plan['fw'], 'x', hi_plan['fh'])


if __name__ == '__main__':
    main(probe_only='--probe' in sys.argv)
