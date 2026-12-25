"""PNG примеров одним скриптом: `.bpmn` → рендер bpmn-js (headless Chrome) → PNG.

    python visualizer/bmlab/examples_png.py [1 2] [--check]

Конвейер тот же, что у иллюстраций: `visualizer/web/viewer.html` (bpmn-js
viewer) + локальный мини-сервер (`webshots.start_server`), кадр снимается
headless Chrome в окне 1500 × 2300 с `device-scale-factor=2`, затем
обрезается по содержимому (поля — `PAD`). Примеры: исходник `N.bpmn` →
`N.PNG`, результат `N-autolayout.bpmn` → `N-autolayout.PNG`; примеры из
экспорта ЯРБП: `examples/yarbp-N/yarbp-N.bpmn` → `yarbp-N.PNG` (N = 1…11).

`--check` — не писать файлы, а только сверить размер полученного кадра с
тем, что лежит в репозитории.
"""

import io
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'visualizer'))

from bmlab import webshots  # noqa: E402

WEB = os.path.join(ROOT, 'visualizer', 'web')
STATES = os.path.join(tempfile.gettempdir(), 'bpmn_layout_states')
WIDTH, HEIGHT, DPR = 1600, 2400, 2
PAD = 6                       # поле вокруг содержимого в пикселях кадра (@2x)
CHROME = [
    r'C:\Program Files\Google\Chrome\Application\chrome.exe',
    r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
]

CASES = [
    ('1', '1.bpmn', '1.PNG'),
    ('1', '1-autolayout.bpmn', '1-autolayout.PNG'),
    ('2', '2.bpmn', '2.PNG'),
    ('2', '2-autolayout.bpmn', '2-autolayout.PNG'),
]
# Примеры из экспорта ЯРБП (1..11): `examples/yarbp-N/yarbp-N.bpmn` → `yarbp-N.PNG`.
CASES += [('yarbp-%d' % n, 'yarbp-%d.bpmn' % n, 'yarbp-%d.PNG' % n)
          for n in range(1, 12)]


def browser():
    for path in CHROME:
        if os.path.exists(path):
            return path
    return None


def crop(path, pad=PAD):
    """Обрезать кадр по содержимому (не-белые пиксели) с полем `pad`."""
    from PIL import Image, ImageChops

    image = Image.open(path).convert('RGB')
    background = Image.new('RGB', image.size, (255, 255, 255))
    diff = ImageChops.difference(image, background)
    box = diff.getbbox()
    if box is None:
        return image.size
    left = max(0, box[0] - pad)
    top = max(0, box[1] - pad)
    right = min(image.size[0], box[2] + pad)
    bottom = min(image.size[1], box[3] + pad)
    cropped = image.crop((left, top, right, bottom))
    cropped.save(path)
    return cropped.size


def shoot(chrome, base, index, xml, out_path):
    """Снять один кадр: состояние → viewer.html → скриншот → кроп."""
    webshots.write_state(STATES, index, {'xml': xml, 'title': '', 'subtitle': ''})
    url = '%s/viewer.html?f=%d' % (base, index)
    raw = out_path + '.raw.png'
    proc = subprocess.run([
        chrome, '--headless=new', '--disable-gpu', '--hide-scrollbars',
        '--force-device-scale-factor=%d' % DPR,
        '--window-size=%d,%d' % (WIDTH, HEIGHT),
        '--virtual-time-budget=15000',
        '--screenshot=' + raw, url,
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    if not os.path.exists(raw):
        raise RuntimeError('нет скриншота: %s' % proc.stderr.decode('utf-8', 'replace'))
    os.replace(raw, out_path)
    return crop(out_path)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    check = '--check' in sys.argv[1:]
    chrome = browser()
    if chrome is None:
        print('нет Chrome/Edge')
        return 2
    httpd, port = webshots.start_server(WEB, STATES)
    base = 'http://127.0.0.1:%d' % port
    ok = True
    for index, case in enumerate(CASES):
        folder, name, png = case
        stem = png[:-4]
        if args and not (folder in args or stem in args or name in args):
            continue
        xml_path = os.path.join(ROOT, 'examples', folder, name)
        png_path = os.path.join(ROOT, 'examples', folder, png)
        xml = io.open(xml_path, encoding='utf-8').read()
        old = None
        if os.path.exists(png_path):
            from PIL import Image
            old = Image.open(png_path).size
        if check:
            tmp = png_path + '.new.png'
            size = shoot(chrome, base, index, xml, tmp)
            os.remove(tmp)
            same = old is not None and tuple(old) == tuple(size)
            print('%s %s: %s vs %s' % ('OK  ' if same else 'DIFF', png, size, old))
            ok = ok and same
        else:
            size = shoot(chrome, base, index, xml, png_path)
            print('%s -> %s (было %s)' % (png, size, old))
    httpd.shutdown()
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
