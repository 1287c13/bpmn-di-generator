"""Сверка порта с прототипом на `.bpmn`-кейсах.

    python tests/bpmn-di/run.py examples/1/1.bpmn examples/2/2.bpmn

Для каждого файла:
  1. `reference.py` готовит модель (`BpmnDefinitions` в JSON) и эталонную
     геометрию шагов 1–5 (сам прототип `bpmn-di-generator.py`);
  2. `port.js` в headless Chrome считает ту же геометрию портом;
  3. числа сравниваются с допуском `TOL`.

Режимы: `--di` — итоговый DI-словарь порта против `generate_di_layer`
прототипа; `--no-bounds` — модель без `bounds` (`bounds: null` у всех узлов)
против модели, где `bounds` равны `DEFAULT_SIZES` (геометрия должна совпасть).

Код возврата — 0, если все кейсы совпали.
"""

import html
import importlib.util
import io
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CHROME = [
    r'C:\Program Files\Google\Chrome\Application\chrome.exe',
    r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
]
TOL = 1e-6

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>port</title></head>
<body>
<script type="application/json" id="model">%s</script>
<pre id="out"></pre>
<script type="module">
import { runModel } from './port.js';
const out = document.getElementById('out');
try {
  const model = JSON.parse(document.getElementById('model').textContent);
  out.textContent = JSON.stringify(runModel(model));
} catch (error) {
  out.textContent = JSON.stringify({ error: String(error && error.stack || error) });
}
</script>
</body></html>
"""


GEN_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>generator</title></head>
<body>
<script type="application/json" id="model">%s</script>
<pre id="out"></pre>
<script type="module">
import { runGenerator } from './port.js';
const out = document.getElementById('out');
try {
  const model = JSON.parse(document.getElementById('model').textContent);
  out.textContent = JSON.stringify(runGenerator(model));
} catch (error) {
  out.textContent = JSON.stringify({ error: String(error && error.stack || error) });
}
</script>
</body></html>
"""


DI_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>di</title></head>
<body>
<script type="application/json" id="model">%s</script>
<pre id="out"></pre>
<script type="module">
import { runDi } from './port.js';
const out = document.getElementById('out');
try {
  const model = JSON.parse(document.getElementById('model').textContent);
  out.textContent = JSON.stringify(runDi(model));
} catch (error) {
  out.textContent = JSON.stringify({ error: String(error && error.stack || error) });
}
</script>
</body></html>
"""


NO_BOUNDS_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>no-bounds</title></head>
<body>
<script type="application/json" id="model">%s</script>
<pre id="out"></pre>
<script type="module">
import { runNoBounds } from './port.js';
const out = document.getElementById('out');
try {
  const model = JSON.parse(document.getElementById('model').textContent);
  out.textContent = JSON.stringify(runNoBounds(model));
} catch (error) {
  out.textContent = JSON.stringify({ error: String(error && error.stack || error) });
}
</script>
</body></html>
"""


def load_reference():
    spec = importlib.util.spec_from_file_location(
        'ref_module', os.path.join(HERE, 'reference.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def browser():
    for path in CHROME:
        if os.path.exists(path):
            return path
    return None


def serve(root):
    """Локальный HTTP-сервер: ES-модули из `file://` Chrome не грузит."""
    import http.server
    import threading

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=root, **kwargs)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


def run_port(model, chrome, base_url):
    page = os.path.join(HERE, '_harness.html')
    with io.open(page, 'w', encoding='utf-8') as f:
        f.write(PAGE % json.dumps(model, ensure_ascii=False))
    url = '%s/tests/bpmn-di/_harness.html' % base_url
    proc = subprocess.run([
        chrome, '--headless=new', '--disable-gpu',
        '--virtual-time-budget=20000',
        '--dump-dom', url,
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    dom = proc.stdout.decode('utf-8', 'replace')
    match = re.search(r'<pre id="out">(.*?)</pre>', dom, re.S)
    if not match:
        raise RuntimeError('harness: нет <pre id="out"> в выводе Chrome')
    text = html.unescape(match.group(1)).strip()
    if not text:
        raise RuntimeError('harness: пустой результат (модуль не загрузился?)')
    data = json.loads(text)
    if 'error' in data:
        raise RuntimeError('harness: ' + data['error'])
    return data


def run_generator(model, chrome, base_url):
    """Прогон генератора порта: вся геометрия должна быть заполнена."""
    page = os.path.join(HERE, '_gen.html')
    with io.open(page, 'w', encoding='utf-8') as f:
        f.write(GEN_PAGE % json.dumps(model, ensure_ascii=False))
    url = '%s/tests/bpmn-di/_gen.html' % base_url
    proc = subprocess.run([
        chrome, '--headless=new', '--disable-gpu',
        '--virtual-time-budget=20000',
        '--dump-dom', url,
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    dom = proc.stdout.decode('utf-8', 'replace')
    match = re.search(r'<pre id="out">(.*?)</pre>', dom, re.S)
    if not match:
        raise RuntimeError('generator: нет <pre id="out"> в выводе Chrome')
    text = html.unescape(match.group(1)).strip()
    if not text:
        raise RuntimeError('generator: пустой результат')
    data = json.loads(text)
    if 'error' in data:
        raise RuntimeError('generator: ' + data['error'])
    return data


def run_port_di(model, chrome, base_url):
    """Итоговый DI-словарь порта (для сверки «пиксель в пиксель»)."""
    page = os.path.join(HERE, '_di.html')
    with io.open(page, 'w', encoding='utf-8') as f:
        f.write(DI_PAGE % json.dumps(model, ensure_ascii=False))
    url = '%s/tests/bpmn-di/_di.html' % base_url
    proc = subprocess.run([
        chrome, '--headless=new', '--disable-gpu',
        '--virtual-time-budget=600000',
        '--dump-dom', url,
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=900)
    dom = proc.stdout.decode('utf-8', 'replace')
    match = re.search(r'<pre id="out">(.*?)</pre>', dom, re.S)
    if not match:
        raise RuntimeError('generator: нет <pre id="out"> в выводе Chrome')
    text = html.unescape(match.group(1)).strip()
    if not text:
        raise RuntimeError('generator: пустой результат')
    data = json.loads(text)
    if 'error' in data:
        raise RuntimeError('generator: ' + data['error'])
    return data


def run_port_no_bounds(model, chrome, base_url):
    """Прогон «модель без bounds»: `bounds: null` против `bounds = DEFAULT_SIZES`."""
    page = os.path.join(HERE, '_no_bounds.html')
    with io.open(page, 'w', encoding='utf-8') as f:
        f.write(NO_BOUNDS_PAGE % json.dumps(model, ensure_ascii=False))
    url = '%s/tests/bpmn-di/_no_bounds.html' % base_url
    proc = subprocess.run([
        chrome, '--headless=new', '--disable-gpu',
        '--virtual-time-budget=600000',
        '--dump-dom', url,
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=900)
    dom = proc.stdout.decode('utf-8', 'replace')
    match = re.search(r'<pre id="out">(.*?)</pre>', dom, re.S)
    if not match:
        raise RuntimeError('no-bounds: нет <pre id="out"> в выводе Chrome')
    text = html.unescape(match.group(1)).strip()
    if not text:
        raise RuntimeError('no-bounds: пустой результат')
    data = json.loads(text)
    if 'error' in data:
        raise RuntimeError('no-bounds: ' + data['error'])
    return data


def diff_float(path, a, b, out):
    if a is None or b is None:
        if a != b:
            out.append('%s: %r != %r' % (path, a, b))
        return
    if abs(a - b) > TOL:
        out.append('%s: %r != %r' % (path, a, b))


def compare(structure, a, b, path, out):
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append('%s: длина %d != %d' % (path, len(a), len(b)))
            return
        for i, (xa, xb) in enumerate(zip(a, b)):
            compare(structure, xa, xb, '%s[%d]' % (path, i), out)
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for key in a:
            if key not in b:
                out.append('%s.%s: нет в порте' % (path, key))
                continue
            compare(structure, a[key], b[key], '%s.%s' % (path, key), out)
        for key in b:
            if key not in a:
                out.append('%s.%s: лишнее в порте' % (path, key))
        return
    if isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            out.append('%s: %r != %r' % (path, a, b))
        return
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        diff_float(path, a, b, out)
        return
    if a != b:
        out.append('%s: %r != %r' % (path, a, b))


def run_case(path, chrome, ref, base_url, smoke=False, di_mode=False,
             no_bounds_mode=False):
    name = os.path.basename(path)
    if no_bounds_mode:
        got = run_port_no_bounds(ref.build_model(path), chrome, base_url)
        diffs = []
        compare(True, got['noBounds'], got['defaults'],
                name + ' (bounds: null vs DEFAULT_SIZES)', diffs)
        if diffs:
            print('FAIL %s (модель без bounds): %d расхождений' % (name, len(diffs)))
            for line in diffs[:25]:
                print('   ', line)
            return False
        print('OK   %s: модель без bounds совпала с bounds=DEFAULT_SIZES '
              '(%d фигур, %d рёбер)' % (
                  name, len(got['noBounds']['shapes']),
                  len(got['noBounds']['edges'])))
        return True
    payload = {
        'model': ref.build_model(path),
        'reference': None if (smoke or di_mode) else ref.reference(path),
        'di': ref.di_layer(path) if di_mode else None,
    }
    # Кортежи прототипа (точки, боксы) через JSON становятся списками — как в
    # порте; сравниваем одинаковые формы.
    payload = json.loads(json.dumps(payload, ensure_ascii=False))
    if di_mode:
        got = run_port_di(payload['model'], chrome, base_url)
        diffs = []
        compare(True, got, payload['di'], name, diffs)
        if diffs:
            print('FAIL %s (DI): %d расхождений' % (name, len(diffs)))
            for line in diffs[:25]:
                print('   ', line)
            return False
        print('OK   %s: DI-слой совпал с прототипом (%d фигур, %d рёбер)' % (
            name, len(got['shapes']), len(got['edges'])))
        return True
    diffs = []
    if not smoke:
        got = run_port(payload['model'], chrome, base_url)
        compare(True, got, payload['reference'], name, diffs)
        if diffs:
            print('FAIL %s: %d расхождений' % (name, len(diffs)))
            for line in diffs[:25]:
                print('   ', line)
            return False
        print('OK   %s: шаги 1–5 совпали (%d элементов, %d линий)' % (
            name, len(got['items']), len(got['flows_after'])))

    gen = run_generator(payload['model'], chrome, base_url)
    no_bounds = [n['id'] for n in gen['nodes'] if not n['bounds']]
    no_wps = [f['id'] for f in gen['flows'] if not f['waypoints']]
    if no_bounds or no_wps:
        print('FAIL %s: генератор не заполнил геометрию: без боксов %s, без линий %s'
              % (name, no_bounds, no_wps))
        return False
    print('     генератор: %d фигур, %d линий заполнено' % (
        len(gen['nodes']), len(gen['flows'])))
    return True


def main():
    flags = [ a for a in sys.argv[1:] if a.startswith('--') ]
    args = [ a for a in sys.argv[1:] if not a.startswith('--') ]
    smoke = '--smoke' in flags
    di_mode = '--di' in flags
    no_bounds_mode = '--no-bounds' in flags
    cases = args or [os.path.join(HERE, 'cases', 'simple.bpmn')]
    chrome = browser()
    if chrome is None:
        print('нет Chrome/Edge для запуска порта')
        return 2
    ref = load_reference()
    server, port = serve(ROOT)
    base_url = 'http://127.0.0.1:%d' % port
    ok = True
    for path in cases:
        if not os.path.exists(path):
            print('нет файла:', path)
            ok = False
            continue
        ok = run_case(path, chrome, ref, base_url, smoke, di_mode,
                      no_bounds_mode) and ok
    server.shutdown()
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
