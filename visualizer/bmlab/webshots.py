"""Скриншоты через headless Chrome (Selenium) + локальный мини-сервер."""
import json
import os
import threading
from functools import partial
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler


def start_server(web_dir, states_dir, port=0):
    """Мини-сервер: статика из web_dir, состояния кадров — из states_dir."""

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def translate_path(self, path):
            rel = path.split('?')[0]
            if rel.startswith('/states/'):
                return os.path.join(states_dir, rel[len('/states/'):])
            return super().translate_path(path)

    handler = partial(Handler, directory=web_dir)
    httpd = ThreadingHTTPServer(('127.0.0.1', port), handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, httpd.server_address[1]


def write_state(states_dir, index, state):
    os.makedirs(states_dir, exist_ok=True)
    path = os.path.join(states_dir, '%d.json' % index)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(state, f, ensure_ascii=False)


class Shooter:
    """Один браузер на серию кадров."""

    def __init__(self, web_dir, states_dir, width=1200, height=800, dpr=1):
        self.web_dir = web_dir
        self.states_dir = states_dir
        self.width = width
        self.height = height
        self.dpr = dpr
        self.httpd, self.port = start_server(web_dir, states_dir)
        self.base = 'http://127.0.0.1:%d' % self.port
        self.driver = None
        self._frame_no = 0

    def _ensure(self):
        if self.driver is not None:
            return
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options
        opts = Options()
        opts.add_argument('--headless=new')
        opts.add_argument('--disable-gpu')
        opts.add_argument('--hide-scrollbars')
        opts.add_argument('--force-device-scale-factor=%d' % self.dpr)
        opts.add_argument('--window-size=%d,%d' % (self.width, self.height))
        self.driver = webdriver.Chrome(options=opts)
        self.driver.set_window_size(self.width, self.height)

    def shoot_state(self, state, out_path, timeout=20):
        """Записать состояние и снять скриншот."""
        self._ensure()
        idx = self._frame_no
        self._frame_no += 1
        write_state(self.states_dir, idx, state)
        from selenium.webdriver.support.ui import WebDriverWait
        self.driver.get('%s/viewer.html?f=%d' % (self.base, idx))
        WebDriverWait(self.driver, timeout).until(
            lambda d: d.execute_script('return window.__ready === true'))
        self.driver.save_screenshot(out_path)
        return out_path

    def close(self):
        if self.driver is not None:
            try:
                self.driver.quit()
            finally:
                self.driver = None
        self.httpd.shutdown()
