"""Desktop host start/stop with a dummy engine server on an ephemeral port."""
import io
import json
import os
from pathlib import Path
import queue
import socket
import sys
import tempfile
import threading
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'desktop'), str(ROOT / 'tools')]

# Same owner-pipe contract as wizza_server.py: serve /health until stdin closes.
DUMMY = r'''
import json, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps(dict(service='wizza', loaded=True, model='dummy')).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *args):
        pass
server = HTTPServer(('127.0.0.1', int(sys.argv[sys.argv.index('--port') + 1])), Handler)
def owner():
    while sys.stdin.read(1):
        pass
    server.shutdown()
threading.Thread(target=owner, daemon=True).start()
server.serve_forever(poll_interval=0.05)
server.server_close()
'''


class Model:
    key = 'dummy'
    backend = arch = 'none'
    total_gib = 1.0
    expert_count = 0
    context_length = 8192
    primary_gguf = Path('dummy.gguf')


def load_host():
    fake = types.ModuleType('wizza_launcher')
    model = Model()
    fake.MODES = ('focus',)
    fake._library = lambda: [model]
    fake._restore = lambda models: (None, 'focus', '')
    fake._has_modes = lambda m: False
    fake._qwen = lambda m: False
    fake._label = lambda m: 'Dummy'
    fake._identity = lambda m, mode: 'dummy'
    fake._prepare = lambda m, mode: 'dummy.json'
    fake.probe_hardware = lambda root: types.SimpleNamespace(
        primary_gpu=None, cpu_brand='', logical_cores=1, physical_cores=1, ram_total_gib=1)
    saved = sys.modules.get('wizza_launcher'), sys.stdout, list(sys.path)
    sys.modules['wizza_launcher'] = fake
    try:
        import host
    finally:
        sys.stdout = saved[1]
        sys.path[:] = saved[2]
        if saved[0] is None:
            del sys.modules['wizza_launcher']
        else:
            sys.modules['wizza_launcher'] = saved[0]
    return host


class Lines(io.TextIOBase):
    def __init__(self):
        self.states = queue.Queue()

    def write(self, text):
        if text.strip():
            self.states.put(json.loads(text))
        return len(text)


class HostLifecycle(unittest.TestCase):
    def setUp(self):
        self.host = load_host()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        (root / 'server').mkdir()
        (root / 'server/wizza_server.py').write_text(DUMMY, encoding='utf-8')
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            self.port = s.getsockname()[1]
        self.lines = Lines()
        self.host.root, self.host.log = root, root / 'engine.log'
        self.host.PORT, self.host.output = self.port, self.lines
        self.host.inbox = queue.Queue()
        stdin, sys.stdin = sys.stdin, io.StringIO()
        self.addCleanup(setattr, sys, 'stdin', stdin)
        # main() starts its own stdin reader; feed the inbox directly instead.
        self.host.listen = lambda: None
        self.thread = threading.Thread(target=self.host.main, daemon=True)
        self.thread.start()
        self.addCleanup(self.finish)

    def finish(self):
        self.host.inbox.put(None)
        self.thread.join(15)
        self.assertFalse(self.thread.is_alive())

    def send(self, **msg):
        self.host.inbox.put(msg)

    def until(self, status):
        for _ in range(20):
            state = self.lines.states.get(timeout=10)
            if state['status'] == status:
                return state
        self.fail('never reached ' + status)

    def assert_port_free(self):
        with socket.socket() as s:
            if os.name != 'nt':
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(('127.0.0.1', self.port))

    def start(self):
        self.send(action='init')
        self.assertEqual(self.until('offline')['error'], '')
        self.send(action='start', index=0, key='dummy')
        self.assertTrue(self.until('online')['owned'])

    def test_stop_ends_child_and_frees_port(self):
        self.start()
        self.send(action='stop')
        state = self.until('offline')
        self.assertEqual((state['owned'], state['error']), (False, ''))
        self.assert_port_free()

    def test_closing_the_owner_ends_child(self):
        self.start()
        self.finish()
        self.assert_port_free()

    def test_foreign_listener_is_left_running(self):
        with socket.socket() as other:
            other.bind(('127.0.0.1', self.port))
            other.listen()
            self.send(action='init')
            self.assertIn('busy', self.until('busy')['error'])
            self.send(action='stop')
            self.until('busy')
            self.finish()
            socket.create_connection(('127.0.0.1', self.port), timeout=2).close()


class MissingEncoder(unittest.TestCase):
    @unittest.skipIf(os.name == 'nt', 'Linux guidance')
    def test_linux_message_does_not_point_at_windows_archive(self):
        import setup_studio_files as setup
        with tempfile.TemporaryDirectory() as tmp:
            root, vision = setup.root, setup.vision
            setup.root, setup.vision = Path(tmp), Path(tmp) / 'vision'
            try:
                with self.assertRaises(SystemExit) as caught:
                    setup.install()
                self.assertFalse(setup.vision.exists())
            finally:
                setup.root, setup.vision = root, vision
        self.assertNotIn('Windows x64 .7z', str(caught.exception))
        self.assertIn('native-v2/build-linux-vision.sh', str(caught.exception))


if __name__ == '__main__':
    unittest.main()
