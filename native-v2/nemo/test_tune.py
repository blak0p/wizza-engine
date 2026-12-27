"""Nemo AutoTune lifecycle tests. No GGUF contents or CUDA device required."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import nemo_tune as tune


class Trial:
    def __init__(self, target, context, draft=None):
        self.draft = draft
        self.width = 4 if draft else 8
        self.closed = False

    def close(self):
        self.closed = True


class Race(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.profile = Path(tmp.name)/'profile.json'
        self.cfg = dict(nemo_draft=__file__, nemo_target='stub', nemo_race=True)
        for p in (patch.object(tune, 'Decoder', Trial),
                  patch.object(tune, 'profile_path', return_value=self.profile)):
            p.start()
            self.addCleanup(p.stop)

    def test_choose(self):
        for window in (1, 2, 3):
            self.assertEqual(tune.choose({'0':100, str(window):102}), 0)
            self.assertEqual(tune.choose({'0':100, str(window):104}), window)

    def test_cached(self):
        for winner in (2, 0, 'confidence'):
            self.profile.write_text('invalid cache')
            def probe(d, window):
                return [[1, 2]], 90 if window == winner else 70
            with patch.object(tune, 'measure', side_effect=probe) as m:
                for source in ('measured', 'cached'):
                    d, result = tune.select(self.cfg, 65536)
                    self.assertFalse(d.closed)
                    self.assertEqual(result['source'], source)
                    self.assertEqual(result['window'], 3 if winner=='confidence' else winner)
                    self.assertEqual(result.get('confidence', False), winner=='confidence')
                    self.assertEqual(bool(d.draft), bool(winner))
                    self.assertEqual(m.call_count, 5)

    def test_mismatch_and_failure(self):
        for candidate in (([[4]], 130), MemoryError('workspace')):
            with patch.object(tune, 'measure', side_effect=[([[1]], 100), candidate]):
                d, result = tune.select(self.cfg, 65536)
                self.assertFalse(d.draft)
                self.assertEqual(result['source'], 'fallback')
                self.assertFalse(self.profile.exists())

    def test_override(self):
        for draft in (None, 'pack'):
            d, result = tune.select(dict(self.cfg, nemo_race=False, nemo_draft=draft), 65536)
            self.assertEqual(d.draft, draft)
            self.assertFalse(self.profile.exists())


if __name__ == '__main__':
    unittest.main()
