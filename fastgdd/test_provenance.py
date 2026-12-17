"""Run with python fastgdd/test_provenance.py. No GPU or project writes needed."""
import json
from pathlib import Path
import tempfile
import unittest

from provenance import current, identity, marker, promote_pilot, save_json, verify_logs


class TestProvenance(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_cache(self):
        config = {"steps": 50}
        v = identity(config)
        log = self.root / "formal_cora_15.jsonl"
        log.write_text("{}")
        self.assertFalse(current(log, v))
        save_json(log.with_suffix(".ok"), marker(log, v))
        self.assertTrue(current(log, v))
        self.assertEqual(verify_logs(self.root, config), "verified")
        self.assertFalse(current(log, dict(v, code_sha256="changed")))
        with self.assertRaises(ValueError):
            verify_logs(self.root, {"steps": 60})
        log.write_text("changed")
        with self.assertRaises(ValueError):
            verify_logs(self.root, config)

    def test_pilot(self):
        target = self.root / "locked.json"
        save_json(target, {"previous": True})
        stats = {"stage2_teacher_gap_pp": {"ogbn-arxiv": 0, "reddit": 0},
                 "stage1_deltas_pp": {"reddit": 0},
                 "stage2_deltas_vs_caar_pp": {"reddit": 0}}
        candidate = {"pilot_summary": stats}
        with self.assertRaises(RuntimeError):
            promote_pilot(self.root, candidate, False)
        for values in stats.values():
            values["reddit"] = -1
            with self.assertRaises(RuntimeError):
                promote_pilot(self.root, candidate, True)
            self.assertEqual(json.loads(target.read_text()), {"previous": True})
            values["reddit"] = 0
        promote_pilot(self.root, candidate, True)
        self.assertEqual(json.loads(target.read_text()), candidate)
        self.assertTrue(list((self.root / "archive").glob("*locked.json")))


if __name__ == "__main__":
    unittest.main()
