"""CPU-only regression tests for archived product results and failure reporting."""
import json
import unittest
from pathlib import Path
from products_audit import failure_kind

ARMS = json.loads(Path(__file__).with_name("ogbn_products_results.json").read_text("utf8"))["arms"]


class ProductsAudit(unittest.TestCase):
    def test_failures(self):
        for exc, kind in (
            (RuntimeError(ARMS["ClustGDD-Bal"]["error"]), "cpu_oom"),
            (MemoryError(), "cpu_oom"),
            (RuntimeError("CUDA out of memory. Tried to allocate 20 MiB"), "cuda_oom"),
            (RuntimeError("CUDA error: invalid argument"), "other"),
            (ValueError("bad shape"), "other"),
        ):
            with self.subTest(exc=exc):
                self.assertEqual(failure_kind(exc), kind)

    def test_archived_totals(self):
        fast, base = ARMS["FastClustGDD"], ARMS["+ PA-FTR"]
        for arm in (fast, base):
            total = sum(arm[k+"_s"] for k in ("prop", "teacher", "cluster", "coarsen", "refine"))
            self.assertAlmostEqual(total, arm["distill_s"])
        self.assertEqual(round(base["distill_s"] / fast["distill_s"], 1), 10.8)
        self.assertEqual(round(fast["gcn"]["test_acc"] - base["gcn"]["test_acc"], 2), 4.05)


if __name__ == "__main__":
    unittest.main()
