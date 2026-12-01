import json, unittest
from pathlib import Path
import split_manifest as sm

EXPECTED = {"train": ["t1", "t2", "t3", "t6"], "validation": ["t5"], "test": ["t4"]}


class TestManifest(unittest.TestCase):
    def setUp(self):
        self.rows = sm.load()

    def test_fixture_literal(self):
        self.assertEqual([r["record_id"] for r in self.rows], ["t1", "t2", "t3", "t4", "t5", "t6"])
        self.assertEqual([r["text"] for r in self.rows],
                         ["red apple", "green apple", "blue sky", "dark sky", "red fruit", "blue cloud"])
        self.assertEqual([int(r["label"]) for r in self.rows], [1, 1, 0, 0, 1, 0])

    def test_exact_splits(self):
        self.assertEqual(sm.make_manifest(self.rows)["splits"], EXPECTED)

    def test_deterministic_and_order_independent(self):
        a = sm.make_manifest(self.rows)
        b = sm.make_manifest(list(reversed(self.rows)))
        self.assertEqual(a, b)

    def test_disjoint_and_complete(self):
        sm.check_isolation(sm.make_manifest(self.rows), self.rows)

    def test_committed_manifest_matches(self):
        saved = json.loads((Path(sm.HERE) / "manifest.json").read_text())
        self.assertEqual(saved, sm.make_manifest(self.rows))

    def test_group_isolation(self):
        rows = [dict(r, group_id=g) for r, g in zip(self.rows, "AABBCC")]
        m = sm.make_manifest(rows)
        sm.check_isolation(m, rows)

    def test_group_leak_detected(self):
        rows = [dict(r, group_id="A") for r in self.rows]
        bad = {"splits": EXPECTED}
        with self.assertRaises(AssertionError):
            sm.check_isolation(bad, rows)

    def test_time_order(self):
        rows = [dict(r, timestamp=f"2026-01-0{i+1}") for i, r in enumerate(self.rows)]
        s = sm.make_manifest(rows)["splits"]
        self.assertEqual(s["train"], ["t1", "t2", "t3", "t4"])
        self.assertEqual((s["validation"], s["test"]), (["t5"], ["t6"]))

    def test_failures(self):
        with self.assertRaises(ValueError):
            sm.make_manifest(self.rows, ratios=(1, 0, 1))
        with self.assertRaises(ValueError):
            sm.make_manifest(self.rows[:2])
        with self.assertRaises(ValueError):
            sm.make_manifest([])
        dup = Path(__file__).parent / "_dup.csv"
        dup.write_text("record_id,text,label\nt1,a,1\nt1,b,0\n")
        try:
            with self.assertRaises(ValueError):
                sm.load(dup)
        finally:
            dup.unlink()
        bad = Path(__file__).parent / "_bad.csv"
        bad.write_text("record_id,text,label\nt1,a,2\n")
        try:
            with self.assertRaises(ValueError):
                sm.load(bad)
        finally:
            bad.unlink()


if __name__ == "__main__":
    unittest.main()
