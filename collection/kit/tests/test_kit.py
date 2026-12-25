import importlib.util
import sys
import unittest
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("export_snapshot", ROOT / "export_snapshot.py")
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
spec2 = importlib.util.spec_from_file_location("run_campaign", ROOT / "run_campaign.py")
r = importlib.util.module_from_spec(spec2)
sys.modules[spec2.name] = r
spec2.loader.exec_module(r)


class KitTests(unittest.TestCase):
    def test_system_schemas(self):
        for p in (ROOT / "systems").glob("*.yaml"):
            config = yaml.safe_load(p.read_text(encoding="utf-8"))
            if config.get("runtime") == "docker-compose":
                self.assertEqual(config.get("mode"), "DEV")
                self.assertGreaterEqual(len(config.get("services", [])), 5)
                self.assertIn("alpine_manifest_sha256", config.get("pins", {}))
            else:
                self.assertTrue(m.validate_config(config))

    def test_windows_are_fixed(self):
        self.assertEqual(
            m.WINDOWS,
            {"baseline": (-180, -60), "normal": (-60, 0), "fault": (0, 60), "label": (61, 181)},
        )

    def test_missing_channel_mask_zero(self):
        n = 2
        case = {
            "case": "x",
            "names": ["a", "b"],
            "edges": [],
            "cutoff": 0,
            "fault": [[[0] * 16] * 2] * 2,
            "root": [[0] * 54] * 2,
            "old_root": [[0] * 38] * 2,
            "max_z": [0, 0],
        }
        out = m.export_snapshot(case, {"traffic": [1, 2]}, [], [])
        self.assertEqual(out["channel_mask"][5], [0, 0])
        self.assertEqual(out["edges"], [])

    def test_future_edge_excluded(self):
        n = 1
        case = {
            "case": "x",
            "names": ["a"],
            "cutoff": 5,
            "fault": [[[0] * 16]] * 2,
            "root": [[0] * 54],
            "old_root": [[0] * 38],
            "max_z": [0],
        }
        out = m.export_snapshot(case, {}, [("a", "a", 4), ("a", "a", 5)])
        self.assertEqual(out["edges"], [[0, 0]])

    def test_resume_skips_completed(self):
        self.assertEqual(
            r.next_case([{"case_id": "a"}, {"case_id": "b"}], {"a": {"status": "done-valid"}})[
                "case_id"
            ],
            "b",
        )

    def test_digest(self):
        import tempfile

        fd, name = tempfile.mkstemp(dir=ROOT)
        import os

        os.close(fd)
        path = Path(name)
        path.write_bytes(b"abc")
        self.assertEqual(
            r.digest(path), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        )
        path.unlink()


if __name__ == "__main__":
    unittest.main()
