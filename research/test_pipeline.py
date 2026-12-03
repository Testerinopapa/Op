import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from generate import generate
from analyze import build_windows, analyze, validate

class PipelineTests(unittest.TestCase):
    def test_generator_reproducible(self):
        pd.testing.assert_frame_equal(generate(2, 42, 500), generate(2, 42, 500))

    def test_future_is_not_feature(self):
        d = generate(1, 42, 500)
        meta, long = build_windows(d)
        d.loc[60, "mid"] = d.loc[30, "mid"] + .0001
        changed, features = build_windows(d)
        pd.testing.assert_frame_equal(long, features)
        pd.testing.assert_frame_equal(meta.drop(columns=["outcome","future_pips"]),
                                      changed.drop(columns=["outcome","future_pips"]))
        self.assertEqual(changed.iloc[0].outcome, 1)
        self.assertAlmostEqual(changed.iloc[0].future_pips, 1.0)

    def test_missing_second_excluded(self):
        d = generate(1, 42, 500).drop(index=29)
        meta, _ = build_windows(d)
        self.assertGreater(meta.iloc[0].timestamp_utc.second, 0)
        self.assertTrue((meta.timestamp_utc > pd.Timestamp("2026-12-02T00:00:30Z")).all())

    def test_duplicate_rejected(self):
        d = generate(1, 42, 100)
        with self.assertRaises(ValueError):
            validate(pd.concat([d, d.iloc[:1]], ignore_index=True))

    def test_disjoint_windows(self):
        meta, _ = build_windows(generate(2, 42, 500))
        self.assertTrue((meta.timestamp_utc.diff().dropna().dt.total_seconds() >= 61).all())
        self.assertEqual(set(meta.split), {"development", "holdout"})
        with self.assertRaises(ValueError):
            build_windows(generate(1, 42, 100), stride=30)

    def test_actual_tsfresh_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            windows = analyze(generate(2, 42, 500), Path(tmp))
            self.assertIn("relative_price__standard_deviation", windows.columns)
            self.assertTrue((Path(tmp)/"associations.csv").exists())
            self.assertTrue((Path(tmp)/"summary.json").exists())

if __name__ == "__main__":
    unittest.main()
