import unittest
import numpy as np
import pandas as pd
from phase2 import make_market, evaluate, summarize

class Phase2Tests(unittest.TestCase):
    def test_same_past_across_random_and_momentum(self):
        a,t=make_market("random",0,20261,20)
        b,u=make_market("momentum",8,20261,20)
        x=np.rint(a.mid.to_numpy()*100000).astype(int).reshape(-1,61)
        y=np.rint(b.mid.to_numpy()*100000).astype(int).reshape(-1,61)
        np.testing.assert_array_equal(np.diff(x[:,:31]),np.diff(y[:,:31]))
        np.testing.assert_array_equal((y[:,-1]-y[:,30])-(x[:,-1]-x[:,30]),u.injected_pipettes)

    def test_reversal_is_opposite(self):
        _,a=make_market("momentum",8,20261,20)
        _,b=make_market("reversal",8,20261,20)
        np.testing.assert_array_equal(a.injected_pipettes,-b.injected_pipettes)

    def test_all_controls_smoke(self):
        for scenario in ("random","momentum","reversal","volatility_gate","rare_event"):
            with self.subTest(scenario=scenario):
                rows=evaluate(scenario,0 if scenario=="random" else 8,20261,30)
                self.assertEqual(sum(x["windows"] for x in rows),60)
                self.assertEqual(len(rows),4)
                self.assertEqual(len(summarize(pd.DataFrame(rows))),4)

    def test_holm_family(self):
        rows=pd.DataFrame([dict(scenario=s,strength=8,split="holdout",cohort="eligible",windows=100,n=100,agreements=a)
                           for s,a in [("momentum",90),("random",50),("reversal",10)]])
        result=summarize(rows).set_index("scenario")
        self.assertTrue(result.loc["momentum","detected"])
        self.assertTrue(result.loc["reversal","detected"])
        self.assertFalse(result.loc["random","detected"])
        self.assertGreaterEqual(result.loc["momentum","holm_p"],result.loc["momentum","p_value"])

if __name__=="__main__":
    unittest.main()
