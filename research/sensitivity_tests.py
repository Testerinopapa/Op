import unittest
import pandas as pd
from sensitivity import combine, BATCHES

class SensitivityTests(unittest.TestCase):
    def test_replication_and_two_sided_null_rejection(self):
        rows=[]
        for batch in BATCHES:
            for scenario, detected, p in [("random",False,.01),("momentum",True,.01),
                                           ("reversal",batch=="A",.01 if batch=="A" else .3)]:
                rows.append(dict(batch=batch,scenario=scenario,strength=0 if scenario=="random" else 1,
                    split="holdout",cohort="eligible",holm_p=p,detected=detected,
                    windows=100,n=90,agreements=45))
        result=combine(pd.DataFrame(rows)).set_index("scenario")
        self.assertTrue(result.loc["momentum","replicated"])
        self.assertFalse(result.loc["reversal","replicated"])
        self.assertEqual(result.loc["random","rejections"],2)
        self.assertFalse(result.loc["random","replicated"])

if __name__=="__main__":
    unittest.main()
