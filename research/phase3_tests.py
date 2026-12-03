import unittest
import numpy as np
import pandas as pd
from phase3 import interaction_market, features, fit_and_score, holm, MODELS

class InteractionTests(unittest.TestCase):
    def test_intervention_only_changes_future_increments(self):
        a,t=interaction_market(0,50261,30)
        b,u=interaction_market(6,50261,30)
        x=np.rint(a.mid.to_numpy()*100000).astype(int).reshape(-1,61)
        y=np.rint(b.mid.to_numpy()*100000).astype(int).reshape(-1,61)
        np.testing.assert_array_equal(t[:,:2],u[:,:2])
        np.testing.assert_array_equal(np.diff(x[:,:31]),np.diff(y[:,:31]))
        np.testing.assert_array_equal((y[:,-1]-y[:,30])-(x[:,-1]-x[:,30]),u[:,2])
        np.testing.assert_array_equal(u[:,2],6*u[:,0]*u[:,1])

    def test_pipeline_smoke(self):
        data=pd.concat([features(6,s,40) for s in (50261,50262)],ignore_index=True)
        result=fit_and_score(data)
        self.assertEqual(tuple(x["model"] for x in result),MODELS)
        self.assertTrue(all(x["features"]==38 for x in result))
        self.assertEqual(len(set(x["holdout"] for x in result)),1)
        self.assertTrue(all(0<=x["accuracy"]<=1 for x in result))

    def test_holm(self):
        np.testing.assert_allclose(holm([.04,.01,.02]),[.04,.03,.04])

if __name__=="__main__":
    unittest.main()
