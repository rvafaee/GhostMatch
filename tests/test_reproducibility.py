import csv, itertools, json, sys, unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"experiments"/"sft"),str(ROOT/"analysis")]
from facility_location import facility_location_greedy, gram_to_similarity, ghostmatch_select, representative_weights
from summarize_paper import summarize
from restyle_figureA2 import parse_dump
from make_figure4_final import scoring_points

class Tests(unittest.TestCase):
    def test_facility_location_weights(self):
        g = np.array([[0.,0.],[1.,0.],[4.,0.],[4.,1.]])
        k = g @ g.T
        d,s,m=gram_to_similarity(k)
        np.testing.assert_allclose(d,np.linalg.norm(g[:,None]-g[None,:],axis=-1))
        self.assertTrue(np.all(s>=0))
        selected, gamma=ghostmatch_select(k,2)
        self.assertEqual(len(set(selected)),2)
        self.assertEqual(gamma.sum(),len(g))
        sigma, counts=representative_weights(d,selected)
        np.testing.assert_array_equal(counts,gamma)
        np.testing.assert_array_equal(sigma,d[:,selected].argmin(axis=1))
        val=lambda ids: s[:,list(ids)].max(axis=1).sum()
        best=max(val(i) for i in itertools.combinations(range(len(g)),2))
        self.assertGreaterEqual(val(selected)+1e-10,(1-1/np.e)*best)

    def test_paper_result_counts(self):
        rows=summarize()
        self.assertEqual(len(rows),20)
        target={ (r[0],r[1]): r[3] for r in rows}
        self.assertAlmostEqual(target["Mistral-7B / TyDiQA","GhostMatch"],0.609,places=3)
        self.assertAlmostEqual(target["Mistral-7B / TyDiQA","OPUS"],0.572,places=3)

    def test_efficiency_timing_sources(self):
        naive = scoring_points(ROOT/"artifacts"/"naive_timing.json")
        ghost = scoring_points(ROOT/"artifacts"/"ghost_timing.json")
        self.assertEqual([n for n,_ in naive], [8,16,24])
        self.assertEqual([n for n,_ in ghost], [8,16,24])
        self.assertAlmostEqual(naive[0][1], 512.5826, places=3)
        self.assertAlmostEqual(ghost[0][1], 293.2380, places=3)

    def test_exactness_pairs(self):
        d=parse_dump(ROOT/"artifacts"/"tinyllama_trajectories_dump.txt")
        gaps=[]
        for subj in ("sociology","us_foreign_policy"):
            for seed in (42,123,7):
                def read(method):
                    return {e["step"]:e["test_ppl"] for e in d[f"{method}_{subj}_bs4_frac2.0_lr2e-05_seed{seed}"][f"{method}_test_acc.json"]}
                g,z=read("GhostMatch"),read("ZeroOrder")
                gaps.extend(z[i]-g[i] for i in (200,400,600,800,1000))
        self.assertEqual((sum(x>0 for x in gaps),len(gaps)),(29,30))
        gaps=[]
        for seed in (42,123):
            def read(method):
                file=ROOT/"artifacts"/"results"/f"{method}_tydiqa_english_bs4_frac2.0_lr2e-05_seed{seed}"/f"{method}_tydiqa_f1.json"
                return {e["step"]:e["f1"] for e in json.loads(file.read_text())}
            g,z=read("GhostMatch"),read("ZeroOrder")
            gaps.extend(g[i]-z[i] for i in (60,120,180,240,300))
        self.assertEqual((sum(x>0 for x in gaps),len(gaps)),(10,10))

if __name__ == "__main__":
    unittest.main()
