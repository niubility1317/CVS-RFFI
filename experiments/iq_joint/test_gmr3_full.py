import unittest
import numpy as np
import gmr3_full as q


class FullPairTests(unittest.TestCase):
    def test_only_reuse_parent(self):
        new = np.full((4,3,1),2,dtype=np.uint8)
        old = np.zeros((4,3,2),dtype=np.uint8)
        old[:,:,1] = 1
        result = q.pair(new,old,4,6)
        np.testing.assert_array_equal(result[:,:,0],new[:,:,0])
        np.testing.assert_array_equal(result[:,:,1],old[:,:,1])
        with self.assertRaises(ValueError):
            q.pair(new,old[:3],4,6)
        new[0,0,0] = 6
        with self.assertRaises(ValueError):
            q.pair(new,old,4,6)

    def test_reject_different_readers_and_views(self):
        meta = dict(truth_read=False,side="lora",group="main",views=["clean"],outputs=["GMR3"],
                    reference=q.reference.BASELINES["lora"].name,run=q.RUN,seeds=q.SEEDS)
        def check(data):
            q.validate_meta(data,"lora",("clean",),("GMR3",),q.RUN)
        check(meta)
        for change in (dict(seeds=q.SEEDS[::-1]),dict(views=["practical_high"]),
                       dict(outputs=["BTL1"]),dict(truth_read=True),dict(side="wisig")):
            with self.assertRaises(ValueError):
                check(dict(meta,**change))

    def test_truth_after_all_seven(self):
        jobs = {row[0]:row for row in q.tasks()}
        for side in q.b.SIDES:
            merge,score = side+"-score-merge",side+"-score-main"
            self.assertEqual(jobs[score][3],[merge])
            self.assertEqual(set(jobs[merge][3]),{side+"-predict-part"+str(i) for i in range(7)})
            for key in jobs[merge][3]:
                self.assertEqual(jobs[key][3],[side+"-prepare-main"])


if __name__=="__main__":
    unittest.main()
