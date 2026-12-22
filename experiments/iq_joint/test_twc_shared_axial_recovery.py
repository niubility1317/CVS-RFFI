import unittest
from unittest.mock import patch

import twc_shared_axial_recovery as run


class Recovery(unittest.TestCase):
    def test_reserve_after_fluctuation(self):
        gate = run.StableCards()
        row = next(t for t in run.tasks() if t[0]=="wisig-fit-RAX3")
        self.assertEqual(row[2][0],"fit")
        with patch.object(run.prev,"gpu_choices",side_effect=[[7],[7,2],[2],[7,2],[7,2]]), \
                patch.object(run.time,"monotonic",side_effect=[0,10,21,41,71]):
            self.assertEqual([gate(row,{}) for _ in range(5)],[[],[],[],[2],[7,2]])
        self.assertGreater(run.required("prepare","wisig"),3907)

    def test_handoff(self):
        jobs = run.tasks()
        inherited = [t for t in jobs if t[2][0]=="reuse"]
        self.assertEqual(len(inherited),12)
        self.assertEqual(sum(t[2][0]=="fit" for t in jobs),12)
        self.assertEqual(sum(t[1]=="predict" for t in jobs),24)
        self.assertTrue(all(f.is_relative_to(run.ROOT) for t in jobs for f in t[-1]))
        gate = run.StableCards()
        row = inherited[0]
        with patch.object(run.b,"read",return_value={"running":{row[0]:[9,2]},"done":[]}):
            self.assertEqual(gate(row,{}),[])
            with self.assertRaises(ValueError):
                run.reuse(*row[2][1:])
        with patch.object(run.b,"read",return_value={"running":{},"done":[row[0]]}):
            self.assertEqual(gate(row,{}),[None])
