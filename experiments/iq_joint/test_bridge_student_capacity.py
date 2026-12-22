import unittest
from unittest.mock import patch

import bridge_student_capacity as r


class TestCapacity(unittest.TestCase):
    def test_exact_matrix(self):
        old = [job for job in r.student.tasks() if job[2][1]=="lora"]
        jobs = r.tasks()
        self.assertEqual(len(jobs),91)
        self.assertEqual(jobs[0][:4],("wisig-reuse-all","fit",["reuse","wisig","all"],[]))
        for src,dst in zip(old,jobs[1:],strict=True):
            self.assertEqual(src[:4],dst[:4])
            self.assertEqual([p.relative_to(r.ORIGINAL) for p in src[4]],
                             [p.relative_to(r.ROOT) for p in dst[4]])
        self.assertEqual(len(set(j[0] for j in jobs)),91)
        self.assertEqual(sum(j[1]=="score" for j in jobs),25)
        self.assertEqual(len(jobs[0][-1]),25)

    def test_handoff(self):
        for status in (dict(running={"wisig-x":1},failed={}),dict(running={},failed={"x":1}),
                       dict(running={},failed={},done=["wisig-prepare-source"])):
            with patch.object(r.b,"read",return_value=status),self.assertRaises(ValueError):
                r.copy_completed()
        with self.assertRaises(ValueError):
            r.required("fit","wisig")
        with patch.object(r.b,"read",return_value=dict(reserved_MiB=5878)):
            self.assertGreater(r.required("fit","lora"),7900)
        with patch.object(r.student.bank,"gpu_choices",side_effect=[[0],[],[0],[0]]), \
                patch.object(r.time,"monotonic",side_effect=[0,12,24,60]):
            cap = r.Capacity()
            self.assertEqual([cap(r.tasks()[1],{}) for _ in range(4)],[[],[],[],[0]])
