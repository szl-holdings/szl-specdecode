import unittest
from szl_specdecode.hsm_plan import PlanHold, plan_hsm, plan_hsgd

class TestDrawIntegrity(unittest.TestCase):
    def test_esr_unique_draws(self):
        plan = plan_hsm(dict(token_count=6, mtp_steps=2, seed="lap119", flavor="esr", esr_probability=1.0))
        ids = [d["draw_id"] for d in plan["draws"]]
        self.assertEqual(len(ids), 24)
        self.assertEqual(len(set(ids)), len(ids))

    def test_esr_indices(self):
        for probability in (1e-9, 1.0):
            plan = plan_hsm(dict(token_count=6, mtp_steps=2, seed="lap119", flavor="esr", esr_probability=probability))
            for d in plan["draws"]:
                self.assertEqual(d["candidates"][d["draw_index"]], d["selected"])

    def test_hsgd_indices(self):
        for probability in (1e-9, 1.0):
            plan = plan_hsgd(dict(token_count=6, mtp_steps=2, seed="lap119", detach_probability=probability))
            for d in plan["draws"]:
                self.assertEqual(d["candidates"][d["draw_index"]], d["selected"])

    def test_hsm_rejects_detach(self):
        with self.assertRaises(PlanHold):
            plan_hsm(dict(token_count=6, mtp_steps=2, seed="lap119", detach_probability=0.5))
