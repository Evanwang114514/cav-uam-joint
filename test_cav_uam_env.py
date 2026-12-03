"""纯 Python 的接口测试；不依赖模型，不启动训练。"""
from dataclasses import replace
from pathlib import Path
import unittest

from cav_uam_env import GROUND, LAST_GROUND, PASSENGER, Decision, JointEnv, MODES
from corridor_env import Request
import train_eval_corridor_uagmc_happo_mappo as base

HERE = Path(__file__).resolve().parent


class GroundAir(unittest.TestCase):
    def setUp(self):
        self.cfg = base.config(HERE/"data/E2_air_reference.json", "E2")
        self.rows = (
            Request("p1", 0., (2., 2.), (50., 1.)),
            Request("p2", 0., (2., 3.), (52., 0.)),
            Request("p3", 0.2, (3., 2.), (51., 0.)),
            Request("later", 20., (3., 3.), (54., 0.)),
        )

    def test_reject_invalid_or_reused_token(self):
        e = JointEnv(self.cfg, self.rows, 2)
        p = e.peek_passenger()
        self.assertIsNone(e.pending)
        a = e.offer()
        self.assertEqual(p, a)
        self.assertEqual(a.role, PASSENGER)
        self.assertEqual(set(e.e.passengers), {"p1","p2"})
        with self.assertRaises(ValueError):
            e.submit(a.token, len(a.mask))
        e.submit(a.token, 0)
        with self.assertRaises(ValueError):
            e.submit(a.token, 0)
        self.assertEqual(e.e.passengers[a.focus].state, "cav_wait")
        self.assertNotIn(a.focus, e.e.queue[e.e.dep[0]])

    def test_both_match_roles_and_balance(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                e = JointEnv(self.cfg, self.rows, 2, mode, last_car_count=1)
                reward, ground, last, saw_fractional = 0., 0, 0, False
                while not e.e.done:
                    d = e.offer()
                    if not isinstance(d, Decision):
                        reward += d.reward
                        continue
                    when = e.e.now
                    if d.role == GROUND:
                        ground += 1
                        saw_fractional |= when % e.stride != 0
                        if mode == MODES[0]:
                            self.assertIn(d.focus, e.e.cars)
                            self.assertTrue(all(e.e.passengers[x].state == "cav_wait" for x in d.candidates))
                        else:
                            self.assertEqual(e.e.passengers[d.focus].state, "cav_wait")
                            self.assertTrue(all(e.e.cars[x].passenger is None for x in d.candidates))
                    if d.role == LAST_GROUND:
                        last += 1
                        if mode == MODES[0]:
                            self.assertIn(d.focus, e.e.last_cars)
                            self.assertTrue(all(e.e.passengers[x].state == "last_cav_wait"
                                                for x in d.candidates))
                        else:
                            self.assertEqual(e.e.passengers[d.focus].state, "last_cav_wait")
                            self.assertTrue(all(e.e.last_cars[x].passenger is None
                                                for x in d.candidates))
                    e.submit(d.token, e.rule_action(d))
                    self.assertEqual(e.e.now, when)
                m=e.e.metrics()
                self.assertEqual(ground, len(self.rows))
                self.assertEqual(last, len(self.rows))
                self.assertEqual(len({r[2] for r in e.e.ground_ledger}), len(self.rows))
                self.assertTrue(saw_fractional)
                self.assertEqual(m["finished"], len(self.rows))
                self.assertAlmostEqual(-reward, m["mean_att_min"]*m["generated"])
                self.assertEqual(len(e.e.planes), self.cfg.fleet)
                self.assertEqual(len(e.e.cars), 2)
                self.assertTrue(set(e.e.cars).isdisjoint(e.e.last_cars))
                self.assertEqual(len(e.e.last_cars), 1)
                self.assertEqual(m["last_ground_diagnostics"]["dropoffs"], len(self.rows))
                self.assertEqual(m["phase_min_per_generated"]["egress"], 0)
                self.assertGreater(m["phase_min_per_generated"]["last_cav_wait"], 0)
                phases = m["phase_min_per_generated"]
                self.assertAlmostEqual(m["awt_min"], sum(phases[k] for k in (
                    "route", "cav_wait", "cav_pickup", "queue", "pad_wait",
                    "last_cav_wait", "last_cav_pickup")))
                ledger = e.e.last_ground_ledger
                self.assertEqual(ledger[0][4], 0)
                for prev, nxt in zip(ledger, ledger[1:]):
                    self.assertEqual(nxt[4], e.e._drive(e.e.passengers[prev[2]].req.destination,
                                                       self.cfg.stations[nxt[3]].xy, self.cfg.cav_kmh))
                    self.assertGreater(nxt[4], 0)
                car = next(iter(e.e.last_cars.values()))
                self.assertEqual(car.xy, e.e.passengers[ledger[-1][2]].req.destination)

    def test_old_egress_when_last_fleet_disabled(self):
        e = JointEnv(self.cfg, self.rows, 2, last_car_count=0)
        self.assertEqual(len(e.roles), 3)
        while not e.e.done:
            d = e.offer()
            if isinstance(d, Decision):
                self.assertNotEqual(d.role, LAST_GROUND)
                e.submit(d.token, e.rule_action(d))
        m = e.e.metrics()
        self.assertTrue(m["all_requests_finished"])
        self.assertGreater(m["phase_min_per_generated"]["egress"], 0)
        self.assertNotIn("last_ground_diagnostics", m)

    def test_tail_allocation_and_candidate_capacity(self):
        with self.assertRaises(ValueError):
            JointEnv(self.cfg, self.rows, last_car_count=2, last_allocation={"V0": 2})
        with self.assertRaises(ValueError):
            JointEnv(self.cfg, self.rows, car_count=2, candidate_cap=4, last_car_count=5)
        e = JointEnv(self.cfg, self.rows, car_count=2, last_car_count=2, last_allocation={"V2": 2})
        self.assertTrue(all(c.xy == self.cfg.stations["V2"].xy for c in e.e.last_cars.values()))

    def test_truncated_not_complete_att(self):
        e = JointEnv(replace(self.cfg, cutoff_min=2), self.rows, 1)
        while not e.e.done:
            d = e.offer()
            if isinstance(d, Decision):
                e.submit(d.token, e.rule_action(d))
        m = e.e.metrics()
        self.assertIsNone(m["mean_att_min"])
        self.assertFalse(m["all_requests_finished"])
        self.assertGreater(m["fixed_cutoff_cost_min"],0)


if __name__ == "__main__":
    unittest.main()
