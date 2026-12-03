"""只检验接口和人时不变量；不导入 PyTorch、不启动训练。"""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cav_uam_env import Decision, JointEnv, MODES
from layered_cav_uam import LayeredControl, LayeredEnv, load_frozen_config, load_requests
from corridor_env import Request
import train_eval_corridor_uagmc_happo_mappo as base
from train_cav_uam import CORE_METHODS, event_credit


class LayeredTests(unittest.TestCase):
    def setUp(self):
        self.cfg = base.config(Path(__file__).parent/"data/E2_air_reference.json","E2")
        self.rows = (Request("p1",0.,(2.,2.),(50.,1.)), Request("p2",0.,(2.,3.),(52.,0.)),
                     Request("later",20.,(3.,3.),(54.,0.)))

    def run_rules(self, env):
        area = 0.
        while not env.e.done:
            d = env.offer()
            if isinstance(d,Decision):
                env.submit(d.token,env.rule_action(d))
            else:
                area += d.reward
                if isinstance(env,LayeredEnv):
                    self.assertAlmostEqual(d.reward,-sum((b-a)*n*env.e.cfg.tick_min
                                                         for a,b,n in env.take_reward_pieces()))
        return area,env.e.metrics()

    def test_two_roles_preserve_legacy_rules_and_person_time(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                old = JointEnv(self.cfg,self.rows,2,mode,last_car_count=2)
                new = LayeredEnv(self.cfg,self.rows,2,mode,last_car_count=2)
                self.assertEqual(new.roles,("passenger","aircraft"))
                _,a = self.run_rules(old)
                reward,b = self.run_rules(new)
                self.assertEqual(b.pop("direct_diagnostics")["trips"],[])
                self.assertEqual(a,b)
                self.assertAlmostEqual(-reward,b["mean_att_min"]*len(self.rows))

    def test_variable_passengers_shortlist_vehicles_and_shared_cav_role(self):
        for first,last in (MODES,MODES[::-1]):
            with self.subTest(first=first,last=last):
                c = LayeredControl(passenger="rule",aircraft="rule",cav="learned",last_match=last,vehicle_top_k=1)
                env = LayeredEnv(self.cfg,self.rows,3,first,last_car_count=3,control=c)
                self.assertEqual(env.roles,("cav",))
                prefix,cap = env.candidate_layout[0]
                sizes,stages = [],set()
                while not env.e.done:
                    d = env.offer()
                    if not isinstance(d,Decision):
                        continue
                    stage, matcher = d.obs[prefix-3],d.obs[prefix-1]
                    self.assertEqual(d.role,0)
                    self.assertEqual(len(d.mask),cap)
                    self.assertEqual(sum(d.mask),len(d.candidates))
                    self.assertEqual(len(d.obs),prefix+7*cap)
                    if matcher:
                        self.assertEqual(len(d.candidates),1)
                    else:
                        sizes.append(len(d.candidates))
                    stages.add(stage)
                    env.submit(d.token,env.rule_action(d))
                self.assertEqual(stages,{0.,1.})
                if first == MODES[0]:
                    self.assertIn(2,sizes)
                    self.assertIn(1,sizes)
                self.assertTrue(env.e.metrics()["all_requests_finished"])

    def test_exclusive_direct_commits_and_transfers_only_on_dropoff(self):
        c = LayeredControl(passenger="rule",aircraft="rule",cav="learned",service="learned")
        e = LayeredEnv(self.cfg,self.rows,2,last_car_count=2,control=c)
        first = e.offer()
        self.assertEqual(e.roles[first.role],"service")
        self.assertIsNone(first.candidates[0])
        self.assertTrue(all(pid != "later" for pid,_ in first.candidates[1:]))
        i = next(i for i,x in enumerate(first.candidates) if x and x[0]=="p1")
        pid,cid = first.candidates[i]
        e.submit(first.token,i)
        self.assertIn(cid,e.e.cars)
        self.assertNotIn(cid,e.e.last_cars)
        self.assertEqual(e.e.cars[cid].passenger,pid)
        self.assertIsNone(e.e.passengers[pid].dep)
        with self.assertRaises(ValueError):
            e.submit(first.token,i)
        nxt = e.offer()
        self.assertEqual(e.roles[nxt.role],"service")
        self.assertFalse(any(pid == p or cid == v for p,v in nxt.candidates[1:]))
        e.submit(nxt.token,0)
        local = e.offer()
        self.assertEqual(e.roles[local.role],"cav")
        self.assertEqual(local.tick,nxt.tick)
        self.assertNotIn(pid,local.candidates)
        self.assertNotEqual(local.focus,cid)
        e.submit(local.token,0)
        area,m = self.run_rules(e)
        self.assertEqual(m["finished"],len(self.rows))
        self.assertAlmostEqual(-area,m["mean_att_min"]*len(self.rows))
        self.assertEqual(e.e.passengers[pid].phases["flight"],0)
        self.assertIn(cid,e.e.last_cars)
        self.assertNotIn(cid,e.e.cars)
        self.assertEqual(len(e.e.cars)+len(e.e.last_cars),4)
        self.assertEqual(m["direct_diagnostics"]["transferred"],1)

    def test_controller_swap_and_tokens(self):
        observed = []
        c = LayeredControl(passenger="rule",aircraft="analytic",cav="analytic",service="off")
        e = LayeredEnv(self.cfg,self.rows,2,last_car_count=2,control=c,
                       callbacks={"cav": lambda view: observed.append(view) or view.rule_index})
        self.assertFalse(e.roles)
        self.run_rules(e)
        self.assertEqual({x.stage for x in observed},{"first","last"})
        self.assertTrue(all(x.decision.mask[x.rule_index] for x in observed))
        e = LayeredEnv(self.cfg,self.rows,2,last_car_count=2)
        d = e.offer()
        e.reset()
        nxt = e.offer()
        self.assertNotEqual(d.token,nxt.token)
        with self.assertRaises(ValueError):
            e.submit(d.token,0)

    def test_frozen_config_and_four_role_layout(self):
        from dataclasses import asdict
        frozen = replace(self.cfg,air_kmh=160,finite_charging=self.cfg.finite_charging)
        self.assertEqual(load_frozen_config({"cfg":asdict(frozen)}),frozen)
        with patch.object(base,"read",return_value=dict(train=[asdict(self.rows[0])],
                                                         final_8301_wave=[asdict(self.rows[1])])):
            rows,bank = load_requests(frozen,Path("DEMAND_BANK.json"))
        self.assertEqual(rows,self.rows[:1])
        self.assertEqual(bank,[("final_8301_wave",self.rows[1:2])])
        e = LayeredEnv(frozen,self.rows,2,last_car_count=2,
                       control=LayeredControl(cav="learned",service="learned"))
        self.assertEqual(e.roles,("passenger","aircraft","cav","service"))
        self.assertEqual(CORE_METHODS,("HAPPO","MAPPO","ACAC","ACAC_EVENT"))

    def test_candidate_capacity_not_tied_to_small_vehicle_pool(self):
        rows = tuple(replace(self.rows[0],id=str(i)) for i in range(12))
        c = LayeredControl(cav="learned",service="learned",vehicle_top_k=2)
        e = LayeredEnv(self.cfg,rows,3,MODES[1],last_car_count=3,control=c)
        self.assertEqual(e.lane.n_actions[1],len(rows))
        self.assertEqual(e.n_actions[e.roles.index("cav")],2)
        self.assertEqual(e.n_actions[e.roles.index("service")],c.direct_cap+1)

    def test_event_same_tick_reward_and_interval_discount(self):
        a = [dict(tick=t,value_raw=0.) for t in (0,0,2)]
        m = [dict(events=a,reward_pieces=((0,2,3),(2,4,2)),end_tick=4,
                  mark=SimpleNamespace(done=True))]
        event_credit(m,0.,.5,1.,1.)
        self.assertEqual([x["goal"] for x in a],[-5.,-5.,-2.])
        event_credit(m,0.,.5,.25,1.)
        self.assertEqual([x["goal"] for x in a],[-2.625,-2.625,-1.5])


if __name__ == "__main__":
    unittest.main()
