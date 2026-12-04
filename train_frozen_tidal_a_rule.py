"""A 线规则直达：冻结模型配对回放，或在同一规则下从头训练三个下层角色。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import product
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys
import traceback

import train_frozen_tidal_split as core


RANKS = (78, 81, 84, 87, 90, 93)
SCHEMA = "frozen_tidal_a_rule_v1"


def drive(e, src, dst):
    return e._drive(src, dst, e.cfg.cav_kmh)


def ground_pool(e, cars, removed=None):
    # 直达在途车只会在落客后加入对侧池，不能按本侧即将释放的车计算。
    return {c.ident: (max(e.now, c.free_at) if c.busy else e.now,
                      c.drop if c.busy else c.xy) for c in cars
            if c is not removed and not (c.busy and c.ident in e.trips and c in e.first)}


def earliest_pickup(e, pool, xy, release):
    return min(((max(t, release) + drive(e, loc, xy), car)
                for car, (t, loc) in pool.items()), default=(math.inf, None))


def serve_queue(e, pool, waiting, first):
    # 不运行学习策略；只用确定性的已承诺任务排队代理检查派车外部性。
    result = {}
    for p in waiting:
        start = p.req.origin if first else e.cfg.stations[p.arr].xy
        end = e.cfg.stations[p.dep].xy if first else p.req.destination
        pickup, car = earliest_pickup(e, pool, start, e.now)
        finish = pickup + drive(e, start, end)
        result[p.req.id] = pickup, finish
        if car is not None:
            pool[car] = finish, end
    return result


def air_slots(e, src, dst):
    # 只取本场已经就绪的飞机，以及已排定的充电/周转/落地事件。
    # 尚未决定的调机不算供给；未来落地按本地周转和补电时间估计，不把落地等同于就绪。
    cfg, site = e.cfg, e.cfg.stations[src]
    threshold = e._soc_cost(src, dst) + cfg.reserve_soc if cfg.energy else 0.
    slots = {}

    def offer(plane, when, soc, turn=False):
        if turn and cfg.turnaround:
            when += e._ticks(site.turnaround_min)
        target = max(threshold, cfg.target_soc) if turn and cfg.energy else threshold
        if target > 1 + 1e-9:
            return
        if soc + 1e-9 < target:
            when += e._ticks((target - soc) / site.charge_soc_per_min)
        slots[plane.id] = min(when, slots.get(plane.id, math.inf))

    for a in e.planes.values():
        if a.station == src and a.state == "ready":
            offer(a, e.now, a.soc)
    for when, _, fn, args in e._events:
        if fn == e._charged and args[0].station == src:
            offer(args[0], when, args[1])
        elif fn == e._turned and args[0].station == src:
            a = args[0]
            dt = e._ticks(max(0., cfg.target_soc - a.soc) / site.charge_soc_per_min) if cfg.energy else 0
            offer(a, when + dt, max(a.soc, cfg.target_soc) if cfg.energy else a.soc)
        elif fn == e._land and args[0].target == src:
            offer(args[0], when, args[0].soc, turn=True)
        elif fn == e._launch and args[0].target == src:
            a, takeoff, cruise, landing, fuel = args
            offer(a, when + takeoff + cruise + landing, max(0., a.soc-fuel), turn=True)
    return sorted(slots.values())


def uam_eta(e, p, first_pool, last_pool):
    dst = p.arr
    destination = e.cfg.stations[dst]
    pickup, _ = earliest_pickup(e, first_pool, p.req.origin, e.now)
    if not math.isfinite(pickup):
        return None
    estimates = []
    for src in e.dep:
        origin = e.cfg.stations[src]
        at_airport = pickup + drive(e, p.req.origin, origin.xy)
        slots = air_slots(e, src, dst)
        if not slots:
            continue
        ahead = len(e.queue[src]) + sum(
            fn == e._arrive_queue and args[0].dep == src and when <= at_airport
            for when, _, fn, args in e._events)
        # 已知供给不足时，仅用往返航段估算排队波次，不把任何未来空返视为已承诺。
        wave, index = divmod(ahead // e.cfg.seats, len(slots))
        # 至少保留已承诺供给的等待；波次只是固定 ETA 代理，不是真实反事实。
        cycle = e._air(src, dst) + e._air(dst, src)
        if e.cfg.turnaround:
            cycle += e._ticks(origin.turnaround_min) + e._ticks(destination.turnaround_min)
        if e.cfg.operation_time:
            cycle += sum(e._ticks(x) for x in (origin.takeoff_min, destination.landing_min,
                                                destination.takeoff_min, origin.landing_min))
        start = max(at_airport, slots[index] + wave * cycle)
        if e.cfg.operation_time:
            takeoff, landing = e._ticks(origin.takeoff_min), e._ticks(destination.landing_min)
        else:
            takeoff, landing = 0, 0
        cruise = e._air(src, dst)
        if e.cfg.tlof:
            # 只查询当前预约，不调用会写入预约的 _flight_slot。
            departure, _ = e.pads[src].earliest(start, takeoff)
            arrival, _ = e.pads[dst].earliest(departure + takeoff + cruise, landing)
        else:
            arrival = start + takeoff + cruise
        tail, _ = earliest_pickup(e, last_pool, destination.xy, arrival + landing)
        if math.isfinite(tail):
            estimates.append(tail + drive(e, destination.xy, p.req.destination) - e.now)
    return min(estimates) if estimates else None


class RuleDay(core.Day):
    def __init__(self, ctx, line, rows, lower=None, baseline=None, audit=False):
        if line != "A" or lower is not None:
            raise ValueError("A-Rule 只能挂在 A 线三个学习角色之前")
        self.rule_enabled = baseline != "fixed"
        self.rule_events, self.leg_att = [], []
        super().__init__(ctx, line, rows, None, None, audit)

    def open_peak(self, stock):
        super().open_peak(stock)
        self.opportunities = 0
        self.first_match_at_open = self.counts["first"]
        self.thresholds = {(rank * self.ctx.n + 119) // 120 for rank in RANKS}

    def offer_rule(self, p):
        e = self.e
        # 每个乘客仅在首次进入上层时计一次；拒绝即消耗本序号，不补发。
        self.opportunities += 1
        if self.opportunities not in self.thresholds:
            return
        assert p.state == "route" and p.dep is None
        idle = sorted((c for c in e.first if not c.busy),
                      key=lambda c: (drive(e, c.xy, p.req.origin), c.ident))
        entry = dict(peak=self.peak, opportunity=self.opportunities, passenger=p.req.id,
                     minute=e.now*e.cfg.tick_min, idle=len(idle),
                     first_matches=self.counts["first"]-self.first_match_at_open,
                     uam_eta_min=None, direct_eta_min=None, decision="UAM")
        self.rule_events.append(entry)
        self.counts[f"rule_peak{self.peak}_attempt"] += 1

        def reject(reason):
            entry["reason"] = reason
            self.counts[f"rule_peak{self.peak}_{reason}"] += 1

        if not idle:
            return reject("no_idle")
        ride = drive(e, p.req.origin, p.req.destination)
        idle = [c for c in idle if e.now + drive(e, c.xy, p.req.origin) + ride <= e.cutoff]
        if not idle:
            return reject("cutoff")
        first, last = (sorted((q for q in e.passengers.values() if q.state == f"{stage}_wait"),
                              key=lambda q: (q.since, q.req.id)) for stage in ("first", "last"))
        entry.update(committed_first=len(first), committed_last=len(last))
        before, tail = ground_pool(e, e.first), ground_pool(e, e.last)
        original = serve_queue(e, before, first, True)
        serve_queue(e, tail, last, False)
        eta = uam_eta(e, p, before, tail)
        best_direct = drive(e, idle[0].xy, p.req.origin) + ride
        entry["direct_eta_min"] = best_direct*e.cfg.tick_min
        if eta is None:
            return reject("no_uam_estimate")
        entry["uam_eta_min"] = eta*e.cfg.tick_min
        if best_direct >= eta:
            return reject("uam_faster_or_tied")
        tolerance = e._ticks(e.cfg.decision_min)
        for car in idle:
            empty = drive(e, car.xy, p.req.origin)
            if empty + ride >= eta:
                break
            if first:
                removed = serve_queue(e, ground_pool(e, e.first, car), first, True)
                if any((new_pickup > min(e.cutoff, old_pickup+tolerance) or new_end > e.cutoff)
                       for pid,(old_pickup,old_end) in original.items()
                       for new_pickup,new_end in (removed[pid],) if old_end <= e.cutoff):
                    continue
            if car.busy or car.ident in e.trips or p.state != "route" or p.dep is not None:
                raise AssertionError("直达分流发生重复承诺")
            finish = e.now + empty + ride
            e.trips[car.ident] = dict(car=car.ident, pid=p.req.id, rank=self.opportunities,
                                      dispatch_min=entry["minute"], arrival_min=None,
                                      candidates=len(idle), target_jobs=0)
            car.busy, car.free_at, car.drop = True, finish, p.req.destination
            e._phase(p, "direct_pickup")
            e._push(e.now+empty, e._pickup, car, p, "direct", p.req.origin)
            e._push(finish, e._drop, car, p, "direct", p.req.destination)
            entry.update(decision="DIRECT", car=car.ident, direct_eta_min=(empty+ride)*e.cfg.tick_min,
                         expected_arrival_min=finish*e.cfg.tick_min)
            self.counts[f"rule_peak{self.peak}_direct"] += 1
            return
        reject("committed_first_protection")

    def minute(self, learner, h, record=True):
        # 固定臂使用原入口；动态臂只在原选站入口前加入规则，不改变下层动作和奖励。
        if not self.rule_enabled:
            e, peak = self.e, self.peak
            result = super().minute(learner, h, record)
            if self.done or self.peak != peak:
                self.record_people(e, record)
            return result
        c, e, l = self.ctx, self.e, self.lane
        early = self.offset + e.now
        x = learner.flat(self.global_obs())
        ah,ch = (tuple(z.detach().cpu().numpy().copy() for z in h)
                 if record and learner.acac else (None,None))
        val = raw = None
        if record:
            y = learner.cvalue(h[1][None]) if learner.acac else learner.vc.get_values(x[None], *learner.pad(1))[0]
            val, raw = float(y.item()), float(learner.vn.denormalize(y).item())
        atoms, last = [], None
        self.choose = lambda d: learner.decision(self,d,h,atoms if record else None)
        while (p := l.focal()) is not None:
            self.offer_rule(p)
            if p.state != "route":
                continue
            action = self.air_decision(0,p.req.id,l.observation(),(True,)*len(e.dep))
            if sum(q.state == "route" for q in e.passengers.values()) == 1:
                last = action
                break
            l.route_only(action)
        obs,_,_,_,info = l.step(0 if last is None else last)
        while any(info["legal"]):
            action = self.air_decision(2,l.plane.id,obs,tuple(info["legal"]))
            obs,_,_,_,info = l.step(action)
        _,reward,done,trunc,info = l.step(c.six.per.FINISH)
        self.choose = None
        end = self.offset + e.now
        if done or trunc:
            row,stock = e.finish(info.get("metrics"))
            self.legs.append(row)
            self.record_people(e, record)
            if self.peak == 0 and stock is not None:
                l.close()
                self.offset += e.now
                self.peak = 1
                self.open_peak(stock)
            else:
                self.done = True
                l.close()
                if self.peak == 0 and record:
                    raise RuntimeError("训练首峰未全员送达，不能伪造晚峰车队")
        mark = core.Minute(float(reward),(end-early)*e.cfg.tick_min,self.done,bool(trunc))
        return dict(mark=mark,global_obs=x,value_raw=raw,value_old=val,early=early,end_tick=end,
                    events=atoms,ah=ah,ch=ch,first_p=False),h

    def record_people(self, e, record):
        finished = {p.req.id: sum(p.phases.values())*e.cfg.tick_min
                    for p in e.passengers.values() if p.state == "finished"}
        if self.rule_enabled:
            self.passenger_att.extend(finished.values())
        if not record:
            self.leg_att.append(finished)

    def result(self):
        row = super().result()
        row.update(rule_events=self.rule_events, trips=[list(r["trips"]) for r in self.legs],
                   leg_att=self.leg_att, started_peaks=len(self.legs))
        return row


def learner_for(ctx, cli, method):
    day = RuleDay(ctx, "A", core.demand(ctx,10000))
    try:
        return ctx.trainer.Learner(method, day, ctx.args, ctx.torch.device(cli.device),
                                   ctx.np, ctx.torch, ctx.gym)
    finally:
        day.lane.close()


def dependencies(ctx):
    files = (Path(core.__file__), Path(ctx.trainer.__file__), Path(ctx.replay.__file__),
             Path(ctx.trainer.__file__).with_name("candidate_policy.py"))
    return {p.name: ctx.base.digest(p) for p in files}


def contract(ctx, cli, env, method, seed):
    return ctx.replay.ACAC.canonical(dict(schema=SCHEMA,line="A",environment=env,method=method,
        seed=seed,steps=cli.steps,rollout=cli.rollout,device=cli.device,
        scan_sha=ctx.base.digest(ctx.source),code=dependencies(ctx),
        rule_sha=ctx.base.digest(Path(__file__)),config=[asdict(c) for c in ctx.cfgs],
        initial_cav=ctx.stock,peaks=ctx.keys,optimizer_args=ctx.args,harl=ctx.vendor,
        rank_at_120=RANKS,opportunity="首次进入上层的已揭示乘客，每阈值只尝试一次",
        protection="已承诺首程；接客最多增加一个原决策步，不新增截止失败",
        demand=dict(train=[10000,10511],validation=19000,eval=[20000,20003],eval_policy_seeds=[123,124,125])))


def load_fixed(ctx, cli, env, method, seed):
    base = ctx.base
    cell = cli.fixed_root/"cells"/f"A__{env}__{method}__s{seed}"
    status = base.read(cell/"STATUS.json")
    job = status["job"]
    expected = contract(ctx,cli,env,method,seed)
    fields = ("line","environment","method","seed","steps","rollout","scan_sha","code","config",
              "initial_cav","peaks","optimizer_args","harl","demand")
    if (job.get("schema") != "frozen_tidal_split_v1" or any(job.get(k)!=expected[k] for k in fields)
            or status["real_steps"] != cli.steps or job != base.read(cell/"PROTOCOL.json")
            or status["evaluation_sha"] != base.digest(cell/"EVALUATION.json")):
        raise ValueError(f"{cell.name} 固定车队模型未完成或合同不匹配")
    ptr = base.read(cell/"checkpoints"/f"{cli.steps:09d}.json")
    filename = f"step_{cli.steps:09d}.pt"
    if ptr["model"] != filename or ptr["steps"] != cli.steps:
        raise ValueError("必须使用已完成的最终模型指针")
    model = cell/filename
    if base.digest(model) != ptr["sha256"]:
        raise ValueError("固定车队模型哈希不一致")
    saved = ctx.torch.load(model,map_location="cpu",weights_only=False)
    if saved["job"] != job or saved["steps"] != cli.steps:
        raise ValueError("固定车队权重与完成合同不一致")
    learner = learner_for(ctx,cli,method)
    for net, weights in zip(learner.nets,saved["nets"],strict=True):
        net.load_state_dict(weights)
        net.eval().requires_grad_(False)
    for key,value in saved["vn"].items():
        getattr(learner.vn,key).copy_(value)
    return learner, ptr["sha256"]


def paired_replay(ctx, cli, env, method, seed, folder):
    learner, sha = load_fixed(ctx,cli,env,method,seed)
    job = dict(contract(ctx,cli,env,method,seed),mode="frozen_pair",source_sha=sha,training_steps=0)
    base,t = ctx.base,ctx.torch
    proto = folder/"PROTOCOL.json"
    if proto.is_file() and base.read(proto) != job:
        raise ValueError("冻结回放输出已有其他合同")
    if not proto.exists():
        base.save(proto,job)
    pairs = folder/"pairs"
    pairs.mkdir(exist_ok=True)
    rows = []
    with t.no_grad():
        for block,rng in product(range(20000,20004),(123,124,125)):
            if (cli.output/"STOP_REQUESTED").exists():
                raise InterruptedError("已保存的配对回放可继续")
            dest = pairs/f"{block}_{rng}.json"
            if dest.exists():
                rows.append(base.read(dest))
                continue
            row = dict(context=block,rng=rng)
            for arm in ("fixed","rule"):
                base.set_seed(rng,ctx.np,t)
                day = RuleDay(ctx,"A",core.demand(ctx,block),baseline=arm)
                try:
                    h = learner.hinit()
                    while not day.done:
                        _,h = day.minute(learner,h,False)
                    row[arm] = day.result()
                finally:
                    if not day.done:
                        day.lane.close()
            a,b = row["fixed"],row["rule"]
            row["delta_att"] = b["att"] - a["att"] if a["full"] and b["full"] else None
            if row["delta_att"] is not None:
                groups = {"direct": [], "other": []}
                for k in range(2):
                    direct = {trip["pid"] for trip in b["trips"][k]}
                    for pid,att in a["leg_att"][k].items():
                        groups["direct" if pid in direct else "other"].append(b["leg_att"][k][pid]-att)
                row.update({f"delta_{k}_att":mean(v) if v else None for k,v in groups.items()})
            base.save(dest,row)
            rows.append(row)
    values = [r["delta_att"] for r in rows if r["delta_att"] is not None]
    status = dict(job=job,pairs=len(rows),both_full=len(values),
                  delta_att=mean(values) if len(values)==len(rows) else None,
                  wins=sum(v < -1e-9 for v in values),ties=sum(abs(v) <= 1e-9 for v in values),
                  losses=sum(v > 1e-9 for v in values),
                  fixed_completion=mean(r["fixed"]["completion"] for r in rows),
                  rule_completion=mean(r["rule"]["completion"] for r in rows),
                  dispatched=sum(len(trips) for r in rows for trips in r["rule"]["trips"]),
                  transfers=sum(trip["arrival_min"] is not None for r in rows
                                for trips in r["rule"]["trips"] for trip in trips))
    base.save(folder/"STATUS.json",status)
    print(f"{folder.name}：配对 {len(rows)}，双方全完 {len(values)}，"
          f"规则派车 {status['dispatched']}、完成转队 {status['transfers']}，"
          f"ATT 差（规则−固定）={status['delta_att']}",flush=True)


def child(cli):
    env,method,seed = cli.environment[0],cli.method[0],cli.seed[0]
    ctx = core.runtime(cli,env)
    parent = "replay_cells" if cli.mode == "replay" else "cells"
    folder = cli.output/parent/f"A_RULE__{env}__{method}__s{seed}"
    base = ctx.base
    with base.lock_run(folder):
        if (folder/"STOP_REQUESTED").exists():
            return 2
        if cli.mode == "replay":
            paired_replay(ctx,cli,env,method,seed,folder)
            return 0
        job = contract(ctx,cli,env,method,seed)
        proto,status = folder/"PROTOCOL.json",folder/"STATUS.json"
        if proto.is_file() and base.read(proto) != job:
            raise ValueError("规则训练输出已有其他合同")
        if not proto.exists():
            base.save(proto,job)
        if status.exists():
            saved = base.read(status)
            if saved["job"] != job or saved["evaluation_sha"] != base.digest(folder/"EVALUATION.json"):
                raise ValueError("规则训练完成标记不匹配")
            return 0
        # 只在独立子进程替换环境类；原入口、原文件、固定车队和 B 线均不改。
        original = core.Day
        core.Day = RuleDay
        try:
            result = core.train(ctx,cli,job,folder)
        except (KeyboardInterrupt, InterruptedError):
            raise
        except Exception:
            base.save(folder/"ERROR.json",dict(job=job,error=traceback.format_exc()))
            raise
        finally:
            core.Day = original
        base.save(status,result)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("replay","train"),required=True)
    p.add_argument("--environment",choices=core.CASES,nargs="+",default=list(core.CASES))
    p.add_argument("--method",choices=core.METHODS["A"],nargs="+",default=list(core.METHODS["A"]))
    p.add_argument("--seed",choices=core.SEEDS,type=int,nargs="+",default=list(core.SEEDS))
    p.add_argument("--dispatch-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--fixed-root",type=Path)
    p.add_argument("--device",choices=("cpu","cuda"))
    p.add_argument("--allow-trusted-checkpoints",action="store_true")
    p.add_argument("--child",action="store_true",help=argparse.SUPPRESS)
    cli = p.parse_args()
    cli.steps, cli.rollout = core.STEPS, 10240
    cli.device = cli.device or ("cpu" if cli.mode=="replay" else "cuda")
    cli.dispatch_root,cli.output = cli.dispatch_root.resolve(),cli.output.resolve()
    art = cli.dispatch_root/"workspace/artifacts"
    default_fixed = art/"E2_FROZEN_TIDAL_A_FIXED_V3"
    cli.fixed_root = (cli.fixed_root or default_fixed).resolve()
    protected = [cli.fixed_root, default_fixed, *(art/n for n in (
        "E2_FROZEN_TIDAL_A_FIXED_V2","E2_FROZEN_TIDAL_B_UPPER_V1",
        "E2_FIVE_AIRPORT_DISPATCH_32M","E2_SIX_AIRPORT_DISPATCH_32M",
        "E2_CAV_TIDAL_MECH_ENV_385920","k3_50km_dest_east2","E2_DENSITY_WAVE_120_ACAC_FULL"))]
    wanted = "E2_FROZEN_TIDAL_A_RULE_REPLAY" if cli.mode=="replay" else "E2_FROZEN_TIDAL_A_RULE_TRAIN"
    if (cli.output.parent != art or not cli.output.name.startswith(wanted)
            or any(cli.output==x or cli.output in x.parents or x in cli.output.parents for x in protected)):
        p.error(f"只允许写独立 artifacts/{wanted}* 目录")
    if not cli.allow_trusted_checkpoints:
        p.error("需要明确声明只加载可信的项目权重")
    rows = list(product(*map(dict.fromkeys,(cli.environment,cli.method,cli.seed))))
    if cli.child:
        if len(rows)!=1:
            p.error("子进程须且只运行一格")
        try:
            return child(cli)
        except (KeyboardInterrupt,InterruptedError):
            return 2
    failures = 0
    for env,method,seed in rows:
        if (cli.output/"STOP_REQUESTED").exists():
            return 130
        # 每格独立解释器，避免五六机场依赖串用；一格报错不阻塞后续格。
        command = [sys.executable,"-B","-u",str(Path(__file__).resolve()),"--child",
                   "--mode",cli.mode,"--environment",env,"--method",method,"--seed",str(seed),
                   "--dispatch-root",str(cli.dispatch_root),"--output",str(cli.output),
                   "--fixed-root",str(cli.fixed_root),"--device",cli.device,"--allow-trusted-checkpoints"]
        code = subprocess.run(command,check=False).returncode
        if code:
            failures += 1
            print(f"{env}/{method}/{seed} 未完成（{code}），继续后续格",flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
