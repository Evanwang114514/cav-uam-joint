"""冻结五/六机场双峰：A 固定车队三角色，B 冻结下层的二选一分流。"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
from itertools import product
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from statistics import mean
from types import SimpleNamespace


# 顺序、规模、波形和西侧配比都来自已锁定的回放，不提供改物理的命令行开关。
CASES = {
    "F5-A": ("env5", 150, 72, "am_front", 30),
    "F5-B": ("env5", 120, 48, "am_front", 34),
    "F6-A": ("env6", 120, 48, "pm_front", 30),
}
METHODS = {"A": ("ACAC", "MAPPO", "HAPPO"), "B": ("ACAC", "MAPPO")}
SEEDS = (2101, 2102, 2103, 2104)
STEPS = 1_996_800


@dataclass(frozen=True)
class Minute:
    # 双峰适配器自带记录类型；旧训练模块并不导出 Minute。
    reward: float
    minutes: float
    done: bool
    truncated: bool


def matrix(cli):
    return [(line, env, method, seed) for line, env, seed in
            product(cli.line, cli.environment, cli.seed)
            for method in (cli.method or METHODS[line])]


def runtime(cli, env_name):
    import gymnasium as gym
    import numpy as np
    import torch

    if cli.device == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("CUDA 训练请显式指定一张可用显卡")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = cli.dispatch_root.resolve()
    project = root / "workspace/projects"
    art = root / "workspace/artifacts"
    geo, n, cars, shape, west = CASES[env_name]
    deps = project / ("acac_five_dispatch_e2" if geo == "env5" else "acac_six_dispatch_e2")
    sweep = project / "cav_tidal_sweep_e2"
    sys.path[:0] = [str(deps), str(sweep)]
    import replay_cav_tidal_mechanism_env_e2 as replay
    six, base = replay.six, replay.BASE
    if Path(six.__file__).resolve().parent != deps:
        raise RuntimeError("五/六机场依赖不能在同一个进程混用")
    # 先锁住归档环境的模块，再引入本项目优化器，避免 legacy 同名模块抢占。
    import train_cav_uam as trainer
    if geo == "env5":
        import train_corridor_five_airport_dispatch_e2 as five
        regions, alloc, factory = five.REGIONS, five.CAV_START, five.lane_factory
    else:
        regions, alloc, factory = six.REGIONS, six.CAV_START, six.lane_factory
    inputs = SimpleNamespace(line=geo, config=art/"k3_50km_dest_east2/turn3_charge111111/manifest.json",
        reference_bank=art/"E2_DENSITY_WAVE_120_ACAC_FULL/DEMAND_BANK.json",
        models=art/("E2_FIVE_AIRPORT_DISPATCH_32M" if geo == "env5" else "E2_SIX_AIRPORT_DISPATCH_32M"))
    keys, base_cfgs, stamps, weights, code = replay.model_contract(inputs)
    source = art/"E2_CAV_TIDAL_MECH_ENV_385920"/geo/"PROTOCOL.json"
    contract = base.read(source)
    compare = dict(line=geo, code=code, peak_order=keys, weights=weights,
                   reference_bank=base.digest(inputs.reference_bank))
    if any(contract.get(k) != v for k,v in replay.ACAC.canonical(compare).items()):
        raise ValueError("机场源代码、正反程权重或需求库与锁定扫描不一致")
    design = [n, cars, 50, shape, 2]
    if design not in contract["design"]:
        raise ValueError("当前配置不是锁定的双峰扫描配置")
    cfgs = tuple(replace(c, passengers=n, cav_kmh=50.,access_kmh=50.,egress_kmh=50.) for c in base_cfgs)
    if len({(c.tick_min,c.decision_min) for c in cfgs}) != 1 or any(not c.egress for c in cfgs):
        raise ValueError("双峰物理时钟或末程服务合同不兼容")
    args, _, vendor = base.harl_vendor(root,np,torch)
    if any(st["harl_files"] != vendor or st["harl_args"] != replay.ACAC.canonical(args) for st in stamps):
        raise ValueError("当前 HARL 与冻结调度器训练版本不匹配")
    best = contract["selected"]["both_k6_late"]
    schedule = tuple(("rank",0,"airport",tuple(best[k])) for k in ("am","pm"))
    return SimpleNamespace(**locals(), stock=replay.stock_at_stations(cfgs[0],regions,alloc,cars,west),
                           templates=six.reference_bank(inputs.reference_bank,keys[0]))


def demand(ctx, block):
    # 保留扫描的波形和 OD 分布，用新的 OD 子流；不把索引或未公布需求交给 Actor。
    return tuple(ctx.replay.wave_demand(ctx.templates,block,ctx.n,ctx.shape,i) for i in range(2))


def load_lower(ctx, method, seed):
    result = []
    label = "ACAC_FULL" if method == "ACAC" else method
    bank = demand(ctx, 10000)
    try:
        for i,key in enumerate(ctx.keys):
            folder = ctx.inputs.models/key/"cells"/f"{label}__s{seed}"
            status = ctx.base.read(folder/"STATUS.json")
            policy = ctx.six.FrozenDispatcher(folder,status["job"],ctx.base_cfgs[i],bank[i],ctx.args,
                                               ctx.gym,ctx.np,ctx.torch,factory=ctx.factory)
            result.append(policy)
            # 冻结权重及归一化，不把任何下层模块送进学习器优化器。
            for actor in policy.actors:
                module = actor if policy.use_acac else actor.actor
                module.eval().requires_grad_(False)
            if policy.norm.training:
                raise AssertionError("下层归一化仍在更新")
        return result
    except BaseException:
        for policy in result:
            policy.close()
        raise


class Day:
    """沿用回放车池、飞机规则、物理积分及两峰车队交接。"""

    def __init__(self, ctx, line, rows, lower=None, baseline=None, audit=False):
        self.ctx,self.line,self.lower,self.baseline = ctx,line,lower,baseline
        self.rows,self.audit_enabled,self.events,self.counts = rows,audit,[],Counter()
        self.legs,self.peak,self.offset,self.serial,self.done = [],0,0,0,False
        self.passenger_att=[]
        self.roles = ("passenger","cav","aircraft") if line == "A" else ("service",)
        self.passenger_role = -1  # Critic 在本物理步首个决策之前读取状态。
        self.control = SimpleNamespace(cav_prior=.15)
        self.frame_dim = max(len(ctx.cfgs[i].stations)*len(ctx.six.STATION_FIELDS)+len(ctx.six.GLOBAL_FIELDS)
                             for i in range(2))
        self.global_dim = self.frame_dim+10
        self.air_obs = max((ctx.six.HISTORY+1)*self.frame_dim+sum(map(len,ctx.six.observation_fields(c)))
                           for c in ctx.cfgs)
        cap = ctx.n
        self.candidate_layout = {1:(self.global_dim+4,cap)} if line == "A" else {}
        self.n_actions = (max(len(c.departures()) for c in ctx.cfgs),cap,
                          max(len(c.departures()) for c in ctx.cfgs)) if line == "A" else (2,)
        self.obs_dims = (self.air_obs+2,self.global_dim+4+7*cap,self.air_obs+2) if line == "A" else (self.global_dim+10,)
        self.choose = None
        self.open_peak(ctx.stock)

    def open_peak(self, stock):
        c = self.ctx
        cfg, rows = c.cfgs[self.peak], self.rows[self.peak]
        rule = c.schedule[self.peak] if self.baseline == "scan_rule" else c.replay.NONE
        owner = self

        class Physics(c.replay.Physics):
            def _match(self, stage, vehicles):
                if owner.line != "A":
                    return super()._match(stage,vehicles)
                owner.match(self,stage,vehicles)

        self.lane = c.factory(c.gym,c.np,cfg,rows)
        self.e = self.lane.env = Physics(cfg,stock,c.regions,rule)
        self.lane.reset(seed=123)
        if self.lower:
            self.lower[self.peak].reset_history()

    def global_obs(self):
        e,m = self.e,self.e.cfg.tick_min
        fr = self.lane.frame()

        def resources(cars):
            busy = [c for c in cars if c.busy]
            return (len(cars)/self.ctx.cars, len(busy)/self.ctx.cars,
                    min((c.free_at-e.now for c in busy),default=0)*m/60.)

        incoming = [c for c in e.first if c.ident in e.trips and c.busy]
        return (*fr,*([0.]*(self.frame_dim-len(fr))),float(self.peak),
                max(0.,120-e.now*m)/120.,*resources(e.first),*resources(e.last),
                len(incoming)/self.ctx.cars,min((c.free_at-e.now for c in incoming),default=0)*m/60.)

    def decision(self, role, who, obs, mask, options, phase):
        self.serial += 1
        d = self.ctx.trainer.Decision(self.serial,self.offset+self.e.now,role,who,tuple(options),tuple(obs),tuple(mask))
        idx = self.choose(d)
        if not 0 <= idx < len(options) or not d.mask[idx]:
            raise AssertionError("选择了掩码外或已失效的动作")
        self.counts[phase] += 1
        if self.audit_enabled and len(self.events) < 512:
            self.events.append(dict(tick=d.tick,peak=self.peak,stage=phase,subject=who,
                                    action=options[idx],state_version=self.serial))
        return idx

    def air_decision(self, role, subject, raw, mask):
        count = len(mask)
        pad = self.n_actions[role]-count
        obs = (*raw,*([0.]*(self.air_obs-len(raw))),float(self.peak),count/3.)
        return self.decision(role,subject,obs,(*mask,*([False]*pad)),self.e.dep,
                             "station" if role == 0 else "relocate")

    def match(self, e, stage, cars):
        if self.choose is None:
            # reset 的首次事件只能揭示待选站乘客，不能提前匹配首末程。
            if any(p.state == stage+"_wait" for p in e.passengers.values()):
                raise AssertionError("出现未经过决策入口的 CAV 候选")
            return
        for car in cars:
            if car.busy:
                continue
            waiting = sorted((p for p in e.passengers.values() if p.state==stage+"_wait"),
                             key=lambda p:(p.since,p.req.id))
            if not waiting:
                break
            options, feats = [], []
            for p in waiting:
                pickup,drop = ((p.req.origin,e.cfg.stations[p.dep].xy) if stage=="first" else
                               (e.cfg.stations[p.arr].xy,p.req.destination))
                empty=e._drive(car.xy,pickup,e.cfg.cav_kmh)
                ride=e._drive(pickup,drop,e.cfg.cav_kmh)
                m=e.cfg.tick_min/60.
                options.append((p,empty,ride,pickup,drop))
                feats.extend((pickup[0]/60.,pickup[1]/60.,float(stage=="last"),(e.now-p.since)*m,
                              empty*m,ride*m,1.))
            extra = self.ctx.n-len(options)
            obs = (*self.global_obs(),*map(lambda x:x/60.,car.xy),float(stage=="last"),float(self.peak),
                   *feats,*([0.]*(7*extra)))
            idx = self.decision(1,car.ident,obs,(*([True]*len(options)),*([False]*extra)),
                                [x[0].req.id for x in options],stage)
            p,empty,ride,pickup,drop=options[idx]
            if car.busy or p.state!=stage+"_wait" or (stage=="first" and p.dep not in e.dep):
                raise AssertionError("选站未提交、乘客已被承诺或车辆已被占用")
            car.busy,car.free_at,car.drop=True,e.now+empty+ride,drop
            e._phase(p,stage+"_pickup")
            e._push(e.now+empty,e._pickup,car,p,stage,pickup)
            e._push(car.free_at,e._drop,car,p,stage,drop)
            if stage=="first":
                e._push(car.free_at,e._arrive_queue,p)

    def offer_direct(self,p):
        e=self.e
        if self.baseline:
            return
        # 与扫描规则同一运力预算：不强迫凑满，达到每峰上限后只允许联运。
        if len(e.trips)>=len(self.ctx.schedule[self.peak][3]):
            self.counts["forced_uam_quota"]+=1
            return
        ride=e._drive(p.req.origin,p.req.destination,e.cfg.cav_kmh)
        legal=sorted((e._drive(c.xy,p.req.origin,e.cfg.cav_kmh),c.ident,c) for c in e.first if not c.busy)
        if not legal or e.now+legal[0][0]+ride>e.cutoff:
            self.counts["forced_uam_resource"]+=1
            return
        empty,_,car=legal[0]
        m=e.cfg.tick_min/60.
        # 联运 ETA 是用当前队列、已承诺车程和已知地理计算的基线代理，不读取未来订单。
        first=min(max(0,c.free_at-e.now)+e._drive(c.drop if c.busy else c.xy,p.req.origin,e.cfg.cav_kmh)
                  for c in e.first)
        tail=min(max(0,c.free_at-e.now)+e._drive(c.drop if c.busy else c.xy,e.cfg.stations[p.arr].xy,e.cfg.cav_kmh)
                 for c in e.last)
        uam=min(first+e._drive(p.req.origin,e.cfg.stations[s].xy,e.cfg.cav_kmh)+e._air(s,p.arr)
                *(1+len(e.queue[s])/max(1,sum(a.station==s and a.state=="ready" for a in e.planes.values())))
                for s in e.dep)+tail+e._drive(e.cfg.stations[p.arr].xy,p.req.destination,e.cfg.cav_kmh)
        obs=(*self.global_obs(),*(x/60. for x in (*p.req.origin,*p.req.destination)),
             (e.now-p.since)*m,empty*m,ride*m,uam*m,
             float(e.src),sum(q.state=="route" for q in e.passengers.values())/self.ctx.n)
        if self.decision(0,p.req.id,obs,(True,True),("UAM","DIRECT"),"service"):
            if p.state!="route" or car.busy or p.dep is not None:
                raise AssertionError("直达动作重复承诺或发生在选站之后")
            e.trips[car.ident]=dict(car=car.ident,pid=p.req.id,dispatch_min=e.now*e.cfg.tick_min,
                arrival_min=None,candidates=len(legal),target_jobs=0)
            car.busy,car.free_at,car.drop=True,e.now+empty+ride,p.req.destination
            e._phase(p,"direct_pickup")
            e._push(e.now+empty,e._pickup,car,p,"direct",p.req.origin)
            e._push(car.free_at,e._drop,car,p,"direct",p.req.destination)
            self.counts["direct"] += 1

    def minute(self, learner, h, record=True):
        c,e,l=self.ctx,self.e,self.lane
        t=learner.torch
        early=self.offset+e.now
        x=learner.flat(self.global_obs())
        ah,ch=(tuple(z.detach().cpu().numpy().copy() for z in h) if record and learner.acac else (None,None))
        if record:
            y=learner.cvalue(h[1][None]) if learner.acac else learner.vc.get_values(x[None],*learner.pad(1))[0]
            val=float(y.item()); raw=float(learner.vn.denormalize(y).item())
        else:
            val=raw=None
        atoms=[]
        self.choose=lambda d:learner.decision(self,d,h,atoms if record else None)
        last=None
        # 同刻逐个提交；UAM 乘客选站后方可进首程候选，直达乘客永远不进入选站。
        while (p:=l.focal()) is not None:
            if self.line=="B":
                self.offer_direct(p)
                if p.state!="route":continue
            raw_obs=l.observation()
            act=(self.air_decision(0,p.req.id,raw_obs,(True,)*len(e.dep)) if self.line=="A" else
                 self.lower[self.peak].pick(l,0,raw_obs))
            if sum(q.state=="route" for q in e.passengers.values())==1:
                last=act
                break
            l.route_only(act)
        if last is None and self.line=="B":
            # 保持既有下层自身的无乘客历史语义；这不是上层的一个训练样本。
            last=self.lower[self.peak].pick(l,0,l.observation())
        obs,_,_,_,info=l.step(0 if last is None else last)
        while any(info["legal"]):
            mask=tuple(info["legal"])
            act=(self.air_decision(2,l.plane.id,obs,mask) if self.line=="A" else
                 self.lower[self.peak].pick(l,1,obs,mask))
            obs,_,_,_,info=l.step(act)
        _,reward,done,trunc,info=l.step(c.six.per.FINISH)
        self.choose=None
        end=self.offset+e.now
        if done or trunc:
            row,stock=e.finish(info.get("metrics"))
            self.legs.append(row)
            self.passenger_att.extend(sum(p.phases.values())*e.cfg.tick_min
                                      for p in e.passengers.values() if p.state=="finished")
            if self.peak==0 and stock is not None:
                l.close();self.offset+=e.now;self.peak=1;self.open_peak(stock)
            else:
                self.done=True
                l.close()
                if self.peak==0 and record:
                    # 禁止用早峰未完成来跳过晚峰并取得虚假的训练收益。
                    raise RuntimeError("训练早峰未全员送达，按原回放合同不能冻结交车；保留上次训练断点")
        m=Minute(float(reward),(end-early)*e.cfg.tick_min,self.done,bool(trunc))
        return dict(mark=m,global_obs=x,value_raw=raw,value_old=val,early=early,end_tick=end,
                    events=atoms,ah=ah,ch=ch,first_p=False),h

    def peek_passenger(self):
        return None

    def result(self):
        r=self.ctx.replay.flatten_rows(self.legs,self.ctx.n,2,None)
        full=r["full"]
        return dict(att=r["att"] if full else None,completion=r["completion"],full=full,
                    att_p90=float(self.ctx.np.percentile(self.passenger_att,90)) if full else None,
                    att_p95=float(self.ctx.np.percentile(self.passenger_att,95)) if full else None,
                    **{k:r[k] for k in ("am_att","pm_att","am_end_west","pm_end_west","am_transferred",
                                         "pm_transferred","am_first_wait","pm_first_wait","am_air_wait","pm_air_wait",
                                         "am_last_wait","pm_last_wait")},counts=dict(self.counts))


def audit_unrevealed(ctx,line,lower):
    # 两次 reset 只交换一个未来需求的 OD；已揭示的第一个乘客和其他资源保持一致。
    original=demand(ctx,30000)
    late=original[0][-1]
    altered=((*original[0][:-1],replace(late,origin=original[0][-2].origin,
                                        destination=original[0][-2].destination)),original[1])
    a,b=[Day(ctx,line,x,lower) for x in (original,altered)]
    try:
        if late.time_min<=a.e.now*a.e.cfg.tick_min or a.global_obs()!=b.global_obs() or not ctx.np.array_equal(
                a.lane.observation(),b.lane.observation()):
            raise AssertionError("未揭示未来 OD 影响当前观测")
    finally:
        a.lane.close();b.lane.close()
    return True


def evaluate(ctx,line,learner,lower,cli,audit=False):
    base,t,np=ctx.base,ctx.torch,ctx.np
    saved=base.rng_snapshot(np,t)
    rows=[]
    # 评估只用与训练不相交的 OD 子流；波形仍是冻结的四套模板。
    try:
        with t.no_grad():
            arms=(None,"all_uam","scan_rule") if line=="B" else (None,)
            for block,rng in product((30000,) if audit else range(20000,20004),
                                     (123,) if audit else (123,124,125)):
                trace=demand(ctx,block)
                for arm in arms:
                    base.set_seed(rng,np,t)
                    day=Day(ctx,line,trace,lower,arm,audit)
                    h=learner.hinit()
                    while not day.done:
                        _,h=day.minute(learner,h,False)
                    row=dict(context=block,rng=rng,arm=arm or "learned",**day.result())
                    if audit:
                        row["events"]=day.events
                    rows.append(row)
    finally:
        base.rng_restore(saved,learner.device,np,t)
    return rows


def save_state(ctx,learner,folder,job,step,episode,loss,counters):
    base,t,np=ctx.base,ctx.torch,ctx.np
    p=folder/"RESUME.json"
    before=base.read(p)["model"] if p.is_file() else ""
    name=(f"step_{step:09d}.pt" if step==job["steps"] else
          "rolling_b.pt" if before=="rolling_a.pt" else "rolling_a.pt")
    tmp=folder/(name+".pending")
    t.save(dict(job=job,steps=step,episode=episode,nets=[net.state_dict() for net in learner.nets],
                opts=[o.state_dict() for o in learner.opts],rng=base.rng_snapshot(np,t),
                vn={k:getattr(learner.vn,k).detach().cpu() for k in ctx.replay.ACAC.VALUE_KEYS}),tmp)
    tmp.replace(folder/name)
    pointer=dict(steps=step,model=name,sha256=base.digest(folder/name))
    base.save(p,pointer)
    if step==job["steps"]:
        base.save(folder/"checkpoints"/f"{step:09d}.json",pointer)
    base.save(folder/"updates"/f"{step:09d}.json",dict(real_steps=step,episodes=episode,loss=loss,actions=dict(counters)))


def restore(ctx,learner,folder,job):
    p=folder/"RESUME.json"
    if not p.is_file():
        return 0,0
    ptr=ctx.base.read(p)
    filename=ptr["model"]
    if filename not in ("rolling_a.pt","rolling_b.pt",f"step_{job['steps']:09d}.pt"):
        raise ValueError("异常的断点权重路径")
    model=folder/filename
    if ctx.base.digest(model)!=ptr["sha256"]:
        raise ValueError("断点哈希不一致")
    st=ctx.torch.load(model,map_location="cpu",weights_only=False)
    if st["job"]!=job or st["steps"]!=ptr["steps"] or not 0<st["steps"]<=job["steps"]:
        raise ValueError("断点合同或真实步数不匹配")
    for n,w in zip(learner.nets,st["nets"],strict=True):n.load_state_dict(w)
    for o,w in zip(learner.opts,st["opts"],strict=True):o.load_state_dict(w)
    for k,v in st["vn"].items():getattr(learner.vn,k).copy_(v)
    ctx.base.rng_restore(st["rng"],learner.device,ctx.np,ctx.torch)
    return st["steps"],st["episode"]


def train(ctx,cli,job,folder):
    base,np,t,tr=ctx.base,ctx.np,ctx.torch,ctx.trainer
    line,method,seed=job["line"],job["method"],job["seed"]
    base.set_seed(seed,np,t)
    lower=load_lower(ctx,method,seed) if line=="B" else None
    frozen_before = None
    try:
        if lower:
            frozen_before=[frozen_digest(p,t) for p in lower]
        proto=Day(ctx,line,demand(ctx,10000),lower)
        learner=tr.Learner("MAPPO" if line=="B" else method,proto,ctx.args,t.device(cli.device),np,t,ctx.gym)
        proto.lane.close()
        step,episode=restore(ctx,learner,folder,job)
        audit=folder/"INTERFACE_AUDIT.json"
        if not audit.is_file():
            base.save(audit,dict(job=job,roles=learner.roles,observation_dims=proto.obs_dims,
                masks=proto.n_actions,trial=evaluate(ctx,line,learner,lower,cli,audit=True),
                lower_frozen=bool(lower),unrevealed_od_invariance=audit_unrevealed(ctx,line,lower),
                order="上层→选站→首末程匹配→合法逐架调机"))
        start,begun=step,time.monotonic()
        while step<cli.steps:
            if (cli.output/"STOP_REQUESTED").exists() or (folder/"STOP_REQUESTED").exists():
                raise InterruptedError("收到暂停标记，上一个完整更新的断点已保存")
            before=step
            records,tails,counters=[],[],Counter()
            with t.no_grad():
                while step<cli.steps and step-before<cli.rollout:
                    # 每次更新从完整双峰边界续起。最后一个预算边界允许截取片段并 bootstrap。
                    day=Day(ctx,line,demand(ctx,10000+episode%512),lower)
                    h=learner.hinit(); lane=[]
                    while not day.done and step<cli.steps:
                        if (cli.output/"STOP_REQUESTED").exists() or (folder/"STOP_REQUESTED").exists():
                            day.lane.close()
                            raise InterruptedError("暂停：未提交的当前 rollout 会在恢复后重采")
                        row,h=day.minute(learner,h)
                        lane.append(row);step+=1
                    tails.append(0. if day.done else learner.tail_value(day,h))
                    records.append(lane);counters.update(day.counts);episode+=1
                    if not day.done:day.lane.close()
            for opt,lr in zip(learner.opts,[ctx.args["lr"]]*learner.n_roles+[ctx.args["critic_lr"]],strict=True):
                opt.param_groups[0]["lr"]=lr*(1-before/cli.steps)
            tr.credit(learner,records,tails)
            loss=(learner.train_acac(list(tr.segments(records,ctx.args["data_chunk_length"])),audit=before==start)
                  if learner.acac else learner.train_harl([m for ep in records for m in ep]))
            save_state(ctx,learner,folder,job,step,episode,loss,counters)
            base.save(folder/"LIVE.json",dict(real_steps=step,phase="trained_rollout",episodes=episode,
                       real_fps=(step-start)/max(1.,time.monotonic()-begun)))
            print(f"{folder.name}：{step:,}/{cli.steps:,} 物理推进步",flush=True)
            if step//204800>before//204800 and step<cli.steps:
                # 中途曲线只看另一个验证 OD 子流，不提前打开正式评估上下文。
                with t.no_grad():
                    d=Day(ctx,line,demand(ctx,19000),lower); h=learner.hinit()
                    snapshot=base.rng_snapshot(np,t)
                    try:
                        base.set_seed(122,np,t)
                        while not d.done:_,h=d.minute(learner,h,False)
                        base.save(folder/"validation"/f"{step:09d}.json",d.result())
                    finally:
                        base.rng_restore(snapshot,learner.device,np,t)
        rows=evaluate(ctx,line,learner,lower,cli)
        if lower and frozen_before!=[frozen_digest(p,t) for p in lower]:
            raise AssertionError("上层训练改变了下层权重或归一化")
        evaluation=folder/"EVALUATION.json"
        base.save(evaluation,dict(job=job,episodes=rows))
        summary={}
        for arm in sorted({r["arm"] for r in rows}):
            rs=[r for r in rows if r["arm"]==arm]
            summary[arm]=dict(n=len(rs),full=sum(r["full"] for r in rs),completion=mean(r["completion"] for r in rs),
                              att=mean(r["att"] for r in rs) if all(r["full"] for r in rs) else None)
        return dict(job=job,real_steps=step,evaluation_sha=base.digest(evaluation),episodes=len(rows),summary=summary)
    finally:
        for policy in lower or ():policy.close()


def frozen_digest(policy,t):
    import hashlib
    h=hashlib.sha256()
    for actor in policy.actors:
        module=actor if policy.use_acac else actor.actor
        for value in module.state_dict().values():h.update(value.detach().cpu().numpy().tobytes())
    normal=policy.norm.obs_rms
    for value in (normal.mean,normal.var,normal.count):h.update(policy.np.asarray(value).tobytes())
    return h.hexdigest()


def child(cli,row):
    line,env,method,seed=row
    ctx=runtime(cli,env)
    folder=cli.output/"cells"/f"{line}__{env}__{method}__s{seed}"
    base=ctx.base
    job=ctx.replay.ACAC.canonical(dict(schema="frozen_tidal_split_v1",line=line,environment=env,method=method,seed=seed,
        steps=cli.steps,rollout=cli.rollout,device=cli.device,scan_sha=base.digest(ctx.source),
        code={s.name:base.digest(s) for s in (Path(__file__),Path(ctx.trainer.__file__),
            Path(ctx.replay.__file__),Path(ctx.trainer.__file__).with_name("candidate_policy.py"))},
        config=[asdict(c) for c in ctx.cfgs],initial_cav=ctx.stock,peaks=ctx.keys,
        timing="沿用既有物理决策网格；CAV 仍在真实释放事件中匹配",
        upper_optimizer="MAPPO 单角色" if line=="B" else None,lower_frozen=method if line=="B" else None,
        upper_quota=[len(x[3]) for x in ctx.schedule] if line=="B" else None,
        optimizer_args=ctx.args,harl=ctx.vendor,weights=ctx.weights if line=="B" else None,
        demand=dict(train=[10000,10511],validation=19000,eval=[20000,20003],eval_policy_seeds=[123,124,125])))
    with base.lock_run(folder):
        contract=folder/"PROTOCOL.json"
        if contract.exists() and base.read(contract)!=job:
            raise ValueError("实验格已经绑定不同合同，不能覆盖")
        if not contract.exists():base.save(contract,job)
        status=folder/"STATUS.json"
        if status.exists():
            done=base.read(status)
            if done["job"]!=job or done["evaluation_sha"]!=base.digest(folder/"EVALUATION.json"):
                raise ValueError("完成标记与评估文件不匹配")
            return 0
        if (folder/"STOP_REQUESTED").exists():
            print(f"{folder.name} 仍暂停，跳过该格",flush=True)
            return 2
        try:
            result=train(ctx,cli,job,folder)
        except (KeyboardInterrupt,InterruptedError):
            return 2
        except Exception:
            base.save(folder/"ERROR.json",dict(job=job,error=traceback.format_exc()))
            raise
        base.save(status,result)
    return 0


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--line",choices=("A","B"),nargs="+",default=["A"])
    p.add_argument("--environment",choices=CASES,nargs="+",default=list(CASES))
    p.add_argument("--method",choices=METHODS["A"],nargs="+")
    p.add_argument("--seed",choices=SEEDS,type=int,nargs="+",default=list(SEEDS))
    p.add_argument("--dispatch-root",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--steps",type=int,default=STEPS)
    p.add_argument("--rollout",type=int,default=10240)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--plan",action="store_true")
    p.add_argument("--allow-trusted-checkpoints",action="store_true")
    p.add_argument("--child",action="store_true",help=argparse.SUPPRESS)
    cli=p.parse_args(argv)
    for key in ("line","environment","method","seed"):
        xs=getattr(cli,key)
        if xs:setattr(cli,key,list(dict.fromkeys(xs)))
    if cli.method and any(m not in METHODS[l] for l,m in product(cli.line,cli.method)):
        p.error("B 线只允许 ACAC/MAPPO 冻结下层")
    rows=matrix(cli)
    if cli.plan:
        for row in rows: print(*row)
        print(f"{len(rows)} 格，{len(rows)*cli.steps:,} 真实物理步；A 动态组留待下一轮")
        return 0
    if not (cli.output and cli.dispatch_root and cli.allow_trusted_checkpoints and min(cli.steps,cli.rollout)>0):
        p.error("正式入口需指定项目、独立输出目录及可信权重声明")
    cli.output=cli.output.resolve();cli.dispatch_root=cli.dispatch_root.resolve()
    art=cli.dispatch_root/"workspace/artifacts"
    source_roots=[art/n for n in ("E2_FIVE_AIRPORT_DISPATCH_32M","E2_SIX_AIRPORT_DISPATCH_32M",
                                       "E2_CAV_TIDAL_MECH_ENV_385920","k3_50km_dest_east2",
                                       "E2_DENSITY_WAVE_120_ACAC_FULL")]
    if any(cli.output==x or cli.output in x.parents or x in cli.output.parents for x in source_roots):
        p.error("输出与只读归档目录重叠")
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
    if cli.child:
        if len(rows)!=1:p.error("子进程只允许一格")
        return child(cli,rows[0])
    failed=0
    for line,env,method,seed in rows:
        if (cli.output/"STOP_REQUESTED").exists():return 130
        # 五、六机场代码同名但版本不完全相同，分别在干净的 Python 进程加载。
        cmd=[sys.executable,"-B","-u",str(Path(__file__).resolve()),"--child","--line",line,
             "--environment",env,"--method",method,"--seed",str(seed),"--dispatch-root",str(cli.dispatch_root),
             "--output",str(cli.output),"--steps",str(cli.steps),"--rollout",str(cli.rollout),
             "--device",cli.device,"--allow-trusted-checkpoints"]
        code=subprocess.run(cmd,check=False).returncode
        if code:
            failed+=1
            print(f"本格未完成：{line}/{env}/{method}/{seed}，返回 {code}；继续后续格",flush=True)
    return int(bool(failed))


if __name__=="__main__":
    raise SystemExit(main())
