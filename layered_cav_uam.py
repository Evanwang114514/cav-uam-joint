"""可组合的空地调度：物理时钟不变，固定控制器和学习角色共用合法动作接口。"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, fields, replace
from math import isfinite
from numbers import Integral

from cav_uam_env import (AIR, GROUND, LAST_GROUND, MODES, PASSENGER, CavPhysics,
                         Decision, JointEnv, PriorityCorridor)
from corridor_env import Config, Region, Request, Station, validate_requests

SERVICE = 4
CONTROLLERS = ("learned", "rule", "analytic")
LANE_ROLES = ("passenger", "cav", "aircraft", "cav", "service")


@dataclass(frozen=True)
class ControlView:
    """自定义解析控制器只接收当前决策；返回候选下标，不直接改写环境。"""

    decision: Decision
    role: str
    stage: str
    match_mode: str
    rule_index: int
    analytic_costs: tuple[float, ...]


@dataclass(frozen=True)
class LayeredControl:
    passenger: str = "learned"
    aircraft: str = "learned"
    cav: str = "rule"
    service: str = "off"
    last_match: str = "same"
    vehicle_top_k: int = 0
    direct_cap: int = 32
    cav_prior: float = .15

    def __post_init__(self):
        if any(getattr(self, k) not in CONTROLLERS for k in ("passenger", "aircraft", "cav")):
            raise ValueError("下层控制器必须是 learned、rule 或 analytic")
        if self.service not in ("off", *CONTROLLERS):
            raise ValueError("上层控制器必须是 off、learned、rule 或 analytic")
        if self.last_match not in ("same", *MODES):
            raise ValueError("未知末程匹配方向")
        if type(self.vehicle_top_k) is not int or self.vehicle_top_k < 0:
            raise ValueError("vehicle_top_k 必须是非负整数；0 表示保留所有车辆")
        if type(self.direct_cap) is not int or self.direct_cap < 1:
            raise ValueError("直达候选上限必须是正整数")
        if not isfinite(self.cav_prior) or self.cav_prior < 0:
            raise ValueError("CAV 路程先验须为有限的非负数")


def add_control_args(parser, *, learned=True):
    kinds = CONTROLLERS if learned else ("rule", "analytic")
    parser.add_argument("--passenger-control", choices=kinds, default=kinds[0])
    parser.add_argument("--aircraft-control", choices=kinds, default=kinds[0])
    parser.add_argument("--cav-control", choices=kinds, default="rule")
    parser.add_argument("--service-control", choices=("off", *kinds), default="off")
    parser.add_argument("--last-match", choices=("same", *MODES), default="same")
    parser.add_argument("--vehicle-top-k", type=int, default=0,
                        help="只针对乘客选车：0 为全部车辆，大于 0 取最近的 K 辆")
    parser.add_argument("--direct-cap", type=int, default=32, help="每次上层合法直达候选上限")
    parser.add_argument("--cav-prior", type=float, default=.15, help="CAV 候选打分每分钟路程先验强度")


def control_from_args(cli):
    return LayeredControl(passenger=cli.passenger_control, aircraft=cli.aircraft_control,
                          cav=cli.cav_control, service=cli.service_control, last_match=cli.last_match,
                          vehicle_top_k=cli.vehicle_top_k, direct_cap=cli.direct_cap, cav_prior=cli.cav_prior)


def load_frozen_config(document):
    # 不调用旧 E2 构造器覆盖开关；该输入必须已经包含所需方向的已冻结物理参数。
    raw = dict(document.get("cfg", document.get("config", document)))
    unknown = set(raw)-{f.name for f in fields(Config)}
    if unknown:
        raise ValueError(f"冻结环境包含本项目物理引擎尚未识别的字段：{sorted(unknown)}")
    raw["stations"] = {k: Station(**{**v, "xy": tuple(v["xy"])}) for k,v in raw["stations"].items()}
    for name in ("origins", "destinations"):
        raw[name] = tuple(Region(**{**v, "box": tuple(v["box"])}) for v in raw[name])
    cfg = Config(**raw).validate()
    if not cfg.egress or cfg.seats != 1 or cfg.decision_min != 1:
        raise ValueError("当前分层调度要求单座、门到门和 1 分钟决策边界；不自动改写冻结参数")
    return cfg


def load_requests(cfg, path):
    # 五机场训练目录的需求包已按该方向还原坐标；不把老走廊 CSV 强行镜像。
    import train_eval_corridor_uagmc_happo_mappo as base

    if path.suffix.lower() != ".json":
        return tuple(base.trace(cfg,path)), None
    document = base.read(path)

    def convert(rows):
        values = tuple(validate_requests([Request(**{**r,"origin":tuple(r["origin"]),
                                                      "destination":tuple(r["destination"])}) for r in rows]))
        if not values or values[-1].time_min >= cfg.cutoff_min:
            raise ValueError("方向需求包不能为空，且全部请求须在物理截止前揭示")
        return values

    train = convert(document["train"])
    final = [(k,convert(v)) for k,v in sorted(document.items()) if k.startswith("final_")]
    if not final:
        raise ValueError("冻结需求包没有 final_ 评估轨迹；不得用训练请求冒充最终评估")
    return train,final


class TransferPhysics(CavPhysics):
    """增加载客跨区动作；只有实际送达才把车辆加入目的区车池。"""

    lock_legacy_speed = False

    def reset(self, requests=None):
        self.direct = Counter()
        self.direct_trips = []
        return super().reset(requests)

    def direct_job(self, car, p):
        speed = self.cfg.cav_kmh
        return (self._drive(car.xy, p.req.origin, speed),
                self._drive(p.req.origin, p.req.destination, speed))

    def assign_direct(self, cid, pid):
        car, p = self.cars[cid], self.passengers[pid]
        if car.passenger is not None or p.state != "cav_wait" or not self.last_car_count:
            raise ValueError("只允许起点车池的空车承接尚未派车的乘客")
        empty, ride = self.direct_job(car, p)
        if self.now + empty + ride > self.cutoff:
            raise ValueError("直达无法在计量截止之前完成")
        airport = p.dep
        p.dep = None  # 此前的选站是首程预案，还没有入航空队列或承诺机场接驳车。
        car.passenger, car.station, car.until = pid, None, self.now + empty + ride
        self._phase(p, "direct_pickup")
        self.direct.update(assignments=1, empty_ticks=empty, loaded_ticks=ride)
        trip = dict(car=cid, passenger=pid, start=self.now, finish=None, replaced_station=airport)
        self.direct_trips.append(trip)
        self._push(self.now + empty, self._direct_pickup, cid, pid, ride, trip)

    def _direct_pickup(self, cid, pid, ride, trip):
        car, p = self.cars[cid], self.passengers[pid]
        if car.passenger != pid or p.state != "direct_pickup":
            raise AssertionError("直达接客生命周期不一致")
        self.direct["empty_km"] += self.dist_km(car.xy, p.req.origin)
        car.xy = p.req.origin
        self._phase(p, "direct_ride")
        self._push(self.now + ride, self._direct_drop, cid, pid, trip)

    def _direct_drop(self, cid, pid, trip):
        car, p = self.cars[cid], self.passengers[pid]
        if car.passenger != pid or p.state != "direct_ride" or cid in self.last_cars:
            raise AssertionError("直达送达或跨区归队不合法")
        self.direct["loaded_km"] += self.dist_km(car.xy, p.req.destination)
        car.xy, car.passenger, car.station, car.until = p.req.destination, None, None, self.now
        self.last_cars[cid] = self.cars.pop(cid)
        self.direct["transferred"] += 1
        trip["finish"] = self.now
        self._finish(p)

    def metrics(self):
        if not self.direct_trips:
            out = super().metrics()
        else:
            # 原指标口径不变，只补齐直达空驶接客和载客两段。
            out = PriorityCorridor.metrics(self)
            n = out["generated"]
            names = ("cav_wait", "cav_pickup", "cav_ride", "last_cav_wait", "last_cav_pickup",
                     "last_cav_ride", "direct_pickup", "direct_ride")
            phases = out["phase_min_per_generated"]
            for state in names:
                ticks = sum(p.phases[state] + (self.now-p.since if p.state == state else 0)
                            for p in self.passengers.values())
                phases[state] = ticks*self.cfg.tick_min/n
            if abs(sum(phases.values())-out["fixed_cutoff_cost_min"]) > 1e-7:
                raise AssertionError("直达及 UAM 分段与累计人时不守恒")
            wait = ("route", "cav_wait", "cav_pickup", "last_cav_wait", "last_cav_pickup",
                    "direct_pickup", "queue", "pad_wait")
            out["awt_min"] = sum(phases[k] for k in wait) if out["all_requests_finished"] else None
            out["ground_diagnostics"] = dict(self.ground, fleet=len(self.cars))
            out["last_ground_diagnostics"] = dict(self.last_ground, fleet=len(self.last_cars))
        out["direct_diagnostics"] = dict(self.direct, trips=[dict(x) for x in self.direct_trips],
                                         origin_fleet=len(self.cars), destination_fleet=len(self.last_cars))
        return out


class LayeredLane(JointEnv):
    physics_type = TransferPhysics

    def __init__(self, cfg, requests, car_count, mode, candidate_cap, allocation,
                 last_car_count, last_allocation, control):
        if control.service != "off" and last_car_count <= 0:
            raise ValueError("开启直达跨区时必须配置末程车辆池")
        self.control = control
        # 跨区后，目的区候选车辆最多为两侧初始车数之和。
        requests = tuple(requests)
        cap = (max(len(requests) if candidate_cap is None else candidate_cap,car_count+last_car_count)
               if control.service != "off" else candidate_cap)
        super().__init__(cfg, requests, car_count, mode, cap, allocation, last_car_count, last_allocation)

    def reset(self):
        serial = getattr(self, "serial", 0)
        self._keep_once = False
        self.reward_pieces = []
        self.audit = Counter()
        super().reset()
        self.serial = serial  # 上一回合遗留令牌不能恰好撞上下一回合决策。

    def global_obs(self):
        core = super().global_obs()
        if self.control.service == "off":
            return core
        e = self.e
        flights = [r for r in e.direct_trips if r["finish"] is None]
        total = e.car_count+e.last_car_count
        # 通知下层实际变动：途中算承诺、不算目的区可用车；送达后由目的区正常接单。
        return (*core, len(e.cars)/total, len(e.last_cars)/total, len(flights)/total,
                min((e.cars[r["car"]].until-e.now for r in flights), default=0)*e.cfg.tick_min/60.)

    def _advance_time(self, tick):
        e = self.e
        # 记录分段的人时，以便事件版只对真实时间推进贴现。
        self.reward_pieces.append((e.now, tick, len(e.passengers)-e.finished))
        super()._advance_time(tick)

    def match_mode(self, last):
        return self.control.last_match if last and self.control.last_match != "same" else self.mode

    def _ground(self, last=False):
        if not last and self.control.service != "off":
            if self._keep_once:
                self._keep_once = False
            elif (service := self._service()) is not None:
                return service
        main_mode = self.mode
        self.mode = self.match_mode(last)
        try:
            d = super()._ground(last)
            if d is not None and self.mode == MODES[1] and self.control.vehicle_top_k:
                d = self._vehicle_shortlist(d, last)
            return d
        finally:
            self.mode = main_mode

    def _vehicle_shortlist(self, d, last):
        e = self.e
        pool, job = (e.last_cars, e.last_car_job) if last else (e.cars, e.car_job)
        p = e.passengers[d.focus]
        ids = sorted(range(len(d.candidates)), key=lambda i: (job(pool[d.candidates[i]], p)[0], d.candidates[i]))
        selected = ids[:self.control.vehicle_top_k]
        if len(selected) == len(ids):
            return d
        self.audit["vehicle_candidates_omitted"] += len(ids)-len(selected)
        start = self.global_dim + 8
        features = tuple(v for i in selected for v in d.obs[start+i*7:start+(i+1)*7])
        room = len(d.mask)-len(selected)
        self.pending = replace(d, candidates=tuple(d.candidates[i] for i in selected),
                               obs=(*d.obs[:start], *features, *((0.,)*(7*room))),
                               mask=(*((True,)*len(selected)), *((False,)*room)))
        return self.pending

    def _service(self):
        e = self.e
        waiting = [p for p in e.passengers.values() if p.state == "cav_wait"]
        idle = [c for c in e.cars.values() if c.passenger is None]
        if not waiting or not idle:
            return None
        rows = []
        for p in waiting:
            for car in idle:
                empty, ride = e.direct_job(car, p)
                if e.now + empty + ride <= e.cutoff:
                    # 预选只用已合法等待的 OD；不能访问未来的订单库。
                    rows.append((-(self._uam_ticks(car, p)-(empty+ride)), p.since, p.req.id, car.id, empty, ride))
        if not rows:
            return None
        rows.sort()
        self.audit["direct_candidates_omitted"] += max(0, len(rows)-self.control.direct_cap)
        options, feats = [None], [(0., 0., 0., 0., 0., 0., 1.)]
        for gap, _, pid, cid, empty, ride in rows[:self.control.direct_cap]:
            p = e.passengers[pid]
            x,y = self._xy(p.req.destination)
            feats.append((self._duration(empty), self._duration(ride), self._duration(-gap),
                          self._duration(e.now-p.since), x, y, 1.))
            options.append((pid, cid))
        n = self.control.direct_cap+1
        self.serial += 1
        self.pending = Decision(self.serial, e.now, SERVICE, "direct_or_uam", tuple(options),
                                (*self.global_obs(), *((0.,)*8), *(v for f in feats for v in f),
                                 *((0.,)*(7*(n-len(options))))),
                                (*((True,)*len(options)), *((False,)*(n-len(options)))))
        return self.pending

    def _uam_ticks(self, car, p):
        e = self.e
        # 仅为启发式比较，不预测未揭示需求或未经承诺的后续派单。
        empty, ride = e.car_job(car, p)
        flight = e._air(p.dep, p.arr)
        ready = max(1, sum(a.station == p.dep and a.state == "ready" for a in e.planes.values()))
        ground = e._drive(e.cfg.stations[p.arr].xy, p.req.destination, e.cfg.cav_kmh)
        return empty + ride + flight + ground + len(e.queue[p.dep])*flight/ready

    def submit(self, token, action):
        d = self.pending
        if type(action) is bool or not isinstance(action, Integral):
            raise ValueError("动作必须是整数候选下标")
        if d is not None and d.role == SERVICE:
            if d.token != token or not 0 <= action < len(d.candidates) or not d.mask[action]:
                raise ValueError("过期、重复或掩码外的模式动作")
            pair = d.candidates[action]
            if pair is None:
                self._keep_once = True  # 仅把当前匹配让给 UAM，不推迟这一批业务。
                self.audit["service_keep"] += 1
            else:
                self.e.assign_direct(pair[1], pair[0])
                self.audit["service_direct"] += 1
            self.pending = None
            self.e._drain()
            return
        main_mode = self.mode
        self.mode = self.match_mode(d is not None and d.role == LAST_GROUND)
        try:
            super().submit(token, int(action))
        finally:
            self.mode = main_mode

    def rule_action(self, d):
        if d.role == SERVICE:
            return min(range(len(d.candidates)), key=lambda i: (self._service_cost(d.candidates[i], False), i))
        main_mode = self.mode
        self.mode = self.match_mode(d.role == LAST_GROUND)
        try:
            return super().rule_action(d)
        finally:
            self.mode = main_mode

    def _service_cost(self, pair, fleet_effect):
        if pair is None:
            return 0.
        pid, cid = pair
        e = self.e
        p, car = e.passengers[pid], e.cars[cid]
        empty, ride = e.direct_job(car, p)
        cost = empty + ride - self._uam_ticks(car, p)
        if fleet_effect:
            first_jobs = sum(k.state == "cav_wait" for k in e.passengers.values())-1
            last_jobs = sum(k.state == "last_cav_wait" for k in e.passengers.values())
            same_side = max(1, sum(c.passenger is None for c in e.cars.values())-1)
            other_side = max(1, sum(c.until <= e.now+empty+ride for c in e.last_cars.values()))
            # 对车在各区可用时刻的简单边际估计；不宣称是系统的人时最优解。
            cost += min(1., first_jobs/same_side)*(empty+ride)
            cost -= min(1., last_jobs/other_side)*max(0., ride-empty)
        return cost

    def analytic_cost(self, d, i):
        if i >= len(d.candidates) or not d.mask[i]:
            return float("inf")
        e, cand = self.e, d.candidates[i]
        if d.role == SERVICE:
            return self._service_cost(cand, True)
        if d.role == PASSENGER:
            p = e.passengers[d.focus]
            ready = max(1, sum(a.station == cand and a.state == "ready" for a in e.planes.values()))
            flight = e._air(cand, p.arr)
            return e._drive(p.req.origin,e.cfg.stations[cand].xy,e.cfg.cav_kmh) + flight*(1+len(e.queue[cand])/ready)
        if d.role == AIR:
            return e._air(e.planes[d.focus].station, cand)/max(1,self._remaining[cand])
        last = d.role == LAST_GROUND
        pool, job = (e.last_cars, e.last_car_job) if last else (e.cars, e.car_job)
        cid, pid = (d.focus,cand) if self.match_mode(last) == MODES[0] else (cand,d.focus)
        p = e.passengers[pid]
        empty, ride = job(pool[cid], p)
        return empty + ride - min(2*empty, (e.now-p.since)/4)


class LayeredEnv:
    """下层角色独立装配；固定控制的决策不冒充 PPO 样本。"""

    def __init__(self, cfg, requests, car_count=36, mode=MODES[0], candidate_cap=None,
                 allocation=None, last_car_count=36, last_allocation=None, *, control=LayeredControl(),
                 callbacks=None):
        self.control, self.callbacks = control, dict(callbacks or {})
        valid = ("passenger", "aircraft", "cav", "service")
        if any(k not in valid or getattr(control,k) in ("off", "learned") or not callable(f)
               for k, f in self.callbacks.items()):
            raise ValueError("自定义解析器只能替换启用的固定角色")
        self.lane = LayeredLane(cfg, requests, car_count, mode, candidate_cap, allocation,
                                last_car_count, last_allocation, control)
        self.e, self.global_dim = self.lane.e, self.lane.global_dim
        self.roles = tuple(k for k in valid if getattr(control,k) == "learned")
        self.passenger_role = self.roles.index("passenger") if "passenger" in self.roles else None
        self._ids = {k: i for i, k in enumerate(self.roles)}
        counts = dict(passenger=self.lane.n_actions[PASSENGER], aircraft=self.lane.n_actions[AIR],
                      cav=self.lane.n_actions[GROUND], service=control.direct_cap+1)
        if (control.vehicle_top_k and mode == MODES[1] and
                (not last_car_count or self.lane.match_mode(True) == MODES[1])):
            counts["cav"] = min(counts["cav"],control.vehicle_top_k)
        self.cav_slots = counts["cav"]
        self.n_actions = tuple(counts[k] for k in self.roles)
        self.candidate_layout = {i: (self.global_dim+8+int(k=="cav")*4, counts[k])
                                 for i,k in enumerate(self.roles) if k in ("cav","service")}
        self.obs_dims = tuple(self.global_dim+8+7*counts[k]+int(k=="cav")*4 for k in self.roles)
        self.pending = None

    def reset(self):
        self.pending = None
        self.lane.reset()

    def global_obs(self):
        return self.lane.global_obs()

    def take_reward_pieces(self):
        pieces, self.lane.reward_pieces = tuple(self.lane.reward_pieces), []
        return pieces

    def _map(self, d):
        key = LANE_ROLES[d.role]
        if key == "cav":
            k = self.global_dim+8
            last = d.role == LAST_GROUND
            flags = (float(not last),float(last),float(self.lane.match_mode(last)==MODES[0]),
                     float(self.lane.match_mode(last)==MODES[1]))
            if len(d.candidates) > self.cav_slots:
                raise AssertionError("不能在适配层丢弃尚合法的 CAV 候选")
            d = replace(d,obs=(*d.obs[:k],*flags,*d.obs[k:k+7*self.cav_slots]),mask=d.mask[:self.cav_slots])
        return replace(d, role=self._ids[key])

    def peek_passenger(self):
        if self.passenger_role is None:
            return None
        d = self.lane.peek_passenger()
        return None if d is None else self._map(d)

    def offer(self):
        if self.pending is not None:
            raise RuntimeError("须先提交挂起的学习动作")
        while isinstance(d := self.lane.offer(), Decision):
            key = LANE_ROLES[d.role]
            if key in self._ids:
                self.pending = self._map(d)
                return self.pending
            self.lane.submit(d.token, self._fixed(d))
        return d

    def _fixed(self, d):
        lane, key = self.lane, LANE_ROLES[d.role]
        legal = range(len(d.candidates))
        if key in self.callbacks or getattr(self.control,key) == "analytic":
            costs = tuple(lane.analytic_cost(d,i) for i in legal)
            if any(not isfinite(x) for i,x in enumerate(costs) if d.mask[i]):
                raise ValueError("解析评分含非有限合法费用")
            if key in self.callbacks:
                stage = "last" if d.role == LAST_GROUND else "first" if d.role == GROUND else key
                view = ControlView(d,key,stage,lane.match_mode(d.role == LAST_GROUND),lane.rule_action(d),costs)
                a = self.callbacks[key](view)
                if type(a) is bool or not isinstance(a,Integral) or not 0 <= a < len(costs) or not d.mask[a]:
                    raise ValueError("自定义控制器返回了非法动作")
                return int(a)
            return min((i for i in legal if d.mask[i]), key=lambda i:(costs[i],i))
        return lane.rule_action(d)

    def submit(self, token, action):
        if self.pending is None or self.pending.token != token:
            raise ValueError("无对应的学习决策或令牌已用过")
        self.lane.submit(token, action)
        self.pending = None

    def rule_action(self, d):
        raw = self.lane.pending
        if raw is None or raw.token != d.token:
            raise ValueError("规则评估只能用挂起的真实决策")
        return self.lane.rule_action(raw)


def main(argv=None):
    """纯规则/解析回放入口，不加载策略权重或 PyTorch。"""
    import argparse
    import json
    from pathlib import Path
    import train_eval_corridor_uagmc_happo_mappo as base

    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("--config",type=Path,default=here/"data/E2_air_reference.json")
    p.add_argument("--trace",type=Path,default=here/"data/train_trace.csv")
    p.add_argument("--config-contract",choices=("legacy_e2","frozen"),default="legacy_e2")
    p.add_argument("--modes",choices=MODES,nargs="+",default=MODES)
    p.add_argument("--cav-fleet",type=int,default=36)
    p.add_argument("--last-cav-fleet",type=int,default=36)
    p.add_argument("--cav-initial",action="append",default=[],metavar="STATION=COUNT")
    p.add_argument("--last-cav-initial",action="append",default=[],metavar="STATION=COUNT")
    p.add_argument("--output",type=Path,help="输出 JSON；若文件已存在则拒绝覆盖")
    add_control_args(p,learned=False)
    cli = p.parse_args(argv)

    def parse_allocation(values):
        value = {s:int(n) for s,n in (pair.split("=",1) for pair in values)}
        if len(value) != len(values):
            raise ValueError("同一机场不能重复分配")
        return value or None

    try:
        c = control_from_args(cli)
        alloc,last_alloc = parse_allocation(cli.cav_initial),parse_allocation(cli.last_cav_initial)
        cfg = (load_frozen_config(base.read(cli.config)) if cli.config_contract == "frozen"
               else base.config(cli.config,"E2"))
    except ValueError as exc:
        p.error(str(exc))
    rows,_ = load_requests(cfg,cli.trace)
    result = []
    for mode in dict.fromkeys(cli.modes):
        env = LayeredEnv(cfg,rows,cli.cav_fleet,mode,allocation=alloc,last_car_count=cli.last_cav_fleet,
                         last_allocation=last_alloc,control=c)
        while not env.e.done:
            env.offer()
            env.take_reward_pieces()
        result.append(dict(mode=mode,metrics=env.e.metrics(),dispatch_audit=dict(env.lane.audit)))
    payload = dict(control=vars(c),config_sha=base.digest(cli.config),trace_sha=base.digest(cli.trace),
                   config_contract=cli.config_contract,cav_fleet=cli.cav_fleet,last_cav_fleet=cli.last_cav_fleet,
                   cav_initial=alloc,last_cav_initial=last_alloc,episodes=result)
    if cli.output is not None:
        with cli.output.open("x",encoding="utf-8") as f:
            json.dump(payload,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(payload,ensure_ascii=False,allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
