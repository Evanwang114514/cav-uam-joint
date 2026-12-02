"""在冻结的走廊物理上扩展有限 CAV 接驳；不修改上游飞机引擎。"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "legacy"))
from corridor_dispatch import PriorityCorridor

PASSENGER, GROUND, AIR = range(3)
ROLES = ("passenger", "cav", "aircraft")
MODES = ("vehicle_selects_passenger", "passenger_selects_vehicle")


@dataclass
class Car:
    id: int
    xy: tuple[float, float]
    passenger: str | None = None
    station: str | None = None
    until: int = 0


@dataclass(frozen=True)
class Decision:
    token: int
    tick: int
    role: int
    focus: str | int
    candidates: tuple
    obs: tuple[float, ...]
    mask: tuple[bool, ...]


@dataclass(frozen=True)
class Minute:
    reward: float
    minutes: float
    done: bool
    truncated: bool


class CavPhysics(PriorityCorridor):
    def __init__(self, cfg, car_count, allocation):
        if type(car_count) is not int or car_count < 1:
            raise ValueError("CAV 车队必须是正整数")
        # 原地面/飞机速度均显式冻结；其余空中物理从独立的上游快照继承。
        if cfg.seats != 1 or cfg.air_kmh != 200 or cfg.cav_kmh != 40:
            raise ValueError("本环境要求单座 eVTOL、200 km/h 飞行、40 km/h CAV")
        self.car_count = car_count
        super().__init__(replace(cfg, demand_csv=None), policy_returns=True)
        if allocation is None:
            q, r = divmod(car_count, len(self.dep))
            allocation = {s: q + int(i < r) for i, s in enumerate(self.dep)}
        if set(allocation) - set(self.dep) or sum(allocation.values()) != car_count or any(
                type(n) is not int or n < 0 for n in allocation.values()):
            raise ValueError("CAV 初始分配须为出发站的非负整数，合计等于车队规模")
        self.car_allocation = dict(allocation)

    def reset(self, requests=None):
        self.cars = {}
        for s in self.dep:
            for _ in range(self.car_allocation.get(s, 0)):
                i = len(self.cars)
                self.cars[i] = Car(i, self.cfg.stations[s].xy)
        self.ground = Counter()
        self.ground_ledger = []
        return super().reset(requests)

    def _route(self, p, station):
        # 选站只承诺目的机场，不把未接到的乘客提前放进候机队列。
        if p.state != "route" or station not in self.dep:
            raise ValueError("非法或重复选站")
        p.dep = station
        self._phase(p, "cav_wait")

    def car_job(self, car, p):
        empty = self._drive(car.xy, p.req.origin, self.cfg.cav_kmh)
        ride = self._drive(p.req.origin, self.cfg.stations[p.dep].xy, self.cfg.cav_kmh)
        return empty, ride

    def assign(self, cid, pid):
        car, p = self.cars[cid], self.passengers[pid]
        if car.passenger is not None or p.state != "cav_wait":
            raise ValueError("重复派车或重复接客")
        empty, ride = self.car_job(car, p)
        car.passenger, car.station, car.until = pid, p.dep, self.now + empty + ride
        self._phase(p, "cav_pickup")
        self.ground.update(assignments=1, empty_ticks=empty, loaded_ticks=ride)
        self.ground_ledger.append((self.now, cid, pid, p.dep, empty, ride))
        self._push(self.now + empty, self._pickup, cid, pid, ride)

    def _pickup(self, cid, pid, ride):
        car, p = self.cars[cid], self.passengers[pid]
        if car.passenger != pid or p.state != "cav_pickup":
            raise AssertionError("CAV 接客生命周期不一致")
        self._phase(p, "cav_ride")
        self._push(self.now + ride, self._dropoff, cid, pid)

    def _dropoff(self, cid, pid):
        car, p = self.cars[cid], self.passengers[pid]
        if car.passenger != pid or p.state != "cav_ride":
            raise AssertionError("CAV 送达生命周期不一致")
        car.xy, car.passenger, car.station, car.until = self.cfg.stations[p.dep].xy, None, None, self.now
        self.ground["dropoffs"] += 1
        self._arrive_queue(p)

    def metrics(self):
        out = super().metrics()
        n = out["generated"]
        for state in ("cav_wait", "cav_pickup", "cav_ride"):
            duration = sum(p.phases[state] + (self.now - p.since if state == p.state else 0)
                           for p in self.passengers.values())
            out["phase_min_per_generated"][state] = duration * self.cfg.tick_min / n if n else None
        phases = out["phase_min_per_generated"]
        total = sum(x for x in phases.values() if x is not None)
        if n and abs(total - out["fixed_cutoff_cost_min"]) > 1e-7:
            raise AssertionError("地空分段时间与总人时不一致")
        out["ground_diagnostics"] = dict(self.ground, fleet=len(self.cars))
        out["awt_min"] = (sum(phases[k] for k in ("route", "cav_wait", "cav_pickup", "queue", "pad_wait"))
                          if n and out["all_requests_finished"] else None)
        return out


class JointEnv:
    """一个供四条基线共用的接口：offer → submit；只有物理推进返回 Minute。"""

    def __init__(self, cfg, requests, car_count=36, mode=MODES[0], candidate_cap=None, allocation=None):
        if mode not in MODES:
            raise ValueError("未知 CAV 派单方向")
        self.mode, self.rows = mode, tuple(requests)
        if not self.rows:
            raise ValueError("需求不能为空")
        self.e = CavPhysics(cfg, car_count, allocation)
        self.stride = self.e._ticks(cfg.decision_min)
        if cfg.decision_min != 1 or self.stride < 1:
            raise ValueError("异构基线的默认联调协议使用 1 分钟物理计量边界")
        cap = candidate_cap if candidate_cap is not None else max(len(self.rows), car_count)
        if cap < max(len(self.rows), car_count):
            raise ValueError("候选维度不足，禁止静默截断")
        n = len(self.e.dep)
        self.n_actions = (n, cap, n)
        scale = max(1, max((abs(x) for s in cfg.stations.values() for x in s.xy), default=1))
        self.coord_scale = scale
        self.reset()
        self.global_dim = len(self.global_obs())
        self.obs_dims = tuple(self.global_dim+8+7*k for k in self.n_actions)

    def reset(self):
        self.e.reset(self.rows)
        self.pending = None
        self.serial = 0
        self._stage = "passenger"
        self._start = self.e.now
        self._area = self.e.area_ticks
        self._end = min(self.e.cutoff, self.e.now+self.stride)
        self._air_ids = None
        self._remaining = {}

    def global_obs(self):
        e = self.e
        scale = len(self.rows)
        roles = Counter((p.state, p.dep) for p in e.passengers.values())
        ready = Counter(a.station for a in e.planes.values() if a.state == "ready")
        in_air = Counter(a.target for a in e.planes.values() if a.target is not None)
        ground_target = Counter(c.station for c in e.cars.values() if c.passenger is not None)
        v = [e.now/max(1, e.cutoff), len(e.passengers)/scale, e.finished/scale,
             roles["route", None]/scale, sum(c.passenger is None for c in e.cars.values())/len(e.cars)]
        for s in e.cfg.stations:
            v.extend((len(e.queue.get(s, ())) / scale, roles["cav_wait", s]/scale,
                      roles["cav_pickup", s]/scale, roles["cav_ride", s]/scale,
                      ready[s]/e.cfg.fleet, in_air[s]/e.cfg.fleet, ground_target[s]/len(e.cars),
                      e.turn_active[s]/e.cfg.fleet, e.charge_active[s]/e.cfg.fleet,
                      len(e.chargeq[s])/e.cfg.fleet, e.pa[s]/e.cfg.fleet))
        return tuple(v)

    def _station(self, s):
        return (self.e.dep.index(s)+1)/len(self.e.dep) if s in self.e.dep else 0.

    def _xy(self, xy):
        return tuple(x/self.coord_scale for x in xy)

    def _duration(self, ticks):
        return ticks*self.e.cfg.tick_min/60.

    def _focus_p(self, p):
        return (*self._xy(p.req.origin), *self._xy(p.req.destination), self._duration(self.e.now-p.since),
                self._station(p.dep), 0., 0.)

    def _decision(self, role, ident, options, focus, features, mask=None):
        n = self.n_actions[role]
        if not 0 < len(options) <= n or len(features) != len(options):
            raise AssertionError("候选集合非法或被截断")
        allowed = (True,)*len(options) if mask is None else tuple(mask)
        legal = (*allowed, *((False,)*(n-len(options))))
        if not any(legal):
            raise AssertionError("无合法动作不应发出决策")
        obs = (*self.global_obs(), *focus, *(x for f in features for x in f),
               *((0.,)*(7*(n-len(options)))))
        if len(obs) != self.obs_dims[role]:
            raise AssertionError("三角色观测形状漂移")
        self.serial += 1
        self.pending = Decision(self.serial, self.e.now, role, ident, tuple(options), obs, legal)
        return self.pending

    def _passenger(self):
        e = self.e
        p = min((p for p in e.passengers.values() if p.state == "route"),
                key=lambda p: (p.since, p.req.id), default=None)
        if p is None:
            return None
        features = [(*self._xy(e.cfg.stations[s].xy),
                     self._duration(e._drive(p.req.origin, e.cfg.stations[s].xy, e.cfg.cav_kmh)),
                     len(e.queue[s])/len(self.rows), self._duration(e._air(s, p.arr)), self._station(s), 1.)
                    for s in e.dep]
        return self._decision(PASSENGER, p.req.id, e.dep, self._focus_p(p), features)

    def _ground(self):
        e = self.e
        waiting = sorted((p for p in e.passengers.values() if p.state == "cav_wait"),
                         key=lambda p: (p.since, p.req.id))
        idle = [c for c in e.cars.values() if c.passenger is None]
        if not waiting or not idle:
            return None
        if self.mode == MODES[0]:
            car = idle[0]
            features = []
            for p in waiting:
                empty, ride = e.car_job(car, p)
                features.append((*self._xy(p.req.origin), self._station(p.dep),
                                 self._duration(e.now-p.since), self._duration(empty), self._duration(ride), 1.))
            return self._decision(GROUND, car.id, [p.req.id for p in waiting],
                                  (*self._xy(car.xy), 0., 0., 0., 0., 0., 0.), features)
        p = waiting[0]
        features = []
        for car in idle:
            empty, ride = e.car_job(car, p)
            features.append((*self._xy(car.xy), self._station(p.dep), self._duration(e.now-p.since),
                             self._duration(empty), self._duration(ride), 1.))
        return self._decision(GROUND, p.req.id, [c.id for c in idle], self._focus_p(p), features)

    def _air(self):
        e = self.e
        if self._air_ids is None:
            self._remaining = {s: len(e.queue[s]) for s in e.dep}
            self._air_ids = iter(a.id for a in e._return_planes())
        for ident in self._air_ids:
            a = e.planes[ident]
            legal = tuple(self._remaining[s] > 0 and e._can_return(a, s) for s in e.dep)
            if not any(legal):
                continue
            fs = [(*self._xy(e.cfg.stations[s].xy), self._duration(e._air(a.station, s)),
                   self._remaining[s]/len(self.rows), e._soc_cost(a.station,s), self._station(s), float(ok))
                  for s, ok in zip(e.dep, legal, strict=True)]
            return self._decision(AIR, ident, e.dep,
                                  (*self._xy(e.cfg.stations[a.station].xy), 0., 0., a.soc, 0., 0., 0.), fs, legal)
        return None

    def offer(self):
        if self.pending is not None:
            raise RuntimeError("须先提交当前决策")
        e = self.e
        if self._stage == "finished":
            raise RuntimeError("回合已结束，请先 reset")
        while True:
            if self._stage in ("passenger", "ground", "air"):
                f = {"passenger": self._passenger, "ground": self._ground, "air": self._air}[self._stage]
                nxt = f()
                if nxt is not None:
                    return nxt
                self._stage = {"passenger": "ground", "ground": "air", "air": "advance"}[self._stage]
                continue
            if e.done or e.now >= self._end:
                result = Minute(-(e.area_ticks-self._area)*e.cfg.tick_min, (e.now-self._start)*e.cfg.tick_min,
                                e.done, e.done and e.finished != e.request_count)
                self._start, self._area = e.now, e.area_ticks
                self._end = min(e.cutoff, e.now+self.stride)
                self._stage = "finished" if e.done else "passenger"
                self._air_ids = None
                return result
            # 只有 CAV 可在分钟内部的真实资源释放点重新配对；不新增空中决策时钟。
            if (ground := self._ground()) is not None:
                return ground
            tick = min(self._end, e._events[0][0]) if e._events else self._end
            if tick <= e.now:
                raise AssertionError("物理事件队列没有向前推进")
            e.area_ticks += (tick - e.now)*(len(e.passengers)-e.finished)
            e.now = tick
            e._drain()

    def peek_passenger(self):
        # 只读下一分钟价值锚点；不消耗令牌，也不改变执行顺序。
        if self.pending is not None or self._stage != "passenger":
            raise RuntimeError("乘客预读仅允许位于无挂起动作的分钟边界")
        serial = self.serial
        try:
            return self._passenger()
        finally:
            self.serial, self.pending = serial, None

    def submit(self, token, action):
        a = self.pending
        if a is None or a.token != token or not 0 <= action < len(a.mask) or not a.mask[action]:
            raise ValueError("过期、重复或掩码外动作")
        e = self.e
        before = e.now
        cand = a.candidates[action]
        self.pending = None
        if a.role == PASSENGER:
            e._route(e.passengers[a.focus], cand)
        elif a.role == GROUND:
            if self.mode == MODES[0]:
                e.assign(a.focus, cand)
            else:
                e.assign(cand, a.focus)
            e._drain()
        else:
            result = e._dispatch(e.planes[a.focus], cand)
            if result == "reserved":
                self._remaining[cand] -= 1
            elif result != "charging":
                raise AssertionError("调机动作通过掩码后却无法执行")
            e._drain()
        if before != e.now:
            raise AssertionError("提交微动作不能推进物理时钟")

    def rule_action(self, d):
        e = self.e
        legal = [j for j, ok in enumerate(d.mask) if ok]
        if d.role == GROUND:
            pairs = ((e.cars[d.focus], e.passengers[d.candidates[j]]) if self.mode == MODES[0]
                     else (e.cars[d.candidates[j]], e.passengers[d.focus]) for j in legal)
            return min(((sum(e.car_job(c,p)), j) for j,(c,p) in zip(legal,pairs,strict=True)))[1]
        if d.role == AIR:
            return max(legal, key=lambda j: e._lq_key(d.candidates[j], self._remaining))
        p = e.passengers[d.focus]
        return min(legal, key=lambda j: (e._drive(p.req.origin, e.cfg.stations[d.candidates[j]].xy,
                                                 e.cfg.cav_kmh) + e._air(d.candidates[j],p.arr),j))
