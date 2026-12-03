"""CAV–UAM 三角色基线；一个入口负责 UAGMC、HAPPO、MAPPO、ACAC 的训练与评估。"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
from dataclasses import asdict, replace
import math
from pathlib import Path
import shutil
from statistics import mean
import time
import traceback

from cav_uam_env import PASSENGER, MODES, Decision, JointEnv
from layered_cav_uam import (LayeredControl, LayeredEnv, add_control_args, control_from_args,
                             load_frozen_config, load_requests)
from candidate_policy import models as candidate_models
import train_corridor_acac_mappo_e2 as old_acac
import train_eval_corridor_uagmc_happo_mappo as base
from corridor_env import validate_requests

ROOT = Path(__file__).resolve().parent
LEGACY_METHODS = ("UAGMC", "HAPPO", "MAPPO", "ACAC")
CORE_METHODS = ("HAPPO", "MAPPO", "ACAC", "ACAC_EVENT")
METHODS = (*LEGACY_METHODS, "ACAC_EVENT")
RATES = (1., 1.1, 1.2, 1.3, 1.4)
SEEDS = (2101, 2102, 2103, 2104)
FRAMES = 8
MARKS = (204800, 501760, 1003520, 1597440, 1699840, 1802240, 1904640)


class Learner:
    def __init__(self, method, env, args, device, np, torch, gym):
        self.method, self.args, self.device = method, args, device
        self.np, self.torch, self.env = np, torch, env
        self.n_roles = len(env.roles)
        self.roles = env.roles
        self.passenger_role = getattr(env, "passenger_role", PASSENGER)
        self.harl = method in ("HAPPO", "MAPPO")
        self.acac = method in ("ACAC", "ACAC_EVENT")
        self.event = method == "ACAC_EVENT"
        self.vn = None
        nn = torch.nn
        obs = lambda dim: gym.spaces.Box(-float("inf"), float("inf"), (dim,), dtype=np.float32)
        acts = [gym.spaces.Discrete(k) for k in env.n_actions]
        candidates = {i: candidate_models(torch, *spec, service=self.roles[i]=="service",
                                          road_prior=env.control.cav_prior)
                      for i,spec in getattr(env, "candidate_layout", {}).items()}
        self.flat = lambda x: np.asarray(x, dtype=np.float32)
        if self.harl or self.acac:
            from harl.algorithms.critics.v_critic import VCritic
            from harl.common.valuenorm import ValueNorm

            self.vc = VCritic(args, obs(env.global_dim), device=device)
            self.vn = ValueNorm(1, device=device)
        if self.harl:
            from harl.algorithms.actors.happo import HAPPO
            from harl.algorithms.actors.mappo import MAPPO

            cls = HAPPO if method == "HAPPO" else MAPPO
            self.actors = []
            for i,(d,a) in enumerate(zip(env.obs_dims,acts,strict=True)):
                spec = candidates.get(i)
                # 复用 HARL 的损失与优化器协议；CAV/上层只替换动作概率头。
                actor = cls(args,obs(spec[0] if spec else d),gym.spaces.Discrete(2) if spec else a,device=device)
                if spec:
                    actor.actor = spec[3](device).to(device)
                    actor.obs_space,actor.act_space = obs(d),a
                    actor.actor_optimizer = torch.optim.Adam(actor.actor.parameters(),lr=args["lr"],
                                                              eps=args["opti_eps"],weight_decay=args["weight_decay"])
                self.actors.append(actor)
            self.nets = [*[a.actor for a in self.actors], self.vc.critic]
            self.opts = [*[a.actor_optimizer for a in self.actors], self.vc.critic_optimizer]
        elif self.acac:
            Actor, Critic, self.width = old_acac.model_types(torch)
            actor_dims = [candidates[i][0] if i in candidates else d for i,d in enumerate(env.obs_dims)]
            self.actors = [Actor(d, True) for d in actor_dims]
            # 继承角色历史、时间编码和注意力；每个启用的角色独占一个 Critic token。
            for i,(actor,n) in enumerate(zip(self.actors,env.n_actions,strict=True)):
                if i in candidates:
                    _,History,Scorer,_ = candidates[i]
                    actor.history = History(actor.history)
                    actor.head = Scorer(self.width)
                    actor.is_candidate = True
                elif n != 3:
                    actor.head[-1] = nn.Linear(64, n)
                    nn.init.xavier_uniform_(actor.head[-1].weight)
                    nn.init.zeros_(actor.head[-1].bias)
            self.critic = Critic(actor_dims[0], True, True)
            self.critic.history = nn.ModuleList(candidates[i][1](Actor(d,True).history) if i in candidates
                                                else Actor(d,True).history for i,d in enumerate(actor_dims))
            self.critic.position = nn.Parameter(torch.empty(self.n_roles, self.width))
            nn.init.normal_(self.critic.position, std=.02)
            self.critic.value = nn.Linear(self.n_roles*self.width, 1)
            nn.init.xavier_uniform_(self.critic.value.weight)
            nn.init.zeros_(self.critic.value.bias)
            self.nets = [*self.actors, self.critic]
            for net in self.nets:
                net.to(device)
            self.opts = [torch.optim.Adam(x.parameters(), lr=args["lr" if i < self.n_roles else "critic_lr"],
                                          eps=args["opti_eps"], weight_decay=args["weight_decay"])
                         for i, x in enumerate(self.nets)]
        else:
            # UAGMC 保持单策略选站；地面两段和飞机由确定性规则控制。
            frame_space = gym.spaces.Box(-float("inf"), float("inf"), (FRAMES, env.obs_dims[0]), dtype=np.float32)
            self.extract = base.lstm_extractor()(frame_space)
            def head(n):
                return nn.Sequential(nn.Linear(128, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, n))
            self.pi, self.value = head(env.n_actions[0]), head(1)
            self.nets = [self.extract, self.pi, self.value]
            for net in self.nets:
                net.to(device)
            self.opts = [torch.optim.Adam((p for x in self.nets for p in x.parameters()), lr=5e-4, eps=1e-5)]

    def t(self, x, dtype=None):
        return self.torch.as_tensor(x, dtype=dtype, device=self.device)

    def hinit(self):
        if self.acac:
            return tuple(self.torch.zeros((self.n_roles, 64), device=self.device) for _ in range(2))
        np = self.np
        return np.zeros((FRAMES-1, self.env.obs_dims[0]), np.float32)

    def pad(self, n):
        a = self.args
        return (self.np.zeros((n, a["recurrent_n"], a["hidden_sizes"][-1]), self.np.float32),
                self.np.ones((n, 1), self.np.float32))

    def cvalue(self, h):
        m = self.critic
        x = h + m.position
        n = m.ln1(x)
        x = x + m.attn(n, n, n, need_weights=False)[0]
        return m.value(m.lnf(x + m.ff(m.ln2(x))).flatten(-2))

    @staticmethod
    def actor_logits(actor, h, x):
        return actor.head(x,h)[0] if getattr(actor,"is_candidate",False) else actor.head(h)

    def decision(self, env, d, hist, record):
        x, role = self.flat(d.obs), d.role
        mask = self.np.asarray(d.mask, dtype=bool)
        if self.method == "UAGMC" and role != PASSENGER:
            action = env.rule_action(d)
            if record is not None:
                record.append(dict(role=role, mask=mask, a=action, tick=d.tick))
            return action
        if self.acac:
            ah, ch = hist
            clock = self.t([1 + d.tick*env.e.cfg.tick_min]).float()
            xx, yes = self.t(x[None]), self.t([True])
            a, c = self.actors[role], self.critic.history[role]
            ah[role] = a.history.one(xx, clock, yes, ah[role:role+1])[0]
            ch[role] = c.one(xx, clock, yes, ch[role:role+1])[0]
            st = self.actor_logits(a,ah[role:role+1],xx)
        elif self.harl:
            zero, one = self.pad(1)
            ac, lp, _ = self.actors[role].get_actions(x[None], zero, one, mask[None].astype("float32"))
            action, old = int(ac.item()), float(lp.item())
        else:
            x = self.np.concatenate((hist, x[None]))
            st = self.pi(self.extract(self.t(x[None])))
        if not self.harl:
            pi = self.torch.distributions.Categorical(logits=st.masked_fill(~self.t(mask[None]), -self.torch.inf))
            ac = pi.sample()
            action, old = int(ac.item()), float(pi.log_prob(ac).item())
        if not mask[action] or not self.np.isfinite(old):
            raise AssertionError("策略产生掩码外动作或非有限概率")
        if record is not None:
            row = dict(role=role,x=x,tick=d.tick,mask=mask,a=action,lp=old)
            if self.event:
                v = self.cvalue(hist[1][None])
                row.update(value_raw=float(self.vn.denormalize(v).item()),value_old=float(v.item()))
            record.append(row)
        return action

    def minute(self, env, hist, recording=True):
        np = self.np
        early = env.e.now
        global_obs = self.flat(env.global_obs())
        ah, ch = (z.detach().cpu().numpy().copy() for z in hist) if self.acac and recording else (None, None)
        event = env.offer()
        first_p = isinstance(event, Decision) and event.role == self.passenger_role and event.tick == early
        frame = None
        if not self.acac and not self.harl:
            xx = (self.flat(event.obs) if first_p else
                  np.pad(global_obs, (0, env.obs_dims[0]-len(global_obs))))
            frame = np.concatenate((hist, xx[None]))
        atom = []
        if first_p:
            action = self.decision(env, event, hist, atom if recording else None)
        if recording:
            if self.acac:
                val = self.cvalue(hist[1][None])
            elif self.harl:
                val, _ = self.vc.get_values(global_obs[None], *self.pad(1))
            else:
                val = self.value(self.extract(self.t(frame[None])))
            raw = float((self.vn.denormalize(val) if self.vn is not None else val).item())
            old = float(val.item())
        else:
            raw = old = None
        if first_p:
            env.submit(event.token, action)
            event = env.offer()
        while isinstance(event, Decision):
            action = self.decision(env, event, hist, atom if recording else None)
            env.submit(event.token, action)
            event = env.offer()
        nxt = hist if frame is None else frame[1:]
        pieces = env.take_reward_pieces() if hasattr(env,"take_reward_pieces") else ()
        return dict(mark=event,global_obs=global_obs,value_raw=raw,value_old=old,frame=frame,
                    early=early,end_tick=env.e.now,reward_pieces=pieces,first_p=first_p,events=atom,ah=ah,ch=ch), nxt

    def tail_value(self, env, hist):
        # 不执行动作、也不改变正式历史。需要 bootstrap 时只读已经揭示的当前状态。
        e = env.e
        d = env.peek_passenger()
        if self.acac:
            h = hist[1].clone()
            if d is not None:
                clock = self.t([1+d.tick*e.cfg.tick_min]).float()
                i = d.role
                h[i] = self.critic.history[i].one(self.t([d.obs]).float(),clock,self.t([True]),h[i:i+1])[0]
            y = self.cvalue(h[None])
        elif self.harl:
            y, _ = self.vc.get_values(self.flat([env.global_obs()]), *self.pad(1))
        else:
            x = self.flat(d.obs) if d is not None else self.np.pad(
                self.flat(env.global_obs()), (0, env.obs_dims[0]-env.global_dim))
            y = self.value(self.extract(self.t(self.np.concatenate((hist, x[None]))[None])))
        return float((self.vn.denormalize(y) if self.vn is not None else y).item())

    def batch_ids(self, n, epochs, chunks=None, size=None):
        np = self.np
        for _ in range(epochs):
            perm = np.random.permutation(n)
            if chunks:
                groups = np.array_split(perm, chunks)
            else:
                groups = (perm[j:j+size] for j in range(0, n, size))
            yield from (g for g in groups if len(g))

    def train_harl(self, minutes):
        # 直接调用 HARL 的 MAPPO/HAPPO update，HAPPO 仍逐角色传递重要性因子。
        np, t, args = self.np, self.torch, self.args
        factor = np.zeros(len(minutes), np.float64)
        report = {}
        for role in (np.random.permutation(self.n_roles) if self.method == "HAPPO" else range(self.n_roles)):
            actor = self.actors[role]
            records = [(i, a) for i, m in enumerate(minutes) for a in m["events"]
                       if a["role"] == role and a["mask"].sum() > 1]
            if not records:
                continue
            inds, actions = zip(*records)
            ix = np.asarray(inds)
            x, mask, ac, lp = (np.stack([a[k] for a in actions]) for k in ("x", "mask", "a", "lp"))
            ac, lp = ac[:, None], lp.astype(np.float32)[:, None]
            mask = mask.astype(np.float32)
            adv = np.asarray([minutes[i]["adv"] for i in ix], dtype=np.float32)
            adv = ((adv-adv.mean())/(adv.std()+1e-5))[:, None]
            # 同一物理分钟内，先更新角色所有实际动作的比率相乘；无机会角色因子为 1。
            imp = np.exp(factor[ix]).astype(np.float32)[:, None]
            if not np.isfinite(imp).all():
                raise FloatingPointError("HAPPO 按分钟的累计重要性权重超出数值范围")
            loss = []
            for b in self.batch_ids(len(ix), args["ppo_epoch"], chunks=args["actor_num_mini_batch"]):
                z, o = self.pad(len(b))
                sample = x[b], z, ac[b], o, o, lp[b], adv[b], mask[b]
                if self.method == "HAPPO":
                    sample = (*sample, imp[b])
                loss.append(float(actor.update(sample)[0].detach()))
            report[f"{self.roles[role]}_loss"] = mean(loss)
            if self.method == "HAPPO":
                with t.no_grad():
                    for b in np.array_split(np.arange(len(ix)), max(1, (len(ix)+1023)//1024)):
                        z, o = self.pad(len(b))
                        lp_new, _, _ = actor.evaluate_actions(x[b], z, ac[b], o, mask[b], o)
                        np.add.at(factor, ix[b], (lp_new.cpu().numpy()-lp[b]).ravel())
        x = np.stack([m["global_obs"] for m in minutes])
        y, old = (np.asarray([m[k] for m in minutes], np.float32)[:, None] for k in ("ret", "value_old"))
        loss = []
        for b in self.batch_ids(len(minutes), args["critic_epoch"], chunks=args["critic_num_mini_batch"]):
            z, o = self.pad(len(b))
            v, _ = self.vc.get_values(x[b], z, o)
            l = self.vc.cal_value_loss(v, self.t(old[b]), self.t(y[b]), self.vn)
            old_acac.optimize(t, self.opts[-1], self.vc.critic, args["value_loss_coef"]*l, args)
            loss.append(float(l.detach()))
        return dict(report, value_loss=mean(loss))

    def seq(self, blocks, role, net, state):
        # 保留包括唯一合法动作在内的真实历史；只在策略目标中去掉强制动作。
        np = self.np
        rs = [[v for m in b for v in m["events"] if v["role"] == role] for b in blocks]
        h = self.t(np.stack([b[0][state][role] for b in blocks]))
        lengths = np.asarray([len(r) for r in rs])
        n = int(lengths.max())
        if not n:
            return h[:,None], rs
        mask = np.arange(n)[None] < lengths[:,None]
        ii, jj = np.nonzero(mask)
        x = np.zeros((len(rs), n, self.env.obs_dims[role]), np.float32)
        clock = np.zeros((len(rs), n), np.float32)
        x[ii, jj] = np.stack([rs[i][j]["x"] for i,j in zip(ii,jj,strict=True)])
        clock[ii, jj] = [1+rs[i][j]["tick"]*self.env.e.cfg.tick_min for i,j in zip(ii,jj,strict=True)]
        s = net.sequence(self.t(x), self.t(clock), self.t(mask), h,
                         self.t(np.column_stack((ii,jj))), self.torch.as_tensor(lengths.clip(1)))
        return self.torch.cat((h[:,None], s), dim=1), rs

    def train_acac(self, blocks, audit):
        t, np, args = self.torch, self.np, self.args
        report = {}
        for role, actor in enumerate(self.actors):
            goals = [a["goal"] for b in blocks for m in b for a in m["events"]
                     if a["role"] == role and a["mask"].sum() > 1]
            if not goals:
                continue
            mu, sd = np.mean(goals), np.std(goals)+1e-5

            def terms(ids):
                group = [blocks[i] for i in ids]
                x, rs = self.seq(group, role, actor.history, "ah")
                labels = [(i, j, a) for i, row in enumerate(rs) for j, a in enumerate(row,1)
                          if a["mask"].sum() > 1]
                if not labels:
                    return None
                ii, jj, examples = zip(*labels)
                mask = self.t(np.stack([a["mask"] for a in examples]))
                obs = self.t(np.stack([a["x"] for a in examples]))
                logits = self.actor_logits(actor,x[list(ii),list(jj)],obs)
                dist = t.distributions.Categorical(logits=logits.masked_fill(~mask,-t.inf))
                lp = dist.log_prob(self.t([a["a"] for a in examples]))
                old = self.t([a["lp"] for a in examples])
                g = self.t([(a["goal"]-mu)/sd for a in examples]).float()
                return lp-old, dist.entropy(), g

            if audit:
                err = 0.
                with t.no_grad():
                    for ids in np.array_split(np.arange(len(blocks)), args["actor_num_mini_batch"]):
                        if len(ids) and (out := terms(ids)) is not None:
                            err = max(err, float(out[0].abs().max()))
                report[f"{self.roles[role]}_logp_reconstruction"] = err
                if not np.isfinite(err) or err > 3e-4:
                    raise RuntimeError(f"ACAC 在线/重建概率不一致：{role} {err:g}")
            loss = []
            for ids in self.batch_ids(len(blocks), args["ppo_epoch"], chunks=args["actor_num_mini_batch"]):
                out = terms(ids)
                if out is None:
                    continue
                lp, ent, g = out
                q, c = lp.exp(), args["clip_param"]
                l = -t.minimum(q*g, q.clamp(1-c, 1+c)*g).mean()
                old_acac.optimize(t, self.opts[role], actor, l-args["entropy_coef"]*ent.mean(), args)
                loss.append(float(l.detach()))
            report[f"{self.roles[role]}_loss"] = mean(loss)
        losses = []
        for ids in self.batch_ids(len(blocks), args["critic_epoch"], chunks=args["critic_num_mini_batch"]):
            group = [blocks[i] for i in ids]
            enc = [self.seq(group, r, self.critic.history[r], "ch")[0] for r in range(self.n_roles)]
            tokens, rows = [], []
            for i, block in enumerate(group):
                seen = [0]*self.n_roles
                for m in block:
                    if self.event:
                        for a in m["events"]:
                            seen[a["role"]] += 1
                            tokens.append(t.stack([enc[r][i,seen[r]] for r in range(self.n_roles)]))
                            rows.append(a)
                        continue
                    if m["events"]:
                        tokens.append(t.stack([enc[r][i, seen[r]+int(r == self.passenger_role and m["first_p"])]
                                               for r in range(self.n_roles)]))
                        rows.append(m)
                    for a in m["events"]:
                        seen[a["role"]] += 1
            if not tokens:
                continue
            v = self.cvalue(t.stack(tokens))
            y, z = (self.t([[m[k]] for m in rows]).float() for k in ("ret","value_old"))
            l = self.vc.cal_value_loss(v, z, y, self.vn)
            old_acac.optimize(t, self.opts[self.n_roles], self.critic, args["value_loss_coef"]*l, args)
            losses.append(float(l.detach()))
        return dict(report, value_loss=mean(losses) if losses else None)

    def train_uagmc(self, minutes):
        # 单策略移植为物理分钟回报，保留原 LSTM、PPO clip/entropy/value/学习率参数。
        t, np = self.torch, self.np
        pairs = [(m, a) for m in minutes for a in m["events"] if a["role"] == PASSENGER]
        if not pairs:
            return {}
        g_all = np.asarray([m["adv"] for m, _ in pairs], np.float32)
        g_all = (g_all-g_all.mean())/(g_all.std()+1e-5)
        losses = []
        for b in self.batch_ids(len(pairs), 10, size=512):
            x = self.t(np.stack([pairs[i][1]["x"] for i in b]))
            a, lp0 = (self.t([pairs[i][1][k] for i in b]) for k in ("a", "lp"))
            inds = np.random.randint(len(minutes), size=len(b))
            vv = self.t(np.stack([minutes[i]["frame"] for i in inds]))
            y = self.t([minutes[i]["ret"] for i in inds])
            pi = t.distributions.Categorical(logits=self.pi(self.extract(x)))
            ratio, g = (pi.log_prob(a)-lp0).exp(), self.t(g_all[b])
            p_loss = -t.minimum(g*ratio, g*ratio.clamp(.75,1.25)).mean()
            vl = (self.value(self.extract(vv)).flatten()-y).square().mean()
            l = p_loss - .01*pi.entropy().mean() + .5*vl
            self.opts[0].zero_grad()
            l.backward()
            t.nn.utils.clip_grad_norm_([p for net in self.nets for p in net.parameters()], .5)
            self.opts[0].step()
            losses.append(float(l.detach()))
        return dict(loss=mean(losses))


def credit(learner, records, tail):
    """ACAC 在有事件的物理分钟递推 Macro-GAE；其他方法按全部物理分钟递推。"""
    args = learner.args
    gamma, lam = args["gamma"], args["gae_lambda"]
    for rows, tail_v in zip(records, tail, strict=True):
        # 截断视为模拟计量截止，不把最后一刻之外的未完成乘客伪装成真实送达。
        stop, starts = 0, [i for i,m in enumerate(rows) if m["mark"].done]
        if not starts or starts[-1] != len(rows)-1:
            starts.append(len(rows)-1)
        for end in starts:
            seq = rows[stop:end+1]
            stop = end+1
            if learner.event:
                event_credit(seq,0. if seq[-1]["mark"].done else tail_v,
                             learner.env.e.cfg.tick_min,gamma,lam)
                continue
            use = [i for i,m in enumerate(seq) if m["events"] or not learner.acac]
            future, carry = len(seq), 0.
            for i in reversed(use):
                m = seq[i]
                boot = (seq[future]["value_raw"] if future < len(seq) else
                        0. if seq[-1]["mark"].done else tail_v)
                reward, disc = 0., 1.
                for u in seq[i:future]:
                    reward += disc*u["mark"].reward
                    disc *= gamma**u["mark"].minutes
                carry = reward+disc*boot-m["value_raw"]+lam*disc*carry
                m["adv"], m["ret"] = carry, carry+m["value_raw"]
                for a in m["events"]:
                    a["goal"] = carry
                future = i


def event_credit(minutes, tail_v, tick_min, gamma, lam):
    """按真实动作间隔迁移事件信用；同刻动作不重复扣人时。"""
    events = [a for m in minutes for a in m["events"]]
    if not events:
        return
    pieces = [p for m in minutes for p in m["reward_pieces"]]
    starts = [p[0] for p in pieces]
    logg = math.log(gamma)*tick_min
    next_t, next_value, carry = minutes[-1]["end_tick"], tail_v, 0.
    for a in reversed(events):
        t = a["tick"]
        i,j = bisect_left(starts,t),bisect_left(starts,next_t)
        reward = 0.
        for start,end,unfinished in pieces[i:j]:
            duration = end-start
            weight = duration if logg == 0 else math.expm1(logg*duration)/math.expm1(logg)
            reward -= unfinished*tick_min*weight*math.exp(logg*(start-t))
        discount = math.exp(logg*(next_t-t))
        carry = reward+discount*next_value-a["value_raw"]+discount*lam*carry
        a["goal"],a["ret"] = carry,a["value_raw"]+carry
        next_t,next_value = t,a["value_raw"]


def segments(lanes, length):
    for lane in lanes:
        start = 0
        for i,m in enumerate(lane):
            if m["mark"].done or i-start+1 == length:
                yield lane[start:i+1]
                start = i+1
        if start < len(lane):
            yield lane[start:]


def make_env(cli, cfg, trace, mode):
    params = (cfg,trace,cli.cav_fleet,mode,cli.cap,cli.cav_allocation,cli.last_cav_fleet,cli.last_cav_allocation)
    if not cli.layered:
        return JointEnv(*params)
    return LayeredEnv(*params,control=cli.layered_control)


def evaluate(learner, cfg, bank, mode, final, cli):
    torch, np = learner.torch, learner.np
    saved = base.rng_snapshot(np, torch)
    results = []
    try:
        with torch.no_grad():
            for title, rows in bank:
                for rate in RATES if final else (1.,):
                    start = rows[0].time_min
                    trace = validate_requests([replace(r, time_min=start+(r.time_min-start)/rate) for r in rows])
                    for seed in ((123,124,125) if final else (123,124)):
                        base.set_seed(seed, np, torch)
                        e = make_env(cli,cfg,trace,mode)
                        h = learner.hinit()
                        while not e.e.done:
                            _, h = learner.minute(e,h,False)
                        row = dict(trace=title,rate=rate,seed=seed,**e.e.metrics())
                        if cli.layered:
                            row["dispatch_audit"] = dict(e.lane.audit)
                        results.append(row)
    finally:
        base.rng_restore(saved, learner.device, np, torch)
    return results


def cell_run(cli, job, folder, cfg, rows, bank, args, gym, np, torch):
    device = torch.device(cli.device)
    base.set_seed(job["seed"],np,torch)
    mode = job["mode"]
    envs = [make_env(cli,cfg,rows,mode) for _ in range(cli.lanes)]
    learner = Learner(job["method"], envs[0], args, device, np, torch, gym)
    h = [learner.hinit() for _ in envs]
    p = folder/"RESUME.json"
    step = 0
    if p.is_file():
        meta = base.read(p)
        model = folder/meta["model"]
        if model.parent != folder or base.digest(model) != meta["sha256"]:
            raise ValueError("恢复模型校验失败")
        st = torch.load(model, map_location="cpu", weights_only=False)
        if (st["job"] != job or st["steps"] != meta["steps"] or not 0 <= st["steps"] <= job["steps"]
                or st["steps"] % (cli.lanes*cli.horizon)):
            raise ValueError("恢复模型合同或物理步数不匹配")
        step = st["steps"]
        for n,w in zip(learner.nets,st["nets"],strict=True):
            n.load_state_dict(w)
        for o,w in zip(learner.opts,st["opts"],strict=True):
            o.load_state_dict(w)
        if learner.vn is not None:
            for k,v in st["vn"].items():
                getattr(learner.vn,k).copy_(v)
        base.rng_restore(st["rng"],device,np,torch)
    start, begun = step, time.monotonic()
    total = job["steps"]
    marks = {m for m in MARKS if m % (cli.lanes*cli.horizon) == 0 and m < total}
    marks.add(total)

    def mark_eval(n):
        dest = folder/"eval"/f"{n:09d}.json"
        if dest.is_file():
            data = base.read(dest)
            if data["job"] != job or data["steps"] != n:
                raise ValueError("评估缓存与训练格不符")
            return data["episodes"]
        result = evaluate(learner,cfg,bank,mode,n == total,cli)
        base.save(dest,dict(job=job,steps=n,episodes=result))
        return result

    if step in marks:
        mark_eval(step)
    while step < total:
        if (cli.output/"STOP_REQUESTED").exists() or shutil.disk_usage(cli.output).free < 5*2**30:
            raise InterruptedError("收到暂停标记或剩余磁盘低于 5 GiB；保持完整 rollout 恢复点")
        target = [args["lr"]]*learner.n_roles+[args["critic_lr"]] if learner.harl or learner.acac else [5e-4]
        for o, lr in zip(learner.opts,target,strict=True):
            o.param_groups[0]["lr"] = lr*(1-step/total)
        data = [[] for _ in envs]
        counters = Counter()
        with torch.no_grad():
            for _ in range(cli.horizon):
                for i,e in enumerate(envs):
                    m,h[i] = learner.minute(e,h[i])
                    data[i].append(m)
                    for a in m["events"]:
                        counters[learner.roles[a["role"]]] += 1
                        counters[learner.roles[a["role"]]+"_choice"] += int(a["mask"].sum() > 1)
                    if m["mark"].done:
                        if cli.layered:
                            counters.update(e.lane.audit)
                        counters["episodes"] += 1
                        counters["complete"] += int(not m["mark"].truncated)
                        e.reset()
                        h[i] = learner.hinit()
            tail = [0. if d[-1]["mark"].done else learner.tail_value(e,z)
                    for e,z,d in zip(envs,h,data,strict=True)]
        credit(learner,data,tail)
        flat = [m for lane in data for m in lane]
        if learner.harl:
            loss = learner.train_harl(flat)
        elif learner.acac:
            loss = learner.train_acac(list(segments(data,args["data_chunk_length"])), audit=step==start)
        else:
            loss = learner.train_uagmc(flat)
        step += cli.lanes*cli.horizon
        current = base.read(p)["model"] if p.is_file() else ""
        filename = f"step_{step:09d}.pt" if step in marks else (
            "rolling_b.pt" if current == "rolling_a.pt" else "rolling_a.pt")
        tmp = folder/(filename+".pending")
        torch.save(dict(job=job, steps=step, nets=[x.state_dict() for x in learner.nets],
                        opts=[x.state_dict() for x in learner.opts],
                        vn={k:getattr(learner.vn,k).detach().cpu() for k in old_acac.VALUE_KEYS}
                        if learner.vn is not None else {},rng=base.rng_snapshot(np,torch)),tmp)
        tmp.replace(folder/filename)
        meta = dict(steps=step, model=filename, sha256=base.digest(folder/filename))
        base.save(p,meta)
        if step in marks:
            base.save(folder/"checkpoints"/f"{step:09d}.json",meta)
        row = dict(real_steps=step, real_fps=(step-start)/max(1.,time.monotonic()-begun), atoms=dict(counters),
                   loss=loss)
        base.save(folder/"LIVE.json",row)
        base.save(folder/"updates"/f"{step:09d}.json",row)
        print(f"{folder.name}：{step:,} / {total:,} 物理分钟步",flush=True)
        if step in marks:
            mark_eval(step)
    result = base.read(folder/"eval"/f"{total:09d}.json")["episodes"]
    summary = []
    for rate in RATES:
        x = [r for r in result if r["rate"] == rate]
        full = all(r["all_requests_finished"] for r in x)
        summary.append(dict(rate=rate, n=len(x), completion=mean(r["completion"] for r in x),
                            att=mean(r["mean_att_min"] for r in x) if full else None,
                            awt=mean(r["awt_min"] for r in x) if full else None))
    return dict(job=job, real_steps=step, rates=summary, evaluated_through_final=True,
                evaluation_sha=base.digest(folder/"eval"/f"{total:09d}.json"))


def summarize(done, failures):
    grouped = {}
    for x in done.values():
        j = x["job"]
        grouped.setdefault(j["mode"], {}).setdefault(j["method"], {})[j["seed"]] = x["rates"]
    grid = {}
    for mode, methods in grouped.items():
        grid[mode] = {}
        for method, seeds in methods.items():
            grid[mode][method] = []
            for i, rate in enumerate(RATES):
                z = [r[i] for r in seeds.values()]
                grid[mode][method].append(dict(rate=rate, seeds=len(z), completion=mean(r["completion"] for r in z),
                    att=mean(r["att"] for r in z) if all(r["att"] is not None for r in z) else None,
                    awt=mean(r["awt"] for r in z) if all(r["awt"] is not None for r in z) else None))
    return dict(completed=done, by_mode_method=grid, failures=failures)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT/"data/E2_air_reference.json")
    p.add_argument("--trace", type=Path, default=ROOT/"data/train_trace.csv")
    p.add_argument("--harl-dir", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--methods", choices=METHODS, nargs="+")
    p.add_argument("--layered", action="store_true", help="启用可切换的分层调度接口")
    p.add_argument("--config-contract", choices=("legacy_e2", "frozen"), default="legacy_e2",
                   help="frozen 直接读取指定方向的已冻结物理，不覆盖充电或其他开关")
    add_control_args(p)
    p.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--cav-fleet", type=int, default=36)
    p.add_argument("--cav-initial", action="append", default=[], metavar="STATION=COUNT")
    p.add_argument("--last-cav-fleet", type=int, default=36, help="末程车数；0 保留旧固定时长接驳")
    p.add_argument("--last-cav-initial", action="append", default=[], metavar="STATION=COUNT")
    p.add_argument("--steps", type=int, default=1_996_800)
    p.add_argument("--lanes", type=int, default=5)
    p.add_argument("--horizon", type=int, default=2048)
    p.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    p.add_argument("--allow-trusted-checkpoints", action="store_true")
    cli = p.parse_args(argv)
    cli.methods = cli.methods or (CORE_METHODS if cli.layered else LEGACY_METHODS)
    try:
        cli.layered_control = control_from_args(cli)
    except ValueError as exc:
        p.error(str(exc))
    if not cli.layered and ("ACAC_EVENT" in cli.methods or cli.config_contract == "frozen" or
                            cli.layered_control != LayeredControl()):
        p.error("这些环境或控制开关需要加 --layered")
    if cli.layered:
        c = cli.layered_control
        if not any(getattr(c,k)=="learned" for k in ("passenger","aircraft","cav","service")):
            p.error("没有学习角色；纯规则/解析评估使用 layered_cav_uam.py")
        if "UAGMC" in cli.methods and (c.passenger != "learned" or
                                       any(getattr(c,k)=="learned" for k in ("aircraft","cav","service"))):
            p.error("UAGMC 仍只训练乘客选站；其他角色请指定规则或解析")
        if c.service != "off" and cli.last_cav_fleet <= 0:
            p.error("直达跨区模式要求配置正数的末程车队")
    if min(cli.steps,cli.lanes,cli.horizon,cli.cav_fleet)<=0 or cli.steps%(cli.lanes*cli.horizon):
        p.error("步数、通道、长度、车队必须为正，预算须整除完整 rollout")
    if cli.last_cav_fleet < 0:
        p.error("末程车数不能为负")
    if any(m != "UAGMC" for m in cli.methods) and cli.harl_dir is None:
        p.error("HAPPO/MAPPO/ACAC 需提供现有的 HARL 作者源码副本")
    cli.output = cli.output.resolve()
    if cli.output == ROOT or cli.output in ROOT.parents or any(
            cli.output == x or x in cli.output.parents for x in (ROOT/"legacy",ROOT/"data",cli.config.resolve(),
                                                                cli.trace.resolve())):
        p.error("输出不能写入冻结输入目录")
    cli.cav_allocation = dict((s,int(n)) for s,n in (e.split("=",1) for e in cli.cav_initial)) or None
    try:
        pairs = [x.split("=", 1) for x in cli.last_cav_initial]
        cli.last_cav_allocation = {s: int(n) for s, n in pairs} or None
        if cli.last_cav_allocation and len(cli.last_cav_allocation) != len(pairs):
            raise ValueError("末程初始机场重复")
    except ValueError as exc:
        p.error(f"末程初始分配须使用唯一的 STATION=COUNT：{exc}")
    import gymnasium as gym
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if cli.device == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count()!=1):
        p.error("CUDA 正式运行需显式只暴露一张可用卡")
    args,vendor = {"gamma":.99,"gae_lambda":.95},{}
    if cli.harl_dir:
        args,_,vendor = base.harl_vendor(cli.harl_dir.resolve(),np,torch)
    cfg = (load_frozen_config(base.read(cli.config)) if cli.config_contract == "frozen"
           else base.config(cli.config,"E2"))
    rows, bank = load_requests(cfg,cli.trace)
    if bank is None:
        bank = [(f"eval_{s}",tuple(base.derived_trace(rows,cfg,s))) for s in (8301,8302,8303,8304)]
    cli.cap = max(cli.cav_fleet, cli.last_cav_fleet, len(rows), *(len(r) for _,r in bank))
    digest = old_acac.demand_sha
    manifest = old_acac.canonical(dict(schema="cav_uam_layered_v1" if cli.layered else "cav_uam_joint_v2",
        control=asdict(cli.layered_control) if cli.layered else None,config_contract=cli.config_contract,
        event_credit="动作间隔物理人时、同刻零时长，不跨回合" if "ACAC_EVENT" in cli.methods else None,
        methods=list(dict.fromkeys(cli.methods)),
        modes=list(dict.fromkeys(cli.modes)),seeds=list(dict.fromkeys(cli.seeds)),steps=cli.steps,
        lanes=cli.lanes,horizon=cli.horizon,cav_fleet=cli.cav_fleet,cav_initial=cli.cav_allocation,
        last_cav_fleet=cli.last_cav_fleet,last_cav_initial=cli.last_cav_allocation,
        cap=cli.cap,config=asdict(cfg),train_sha=digest(rows),eval_sha={n:digest(r) for n,r in bank},
        runtime=dict(torch=str(torch.__version__),gymnasium=gym.__version__,numpy=np.__version__),
        code={str(f.relative_to(ROOT)):base.digest(f) for f in
              (Path(__file__).resolve(),ROOT/"cav_uam_env.py",ROOT/"layered_cav_uam.py",ROOT/"candidate_policy.py",
               *sorted((ROOT/"legacy").glob("*.py")))},
        harl=vendor, harl_args=args, device=cli.device))
    with base.lock_run(cli.output):
        file = cli.output/"PROTOCOL.json"
        if file.is_file() and base.read(file)!=manifest:
            raise RuntimeError("运行目录已绑定不同合同；不得串用")
        if not file.is_file():
            if (cli.output/"cells").exists():
                raise RuntimeError("输出已有训练格却无合同，拒绝覆盖")
            base.save(file,manifest)
            base.save(cli.output/"DEMAND_BANK.json",dict(train=[asdict(r) for r in rows],
                          **{n:[asdict(q) for q in r] for n,r in bank}))
        manifest_sha = base.digest(file)
        done, failures = {}, {}
        for mode in manifest["modes"]:
            for method in manifest["methods"]:
                for seed in manifest["seeds"]:
                    ident = f"{mode}__{method}__s{seed}"
                    dest = cli.output/"cells"/ident
                    job = dict(seed=seed,method=method,mode=mode,steps=cli.steps,protocol_sha=manifest_sha)
                    status = dest/"STATUS.json"
                    try:
                        if (cli.output/"STOP_REQUESTED").exists():
                            return 130
                        dest.mkdir(parents=True,exist_ok=True)
                        if status.is_file():
                            result = base.read(status)
                            if (result["job"] != job or result["real_steps"] != cli.steps
                                    or result["evaluation_sha"] != base.digest(dest/"eval"/f"{cli.steps:09d}.json")):
                                raise RuntimeError("完成状态与冻结合同不匹配")
                        else:
                            if (dest/"RESUME.json").exists() and not cli.allow_trusted_checkpoints:
                                raise RuntimeError("读取可信断点需要 --allow-trusted-checkpoints")
                            result = cell_run(cli,job,dest,cfg,rows,bank,args,gym,np,torch)
                            base.save(status,result)
                        done[ident] = result
                    except (InterruptedError,KeyboardInterrupt):
                        return 130
                    except Exception:
                        failures[ident] = traceback.format_exc()
                        base.save(dest/"ERROR.json",dict(job=job,error=failures[ident]))
                        print(failures[ident],flush=True)
                    base.save(cli.output/"SUMMARY.json",summarize(done, failures))
        if not failures:
            base.save(cli.output/"RUN_COMPLETE.json",dict(cells=len(done), real_steps=len(done)*cli.steps,
                                                          protocol_sha=manifest_sha))
        return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
