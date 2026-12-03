"""候选共享打分器；只在构造学习策略时使用 PyTorch。"""


def models(torch, prefix, capacity, service=False, road_prior=0.15):
    nn = torch.nn

    def split(x):
        c = x[..., prefix:].reshape(*x.shape[:-1], capacity, 7)
        valid = c[..., 6] > .5
        count = valid.sum(dim=-1,keepdim=True).clamp(min=1)
        pooled = (c * valid[...,None]).sum(dim=-2)/count
        context = torch.cat((x[..., :prefix],pooled,count.log()),dim=-1)
        return c,valid,context

    dim = prefix+8

    class History(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def one(self, x, *args):
            return self.base.one(split(x)[2], *args)

        def sequence(self, x, *args):
            return self.base.sequence(split(x)[2], *args)

    class Scorer(nn.Module):
        def __init__(self, hidden):
            super().__init__()
            self.context = nn.Sequential(nn.Linear(dim,64),nn.Tanh())
            self.score = nn.Sequential(nn.Linear(64+hidden+7,64),nn.Tanh(),nn.Linear(64,1))
            # 初始化从自然的路程/模式先验附近出发，不让随机初值恶化空地匹配。
            nn.init.orthogonal_(self.score[-1].weight, gain=.01)
            nn.init.zeros_(self.score[-1].bias)

        def forward(self, x, memory=None):
            cand,valid,summary = split(x)
            context = self.context(summary)
            if memory is not None:
                context = torch.cat((context,memory),dim=-1)
            repeated = context.unsqueeze(-2).expand(*context.shape[:-1],capacity,context.shape[-1])
            # 只评估实际候选；保留定长掩码给训练缓存，但不对补零项跑打分网络。
            real_scores = self.score(torch.cat((repeated[valid],cand[valid]),dim=-1)).squeeze(-1)
            score = torch.zeros_like(cand[..., 0]).masked_scatter(valid,real_scores)
            if service:
                # 多一个候选不应机械地增加直达概率；0 号保留为 UAM。
                n_direct = valid[..., 1:].sum(dim=-1,keepdim=True).clamp(min=1)
                prior = torch.cat((torch.zeros_like(score[..., :1]),
                                   (-2.-n_direct.log()).expand_as(score[..., 1:])),dim=-1)
                score = score+prior
            elif road_prior:
                # 原观测两项均为小时；按每分钟系数给空驶与载客时间相同的初始权重。
                score = score-road_prior*60.*(cand[..., 4]+cand[..., 5])
            return score,valid

    class HarlPolicy(nn.Module):
        def __init__(self, device):
            super().__init__()
            self.device = device
            self.scorer = Scorer(0)

        def distribution(self, obs, available_actions):
            x = torch.as_tensor(obs,dtype=torch.float32,device=self.device)
            score, valid = self.scorer(x)
            if available_actions is not None:
                valid = valid & torch.as_tensor(available_actions,dtype=torch.bool,device=self.device)
            if not valid.any(dim=-1).all():
                raise ValueError("候选打分器收到无合法动作的决策")
            return torch.distributions.Categorical(logits=score.masked_fill(~valid,-torch.inf))

        def forward(self, obs, rnn_states, masks, available_actions=None, deterministic=False):
            dist = self.distribution(obs,available_actions)
            a = dist.logits.argmax(dim=-1) if deterministic else dist.sample()
            return a[:,None],dist.log_prob(a)[:,None],torch.as_tensor(rnn_states,device=self.device)

        def evaluate_actions(self, obs, rnn_states, action, masks, available_actions=None, active_masks=None):
            dist = self.distribution(obs,available_actions)
            a = torch.as_tensor(action,dtype=torch.long,device=self.device).reshape(-1)
            entropy = dist.entropy()
            if active_masks is None:
                entropy = entropy.mean()
            else:
                active = torch.as_tensor(active_masks,dtype=entropy.dtype,device=self.device).reshape(-1)
                entropy = (entropy*active).sum()/active.sum().clamp(min=1)
            return dist.log_prob(a)[:,None],entropy,dist

    return dim,History,Scorer,HarlPolicy
