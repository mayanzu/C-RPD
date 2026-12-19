"""Two attempt-weighted physical constraints for the shielded joint MAPPO actor."""
from copy import deepcopy

import numpy as np
import torch
from torch.distributions import Normal

from crpd.gnn_marl import ShieldedGATMAPPOController, _compute_gae


class SafeDual(ShieldedGATMAPPOController):
    limits = np.array([.02, .01])

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.critic_d = deepcopy(self.critic_c)
        self.multipliers = np.ones(2,dtype=float)
        self.optimizer = torch.optim.Adam(self._params(), lr=self.lr)

    def _params(self):
        return super()._params() + (list(self.critic_d.parameters()) if hasattr(self,"critic_d") else [])

    def observe_feedback(self, feedback):
        n_before = len(self.trajectory)
        super().observe_feedback(feedback)
        if len(self.trajectory)==n_before:
            return
        item=self.trajectory[-1]
        assert len(item["cells"])==1
        item.update(n=int(feedback["step_scheduled_users"]),
                    b=int(feedback["step_battery_violations"]), d=int(feedback["step_deadline_violations"]),
                    v_d=item["cells"][0]["v_d"])

    def _values(self,item):
        h=self.gat2(self.gat1(item["feat"],item["adj"]),item["adj"])
        pooled=h.mean(0)
        values=torch.cat([c(pooled) for c in (self.critic_r,self.critic_c,self.critic_d)])
        mean=self.actor_mean(torch.cat([item["feat"],h],dim=-1))
        return values, Normal(mean,self.log_std.clamp(-2.,.5).exp())

    def update_ppo(self, *, epochs=6, clip_eps=.2,gamma=.95,gae_lambda=.95):
        batch=self.trajectory
        counts=np.array([t["n"] for t in batch],dtype=float)
        if counts.sum()==0:
            batch.clear()
            return {"policy_loss":0.}
        weights=counts/counts.sum()
        samples=np.array([[t["b"],t["d"]] for t in batch])
        cost=samples/np.maximum(1.,counts[:,None])
        signals=([t["reward"] for t in batch],cost[:,0],cost[:,1])
        pairs=[_compute_gae(v,[t[k] for t in batch],gamma,gae_lambda)
               for v,k in zip(signals,("v_r","v_c","v_d"))]
        adv=np.array([a for a,_ in pairs]).T @ np.r_[1.,-self.multipliers]
        adv-=weights@adv
        adv/=np.sqrt(weights@(adv**2))+1e-6
        target=torch.tensor(np.array([r for _,r in pairs]).T,dtype=torch.float32)
        for _ in range(epochs):
            losses=[]
            for i,t in enumerate(batch):
                if not counts[i]:
                    continue
                item=t["cells"][0]
                values,dist=self._values(item)
                ratio=(dist.log_prob(item["z"]).sum()-item["old_lp"]).clamp(-5.,5.).exp()
                pi=-torch.minimum(ratio*float(adv[i]),ratio.clamp(1-clip_eps,1+clip_eps)*float(adv[i]))
                vf=(values-target[i]).square()
                # Hold total value-loss scaling constant when splitting the cost critic.
                losses.append(float(weights[i])*(pi+.25*(vf[0]+.5*(vf[1]+vf[2]))-.01*dist.entropy().sum()))
            loss=torch.stack(losses).sum()
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._params(),1.)
            self.optimizer.step()
        rates=samples.sum(0)/counts.sum()
        self.multipliers=np.clip(self.multipliers+self.lr_lam*(rates-self.limits),0.,20.)
        batch.clear()
        self._pending_step=None
        return dict(policy_loss=float(loss.item()),bv=rates[0],dv=rates[1],
                    lam_b=self.multipliers[0],lam_d=self.multipliers[1])
