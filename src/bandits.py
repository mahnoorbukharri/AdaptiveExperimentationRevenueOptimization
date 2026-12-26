"""Batched allocation policies, shared-outcome Monte Carlo and regret."""
import numpy as np
import pandas as pd
from .data import ARMS
from .bayesian import prior

POLICIES=["Uniform A/B/n","Bayesian ETC","Epsilon-greedy","UCB","Thompson sampling"]
K=len(ARMS)

def posterior_mean(n,s,total,pr):
    return ((pr['a']+s)/(pr['a']+pr['b']+n) *
            pr['k']*(pr['s']+total)/(pr['r']+pr['k']*s-1))

def choices(policy,n,s,total,sq,pr,rng,b,t,horizon):
    R=n.shape[0]
    if t==0:
        # Same uniformly randomized first batch for all policies (common input below).
        raise ValueError("Initial assignment generated in run_simulation")
    if policy==POLICIES[0]:
        return rng.integers(K,size=(R,b),dtype=np.int8)
    if policy==POLICIES[1]:
        if t < horizon//4: return rng.integers(K,size=(R,b),dtype=np.int8)
        return np.broadcast_to(posterior_mean(n,s,total,pr).argmax(axis=1)[:,None],(R,b))
    mean=total/np.maximum(n,1)
    if policy==POLICIES[2]:
        greedy=np.broadcast_to(mean.argmax(axis=1)[:,None],(R,b))
        return np.where(rng.random((R,b))<.10,rng.integers(K,size=(R,b)),greedy)
    if policy==POLICIES[3]:
        # Empirical-SE UCB heuristic. No claim of a finite-sample UCB1 guarantee.
        var=np.maximum(sq/np.maximum(n,1)-mean**2,0)
        pooled_var=np.maximum(sq.sum(axis=1)/np.maximum(n.sum(axis=1),1)-
                              (total.sum(axis=1)/np.maximum(n.sum(axis=1),1))**2,1)
        shrunk=(n*var+20*pooled_var[:,None])/(n+20)
        score=mean+np.sqrt(2*np.log(t+1)*shrunk/np.maximum(n,1))
        score=np.where(n==0,np.inf,score)
        return np.broadcast_to(score.argmax(axis=1)[:,None],(R,b))
    if policy==POLICIES[4]:
        p=rng.beta((pr["a"]+s)[:,None,:],(pr["b"]+n-s)[:,None,:],size=(R,b,K))
        lam=rng.gamma((pr["r"]+pr["k"]*s)[:,None,:],1/(pr["s"]+total)[:,None,:],size=(R,b,K))
        return (p*pr["k"]/lam).argmax(axis=2)
    raise ValueError(policy)

def environment(hold):
    return [hold.loc[hold.arm==a,"spend"].to_numpy() for a in ARMS]

def run_simulation(cal,hold,R=1000,T=20000,batch=100,seed=936,scenario="Stationary"):
    """Draw independent potential outcomes from arm-specific held-out empirical distributions.
    Share potential outcomes within replicate across policies, not across replicates.
    Assignment only uses prior batches; counterfactual rewards never reach the policy.
    """
    if T%batch: raise ValueError("Horizon must be a multiple of batch size")
    pools=environment(hold); pr=prior(cal)
    rng=np.random.default_rng(seed)
    policy_rng=[np.random.default_rng(s) for s in np.random.SeedSequence(seed+1).spawn(len(POLICIES))]
    n=np.zeros((len(POLICIES),R,K),dtype=np.int64)
    successes=n.copy(); total=n.astype(float); sq=total.copy()
    regrets=np.zeros((len(POLICIES),R))
    realized=np.zeros_like(regrets)
    history=[]; arm_history=[]; committed=None
    for t in range(0,T,batch):
        # Near-tie: replace a random proportion of each arm's observations with pooled outcomes.
        # Shift: after halfway, exchange the two email distributions; a stylized stress test.
        pp=pools if scenario!="Shift" or t<T//2 else [pools[0],pools[2],pools[1]]
        means=np.array([x.mean() for x in pp])
        outcomes=np.stack([rng.choice(x,size=(R,batch)) for x in pp],axis=2)
        if scenario=="Near-tie":
            pooled=np.concatenate(pp)
            outcomes=np.where(rng.random(outcomes.shape)<.75,rng.choice(pooled,size=outcomes.shape),outcomes)
            means=.25*means+.75*pooled.mean()
        initial=rng.integers(K,size=(R,batch),dtype=np.int8) if t==0 else None
        for i,policy in enumerate(POLICIES):
            if policy==POLICIES[1] and t>=T//4:
                if committed is None:
                    committed=posterior_mean(n[i],successes[i],total[i],pr).argmax(axis=1)
                a=np.broadcast_to(committed[:,None],(R,batch))
            else:
                a=initial if t==0 else choices(policy,n[i],successes[i],total[i],sq[i],pr,policy_rng[i],batch,t,T)
            y=np.take_along_axis(outcomes,a[:,:,None],axis=2).squeeze(2)
            realized[i]+=y.sum(axis=1)
            regrets[i]+=(means.max()-means[a]).sum(axis=1)
            for j in range(K):
                mask=a==j; v=y*mask
                n[i,:,j]+=mask.sum(axis=1)
                successes[i,:,j]+=(v>0).sum(axis=1)
                total[i,:,j]+=v.sum(axis=1)
                sq[i,:,j]+=(v**2).sum(axis=1)
            if (t+batch)%1000==0 or t+batch==T:
                history.append(dict(scenario=scenario,policy=policy,customers=t+batch,
                    revenue=realized[i].mean(),regret=regrets[i].mean(),
                    revenue_p05=np.quantile(realized[i],.05),revenue_p95=np.quantile(realized[i],.95)))
                for j,arm in enumerate(ARMS):
                    arm_history.append(dict(scenario=scenario,policy=policy,customers=t+batch,arm=arm,
                        allocation=n[i,:,j].mean()/(t+batch)))
    rows=[]
    for i,policy in enumerate(POLICIES):
        chosen=committed if policy==POLICIES[1] else posterior_mean(n[i],successes[i],total[i],pr).argmax(axis=1)
        for r in range(R):
            rows.append(dict(scenario=scenario,run=r,policy=policy,revenue=realized[i,r],
                 regret=regrets[i,r],best_arm_identified=int(chosen[r]==means.argmax()),
                 **{f"n_{j}":n[i,r,j] for j in range(K)}))
    return pd.DataFrame(rows),pd.DataFrame(history),pd.DataFrame(arm_history)

def compare_policies(runs,seed=88,B=4000):
    rng=np.random.default_rng(seed); rows=[]
    for scenario,g in runs.groupby("scenario",sort=False):
        base=g[g.policy==POLICIES[0]].sort_values("run")
        for policy in POLICIES:
            a=g[g.policy==policy].sort_values("run")
            assert np.array_equal(a.run,base.run)
            d=a.revenue.to_numpy()-base.revenue.to_numpy()
            index=rng.integers(len(d),size=(B,len(d)))
            interval=np.quantile(d[index].mean(axis=1),[.025,.975])
            br=base.regret.mean()
            rows.append(dict(scenario=scenario,policy=policy,runs=len(a),
                mean_revenue=a.revenue.mean(),revenue_sd=a.revenue.std(),revenue_p05=a.revenue.quantile(.05),
                mean_regret=a.regret.mean(),revenue_lift=a.revenue.mean()/base.revenue.mean()-1,
                regret_reduction=1-a.regret.mean()/br if br>0 else np.nan,
                paired_gain=d.mean(),gain_ci_low=interval[0],gain_ci_high=interval[1],
                win_rate=(d>0).mean(),best_arm_accuracy=a.best_arm_identified.mean()))
    return pd.DataFrame(rows)
