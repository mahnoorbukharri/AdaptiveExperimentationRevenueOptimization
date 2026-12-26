"""Fixed-horizon inference on randomized campaign assignments."""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize
from .data import ARMS

def summarize(d):
    return d.groupby("arm", observed=True).agg(
        n=("spend","size"), visits=("visit","sum"), visit_rate=("visit","mean"),
        conversions=("conversion","sum"), conversion_rate=("conversion","mean"),
        revenue=("spend","sum"), revenue_per_customer=("spend","mean"),
        spend_sd=("spend","std"))

def balance(d):
    rows=[]
    features=pd.get_dummies(d[["recency","history","mens","womens","newbie","zip_code","channel"]],
                            columns=["zip_code","channel"], dtype=float)
    for arm in ARMS[1:]:
        a=features[d.arm==arm]; b=features[d.arm==ARMS[0]]
        denom=np.sqrt((a.var()+b.var())/2)
        for feat, diff in ((a.mean()-b.mean())/denom).items():
            rows.append(dict(arm=arm,feature=feat,smd=diff))
    return pd.DataFrame(rows)

def bootstrap_difference(x,y,rng,B=2000,batch=40):
    """Nonparametric independent-arm bootstrap, exact via zero/positive factorization."""
    def means(a):
        pos=a[a>0]; n=len(a); p=len(pos)/n
        # The empirical bootstrap first draws count of nonzero purchases, then values.
        k=rng.binomial(n,p,size=B)
        out=np.zeros(B)
        for start in range(0,B,batch):
            k_batch=k[start:start+batch]
            if max(k_batch,default=0)==0: continue
            draws=rng.choice(pos,size=(len(k_batch),max(k_batch)),replace=True)
            out[start:start+len(k_batch)]=(draws*(np.arange(draws.shape[1])<k_batch[:,None])).sum(axis=1)/n
        return out
    return np.quantile(means(x)-means(y),[.025,.975])

def compare(d,seed=41):
    rng=np.random.default_rng(seed)
    rows=[]
    for outcome in ["spend","conversion","visit"]:
        control=d.loc[d.arm==ARMS[0],outcome].to_numpy()
        for arm in ARMS[1:]:
            x=d.loc[d.arm==arm,outcome].to_numpy()
            diff=x.mean()-control.mean()
            if outcome=="spend":
                stat,p=stats.ttest_ind(x,control,equal_var=False)
                lo,hi=bootstrap_difference(x,control,rng)
            else:
                stat,p=proportions_ztest([x.sum(),control.sum()],[len(x),len(control)])
                se=np.sqrt(x.mean()*(1-x.mean())/len(x)+control.mean()*(1-control.mean())/len(control))
                lo,hi=diff-1.96*se,diff+1.96*se
            rows.append(dict(outcome=outcome,arm=arm,control_mean=control.mean(),treatment_mean=x.mean(),
                difference=diff,relative_lift=diff/control.mean(),statistic=stat,p_value=p,ci_low=lo,ci_high=hi))
    out=pd.DataFrame(rows)
    # Separate outcome families; only spend is confirmatory.
    for outcome in out.outcome.unique():
        ix=out.outcome==outcome
        out.loc[ix,"holm_p"]=multipletests(out.loc[ix,"p_value"],method="holm")[1]
        out.loc[ix,"bh_q"]=multipletests(out.loc[ix,"p_value"],method="fdr_bh")[1]
    return out

def power_table(baseline,relative_lifts=(.1,.2,.3,.5,1.),alpha=.025):
    rows=[]
    for lift in relative_lifts:
        p1=baseline*(1+lift)
        n=NormalIndPower().solve_power(effect_size=proportion_effectsize(p1,baseline),power=.8,
                                      alpha=alpha,ratio=1,alternative="two-sided")
        rows.append(dict(relative_lift=lift,baseline=baseline,alternative=p1,n_per_arm=int(np.ceil(n)),alpha=alpha,power=.8))
    return pd.DataFrame(rows)
