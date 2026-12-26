"""Hurdle model: Beta purchase probability and Gamma-rate conditional spending."""
import numpy as np
import pandas as pd
from .data import ARMS

def prior(cal):
    pos=cal.loc[cal.spend>0,"spend"].to_numpy()
    # Gamma distribution with shape k and rate lambda; use pooled moments only.
    k=float(pos.mean()**2/pos.var(ddof=1))
    p=float((cal.spend>0).mean())
    # Weak empirical prior: 10 pseudo-customers and 2 pseudo-purchases for amount.
    return dict(k=k,a=10*p,b=10*(1-p),r=2*k+1,s=2*k*pos.mean()/k)

def posterior_samples(n, successes, total, pr, rng, size):
    p=rng.beta(pr["a"]+successes, pr["b"]+n-successes,size=size)
    rate=rng.gamma(pr["r"]+pr["k"]*successes,1/(pr["s"]+total),size=size)
    return p*pr["k"]/rate

def posterior_table(cal, hold, seed=311, draws=40000):
    rng=np.random.default_rng(seed); pr=prior(cal)
    pr_draws=[]
    for arm in ARMS:
        x=hold.loc[hold.arm==arm,"spend"].to_numpy()
        pr_draws.append(posterior_samples(len(x),(x>0).sum(),x.sum(),pr,rng,draws))
    samp=np.stack(pr_draws,axis=1)
    winner=samp.argmax(axis=1)
    rows=[]
    for j,arm in enumerate(ARMS):
        z=samp[:,j]; delta=z-samp[:,0]
        rows.append(dict(arm=arm,posterior_mean=z.mean(),ci_low=np.quantile(z,.025),
                         ci_high=np.quantile(z,.975),prob_best=(winner==j).mean(),
                         prob_beats_control=(delta>0).mean() if j else np.nan,
                         prob_gain_10c=(delta>.1).mean() if j else np.nan))
    return pd.DataFrame(rows),samp,pr
