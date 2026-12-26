"""Empirical Type I error, power and multiple-testing reliability."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.proportion import proportion_confint

def z_pval(x,y,n):
    p=(x+y)/(2*n)
    se=np.sqrt(2*p*(1-p)/n)
    z=np.divide((x-y)/n,se,out=np.zeros_like(p,dtype=float),where=se>0)
    return 2*norm.sf(np.abs(z))

def sequential_study(p0,seed=52,R=10000,looks=10,step=2000):
    rng=np.random.default_rng(seed); rows=[]; curves=[]
    for scenario,p1 in [("Null",p0),("25% relative lift",p0*1.25),("50% relative lift",p0*1.5)]:
        x=rng.binomial(step,p0,(R,looks)).cumsum(axis=1)
        y=rng.binomial(step,p1,(R,looks)).cumsum(axis=1)
        ns=np.arange(1,looks+1)*step
        ps=z_pval(x,y,ns)
        for method,cut in [("Fixed horizon",.05),("Naive peeking",.05),("Bonferroni group sequential",.05/looks)]:
            rejected=ps<cut
            if method=="Fixed horizon": rejected[:,:-1]=False
            ever=rejected.any(axis=1)
            first=np.where(ever,rejected.argmax(axis=1)+1,looks)
            lo,hi=proportion_confint(ever.sum(),R,method="wilson")
            rows.append(dict(scenario=scenario,method=method,rate=ever.mean(),ci_low=lo,ci_high=hi,
                mean_n_per_arm=(first*step).mean(),runs=R))
            for j in range(looks):
                curves.append(dict(scenario=scenario,method=method,n_per_arm=ns[j],rate=rejected[:,:j+1].any(axis=1).mean()))
    return pd.DataFrame(rows),pd.DataFrame(curves)

def multiple_study(p0,seed=21,R=10000,n=20000):
    rng=np.random.default_rng(seed)
    a,b,c=(rng.binomial(n,p0,size=R) for _ in range(3))
    ps=np.sort(np.stack([z_pval(a,b,n),z_pval(a,c,n)],axis=1),axis=1)
    rows=[]
    for method,any_reject in [("Unadjusted",ps[:,0]<.05),("Holm",ps[:,0]<.025),
                               ("Benjamini-Hochberg",(ps[:,0]<.025)|(ps[:,1]<.05))]:
        lo,hi=proportion_confint(any_reject.sum(),R,method="wilson")
        rows.append(dict(method=method,fwer=any_reject.mean(),ci_low=lo,ci_high=hi,runs=R))
    return pd.DataFrame(rows)
