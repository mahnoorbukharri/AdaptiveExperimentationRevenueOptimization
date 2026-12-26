import numpy as np
import pandas as pd
from src.data import load_data,split_data,ARMS
from src.inference import summarize,compare,bootstrap_difference
from src.bayesian import posterior_samples,prior
from src.bandits import run_simulation,compare_policies,POLICIES
from src.sequential import z_pval,sequential_study,multiple_study

def test_data_and_split():
    d=load_data();a,b=split_data(d)
    assert len(d)==64000 and len(a)==len(b)==32000
    assert not set(a.index)&set(b.index)
    assert summarize(d).n.sum()==64000

def test_inference():
    d=load_data();r=compare(d)
    assert len(r)==6
    assert (r.holm_p>=r.p_value-1e-12).all()
    assert (r.ci_low<r.ci_high).all()

def test_bootstrap_zeros():
    lo,hi=bootstrap_difference(np.zeros(20),np.zeros(20),np.random.default_rng(1),B=100)
    assert lo==hi==0

def test_posterior():
    a,_=split_data(load_data());p=prior(a)
    draws=posterior_samples(5000,40,4000,p,np.random.default_rng(1),1000)
    assert np.isfinite(draws).all() and (draws>0).all()

def test_simulation_reproducibility_conservation():
    a,b=split_data(load_data())
    r,h,alloc=run_simulation(a,b,R=8,T=800,batch=100,seed=12)
    r2,h2,alloc2=run_simulation(a,b,R=8,T=800,batch=100,seed=12)
    pd.testing.assert_frame_equal(r,r2)
    assert len(r)==8*len(POLICIES)
    assert (r[['n_0','n_1','n_2']].sum(axis=1)==800).all()
    assert (r.regret>=0).all() and (r.revenue>=0).all()
    assert (alloc.groupby(['policy','customers']).allocation.sum().round(10)==1).all()
    c=compare_policies(r,B=100)
    assert c[c.policy==POLICIES[0]].paired_gain.iloc[0]==0

def test_zero_z_and_sequential():
    assert z_pval(np.array([0]),np.array([0]),np.array([100]))[0]==1
    s,_=sequential_study(.01,R=500,looks=5,step=500)
    null=s[s.scenario=='Null'].set_index('method').rate
    assert null['Naive peeking']>=null['Fixed horizon']
    assert null['Naive peeking']>=null['Bonferroni group sequential']
    m=multiple_study(.01,R=500)
    assert m.set_index('method').fwer['Holm']<=m.set_index('method').fwer['Unadjusted']
