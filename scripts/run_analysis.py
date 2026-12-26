"""Run the complete reproducible analysis and persist report inputs."""
from pathlib import Path
import sys,json,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import chisquare
from src.data import load_data,split_data,ARMS,ROOT
from src.inference import summarize,balance,compare,power_table
from src.models import adjusted_effects,predictive_model
from src.bayesian import posterior_table
from src.bandits import run_simulation,compare_policies
from src.sequential import sequential_study,multiple_study

def main():
    start=time.time(); out=ROOT/'results';out.mkdir(exist_ok=True)
    def save(name,df): 
        df.to_csv(out/f'{name}.csv',index=False)
    d=load_data();cal,hold=split_data(d)
    summary=summarize(d)
    save('experiment_summary',summary.reset_index());save('balance',balance(d))
    save('frequentist',compare(d));save('power',power_table(summary.loc[ARMS[0],'conversion_rate']))
    save('adjusted',adjusted_effects(d))
    pred,calib=predictive_model(cal,hold);save('model_metrics',pred);save('calibration',calib)
    bayes,samp,pr=posterior_table(cal,hold)
    save('bayesian',bayes)
    save('posterior_draws',pd.DataFrame(samp,columns=ARMS))
    save('split_summary',pd.concat([summarize(x).reset_index().assign(split=k) for k,x in [('Calibration',cal),('Holdout',hold)]],ignore_index=True))
    (out/'metadata.json').write_text(json.dumps(dict(rows=len(d),calibration=len(cal),holdout=len(hold),
        sample_ratio_p=float(chisquare(summary.n).pvalue),prior=pr,stationary_runs=1000,horizon=20000,batch=100,
        stress_runs=250,stress_horizon=10000,seed=936),indent=2))
    print('Empirical analysis done',round(time.time()-start,1),flush=True)
    all_runs=[];hist=[];alloc=[]
    for scenario,R,T,seed in [('Stationary',1000,20000,936),('Near-tie',250,10000,937),('Shift',250,10000,938)]:
        a,b,c=run_simulation(cal,hold,R=R,T=T,seed=seed,scenario=scenario)
        all_runs.append(a);hist.append(b);alloc.append(c)
        print('Completed',scenario,round(time.time()-start,1),flush=True)
    runs=pd.concat(all_runs,ignore_index=True);save('policy_runs',runs)
    save('learning_curves',pd.concat(hist,ignore_index=True));save('allocations',pd.concat(alloc,ignore_index=True))
    pol=compare_policies(runs);save('policy_summary',pol)
    seq,curve=sequential_study(summary.loc[ARMS[0],'conversion_rate'])
    save('sequential',seq);save('sequential_curves',curve);save('multiple_testing',multiple_study(summary.loc[ARMS[0],'conversion_rate']))
    print(pol.to_string(index=False));print(seq.to_string(index=False));print('Done',round(time.time()-start,1),flush=True)

if __name__=='__main__': main()
