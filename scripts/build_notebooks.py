"""Generate the analysis notebooks from human-authored narrative and code cells."""
from pathlib import Path
import nbformat as nb
import os, io, base64, contextlib
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from IPython.display import Image, display
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# In-process execution avoids a network/IPC requirement in restricted environments.
# Each notebook receives its own variables, and standard Jupyter execution remains supported.
def execute_notebook(n):
    InteractiveShell.instance()
    ns={"__name__":"__main__"}
    old_show=plt.show
    def show(*args,**kwargs):
        for num in plt.get_fignums():
            fig=plt.figure(num)
            buffer=io.BytesIO()
            fig.savefig(buffer,format='png',dpi=120,bbox_inches='tight')
            display(Image(data=buffer.getvalue()))
        plt.close('all')
    os.chdir(ROOT)
    plt.show=show
    try:
        count=0
        for cell in n.cells:
            if cell.cell_type!='code': continue
            count+=1
            with capture_output(stdout=True,stderr=True,display=True) as captured:
                exec(compile(cell.source,f"<notebook cell {count}>","exec"),ns)
            cell.execution_count=count
            outputs=[]
            if captured.stdout: outputs.append(nb.v4.new_output('stream',name='stdout',text=captured.stdout))
            if captured.stderr: outputs.append(nb.v4.new_output('stream',name='stderr',text=captured.stderr))
            for o in captured.outputs:
                data={k:(base64.b64encode(v).decode() if isinstance(v,bytes) else v) for k,v in o.data.items()}
                outputs.append(nb.v4.new_output('display_data',data=data,metadata=o.metadata or {}))
            cell.outputs=outputs
    finally:
        plt.show=old_show
        plt.close('all')
    return n

ROOT=Path(__file__).resolve().parents[1]
def md(s): return nb.v4.new_markdown_cell(s.strip())
def code(s): return nb.v4.new_code_cell(s.strip())
preamble="""from pathlib import Path
import sys
ROOT = Path.cwd()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
assert (ROOT / "src").exists(), "Open this notebook from the project or notebooks directory."
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from src.data import load_data, split_data, ARMS
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'figure.figsize':(9,4.5), 'axes.spines.top':False, 'axes.spines.right':False, 'font.size':11})
COLORS = ['#64748b', '#0f766e', '#6472b4']
def result(name): return pd.read_csv(ROOT / 'results' / (name + '.csv'))
d = load_data()
cal, hold = split_data(d)
"""
books={}
books['01_experiment_data']= [
md(r"""
# 01 · Experimental design and data audit

## Research objective

This project investigates whether adaptive experimentation can maximize cumulative revenue without sacrificing the statistical transparency of conventional randomized A/B/n testing. The empirical foundation is Kevin Hillstrom's [2008 MineThatData email challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html), a three-arm randomized trial on 64,000 existing retail customers. For two weeks, the trial measured visits, purchases and spending after assignment to a men's merchandise email, a women's merchandise email or no email.

The project deliberately does **not** convert the campaign categories into pretend cashback offers. We have genuine randomized intervention labels and actual dollar outcomes. The primary estimand is the intention-to-treat (ITT) difference in mean gross spending per originally assigned customer, including non-purchasers. Purchase probability (conversion) and visiting probability are secondary outcomes. Gross spending is an observable reward; without delivery cost, merchandise margins or opportunity costs, profit cannot be identified. The units of analysis are customers, not transactions.

The downstream policy simulation asks a different question: if future rewards had distributions resembling a held-out portion of this experiment, how much would adaptive allocation earn? Simulation outcomes are not additional real customer observations and do not establish a causal effect of deploying a bandit.
"""),
code(preamble),
md("""
## Data integrity and missingness

The loader verifies the SHA-256 checksum of the original CSV and enforces the expected dimensions, treatment levels, binary outcome domains and consistency of spending with conversion. This is preferable to silently dropping observations, since filtering based on a post-treatment outcome can undermine the original randomization. Duplicated-looking records are not removed: the source does not contain a customer identifier and distinct participants may have identical observed characteristics. The only normalization is correcting the source spelling of the broad residential category.
"""),
code("""
display(d.head())
display(pd.DataFrame({'dtype':d.dtypes.astype(str),'missing':d.isna().sum(),'unique_values':d.nunique()}))
print(f"Rows: {len(d):,} | Purchases: {d.conversion.sum():,} | Zero-spend share: {(d.spend==0).mean():.2%}")
"""),
md(r"""
## Sample ratio and baseline balance

The challenge specifies approximately equal random assignment. A sample-ratio mismatch test compares the observed treatment counts with expected counts of $N/3$ using Pearson's chi-square statistic. A small p-value would prompt an audit rather than provide a license to reweight or drop customers. Baseline balance is assessed via standardized mean differences, $(\bar x_t-\bar x_c)/\sqrt{(s_t^2+s_c^2)/2}$, with categorical levels one-hot encoded. Unlike raw mean differences, SMDs are unit-free. The conventional 0.1 line is a diagnostic heuristic, not a formal proof of successful randomization.
"""),
code("""
from scipy.stats import chisquare
from src.inference import summarize,balance
summary=summarize(d)
srm=chisquare(summary.n)
display(summary.round(5))
print(f"Sample-ratio chi-square={srm.statistic:.3f}, p={srm.pvalue:.4f}")
bal=balance(d)
fig,ax=plt.subplots(figsize=(9,6))
for j,(arm,g) in enumerate(bal.groupby('arm',sort=False)):
    ax.scatter(g.smd,np.arange(len(g))+(j-.5)*.16,label=arm,s=45)
ax.axvline(0,color='black',lw=1);ax.axvline(.1,color='grey',ls='--'); ax.axvline(-.1,color='grey',ls='--')
ax.set(yticks=np.arange(len(g)),yticklabels=g.feature,xlabel='Standardized mean difference',title='Pre-treatment balance versus no email')
ax.legend();plt.tight_layout();plt.show()
print(f"Largest absolute SMD: {bal.smd.abs().max():.3f}")
"""),
md("""
## Reward distribution and implications

Marketing data is zero-inflated: most assigned customers do not purchase, but conditional purchase amounts vary considerably. The all-customer mean is the economically meaningful metric, because an allocation that increases the probability of spending can be valuable even if the spending amount of each purchaser is unchanged. The conditional-spending histogram diagnoses the positive tail rather than discarding the zeros in the estimand. The decomposition E[spend] = P(purchase) × E[spend | purchase] motivates the Bayesian hurdle model developed later.
"""),
code("""
fig,axs=plt.subplots(1,2,figsize=(11,4))
axs[0].bar(ARMS,100*summary.conversion_rate,color=COLORS)
axs[0].set(ylabel='Purchase rate (%)',title='Purchases are rare')
for i,a in enumerate(ARMS):
    x=d.loc[(d.arm==a)&(d.spend>0),'spend']
    axs[1].hist(x,bins=np.linspace(0,500,22),alpha=.45,label=a,color=COLORS[i])
axs[1].set(xlabel='Positive spending ($)',ylabel='Purchasers',title='Conditional dollar amounts')
axs[1].legend(fontsize=8);plt.tight_layout();plt.show()
display(summary[['conversion_rate','revenue_per_customer']].round(4))
"""),
md("""
## Calibration and evaluation split

The fixed-horizon ITT analysis uses the full randomized sample to maximize precision. For the model-based component, a seeded 50/50 split stratified by assignment provides a separate calibration sample (for pooled prior hyperparameters and logistic regression) and a held-out sample (for predictive validation, Bayesian outcome updating and empirical reward distributions). These are distinct analyses, not independent replications of the historical treatment effect. The bandit benchmark fixes the held-out empirical distributions and resamples with replacement; it is conditional on this historical sample and does not propagate population sampling uncertainty. A fresh online randomized test would be required before a production rollout.
"""),
code("""
display(pd.concat([summarize(cal).assign(split='Calibration'),summarize(hold).assign(split='Holdout')]).reset_index()[['split','arm','n','conversion_rate','revenue_per_customer']].round(4))
"""),
md("""
### Takeaway

The full experiment is suitable for ITT contrasts because the assignment design is randomized, outcomes are complete, and treatment counts and baseline balance can be checked. Revenue is sparse and skewed, which motivates robust mean comparisons and an adaptive policy with a hurdle reward model rather than a Gaussian model for raw spending.
""")
]
books['02_frequentist_experimentation']=[
md(r"""
# 02 · Frequentist A/B/n testing and statistical power

This project evaluates each email versus the randomized no-email control. Let $Y_i$ be two-week gross spending. For treatment $j$, the ITT effect is $\Delta_j=E[Y\mid A=j]-E[Y\mid A=0]$. This is a difference in dollars **per assigned customer**; the relative lift divides the difference by the control mean. Two-sided null hypotheses $H_{0j}:\Delta_j=0$ are tested at family-wise significance level 5%. Spending is the primary outcome; conversion and visits are supportive, exploratory outcomes, not additional confirmatory claims.

The statistical design uses a fixed horizon: the full observed experiment is analyzed once, not inspected until significance appears. The two email-versus-control contrasts share a control group, so their p-values are dependent. Holm adjustment controls family-wise error under arbitrary dependence and is at least as powerful as a single-step Bonferroni adjustment. Benjamini–Hochberg is also displayed as an exploratory false-discovery-rate alternative, not as the primary decision rule. Its usual guarantees depend on the dependence structure. [Holm (1979)](https://www.jstor.org/stable/4615733); [Benjamini & Hochberg (1995)](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x).
"""),
code(preamble),
md(r"""
## Mean spending and binary outcomes

For spend, Welch's two-sample test is appropriate because arm sizes and variances need not be equal. Its statistic is $(\bar Y_j-\bar Y_0)/\sqrt{s_j^2/n_j+s_0^2/n_0}$. With over 21,000 observations per group the CLT motivates the approximation, although the rare positive tail warrants an additional check. Independent-arm percentile bootstrap intervals resample the empirical reward distribution 2,000 times. Because zeros dominate, each bootstrap draw is implemented exactly by drawing the number of positive rows from a binomial distribution and sampling their dollar values with replacement. This avoids materializing millions of zero-valued samples.

For binary visit and conversion endpoints, the pooled two-proportion z-test tests equality of probabilities; unpooled approximate 95% intervals quantify probability differences. Confidence intervals are marginal rather than simultaneous; inference for the two primary contrasts uses Holm-adjusted p-values.
"""),
code("""
from src.inference import compare, summarize, power_table
r=compare(d)
display(r[['outcome','arm','difference','relative_lift','ci_low','ci_high','p_value','holm_p','bh_q']].round(6))
sp=r[r.outcome=='spend']
fig,ax=plt.subplots(figsize=(8,3.4))
ax.errorbar(sp.difference,sp.arm,xerr=[sp.difference-sp.ci_low,sp.ci_high-sp.difference],fmt='o',capsize=5,color='#0f766e')
ax.axvline(0,color='grey',ls='--');ax.set(xlabel='Incremental spending per assigned customer ($)',title='Primary ITT estimates and marginal 95% bootstrap intervals')
plt.tight_layout();plt.show()
"""),
md("""
## Covariate-adjusted sensitivity check

Randomization already identifies the average treatment contrast under standard no-interference and consistency assumptions; an adjustment model is not needed to eliminate confounding. Nevertheless, pre-treatment predictors can improve precision and reveal whether chance imbalances meaningfully change estimates. This project fits a linear model for spend with treatment dummies, recency, log historical spending, previous product categories, new-customer status, residential category and historical channel. HC3 heteroskedasticity-robust standard errors address unequal variance. Post-treatment variables are excluded. The adjusted effects are a sensitivity analysis, not a substitute for the prespecified randomized contrasts.
"""),
code("""
from src.models import adjusted_effects
display(adjusted_effects(d).round(5))
"""),
md(r"""
## Statistical power and minimum detectable effect

A future experiment should specify a practically meaningful effect before choosing sample size. For a two-proportion test, the design uses the historical control conversion probability as a planning estimate. The effect size is Cohen's $h=2\arcsin\sqrt{p_1}-2\arcsin\sqrt{p_0}$. The normal approximation targets 80% power with equal allocation and alpha 0.025 for each of two Bonferroni-planned contrasts. This conservative design calculation is for conversion only. It is not a retrospective claim of achieved power and does not replace simulation of the sparse, skewed revenue outcome.
"""),
code("""
baseline=summarize(d).loc[ARMS[0],'conversion_rate']
power=power_table(baseline)
display(power)
fig,ax=plt.subplots()
ax.plot(power.relative_lift*100,power.n_per_arm,marker='o',color='#0f766e')
ax.set(xlabel='Target relative increase in conversion (%)',ylabel='Required customers per arm',title='Sample size for 80% power (alpha = 0.025)')
ax.set_yscale('log');plt.tight_layout();plt.show()
"""),
md("""
## Interpretation

The men's email has the highest observed spending, and both campaigns have positive primary effects versus no email. The two primary adjusted p-values support those contrasts, with practical magnitudes better communicated by the dollar-effect intervals. This does not establish a statistically significant men's-versus-women's difference: that specific pair was not included in the primary family. The experiment was designed to compare campaign responses, and no information on marginal profit or email cost is available.
""")
]
books['03_bayesian_and_predictive_model']=[
md(r"""
# 03 · Predictive validation and Bayesian hurdle inference

This project explicitly separates two concepts: prediction of customer purchase propensity, and experimental estimation of treatment outcomes. A conventional customer-level classifier is useful for understanding whether pre-treatment variables contain predictive information, but does not automatically give causal individualized effects or optimal treatment policies. The adaptive benchmark in Notebook 04 is intentionally **non-contextual**, so its results are not attributed to this classifier.

The calibration half trains logistic regression; the held-out half evaluates it. For rare purchases a majority classifier can appear accurate while having no ranking information. We report ROC-AUC, average precision, Brier score, log loss and calibration by predicted-risk decile. We do not use class weighting or oversampling, since the goal is calibrated probability rather than a threshold-optimized classification score. Logistic regression is an interpretable baseline and uses standardized numerical covariates and one-hot-encoded categories.
"""),
code(preamble),
code("""
from src.models import predictive_model
metrics, calibration=predictive_model(cal,hold)
display(metrics.round(6))
fig,ax=plt.subplots(figsize=(6,5))
ax.plot([0,calibration.predicted.max()],[0,calibration.predicted.max()],ls='--',color='grey',label='Perfect calibration')
ax.plot(calibration.predicted,calibration.actual,'o-',color='#0f766e',label='Held-out deciles')
ax.set(xlabel='Mean predicted conversion probability',ylabel='Observed probability',title='Out-of-sample probability calibration')
ax.legend();plt.tight_layout();plt.show()
"""),
md(r"""
## Bayesian deconstruction of revenue

The reward $Y$ is zero if no purchase occurs and otherwise positive. This project models $C=1[Y>0]\sim\mathrm{Bernoulli}(p)$ and $Y\mid C=1\sim\mathrm{Gamma}(k,\lambda)$ (shape-rate parameterization). Note $p$ is a purchase probability, not a click probability. The positive reward distribution is an approximation, chosen to respect nonnegativity and accommodate skew. The Gamma shape $k=\bar y_+^2/s_+^2$ is estimated by pooled positive-spending moments on calibration data and fixed, avoiding costly online fitting.

The prior $p\sim\mathrm{Beta}(a,b)$ has total weight 10 pseudo-customers, centered on the calibration pooled rate. Conditional amount rate $\lambda\sim\mathrm{Gamma}(r,s)$ has $r=2k+1$ and $s=2\bar y_+$, so the prior expected conditional mean $k E[1/\lambda]=ks/(r-1)$ equals the calibration pooled positive mean. This is a weak empirical-Bayes prior, not external knowledge; uncertainty in the hyperparameters is not propagated.

With $n$ assigned customers, $c$ purchases and total dollars $S$, conjugacy gives

$$p\mid\mathcal D \sim \mathrm{Beta}(a+c,b+n-c),\quad
\lambda\mid\mathcal D\sim \mathrm{Gamma}(r+kc,s+S).$$

Each posterior draw of expected spend is $\mu=p k/\lambda$. Posterior means, central credible intervals and the probability that an arm exceeds the others are estimated with 40,000 draws. The assessment updates using the held-out customer outcomes; these are model-dependent posterior probabilities, not p-values or frequentist confidence intervals.
"""),
code("""
from src.bayesian import posterior_table
b,samples,pr=posterior_table(cal,hold)
display(pd.Series(pr,name='Pooled prior hyperparameter'))
display(b.round(4))
fig,ax=plt.subplots(figsize=(9,4.5))
for j,a in enumerate(ARMS):
    ax.hist(samples[:,j],bins=70,density=True,alpha=.38,label=a,color=COLORS[j])
ax.set(title='Posterior gross revenue per assigned customer',xlabel='Mean reward ($)',ylabel='Posterior density')
ax.legend();plt.tight_layout();plt.show()
"""),
md("""
## Model limitations and decision relevance

The historically observed positive amounts are bounded in this sample, while the Gamma likelihood has unbounded support; mixture structure or changing purchase sizes could make it inaccurate. Weak priors and updating make the approach a reasonable working decision model, and Notebook 04 evaluates it against an empirical reward environment rather than simulating from the same assumed Gamma likelihood. The Bayesian probability of superiority is conditional on this likelihood and prior. The predictive model is not used to generate counterfactual purchases, and future deployment would need logged propensities, explicit holdouts and subgroup monitoring.
""")
]
books['04_policy_simulation']=[
md(r"""
# 04 · Multi-armed bandits and policy simulation

This project compares policies that face an exploration–exploitation trade-off: assigning customers to uncertain treatments generates information but may forgo immediate revenue. Each of the three original campaign choices is an arm. A policy observes only the assigned customer's reward, not counterfactual spending. The reward is **gross dollars**, not the binary conversion, because a campaign can alter both conversion probability and purchase amounts.

The simulation resamples independent potential rewards from the held-out arm-specific empirical distributions. For each replicate, policy and customer time, use common potential reward draws across policies to reduce paired Monte Carlo noise. The environment never exposes unselected rewards. The algorithm hyperparameters are specified once (no optimization on benchmark scores), and the calibration-only pooled prior initializes posterior policies. Since the data does not record interarrival times or repeated real-time feedback, the sequential customer order is simulated. All methods update in batches of 100 customers to approximate delayed campaign feedback. This is not a reconstruction of a genuine online campaign.

### Primary and stress scenarios

- Stationary: 1,000 independent replications × 20,000 arrivals × 5 policies = 100 million simulated policy decisions.
- Near-tie: 250 replications × 10,000 arrivals × 5 policies. Mix each empirical arm with 75% pooled rewards to shrink mean gaps.
- Shift: 250 replications × 10,000 arrivals × 5 policies. Swap the two email reward distributions halfway through; this is a hypothetical regime change, not historical evidence.

The full evaluation therefore covers 125 million decisions across 1,500 environment replications. The same run ID within a scenario is paired across policies.
"""),
code(preamble),
md(r"""
## Five allocation rules

1. Uniform randomized A/B/n: randomize each arrival with equal probability; it values balanced inference rather than cumulative reward.
2. Bayesian explore-then-commit (ETC): random allocation for the first 25% of the horizon, then commit to the arm with the highest posterior expected spending. No further policy updates affect the committed action.
3. Epsilon-greedy: exploit the highest observed mean except on 10% of visits, where exploration selects a random arm.
4. UCB: maximize $\hat\mu_j+\sqrt{2\log(t+1)\tilde s_j^2/n_j}$, where the sample variance is shrunk toward a pooled variance using 20 pseudo-observations. The empirical-SE bonus is a practical heuristic for rare, variable dollars; it is **not** the classical bounded-reward UCB1 result and no theoretical logarithmic regret guarantee is claimed. See [Auer et al. (2002)](https://doi.org/10.1023/A:1013689704352).
5. Thompson sampling: independently sample posterior $p_j$ and $\lambda_j$ for each arm and choose the arm with largest sampled $p_jk/\lambda_j$. Observe the actual reward and update sufficient statistics. This follows the principle of probability matching, adapted to zero-inflated spend using the hurdle model. See [Russo et al. (2018)](https://arxiv.org/abs/1707.02038).

The "fixed experiment" baseline is deliberately not a tuned trading-style policy. It represents an organization continuing balanced randomized allocation throughout the evaluation window; if it deployed the identified winner after a short test, its welfare could differ (hence the additional ETC comparator).
"""),
code("""
from src.bandits import POLICIES, run_simulation
# Run the full stationary benchmark. The seed, batch size and horizon match the report.
runs,curves,allocation=run_simulation(cal,hold,R=1000,T=20000,batch=100,seed=936)
display(runs.groupby('policy')[['revenue','regret','best_arm_identified']].agg(['mean','std']).round(3))
"""),
md(r"""
## Evaluation metrics

Total realized revenue is $\sum_{t=1}^T Y_t$. Expected (pseudo-)regret is $\sum_t(\max_j\mu_{jt}-\mu_{A_t,t})$, where oracle means are the known empirical simulator means; the oracle is not shown to the algorithms. Unlike realized dollar differences, pseudo-regret isolates opportunity costs from reward noise and is nonnegative at each decision. Best-arm identification uses the final posterior mean recommendation for all policies except ETC, which preserves its committed decision. In the shift scenario this checks the best arm at the final time, not during the entire horizon.

A policy can earn more and still provide less reliable treatment-effect estimates: the objective of inference and the objective of reward maximization are different.
"""),
code("""
fig,axs=plt.subplots(1,2,figsize=(13,4.5))
for p,g in curves.groupby('policy',sort=False):
    axs[0].plot(g.customers,g.revenue,label=p)
    axs[1].plot(g.customers,g.regret,label=p)
axs[0].set(title='Mean cumulative gross revenue',xlabel='Simulated arrivals',ylabel='Dollars')
axs[1].set(title='Mean cumulative pseudo-regret',xlabel='Simulated arrivals',ylabel='Dollars')
axs[0].legend(fontsize=8);plt.tight_layout();plt.show()
fig,ax=plt.subplots()
ts=allocation[allocation.policy=='Thompson sampling']
for a,g in ts.groupby('arm',sort=False):
    ax.plot(g.customers,g.allocation*100,label=a)
ax.set(title='Thompson sampling · cumulative allocation',xlabel='Simulated arrivals',ylabel='Assigned traffic (%)')
ax.legend();plt.tight_layout();plt.show()
"""),
md("""
## Why share outcomes but not observations?

Each simulated arrival has independently sampled potential outcomes for all arms. Giving different policies the same simulated arrival vector is a variance-reduction device for comparing their performance; it does not permit them to observe other arms. The data cannot identify the joint potential-outcome distribution of real customers. The chosen independent coupling is merely a simulator design, and the associated paired Monte Carlo uncertainty is conditional on it.
""")
]
books['05_monte_carlo_evaluation']=[
md(r"""
# 05 · Monte Carlo comparisons and risk analysis

This project evaluates business outcomes at the level of complete independent simulation replicates rather than treating 125 million adaptive decisions as independent observations. Decisions inside a run are dependent because allocations depend on previous data. Comparing per-arrival rewards using a conventional unpaired test would therefore give misleadingly narrow uncertainty estimates.

For each policy $p$ and replicate $r$, define $D_r=R_{p,r}-R_{uniform,r}$. Estimate the mean paired revenue gain and construct 95% percentile intervals by resampling complete replicate IDs 4,000 times. The pairing preserves the common-reward design. The revenue lift is the ratio of mean revenues minus one, not the mean of replicate-level ratios. Regret reduction is $1-\bar G_p/\bar G_{uniform}$. These intervals describe finite Monte Carlo variation conditional on the held-out empirical environment, not uncertainty for contemporary customers or uncertainty in the original data-generating law.

The stationary scenario is the primary benchmark. Stress scenarios deliberately test whether conclusions persist when arm means are close or change. The largest observed improvement is not a guarantee that the winning policy will be best in a new environment. Pairwise intervals here are descriptive (not multiplicity-adjusted simultaneous intervals).
"""),
code(preamble),
code("""
from src.bandits import compare_policies
runs=result('policy_runs')
performance=compare_policies(runs)
display(performance[['scenario','policy','mean_revenue','mean_regret','revenue_lift','regret_reduction','paired_gain','gain_ci_low','gain_ci_high','revenue_p05','best_arm_accuracy']].round(4))
"""),
code("""
fig,axs=plt.subplots(1,3,figsize=(15,4.7),sharey=True)
for ax,(scenario,g) in zip(axs,performance.groupby('scenario',sort=False)):
    g=g[g.policy!='Uniform A/B/n']
    ax.errorbar(g.paired_gain,g.policy,xerr=[g.paired_gain-g.gain_ci_low,g.gain_ci_high-g.paired_gain],fmt='o',capsize=4,color='#0f766e')
    ax.axvline(0,color='grey',ls='--');ax.set(title=scenario,xlabel='Paired mean gain ($)')
fig.suptitle('Gain versus uniform allocation with 95% Monte Carlo intervals')
plt.tight_layout();plt.show()
"""),
md("""
## Downside risk and learning accuracy

Mean revenue alone can hide unfavorable outcomes. This project also computes the fifth percentile of realized revenue, across-run standard deviation and the fraction of paired replicates in which an adaptive policy earns more than uniform allocation. These are conditional risk diagnostics rather than financial VaR forecasts. In particular, a policy with high mean payoff but excessive lower-tail exposure may be unacceptable in practice, depending on the organization's risk tolerance.
"""),
code("""
g=runs[runs.scenario=='Stationary']
fig,ax=plt.subplots(figsize=(10,4.5))
pol=g.policy.unique()
ax.boxplot([g.loc[g.policy==p,'revenue'] for p in pol],tick_labels=pol,showfliers=False)
ax.set(ylabel='Total gross revenue ($)',title='Distribution across 1,000 stationary experiments')
ax.tick_params(axis='x',rotation=15);plt.tight_layout();plt.show()
s=performance[performance.scenario=='Stationary'].set_index('policy')
display(s[['mean_revenue','revenue_p05','revenue_sd','win_rate','best_arm_accuracy']].round(3))
"""),
md("""
## Interpretation of observed policy comparisons

In the primary stationary setting, Thompson sampling generates the highest mean cumulative revenue of the five specified policies and the lowest mean pseudo-regret. Uniform assignment deliberately allocates too much traffic to weaker treatments but can identify the best arm more reliably because it gathers balanced information. In the near-tie setting, the intervals for incremental revenues overlap zero: aggressive adaptation has little economic margin and the high variance of rare purchases dominates. In the shift setting, adaptive methods retain an advantage over uniform allocation, but the posterior does not reset after the regime change, so identification of the final best arm remains imperfect. This motivates future discounted or sliding-window policies rather than assuming a stationary bandit always wins.
""")
]
books['06_sequential_testing']=[
md(r"""
# 06 · Statistical reliability, multiplicity and optional stopping

This project investigates a second research question: can an experimentation system monitor data repeatedly without inflating false discoveries? A fixed-horizon p-value generally does not remain valid if a user examines it repeatedly and stops as soon as p < 0.05. Interim tests on accumulated observations are dependent; the independent-test formula $1-(1-\alpha)^m$ is therefore not the actual false-positive rate here.

We simulate binary purchases under the historical no-email conversion rate. For each of 10,000 independent experiments per scenario, two arms independently receive 2,000 new customers at each of ten planned looks (maximum 20,000 per arm). The z-test uses pooled conversion variance. The null has equal probabilities; two alternatives represent 25% and 50% relative conversion lift. Each method uses the same simulated data, so differences reflect the monitoring rule:

- Fixed horizon: test at the final look only (alpha = 0.05).
- Naive peeking: stop on the first ordinary p-value below 0.05.
- Bonferroni group-sequential: stop on the first ordinary p-value below 0.005. The union bound controls the probability of any false rejection across the ten prespecified looks, even when dependent, provided each fixed-look test is valid. With approximate z-tests, the guarantee is asymptotic; simulate to verify. This is a conservative finite-look alpha-spending rule, **not** a continuously always-valid p-value.

For more advanced methods, [Johari, Pekelis & Walsh (2015)](https://arxiv.org/abs/1512.04922) describe always-valid inference for A/B testing.
"""),
code(preamble),
code("""
from src.sequential import sequential_study,multiple_study
from src.inference import summarize
p0=summarize(d).loc[ARMS[0],'conversion_rate']
seq,curve=sequential_study(p0)
display(seq.round(4))
fig,ax=plt.subplots()
for method,g in curve[curve.scenario=='Null'].groupby('method',sort=False):
    ax.plot(g.n_per_arm,100*g.rate,marker='o',label=method)
ax.axhline(5,color='grey',ls='--',label='Nominal 5% threshold')
ax.set(title='Cumulative false rejection probability under the null',xlabel='Customers per arm',ylabel='False positive rate (%)')
ax.legend(fontsize=9);plt.tight_layout();plt.show()
"""),
md("""
## Power and stopping trade-offs

The rejection rate under a nonzero effect estimates statistical power. Naive monitoring may appear to improve power and sample efficiency, but it does so partly by violating the Type I error budget. The conservative correction protects reliability at the cost of power; this is not necessarily preferable to a fixed-horizon approach if early decisions have little value. Wilson intervals describe the binomial Monte Carlo uncertainty in rejection rates.

The calculation is for planned monitoring under **fixed randomization**, not adaptively assigned bandit data. Standard tests on adaptively collected observations may suffer additional selection and stopping biases, so a production bandit should retain a randomized holdout or use inference designed for adaptive assignment (e.g., propensity logging and suitable sequential methods).
"""),
code("""
fig,ax=plt.subplots(figsize=(10,4.5))
power=seq[seq.scenario!='Null'].pivot(index='scenario',columns='method',values='rate')
power.mul(100).plot.bar(ax=ax,rot=0,color=['#0f766e','#64748b','#b45309'])
ax.set(ylabel='Empirical power (%)',title='Power under genuine treatment effects')
ax.legend(fontsize=8);plt.tight_layout();plt.show()
"""),
md("""
## Testing several treatments against one control

In a separate simulation, all three arms have equal conversion probabilities and 20,000 customers. Two treatment contrasts share the same control. The family-wise error rate is the proportion of experiments where at least one null is rejected. Holm's method controls FWER; Benjamini–Hochberg targets FDR (which equals FWER under the global null but is not generally interchangeable). The experiment includes 10,000 replications. Because all nulls are true, no declaration should result from actual treatment differences.
"""),
code("""
multi=multiple_study(p0)
display(multi.round(4))
fig,ax=plt.subplots(figsize=(8,3.6))
ax.bar(multi.method,multi.fwer*100,color=['#b45309','#0f766e','#64748b'])
ax.axhline(5,color='black',ls='--')
ax.set(ylabel='Family-wise false rejection rate (%)',title='Two dependent contrasts under the global null')
plt.tight_layout();plt.show()
"""),
md("""
## Conclusions and next steps

This project separates valid inference from reward maximization. In the observed Monte Carlo study, repeatedly peeking substantially increases false rejections, whereas planned Bonferroni thresholds are conservative. In the adaptive reward simulator, Thompson sampling performs well when there are meaningful stationary differences, but its posterior is not a license to apply ordinary fixed-horizon p-values to adaptive samples. The recommended deployment design is a fixed randomized validation experiment followed by a guarded adaptive rollout with independent holdout, explicit decision rules, propensity logging, monitoring of data quality and economic downside, and new inference methods for sequential adaptive data.
""")
]
if __name__=='__main__':
    for name,cells in books.items():
        n=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
        path=ROOT/'notebooks'/f'{name}.ipynb'
        nb.write(n,path)
        print('Executing',path.name,flush=True)
        execute_notebook(n)
        nb.write(n,path)
