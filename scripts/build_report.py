"""Generate reproducible Quarto Markdown and interactive Plotly figures from result CSVs.

This script is deliberately kernel-free: Quarto renders the generated Markdown, while
all scientific computations are performed and tested in Python first.
"""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"report"
def read(name): return pd.read_csv(ROOT/"results"/(name+".csv"))
s=read("experiment_summary"); f=read("frequentist"); adj=read("adjusted"); pred=read("model_metrics")
bayes=read("bayesian"); posterior=read("posterior_draws"); split=read("split_summary")
p=read("policy_summary"); cur=read("learning_curves"); alloc=read("allocations"); runs=read("policy_runs")
seq=read("sequential"); multi=read("multiple_testing"); sequential=read("sequential_curves"); power=read("power")
meta=json.loads((ROOT/"results/metadata.json").read_text())
arms=s.arm.tolist()
policies=p.policy.unique().tolist()
palette=['#66788a','#0e817a','#626fb0','#c28b37','#b14d83']
pcolor=dict(zip(policies,palette)); acolor=dict(zip(arms,['#64748b','#0e817a','#626fb0']))
ts=p[(p.scenario=="Stationary")&(p.policy=="Thompson sampling")].iloc[0]
base=p[(p.scenario=="Stationary")&(p.policy=="Uniform A/B/n")].iloc[0]
null=seq[seq.scenario=="Null"].set_index("method")
first=True
bits=[]
def add(s): bits.append(s.strip()+"\n")
def raw(html): add("```{=html}\n"+html+"\n```")
def table(df):
    raw('<div class="table-wrap">'+df.to_html(index=False,classes="results",border=0,escape=True)+'</div>')
def chart(fig,caption,height=385):
    global first
    fig.update_layout(template='plotly_white',height=height,margin=dict(l=55,r=25,t=35,b=55),
        font=dict(family='system-ui, sans-serif',size=13,color='#273e4c'),paper_bgcolor='white',
        plot_bgcolor='white',legend=dict(orientation='h',yanchor='bottom',y=1.02,xanchor='left',x=0),
        hoverlabel=dict(bgcolor='white',font_size=13),autosize=True)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor='#e8eef0')
    html=fig.to_html(full_html=False,include_plotlyjs=False,config={'responsive':True,'displaylogo':False,'modeBarButtonsToRemove':['lasso2d','select2d']})
    raw('<div class="chart">'+html+'</div><div class="chart-caption">'+caption+'</div>')
def pct(x): return f"{100*x:.1f}%"
def money(x): return f"${x:,.2f}"
add(f"""---
title: "Beyond A/B Testing"
subtitle: "Statistical inference and adaptive experimentation for revenue optimization"
author: "Mahnoor Bukhari"
format:
  html:
    theme: cosmo
    css: style.css
    toc: true
    toc-depth: 2
    toc-location: left
    embed-resources: true
    html-math-method: mathml
    code-fold: true
    title-block-banner: false
    page-layout: article
    include-in-header:
      - text: |
          <script src="plotly.min.js"></script>
execute:
  enabled: false
---
""")
# Plotly script is local; Quarto embeds it in the rendered HTML.
(OUT/'plotly.min.js').write_text(get_plotlyjs(),encoding='utf-8')
add("""
## Executive findings

This project asks whether an organization can learn which marketing treatment works best while capturing more revenue than conventional balanced A/B/n allocation, and whether it can do so without confusing policy performance with valid statistical inference. It combines a genuine randomized three-arm retail experiment with Bayesian outcome modeling, five allocation policies, Monte Carlo stress tests and sequential hypothesis testing.

The primary historical endpoint is **gross spending per assigned customer** during the two weeks following campaign allocation. The separate sequential simulation evaluates cumulative reward and expected opportunity cost. All reported policy outcomes are simulated, conditional on empirical reward distributions; they are not evidence of actual bandit deployment.
""")
raw(f"""<div class="metric-grid">
<div class="metric"><strong>{meta['rows']:,}</strong><span>Real randomized customers</span></div>
<div class="metric"><strong>125M</strong><span>Simulated policy decisions across 3 scenarios</span></div>
<div class="metric"><strong>+{pct(ts.revenue_lift)}</strong><span>Thompson revenue lift · stationary benchmark</span></div>
<div class="metric"><strong>−{pct(ts.regret_reduction)}</strong><span>Stationary expected regret vs uniform allocation</span></div>
</div>""")
add(f"""
- **Historical experiment:** both email treatments generate positive, statistically supported gross-spending differences versus the no-email holdout after Holm correction.
- **Adaptive experimentation:** Thompson sampling earns {money(ts.mean_revenue)} per 20,000 simulated customers compared with {money(base.mean_revenue)} for uniform allocation; paired mean improvement {money(ts.paired_gain)} (95% Monte Carlo interval {money(ts.gain_ci_low)} to {money(ts.gain_ci_high)}).
- **Statistical reliability:** naive repeated monitoring produces a {pct(null.loc['Naive peeking','rate'])} false-positive rate under the no-effect scenario, versus {pct(null.loc['Bonferroni group sequential','rate'])} under a conservative preplanned correction. The latter sacrifices some power.
- **Limits:** near-tie gains are uncertain; shifted demand impairs identification. Results should not be generalized to new customer populations or interpreted as profit forecasts.
""")
add("""
## 1. Research design and empirical data

### A real three-arm randomized trial

Kevin Hillstrom's 2008 [MineThatData Email Analytics and Data Mining Challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) records 64,000 previous retail purchasers randomly assigned approximately equally to men's merchandise email, women's merchandise email or no email. Visit, conversion and spending were observed over two weeks. The original experiment is ideal for estimating average treatment contrasts: treatment assignment is randomized rather than inferred from an observational propensity model.

The raw file was validated by SHA-256 checksum, dimensions, completeness, treatment values and consistency checks. No post-treatment row filtering or deduplication was performed; there are no supplied customer IDs. The source spells a residential category inconsistently, corrected only by the loader. The customer purchase indicator is consistent with positive spend in this dataset. Product-line history flags do not measure customer gender.
""")
summary=s.copy()
summary['Purchase rate']=summary.conversion_rate.map(lambda x:f'{100*x:.3f}%')
summary['Visit rate']=summary.visit_rate.map(pct)
summary['Spend / customer']=summary.revenue_per_customer.map(money)
summary['Customers']=summary.n.map(lambda x:f'{x:,}')
summary['Purchases']=summary.conversions.map(lambda x:f'{x:,}')
table(summary.rename(columns={'arm':'Assignment'})[['Assignment','Customers','Purchases','Purchase rate','Visit rate','Spend / customer']])
fig=px.bar(s,x='arm',y='revenue_per_customer',color='arm',color_discrete_map=acolor,text_auto='.2f',labels={'arm':'Randomized assignment','revenue_per_customer':'Gross spending per customer ($)'})
fig.update_layout(showlegend=False);chart(fig,"Figure 1. Unadjusted historical means. Includes all randomized customers, even those with zero spending.")
add(f"""
Purchases are rare: {int(s.conversions.sum()):,} positive outcomes out of 64,000 ({pct(s.conversions.sum()/s.n.sum())}). The sample-ratio mismatch chi-square p-value is {meta['sample_ratio_p']:.3f}; the maximum absolute baseline standardized mean difference is {read('balance').smd.abs().max():.3f}. These diagnostics do not prove randomization quality, but provide no obvious indication of serious observed imbalance.

### Two distinct analysis tracks

The full trial is used for historical intention-to-treat inference. Separately, a seeded stratified 50/50 split creates 32,000 calibration and 32,000 holdout rows. Calibration estimates weak Bayesian priors and the logistic regression fit. Holdout data supports independent predictive validation and forms the fixed reward distributions for policy simulation. The historical and modeled results are not independent replications. The policy simulations condition on the fixed held-out sample and do not estimate a population sampling distribution.

The data has no email-cost, margin, unsubscribe, lifetime-value, repeated-order or online-feedback timing information. Revenue here is gross dollars, not net profit. The observed sample is old and limited to existing buyers.
""")
add(r"""
## 2. Fixed-horizon A/B/n inference

The primary estimand for campaign $j$ is the mean intention-to-treat revenue difference $\Delta_j=E[Y\mid A=j]-E[Y\mid A=0]$, where $Y$ is spending including zeros. For each email-versus-control comparison, $H_0:\Delta_j=0$ and $H_1:\Delta_j\ne 0$. The two-sided Welch statistic accommodates unequal variances:

$$t=\frac{\bar Y_j-\bar Y_0}{\sqrt{s_j^2/n_j+s_0^2/n_0}}.$$

Independent-arm nonparametric bootstrap (2,000 resamples) estimates 95% marginal confidence intervals. Resampling the zero/positive mixture exactly via binomial counts avoids allocating unnecessary zero-valued arrays. For conversion and visits, pooled two-proportion z-tests and approximate unpooled confidence intervals are calculated. Holm adjustment controls the family-wise error rate at 5% for the two primary contrasts even when their p-values are dependent through the shared control. Benjamini–Hochberg q-values are provided as exploratory results; they target FDR rather than FWER. The unadjusted intervals are not simultaneous.
""")
sp=f[f.outcome=='spend'].copy()
fig=go.Figure(go.Scatter(x=sp.difference,y=sp.arm,mode='markers',marker=dict(size=12,color='#087d78'),
    error_x=dict(type='data',symmetric=False,array=sp.ci_high-sp.difference,arrayminus=sp.difference-sp.ci_low,thickness=2,width=7),
    hovertemplate='%{y}<br>Difference $%{x:.3f}<extra></extra>'))
fig.add_vline(x=0,line_dash='dash',line_color='#64748b')
fig.update_layout(xaxis_title='Incremental gross spending / customer ($)',yaxis_title='')
chart(fig,'Figure 2. Treatment-minus-control differences and 95% marginal bootstrap intervals.',height=270)
ft=f.copy();ft['Outcome']=ft.outcome.map({'spend':'Revenue ($)','conversion':'Conversion (pp)','visit':'Visit (pp)'})
ft['Difference']=ft.apply(lambda x:f"${x.difference:.3f}" if x.outcome=='spend' else f"{x.difference*100:.3f}",axis=1)
ft['Relative lift']=ft.relative_lift.map(pct);ft['Holm p']=ft.holm_p.map(lambda x:f'{x:.3g}')
table(ft.rename(columns={'arm':'Treatment'})[['Outcome','Treatment','Difference','Relative lift','Holm p']])
add("""
Both email groups show positive primary effects relative to control. This is evidence of increased gross spending among assigned customers, not evidence that the men's email is statistically superior to the women's email: their direct contrast was not included in the primary family. A sensitivity analysis uses OLS with treatment indicators and pre-treatment predictors (including log past spend) and HC3 robust standard errors. Treatment estimates remain close to the unadjusted contrasts, consistent with the observed design balance.
""")
at=adj.copy();at['Effect ($)']=at.effect.map(lambda x:f'{x:.3f}');at['95% CI']=at.apply(lambda x:f'[{x.ci_low:.3f}, {x.ci_high:.3f}]',axis=1);at['p-value']=at.p_value.map(lambda x:f'{x:.3g}')
table(at.rename(columns={'term':'Treatment'})[['Treatment','Effect ($)','95% CI','p-value']])
add(r"""
### Prospective statistical power

For a binary conversion endpoint, the historical control rate is a planning value, and a prospective equal-allocation test targets 80% power. Cohen's $h=2\arcsin\sqrt{p_1}-2\arcsin\sqrt{p_0}$ transforms the probability contrast. To protect two planned primary comparisons conservatively, each uses alpha 0.025. The normal approximation estimates the minimum required customers per arm. This is not a retrospective power claim and does not estimate the sample size needed for a continuous spend outcome.
""")
fig=px.line(power,x=power.relative_lift*100,y='n_per_arm',markers=True,labels={'x':'Target relative conversion lift (%)','n_per_arm':'Required customers per arm'})
fig.update_traces(line_color='#0e817a');fig.update_yaxes(type='log');chart(fig,'Figure 3. Sample size is on a logarithmic scale. Rare conversions require large samples to detect small effects.')
add(r"""
## 3. Predictive model and Bayesian revenue

### Customer response model

Logistic regression estimates purchase propensity using only pre-treatment recency, historical spending, product-line indicators, customer history, channel and residential category, plus randomized campaign assignment. Standardization and one-hot encoding are fitted only on calibration data. No class weighting is applied because calibrated probabilities, not a threshold-optimized classifier, are desired. A prevalence-only predictor is the baseline.
""")
t=pred.copy()
for c in ['roc_auc','average_precision','brier','log_loss']: t[c]=t[c].map(lambda x:f'{x:.5f}')
table(t.rename(columns={'model':'Model','roc_auc':'ROC-AUC','average_precision':'Avg precision','brier':'Brier score','log_loss':'Log loss'}))
add("""
The classifier shows modest but meaningful ranking improvement; rare-event predictive performance is still limited. It is an exploratory predictive component, not a causal individualized treatment model, and it is not used to generate policy counterfactuals. The benchmark compares non-contextual policies to isolate the statistical learning problem.
""")
add(r"""
### A conjugate hurdle model

Spending is zero for almost all assigned customers and heavy right-skew among purchasers. A Gaussian likelihood on raw revenue would inadequately represent the probability mass at zero. This project uses $C\sim\mathrm{Bernoulli}(p)$ for purchase and $Y\mid C=1\sim\mathrm{Gamma}(k,\lambda)$ for positive dollar amounts (shape-rate convention), where $E[Y]=pk/\lambda$. The shape $k$ is a pooled moment estimate based on calibration positives. A Beta prior with total weight 10 is centered at the pooled purchase rate; the Gamma rate prior is centered so its expected conditional spend equals the calibration positive mean, with approximately two pseudo-purchases.

For $n$ allocations, $c$ purchases, and total reward $S$, the posterior updates are

$$p\mid\mathcal D\sim\mathrm{Beta}(a+c,b+n-c),\quad \lambda\mid\mathcal D\sim\mathrm{Gamma}(r+kc,s+S).$$

Draw $p$ and $\lambda$ independently conditional on data, and compute $\mu=pk/\lambda$ for 40,000 posterior draws per arm. The 95% credible intervals and superiority probabilities condition on the model and empirical prior, not on a frequentist significance test. The Gamma approximation is imperfect (the empirical data is bounded and may contain mixture structure), so policy evaluation draws from actual held-out rewards rather than its likelihood.
""")
fig=go.Figure()
for a in arms:
    fig.add_trace(go.Histogram(x=posterior[a],histnorm='probability density',opacity=.48,name=a,marker_color=acolor[a],nbinsx=70,hovertemplate='Mean spend $%{x:.2f}<br>Density %{y:.2f}<extra></extra>'))
fig.update_layout(barmode='overlay',xaxis_title='Expected spending per customer ($)',yaxis_title='Posterior density')
# Aggregate histogram bins before embedding to avoid serializing 120,000 draws.
fig=go.Figure()
for a in arms:
    density,edges=np.histogram(posterior[a],bins=np.linspace(.2,2.7,95),density=True)
    mids=(edges[:-1]+edges[1:])/2
    fig.add_trace(go.Scatter(x=mids,y=density,mode='lines',fill='tozeroy',name=a,line=dict(color=acolor[a],width=2),opacity=.75))
fig.update_layout(xaxis_title='Expected spending per customer ($)',yaxis_title='Posterior density')
chart(fig,'Figure 4. Posterior density estimates on holdout outcomes, with pooled calibration priors.')
bt=bayes.copy();bt['Mean']=bt.posterior_mean.map(money);bt['95% credible interval']=bt.apply(lambda x:f'[{money(x.ci_low)}, {money(x.ci_high)}]',axis=1);bt['P(best)']=bt.prob_best.map(pct);bt['P(gain > $0.10)']=bt.prob_gain_10c.map(lambda x:'—' if pd.isna(x) else pct(x))
table(bt.rename(columns={'arm':'Treatment'})[['Treatment','Mean','95% credible interval','P(best)','P(gain > $0.10)']])
add("""
## 4. Adaptive allocation benchmark

### Experimental environment

Each of the three original assignments is a bandit arm. A new simulated customer produces an independent potential reward sampled with replacement from the assigned arm's held-out empirical spend distribution. All policies share potential reward draws within each replicate for a paired comparison, but observe only selected rewards. Independent draws across arms are a simplifying coupling, not identified joint real-world counterfactuals. All policies update every 100 arrivals to approximate batch feedback, using identical initial allocations. The primary stationary benchmark runs 1,000 independent replicates per policy of 20,000 customers each. The two stress scenarios each use 250 replicates per policy of 10,000 customers.

| Policy | Allocation rule |
|---|---|
| Uniform A/B/n | Random allocation with equal probabilities; no exploitation during the horizon |
| Bayesian explore-then-commit | Randomize for the first 25%; select the highest posterior mean and commit |
| Epsilon-greedy | Choose the sample-mean leader; randomly explore 10% of the time |
| UCB | Choose the empirical mean plus a variance-shrunk exploration bonus |
| Thompson sampling | Choose the largest sampled hurdle-posterior mean |

The exploration rules are consistent with the principles described by Auer et al. and Russo et al. The UCB implementation uses an empirical standard-error bonus with variance shrinkage, not classical bounded-reward UCB1; no finite-time theoretical regret guarantee is claimed. The policies are fixed before the benchmark; no tuning is done on its outcomes.
""")
add(r"""
### Evaluation criteria

Cumulative realized gross revenue is $R_T=\sum_tY_t$. Cumulative pseudo-regret measures *expected* opportunity cost against an oracle that knows each simulator arm's empirical mean:

$$G_T=\sum_{t=1}^T\left(\max_j\mu_{jt}-\mu_{A_t,t}\right).$$

This avoids conflating the quality of allocation with chance purchase-size variation. Policy comparisons use the complete paired replicate, not millions of dependent per-decision observations. For each policy, 4,000 bootstrap draws of replicate IDs estimate a marginal 95% interval for mean revenue gain against uniform allocation. This interval quantifies Monte Carlo variation conditional on the empirical simulator and chosen coupling, not real-world population uncertainty. Relative revenue lift is the ratio of mean revenues minus one; regret reduction is one minus the ratio of mean regrets.
""")
c=cur[cur.scenario=='Stationary']
for metric,label in [('revenue','Cumulative gross revenue ($)'),('regret','Cumulative expected regret ($)')]:
    fig=px.line(c,x='customers',y=metric,color='policy',color_discrete_map=pcolor,labels={'customers':'Simulated customers',metric:label,'policy':'Policy'})
    chart(fig,f"Figure {5 if metric=='revenue' else 6}. Means over 1,000 independent stationary experiments; hover or toggle policies to compare.")
a=alloc[(alloc.scenario=='Stationary')&(alloc.policy=='Thompson sampling')]
fig=px.area(a,x='customers',y=a.allocation*100,color='arm',color_discrete_map=acolor,labels={'customers':'Simulated customers','y':'Cumulative allocation (%)','arm':'Arm'})
chart(fig,'Figure 7. Average cumulative traffic share for Thompson sampling. Uncertainty and rare rewards prevent instant concentration.')
stationary=p[p.scenario=='Stationary'].copy()
for col,label in [('mean_revenue','Mean revenue'),('mean_regret','Mean regret'),('revenue_p05','5th percentile revenue')]:
    stationary[label]=stationary[col].map(lambda x:f'${x:,.0f}')
for col,label in [('revenue_lift','Revenue lift'),('regret_reduction','Regret reduction'),('best_arm_accuracy','Best-arm ID')]:
    stationary[label]=stationary[col].map(pct)
table(stationary.rename(columns={'policy':'Policy'})[['Policy','Mean revenue','Revenue lift','Mean regret','Regret reduction','5th percentile revenue','Best-arm ID']])
add(f"""
In the primary scenario, Thompson sampling is the highest-revenue policy and reduces regret by {pct(ts.regret_reduction)} relative to uniform allocation. It earns more than the uniform comparator in {pct(ts.win_rate)} of paired runs. Its fifth-percentile cumulative revenue is {money(ts.revenue_p05)}, versus {money(base.revenue_p05)} for uniform allocation. However, uniform allocation correctly identifies the true best simulator arm in {pct(base.best_arm_accuracy)} of replicates, versus {pct(ts.best_arm_accuracy)} for Thompson sampling. Reward maximization is not equivalent to best-arm identification.
""")
add("""
### Robustness to weak effects and regime shifts

Near-tie mixes each arm with 75% rewards drawn from the pooled distribution, reducing arm mean gaps by 75%. Shift exchanges the men's and women's reward distributions halfway through the horizon. Both are hypothetical stress tests, not documented changes in the historical campaign. The same policies and hyperparameters are used rather than retuned for each scenario.
""")
q=p[p.policy!='Uniform A/B/n'].copy()
q['plus']=q.gain_ci_high-q.paired_gain;q['minus']=q.paired_gain-q.gain_ci_low
fig=px.scatter(q,x='paired_gain',y='policy',facet_col='scenario',error_x='plus',error_x_minus='minus',color='policy',color_discrete_map=pcolor,
    labels={'paired_gain':'Paired mean revenue gain ($)','policy':''})
fig.update_xaxes(matches=None);fig.update_layout(showlegend=False);fig.add_vline(x=0,line_dash='dash',line_color='#94a3b8')
fig.for_each_annotation(lambda a:a.update(text=a.text.split('=')[-1]))
chart(fig,'Figure 8. Marginal 95% paired bootstrap intervals. Each panel has its own dollar scale; stress horizons are half the stationary horizon.',height=385)
st=q[q.policy=='Thompson sampling'].copy()
st['Mean gain']=st.paired_gain.map(money);st['Revenue lift']=st.revenue_lift.map(pct);st['Regret reduction']=st.regret_reduction.map(pct);st['95% gain interval']=st.apply(lambda x:f'[{money(x.gain_ci_low)}, {money(x.gain_ci_high)}]',axis=1)
table(st.rename(columns={'scenario':'Scenario'})[['Scenario','Mean gain','Revenue lift','Regret reduction','95% gain interval']])
add("""
Near-tie gains are not distinguishable from zero at the marginal 95% level; the economic advantage of choosing the best arm is too small relative to reward variability. In the shifted environment, the adaptive policies improve cumulative revenue on average, but the stationary posterior retains outdated evidence. A future study should compare discounted posteriors, explicit change-point detection and contextual policies. These findings argue for a risk-aware staged rollout, not a universal policy winner.
""")
add(r"""
## 5. Sequential hypothesis testing and false discoveries

A conventional p-value is calculated for a fixed sample size. If experimenters inspect it repeatedly and stop as soon as it crosses 0.05, the actual probability of a false rejection generally exceeds 5%. The data at interim looks are nested and dependent, so the independent-test expression $1-(1-\alpha)^m$ is not used as the true rate.

This project simulates 10,000 independent experiments for each of three scenarios (global null, 25% relative conversion lift and 50% lift), anchored to the historical no-email purchase rate. At each of ten planned looks, both arms receive 2,000 new independent Bernoulli outcomes. At most 20,000 customers per arm are observed. Fixed-horizon testing inspects only the last look, naive monitoring tests at 0.05 each look, and Bonferroni group sequential tests at 0.005 each look. The last rule controls FWER by the union bound given valid fixed-look p-values; with the z-test the control is approximate. It is conservative, finite-look sequential testing, not a general continuously always-valid p-value. Wilson intervals quantify Monte Carlo uncertainty in rejection rates.
""")
q=sequential[sequential.scenario=='Null']
fig=px.line(q,x='n_per_arm',y=q.rate*100,color='method',markers=True,labels={'n_per_arm':'Customers per arm','y':'Cumulative false rejection (%)','method':'Monitoring rule'})
fig.add_hline(y=5,line_dash='dash',line_color='#64748b',annotation_text='Nominal 5%',annotation_position='bottom right')
chart(fig,'Figure 9. Empirical Type I error under no treatment effect. Repeated testing without correction inflates false positives.')
z=seq.copy();z['Rejection rate']=z.rate.map(pct);z['95% Wilson CI']=z.apply(lambda x:f'[{pct(x.ci_low)}, {pct(x.ci_high)}]',axis=1);z['Mean n / arm']=z.mean_n_per_arm.map(lambda x:f'{x:,.0f}')
table(z.rename(columns={'scenario':'True scenario','method':'Monitoring rule'})[['True scenario','Monitoring rule','Rejection rate','95% Wilson CI','Mean n / arm']])
add(f"""
Under the null, fixed-horizon testing rejects {pct(null.loc['Fixed horizon','rate'])} of experiments, naive peeking {pct(null.loc['Naive peeking','rate'])}, and Bonferroni monitoring {pct(null.loc['Bonferroni group sequential','rate'])}. The conservative rule reduces false positives relative to naive peeking by {pct(1-null.loc['Bonferroni group sequential','rate']/null.loc['Naive peeking','rate'])}, but it also reduces statistical power compared with an unadjusted monitoring rule. Apparent power gains from naive peeking are not valid gains at the original error budget. If the user needs true always-valid inference, a mixture sequential probability ratio test or other anytime-valid method should be considered instead (Johari et al.).

### Multiple treatment contrasts

A separate 10,000-run experiment with three equal-rate groups and shared control compares the probability of rejecting at least one true null across two contrasts. Holm provides family-wise protection; Benjamini–Hochberg is included for comparison because FDR equals FWER under the complete null (not in general).
""")
m=multi.copy();m['Family-wise error']=m.fwer.map(pct);m['95% Wilson CI']=m.apply(lambda x:f'[{pct(x.ci_low)}, {pct(x.ci_high)}]',axis=1)
table(m.rename(columns={'method':'Adjustment'})[['Adjustment','Family-wise error','95% Wilson CI']])
add("""
Importantly, these tests use fixed randomization and simulate optional stopping, not adaptive assignment. A production system must not apply conventional fixed-horizon z-tests to adaptively allocated outcomes without a valid adaptive-inference design. It should retain randomized control traffic or use methods explicitly justified for adaptive propensity scores.
""")
add("""
## 6. Conclusions and implementation recommendations

The real experiment establishes positive average spending effects of both emails relative to no email. The adaptive benchmark demonstrates how exploration–exploitation can extract more reward from a fixed experimental budget when arm differences are large and stable, while testing near ties and changes shows when the evidence weakens. The inference experiment quantifies the cost of unchecked monitoring and shows why hypothesis testing and optimization must be treated as separate design goals.

For a future real-world campaign:

1. Define a metric aligned with net incremental profit and guardrails for user experience, not gross spend alone.
2. Run a preregistered randomized evaluation with a fixed analysis plan, effect-size requirements and sample-size calculation.
3. Only then deploy adaptive allocation in guarded batches, retaining a randomized holdout and logging assignment propensities.
4. Monitor posterior calibration, delayed outcomes, model drift, subgroup effects and downside risk; roll back when guardrails fail.
5. Reassess the policy on fresh data and use inference specifically justified for adaptive sampling.

### Limitations

Historical data from 2008 represents prior buyers, not a contemporary population. Independent resampling ignores time dependence, contextual reward heterogeneity, interference and customer-level repeated exposure. The 50/50 split introduces empirical calibration uncertainty that is not propagated through the conditional bootstrap. The hurdle likelihood is misspecified if conditional positive rewards do not follow its Gamma shape. Stress scenarios are synthetic and the tested policies are illustrative rather than exhaustively optimized. Real deployment would require cost data, actual feedback delays, independent online evaluation and more sophisticated sequential inference. All simulated results depend on the stated seed, sample, horizon and policy parameters.

## References and reproducibility

- Hillstrom, K. (2008). [The MineThatData E-Mail Analytics and Data Mining Challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html). Original randomized experiment and field definitions.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6, 65–70. [Paper](https://www.jstor.org/stable/4615733).
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *JRSS B*, 57, 289–300. [DOI](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x).
- Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). Finite-time analysis of the multiarmed bandit problem. *Machine Learning*, 47, 235–256. [DOI](https://doi.org/10.1023/A:1013689704352).
- Russo, D., Van Roy, B., Kazerouni, A., Osband, I., & Wen, Z. (2018). A tutorial on Thompson sampling. *Foundations and Trends in Machine Learning*. [Preprint](https://arxiv.org/abs/1707.02038).
- Johari, R., Pekelis, L., & Walsh, D. J. (2015). Always valid inference: bringing sequential analysis to A/B testing. [Preprint](https://arxiv.org/abs/1512.04922).

All figures and results are generated by Python from the included analysis CSVs. The notebook series contains detailed derivations, executable cells, figures and interpretation. The reproducible pipeline is `python scripts/run_analysis.py`, followed by `python scripts/build_report.py` and `quarto render report/report.qmd`. The data provenance, assumptions and execution instructions are documented in the project README.
""")
(OUT/'report.qmd').write_text('\n'.join(bits),encoding='utf-8')
print('Generated',OUT/'report.qmd')
