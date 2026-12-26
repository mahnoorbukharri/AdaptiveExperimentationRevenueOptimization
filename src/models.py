"""Predictive validation and covariate-adjusted randomized treatment effects."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss
from .data import FEATURES

def adjusted_effects(d):
    # Linear outcome model and heteroskedasticity-robust SE. The randomized treatment
    # coefficients estimate adjusted intention-to-treat spend differences.
    fit=smf.ols('spend ~ C(arm, Treatment(reference="No E-Mail")) + recency + np.log1p(history) + mens + womens + newbie + C(zip_code) + C(channel)',data=d).fit(cov_type="HC3")
    rows=[]
    for key in fit.params.index:
        if 'C(arm,' in key:
            ci=fit.conf_int().loc[key]
            rows.append(dict(term=key.split('[T.')[-1].rstrip(']'),effect=fit.params[key],
                se=fit.bse[key],ci_low=ci.iloc[0],ci_high=ci.iloc[1],p_value=fit.pvalues[key]))
    return pd.DataFrame(rows)

def predictive_model(cal,hold):
    numeric=["recency","history","mens","womens","newbie"]
    cat=["zip_code","channel","segment"]
    pre=ColumnTransformer([("numeric",StandardScaler(),numeric),("category",OneHotEncoder(handle_unknown="ignore"),cat)])
    # No class weighting: estimated probabilities should be calibrated for rare purchase events.
    model=make_pipeline(pre,LogisticRegression(max_iter=1000))
    columns=FEATURES+["segment"]
    model.fit(cal[columns],cal.conversion)
    p=model.predict_proba(hold[columns])[:,1]
    base=np.repeat(cal.conversion.mean(),len(hold))
    rows=[]
    for label,pred in [("Prevalence baseline",base),("Logistic regression",p)]:
        rows.append(dict(model=label,roc_auc=roc_auc_score(hold.conversion,pred),
          average_precision=average_precision_score(hold.conversion,pred),
          brier=brier_score_loss(hold.conversion,pred),log_loss=log_loss(hold.conversion,pred)))
    bins=pd.DataFrame({"predicted":p,"actual":hold.conversion.to_numpy()})
    bins["bin"]=pd.qcut(bins.predicted,10,duplicates="drop")
    calibration=bins.groupby("bin",observed=True).agg(predicted=("predicted","mean"),actual=("actual","mean"),n=("actual","size")).reset_index(drop=True)
    return pd.DataFrame(rows), calibration
