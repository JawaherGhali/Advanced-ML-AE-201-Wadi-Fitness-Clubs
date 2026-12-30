# Generated from Wadi.ipynb. Run from the repository root.
import matplotlib
matplotlib.use('Agg')
def display(*items):
    for item in items:
        print(item)

# Cell 2
import os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import hashlib, urllib.request
SEED = 42
OUT = Path("results")
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"figure.figsize":(7,4),"savefig.bbox":"tight","savefig.dpi":150})

# Cell 3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

SEED = 42
OUT = Path("results")
OUT.mkdir(exist_ok=True)
URL = "https://raw.githubusercontent.com/SDAIAAcademy/ae-201/main/labs/capstone/gym_renewals.csv"
path = Path("wadi_renewals.csv")
if not path.exists():
    urllib.request.urlretrieve(URL,path)
assert hashlib.sha256(path.read_bytes()).hexdigest()=="f622bd67aa8b58bb8d6ac8dc464bf89e373f4bb75ae5647654dc29af8c19f5ad", "Dataset version changed"
raw=pd.read_csv(path,parse_dates=['period_end'])
print(raw.shape)
display(raw.drop(columns=['lapsed','member_lapse_rate','exit_survey_score']).head())

# Cell 4
raw.info()

# Cell 5
raw.columns

# Cell 7
# Check data types
raw.dtypes

# Cell 8
display(raw.isna().sum())

# Cell 9
display(raw.nunique())

# Cell 10
print(raw.duplicated().sum())

# Cell 11
quality = pd.DataFrame({"Data Type": raw.dtypes, "Missing Values": raw.isna().sum(), "Missing %": raw.isna().mean()*100, "Unique Values": raw.nunique()})
display(quality.round(2))
print("Columns with missing values:", quality.index[quality["Missing Values"] > 0].tolist())
print("Duplicate rows:", raw.duplicated().sum())

# Cell 12
print("Duplicate row IDs:", raw.row_id.duplicated().sum())
assert raw.row_id.is_unique and not raw.duplicated().any()
assert raw.period_end.notna().all() and raw.lapsed.isin([0,1]).all()
raw["month"] = raw.period_end.dt.to_period("M")
raw = raw.sort_values(["period_end", "row_id"]).reset_index(drop=True)

# Cell 14
SAFE=['club','plan','joined_channel','payment_method','tenure_months','visits_last_30d','visits_prev_30d','price_sar','complaints_90d']
LEAKS=['exit_survey_score','member_lapse_rate']

X=raw[SAFE].copy()
y=raw.lapsed.copy()
print(X.shape,y.shape)

# Cell 16
months = sorted(raw.month.unique())
cut = int(len(months)*0.8)
dev = raw[raw.month.isin(months[:cut])].copy().reset_index(drop=True)
test = raw[raw.month.isin(months[cut:])].copy().reset_index(drop=True)
print("Development months:", months[:cut])
print("Test months:", months[cut:])
print("Development:", dev.shape)
print("Test:", test.shape)

# Cell 18
display(pd.DataFrame({'count':dev.lapsed.value_counts(),'percent':100*dev.lapsed.value_counts(normalize=True)}))

# Cell 20
from sklearn.model_selection import TimeSeriesSplit

# Cell 21
dm=sorted(dev.month.unique())
splitter=TimeSeriesSplit(n_splits=4,gap=1)
folds=[(np.flatnonzero(dev.month.isin(np.array(dm)[a])),np.flatnonzero(dev.month.isin(np.array(dm)[v]))) for a,v in splitter.split(dm)]
for i,(a,v) in enumerate(folds):
    print(i+1,len(a),len(v),str(dev.iloc[a].month.max()),str(dev.iloc[v].month.min()),'member overlap',dev.iloc[v].member_id.isin(dev.iloc[a].member_id).mean())

# Cell 22
train_idx, val_idx = folds[-1]
X_train = dev.iloc[train_idx][SAFE]
X_val = dev.iloc[val_idx][SAFE]
y_train = dev.iloc[train_idx].lapsed
y_val = dev.iloc[val_idx].lapsed
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
display(pd.DataFrame({"Train": y_train.value_counts(normalize=True), "Validation": y_val.value_counts(normalize=True)}).mul(100).round(2))

# Cell 24
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss, log_loss, precision_recall_curve, confusion_matrix, ConfusionMatrixDisplay)
from sklearn.calibration import calibration_curve
COST, LOSS, SUCCESS, CAP = 25, 600, .25, .20
BREAK_EVEN = 1/6
MIN_EFFECT = 2.0  # Predefined SAR per membership improvement

# Cell 25
def actions(frame,scores,threshold):
    scores=np.asarray(scores); act=np.zeros(len(frame),dtype=bool)
    for month in frame.month.unique():
        idx=np.flatnonzero(frame.month.to_numpy()==month)
        order=idx[np.argsort(-scores[idx],kind='stable')]
        chosen=order[scores[order]>=threshold][:int(np.floor(CAP*len(idx)))]
        act[chosen]=True
    return act
def saving(y,a):
    return np.asarray(a)*(LOSS*SUCCESS*np.asarray(y)-COST)
def metrics(y,p,a):
    y=np.asarray(y); tn,fp,fn,tp=confusion_matrix(y,a,labels=[0,1]).ravel()
    return dict(AP=average_precision_score(y,p),AUC=roc_auc_score(y,p) if len(np.unique(y))>1 else np.nan,coverage=np.mean(a),recall=tp/max(1,tp+fn),precision=tp/max(1,tp+fp),FPR=fp/max(1,fp+tn),FP=int(fp),FN=int(fn),saving_per_row=saving(y,a).mean(),expected_cost=(LOSS*y-saving(y,a)).sum())
def rule(d): return -d.visits_last_30d.fillna(np.inf).to_numpy()

# Cell 26
base=[]
for i,(a,v) in enumerate(folds):
    d=dev.iloc[v]; y=d.lapsed
    for name,p,act in [('No action',np.full(len(d),dev.iloc[a].lapsed.mean()),np.zeros(len(d),bool)),('Low visits rule',rule(d),actions(d,rule(d),-5))]:
        # use finite rank scores for missing visits
        p=np.nan_to_num(p,neginf=-1e6)
        base.append(dict(model=name,fold=i+1,**metrics(y,p,act)))
base=pd.DataFrame(base); display(base)

# Cell 27
display(base.groupby('model')[['AP','AUC','recall','coverage','saving_per_row']].agg(['mean','std']))

# Cell 30
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

# Cell 31
print("Candidate inputs", SAFE)

# Cell 32
features = SAFE.copy()
exclude = [col for col in raw.columns if col not in features]
numeric_features = X_train[features].select_dtypes(include="number").columns.tolist()
categorical_features = [col for col in features if col not in numeric_features]
print("Excluded:", exclude)
print("Numeric:", numeric_features)
print("Categorical:", categorical_features)

# Cell 34
def pipeline(features,kind):
    cat=[x for x in features if x in ['club','plan','joined_channel','payment_method']]
    num=[x for x in features if x not in cat]
    steps=[('impute',SimpleImputer(strategy='median',add_indicator=True))]
    if kind=='linear': steps.append(('scale',StandardScaler()))
    prep=ColumnTransformer([('num',Pipeline(steps),num),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat)])
    model=LogisticRegression(C=.1,max_iter=1000,random_state=SEED) if kind=='linear' else HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,l2_regularization=2,random_state=SEED,early_stopping=False)
    return Pipeline([('prep',prep),('model',model)])

# Cell 35
preprocessor = pipeline(features, "linear").named_steps["prep"]
X_train_ready=preprocessor.fit_transform(X_train)
X_val_ready=preprocessor.transform(X_val)
print(X_train_ready.shape,X_val_ready.shape)

# Cell 36
X_encoded = pd.DataFrame(X_train_ready, columns=preprocessor.get_feature_names_out(), index=X_train.index)
display(X_train[features].head())
display(X_encoded.head())

# Cell 38
display(pd.crosstab(dev.lapsed,dev.exit_survey_score,dropna=False))

# Cell 39
one=dev[dev.member_id.map(dev.member_id.value_counts())==1]
print('Single-development-record members:',len(one),'aggregate equals own label:',(one.member_lapse_rate==one.lapsed).mean())
observed=dev.groupby('member_id').lapsed.transform('mean')
print('Aggregate matches development mean (rounded):',np.isclose(dev.member_lapse_rate,observed,atol=.00051).mean())

# Cell 40
def predict_folds(frame,features,kind):
    out=[]
    for i,(a,v) in enumerate(folds):
        model=pipeline(features,kind); model.fit(frame.iloc[a][features],frame.iloc[a].lapsed)
        d=frame.iloc[v].copy(); d['p']=model.predict_proba(d[features])[:,1]; d['fold']=i+1; out.append(d)
    return pd.concat(out).sort_index()

# Cell 41
audit=[]
for name,f in [('Both suspect fields',SAFE+LEAKS),('Remove exit survey',SAFE+['member_lapse_rate']),('Remove both',SAFE)]:
    d=predict_folds(dev,f,'linear'); scores=d.groupby('fold').apply(lambda z:roc_auc_score(z.lapsed,z.p))
    audit.append({'stage':name,'mean_AUC':scores.mean(),'std_AUC':scores.std()})
audit=pd.DataFrame(audit); audit['change']=audit.mean_AUC.diff(); display(audit); audit.to_csv(OUT/'leakage.csv',index=False)

# Cell 42
audit.set_index("stage").mean_AUC.plot(kind="bar", figsize=(8,4), ylim=(0,1), title="Leakage Audit — Validation ROC AUC")
plt.ylabel("Mean ROC AUC")
plt.xticks(rotation=15)
plt.close()

# Cell 43
leakage_features=LEAKS.copy()
assert not set(SAFE).intersection(leakage_features)

# Cell 45
model_linear=pipeline(SAFE,"linear")
model_linear.fit(X_train,y_train)
p_linear=model_linear.predict_proba(X_val)[:,1]
auc_linear=roc_auc_score(y_val,p_linear)
print("Last validation AUC",auc_linear)

# Cell 46
linear=predict_folds(dev,SAFE,'linear')
display(linear[['row_id','lapsed','p','fold']].head())

# Cell 48
model_tree=pipeline(SAFE,"tree")
model_tree.fit(X_train,y_train)
p_tree=model_tree.predict_proba(X_val)[:,1]
auc_tree=roc_auc_score(y_val,p_tree)
print("Last validation AUC",auc_tree)

# Cell 49
tree=predict_folds(dev,SAFE,'tree')
assert linear.row_id.equals(tree.row_id)
display(tree[['row_id','lapsed','p','fold']].head())

# Cell 51
rows=[]
for name,d in [('Logistic regression',linear),('Gradient boosting',tree)]:
    for i,z in d.groupby('fold'):
        rows.append(dict(model=name,fold=i,**metrics(z.lapsed,z.p,actions(z,z.p,BREAK_EVEN))))
comparison=pd.concat([base,pd.DataFrame(rows)],ignore_index=True)
summary=comparison.groupby('model')[['AP','AUC','saving_per_row']].agg(['mean','std']); display(summary); comparison.to_csv(OUT/'fold_metrics.csv',index=False)

# Cell 52
print('Highest mean AP:',comparison.groupby('model').AP.mean().idxmax())

# Cell 53
comparison.groupby("model")[["AP", "AUC"]].mean().plot(kind="bar", figsize=(8,4), ylim=(0,1))
plt.ylabel("Mean validation score")
plt.xticks(rotation=15)
plt.close()

# Cell 55
plt.figure();
for name,d in [('Linear',linear),('Trees',tree)]:
    pr,re,_=precision_recall_curve(d.lapsed,d.p); plt.plot(re,pr,label=name)
plt.axhline(linear.lapsed.mean(),linestyle='--',label='Prevalence'); plt.xlabel('Recall'); plt.ylabel('Precision'); plt.legend(); plt.savefig(OUT/'precision_recall.png'); plt.close()

# Cell 57
plt.figure(); plt.plot([0,1],[0,1],'--',label='Perfect calibration')
for name,d in [('Linear',linear),('Trees',tree)]:
    frac,mean=calibration_curve(d.lapsed,d.p,n_bins=10,strategy='quantile'); plt.plot(mean,frac,'o-',label=name)
plt.xlabel('Predicted probability'); plt.ylabel('Observed frequency'); plt.legend(); plt.savefig(OUT/'calibration.png'); plt.close()

# Cell 58
for name,d in [('Linear',linear),('Trees',tree)]:
    print(name,'Brier',brier_score_loss(d.lapsed,d.p),'log loss',log_loss(d.lapsed,d.p))

# Cell 61
def choose_threshold(d):
    rows=[]
    for t in np.r_[BREAK_EVEN,np.linspace(.18,.95,40),1.01]:
        a=actions(d,d.p,t); rows.append(dict(threshold=t,coverage=a.mean(),saving=saving(d.lapsed,a).mean()))
    table=pd.DataFrame(rows); best=table.sort_values(['saving','threshold'],ascending=[False,False]).iloc[0]
    return float(best.threshold),table
lt,lc=choose_threshold(linear); tt,tc=choose_threshold(tree)
print('Linear threshold',lt,'Trees threshold',tt)
display(lc.sort_values('saving',ascending=False).head())

lc.to_csv(OUT/'linear_thresholds.csv',index=False)
tc.to_csv(OUT/'tree_thresholds.csv',index=False)

# Cell 62
plt.figure(); plt.plot(lc.threshold,lc.saving,label='Linear'); plt.plot(tc.threshold,tc.saving,label='Trees'); plt.xlabel('Threshold'); plt.ylabel('Expected SAR saved per row'); plt.legend(); plt.savefig(OUT/'threshold.png'); plt.close()

# Cell 63
for name,d,t in [('Linear',linear,lt),('Trees',tree,tt)]:
    print(name,metrics(d.lapsed,d.p,actions(d,d.p,t)))

# Cell 64
ConfusionMatrixDisplay.from_predictions(linear.lapsed, actions(linear, linear.p, lt))
plt.title("Logistic regression — selected policy")
plt.close()

# Cell 67
def slices(d,t):
    d=d.copy(); d['act']=actions(d,d.p,t); rows=[]
    for name,z in d.groupby('plan',dropna=False):
        rows.append(dict(plan=name,n=len(z),positives=int(z.lapsed.sum()),rate=z.lapsed.mean(),**metrics(z.lapsed,z.p,z.act)))
    return pd.DataFrame(rows).set_index('plan')
s0=slices(linear,lt); display(s0)
assert len(s0)>=3

# Cell 68
weak=s0[s0.positives>=20].recall.idxmin(); print('Weakest plan:',weak)
weakrows=linear[linear.plan==weak]; pos=weakrows.lapsed.eq(1).to_numpy(); acts=actions(linear,linear.p,lt)[linear.plan.eq(weak).to_numpy()]
# Wilson interval for descriptive recall (independence approximation).
npos=pos.sum(); r=acts[pos].mean(); z=1.96; den=1+z*z/npos; center=(r+z*z/(2*npos))/den; half=z*np.sqrt(r*(1-r)/npos+z*z/(4*npos*npos))/den
print('Recall interval (approx.):',center-half,center+half)
display(linear.groupby('plan')[['visits_last_30d','visits_prev_30d','complaints_90d','p','lapsed']].mean())
display(linear.groupby('plan')[[x for x in SAFE if x!='plan']].apply(lambda x:x.isna().mean()))

# Cell 69
tree_before=slices(tree,tt)
weak_tree=tree_before[tree_before.positives>=20].recall.idxmin()
print('Weakest tree plan:',weak_tree)
display(tree.groupby('plan')[['visits_last_30d','visits_prev_30d','p','lapsed']].mean())

# Cell 72
def add_feature(d):
    d=d.copy(); d['visit_decline']=d.visits_prev_30d-d.visits_last_30d; return d
F2=SAFE+['visit_decline']; improved=predict_folds(add_feature(dev),F2,'tree'); it,ic=choose_threshold(improved)
s_tree=slices(tree,tt); s_new=slices(improved,it)
effect=s_tree[['n','recall','FPR','AP','saving_per_row']].join(s_new[['recall','FPR','AP','saving_per_row']],rsuffix='_new'); effect['recall_change']=effect.recall_new-effect.recall; display(effect); print('Largest recall change downward:',effect.recall_change.min()); effect.to_csv(OUT/'slices_change.csv')
print('Weak linear slice before:',s0.loc[weak,'recall'],'after tree feature:',s_new.loc[weak,'recall'])

# Cell 73
print('Weakest tree plan recall change:',effect.loc[weak_tree,'recall_change'])
s0.to_csv(OUT/'linear_slices.csv')
s_tree.to_csv(OUT/'tree_slices.csv')
s_new.to_csv(OUT/'changed_slices.csv')
for name,d,t in [('linear',linear,lt),('tree',tree,tt),('changed',improved,it)]:
    print(name,t,metrics(d.lapsed,d.p,actions(d,d.p,t)))
demo_threshold=0.50
print('Live validation example',metrics(linear.lapsed,linear.p,actions(linear,linear.p,demo_threshold)))

# Cell 76
def paired(d1,t1,d2,t2):
    assert d1.row_id.equals(d2.row_id)
    delta=saving(d2.lapsed,actions(d2,d2.p,t2))-saving(d1.lapsed,actions(d1,d1.p,t1))
    g=pd.DataFrame({'member':d1.member_id.to_numpy(),'delta':delta}).groupby('member').delta.agg(['sum','count']).to_numpy()
    local=np.random.default_rng(SEED); draws=[]
    for _ in range(3000):
        sample=g[local.integers(0,len(g),len(g))]; draws.append(sample[:,0].sum()/sample[:,1].sum())
    lo,hi=np.quantile(draws,[.025,.975]); adj=np.quantile(draws,[.0125,.9875]); return dict(effect=delta.mean(),lo95=lo,hi95=hi,adjusted_lower=adj[0],adjusted_upper=adj[1])
ci=pd.DataFrame([dict(model='tree',**paired(linear,lt,tree,tt)),dict(model='improved',**paired(linear,lt,improved,it))]); display(ci); ci.to_csv(OUT/'paired.csv',index=False)
qualified=ci[ci.adjusted_lower>MIN_EFFECT]
selected='linear' if qualified.empty else qualified.sort_values('effect').iloc[-1].model
print('Verdict:',selected,'(keep linear if no challenger clears the minimum)')
kind,features,threshold={'linear':('linear',SAFE,lt),'tree':('tree',SAFE,tt),'improved':('tree',F2,it)}[selected]
print('Frozen policy:',kind,features,threshold)

# Cell 79
import json
fit=add_feature(dev[dev.month<dm[-1]])
final=add_feature(test); model=pipeline(features,kind); model.fit(fit[features],fit.lapsed)
final['p']=model.predict_proba(final[features])[:,1]; a=actions(final,final.p,threshold)
result=metrics(final.lapsed,final.p,a); result.update(Brier=brier_score_loss(final.lapsed,final.p),threshold=threshold,model=selected,n=len(final),total_expected_saving=float(saving(final.lapsed,a).sum()))
print(json.dumps(result,indent=2)); print('Confusion matrix:'); print(confusion_matrix(final.lapsed,a,labels=[0,1])); display(slices(final,threshold))
(OUT/'final.json').write_text(json.dumps(result,indent=2)); slices(final,threshold).to_csv(OUT/'test_slices.csv')

# Cell 82
# Produce evidence and a populated report after execution.
import sys, sklearn, matplotlib
import hashlib
from datetime import datetime, timezone
log={'utc':datetime.now(timezone.utc).isoformat(),'seed':SEED,'data_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'matplotlib':matplotlib.__version__,'test_months':[str(x) for x in months[cut:]],'features':features,'result':result}
(OUT/'run_log.json').write_text(json.dumps(log,indent=2))
