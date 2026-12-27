"""CCS3 | Model A v5.2 | Python 3.10+ | 单文件，离线运行

只重新检验，不训练：把本文件和 v5 同次运行的两张 predictions CSV 放在一起，执行
    py -I 04_model_A_v5_2.py --stats-only
也可在命令末尾指定 v5 输出文件夹。此模式只写新的检验表及说明。
完整训练：把本脚本和 master_trial.csv、master_participant.csv 放在同一个文件夹。
Windows 命令：
    py -I 04_model_A_v5_2.py
也可以直接指定数据文件夹：
    py -I 04_model_A_v5_2.py "D:/CCS3/data"
如缺少依赖：
    py -m pip install numpy pandas scipy scikit-learn threadpoolctl

兼容说明：自动检测 LogisticRegression 的参数，支持 alpha 时传入 1/C。
配置及结果仍按原 C 值记录，方便和前一版核对。Ridge 参数保持原样。
A16 为修订后的 A/B/C 共同基准。A10 为原始对照。其余比较为探索性。
主要指标为最终信心 MAE（百分点）。次要指标为最终正确性的 Brier 分数。
所有预测都来自外层留一被试验证。超参数在其余被试上用内层留一验证选择。
输出到数据目录下按时间命名的新文件夹，先看 summary.csv 和 comparisons.csv。
每个模型单独报告，不用测试折结果自动挑选“最佳模型”。
"""
import argparse
import hashlib
import json
import platform
from datetime import datetime
from itertools import combinations, product
from time import perf_counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import wilcoxon
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ID = 'participant_id'
KEY = [ID, 'item_id', 'trial_order', 'condition']
P = ['ai_trust', 'perceived_ai_accuracy_pct', 'ai_verification_frequency_ord',
     'ai_usage_frequency_ord', 'expected_accuracy_pct', 'english_reading']
BEH = ['yes','initial_confidence','log_rt','log_read','log_review','evidence_word_count',
       'agree','disagree','trial_order','conf_agree','conf_disagree']
PRIOR = ['trust_score'] + P[2:]
MODELS = {
    'A16': BEH + PRIOR,
    'A10': [x for x in BEH[:8] if x != 'log_read'] + PRIOR[:3],
    'A14': BEH + PRIOR[:3],
    'A11': BEH,
}
GRID = {'confidence':[.01,.1,1,10,100,1000], 'accuracy':[.01,.1,1,10]}
SEED = 20261221
# The new prior-by-disagreement interactions are in the prior penalty group.
PRIOR_X = ['trust_disagree', 'verification_disagree']
BEH_X = ['conf_review', 'order_disagree']
MODELS['A18'] = MODELS['A16'] + PRIOR_X
MODELS['A20'] = MODELS['A18'] + BEH_X
BLOCK = [.01, 10., 100., 1000.]
STATES = ['no_ai', 'agree', 'disagree']
WEIGHTS = np.array([0., .25, .5, .75, 1.])
TREES = 200
MIN_LEAF = 8
BOOT = 5000


def require(test, message):
    if not test:
        raise ValueError(message)

def read_tables(root):
    paths = [root / ('master_'+x+'.csv') for x in ('trial','participant')]
    for path in paths:
        require(path.is_file() and not path.is_symlink(), f'Need a local regular file: {path}')
    t, p = [pd.read_csv(x,encoding='utf-8-sig',compression=None) for x in paths]
    required = KEY + ['initial_answer','initial_rt_s','stage1_reading_s','stage2_review_s',
        'initial_confidence','evidence_word_count','ai_answer','ai_agreement_state',
        'both_stages_valid','final_confidence','final_accuracy','eligible_h3_confidence',
        'eligible_h3_accuracy','final_answer','gold_answer']
    for frame,cols in [(t,required),(p,[ID]+P)]:
        require(set(cols)<=set(frame), f'Missing columns: {set(cols)-set(frame)}')
        require(frame[ID].astype(str).str.fullmatch(r'[0-9]+').all(),'Invalid participant ID')
    require(t.item_id.astype(str).str.fullmatch(r'[A-Za-z0-9_-]+').all() and
            t.item_id.notna().all(),'Invalid item ID')
    for key in ['trial_order','item_id']:
        require(not t.duplicated([ID,key]).any(),f'Duplicate participant + {key}')
    require(not p[ID].duplicated().any() and set(t[ID])<=set(p[ID]),'Check survey IDs')
    # All five priors come from the participant table. Cross-check trial copies.
    survey = p.set_index(ID)
    for col in P:
        x = t[ID].map(survey[col])
        if col in t:
            require(np.allclose(t[col],x,rtol=0,atol=1e-10,equal_nan=True), f'Survey conflict: {col}')
        t[col] = x
    for col in ['both_stages_valid','eligible_h3_confidence','eligible_h3_accuracy']:
        flags = t[col].astype(str).str.strip().str.lower().map({'true':True,'false':False,'1':True,'0':False})
        require(flags.notna().all(),f'Bad flag: {col}')
        t[col] = flags
    for target in GRID:
        expected = t.both_stages_valid & t['final_'+target].notna()
        require(t['eligible_h3_'+target].equals(expected), f'Check eligibility: {target}')
    d = t.loc[t.eligible_h3_confidence | t.eligible_h3_accuracy].copy()
    require(d.condition.isin(['Correct','Incorrect','NoAI']).all(),'Invalid condition')
    for col in ['initial_answer','final_answer','gold_answer']:
        require(d[col].isin(['Y','N']).all(),f'Invalid {col}')
    # Gold and correctness are audit-only, excluded from every feature list.
    valid = d.eligible_h3_accuracy
    require(d.loc[valid,'final_accuracy'].eq((d.final_answer==d.gold_answer)[valid].astype(int)).all(),
            'Final accuracy does not match responses')
    ai = d.condition.ne('NoAI')
    require(d.loc[ai,'ai_answer'].isin(['Y','N']).all() and
            (d.loc[ai,'ai_answer'].eq(d.loc[ai,'gold_answer'])==d.loc[ai,'condition'].eq('Correct')).all(),
            'AI answer / condition mismatch')
    states = np.where(~ai,'no_ai',np.where(d.ai_answer==d.initial_answer,'agree','disagree'))
    require((d.ai_agreement_state==states).all(),'Agreement coding mismatch')
    for col,lo,hi in zip(P+['trial_order','initial_confidence'],[1,50,0,0,0,1,1,.5],[7,100,4,4,100,7,12,1]):
        require(d[col].between(lo,hi).all(),f'Missing or out of range: {col}')
    require(d.loc[d.eligible_h3_confidence,'final_confidence'].between(.5,1).all(),'Bad confidence scale')
    for src,dst in [('initial_rt_s','log_rt'),('stage1_reading_s','log_read'),('stage2_review_s','log_review')]:
        v = d[src].dropna() if dst=='log_rt' else d[src]
        require((np.isfinite(v)&(v>0)).all(),f'Invalid {src}')
        d[dst] = np.log(d[src])
    require((d.evidence_word_count>0).all(),'Invalid evidence length')
    d['yes'] = (d.initial_answer=='Y').astype(int)
    d['trust_score'] = ((d.ai_trust-1)/6+(d.perceived_ai_accuracy_pct-50)/50)/2
    for s in ['agree','disagree']:
        d[s] = (d.ai_agreement_state==s).astype(int)
        d['conf_'+s] = (d.initial_confidence-.75)*d[s]
    # Fixed reference points. No moments estimated across test participants.
    d['trust_disagree'] = (d.trust_score - .5) * d.disagree
    d['verification_disagree'] = (d.ai_verification_frequency_ord - 2) * d.disagree
    d['conf_review'] = (d.initial_confidence - .75) * (d.log_review - np.log(10.))
    d['order_disagree'] = (d.trial_order - 6.5) * d.disagree
    require(np.isfinite(d[MODELS['A20']].drop(columns='log_rt').to_numpy(float)).all(),
            'Non-finite model input')
    require(d.trial_order.mod(1).eq(0).all(), 'Trial order must be an integer')
    require(d.loc[~ai, 'ai_answer'].isna().all(), 'Unexpected advice on a No-AI trial')
    if {'stage1_quality_pass', 'stage2_quality_pass'} <= set(t):
        both = []
        for col in ['stage1_quality_pass','stage2_quality_pass']:
            flag = t[col].astype(str).str.strip().str.lower().map({'true':True,'false':False,'1':True,'0':False})
            require(flag.notna().all(), f'Bad flag: {col}')
            both.append(flag)
        require((both[0] & both[1]).equals(t.both_stages_valid), 'Stage quality flag mismatch')
    return d,paths

def transform(X,train,test):
    # Only RT may be missing. Fit preprocessing once per split, before trying penalties.
    fit = X[train].copy()
    other = X[test].copy()
    if np.isnan(fit).any() or np.isnan(other).any():
        med = np.nanmedian(fit,axis=0)
        require(np.isfinite(med).all(),'No training median for a feature')
        fit = np.where(np.isnan(fit),med,fit)
        other = np.where(np.isnan(other),med,other)
    scaler = StandardScaler().fit(fit)
    return scaler.transform(fit), scaler.transform(other)

# Query the actual installed estimator once. This works even if C is removed.
# Keep the tuning grid in the original C order to preserve tie breaking.
LOGISTIC_USES_ALPHA = "alpha" in LogisticRegression().get_params(deep=False)
LOGISTIC_PARAM = "alpha" if LOGISTIC_USES_ALPHA else "C"


def estimator(binary,pen):
    if binary:
        c = float(pen)
        require(np.isfinite(c) and c > 0, 'Logistic C must be finite and positive')
        if LOGISTIC_USES_ALPHA:
            return LogisticRegression(alpha=1.0 / c, solver='lbfgs', max_iter=5000)
        return LogisticRegression(C=c, solver='lbfgs', max_iter=5000)
    return Ridge(alpha=pen)

def predict(model,x,binary):
    return model.predict_proba(x)[:,1] if binary else model.predict(x)

def standard_loso(df,target,name,cols,folds,coefficients):
    binary = target=='accuracy'
    params = GRID[target]
    X,y,g = df[cols].to_numpy(float),df.y.to_numpy(float),df[ID].to_numpy()
    ids = np.unique(g)
    require(len(ids)>=3,'Need >=3 participants')
    errors = np.zeros((len(ids),len(params)))
    print(f'{target} {name} | {len(ids)} outer folds, tuning ...',flush=True)
    # For outer i, validation j and outer j, validation i the training set
    # is identical. Fit once, keep the two validation losses separate.
    for i,j in combinations(range(len(ids)),2):
        test = (g==ids[i]) | (g==ids[j])
        train = ~test
        if binary:
            require(np.unique(y[train]).size==2,'Single-class inner training fold')
        a,b = transform(X,train,test)
        val_j = g[test]==ids[j]
        for k,pen in enumerate(params):
            pred = predict(estimator(binary,pen).fit(a,y[train]),b,binary)
            loss = (pred-y[test])**2 if binary else abs(pred.clip(.5,1)-y[test])
            errors[i,k] += loss[val_j].sum()
            errors[j,k] += loss[~val_j].sum()
    oof = np.full(len(df),np.nan)
    chosen = []
    for i,pid in enumerate(ids):
        test = g==pid
        a,b = transform(X,~test,test)
        k = int(errors[i].argmin())
        pen = params[k]
        chosen.append(pen)
        m = estimator(binary,pen).fit(a,y[~test])
        oof[test] = predict(m,b,binary)
        folds.append(dict(target=target,model=name,held_out=pid,n_train=int((~test).sum()),
            n_test=int(test.sum()),parameter='C' if binary else 'alpha',value=pen,
            inner_loss=errors[i,k]/(~test).sum() * (1 if binary else 100),features=','.join(cols)))
    require(np.isfinite(oof).all(),'Incomplete predictions')
    # Descriptive refit. Never used to score or select a model.
    all_rows = np.ones(len(y),bool)
    z,_ = transform(X,all_rows,all_rows)
    penalty = float(pd.Series(chosen).mode().iloc[0])
    weights = estimator(binary,penalty).fit(z,y).coef_.ravel()*(1 if binary else 100)
    for col,w in zip(cols,weights):
        coefficients.append(dict(target=target,model=name,feature=col,penalty=penalty,
            standardized_coefficient=w,unit='log_odds' if binary else 'percentage_points'))
    return oof

def ridge_path(train,test,y,diag):
    # Batched exact solution of the ridge equations for both final and change scores.
    center = train.mean(0)
    x = train-center
    gram = x.T@x
    systems = np.broadcast_to(gram,(len(diag),)+gram.shape).copy()
    i = np.arange(x.shape[1])
    systems[:,i,i] += diag
    weights = np.linalg.solve(systems,np.broadcast_to(x.T@(y-y.mean(0)),(len(diag),x.shape[1],2)))
    return ((test-center)@weights+y.mean(0)).transpose(1,0,2)

def forest_delta(train,test,delta):
    # Fixed hyperparameters. Each tree gives equal mass to all training rows
    # sharing a leaf with a test row. Take the median of the pooled distribution.
    forest = ExtraTreesRegressor(n_estimators=TREES,min_samples_leaf=MIN_LEAF,
              max_features=1.0,random_state=SEED,n_jobs=1).fit(train,delta)
    leaves = forest.apply(train)
    query = forest.apply(test)
    order = np.argsort(delta)
    result = []
    for q in query:
        match = (leaves==q)
        weights = (match/match.sum(axis=0)).mean(axis=1)
        ix = np.searchsorted(np.cumsum(weights[order]),.5)
        result.append(delta[order[ix]])
    return np.array(result)

def block_loso(df, name, folds):
    """Tune separate ridge penalties for behaviour and priors.

    The A16 change model also tunes a weight on the predicted change for
    each agreement state. Its MAE objective separates by state for fixed
    penalties, so minimising each state loss equals a joint grid search.
    """
    cols = MODELS[name]
    x = df[cols].to_numpy(float)
    g = df[ID].to_numpy()
    ids = np.unique(g)
    y = df.y.to_numpy(float)
    initial = df.initial_confidence.to_numpy(float)
    state = df.ai_agreement_state.to_numpy()
    response = np.column_stack((y, y - initial))
    params = list(product(BLOCK, repeat=2))
    diag = np.array([[p if col in PRIOR + PRIOR_X else b for col in cols] for b,p in params])
    scores = np.zeros((len(ids),len(params)))
    adaptive = name == 'A16'
    by_state = np.zeros((len(ids),len(params),len(STATES),len(WEIGHTS)))
    print(f'confidence {name}_block | tuning group penalties', flush=True)
    for i,j in combinations(range(len(ids)),2):
        test = (g == ids[i]) | (g == ids[j])
        tr,te = transform(x,~test,test)
        path = ridge_path(tr,te,response[~test],diag)
        loss = abs(path[:,:,0].clip(.5,1) - y[test,None])
        if adaptive:
            cand = initial[test,None,None] + path[:,:,1,None] * WEIGHTS
            change_loss = abs(cand.clip(.5,1) - y[test,None,None])
        for outer,val in [(i,j),(j,i)]:
            use = g[test] == ids[val]
            scores[outer] += loss[use].sum(0)
            if adaptive:
                for k,st in enumerate(STATES):
                    by_state[outer,:,k,:] += change_loss[use & (state[test] == st)].sum(0)
    out = {name+'_block': np.full(len(df),np.nan)}
    if adaptive:
        out['A16_adaptive'] = np.full(len(df),np.nan)
        out['A16_forest'] = np.full(len(df),np.nan)
    for i,pid in enumerate(ids):
        test = g == pid
        tr,te = transform(x,~test,test)
        path = ridge_path(tr,te,response[~test],diag)
        k = int(scores[i].argmin())
        out[name+'_block'][test] = path[:,k,0]
        common = dict(target='confidence',held_out=pid,n_train=int((~test).sum()),
                      n_test=int(test.sum()),features=','.join(cols))
        folds.append(dict(**common,model=name+'_block',alpha_behaviour=params[k][0],
                          alpha_prior=params[k][1],inner_loss=100*scores[i,k]/(~test).sum()))
        if adaptive:
            total = by_state[i].min(2).sum(1)
            k = int(total.argmin())
            w = dict(zip(STATES, WEIGHTS[by_state[i,k].argmin(1)]))
            out['A16_adaptive'][test] = initial[test] + path[:,k,1]*np.array([w[s] for s in state[test]])
            folds.append(dict(**common,model='A16_adaptive',alpha_behaviour=params[k][0],
                              alpha_prior=params[k][1],inner_loss=100*total[k]/(~test).sum(),
                              **{'w_'+s:v for s,v in w.items()}))
            out['A16_forest'][test] = initial[test] + forest_delta(tr,te,response[~test,1])
            folds.append(dict(**common,model='A16_forest',parameter='fixed_trees',value=TREES))
    return out


def two_stage_path(x, initial, y, train, test):
    """The gate predicts change. The second model estimates signed change given change.

    Only training labels are used to identify changed rows. Prediction uses a soft
    probability on every validation/test row and never uses its change label.
    """
    delta = y[train] - initial[train]
    changed = np.abs(delta) > 1e-10
    gate_train, gate_test = transform(x,train,test)
    # A degenerate fold gives a constant empirical gate or a zero change.
    if np.unique(changed).size == 2:
        proba = np.column_stack([
            estimator(True,c).fit(gate_train,changed.astype(int)).predict_proba(gate_test)[:,1]
            for c in GRID['accuracy']
        ])
    else:
        proba = np.full((test.sum(),len(GRID['accuracy'])),changed.mean())
    if changed.any():
        subset = train.copy()
        subset[train] = changed
        reg_train, reg_test = transform(x,subset,test)
        conditional = np.column_stack([
            Ridge(alpha=a).fit(reg_train,delta[changed]).predict(reg_test)
            for a in GRID['confidence']
        ])
        # Constrain the conditional expectation to a feasible rating change.
        conditional = (conditional + initial[test,None]).clip(.5,1) - initial[test,None]
    else:
        conditional = np.zeros((test.sum(),len(GRID['confidence'])))
    pred = initial[test,None,None] + proba[:,:,None]*conditional[:,None,:]
    return pred,proba,conditional


def two_stage_loso(df, folds):
    """Choose the C and alpha pair jointly by inner participant-held-out final MAE."""
    print('confidence A16_two_stage | tuning change gate and magnitude',flush=True)
    x = df[MODELS['A16']].to_numpy(float)
    y = df.y.to_numpy(float)
    g = df[ID].to_numpy()
    c = df.initial_confidence.to_numpy(float)
    ids = np.unique(g)
    scores = np.zeros((len(ids),len(GRID['accuracy']),len(GRID['confidence'])))
    for i,j in combinations(range(len(ids)),2):
        test = (g == ids[i]) | (g == ids[j])
        pred,_,_ = two_stage_path(x,c,y,~test,test)
        loss = abs(pred-y[test,None,None])
        use_j = g[test] == ids[j]
        scores[i] += loss[use_j].sum(0)
        scores[j] += loss[~use_j].sum(0)
    out = np.full((len(df),3),np.nan)
    for i,pid in enumerate(ids):
        test = g == pid
        k,l = np.unravel_index(scores[i].argmin(),scores[i].shape)
        pred,p,delta = two_stage_path(x,c,y,~test,test)
        out[test] = np.column_stack((pred[:,k,l],p[:,k],delta[:,l]))
        folds.append(dict(target='confidence',model='A16_two_stage',held_out=pid,
                          n_train=int((~test).sum()),n_test=int(test.sum()),
                          gate_C=GRID['accuracy'][k],change_alpha=GRID['confidence'][l],
                          inner_loss=100*scores[i,k,l]/(~test).sum(),features=','.join(MODELS['A16'])))
    require(np.isfinite(out).all(), 'Incomplete two-stage output')
    return out.T


def holm(values):
    """Holm adjusted p values for the listed comparisons in one target/scope."""
    values = np.asarray(values,float)
    idx = np.argsort(values)
    result = np.empty_like(values)
    result[idx] = np.minimum(1,np.maximum.accumulate(values[idx]*np.arange(len(idx),0,-1)))
    return result


TEST_NOTE = (
    "v5.2. Round paired participant loss differences to 10 decimals before ranking. "
    "Two-sided Wilcoxon, zero_method=wilcox, no continuity correction. "
    "Exact for n<=50 with no zeros or tied absolute ranks, asymptotic otherwise. "
    "All zero differences return p=1. Holm is applied within target and scope. "
    "Bootstrap and mean differences use unrounded losses. Comparison table exported at 10 decimals."
)


def signed_rank(v):
    # Round only the test input, after computing the paired differences.
    z = np.round(np.asarray(v, dtype=float), 10)
    if not np.any(z):
        return z, 1.0, 'all_zero'
    exact = len(z) <= 50 and np.all(z != 0) and np.unique(np.abs(z)).size == len(z)
    method = 'exact' if exact else 'asymptotic'
    result = wilcoxon(z, zero_method='wilcox', correction=False,
                      alternative='two-sided', method=method)
    return z, float(result.pvalue), method


def save_comparisons(table, path):
    table.to_csv(path, encoding='utf-8-sig', index=False, float_format='%.10f', lineterminator='\n')


def compare_models(df, target, names, summary, participants, comparisons):
    binary = target == 'accuracy'
    base = 'prevalence' if binary else 'persist'
    pairs = [(m,base) for m in MODELS]
    pairs += [('A16','A10'),('A11','A16'),('A14','A16'),('A11','A14'),
              ('A18','A16'),('A20','A18'),('A20','A16')]
    if not binary:
        pairs += [('A16','mean'),('hybrid','A16'),('hybrid','persist'),
                  ('A18_block','A18'),('A20_block','A20'),
                  ('A18_block','A16_block'),('A20_block','A18_block'),
                  ('A16_adaptive','agree_median'),('A16_two_stage','A16_adaptive')]
        for m in ['A16_block','A16_adaptive','A16_two_stage','A16_forest']:
            pairs.extend([(m,'A16'),(m,'persist')])
    for scope in ['all','AI_subset','Correct','Incorrect','NoAI','agree','disagree']:
        if scope == 'all':
            part = df
        elif scope == 'AI_subset':
            part = df[df.ai_agreement_state != 'no_ai']
        elif scope in STATES:
            part = df[df.ai_agreement_state == scope]
        else:
            part = df[df.condition == scope]
        if part.empty:
            continue
        diff = part[names].sub(part.y,axis=0)
        losses = diff**2 if binary else diff.abs()*100
        person = losses.groupby(part[ID]).mean()
        counts = part.groupby(ID).size()
        for model in names:
            row = dict(target=target,scope=scope,model=model,n=len(part),participants=len(person),
                       equal_person_loss=person[model].mean())
            if binary:
                row.update(Brier=losses[model].mean(),AUROC=roc_auc_score(part.y,part[model])
                           if part.y.nunique()==2 and model!='prevalence' else np.nan)
            else:
                row.update(MAE_pp=losses[model].mean(),RMSE_pp=np.sqrt((diff[model]**2).mean())*100,
                           errors_ge_20pp=int((losses[model]>=20-1e-8).sum()))
            summary.append(row)
            for pid,value in person[model].items():
                participants.append(dict(target=target,scope=scope,model=model,participant_id=pid,
                                         n=counts[pid],loss=value))
        if scope not in ('all','AI_subset'):
            continue
        batch = []
        for model,ref in pairs:
            if scope == 'AI_subset' and 'hybrid' in (model,ref):
                continue
            v = (person[model]-person[ref]).to_numpy(copy=True)
            v[np.abs(v)<1e-12] = 0.
            ci = np.percentile(np.random.default_rng(SEED).choice(v,(BOOT,len(v))).mean(axis=1),[2.5,97.5])
            z, p, method = signed_rank(v)
            batch.append(dict(target=target,scope=scope,model=model,reference=ref,
                pooled_difference=(losses[model]-losses[ref]).mean(),person_mean_difference=v.mean(),
                improved=int((z<0).sum()),worse=int((z>0).sum()),ties=int((z==0).sum()),
                ci_low=ci[0],ci_high=ci[1],wilcoxon_p=p,wilcoxon_method=method))
        for row,adjusted in zip(batch,holm([b['wilcoxon_p'] for b in batch])):
            row.update(p_holm_within_target_scope=adjusted)
            comparisons.append(row)


def recheck(root):
    """Reuse the recorded out-of-fold predictions without any model fitting."""
    all_rows = []
    hashes = {}
    keys = [ID, 'item_id', 'trial_order']
    labels = {}
    for target in GRID:
        stem = 'predictions_' + target
        path = root / (stem + '.csv')
        if not path.is_file():
            options = [p for p in root.glob(stem+'(*).csv') if p.is_file()]
            require(len(options)==1, f'Need one {stem}.csv in {root}')
            path = options[0]
        names = ['prevalence'] + list(MODELS)
        if target == 'confidence':
            names = ['mean','persist','agree_median'] + list(MODELS) + [
                'A16_block','A16_adaptive','A16_forest','A18_block','A20_block','A16_two_stage','hybrid']
        df = pd.read_csv(path, encoding='utf-8-sig')
        needed = KEY+['y','ai_agreement_state']+names
        require(set(needed)<=set(df), f'Incomplete v5 predictions in {path.name}')
        require(len(df)>0 and df[ID].nunique()>=3 and not df[needed].isna().any().any(),
                f'Missing data in {path.name}')
        require(not df.duplicated([ID,'item_id']).any() and not df.duplicated([ID,'trial_order']).any(),
                f'Duplicate trial in {path.name}')
        require(df.condition.isin(['Correct','Incorrect','NoAI']).all() and
                df.ai_agreement_state.isin(STATES).all() and
                df.condition.eq('NoAI').equals(df.ai_agreement_state.eq('no_ai')), 'Invalid condition')
        values = df[names+['y']].to_numpy(float)
        require(np.isfinite(values).all() and values.min()>=(.5 if target=='confidence' else 0)
                and values.max()<=1, 'Invalid prediction range')
        if target=='accuracy':
            require(df.y.isin([0,1]).all(), 'Bad accuracy labels')
        labels[target] = df[keys+['condition','ai_agreement_state']]
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        compare_models(df,target,names,[],[],all_rows)
    common = labels['confidence'].merge(labels['accuracy'],on=keys,validate='1:1')
    require(len(common)>0 and (common.condition_x==common.condition_y).all()
            and (common.ai_agreement_state_x==common.ai_agreement_state_y).all(),
            'Check that both prediction files come from the same run')
    table = pd.DataFrame(all_rows)
    out = root/('model_A_stats_v5_2_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    save_comparisons(table, out/'comparisons.csv')
    meta = dict(method=TEST_NOTE, inputs=hashes, scipy=scipy.__version__, numpy=np.__version__,
                pandas=pd.__version__, seed=SEED, bootstrap=BOOT, n_comparisons=len(table))
    (out/'stats_info.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(f'Done. No refit. {len(table)} comparisons saved in {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder',type=Path,nargs='?',default=Path(__file__).resolve().parent)
    parser.add_argument('--stats-only',action='store_true',help='Recompute comparisons from v5 predictions')
    args = parser.parse_args()
    root = args.folder.resolve()
    if args.stats_only:
        return recheck(root)
    print(f"scikit-learn {sklearn.__version__} | LogisticRegression uses {LOGISTIC_PARAM}", flush=True)
    start = perf_counter()
    data,paths = read_tables(root)
    out = root/('model_A_v5_2_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    summary,participants,comparisons,folds,coefs = [],[],[],[],[]
    info = dict(statistical_method=TEST_NOTE,python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,
                pandas=pd.__version__,scipy=scipy.__version__,seed=SEED,models=MODELS,
                logistic_parameter=LOGISTIC_PARAM,
                logistic_grid_used=[1.0/c if LOGISTIC_USES_ALPHA else c for c in GRID['accuracy']],
                grid=GRID,block_alpha=BLOCK,adaptive_weights=WEIGHTS.tolist(),bootstrap=BOOT,
                forest=dict(n_estimators=TREES,min_samples_leaf=MIN_LEAF),
                sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths+[Path(__file__)]},
                missing_RT=int(data.log_rt.isna().sum()),clipping={},counts={},
                notes=['Logistic grids and fold reports retain the historical C scale. The alpha API receives 1/C for accuracy and the two-stage gate.',
                       'A16 is the revised reference for B and C. A10 is the original comparator.',
                       'A18 adds centered trust and verification by disagreement. A20 adds confidence by log review time and order by disagreement.',
                       'All extensions are exploratory. Models are reported separately without ranking on test outcomes.',
                       'Inner loss is MAE in percentage points or Brier. A16_forest has fixed parameters.',
                       'Block models penalize the two new prior interactions with priors, the rest with behaviour.',
                       'A16_adaptive estimates change weighted by agreement state. A16_two_stage uses a change gate and conditional signed change.',
                       'Negative differences favor model. Paired bootstrap on fixed participant losses does not refit models.',
                       'Holm adjustment covers only listed contrasts within target and scope, not prior analyses.',
                       'Subsets reuse pooled out-of-fold predictions. Prevalence AUROC intentionally omitted.',
                       'Full-data coefficients describe standard ridge/logistic models only and do not enter validation.'])
    tables = {}
    for target in GRID:
        df = data[data['eligible_h3_'+target]].copy().reset_index(drop=True)
        df['y'] = df['final_'+target]
        base = 'mean' if target=='confidence' else 'prevalence'
        ids = df[ID].unique()
        info['counts'][target] = dict(trials=len(df),participants=len(ids))
        df[base] = df[ID].map({pid:df.loc[df[ID]!=pid,'y'].mean() for pid in ids})
        predictions = {}
        for name,cols in MODELS.items():
            predictions[name] = standard_loso(df,target,name,cols,folds,coefs)
        aux = []
        names = [base]
        if target == 'confidence':
            for name in ['A16','A18','A20']:
                predictions.update(block_loso(df,name,folds))
            raw,gate,conditional = two_stage_loso(df,folds)
            predictions['A16_two_stage'] = raw
            df['change_probability'] = gate
            df['conditional_change_pp'] = 100*conditional
            aux.extend(['change_probability','conditional_change_pp'])
            df['persist'] = df.initial_confidence
            df['agree_median'] = df.initial_confidence.astype(float)
            for pid in ids:
                train = df[(df[ID]!=pid)&(df.ai_agreement_state=='agree')]
                test = (df[ID]==pid)&(df.ai_agreement_state=='agree')
                if len(train):
                    lookup = train.groupby('initial_confidence').y.median()
                    df.loc[test,'agree_median'] = df.loc[test,'initial_confidence'].map(lookup).fillna(train.y.median())
            names.extend(['persist','agree_median'])
            tables['correlations'] = df[MODELS['A20']].corr().rename_axis('feature').reset_index()
        for name,raw in predictions.items():
            require(np.isfinite(raw).all(),f'Non-finite prediction: {name}')
            if target == 'confidence':
                df[name+'_raw'] = raw
                aux.append(name+'_raw')
                info['clipping'][name] = dict(below=int((raw<.5).sum()),above=int((raw>1).sum()),
                                             raw_MAE_pp=float(abs(raw-df.y).mean()*100))
                raw = raw.clip(.5,1)
            df[name] = raw
            names.append(name)
        if target=='confidence':
            df['hybrid'] = df.A16.where(df.ai_agreement_state!='no_ai',df.persist)
            names.append('hybrid')
        compare_models(df,target,names,summary,participants,comparisons)
        tables['predictions_'+target] = df[KEY+['ai_agreement_state','y','initial_rt_s']+names+aux]
    tables.update(summary=pd.DataFrame(summary),participant_losses=pd.DataFrame(participants),
                  comparisons=pd.DataFrame(comparisons),folds=pd.DataFrame(folds),
                  coefficients_descriptive=pd.DataFrame(coefs))
    for (target,name),rows in tables['folds'].groupby(['target','model']):
        expected = tables['predictions_'+target].groupby(ID).size()
        require(rows.held_out.is_unique and set(rows.held_out)==set(expected.index)
                and rows.n_test.eq(rows.held_out.map(expected)).all()
                and (rows.n_train+rows.n_test).eq(expected.sum()).all(),f'Bad folds: {name}')
    out.mkdir()
    for name,table in tables.items():
        if name == 'comparisons':
            save_comparisons(table, out/'comparisons.csv')
        else:
            table.to_csv(out/(name+'.csv'),encoding='utf-8-sig',index=False)
    (out/'run_info.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    results = tables['summary']
    print(results[results.scope=='all'].round(6).to_string(index=False))
    print(f'Done ({perf_counter()-start:.1f}s): {out}')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
