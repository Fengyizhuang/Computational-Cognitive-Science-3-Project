"""CCS3 | Model C v2 | Stage 1 + Stage 2 gaze | Python 3.10+ | 单文件，离线运行

将本脚本和 Step 03 的 master_trial.csv、master_participant.csv 放在同一目录。
在 Windows CMD 中运行：
    py -I 06_model_C_v2.py
也可指定数据文件夹：
    py -I 06_model_C_v2.py "D:/CCS3/data"
仅用 C v2 输出的两张预测表重算检验：
    py -I 06_model_C_v2.py --stats-only "D:/CCS3/data/model_C_v2_..."
安装依赖（如需要）：
    py -m pip install numpy pandas "scipy>=1.15" scikit-learn threadpoolctl

独立运行，无需 A、B 脚本。沿用 A v5.2 和 B v7 的特征、调参网格和预处理。
主比较为全部合格试次 C vs A16 的最终信心 MAE。B = A16 + 7 项读题页眼动，
C = B + 7 项复看页眼动。C_viewed 额外标记复看时是否记录到证据区注视，仅作敏感性分析。
C_s2 = A16 + 复看页眼动，C11 不含先验。block / adaptive / forest / two_stage 为探索分析。
AI_subset 是全样本训练后的子集评分。AI_refit 单独用有 AI 的试次训练和测试，
比较 C_AI_base 与额外加入建议区注视占比、证据与建议切换率的 C_AI_plus。
主比较单独报告原始 p，其余在目标和范围内做 Holm 校正。特征有过探索性修订。
输出在新建的时间戳目录。先读 summary.csv、comparisons.csv、run_info.json。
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
GRID = {'confidence':[.01,.1,1,10,100,1000], 'accuracy':[.01,.1,1,10]}
SEED = 20261221
GAZE1 = ['g1_critical_share_per_word', 'g1_fixations_per_s', 'g1_evidence_revisits_per_min',
         'g1_evidence_mean_fix_ms', 'g1_evidence_dwell_share', 'g1_critical_revisits_per_min',
         'g1_mean_interfix_px']
# Stage 2 mirrors the seven Stage 1 definitions on the review page.
GAZE2 = [c.replace('g1_','g2_') for c in GAZE1]
# AI-region attention exists only when advice is shown; leave structurally absent values undefined.
GAZE2_AI = ['g2_advice_share', 'g2_ai_evidence_switches_per_min']
MODELS = {
    'A16': BEH + PRIOR,
    'B': BEH + PRIOR + GAZE1,
    'C': BEH + PRIOR + GAZE1 + GAZE2,
    'C_s2': BEH + PRIOR + GAZE2,
    'C_viewed': BEH + PRIOR + GAZE1 + GAZE2 + ['g2_evidence_viewed'],
    'A11': BEH,
    'C11': BEH + GAZE1 + GAZE2,
}
AI_MODELS = {'C_AI_base': MODELS['C'], 'C_AI_plus': MODELS['C'] + GAZE2_AI}
SIDES = ['A16', 'B', 'C']
EXTRA = ['block','adaptive','forest','two_stage']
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
    require(np.isfinite(d[MODELS['A16']].drop(columns='log_rt').to_numpy(float)).all(),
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

def add_gaze(d, stage):
    """Build the seven gaze predictors for one page. stage 1 = reading, 2 = review."""
    s, g = f'stage{stage}_', f'g{stage}_'
    src = [s+c for c in ['duration_s', 'critical_evidence_share_per_word', 'fixations_per_second',
           'evidence_revisits', 'evidence_mean_fix_ms', 'evidence_dwell_share', 'critical_revisits',
           'mean_interfixation_distance_px']]
    require(set(src) <= set(d), f'Missing Stage {stage} gaze columns: {sorted(set(src) - set(d))}')
    for c in src:
        d[c] = pd.to_numeric(d[c], errors='raise')
    require((d[s+'duration_s'] > 0).all(), f'Non-positive Stage {stage} gaze duration')
    minutes = d[s+'duration_s'] / 60
    d[g+'critical_share_per_word'] = d[s+'critical_evidence_share_per_word']
    d[g+'fixations_per_s'] = d[s+'fixations_per_second']
    d[g+'evidence_revisits_per_min'] = d[s+'evidence_revisits'] / minutes
    d[g+'evidence_mean_fix_ms'] = d[s+'evidence_mean_fix_ms']
    d[g+'evidence_dwell_share'] = d[s+'evidence_dwell_share']
    d[g+'critical_revisits_per_min'] = d[s+'critical_revisits'] / minutes
    d[g+'mean_interfix_px'] = d[s+'mean_interfixation_distance_px']
    feats = GAZE1 if stage == 1 else GAZE2
    require(not np.isinf(d[feats].to_numpy(float)).any(), 'Infinite gaze value')
    for col in src:
        v = d[col].dropna()
        require((np.isfinite(v) & (v >= 0)).all(), f'Invalid gaze value: {col}')
        if 'share' in col:
            require((v <= 1).all(), f'Invalid proportion: {col}')
        if col.endswith('_revisits'):
            require(v.mod(1).eq(0).all(), f'Non-integer revisit count: {col}')
    # Redundant AOI fields are used only for validation. No target information.
    def verify(col, expected):
        require(np.allclose(d[col],expected,equal_nan=True,atol=1e-7,rtol=1e-6),
                f'Inconsistent derived gaze feature: {col}')
    if s+'fixation_count' in d:
        verify(s+'fixations_per_second',d[s+'fixation_count']/d[s+'duration_s'])
    if {s+'evidence_dwell_ms',s+'usable_ms',s+'evidence_fixation_count'} <= set(d):
        ev = d[s+'evidence_dwell_ms']
        verify(s+'evidence_dwell_share',ev/d[s+'usable_ms'].where(d[s+'usable_ms']>0))
        n = d[s+'evidence_fixation_count']
        verify(s+'evidence_mean_fix_ms',ev/n.where(n>0))
    for label in ('evidence','critical'):
        visits = s+label+'_visits'
        if visits in d:
            verify(s+label+'_revisits',(d[visits]-1).clip(lower=0))
    if s+'critical_sentence' in d:
        focus = d[s+'critical_sentence']
        require(focus.isin(['E1','E2','E3']).all() and
                d.groupby('item_id')[s+'critical_sentence'].nunique().eq(1).all(),
                'Critical AOI must be fixed within each item')
        if stage == 2 and 'stage1_critical_sentence' in d:
            require(focus.equals(d.stage1_critical_sentence), 'Critical AOI differs between pages')
        cols = [s+'E'+str(i)+'_dwell_per_word_ms' for i in (1,2,3)]
        if set(cols)<=set(d):
            denom = d[cols].sum(axis=1,min_count=3)
            num = np.select([focus.eq('E1'),focus.eq('E2')],[d[cols[0]],d[cols[1]]],default=d[cols[2]])
            verify(s+'critical_evidence_share_per_word',num/denom.where(denom>0))
    if stage == 2:
        ai = d.condition.ne('NoAI')
        require({'stage2_evidence_fixation_count','stage2_evidence_dwell_ms'} <= set(d), 'Missing evidence metrics')
        need = ['stage2_advice_share', 'stage2_direct_evidence_ai_transitions']
        require(set(need) <= set(d), 'Missing Stage 2 AI AOI columns')
        for c in need:
            d[c] = pd.to_numeric(d[c], errors='raise')
        require(d.loc[ai, need].notna().all().all(), 'Missing AI AOI value on an advice trial')
        require(d.loc[~ai, need].isna().all().all(), 'AI AOI value on a No-AI trial')
        require(d.loc[ai,'stage2_advice_share'].between(0,1).all(), 'Invalid advice share')
        if {'stage2_advice_dwell_ms','stage2_usable_ms'} <= set(d):
            verify('stage2_advice_share', d.stage2_advice_dwell_ms/d.stage2_usable_ms.where(d.stage2_usable_ms>0))
        transitions = d.stage2_direct_evidence_ai_transitions
        require((transitions[ai].ge(0) & transitions[ai].mod(1).eq(0)).all(), 'Bad AI transition counts')
        d['g2_advice_share'] = d.stage2_advice_share
        d['g2_ai_evidence_switches_per_min'] = transitions / minutes
        count = d.stage2_evidence_fixation_count
        require((count.ge(0) & count.mod(1).eq(0)).all(), 'Invalid Stage 2 evidence count')
        d['g2_evidence_viewed'] = count.gt(0).astype(int)
        for col in ['g2_evidence_mean_fix_ms','g2_critical_share_per_word']:
            require(d[col].isna().eq(count.eq(0)).all(), f'Unexpected missingness: {col}')
        require(d.stage2_evidence_dwell_ms.eq(0).eq(count.eq(0)).all(), 'Stage 2 dwell/count conflict')
    return d


def agree_median(df, ids):
    # Leave-one-participant-out: median final confidence of agree trials at the same initial confidence.
    out = df.initial_confidence.astype(float).copy()
    for pid in ids:
        train = df[(df[ID] != pid) & (df.ai_agreement_state == 'agree')]
        test = (df[ID] == pid) & (df.ai_agreement_state == 'agree')
        if len(train):
            lookup = train.groupby('initial_confidence').y.median()
            out[test] = df.loc[test, 'initial_confidence'].map(lookup).fillna(train.y.median())
    return out


def transform(X,train,test):
    # Imputation and scaling are fitted only on the current training participants.
    require(not np.isnan(X[train]).all(axis=0).any(), 'Feature entirely missing in a training fold')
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
    """Tune separate ridge penalties for behaviour, priors, Stage 1 gaze and Stage 2 gaze.

    Each change model also tunes a weight on the predicted change for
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
    has1 = any(c in GAZE1 for c in cols)
    has2 = any(c in GAZE2 + GAZE2_AI for c in cols)
    # Same grid order as B v7 for A16 and B, so ties break identically.
    params = list(product(BLOCK, BLOCK, BLOCK if has1 else [None], BLOCK if has2 else [None]))
    diag = np.array([[p if col in PRIOR else g1 if col in GAZE1 else g2 if col in GAZE2 + GAZE2_AI else b
                      for col in cols] for b,p,g1,g2 in params])
    scores = np.zeros((len(ids),len(params)))
    by_state = np.zeros((len(ids),len(params),len(STATES),len(WEIGHTS)))
    print(f'confidence {name}_block | tuning group penalties', flush=True)
    for i,j in combinations(range(len(ids)),2):
        test = (g == ids[i]) | (g == ids[j])
        tr,te = transform(x,~test,test)
        path = ridge_path(tr,te,response[~test],diag)
        loss = abs(path[:,:,0].clip(.5,1) - y[test,None])
        cand = initial[test,None,None] + path[:,:,1,None] * WEIGHTS
        change_loss = abs(cand.clip(.5,1) - y[test,None,None])
        for outer,val in [(i,j),(j,i)]:
            use = g[test] == ids[val]
            scores[outer] += loss[use].sum(0)
            for k,st in enumerate(STATES):
                by_state[outer,:,k,:] += change_loss[use & (state[test] == st)].sum(0)
    out = {name+'_block': np.full(len(df),np.nan)}
    out[name+'_adaptive'] = np.full(len(df),np.nan)
    out[name+'_forest'] = np.full(len(df),np.nan)
    for i,pid in enumerate(ids):
        test = g == pid
        tr,te = transform(x,~test,test)
        path = ridge_path(tr,te,response[~test],diag)
        k = int(scores[i].argmin())
        out[name+'_block'][test] = path[:,k,0]
        common = dict(target='confidence',held_out=pid,n_train=int((~test).sum()),
                      n_test=int(test.sum()),features=','.join(cols))
        folds.append(dict(**common,model=name+'_block',alpha_behaviour=params[k][0],
                          alpha_prior=params[k][1],alpha_gaze=params[k][2],alpha_gaze2=params[k][3],
                          inner_loss=100*scores[i,k]/(~test).sum()))
        total = by_state[i].min(2).sum(1)
        k = int(total.argmin())
        w = dict(zip(STATES, WEIGHTS[by_state[i,k].argmin(1)]))
        out[name+'_adaptive'][test] = initial[test] + path[:,k,1]*np.array([w[s] for s in state[test]])
        folds.append(dict(**common,model=name+'_adaptive',alpha_behaviour=params[k][0],
                          alpha_prior=params[k][1],alpha_gaze=params[k][2],alpha_gaze2=params[k][3],
                          inner_loss=100*total[k]/(~test).sum(),
                          **{'w_'+s:v for s,v in w.items()}))
        out[name+'_forest'][test] = initial[test] + forest_delta(tr,te,response[~test,1])
        folds.append(dict(**common,model=name+'_forest',parameter='fixed_trees',value=TREES))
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


def two_stage_loso(df, name, folds):
    """Choose the C and alpha pair jointly by inner participant-held-out final MAE."""
    print(f'confidence {name}_two_stage | tuning change gate and magnitude',flush=True)
    x = df[MODELS[name]].to_numpy(float)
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
        folds.append(dict(target='confidence',model=name+'_two_stage',held_out=pid,
                          n_train=int((~test).sum()),n_test=int(test.sum()),
                          gate_C=GRID['accuracy'][k],change_alpha=GRID['confidence'][l],
                          inner_loss=100*scores[i,k,l]/(~test).sum(),features=','.join(MODELS[name])))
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
    "Model C v2. Round paired participant loss differences to 10 decimals before ranking. "
    "Two-sided Wilcoxon, zero_method=wilcox, no continuity correction. "
    "Exact for n<=50 with no zeros or tied absolute ranks, asymptotic otherwise. "
    "All zero differences return p=1. Only the primary confidence C vs A16 test (all trials) is unadjusted; Holm is applied to all other tests within target and scope. "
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


def compare_models(df, target, names, summary, participants, comparisons, ai_only=False):
    binary = target == 'accuracy'
    base = 'prevalence' if binary else 'persist'
    pairs = [('C','A16'),('C','B'),('C_s2','A16'),('C',base),('C11','A11'),('C_viewed','C'),('B','A16')]
    if not binary:
        pairs += [('C','agree_median'),('hybrid_C','hybrid')]
        pairs += [('C_'+m,'A16_'+m) for m in EXTRA] + [('C_'+m,'B_'+m) for m in EXTRA]
        pairs += [('C_adaptive','agree_median')]
    scopes = ['all','AI_subset','Correct','Incorrect','NoAI','agree','disagree']
    if ai_only:
        require(df.condition.ne('NoAI').all(), 'AI refit includes NoAI')
        scopes, pairs = ['AI_refit'], [('C_AI_plus','C_AI_base')]
    for scope in scopes:
        if scope in ('all','AI_refit'):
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
        if scope not in ('all','AI_subset','AI_refit'):
            continue
        batch = []
        for model,ref in pairs:
            if scope == 'AI_subset' and 'hybrid' in (model,ref):
                continue
            v = (person[model]-person[ref]).to_numpy(copy=True)
            v[np.abs(v)<1e-12] = 0.
            ci = np.percentile(np.random.default_rng(SEED).choice(v,(BOOT,len(v))).mean(axis=1),[2.5,97.5])
            z, p, method = signed_rank(v)
            role = 'exploratory'
            if scope=='all' and (model,ref)==('C','A16'):
                role = 'primary' if not binary else 'secondary'
            elif scope=='all' and (model,ref)==('C','B'):
                role = 'stage2_increment'
            elif scope=='all' and (model,ref)==('B','A16'):
                role = 'stage1_increment'
            elif ai_only:
                role = 'supplementary'
            batch.append(dict(target=target,scope=scope,role=role,model=model,reference=ref,
                pooled_difference=(losses[model]-losses[ref]).mean(),person_mean_difference=v.mean(),
                improved=int((z<0).sum()),worse=int((z>0).sum()),ties=int((z==0).sum()),
                ci_low=ci[0],ci_high=ci[1],wilcoxon_p=p,wilcoxon_method=method))
        family = [b for b in batch if b['role'] != 'primary']
        for row in batch:
            if row['role'] == 'primary':
                row.update(p_holm=np.nan, family_size=1)
        for row,adjusted in zip(family,holm([b['wilcoxon_p'] for b in family])):
            row.update(p_holm=adjusted, family_size=len(family))
        comparisons.extend(batch)


def recheck(root):
    """Reuse the recorded out-of-fold predictions without any model fitting."""
    all_rows = []
    hashes = {}
    meta = json.loads((root/'run_info.json').read_text(encoding='utf-8-sig'))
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
                side+'_'+m for side in SIDES for m in EXTRA] + ['hybrid','hybrid_B','hybrid_C']
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        require(digest == meta.get('prediction_sha256',{}).get(stem),
                f'Prediction file differs from v2 run_info.json: {path.name}')
        # Direct decimal-to-float conversion for loss inputs, including empty NoAI fields.
        conv = {c: (lambda v: float(v) if v else np.nan) for c in names+['y']+list(AI_MODELS)}
        df = pd.read_csv(path, encoding='utf-8-sig', converters=conv, compression=None)
        needed = KEY+['y','ai_agreement_state']+names
        require(set(needed)<=set(df), f'Incomplete C v2 predictions in {path.name}')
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
        ai = df[df.condition.ne('NoAI')]
        require(ai[list(AI_MODELS)].notna().all().all(), 'Incomplete AI predictions')
        compare_models(ai,target,list(AI_MODELS),[],[],all_rows,ai_only=True)
    common = labels['confidence'].merge(labels['accuracy'],on=keys,validate='1:1')
    require(len(common)==len(labels["confidence"])>0 and (common.condition_x==common.condition_y).all()
            and (common.ai_agreement_state_x==common.ai_agreement_state_y).all(),
            'Check that both prediction files come from the same run')
    table = pd.DataFrame(all_rows)
    out = root/('model_C_stats_v2_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    save_comparisons(table, out/'comparisons.csv')
    meta = dict(method=TEST_NOTE, inputs=hashes, scipy=scipy.__version__, numpy=np.__version__,
                pandas=pd.__version__, seed=SEED, bootstrap=BOOT, n_comparisons=len(table))
    (out/'stats_info.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(f'Done. No refit. {len(table)} comparisons saved in {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder',type=Path,nargs='?',default=Path(__file__).resolve().parent)
    parser.add_argument('--stats-only',action='store_true',help='Recompute comparisons from C v2 predictions')
    args = parser.parse_args()
    root = args.folder.resolve()
    if args.stats_only:
        return recheck(root)
    print(f"scikit-learn {sklearn.__version__} | LogisticRegression uses {LOGISTIC_PARAM}", flush=True)
    start = perf_counter()
    data,paths = read_tables(root)
    data = add_gaze(add_gaze(data, 1), 2)
    out = root/('model_C_v2_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    summary,participants,comparisons,folds,coefs = [],[],[],[],[]
    info = dict(statistical_method=TEST_NOTE,python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,
                pandas=pd.__version__,scipy=scipy.__version__,seed=SEED,models=MODELS,ai_refit_models=AI_MODELS,
                logistic_parameter=LOGISTIC_PARAM,
                logistic_grid_used=[1.0/c if LOGISTIC_USES_ALPHA else c for c in GRID['accuracy']],
                grid=GRID,block_alpha=BLOCK,adaptive_weights=WEIGHTS.tolist(),bootstrap=BOOT,
                forest=dict(n_estimators=TREES,min_samples_leaf=MIN_LEAF),
                sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths+[Path(__file__)]},
                missing_RT=int(data.log_rt.isna().sum()),clipping={},counts={},missing_gaze={},
                focus='RQ3 primary: confidence / all trials / C vs A16 (MAE pp), unadjusted. C vs B gives the Stage 2 increment.',
                notes=['RQ3 is evaluated here. The revised features limit confirmatory interpretation.',
                       'A16 = Model A v5.2 (16 predictors). B = A16 + 7 Stage 1 gaze (= B v7). C = B + 7 Stage 2 gaze.',
                       'Stage 2 features mirror Stage 1. C_s2 = A16 + Stage 2 only. C11 = A11 + 14 gaze. C_viewed adds an indicator of any Stage 2 evidence fixation.',
                       'Stage 2 evidence dwell share is lower on advice trials because the advice panel shares the screen.',
                       'Models share eligible rows. Gaze quality is used for eligibility, not as a feature.',
                       'Per-minute revisit rates use each page duration. Missing gaze values (no evidence fixation) take the training-fold median.',
                       'Only primary confidence C vs A16 (all trials) is unadjusted. All other tests: Holm within target and scope.',
                       'The 7 gaze definitions were revised after exploratory Stage 1 work, so C vs A16 is prespecified in design but not in feature set.',
                       'Negative difference favors model. Participant bootstrap intervals use fixed out-of-fold predictions.',
                       'AI_subset scores all-trial fits. AI_refit trains and evaluates C with and without two advice features on AI rows only. Advice features are undefined on NoAI. Prevalence AUROC omitted. Logistic C grids map to alpha=1/C when supported.',
                       'Coefficients describe standard models only. They are never used to evaluate a fold.',
                       'Block and adaptive models tune Stage 1 and Stage 2 gaze penalties separately. Forest uses fixed settings, outer LOSO only.',
                       'Confidence models use MAE in pp. Accuracy uses Brier. Predictions are fractions.'])
    tables = {}
    for target in GRID:
        df = data[data['eligible_h3_'+target]].copy().reset_index(drop=True)
        df['y'] = df['final_'+target]
        if target=='accuracy':
            tables['stage2_audit'] = df[KEY+['eligible_h3_confidence','g2_evidence_viewed']+GAZE2+GAZE2_AI].copy()
        info['missing_gaze'][target] = df[GAZE1+GAZE2].isna().sum().to_dict()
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
            for side in SIDES:
                predictions.update(block_loso(df,side,folds))
                raw,gate,conditional = two_stage_loso(df,side,folds)
                predictions[side+'_two_stage'] = raw
                df[side+'_change_probability'] = gate
                df[side+'_conditional_change_pp'] = 100*conditional
                aux.extend([side+'_change_probability',side+'_conditional_change_pp'])
            df['persist'] = df.initial_confidence
            df['agree_median'] = agree_median(df,ids)
            names.extend(['persist','agree_median'])
            tables['correlations'] = df[MODELS['C_viewed']].corr().rename_axis('feature').reset_index()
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
            df['hybrid_B'] = df.B.where(df.ai_agreement_state!='no_ai',df.persist)
            df['hybrid_C'] = df.C.where(df.ai_agreement_state!='no_ai',df.persist)
            names.extend(['hybrid','hybrid_B','hybrid_C'])
        compare_models(df,target,names,summary,participants,comparisons)
        ai = df.loc[df.condition.ne('NoAI')].copy()
        info['counts'][target].update(ai_trials=len(ai), ai_participants=ai[ID].nunique(),
            no_evidence_fixation=int(df.g2_evidence_viewed.eq(0).sum()))
        for name,cols in AI_MODELS.items():
            raw = standard_loso(ai,target,name,cols,folds,coefs)
            ai[name] = raw.clip(.5,1) if target=='confidence' else raw
            df[name] = ai[name]  # index alignment keeps NoAI blank
        compare_models(ai,target,list(AI_MODELS),summary,participants,comparisons,ai_only=True)
        tables['predictions_'+target] = df[KEY+['ai_agreement_state','y','initial_rt_s']+names+aux+list(AI_MODELS)]

    tables.update(summary=pd.DataFrame(summary),participant_losses=pd.DataFrame(participants),
                  comparisons=pd.DataFrame(comparisons),folds=pd.DataFrame(folds),
                  coefficients_descriptive=pd.DataFrame(coefs))
    for (target,name),rows in tables['folds'].groupby(['target','model']):
        pred_table = tables['predictions_'+target]
        if name in AI_MODELS:
            pred_table = pred_table.loc[pred_table.condition.ne('NoAI')]
        expected = pred_table.groupby(ID).size()
        require(rows.held_out.is_unique and set(rows.held_out)==set(expected.index)
                and rows.n_test.eq(rows.held_out.map(expected)).all()
                and (rows.n_train+rows.n_test).eq(expected.sum()).all(),f'Bad folds: {name}')
    out.mkdir()
    for name,table in tables.items():
        if name == 'comparisons':
            save_comparisons(table, out/'comparisons.csv')
        else:
            table.to_csv(out/(name+'.csv'),encoding='utf-8-sig',index=False)
    info['prediction_sha256'] = {k:hashlib.sha256((out/(k+'.csv')).read_bytes()).hexdigest()
                                 for k in tables if k.startswith('predictions_')}
    (out/'run_info.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    results = tables['summary']
    print(results[results.scope=='all'].round(6).to_string(index=False))
    print('Key comparisons, all trials (negative difference favours the first model):')
    tests = tables['comparisons']
    print(tests[(tests.scope=='all') & tests.model.isin(['C','C_adaptive'])].round(5).to_string(index=False))
    print(f'Done ({perf_counter()-start:.1f}s): {out}')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
