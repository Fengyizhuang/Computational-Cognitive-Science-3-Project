"""CCS3 exploratory matched classifiers v1 | binary classification | Python 3.10+
Windows: py -I 08_matched_v1.py
Or: py -I 08_matched_v1.py "D:/CCS3/data"
Requires the two Step 03 master CSVs. No previous model scripts needed.
Install if needed: py -m pip install numpy pandas scikit-learn threadpoolctl

A16, B23 and C30 use the feature sets from Model C v2.
S5 uses 5 priors, 14 gaze features and initial confidence from supplement v1.
All four are refitted as classifiers, with the same settings for each algorithm.
For confidence, label 1 if final confidence >= training participants' trial
median. For correctness, label 1 if correct. All classifiers use 0.5 for
predicted classes. Hyperparameters fixed, no tuning, pooled LOSO fits.
Condition summaries use the same held-out predictions. No condition refits.
Results are exploratory, not an exact reproduction of Sun et al. (2026).
"""
import argparse
import hashlib
import json
import platform
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ID = 'participant_id'
KEY = [ID, 'item_id', 'trial_order', 'condition']
P = ['ai_trust', 'perceived_ai_accuracy_pct', 'ai_verification_frequency_ord',
     'ai_usage_frequency_ord', 'expected_accuracy_pct', 'english_reading']
PRIOR = ['trust_score'] + P[2:]
TARGETS = ('confidence','accuracy')
SEED = 20261221
GAZE1 = ['g1_critical_share_per_word', 'g1_fixations_per_s', 'g1_evidence_revisits_per_min',
         'g1_evidence_mean_fix_ms', 'g1_evidence_dwell_share', 'g1_critical_revisits_per_min',
         'g1_mean_interfix_px']
# Stage 2 mirrors the seven Stage 1 definitions on the review page.
GAZE2 = [c.replace('g1_','g2_') for c in GAZE1]

GAZE = GAZE1 + GAZE2
INIT = ['initial_confidence']
BEH = ['yes','initial_confidence','log_rt','log_read','log_review','evidence_word_count',
       'agree','disagree','trial_order','conf_agree','conf_disagree']
FEATURES = {'A16':BEH+PRIOR,'B23':BEH+PRIOR+GAZE1,'C30':BEH+PRIOR+GAZE,
            'S5':PRIOR+GAZE+INIT}
ALGORITHMS = ('LR','RF','ET')
TREE_ARGS = dict(n_estimators=100, min_samples_leaf=5, max_features='sqrt',
                 random_state=SEED, n_jobs=1)
LR_ARGS = dict(solver='lbfgs', max_iter=5000)
LR_ARGS['alpha' if 'alpha' in LogisticRegression().get_params() else 'C'] = 1.0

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
    for target in TARGETS:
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
    require(np.isfinite(d[FEATURES['A16']].drop(columns='log_rt').to_numpy(float)).all(),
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
        require({'stage2_evidence_fixation_count','stage2_evidence_dwell_ms'} <= set(d), 'Missing evidence metrics')
        count = d.stage2_evidence_fixation_count
        require((count.ge(0) & count.mod(1).eq(0)).all(), 'Invalid Stage 2 evidence count')
        d['g2_evidence_viewed'] = count.gt(0).astype(int)
        for col in ['g2_evidence_mean_fix_ms','g2_critical_share_per_word']:
            require(d[col].isna().eq(count.eq(0)).all(), f'Unexpected missingness: {col}')
        require(d.stage2_evidence_dwell_ms.eq(0).eq(count.eq(0)).all(), 'Stage 2 dwell/count conflict')
    return d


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


def make_model(alg):
    if alg == 'LR':
        return LogisticRegression(**LR_ARGS)
    if alg == 'RF':
        return RandomForestClassifier(**TREE_ARGS)
    return ExtraTreesClassifier(**TREE_ARGS)


def run_target(data, target, folds):
    df = data.loc[data['eligible_h3_'+target]].reset_index(drop=True)
    raw = df['final_'+target].to_numpy(float)
    g = df[ID].to_numpy()
    ids = np.unique(g)
    require(len(ids)>=3, 'Need at least three participants')
    pred = df[KEY+INIT].copy()
    pred['observed'] = raw
    arrays = {key:df[cols].to_numpy(float) for key,cols in FEATURES.items()}
    keys = ['train_rate'] + [f'{alg}_{s}' for alg in ALGORITHMS for s in FEATURES]
    scores = {key: np.full(len(df),np.nan) for key in keys}
    truth = np.full(len(df),-1,dtype=int)
    cuts = np.full(len(df),np.nan)
    for i,pid in enumerate(ids,1):
        print(f'{target} | fold {i}/{len(ids)} | participant {pid}',flush=True)
        test = g==pid
        train = ~test
        require(np.all(truth[test]==-1) and not np.isin(g[test],g[train]).any(),'Split conflict')
        cut = float(np.median(raw[train])) if target=='confidence' else 0.5
        cuts[test] = cut
        y_tr = (raw[train]>=cut).astype(int)
        require(np.unique(y_tr).size==2, f'Single training class for {target}, fold {pid}')
        truth[test] = (raw[test]>=cut).astype(int)
        scores['train_rate'][test] = y_tr.mean()
        folds.append(dict(target=target,held_out=pid,n_train=train.sum(),n_test=test.sum(),
                          train_positive=y_tr.sum(),test_positive=truth[test].sum(),
                          label_cut=cut,train_participants=len(ids)-1))
        for s,x in arrays.items():
            a,b = transform(x,train,test)
            for alg in ALGORITHMS:
                model = make_model(alg).fit(a,y_tr)
                scores[f'{alg}_{s}'][test] = model.predict_proba(b)[:,1]
    require(np.all(truth>=0) and np.isfinite(cuts).all(),'Incomplete folds')
    pred['label_cut'] = cuts
    pred['y'] = truth
    for key,p in scores.items():
        require(np.isfinite(p).all() and (p>=0).all() and (p<=1).all(), 'Bad scores: '+key)
        pred[key] = p
    if target=='confidence':
        # Raw initial rating ranks trials. It is not a probability of high confidence.
        pred['persist_class'] = (pred.initial_confidence>=cuts).astype(int)
    return pred,keys


def metrics(y,score,classified,is_probability=True):
    tp = int(((y==1)&classified).sum())
    tn = int(((y==0)&~classified).sum())
    fp = int(((y==0)&classified).sum())
    fn = int(((y==1)&~classified).sum())
    return dict(n=len(y),positive=int(y.sum()),TP=tp,TN=tn,FP=fp,FN=fn,
                Accuracy=(tp+tn)/len(y), F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan,
                AUROC=roc_auc_score(y,score) if np.unique(y).size==2 else np.nan,
                Brier=np.mean((score-y)**2) if is_probability else np.nan)


def summarize(df,target,keys,summary,persons,comparisons):
    keys = keys + (['persist'] if target=='confidence' else [])
    for scope in ['all','NoAI','Correct','Incorrect']:
        part = df if scope=='all' else df[df.condition==scope]
        if part.empty:
            continue
        y = part.y.to_numpy()
        for key in keys:
            base = key=='persist'
            p = part['initial_confidence' if base else key].to_numpy()
            cls = part.persist_class.to_numpy(bool) if base else p>=.5
            alg,group = key.split('_') if key not in ('persist','train_rate') else ('baseline',key)
            row = dict(target=target,scope=scope,algorithm=alg,model=group,
                       participants=part[ID].nunique(),**metrics(y,p,cls,not base))
            if scope=='all':
                within = []
                for pid,idx in part.groupby(ID).indices.items():
                    m = metrics(y[idx],p[idx],cls[idx],not base)
                    persons.append(dict(target=target,participant_id=pid,algorithm=alg,model=group,**m))
                    if np.isfinite(m['AUROC']):
                        within.append(m['AUROC'])
                row.update(mean_within_AUROC=np.mean(within) if within else np.nan,
                           evaluable_participants=len(within))
            summary.append(row)
    # Paired person-level Brier differences. Resample participants, not trials.
    # These are descriptive intervals conditional on the fitted OOF predictions.
    pairs = [('B23','A16','add_stage1'),('C30','B23','add_stage2'),
             ('C30','A16','add_both_stages'),('C30','S5','add_10_behavioral_features')]
    contrasts = [(alg,m,alg,r,note) for alg in ALGORITHMS for m,r,note in pairs]
    contrasts += [(alg,m,'LR',m,'change_classifier') for m in FEATURES for alg in ('RF','ET')]
    for alg,m,ref_alg,r,note in contrasts:
        a = df[alg+'_'+m]
        b = df[ref_alg+'_'+r]
        y = df.y
        diff = (a-y)**2-(b-y)**2
        d = diff.groupby(df[ID]).mean().to_numpy()
        samples = np.random.default_rng(SEED).choice(d,(5000,len(d))).mean(axis=1)
        lo,hi = np.percentile(samples,[2.5,97.5])
        z = d.round(10)
        comparisons.append(dict(target=target,algorithm=alg,model=m,reference_algorithm=ref_alg,reference=r,contrast=note,
            delta_AUROC=roc_auc_score(y,a)-roc_auc_score(y,b),
            delta_Accuracy=float(((a>=.5)==y).mean()-((b>=.5)==y).mean()),
            delta_Brier=diff.mean(),person_mean_delta_Brier=d.mean(),
            ci_low_Brier=lo,ci_high_Brier=hi,better_Brier=(z<0).sum(),
            worse_Brier=(z>0).sum(),tied_Brier=(z==0).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder',type=Path,nargs='?',default=Path(__file__).resolve().parent)
    root = parser.parse_args().folder.resolve()
    data,paths = read_tables(root)
    data = add_gaze(add_gaze(data,1),2)
    folds,summary,persons,comparisons = [],[],[],[]
    tables = {}
    for target in TARGETS:
        df,keys = run_target(data,target,folds)
        tables['predictions_'+target] = df
        summarize(df,target,keys,summary,persons,comparisons)
    tables.update(summary=pd.DataFrame(summary),folds=pd.DataFrame(folds),
                  participant_metrics=pd.DataFrame(persons),comparisons=pd.DataFrame(comparisons))
    overall = tables['summary'].query("scope == 'all' and algorithm != 'baseline'")
    tables['overview'] = overall.pivot(index=['target','model'],columns='algorithm',values=['Accuracy','F1','AUROC','Brier'])
    tables['overview'].columns = ['_'.join(col) for col in tables['overview'].columns]
    tables['overview'] = tables['overview'].reset_index()
    out = root/('matched_v1_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    info = dict(version='CCS3 exploratory matched classifiers v1',seed=SEED,python=platform.python_version(),
        sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,
        features=FEATURES,LR=LR_ARGS,trees=TREE_ARGS,
        sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths+[Path(__file__)]},
        notes=['Fixed-parameter LOSO with training-only median imputation and standardization.',
               'Labels: high confidence >= training trial median, accuracy = correct. Prediction threshold 0.5.',
               'All scores pooled over held-out trials. Condition rows subset the same predictions.',
               'F1 uses positive class. Undefined metrics are blank. Within-person AUROC requires both classes.',
               'A16/B23/C30 are feature sets only. Fixed classifiers replace the original tuned models.',
               'train_rate uses training prevalence. persist ranks initial confidence and applies the fold median for classes. No Brier for persist.',
               'Deltas = model minus reference. Positive AUROC/Accuracy and negative Brier favor model.',
               'Brier intervals: 5000 participant bootstrap draws of fixed fold losses, descriptive only. No selection or significance tests.'])
    for name,table in tables.items():
        path = out/(name+'.csv')
        table.to_csv(path,encoding='utf-8-sig',index=False)
        info['sha256'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out/'run_info.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    report = tables['summary']
    print(report.loc[report.scope=='all',['target','algorithm','model','n','Accuracy','F1','AUROC','Brier']].round(4).to_string(index=False))
    print('Saved:',out)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
