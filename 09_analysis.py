"""Reproduce behavioural and gaze analyses, model summaries and Figures 2–4.

Usage: python 09_analysis.py MASTER_DIR NEW_OUTPUT_DIR
MASTER_DIR must contain the trial and segment tables from Step 03 and a
single model_C_v2_* run from Step 06. All inputs are read-only.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, optimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root,out = map(Path,sys.argv[1:3])
out.mkdir(parents=True,exist_ok=False)
model, = root.glob('model_C_v2_*/predictions_confidence.csv')
pred=pd.read_csv(model)
m=pd.read_csv(root/'master_trial.csv').sort_values(['participant_id','trial_order'])
seg=pd.read_csv(root/'master_segment.csv')
ID='participant_id'
K=[ID,'item_id']
assert len(m)==252 and m[ID].nunique()==21 and not m.duplicated(K).any()
assert len(pred)==237 and not pred.duplicated(K).any()
check=pred.merge(m.loc[m.eligible_h3_confidence,K+['final_confidence']],on=K,validate='1:1')
assert len(check)==237 and np.allclose(check.y,check.final_confidence)
for stage in ('initial','final'):
    assert (m[stage+'_answer'].eq(m.gold_answer) == m[stage+'_accuracy']).all()
m=m.assign(da=100*(m.final_accuracy-m.initial_accuracy),dc=100*(m.final_confidence-m.initial_confidence))
m['db']=m.dc-m.da
m['dbrier']=(m.final_confidence-m.final_accuracy)**2-(m.initial_confidence-m.initial_accuracy)**2
h=m.dropna(subset=['initial_confidence','final_confidence'])
assert len(h)==251
def interval(x):
    x=np.asarray(x,float)
    assert np.isfinite(x).all()
    return np.percentile(np.random.default_rng(20261221).choice(x,(10000,len(x))).mean(axis=1),[2.5,97.5])
def exact(x):
    """Two-sided signed-rank null via independent sign flips of nonzero midranks."""
    x=x[x!=0]
    ranks=np.rint(2*stats.rankdata(abs(x))).astype(int)
    counts=np.ones(1,dtype=np.int64)
    for r in ranks:
        counts=np.pad(counts,(0,r))+np.pad(counts,(r,0))
    left=min(ranks[x>0].sum(),ranks[x<0].sum())
    return min(1.,2*counts[:left+1].sum()/counts.sum())
def contrast(x):
    x=np.round(np.array(x,float),10)
    lo,hi=interval(x)
    return dict(people=len(x),mean=x.mean(),lo=lo,hi=hi,positive=sum(x>0),zero=sum(x==0),
                p_normal=stats.wilcoxon(x,method='asymptotic',correction=False).pvalue,p_exact=exact(x))
def holm(p):
    p=np.asarray(p)
    o=p.argsort()
    return np.minimum(1,np.maximum.accumulate(p[o]*np.arange(len(p),0,-1)))[np.argsort(o)]
def save(rows,name):
    pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.10g')
tests=[]
for outcome in ['da','dc','db','dbrier']:
    data=m if outcome=='da' else h
    tab=data.groupby([ID,'condition'])[outcome].mean().unstack()
    for c in ['Correct','Incorrect']:
        tests.append(dict(outcome=outcome,condition=c,trials=len(data),**contrast(tab[c]-tab.NoAI)))
tests=pd.DataFrame(tests)
for col in ['p_normal','p_exact']:
    tests[col+'_holm']=holm(tests[col])
save(tests,'rq1_contrasts')
def mixed(d,name):
    """Gaussian REML with participant and item variance components.
    Profile out fixed effects and residual scale. Use the determinant lemma
    and Woodbury identity. Both variance ratios can reach the zero boundary.
    """
    y=d[name].to_numpy(float)
    X=np.column_stack([np.ones(len(y)),d.condition=='Correct',d.condition=='Incorrect'])
    Z=[pd.get_dummies(d[k]).to_numpy(float) for k in K]
    df=len(y)-X.shape[1]
    def objective(r,report=False):
        V=np.column_stack([u*np.sqrt(v) for u,v in zip(Z,r)])
        M=np.eye(V.shape[1])+V.T@V
        B=np.column_stack([X,y])
        A=B.T@B-(B.T@V)@np.linalg.solve(M,V.T@B)
        a=A[:-1,:-1]
        est=np.linalg.solve(a,A[:-1,-1])
        scale=(A[-1,-1]-est@A[:-1,-1])/df
        if report:
            return est,np.sqrt(np.diag(np.linalg.inv(a))*scale),scale
        return np.linalg.slogdet(M)[1]+np.linalg.slogdet(a)[1]+df*np.log(scale)
    fits=[optimize.minimize(objective,x,bounds=[(0,None)]*2,method='L-BFGS-B') for x in ([0.,0.],[.3,.3],[.03,.15])]
    best=min((f for f in fits if f.success),key=lambda f:f.fun)
    est,se,scale=objective(best.x,True)
    return [dict(outcome=name,n=len(d),condition=c,estimate=b,lo=b-1.96*s,hi=b+1.96*s,
                 participant_var=scale*best.x[0],item_var=scale*best.x[1],residual_var=scale)
            for c,b,s in zip(('Correct','Incorrect'),est[1:],se[1:])]
save(sum((mixed(h,y) for y in ('dc','db','dbrier')),[])+mixed(h[~h.has_note],'db'),'rq1_mixed')
ai=m[m.ai_present].copy()
ai['initial_band']=np.where(ai.initial_confidence>=.90,'90-100','50-80')
save(ai.groupby(['ai_agreement_state','initial_band']).agg(trials=('dc','size'),pairs=('dc','count'),
    switches=('switched_answer','sum'),change=('dc','mean')).reset_index(),'rq1_state')
save(pd.crosstab(m.condition,m.answer_change).reset_index(),'transitions')
save(pd.crosstab(ai.influence_confidence,columns='confidence').join(
    pd.crosstab(ai.influence_judgment,columns='judgment'),how='outer').fillna(0).rename_axis('option').reset_index(),'sources')
dur=ai.groupby([ID,'ai_agreement_state']).stage2_review_s.mean().unstack()
review=contrast(dur.disagree-dur.agree)
save([dict(agree=dur.agree.mean(),disagree=dur.disagree.mean(),**review)],'review')
pairs={}
effects=[]
for task in ('confidence','judgment'):
    v=seg.loc[seg['eligible_h2_'+task]].copy()
    v['sel']=v['selected_for_'+task].astype(int)
    assert v.stage2_quality_pass.all() and v.groupby(K).size().eq(3).all() and v.groupby(K).sel.sum().eq(1).all()
    p=v.groupby(K+['sel']).dwell_per_word_ms.mean().unstack()
    g=p.groupby(level=0).mean()
    pairs[task]=g
    # Appendix D.6 also reports this alternative adjustment for passage position.
    reference=seg.loc[seg.stage2_quality_pass].groupby('aoi').dwell_per_word_ms.mean()
    v['centered']=v.dwell_per_word_ms-v.aoi.map(reference)
    earlier=v.groupby(K+['sel']).centered.mean().unstack().groupby(level=0).mean()
    prior=contrast(earlier[1]-earlier[0])
    # Position sensitivity: remove trial means; equal total weight per person.
    v['P2']=v.aoi.eq('P2').astype(float)
    v['P3']=v.aoi.eq('P3').astype(float)
    cols=['sel','P2','P3','dwell_per_word_ms']
    a=v[cols]-v.groupby(K)[cols].transform('mean')
    gram=np.array([b.values.T @ b.values/len(b) for _,b in a.groupby(v[ID])])
    def effect(mat):
        return (np.linalg.pinv(mat[...,:3,:3])@mat[...,:3,3:4])[...,0,0]
    reps=gram[np.random.default_rng(20261221).integers(len(g),size=(10000,len(g)))].mean(axis=1)
    valid=np.linalg.matrix_rank(reps[:,:3,:3])==3
    lo,hi=np.percentile(effect(reps[valid]),[2.5,97.5])
    nonzero=p[p.sum(axis=1)>0].groupby(level=0).mean()
    effects.append(dict(task=task,trials=len(p),selected=g[1].mean(),other=g[0].mean(),
        no_fixation=(v.loc[v.sel.eq(1),'fixation_count']==0).sum(),**contrast(g[1]-g[0]),
        earlier=prior["mean"],earlier_lo=prior["lo"],earlier_hi=prior["hi"],adjusted=effect(gram.mean(axis=0)),adjusted_lo=lo,adjusted_hi=hi,valid_replicates=sum(valid),
        omit_zero=(nonzero[1]-nonzero[0]).mean()))
save(effects,'rq2_contrasts')
save(m.groupby(['condition','initial_accuracy','final_accuracy']).agg(
    trials=('initial_accuracy','size'),pairs=('dc','count'),initial_all=('initial_confidence','mean'),
    final=('final_confidence','mean'),delta_paired_pp=('dc','mean')).reset_index(),'rq1_paths')
descriptives=[]
for cond,d in m.groupby('condition'):
    a=d.dropna(subset=['initial_confidence','final_confidence'])
    descriptives.append(dict(condition=cond,n=len(d),pairs=len(a),before=d.initial_accuracy.sum(),
        after=d.final_accuracy.sum(),before_paired=a.initial_accuracy.sum(),after_paired=a.final_accuracy.sum(),
        ci=a.initial_confidence.mean(),cf=a.final_confidence.mean(),delta=a.dc.mean(),
        bias_i=100*(a.initial_confidence-a.initial_accuracy).mean(),bias_f=100*(a.final_confidence-a.final_accuracy).mean()))
save(descriptives,'rq1_means')
# Descriptive summaries for the response and gaze analyses.
save(m.groupby(['condition','initial_accuracy','final_accuracy']).agg(
    trials=(ID,'size'),people=(ID,'nunique'),items=('item_id','nunique'),
    initial_mean=('initial_confidence','mean'),final_mean=('final_confidence','mean'),
    maximum_final=('final_confidence',lambda v: v.eq(1).sum()),
    review_mean_s=('stage2_review_s','mean')).reset_index(),'decision_paths')
save(ai.groupby(['condition','ai_agreement_state']).agg(
    trials=(ID,'size'),review_mean_s=('stage2_review_s','mean')).reset_index(),'review_by_condition')
choice=ai.assign(passage=ai.influence_confidence.between(2,4))
choice['eligible']=choice.passage & choice.stage2_quality_pass
save(choice.groupby('condition').agg(trials=(ID,'size'),valid_gaze=('stage2_quality_pass','sum'),
    selected=('passage','sum'),eligible=('eligible','sum')).reset_index(),'passage_eligibility')
counts=choice[choice.eligible].groupby(ID).size()
save([dict(people=len(counts),trials=counts.sum(),minimum=counts.min(),median=counts.median(),
    maximum=counts.max(),items=choice[choice.eligible].item_id.nunique())],'passage_coverage')
save(pred.assign(same=pred.y.eq(pred.persist)).groupby('ai_agreement_state').agg(
    trials=(ID,'size'),unchanged=('same','sum')).reset_index(),'persistence_counts')
save(h.groupby('condition').agg(pairs=(ID,'size'),initial_brier=('initial_confidence_brier','mean'),
    final_brier=('final_confidence_brier','mean'),ceiling=('initial_confidence',lambda x:x.eq(1).sum())).reset_index(),'paired_loss')
models=['persist','agree_median','A16','B','C']
errors=pred[models].sub(pred.y,axis=0).abs()*100
save(errors.groupby(pred.ai_agreement_state).mean().reset_index(),'rq3_by_agreement')
loss=errors.groupby(pred[ID]).mean()
diff=(loss.C-loss.A16).sort_values()
save([dict(model=k,mae=errors[k].mean(),rmse=np.sqrt((errors[k]**2).mean()),large=sum(errors[k]>=20-1e-8)) for k in models],'rq3_scores')
# Draw all panels from the same analytic subsets as the text.
from decimal import Decimal, ROUND_HALF_UP
ink,sea,fire,slate,faint='#162e40','#00796d','#b74619','#435d93','#dae3e7'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'text.color':ink,'axes.labelcolor':ink,
    'xtick.color':ink,'ytick.color':ink,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'axes.titleweight':'bold',
    'axes.titlesize':9,'axes.titlelocation':'left','xtick.major.size':0,'ytick.major.size':0})
def finish(fig,key):
    fig.savefig(out/(key+'.pdf'),bbox_inches='tight',pad_inches=.05,metadata={'CreationDate':None})
    plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(6.8,2.1),sharey=True)
fig.subplots_adjust(wspace=.16,bottom=.2)
for i,(c,t,col) in enumerate(zip(['NoAI','Correct','Incorrect'],['No AI','Correct AI','Incorrect AI'],[slate,sea,fire])):
    ax=axs[i]
    z=h[h.condition==c].groupby('initial_confidence_pct').dc.agg(['mean','size'])
    x=np.arange(len(z))
    ax.set_title(t,color=col)
    ax.axhline(0,color=ink,lw=.7)
    ax.grid(axis='y',color=faint,lw=.5)
    ax.bar(x,z['mean'],color=col,width=.70)
    for j,(value,n) in enumerate(zip(z['mean'],z['size'])):
        label=Decimal(str(round(value,8))).quantize(Decimal('0.1'),rounding=ROUND_HALF_UP)
        ax.text(j,value+(1.6 if value>=0 else -1.6),f'{label:.1f}',fontsize=6.8,
                ha='center',va='bottom' if value>=0 else 'top')
    ax.set_xticks(x,[f'{int(k)}\n({n})' for k,n in zip(z.index,z['size'])],fontsize=7.1)
    ax.set_ylim(-21,32)
    ax.set_yticks([-20,-10,0,10,20,30])
axs[0].set_ylabel('Confidence change (pp)')
axs[1].set_xlabel('Initial confidence in %  (paired trials)')
finish(fig,'fig_rq1')
fig,axs=plt.subplots(1,3,figsize=(6.8,2.45))
fig.subplots_adjust(wspace=.40)
for i,(title,frame,ticks,unit) in enumerate([
    ('Confidence attribution',pairs['confidence'],['Other two','Selected'],'ms / word'),
    ('Judgement attribution',pairs['judgment'],['Other two','Selected'],'ms / word'),
    ('Review duration',dur[['agree','disagree']],['Agree','Disagree'],'seconds')]):
    ax=axs[i]
    data=frame.values
    ax.grid(axis='y',color=faint,lw=.5)
    ax.set_title(title+'\n'+unit+'  ·  '+str(len(frame))+' readers',fontsize=8.5)
    ax.plot([0,1],data.T,lw=.8,marker='o',ms=2.2,color='#a6b6c0',alpha=.8)
    means=data.mean(axis=0)
    ax.plot([0,1],means,lw=2,marker='o',ms=4,color=sea if i<2 else fire)
    ax.set_xticks([0,1],ticks)
    # Keep the first category label clear of the zero on the y-axis.
    ax.tick_params(axis='x', pad=9.5)
    ax.set_xlim(-.15,1.15)
    ax.set_ylim(0,1.08*(max(pairs['confidence'].values.max(),pairs['judgment'].values.max()) if i<2 else data.max()))
finish(fig,'fig_rq2')
fig,ax=plt.subplots(figsize=(3.28,1.61))
x=np.arange(1,len(diff)+1)
cols=[sea if v<0 else fire for v in diff]
ax.axhline(0,color=ink,lw=.7)
ax.vlines(x,0,diff,color=cols,lw=1.6)
ax.scatter(x,diff,c=cols,s=14)
ax.set_xticks([])
ax.set_xlim(0,22)
ax.set_xlabel('Held-out participants, sorted by difference',fontsize=7.6)
ax.set_ylabel('C minus A16 (pp)',fontsize=8)
ax.grid(axis='y',color=faint,lw=.5)
ax.text(.01,.9,'Higher error with gaze',transform=ax.transAxes,color=fire,fontsize=7.4)
ax.text(.99,.06,'Lower error with gaze',transform=ax.transAxes,color=sea,fontsize=7.4,ha='right')
finish(fig,'fig_rq3')
