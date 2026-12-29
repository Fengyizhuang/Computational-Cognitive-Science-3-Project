"""Build participant, trial and segment tables from a folder or ZIP file."""
import argparse
import re
from contextlib import ExitStack
import io
import json
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

KEY = ['participant_id','item_id','trial_order','condition']
PID = KEY[0]
ALT = 'sensitivity_R02_E3'

# Keep the original file names working for existing study folders.
ORIGINAL_WORKBOOK = '\u7f3a1\u7684\u6b63\u786e\u7387.xlsx'
ORIGINAL_ARCHIVE = '\u6240\u6709\u6750\u6599.zip'

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def load(src):
    """Find each input once and keep the two evidence mappings separate."""
    z = None if src.is_dir() else ZipFile(src)
    names = z.namelist() if z else [p.relative_to(src).as_posix() for p in src.rglob('*') if p.is_file()]
    def get(name, alt=False):
        accepted = {name, ORIGINAL_WORKBOOK} if name == 'trials.xlsx' else {name}
        hits = [n for n in names if Path(n).name in accepted
                and (ALT in Path(n).parts)==alt and '__MACOSX' not in n]
        require(len(hits)==1, f'Expected one copy of {name} (sensitivity={alt}). Found {len(hits)}.')
        buf = io.BytesIO(z.read(hits[0]) if z else (src/hits[0]).read_bytes())
        if name.endswith('.xlsx'):
            with pd.ExcelFile(buf,engine='openpyxl') as book:
                trials=book.parse('Trials')
                stages={}
                if 'Data checks' in book.sheet_names:
                    for row in book.parse('Data checks',header=None).itertuples(index=False,name=None):
                        if len(row)<4:
                            continue
                        stage=re.search(r'stage\s*([13]).*conf',str(row[3]),re.I)
                        if stage:
                            stages[(str(row[0]).strip(),str(row[1]).strip())]='stage'+stage[1]
                trials.attrs['confidence_stages']=stages
                return trials
        return pd.read_csv(buf, encoding='utf-8-sig')
    try:
        return (get('Background Questionnaire_sorted.csv'),get('trials.xlsx'),
                get('gaze_features_trial.csv'),get('aoi_trial.csv'),get('aoi_trial.csv',True),
                get('aoi_long.csv'),get('segment_level.csv'))
    finally:
        if z:
            z.close()

def join(left,right,key=KEY,many=False):
    """Check keys, row matches and shared columns before returning the merged table."""
    require(not left[key].isna().any().any() and not right[key].isna().any().any(),'Missing merge key')
    dup = left.columns.intersection(right.columns).difference(key)
    result = left.merge(right, on=key, how='outer', validate='m:1' if many else '1:1',
                        indicator=True, suffixes=('','_check'))
    require(result._merge.eq('both').all(),f'Unmatched rows for {key} {result._merge.value_counts().to_dict()}')
    for col in dup:
        pd.testing.assert_series_equal(result[col],result.pop(col+'_check'),check_names=False,
                                       check_dtype=False,rtol=1e-6,atol=1e-6)
    return result.drop(columns='_merge')

def participants(q):
    prefixes = ['Order','Timestamp','Your name','What is your age','What is your gender',
                'What is your highest','How would you rate','In the main task','How often do you use',
                'What do you mainly','When you ask','When an AI','How much do you trust','How familiar']
    require(len(q.columns)==len(prefixes) and all(c.startswith(p) for c,p in zip(q.columns,prefixes)),
            'Check the names and order of the questionnaire columns.')
    p=q.iloc[:,[0,*range(3,14)]].copy()
    p.columns='participant_id age gender education english_reading expected_accuracy_pct ai_usage_frequency ai_purposes perceived_ai_accuracy_pct ai_verification_frequency ai_trust ai_familiarity'.split()
    for c in ['expected_accuracy_pct','perceived_ai_accuracy_pct']:
        values=p[c].astype('string').str.extract(r'^(\d+)%',expand=False)
        require(values.isna().equals(p[c].isna()),c+' contains an invalid percentage.')
        p[c]=values.astype('Int64')
    require(p[PID].is_unique,'Duplicate participant ID in the questionnaire')
    return encode_survey(p).sort_values(PID)

# Keep the original responses. These codes give ranks only. No scaling or imputation here.
LEVELS = {
    'ai_usage_frequency': ['Never','Less than once a month','A few times a month',
                           'A few times a week','Daily'],
    'ai_verification_frequency': ['Never','Rarely','Sometimes','Often','Always'],
    'ai_familiarity': ['Not at all','Slightly','Moderately','Very','Extremely'],
}

def encode_survey(p):
    for column, levels in LEVELS.items():
        raw=p[column].astype('string').str.strip()
        mapping={label.casefold():i for i,label in enumerate(levels)}
        code=raw.str.casefold().map(mapping)
        p[column+'_ord']=code.astype('Int64')
        # Flag unknown responses and leave their codes blank.
        p[column+'_unmapped']=raw.notna() & code.isna()
    for column in ['ai_trust','english_reading','age']:
        p[column]=pd.to_numeric(p[column],errors='raise')
    for column in ['gender','education','ai_purposes']:
        raw=p[column].astype('string').str.strip().replace('',pd.NA)
        tokens=raw.str.split(';').apply(
            lambda x: {v.strip() for v in x if v.strip()} if isinstance(x,list) else set())
        for label in sorted(set().union(*tokens)):
            slug=re.sub('[^a-z0-9]+','_',label.lower().replace('’','').replace("'","")).strip('_')
            name=column+'__'+slug
            require(slug and name not in p,'Cannot create a unique category name for '+column)
            p[name]=tokens.map(lambda values: label in values).astype('Int64').mask(raw.isna())
    return p

def add_provenance(t):
    """Use the trial notes to track the sources of answers and confidence ratings separately."""
    notes=t.note.fillna('').str.lower()
    t['answer_source']='recorded'
    t['answer_source_detail']='on_answer_page'
    t['confidence_source']='recorded'
    t['confidence_source_detail']='recorded'
    t['confidence_report_stage']=''
    t['has_participant_report']=notes.str.contains('later reported|later recalled')
    early=notes.str.contains('out of step|out-of-step|on the review page')
    recalled=notes.str.contains('later reported choosing')
    conf_report=notes.str.contains('later reported meaning')
    missing=t.final_confidence.isna()
    for mask,source,detail in [
        (recalled,'participant_report','recalled_choice'),
        (early,'inferred','key_on_review_page'),
        (t.assumed_answer,'inferred','assumed_unchanged')]:
        t.loc[mask,'answer_source']=source
        t.loc[mask,'answer_source_detail']=detail
    t.loc[conf_report,'confidence_source']='participant_report'
    t.loc[conf_report,'confidence_source_detail']='reported_percentage'
    t.loc[conf_report,'confidence_report_stage']='check_data_checks'
    stages=t.attrs.get('confidence_stages',{})
    for i in t.index[conf_report]:
        key=(f'Participant{t.at[i,PID]}',str(t.at[i,'item_id']))
        if key in stages:
            t.at[i,'confidence_report_stage']=stages[key]
    t.loc[missing,'confidence_source']='missing'
    t.loc[missing,'confidence_source_detail']='missing_final'
    unknown=t.has_note & ~(early | recalled | conf_report | t.assumed_answer | missing)
    t.loc[unknown,'answer_source']='needs_review'
    t.loc[unknown,'answer_source_detail']='unclassified_note'
    t['recorded_answer_only']=t.answer_source.eq('recorded')
    t['no_correction_or_inference']=~t.has_note

def page_events(stream):
    """Read screen and keyboard events in chunks to limit memory use."""
    fields=['Recording timestamp','Event','Event value']
    for part in pd.read_csv(stream,sep='\t',encoding='utf-8-sig',usecols=fields,
                            dtype=str,keep_default_na=False,chunksize=60000,quoting=3):
        events=part.loc[part.Event.isin(['ImageStimulusStart','KeyboardEvent']),fields]
        for ts,event,value in events.itertuples(index=False,name=None):
            yield int(ts),event,value.strip()

def extract_rt(stream,pid,expected):
    # Tobii timestamps are in microseconds. Check the units against known reading times.
    pages=[]
    for ts,event,value in page_events(stream):
        if event=='ImageStimulusStart':
            pages.append((ts,re.sub(r'\.png$','',value,flags=re.I),[]))
        elif pages:
            pages[-1][2].append((ts,value))
    expected=expected.set_index('item_id')
    observed={}
    duration_ratios=[]
    for idx,(start,name,keys) in enumerate(pages):
        item=name.split('_',1)[0]
        if item not in expected.index:
            continue
        if name==item+'_1_read' and idx+1<len(pages):
            duration=expected.at[item,'stage1_reading_s']
            if duration>0 and pages[idx+1][1]==item+'_2_answer_initial':
                duration_ratios.append((pages[idx+1][0]-start)/1e6/duration)
        if name!=item+'_2_answer_initial':
            continue
        require(item not in observed,f'P{pid} {item} has a duplicate initial answer screen.')
        nxt=pages[idx+1] if idx+1<len(pages) else None
        valid=[(ts,k.upper()) for ts,k in keys if k.upper() in ('Y','N')]
        status='ok'
        if not nxt or nxt[1]!=item+'_3_conf_initial':
            status='unexpected_next_page'
        elif not valid:
            status='no_yn_key'
        elif len(keys)!=1:
            status='multiple_keys'
        elif valid[0][1]!=expected.at[item,'initial_answer']:
            status='answer_mismatch'
        elif not start<valid[0][0]<=nxt[0]:
            status='time_order_error'
        observed[item]=dict(initial_rt_status=status,initial_rt_key_count=len(keys),
            initial_rt_s=(valid[0][0]-start)/1e6 if status=='ok' else np.nan)
    require(duration_ratios and 0.8<np.median(duration_ratios)<1.2,
            f'Check timestamp units and reading screen names for P{pid}.')
    require(observed,f'No initial answer screens found for P{pid}.')
    return [{PID:pid,'item_id':item,**observed.get(item,dict(
            initial_rt_status='page_missing',initial_rt_key_count=pd.NA,initial_rt_s=np.nan))}
            for item in expected.index]

def initial_times(src,base):
    records=[]
    with ExitStack() as stack:
        outer=None if src.is_dir() else stack.enter_context(ZipFile(src))
        names=outer.namelist() if outer else [p.relative_to(src).as_posix()
                                             for p in src.rglob('*') if p.is_file()]
        for pid,block in base.groupby(PID):
            stem=f'Participant{pid}'
            hits=[n for n in names if Path(n).name in (stem+'.zip',stem+'.tsv')
                  and '__MACOSX' not in n]
            require(len(hits)==1,f'Expected one ZIP or TSV for {stem}. Found {len(hits)}.')
            name=hits[0]
            print('Reading RT:',stem,flush=True)
            with ExitStack() as files:
                stream=files.enter_context(outer.open(name) if outer else (src/name).open('rb'))
                if name.endswith('.zip'):
                    inner=files.enter_context(ZipFile(io.BytesIO(stream.read())))
                    members=[m for m in inner.namelist() if Path(m).name==stem+'.tsv']
                    require(len(members)==1,stem+' must contain exactly one matching TSV file.')
                    stream=files.enter_context(inner.open(members[0]))
                records.extend(extract_rt(stream,pid,block))
    rt=pd.DataFrame(records)
    require(rt.initial_rt_s.notna().any(),'No valid response times found. Check the event format.')
    rt['initial_rt_valid']=rt.initial_rt_status.eq('ok')
    return rt

def behavior(t):
    header='Participant|List|Order (1-12)|Half|Item|Difficulty|Condition|Correct answer|AI advice|Stage 1 answer|Stage 1 correct|Stage 1 confidence (%)|Stage 3 answer|Stage 3 correct|Stage 3 confidence (%)|Change|Switched answer|Confidence change|Followed AI|Influence on answer (1-8)|Influence on confidence (1-8)|Stage 1 reading time (s)|Stage 2 review time (s)|Note'
    require(list(t)==header.split('|'),'Check the column names and order in the Trials sheet.')
    t=t.copy()
    t.columns='participant_id list_id trial_order half item_id difficulty condition gold_answer ai_answer initial_answer initial_accuracy initial_confidence_pct final_answer final_accuracy final_confidence_pct answer_change switched_answer confidence_change_pp followed_ai influence_judgment influence_confidence stage1_reading_s stage2_review_s note'.split()
    t[PID]=t[PID].str.extract(r'^Participant(\d+)$',expand=False).astype(int)
    require(not t.duplicated([PID,'item_id']).any() and not t.duplicated([PID,'trial_order']).any(),'Duplicate item or trial number for a participant')
    counts=pd.crosstab(t[PID],t.condition)
    require(set(counts)=={'NoAI','Correct','Incorrect'} and counts.eq(4).all().all(),'Expected four trials per participant in each of the three conditions.')
    t['ai_present']=t.condition.ne('NoAI')
    t['ai_answer']=t.ai_answer.replace('-',np.nan)
    require(t.ai_answer.notna().equals(t.ai_present) and t.ai_answer.eq(t.gold_answer).equals(t.condition.eq('Correct')),'AI advice does not match the trial condition.')
    t['ai_agreement_state']=np.select([~t.ai_present,t.ai_answer.eq(t.initial_answer)],['no_ai','agree'],default='disagree')
    for c in ['influence_judgment','influence_confidence']:
        t[c]=t[c].astype('Int64')
        require(t[c].dropna().between(1,8).all() and t.loc[~t.ai_present,c].isna().all(),'Invalid influence code for this condition')
    for s in ['initial','final']:
        acc=t[s+'_accuracy']
        require(t[s+'_answer'].isin(['Y','N']).all() and acc.eq(t[s+'_answer'].eq(t.gold_answer)).all(),s+' answer or correctness label is inconsistent with the answer key.')
        conf=t[s+'_confidence_pct']/100
        require(conf.dropna().between(.5,1).all(),s+' confidence must be between 50% and 100%.')
        t[s+'_confidence']=conf
        t[s+'_bias']=conf-acc
        t[s+'_confidence_brier']=(conf-acc)**2
    require(np.allclose(t.final_confidence_pct-t.initial_confidence_pct,t.confidence_change_pp,equal_nan=True),'The change in confidence does not match the two ratings.')
    t['accuracy_change']=t.final_accuracy-t.initial_accuracy
    t['bias_change']=t.final_bias-t.initial_bias
    t['has_note']=t.note.notna()
    t['assumed_answer']=t.note.str.contains('assumed unchanged',case=False,na=False)
    add_provenance(t)
    t['confidence_brier_change']=t.final_confidence_brier-t.initial_confidence_brier
    t['eligible_h1']=t.bias_change.notna()
    return t

def build(src):
    q,t,g,main,alt,long,seg=load(src)
    p=participants(q)
    base=join(join(behavior(t),p,[PID],True),g)
    base=join(base,initial_times(src,base),[PID,'item_id'])
    evidence=long[long.aoi.isin(['E1','E2','E3'])]
    words=evidence.pivot(index=KEY,columns=['stage','aoi'],values='words')
    require(words.shape[1]==6 and words.gt(0).all().all() and words.Stage1.equals(words.Stage2),'Check evidence word counts across the two stages.')
    base=join(base,words.Stage1.sum(axis=1).rename('evidence_word_count').reset_index())
    def trial(aoi,version):
        out=join(base,aoi).sort_values([PID,'trial_order']).reset_index(drop=True)
        for stage in ['stage1','stage2']:
            den=sum(out[f'{stage}_E{i}_dwell_ms'] for i in [1,2,3])
            share=out[stage+'_critical_dwell_ms']/den.replace(0,np.nan)
            require(np.allclose(share,out[stage+'_critical_evidence_share'],atol=1e-5,equal_nan=True),'The critical evidence share does not match the dwell times.')
        require(out.both_stages_valid.equals(out.stage1_quality_pass & out.stage2_quality_pass),'The trial and stage quality flags disagree.')
        for target in ['confidence','accuracy']:
            out['eligible_h3_'+target]=out.both_stages_valid & out['final_'+target].notna()
            out['eligible_h3_'+target+'_with_rt']=out['eligible_h3_'+target] & out.initial_rt_valid
        out['mapping_version']=version
        return out
    m=trial(main,'main')
    a=trial(alt,ALT)
    other=m.item_id.ne('R02')
    pd.testing.assert_frame_equal(m[other].drop(columns='mapping_version'),a[other].drop(columns='mapping_version'))
    for df,sentence in [(m,'E1'),(a,'E3')]:
        for stage in ['stage1','stage2']:
            require(df.loc[~other,stage+'_critical_sentence'].eq(sentence).all(),'Unexpected critical sentence for R02')
    ai=m[m.ai_present]
    require(seg.stage.eq('Stage2').all() and seg.aoi.map({'P1':2,'P2':3,'P3':4}).eq(seg.stage4_option).all(),'Check the stage and option codes for the explanation passages.')
    require(not seg.duplicated(KEY+['aoi']).any() and len(seg)==3*len(ai),'Expected three distinct explanation passages per trial with AI advice.')
    s=join(seg,ai[KEY+['influence_judgment','influence_confidence','stage2_quality_pass','has_note']],KEY,True)
    require(s.quality_pass.equals(s.stage2_quality_pass),'The passage and Stage 2 quality flags disagree.')
    s['segment_position']=s.stage4_option-1
    for task in ['confidence','judgment']:
        choice=s['influence_'+task]
        s['selected_for_'+task]=choice.eq(s.stage4_option).astype('Int64')
        s['eligible_h2_'+task]=s.quality_pass & choice.between(2,4).fillna(False)
    s=s.sort_values([PID,'trial_order','segment_position'])
    return dict(master_participant=p,master_trial=m,master_segment=s,master_trial_sensitivity=a)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    home=Path(__file__).resolve().parent
    archives = (home / ORIGINAL_ARCHIVE, home / 'materials.zip')
    default_source = next((p for p in archives if p.is_file()), home)
    parser.add_argument('source', nargs='?', type=Path, default=default_source)
    parser.add_argument('--out',type=Path,default=None)
    args=parser.parse_args()
    tables=build(args.source)
    m,s=tables['master_trial'],tables['master_segment']
    report={k:list(v.shape) for k,v in tables.items()}
    for col in ['answer_source','answer_source_detail','confidence_source','initial_rt_status']:
        report[col]=m[col].value_counts().to_dict()
    report['ordinal_codes']={c:dict(enumerate(levels)) for c,levels in LEVELS.items()}
    p=tables['master_participant']
    report['unmapped_levels']={c:p.loc[p[c+'_unmapped'],c].unique().tolist() for c in LEVELS}
    for target in ['confidence','accuracy']:
        name='eligible_h3_'+target+'_with_rt'
        report[name]=int(m[name].sum())
    for c in ['eligible_h1','eligible_h3_confidence','eligible_h3_accuracy','has_note','assumed_answer','stage2_short_review']:
        report[c]=int(m[c].sum())
    for task in ['confidence','judgment']:
        subset=s[s['eligible_h2_'+task]]
        report['h2_'+task+'_trials']=len(subset.drop_duplicates(KEY))
        report['h2_'+task+'_participants']=subset[PID].nunique()
    report['missing_final_confidence']=m.loc[m.final_confidence.isna(),KEY].to_dict('records')
    dest=args.out or home/'dataset_outputs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    dest.mkdir(parents=True,exist_ok=False)
    for name,frame in tables.items():
        frame.to_csv(dest/(name+'.csv'),encoding='utf-8-sig',index=False)
    audit=KEY+['initial_answer','initial_rt_s','initial_rt_status','initial_rt_key_count',
               'answer_source','answer_source_detail','confidence_source','confidence_report_stage','note']
    m.loc[m.has_note | ~m.initial_rt_valid,audit].to_csv(
        dest/'review_flags.csv',encoding='utf-8-sig',index=False)
    summary=json.dumps(report,indent=2,ensure_ascii=False)
    (dest/'validation.json').write_text(summary,encoding='utf-8')
    print(summary, dest, sep='\n')

if __name__=='__main__':
    main()
