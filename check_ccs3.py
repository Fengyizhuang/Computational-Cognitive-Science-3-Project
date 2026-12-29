"""Check the CCS3 study and its archived predictions without refitting any models.

Read a private ZIP or master directory. Only aggregate outputs are produced.
The default mode expects one run each of Steps 06, 07 and 08.
"""
from contextlib import redirect_stdout
import io
import argparse
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import stats

ID = 'participant_id'
ITEM = 'item_id'
ARMS = ['NoAI', 'Correct', 'Incorrect']
OUTCOMES = ['Accuracy (pp)', 'Confidence (pp)', 'Bias (pp)', 'Brier']
KEY = [ID, ITEM]


def inputs(path, base_only):
    """Read the archived analysis set or an equivalent master directory, read-only."""
    steps = {'main': 'model_C_v2_', 'supplement': 'supplement_v1_', 'matched': 'matched_v1_'}
    if base_only:
        steps = {'main': steps['main']}

    def unique(matches, description):
        matches = list(matches)
        if len(matches) != 1:
            raise ValueError(f'Expected one {description}, found {len(matches)}. '
                             'Choose the master directory with a single run of each step.')
        return matches[0]

    def read_tables(names, load):
        # Match the primary study only. Never mix sensitivity subsets or runs.
        runs = {}
        for tag, prefix in steps.items():
            name = unique((f for f in names if f.startswith(prefix)
                           and f.count('/') == 1 and f.endswith('/predictions_confidence.csv')),
                          prefix + '*/predictions_confidence.csv')
            parent = name.split('/')[0]
            runs[tag] = {'confidence': load(name)}
            if not base_only:
                runs[tag]['accuracy'] = load(parent + '/predictions_accuracy.csv')
        return load('master_trial.csv'), runs

    if path.is_dir():
        members = [f.relative_to(path).as_posix() for f in path.glob('*/predictions_*.csv')]
        m, runs = read_tables(members, lambda name: pd.read_csv(path / name))
    else:
        with ZipFile(path) as archive:
            members = archive.namelist()
            trial = unique((n for n in members if n.split('/')[-1] == 'master_trial.csv'
                            and '__MACOSX' not in n.split('/')), 'master_trial.csv')
            root = trial[:-len('master_trial.csv')]
            def load(name):
                with archive.open(root + name) as fp:
                    return pd.read_csv(fp)
            m, runs = read_tables([f[len(root):] for f in members if f.startswith(root)], load)
    m = m.sort_values([ID, 'trial_order']).reset_index(drop=True)
    assert len(m) == 252 and m[ID].nunique() == 21 and not m.duplicated(KEY).any()
    assert m.groupby([ID, 'condition']).size().eq(4).all()
    assert m.final_confidence_pct.isna().sum() == 1 and m.initial_confidence_pct.notna().all()
    assert m.has_note.sum() == 8
    for stage in ['initial', 'final']:
        assert m[stage + '_answer'].eq(m.gold_answer).eq(m[stage + '_accuracy']).all()
    for tag, run in runs.items():
        for target, table in run.items():
            cols = KEY + ['trial_order', 'condition']
            expected = m.loc[m['eligible_h3_' + target], cols + ['final_' + target, 'initial_confidence']]
            checked = expected.merge(table, on=cols, how='inner', validate='one_to_one',
                                     suffixes=('_master', ''))
            assert len(checked) == len(expected) == len(table) == (237 if target=='confidence' else 238)
            truth = checked['final_' + target]
            if tag == 'main':
                assert np.allclose(truth, checked.y)
                if target == 'confidence':
                    assert np.allclose(checked.initial_confidence, checked.persist)
            else:
                assert np.allclose(checked.initial_confidence_master, checked.initial_confidence)
                assert np.allclose(checked.observed, truth)
                assert np.allclose(checked.label_cut, .9 if target == 'confidence' else .5)
                assert checked.y.eq(truth.ge(checked.label_cut)).all()
                if target == 'confidence':
                    assert checked.persist_class.eq(checked.initial_confidence.ge(checked.label_cut)).all()
                    cuts = {i: truth.loc[checked[ID].ne(i)].median() for i in checked[ID].unique()}
                    assert np.allclose(checked[ID].map(cuts), checked.label_cut)
    return m, runs


def holm(values):
    order = np.argsort(values)
    adjusted = np.maximum.accumulate(values[order] * np.arange(len(order), 0, -1))
    return np.minimum(1, adjusted[np.argsort(order)])


def exact_p(x):
    # Conditional signed-rank null. Double the midranks to use integer indices.
    d = x[x != 0]
    ranks = np.rint(2 * stats.rankdata(abs(d))).astype(int)
    ways = np.ones(1, dtype=np.int64)
    for r in ranks:
        ways = np.pad(ways, (0, r)) + np.pad(ways, (r, 0))
    cut = min(ranks[d > 0].sum(), ranks[d < 0].sum())
    return min(1., 2 * ways[:cut + 1].sum() / ways.sum())


def contrasts(m):
    # Recalculate correctness from literal responses, including in every recoding.
    a0 = m.initial_answer.eq(m.gold_answer).astype(int)
    a1 = m.final_answer.eq(m.gold_answer).astype(int)
    c0, c1 = m.initial_confidence_pct, m.final_confidence_pct
    b0, b1 = c0 - 100 * a0, c1 - 100 * a1
    change = pd.DataFrame({'a': 100 * (a1 - a0), 'c': c1 - c0, 'b': b1 - b0,
                           'loss': (b1 ** 2 - b0 ** 2) / 10000})
    # Accuracy uses all trials. For each of the other measures, one change is missing.
    means = change.groupby([m[ID], m.condition]).mean().unstack()
    delta = np.round([means[k][arm] - means[k]['NoAI']
                      for k in change for arm in ARMS[1:]], 10)
    p = stats.wilcoxon(delta, axis=1, zero_method='wilcox', correction=False,
                       alternative='two-sided', method='asymptotic').pvalue
    return delta, holm(p)


def report(m, pred):
    print('Accuracy uses all trials. Confidence and bias use paired ratings.')
    for arm in ARMS:
        a = m[m.condition.eq(arm)]
        q = a.dropna(subset=['final_confidence_pct'])
        c0, c1 = q.initial_confidence_pct.mean(), q.final_confidence_pct.mean()
        b0, b1 = c0 - 100 * q.initial_accuracy.mean(), c1 - 100 * q.final_accuracy.mean()
        print(f'{arm:10}  correct {a.initial_accuracy.sum()} -> {a.final_accuracy.sum()} of {len(a)},'
              f' paired n={len(q)}, confidence {c0:.3f} -> {c1:.3f}, bias {b0:+.3f} -> {b1:+.3f}')
    print('\nAnswer paths, pooled across trials (descriptive only)')
    groups = []
    for arm, i, j in [('Incorrect', 1, 1), ('Incorrect', 1, 0),
                      ('Incorrect', 0, 0), ('NoAI', 0, 0)]:
        q = m[m.condition.eq(arm) & m.initial_accuracy.eq(i) & m.final_accuracy.eq(j)]
        c0, c1 = q.initial_confidence_pct, q.final_confidence_pct
        print(f'{arm:10}  {i}->{j}  n={len(q)}, readers={q[ID].nunique()}, '
              f'{c0.mean():.3f} -> {c1.mean():.3f}, change={(c1-c0).mean():+.3f} pp, '
              f'ratings up={(c1>c0).sum()}, review={q.stage2_review_s.mean():.3f} s')
        groups.append(set(q[ID]))
    print('Readers contributing persistent errors in both conditions:', len(groups[2] & groups[3]))
    print('\nMean contrasts in change vs No AI. Percentile intervals are unadjusted.')
    print('Outcome         Advice       Estimate       95% interval         Holm(normal) Holm(exact)')
    delta, pc = contrasts(m)
    pe = holm(np.array([exact_p(z) for z in delta]))
    for k, z in enumerate(delta):
        boot = np.random.default_rng(20261221).choice(z, (10000, len(z))).mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f'{OUTCOMES[k//2]:16}{ARMS[1+k%2]:11} {z.mean():+9.4f}  '
              f'[{lo:+9.4f},{hi:+9.4f}]    {pc[k]:.6f}    {pe[k]:.6f}')
    print('\nHeld-out errors from the archived predictions, 237 trials')
    print('Model               MAE (pp)   RMSE (pp)  |error| >= 20 pp')
    models = ['persist', 'agree_median', 'A16', 'B', 'C', 'A11', 'C11', 'A16_block',
              'C_block', 'A16_adaptive', 'B_adaptive', 'C_adaptive']
    for name in models:
        err = 100 * (pred[name] - pred.y).abs()
        print(f'{name:17} {err.mean():9.4f} {np.sqrt((err**2).mean()):11.4f} {int((err >= 20-1e-10).sum()):10}')


def sensitivity(m):
    if 'final_answer_source' in m:
        initial = m.initial_answer_source.ne('recorded')
        final = m.final_answer_source.ne('recorded')
        inferred = m.final_answer_source.eq('inferred')
        rating = m.initial_confidence_source.ne('recorded')
    else:
        # Legacy master data tag a reconstructed answer at trial level.
        initial = m.initial_rt_status.eq('no_yn_key') & m.answer_source.ne('recorded')
        final = m.answer_source.ne('recorded') & ~initial
        inferred = m.answer_source.eq('inferred') & final
        rating = m.confidence_report_stage.eq('stage1')
    assert (initial.sum(), final.sum(), inferred.sum(), rating.sum()) == (1, 5, 4, 1)
    print('\nPost hoc sensitivity of the signed bias contrast (Incorrect minus No AI)')
    for label, mask, full in [('Four inferred answers', inferred, False),
                              ('All seven reconstructed responses', final, True)]:
        cells = [(k, 'final_answer', ('Y', 'N')) for k in m.index[mask]]
        if full:
            cells += [(m.index[initial][0], 'initial_answer', ('Y', 'N')),
                      (m.index[rating][0], 'initial_confidence_pct', range(50, 101, 10))]
        stats_by_coding = []
        recoded = m.copy()
        for values in product(*(allowed for _, _, allowed in cells)):
            for (row, col, _), v in zip(cells, values):
                recoded.at[row, col] = v
            delta, p = contrasts(recoded)
            stats_by_coding.append([delta[5].mean(), p[5]])
        b, p = np.asarray(stats_by_coding).T
        print(f'{label}, {len(b)} codings: {b.min():+.5f} to {b.max():+.5f} pp, '
              f'maximum Holm p (normal) {p.max():.7f}')
    d, p = contrasts(m[~m.has_note])
    print(f'Excluding all eight annotated trials: {d[5].mean():+.5f} pp, Holm p (normal) {p[5]:.7f}')


def score_classification(run, target, table, column):
    """Pooled held-out decisions. Positive class is correct, or high confidence."""
    y = table.y.to_numpy(int)
    scores = table[column].to_numpy(float)
    if not (np.isin(y, [0, 1]).all() and np.isfinite(scores).all()
            and ((scores >= 0) & (scores <= 1)).all()):
        raise ValueError(f'Invalid input to {run}/{target}/{column}')
    high = scores >= .5
    positive = y == 1
    tp = int(sum(high & positive))
    tn = int(sum(~high & ~positive))
    fp = int(sum(high & ~positive))
    fn = int(sum(~high & positive))
    sens = tp / (tp + fn)
    spec = tn / (tn + fp)
    # Training-fold prevalence is constant within each fold, hence no ranking
    # claim. A carried-forward class is a hard label rather than a probability.
    auc = np.nan
    if column not in ('prevalence', 'train_rate', 'persist_class'):
        rank_sum = stats.rankdata(scores)[positive].sum()
        n_pos, n_neg = tp + fn, tn + fp
        auc = (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    brier = np.nan if column == 'persist_class' else np.mean((scores - y)**2)
    return dict(analysis=run, target=target, model=column, n=len(y), correct_classifications=tp+tn,
                accuracy_pct=100*(tp+tn)/len(y), balanced_accuracy_pct=50*(sens+spec),
                positive_recall_pct=100*sens, negative_recall_pct=100*spec,
                TP=tp, TN=tn, FP=fp, FN=fn, AUROC=auc, Brier=brier)


def tables(runs):
    reg = runs['main']['confidence']
    rates = []
    for model in ['mean', 'persist', 'agree_median', 'A16', 'B', 'C', 'A11', 'C11',
                  'A16_block', 'C_block', 'A16_adaptive', 'B_adaptive', 'C_adaptive']:
        err = 100 * (reg[model] - reg.y).abs()
        assert np.isfinite(err).all()
        within = int((err <= 10 + 1e-10).sum())
        rates.append(dict(model=model, n=len(err), MAE_pp=err.mean(), RMSE_pp=np.sqrt((err**2).mean()),
                          within_10pp_n=within, within_10pp_pct=100*within/len(err),
                          at_least_20pp_n=int((err >= 20 - 1e-10).sum())))
    out = {'confidence_regression': pd.DataFrame(rates)}
    if 'accuracy' not in runs['main']:
        return out
    for target in ['accuracy', 'confidence']:
        rows = []
        for tag, frames in runs.items():
            if tag == 'main' and target == 'confidence':
                continue
            table = frames[target]
            if tag == 'main':
                columns = ['prevalence', 'A16', 'B', 'C', 'C_s2', 'C_viewed', 'A11', 'C11']
            else:
                columns = ['train_rate'] + [col for col in table if col.startswith(('LR_', 'RF_', 'ET_'))]
                if target == 'confidence':
                    columns.append('persist_class')
            for col in columns:
                rows.append(score_classification(tag, target, table, col))
        out['answer_correctness' if target=='accuracy' else 'high_confidence'] = pd.DataFrame(rows)
    return out


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Private materials ZIP or master directory')
    parser.add_argument('--out', type=Path, help='New directory for aggregate CSVs and text')
    parser.add_argument('--base-only', action='store_true', help='Use only master_trial and Step 06 confidence predictions')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Validation needs assertions. Run without -O.')
    if args.out and args.out.exists():
        parser.error('The output directory must be new. No files have been overwritten.')
    master, runs = inputs(args.source, args.base_only)
    frames = tables(runs)
    buf = io.StringIO()
    with redirect_stdout(buf):
        report(master, runs['main']['confidence'])
        sensitivity(master)
        if not args.base_only:
            print('\nPooled held-out classification at a 0.50 decision threshold.')
            print('Positive = correct answer, or high final confidence (rating >= 90%).')
            print('For correctness, TN = detected errors, FP = missed errors.')
            print('Threshold counts are additional descriptive checks, not new model fits.')
            for key, title in [('answer_correctness', 'Final correctness'), ('high_confidence', 'High confidence')]:
                frame = frames[key]
                show = frame[frame.analysis.eq('main') | (frame.analysis.eq('matched')
                             & frame.model.isin(['persist_class','LR_A16','LR_B23','LR_C30','RF_A16','ET_C30']))]
                print('\n' + title)
                print(show[['analysis', 'model', 'n', 'accuracy_pct', 'TP','TN','FP','FN',
                            'AUROC','Brier']].round(4).to_string(index=False, na_rep='--'))
    print(buf.getvalue(), end='')
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out/'verified_results.txt').write_text(buf.getvalue(), encoding='utf-8')
        for key, df in frames.items():
            df.to_csv(args.out/(key + '.csv'), index=False, float_format='%.10g', encoding='utf-8-sig')


if __name__ == '__main__':
    run()
