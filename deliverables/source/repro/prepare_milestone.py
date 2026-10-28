"""Recalculate the milestone's post-hoc sanity check and render its compact figure."""
import argparse
import json
import statistics
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('project', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root, out = args.project, args.output
    out.mkdir(parents=True, exist_ok=True)
    gold = [json.loads(x) for x in (root/'data/processed/reference_labels.jsonl').read_text().splitlines()]
    development = [x['total_score'] for x in gold if x['id'].startswith('2025-q1-')]
    score = statistics.median(development)
    evaluation = [x for x in gold if not x['id'].startswith('2025-q1-')]
    errors = [abs(score-x['total_score']) for x in evaluation]
    check = {'label':'Post-hoc development-median constant-score sanity check',
             'development_scores':development, 'constant_score':score, 'n':len(errors),
             'exact_count':sum(e==0 for e in errors), 'within_one_count':sum(e<=1 for e in errors),
             'mae':statistics.mean(errors), 'evaluation_ids':[x['id'] for x in evaluation]}
    (out/'constant_baseline.json').write_text(json.dumps(check,indent=2)+'\n')
    cases = json.loads((root/'runs/evaluation-v1.3/case_analysis.json').read_text())
    selected = {c['id']:c for c in cases if c['condition']=='ap_policy'}
    ids = sorted(selected)
    by_condition = {k:{c['id']:c['predicted_score'] for c in cases if c['condition']==k} for k in ['rubric_only','ap_policy']}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':8.5,'svg.fonttype':'none','axes.spines.right':False,'axes.spines.top':False})
    fig, ax = plt.subplots(figsize=(5.5,2.2),layout='constrained')
    series=[('Official human',[selected[i]['reference_score'] for i in ids],'#173c3a'),
            ('Rubric only',[by_condition['rubric_only'][i] for i in ids],'#a5b6b0'),
            ('AP policy',[by_condition['ap_policy'][i] for i in ids],'#087f73')]
    for j,(name,values,color) in enumerate(series):
        ax.bar([i+(j-1)*.25 for i in range(len(ids))],values,width=.23,label=name,color=color,zorder=3)
    ax.set_xticks(range(len(ids)),[i.removeprefix('2025-').upper().replace('-',' ') for i in ids])
    ax.set_yticks([0,3,6,9]);ax.set_ylim(0,9.8);ax.set_ylabel('Score / 9')
    ax.grid(axis='y',alpha=.2,zorder=0);ax.legend(loc='upper center',ncol=3,bbox_to_anchor=(.5,1.19),frameon=False)
    fig.savefig(out/'score_comparison.png',dpi=300)
    fig.savefig(out/'score_comparison.svg')
    svg=out/'score_comparison.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    plt.close(fig)
    print(json.dumps(check))

if __name__ == '__main__':main()
