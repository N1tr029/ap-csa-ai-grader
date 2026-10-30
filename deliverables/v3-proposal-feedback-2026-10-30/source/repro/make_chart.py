import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();r=args.project.resolve()
m=json.load(open(r/'runs/jev-frozen-transfer-v1-2019/metrics.json'))
x=np.arange(9); ref=[s['reference_score'] for s in m['scores']]; pred=[s['predicted_score'] for s in m['scores']]
fig,ax=plt.subplots(figsize=(10.4,3.1));fig.patch.set_facecolor('white')
a=ax.bar(x-.18,ref,.35,color='#173c3a',label='Official published total');b=ax.bar(x+.18,pred,.35,color='#008578',label='JEV, frozen threshold 0.36')
ax.bar_label(a,padding=3,fontsize=10);ax.bar_label(b,padding=3,fontsize=10)
ax.set_ylim(0,10.7);ax.set_yticks([0,3,6,9]);ax.set_ylabel('Score out of 9');ax.set_xticks(x,[s['id'].replace('2019-','').replace('-',' ').upper() for s in m['scores']]);ax.legend(ncol=2,frameon=False,loc='upper center');ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y',color='#e2ebe7');fig.tight_layout()
fig.savefig(args.output,dpi=200)
plt.close(fig)
