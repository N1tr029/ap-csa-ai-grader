"""Read explicit printed awards only after the nine predictions are sealed."""
import hashlib,json,re,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
import pdfplumber

ROOT=Path(__file__).resolve().parents[1]

def claims(text):
    result={}
    patterns=[
        (r'\bpoint\s+([1-9])\s+was\s+(not\s+)?earned',lambda m:[(m[1],not bool(m[2]))]),
        (r'\bearned\s+point\s+([1-9])\b',lambda m:[(m[1],True)]),
        (r'\bdid\s+not\s+earn\s+point\s+([1-9])\b',lambda m:[(m[1],False)]),
        (r'\bpoints\s+([1-9])\s+and\s+([1-9])\s+were\s+(not\s+)?(?:both\s+)?earned',lambda m:[(m[1],not bool(m[3])),(m[2],not bool(m[3]))])
    ]
    for pattern,awards in patterns:
        for m in re.finditer(pattern,text,re.I):
            for number,value in awards(m):
                point='p'+number
                if point in result and result[point]['awarded']!=value:raise ValueError('Conflicting explicit award '+point)
                result.setdefault(point,{'awarded':value,'source_excerpt':m[0],
                                         'context':text[max(0,m.start()-220):min(len(text),m.end()+260)]})
    if set(result)!={f'p{i}' for i in range(1,10)}:raise ValueError('Missing explicit awards: '+str(result))
    return result

def main():
    root=ROOT;out=root/'data/fresh-transfer-2019-q2-q4-v1'
    if (out/'reference_labels.jsonl').exists():raise ValueError('Preserve original reference labels')
    manifest=json.loads((root/'runs/jev-frozen-transfer-v1-2019/prediction-manifest.json').read_text())
    assert manifest['complete_responses']==9 and manifest['reference_labels_or_scores_opened'] is False
    run=root/'runs/jev-frozen-transfer-v1-2019'
    for name,sha in manifest['evidence_sha256'].items():assert hashlib.sha256((run/name).read_bytes()).hexdigest()==sha
    commit=subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,text=True,check=True).stdout.strip()
    assert subprocess.run(['git','cat-file','-e',commit+':runs/jev-frozen-transfer-v1-2019/predictions.jsonl'],cwd=root).returncode==0
    catalog=json.loads((root/'research/archive-2019-source-catalog.json').read_text())
    rows=[];sources=[]
    for q,pages in [(2,[10,11]),(3,[12,13]),(4,[12,13])]:
        source=next(s for s in catalog['sources'] if s['original'].endswith(f'ap19-apc-computer-science-a-q{q}.pdf'))
        assert hashlib.sha256((root/source['path']).read_bytes()).hexdigest()==source['sha256']
        with pdfplumber.open(root/source['path']) as pdf:
            text=' '.join(pdf.pages[n-1].extract_text(x_tolerance=3,y_tolerance=5) for n in pages)
        text=re.sub(r'\s+',' ',text)
        blocks=re.split(rf'Sample:\s*{q}([ABC])\s+Score:\s*(\d+)',text)
        assert len(blocks)==10
        for i in range(1,len(blocks),3):
            letter,total,commentary=blocks[i:i+3];evidence=claims(commentary);points={p:e['awarded'] for p,e in evidence.items()}
            assert sum(points.values())==int(total),'A deduction or source discrepancy must be explicitly resolved, not fitted.'
            rows.append({'id':f'2019-q{q}-{letter}','points':points,'total_score':int(total),'penalty':0,'penalty_records':[],
                         'point_label_evidence':evidence,'commentary':commentary,'source_url':source['url'],
                         'source_pdf_sha256':source['sha256'],'source_pages':[pages[0]] if letter=='A' or (q==2 and letter=='B') else [pages[1]],
                         'label_origin':'Every award explicitly stated in published commentary; point sum independently checked against printed score. No code repair or label inferred from model output.',
                         'predictions_committed_before_label_opening':commit})
        sources.append({'question':q,'pdf_sha256':source['sha256'],'commentary_pages':pages})
    assert len(rows)==9
    (out/'reference_labels.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
    (out/'reference-label-manifest.json').write_text(json.dumps({'created_at':datetime.now(timezone.utc).isoformat(),
        'reference_labels_opened_after_prediction_commit':commit,'prediction_seal':manifest['sealed_evidence_digest'],
        'all_81_awards_explicitly_source_verified':True,'sources':sources,
        'immutable_question_response_files_changed':False,'transcription_repaired_from_labels':False},indent=2)+'\n')
    print(json.dumps({'explicit_reference_responses':9,'explicit_point_awards':81,'predictions_precede_labels_commit':commit}))

if __name__=='__main__':main()
