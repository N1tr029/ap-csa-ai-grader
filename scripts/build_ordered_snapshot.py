"""Build a fresh immutable corpus with corrected mixed-font rubric word order."""
import copy
import hashlib
import json
import sys
from pathlib import Path
from extract_ordered_rubrics import extract_ordered
from build_scoped_contracts import page_heading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from csa_grader.core import load_dataset, digest, write_json
from csa_grader.pointwise import apply_question_contracts, ensure_development_year


def main():
    out = ROOT / 'data/development-multiyear-v4'
    contract_file = ROOT / 'data/question_contracts_v8_ordered.json'
    if out.exists() or contract_file.exists(): raise ValueError('Preserve existing snapshots; choose fresh outputs')
    questions, cases, gold, source_datasets = {}, [], {}, []
    contracts = {'format': 'v8: original official rubric words grouped across mixed-font baseline offsets; source part headings retained', 'questions': {}}
    for folder in [ROOT / 'data/development-multiyear-v3', ROOT / 'data/development-2021-archived']:
        q,c,g = load_dataset(folder)
        if questions.keys() & q.keys() or gold.keys() & g.keys(): raise ValueError('Overlapping source dataset')
        questions.update(q);cases.extend(c);gold.update(g)
        contracts['questions'].update(json.loads((folder / 'question_contracts.json').read_text())['questions'])
        source_datasets.append({'path': str(folder.relative_to(ROOT)), 'sha256': digest({'questions':q, 'cases':c, 'labels':g})})
    differences = []
    for qid, question in questions.items():
        ensure_development_year(question)
        year, number = question['year'], question['question_number']
        if year not in {2021,2022,2024,2025}: raise ValueError('Only recovered development source years')
        raw = ROOT / ('data/raw' if year == 2025 else f'data/raw/history/{year}')
        pdf = raw / f'ap{year % 100}-apc-computer-science-a-q{number}.pdf'
        contract = contracts['questions'][qid]
        actual_hash = hashlib.sha256(pdf.read_bytes()).hexdigest()
        if actual_hash != contract['rubric_source']['pdf_sha256']: raise ValueError('Original differs from provenance: '+qid)
        old = copy.deepcopy(contract['rubric_points']);cells = extract_ordered(pdf);scope = None
        for page in sorted({c['source_page'] for c in cells.values()}):
            scope = page_heading(pdf, page) or scope
            for cell in cells.values():
                if cell['source_page'] != page: continue
                cell['scope'] = dict(scope) if scope else {'part': None, 'heading': 'Whole class response', 'source_page': page}
                if qid == '2021-q4' and cell['scope']['heading'] == 'isNonZero':
                    cell['scope'].update(original_heading='isNonZero', heading='isNonZeroRow', alias_source='Explicit method declaration in original question; rubric heading is abbreviated. No response code or labels used.')
        for point, cell in cells.items():
            if old[point]['criterion'] != cell['criterion'] or old[point]['decision_rules'] != cell['decision_rules']:
                differences.append({'question_id':qid, 'point':point, 'previous_criterion':old[point]['criterion'],
                    'ordered_criterion':cell['criterion'], 'previous_rules':old[point]['decision_rules'], 'ordered_rules':cell['decision_rules']})
        contract['rubric_points'] = cells
        contract['rubric_source'].update(method='Versioned coordinate-column extraction with 5-point line grouping for mixed proportional/monospace fonts; labels and sample code unused.', extraction_script_sha256=hashlib.sha256((ROOT / 'scripts/extract_ordered_rubrics.py').read_bytes()).hexdigest())
        # The inference adapter uses question.criteria; update it in this fresh
        # dataset as well as the contract, preserving the original snapshots.
        question['criteria'] = {p:c['criterion'] for p,c in cells.items()}
        question['rubric'] = '\n\n'.join(f"{p[1:]} {c['criterion']}\n{c['decision_rules']}" for p,c in cells.items())
    apply_question_contracts(questions, contracts)
    out.mkdir()
    write_json(out / 'questions.json', list(questions.values()))
    write_json(out / 'question_contracts.json', contracts)
    write_json(contract_file, contracts)
    for name,rows in [('responses',cases),('reference_labels',list(gold.values()))]:
        (out / (name+'.jsonl')).write_text(''.join(json.dumps(row)+'\n' for row in rows))
    write_json(out / 'manifest.json', {'role':'Additional older development data; prepared successor only, active round 10 data unchanged',
        'responses':len(cases), 'point_labels':sum(len(g['points']) for g in gold.values()), 'sources':source_datasets,
        'penalty_bearing_responses':[g['id'] for g in gold.values() if g['penalty']],
        'excluded_before_inference_audits':['data/development-2022-archived/excluded_before_inference.json','data/development-2021-archived/excluded_before_inference.json'],
        'reserved_2023_or_2026_content_used':False})
    write_json(ROOT / 'research/ordered-rubric-extraction-audit.json', {'role':'Source extraction correction only; no new accuracy result',
        'cause':'Proportional and monospace PDF words have different vertical metrics; the old 2-point line tolerance sometimes displaced words and changed word order.',
        'method':'5-point grouping within a table column, retaining original left-to-right word positions; original PDFs and all evaluated snapshots preserved.',
        'changed_cells':len(differences), 'differences':differences,
        'abbreviated_heading':'2021 Q4 source rubric says isNonZero; the explicit question declares isNonZeroRow. Original heading preserved alongside that source-only alias.'})
    load_dataset(out)
    print(json.dumps({'responses':len(cases), 'points':len(cases)*9, 'changed_cells':len(differences)}))


if __name__ == '__main__': main()
