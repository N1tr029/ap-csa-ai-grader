"""Prepare 2019 Q1 only, preserving source-specific penalties and pre-label scans."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROWS = [
 ('Initializes a numeric variable', [], ['use the variable for loop control only']),
 ('Loops through each necessary year in the range', [], ['consider years outside the range']),
 ('Calls isLeapYear on some valid year in the range', ['do not use a loop'], []),
 ('Updates count based on result of calling isLeapYear', ['do not use a loop', 'do not initialize the counter'], ['use result as a non-boolean']),
 ('Returns count of leap years', ['loop from year1 to year2 incorrectly', 'do not initialize the counter'], ['do not use a loop', 'update or initialize the counter incorrectly', 'return early inside the loop']),
 ('Calls firstDayOfYear', [], ['do not use the given year']),
 ('Calls dayOfYear', [], ['have arguments out of order']),
 ('Calculates the value representing the day of the week', [], ['make any error in the calculation']),
 ('Returns the calculated value', ['return the value from calling firstDayOfYear or dayOfYear'], ['return a constant value'])]
CONTRACT = ('APCalendar methods are static. (a) public static int numberOfLeapYears(int year1, int year2): '
 '0 <= year1 <= year2. Return the number of leap years in the INCLUSIVE range year1 through year2. '
 'Provided private static boolean isLeapYear(int year) returns whether that year is a leap year; call it appropriately for full credit. '
 '(b) public static int dayOfWeek(int month, int day, int year): the given date is valid. Return its day of week, '
 '0=Sunday through 6=Saturday. Provided private static int firstDayOfYear(int year) returns that year\'s January 1 weekday in the same encoding. '
 'Provided private static int dayOfYear(int month, int day, int year) returns the date\'s ordinal day, starting at 1 for January 1, '
 'and ALREADY accounts for leap years. Use both helpers appropriately for full credit. '
 'Do not implement the provided helper methods. The source additionally lists a one-point question-specific penalty (t) for static methods called with this.')


def clean(text):
    return '\n'.join(line.rstrip() for line in text.splitlines() if not re.search(
        r'2019\s+AP.?\s*COMPUTER|AP.?\s*COMPUTER.*SCIENCE.*A|2019 SCORING|©\s*2019|Visit the College Board|GO ON TO THE NEXT PAGE',line,re.I)
        and not re.fullmatch(r'\s*-?\d+-?\s*',line)).strip()


def explicit_legacy_sample_labels(text):
    claims={}
    def add(number,value,excerpt):
        key='p'+number
        if key in claims and claims[key]['awarded']!=value:raise ValueError('Conflicting explicit source awards: '+key)
        claims.setdefault(key,{'awarded':value,'source_excerpt':excerpt})
    for m in re.finditer(r'\bpoint\s+([1-9])\s+was\s+(not\s+)?earned',text,re.I):add(m[1],not bool(m[2]),m[0])
    for m in re.finditer(r'\bearned\s+point\s+([1-9])\b',text,re.I):add(m[1],True,m[0])
    for m in re.finditer(r'\bearned\s+point\s+([1-9])\b[^.]*?\band\s+point\s+([1-9])\s+for\b',text,re.I):
        for number in [m[1],m[2]]:add(number,True,m[0])
    for m in re.finditer(r'\bdid\s+not\s+earn\s+point\s+([1-9])\b',text,re.I):add(m[1],False,m[0])
    for m in re.finditer(r'\bpoints\s+([1-9])\s+and\s+([1-9])\s+were\s+(not\s+)?earned',text,re.I):
        for number in [m[1],m[2]]:add(number,not bool(m[3]),m[0])
    if set(claims)!={f'p{i}' for i in range(1,10)}:raise ValueError('Missing explicit official point decisions: '+str(sorted(claims)))
    return {key:claims[key] for key in sorted(claims,key=lambda key:int(key[1:]))}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[1]);args=parser.parse_args()
    root=args.project.resolve();sys.path.insert(0,str(root/'src'))
    from csa_grader.core import load_dataset,write_json
    from csa_grader.pointwise import apply_question_contracts,ensure_development_year
    out=root/'data/development-2019-q1-archived'
    if out.exists():raise ValueError('Preserve the immutable supplement; choose a new version')
    catalog=json.loads((root/'research/archive-2019-source-catalog.json').read_text())
    pdf_source=next(s for s in catalog['sources'] if s['original'].endswith('ap19-apc-computer-science-a-q1.pdf'))
    question_source=next(s for s in catalog['sources'] if s['original'].endswith('ap19-frq-computer-science-a.pdf'))
    for source in [pdf_source,question_source]:
        if hashlib.sha256((root/source['path']).read_bytes()).hexdigest()!=source['sha256']:raise ValueError('Original PDF differs from archive provenance')
    transcription_path=root/'data/transcriptions/2019-q1.json';trans=json.loads(transcription_path.read_text())
    if trans['source_pdf_sha256']!=pdf_source['sha256'] or trans['reference_labels_opened_at_save'] is not False:raise ValueError('Unverified pre-label transcription')
    qid='2019-q1';cells={}
    for i,(criterion,yes,no) in enumerate(ROWS,1):
        rules=[]
        if yes:rules.append('Responses earn the point even if they...\n'+'\n'.join('• '+item for item in yes))
        if no:rules.append('Responses will not earn the point if they...\n'+'\n'.join('• '+item for item in no))
        cells['p'+str(i)]={'criterion':criterion,'decision_rules':'\n'.join(rules),'source_page':4,
            'scope':{'part':'a' if i<=5 else 'b','heading':'numberOfLeapYears' if i<=5 else 'dayOfWeek','source_page':4}}
    specific=[{'code':'t','deduction':1,'definition':'Static methods called with this.','source_page':3}]
    pages=(root/pdf_source['path']).with_suffix('.txt').read_text().split('\f')
    question_pages=(root/question_source['path']).with_suffix('.txt').read_text().split('\f')
    question={'id':qid,'year':2019,'question_number':1,'title':'APCalendar / methods and control structures','max_score':9,
        'prompt':'\n\n'.join(clean(page) for page in question_pages[2:6]),'criteria':{p:cell['criterion'] for p,cell in cells.items()},
        'rubric':'\n\n'.join(p[1:]+' '+cell['criterion']+'\n'+cell['decision_rules'] for p,cell in cells.items()),
        'policy':clean(pages[1])+'\n\nQuestion-Specific Penalties\n-1 (t) Static methods called with this.',
        'question_specific_penalties':specific,'sources':{'question_url':question_source['url'],'question_pdf_sha256':question_source['sha256'],'question_pages':[3,4,5,6],'rubric_url':pdf_source['url'],'official_asset_url':pdf_source['original']}}
    contracts={'questions':{qid:{'year':2019,'contract':CONTRACT,'rubric_points':cells,'question_specific_penalties':specific,
        'rubric_source':{'url':pdf_source['url'],'pdf_sha256':pdf_source['sha256'],'source_pages':[3,4],'method':'Visual transcription of all nine criteria and both exception columns from original page 4. Sequential identities follow printed row order; original page 3 question-specific penalty retained.'},'question_source':question['sources']}}}
    ensure_development_year(question);apply_question_contracts({qid:question},contracts)
    text=re.sub(r'\s+',' ',' '.join(clean(page) for page in pages[11:13]))
    blocks=re.split(r'Sample:\s*1([ABC])\s+Score:\s*(\d+)',text)
    if len(blocks)!=10:raise ValueError('Expected three explicit published-score blocks')
    cases=[];labels=[]
    for i in range(1,len(blocks),3):
        letter,score,explanation=blocks[i:i+3];cid=qid+'-'+letter
        claims=explicit_legacy_sample_labels(explanation);points={p:claim['awarded'] for p,claim in claims.items()}
        if sum(points.values())!=int(score):raise ValueError('Do not infer or repair code/labels to fit a total')
        sample=trans['samples'][letter]
        cases.append({'id':cid,'question_id':qid,'split':'development','response':sample['code'],'source_url':pdf_source['url'],'source_pages':sample['source_pages'],'transcription_uncertainties':sample['transcription_uncertainties']})
        labels.append({'id':cid,'total_score':int(score),'points':points,'penalty':0,'penalty_records':[],
            'point_label_evidence':claims,'commentary':explanation,'source_url':pdf_source['url'],'source_pages':[12] if letter=='A' else [13],
            'label_origin':'All nine point awards explicitly stated in official commentary. Published total equals their sum. Student transcription committed at e394211 before labels were opened; no score-based code repairs.'})
    out.mkdir();write_json(out/'questions.json',[question]);write_json(out/'question_contracts.json',contracts)
    for name,rows in [('responses',cases),('reference_labels',labels)]: (out/(name+'.jsonl')).write_text(''.join(json.dumps(row)+'\n' for row in rows))
    write_json(out/'excluded_before_inference.json',[])
    manifest={'role':'Prepared source-only 2019 Q1 supplement; not part of either active evaluation snapshot or a new accuracy result','year':2019,'question_numbers':[1],'included_responses':3,'point_labels':27,'source_pdf_sha256':pdf_source['sha256'],'source_url':pdf_source['url'],'question_pdf_sha256':question_source['sha256'],'question_url':question_source['url'],
        'transcription_sha256':hashlib.sha256(transcription_path.read_bytes()).hexdigest(),'transcription_pre_label_commit':'e394211b95a33d3d28d34ae60ab0c9a2f0a631cb','question_specific_penalties':specific,
        'automatic_penalty_support_limitation':'Version 3.2 assesses general categories v-z only. Implement and validate question-specific category t before claiming arbitrary 2019 Q1 penalty support; preserve the rule. These three explicit reference totals contain no deduction.',
        'excluded_ids':[],'reserved_2023_or_2026_content_used':False,'other_2019_questions_status':'Raw PDFs recovered but student responses not yet transcribed or counted.'}
    write_json(out/'manifest.json',manifest);load_dataset(out)
    print(json.dumps({'responses':len(cases),'point_labels':27,'published_scores':{row['id']:row['total_score'] for row in labels},'new_accuracy_result':False}))


if __name__=='__main__':main()
