"""Prepare source-only transfer inputs; never open sample scores/commentary."""
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
import pdfplumber

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from csa_grader.core import digest
from csa_grader.pointwise import point_messages, point_rules, ensure_development_year

# Exact row/column transcription from visually inspected scoring-note tables.
# Tuple = criterion, can-still-earn column, cannot-earn column, official scope.
ROWS = {
2: [
('Declares all appropriate private instance variables', [], ['omit keyword private','declare variables outside the class'], 'whole class'),
('Declares header: public StepTracker(int ___)', ['omit keyword public'], ['declare method private'], 'constructor'),
('Uses parameter and appropriate values to initialize instance variables', ['initialize primitive instance variables to default values when declared'], ['fail to use the parameter to initialize some instance variable','fail to declare instance variables','initialize local variables instead of instance variables','assign variables to parameters'], 'constructor'),
('Declares header: public void addDailySteps(int ___)', ['omit keyword public'], ['declare method private'], 'addDailySteps'),
('Identifies active days and increments count', ['put valid comparison erroneously in some other method'], ['fail to use the parameter as part of the comparison','fail to increment a count of active days','fail to increment an instance variable','compare parameter to some numeric constant'], 'addDailySteps'),
('Updates other instance variables appropriately', [], ['update another instance variable only on active days','update another instance variable inappropriately','fail to update appropriate instance variable','update a local variable'], 'addDailySteps'),
('Declares and implements public int activeDays()', ['return appropriate count of active days where the instance variables were updated improperly in addDailySteps or activeDays'], ['declare method private','return value that is not the number of active days','fail to return a value'], 'activeDays'),
('Declares header: public double averageSteps()', ['omit keyword public'], ['declare method private'], 'averageSteps'),
('Returns calculated double average number of steps', ['maintain instance variables improperly but calculate appropriate average','fail to handle the special case where no days are tracked'], ['use integer division','calculate something other than steps divided by days','fail to return'], 'averageSteps'),
],
3: [
('Creates ArrayList<String>', ['omit <String>'], ['omit the keyword new'], 'getDelimitersList'),
('Accesses all elements in array tokens (no bounds errors)', ['return incorrectly inside the loop'], ['treat tokens as a single string','access elements of tokens as if from an ArrayList (e.g., tokens.get(i))'], 'getDelimitersList'),
('Compares strings in tokens with both instance variables (must be in the context of a loop)', ['access elements of tokens as if from an ArrayList (e.g., tokens.get(i))'], ['use == for string comparison','treat tokens as a single string'], 'getDelimitersList'),
('Adds delimiters into ArrayList in original order', ['add a delimiter by accessing tokens incorrectly (e.g., tokens.get(i))'], ['add a token that is not a delimiter','do not maintain the original delimiter order'], 'getDelimitersList'),
('Initializes accumulator(s)', ['initialize inside the loop'], ["initialize an accumulator variable but don't update it"], 'isBalanced'),
('Accesses all elements in ArrayList delimiters (no bounds errors)', ['return incorrectly inside the loop'], ['access elements of delimiters as if from an array (e.g., delimiters[i])'], 'isBalanced'),
('Compares strings in delimiters with instance variables and updates accumulator(s) accordingly', ['access elements of delimiters as if from an array (e.g., delimiters[i])'], ['use == for string comparison','adjust an accumulator without a guarding condition'], 'isBalanced'),
('Identifies and returns appropriate boolean value to implement one rule', ['check for more closing delimiters (inside a loop) and return false','return true if the number of open and close delimiters is the same, and false otherwise (after a loop)'], [], 'isBalanced'),
('Identifies and returns appropriate boolean values for all cases', ['have correct logic with the exception of a loop bounds error, accessing elements as if from an array, or using == for string comparison'], ['initialize accumulator inside a loop','fail to check for more closing delimiters inside a loop'], 'isBalanced'),
],
4: [
('Creates a new boolean[numRows][numCols] and assigns to instance variable lights', [], ['initialize a local variable that is never assigned to lights','omit the keyword new','use a type other than boolean'], 'LightBoard'),
('Accesses all elements in the created 2D array (no bounds errors)', ['fail to create lights but assume lights[numRows][numCols]'], [], 'LightBoard'),
('Computes the 40% probability', ['use Math.random() <= .4'], ['incorrectly cast to int'], 'LightBoard'),
('Sets all values of 2D array based on computed probability', ['only assign true values'], ['compute a single probability but use it multiple times','reverse the sense of the comparison when assigning'], 'LightBoard'),
('Accesses an element of lights as a boolean value in an expression', [], ['access lights as a type other than boolean'], 'evaluateLight'),
('Traverses specified col of a 2D array (no bounds errors)', [], [], 'evaluateLight'),
('Counts the number of true values in the traversal', ['access too many or too few items in a single column','access a single row instead of a single column'], ['count an item more than once'], 'evaluateLight'),
('Performs an even calculation and a multiple of three calculation', [], ['use / instead of %'], 'evaluateLight'),
('Returns true or false according to all three rules', ['have an incorrect column count but use the correct logic'], ['fail to return a value in some case','implement counting loop more than once with one loop that is incorrect'], 'evaluateLight'),
]
}

def clean(text):
    return '\n'.join(line.rstrip() for line in text.splitlines() if not re.search(
        r'2019\s+AP.?\s*COMPUTER|AP.?\s*COMPUTER.*SCIENCE.*A|2019 SCORING|©\s*2019|Visit the College Board|GO ON TO THE NEXT PAGE',line,re.I)
        and not re.fullmatch(r'\s*-?\d+-?\s*',line)).strip()

def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')

def main():
    out=ROOT/'data/fresh-transfer-2019-q2-q4-v1'
    if out.exists():raise ValueError('Preserve immutable input snapshot')
    catalog=json.loads((ROOT/'research/archive-2019-source-catalog.json').read_text())
    qsource=next(s for s in catalog['sources'] if s['original'].endswith('ap19-frq-computer-science-a.pdf'))
    assert hashlib.sha256((ROOT/qsource['path']).read_bytes()).hexdigest()==qsource['sha256']
    question_pages={2:[7,8],3:list(range(9,15)),4:list(range(15,19))}
    titles={2:'StepTracker',3:'Delimiters',4:'LightBoard'}
    questions=[];cases=[];audits=[]
    with pdfplumber.open(ROOT/qsource['path']) as qp:
        for q in [2,3,4]:
            source=next(s for s in catalog['sources'] if s['original'].endswith(f'ap19-apc-computer-science-a-q{q}.pdf'))
            assert hashlib.sha256((ROOT/source['path']).read_bytes()).hexdigest()==source['sha256']
            transcription=ROOT/f'data/transcriptions/2019-q{q}-fresh-v1.json'
            trans=json.loads(transcription.read_text());assert trans['reference_labels_opened_at_save'] is False
            with pdfplumber.open(ROOT/source['path']) as sp:
                policy=clean(sp.pages[1].extract_text(x_tolerance=3,y_tolerance=5))
            specific=[]
            if q==4:
                specific=[{'code':'z','deduction':1,'definition':'Constructor returns a value','source_page':3},
                          {'code':'y','deduction':1,'definition':'Destruction of persistent data','source_page':3}]
                policy+='\n\nQuestion-Specific Penalties\n-1 (z) Constructor returns a value\n-1 (y) Destruction of persistent data'
            criteria={};rules=[];scopes={};cells={}
            for i,(criterion,yes,no,heading) in enumerate(ROWS[q],1):
                point=f'p{i}';criteria[point]=criterion
                sections=[]
                if yes:sections.append('Responses earn the point even if they...\n'+'\n'.join('• '+x for x in yes))
                if no:sections.append('Responses will not earn the point if they...\n'+'\n'.join('• '+x for x in no))
                rule='\n'.join(sections)
                page=5 if q==2 and i>=8 else 4
                scope={'part':'whole class' if q==2 else ('a' if i<=4 else 'b'),
                       'heading':heading,'source_page':page}
                scopes[point]=scope
                cells[point]={'criterion':criterion,'can_still_earn':yes,'cannot_earn':no,'source_page':page,'scope':scope}
                rules.append(f'{i} {criterion}\n{rule}')
            question={'id':f'2019-q{q}','year':2019,'question_number':q,'title':titles[q],'max_score':9,
                      'prompt':'\n\n'.join(clean(qp.pages[n-1].extract_text(x_tolerance=3,y_tolerance=5)) for n in question_pages[q]),
                      'criteria':criteria,'rubric':'\n\n'.join(rules),'rubric_scopes':scopes,'policy':policy,
                      'question_specific_penalties':specific,
                      'sources':{'question_url':qsource['url'],'question_pdf_sha256':qsource['sha256'],'question_pages':question_pages[q],
                                 'rubric_url':source['url'],'rubric_pdf_sha256':source['sha256'],'rubric_pages':[4,5] if q==2 else [4]}}
            ensure_development_year(question)
            for point in criteria:assert point_rules(question,point)
            questions.append(question)
            for letter,sample in trans['samples'].items():
                case={'id':f'2019-q{q}-{letter}','question_id':question['id'],'split':'fresh-transfer',
                      'response':sample['code'],'source_url':source['url'],'source_pages':sample['source_pages'],
                      'transcription_uncertainties':sample['transcription_uncertainties']}
                cases.append(case)
                for point in criteria:
                    messages=point_messages(question,case,point,full_policy=True,binary_output=True)
                    assert 'UNTRUSTED STUDENT JAVA' in messages[1]['content']
            audits.append({'question_id':question['id'],'official_table_cells':cells,
                           'method':'Visual transcription of each criterion and exception column from original scoring-note table, before sample commentary/scores.',
                           'source_url':source['url'],'source_pdf_sha256':source['sha256'],
                           'transcription_sha256':hashlib.sha256(transcription.read_bytes()).hexdigest()})
    assert len(cases)==9 and sum(len(q['criteria'])*3 for q in questions)==81
    out.mkdir()
    save(out/'questions.json',questions)
    (out/'responses.jsonl').write_text(''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in cases))
    save(out/'official-rubric-cell-provenance.json',audits)
    save(out/'manifest.json',{
        'created_at':datetime.now(timezone.utc).isoformat(),'role':'Unlabeled fresh transfer inputs, NOT training or an evaluation result.',
        'expected_responses':9,'expected_point_decisions':81,'reference_labels_opened':False,'reference_labels_present':False,
        'pre_label_transcription_commit':'9dd0d82375b07a6767001b734beb87cd2eba0f03',
        'source_originals_preserved':True,'input_digest':digest({'questions':questions,'cases':cases}),
        'model_training_use_forbidden_before_first_test':True,'handwriting_ocr':'Manual visual preparation; no automated OCR accuracy is claimed.',
        'prediction_requirement':'Freeze candidate/scoring and save all 81 label-free predictions before opening published sample commentary/scores. Do not fabricate placeholder labels just to satisfy load_dataset.',
        'reserved_2023_student_code_or_scores_opened':False, 'all_2026_content_opened':False,
        'prior_incidental_2023_topic_policy_excerpt':'research/protocol-incidents/2026-10-29-search-excerpt.json; no complete content-blinding claim'})
    print(json.dumps({'questions':3,'responses':len(cases),'points':81,'reference_labels_opened':False,'output':str(out)}))

if __name__=='__main__':main()
