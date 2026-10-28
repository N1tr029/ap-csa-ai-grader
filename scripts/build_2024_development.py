"""Build an older, explicitly developmental corpus from visually transcribed Q1 samples."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

CODE={
'A':'''Part (a)
public void simulateOneDay(int numBirds) {
    double prob = Math.random();
    if (prob < 0.95) {
        double food = (Math.random() * 41) + 10;
        int eaten = (int) food * numBirds;
        if (eaten > currentFood) {
            currentFood = 0;
        } else {
            currentFood -= eaten;
        }
    } else {
        currentFood = 0;
    }
}
Part (b)
public int simulateManyDays(int numBirds, int numDays) {
    int days = 0;
    int count = 0;
    while (count < numDays) {
        SimulateOneDay(numBirds);
        if (currentFood > 0) {
            days++;
        }
        count++;
    }
    return days + 1;
}''',
'B':'''Part (a)
int amt = Math.random() * 40 + 10;
currentFood = currentFood - numBirds * amt;
int abnormal = Math.random() * 100;
if (abnormal <= 4) {
    currentFood = 0;
}
if (currentFood < 0) {
    currentFood = 0;
}
Part (b)
for (int x = 0; x <= numDays; x++) {
    simulateOneDay(numBirds);
    if (currentFood == 0) {
        return x;
    }
}''',
'C':'''Part (a)
public void simulateOneDay(int numBirds) {
    int random = Math.random(10, 50);
    int num = numBirds * random;
    if (num >= currentFood) {
        currentFood = 0;
    } else {
        currentFood -= num;
    }
}
Part (b)
public int simulateManyDays(int numBirds, int numDays) {
    int days = 0;
    for (int i = numDays; i >= 0; i--) {
        if (currentFood != 0) {
            this.simulateOneDay(numBirds);
            days++;
        } else {
            return 0;
        }
    }
    return days;
}'''}
CRITERIA=[
'Generates a random value',
'Identifies two cases based on a comparison of a randomly generated value and a constant implementing 5% probability',
'Generates a random integer uniform in the inclusive range 10 through 50',
'Scales for numBirds and subtracts appropriate amount from currentFood in all cases (algorithm)',
'Calls simulateOneDay with value numBirds',
'Loops over the simulation method call and guards that it runs at most numDays times',
'Counts the number of times the simulation method is called with food available (algorithm)',
'Compares currentFood and zero',
'Returns an int value in all cases']

def clean(s):
    lines=[x.rstrip() for x in s.splitlines() if not re.search(r'AP.?\s*Computer\s+Science\s+A\s+2024|©\s*2024|Visit College Board|GO ON TO THE NEXT PAGE',x,re.I) and not re.fullmatch(r'\s*\d+\s*',x)]
    return '\n'.join(lines).strip()

def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(a.project/'src'))
    from csa_grader.core import load_dataset,write_json
    pages=(a.raw/'q1.txt').read_text().split('\f')
    frq=(a.raw/'questions.txt').read_text().split('\f')
    base='https://apcentral.collegeboard.org/media/pdf/'
    q={'id':'2024-q1','year':2024,'question_number':1,'title':'Feeder / methods and control structures','max_score':9,'prompt':'\n\n'.join(clean(x) for x in frq[2:7]),'criteria':{f'p{i}':s for i,s in enumerate(CRITERIA,1)},'rubric':'\n\n'.join(clean(x) for x in pages[2:6]),'policy':clean(pages[1]),'sources':{'question_url':base+'ap24-frq-comp-sci-a.pdf','question_pages':[3,4,5,6,7],'rubric_url':base+'ap24-apc-computer-science-a-q1.pdf'}}
    commentary=re.sub(r'\s+',' ',' '.join(clean(x) for x in pages[10:]))
    blocks=re.split(r'Sample:\s*1([ABC])\s+Score:\s*(\d+)',commentary)
    cases=[];gold=[]
    for i in range(1,len(blocks),3):
        letter,total,text=blocks[i:i+3]
        labels={f'p{n}':not bool(negative) for n,negative in re.findall(r'\bpoint\s*([1-9])\s*(?:was|is)\s*(not\s*)?earned',text,re.I)}
        if len(labels)!=9 or sum(labels.values())!=int(total):raise ValueError('Official labels incomplete')
        cid='2024-q1-'+letter
        cases.append({'id':cid,'question_id':q['id'],'split':'development','response':CODE[letter],'source_url':q['sources']['rubric_url'],'source_pages':{'A':[7,8],'B':[9],'C':[10]}[letter]})
        gold.append({'id':cid,'total_score':int(total),'points':labels,'penalty':0,'label_origin':'explicit official commentary; assistant visual transcription of handwritten code','commentary':text.strip(),'source_url':q['sources']['rubric_url']})
    out=a.project/'data/development-2024';out.mkdir(parents=True,exist_ok=True)
    write_json(out/'questions.json',[q])
    for name,rows in [('responses',cases),('reference_labels',gold)]:
        (out/(name+'.jsonl')).write_text(''.join(json.dumps(row)+'\n' for row in rows))
    write_json(out/'manifest.json',{'role':'older development data only, not an untouched benchmark','year':2024,'transcription':'Assistant visually inspected source PDF pages 7-10. Crossed-out edits omitted; block delimiters/spacing normalized from indentation. Handwritten comparison/cast glyphs need independent second-reader verification.','independent_human_transcription_verified':False,'sources':[{'url':base+'ap24-apc-computer-science-a-q1.pdf','sha256':hashlib.sha256((a.raw/'q1.pdf').read_bytes()).hexdigest()},{'url':base+'ap24-frq-comp-sci-a.pdf','sha256':hashlib.sha256((a.raw/'questions.pdf').read_bytes()).hexdigest()}],'reserved_2026_content_used':False})
    load_dataset(out);print('Built 3 older development responses with 27 official point labels.')

if __name__=='__main__':main()
