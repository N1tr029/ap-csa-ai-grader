"""Build older development data from archived official PDFs and visual transcriptions."""
import hashlib
import json
import re
import sys
from pathlib import Path
from extract_rubric_tables import extract
from build_scoped_contracts import page_heading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from csa_grader.core import load_dataset, write_json

RANGES = {1: (3, 7), 2: (8, 9), 3: (10, 13), 4: (14, 16)}
TITLES = {1: 'Game / methods and control structures', 2: 'Textbook / inheritance and class design',
          3: 'ReviewAnalysis / array and ArrayList', 4: 'Data / 2D arrays'}
CONTRACTS = {
1: 'Game has initialized Level instance variables levelOne, levelTwo, levelThree. Level.goalReached() returns boolean; Level.getPoints() returns positive int. Game.isBonus(), play(), getScore(), and playManyTimes(int num) are instance methods. (a) getScore(): include level one points only if its goal is reached; level two only if levels one and two goals are reached; level three only if all three goals are reached. Sum earned points and triple the sum when isBonus() is true. (b) playManyTimes(num), num > 0: simulate num plays of THIS game by calling play and getScore appropriately, return highest score. Assume getScore works as intended regardless of part (a). Repeated getScore calls without play return the same most-recent-play score.',
3: 'Review has int getRating() and String getComment(). Ratings are nonnegative, comments nonnull and either empty or ending in a period, exclamation point, or letter. ReviewAnalysis has initialized Review[] allReviews with at least one element and no nulls. (a) public double getAverageRating(): return arithmetic mean of all ratings as double. (b) public ArrayList<String> collectComments(): return a new list containing only comments with an exclamation point anywhere, in original order. Each entry is its original array index, then a hyphen, then a copy of that comment. Append a period only when the original comment ends in neither period nor exclamation point. Return an empty list if none qualify; leave allReviews unchanged.',
4: 'Data has private int[][] grid, nonnull with at least one element, and public static final int MAX. (a) public void repopulate(): assign every grid element a newly generated random integer between 1 and MAX inclusive, divisible by 10, and not divisible by 100; all valid values must be equally likely. (b) public int countIncreasingCols(): return number of columns whose entries are nondecreasing down rows, so every entry after the first is GREATER THAN OR EQUAL TO the previous row entry in the same column. A column with one row is increasing. Iterate by actual grid dimensions.'}


def clean(text):
    return '\n'.join(line.rstrip() for line in text.splitlines() if not re.search(
        r'AP.?\s*Computer\s+Science\s+A\s+2022|©\s*2022|Visit College Board|GO ON TO THE NEXT PAGE', line, re.I)
        and not re.fullmatch(r'\s*\d+\s*', line)
        and not re.fullmatch(r'\s*Question\s+[1-4](?:\s*\(continued\))?\s*', line)).strip()


def explicit_sample_labels(text):
    # Past-tense sample awards only: present-tense general policy is not a label.
    result = {}
    for number, negative in re.findall(r'\bpoint\s*([1-9])\s*was\s*(not\s*)?earned', text, re.I):
        key, value = 'p' + number, not bool(negative)
        if key in result and result[key] != value:
            raise ValueError('Conflicting explicit sample awards')
        result[key] = value
    return result


def main():
    raw = ROOT / 'data/raw/history/2022'
    frq_pdf = raw / 'ap22-frq-computer-science-a.pdf'
    frq = frq_pdf.with_suffix('.txt').read_text().split('\f')
    archive = json.loads((ROOT / 'research/archive-metadata-catalog.json').read_text())
    question_url = next(x['url'] for x in archive['sources'] if x.get('original', '').endswith(frq_pdf.name))
    prior = json.loads((ROOT / 'data/question_contracts_v6_scoped.json').read_text())
    contracts = {'format': 'v7: scoped official contracts with archived 2022 development additions', 'questions': prior['questions']}
    questions, cases, gold, sources, excluded = [], [], [], [], []
    for number in [1, 2, 3, 4]:
        qid = f'2022-q{number}'
        pdf = raw / f'ap22-apc-computer-science-a-q{number}.pdf'
        transcription_path = ROOT / 'data/transcriptions' / (qid + '.json')
        trans = json.loads(transcription_path.read_text())
        if hashlib.sha256(pdf.read_bytes()).hexdigest() != trans['source_pdf_sha256']:
            raise ValueError('PDF changed after visual transcription')
        pages = pdf.with_suffix('.txt').read_text().split('\f')
        cells = extract(pdf)
        current = None
        for page in sorted({cell['source_page'] for cell in cells.values()}):
            current = page_heading(pdf, page) or current
            for cell in cells.values():
                if cell['source_page'] == page:
                    cell['scope'] = dict(current) if current else {'part': None, 'heading': 'Whole class response', 'source_page': page}
        begin, end = RANGES[number]
        question = {'id': qid, 'year': 2022, 'question_number': number, 'title': TITLES[number], 'max_score': 9,
            'prompt': '\n\n'.join(clean(page) for page in frq[begin-1:end]),
            'criteria': {p: cell['criterion'] for p, cell in cells.items()},
            'rubric': '\n\n'.join(f"{p[1:]} {cell['criterion']}\n{cell['decision_rules']}" for p, cell in cells.items()),
            'policy': clean(pages[1]), 'sources': {'question_url': question_url, 'question_pdf_sha256': hashlib.sha256(frq_pdf.read_bytes()).hexdigest(),
                'question_pages': list(range(begin, end + 1)), 'rubric_url': trans['source_url'], 'official_asset_url': trans['official_asset_url']}}
        questions.append(question)
        compact = CONTRACTS[number] if number != 2 else prior['questions'][qid]['contract']
        contracts['questions'][qid] = {'year': 2022, 'contract': compact, 'rubric_points': cells,
            'rubric_source': {'url': trans['source_url'], 'pdf_sha256': trans['source_pdf_sha256'], 'method': 'Coordinate-separated official rubric columns; no response labels or commentary in inputs.'},
            'scope_source': {'pdf_sha256': trans['source_pdf_sha256'], 'method': 'Official part headings from PDF coordinates, carried across continuation pages.'},
            'question_source': question['sources']}
        start = next(i for i, page in enumerate(pages) if re.search(rf'Sample:\s*{number}[ABC]', page))
        commentary = re.sub(r'\s+', ' ', ' '.join(clean(page) for page in pages[start:]))
        blocks = re.split(rf'Sample:\s*{number}([ABC])\s+Score:\s*(\d+)', commentary)
        if len(blocks) != 10: raise ValueError('Expected three explicit sample commentary blocks')
        for i in range(1, len(blocks), 3):
            letter, score, explanation = blocks[i:i+3]
            points = explicit_sample_labels(explanation)
            if len(points) != 9 or sum(points.values()) != int(score):
                raise ValueError(f'Incomplete/inconsistent explicit labels: {qid}-{letter}: {points}')
            sample = trans['samples'][letter];cid = qid + '-' + letter
            case = {'id': cid, 'question_id': qid, 'split': 'development', 'response': sample['code'],
                'source_url': trans['source_url'], 'source_pages': sample['source_pages'], 'transcription_uncertainties': sample['transcription_uncertainties']}
            label = {'id': cid, 'total_score': int(score), 'points': points, 'penalty': 0, 'commentary': explanation,
                'source_url': trans['source_url'], 'label_origin': 'Explicit official point-by-point commentary; code visually transcribed before labels, without algorithmic repairs.'}
            if sample.get('eligibility') == 'quarantined_before_inference':
                excluded.append({'id': cid, 'reason': sample['exclusion_reason'], 'stage': 'before any model inference', 'case': case, 'reference': label})
            else: cases.append(case);gold.append(label)
        sources.append({'question_id': qid, 'url': trans['source_url'], 'pdf_sha256': trans['source_pdf_sha256'],
            'transcription_sha256': hashlib.sha256(transcription_path.read_bytes()).hexdigest()})
    output = ROOT / 'data/development-2022-archived'
    output.mkdir(exist_ok=True)
    write_json(output / 'questions.json', questions)
    for name, rows in [('responses', cases), ('reference_labels', gold)]:
        (output / (name + '.jsonl')).write_text(''.join(json.dumps(row) + '\n' for row in rows))
    write_json(output / 'question_contracts.json', {'questions': {k: v for k,v in contracts['questions'].items() if k.startswith('2022-')}})
    write_json(ROOT / 'data/question_contracts_v7_archived.json', contracts)
    write_json(output / 'excluded_before_inference.json', excluded)
    write_json(output / 'manifest.json', {'role': 'Older development data; no final-test evidence', 'year': 2022,
        'available_official_samples': 12, 'included_responses': len(cases), 'point_labels': 9 * len(cases), 'sources': sources,
        'question_pdf_sha256': hashlib.sha256(frq_pdf.read_bytes()).hexdigest(), 'question_url': question_url,
        'exclusion_rule': 'Quarantine before inference when a visually unresolved algorithmically material token conflicts with source prose; retain both and do not reconstruct code from its score.',
        'excluded_ids': [x['id'] for x in excluded], 'reserved_2023_or_2026_content_used': False})
    load_dataset(output)
    print(json.dumps({'responses': len(cases), 'point_labels': 9 * len(cases), 'excluded': [x['id'] for x in excluded]}))


if __name__ == '__main__': main()
