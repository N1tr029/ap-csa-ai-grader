"""Build new 2021 development data from inspected original scans, never score-repaired code."""
import hashlib
import json
import re
import sys
from pathlib import Path
from build_2022_archive import explicit_sample_labels
from build_scoped_contracts import page_heading
from extract_ordered_rubrics import extract_ordered

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from csa_grader.core import load_dataset, write_json

RANGES = {1: (3, 7), 2: (8, 9), 3: (10, 13), 4: (14, 16)}
TITLES = {1: 'WordMatch / methods and control structures', 2: 'CombinedTable / class design',
          3: 'ClubMembers / ArrayList', 4: 'ArrayResizer / 2D arrays'}
CONTRACTS = {
1: 'WordMatch has private String secret of lowercase letters. (a) public int scoreGuess(String guess): 0 < guess.length() <= secret.length(). Count every occurrence of guess as a substring of secret, INCLUDING overlapping occurrences, and return count multiplied by the square of guess.length(). (b) public String findBetterGuess(String guess1, String guess2): both guesses contain lowercase letters and differ. Call scoreGuess appropriately, return the guess with higher score, or on equal scores return the alphabetically greater guess. Assume scoreGuess works as specified regardless of part (a).',
2: 'Write complete CombinedTable class, constructed with two SingleTable objects. SingleTable supplies int getNumSeats() (at least 4), int getHeight(), double getViewQuality(), and void setViewQuality(double). public CombinedTable(SingleTable, SingleTable) combines the two tables. public boolean canSeat(int n) returns true exactly when n is at most the sum of both seat counts minus two, and false otherwise. public double getDesirability() returns the average of both CURRENT view qualities when their heights match, or that average minus 10 when heights differ. Changes to a constituent SingleTable view quality must be reflected by subsequent desirability calls; keep the constituent object references and obtain their current values.',
3: 'ClubMembers maintains private ArrayList<MemberInfo> memberList. MemberInfo(String name, int gradYear, boolean hasGoodStanding), int getGradYear(), and boolean inGoodStanding() are provided. (a) public void addMembers(String[] names, int gradYear): names is nonempty. Add a new MemberInfo for each supplied name, all with this gradYear and good standing true. Names may be added in any order. (b) public ArrayList<MemberInfo> removeMembers(int year): remove from memberList EVERY member whose graduation year is <= year, regardless of standing. Return a list containing all and only graduated members who are in good standing, or an empty list when none qualify. Members with a later graduation year remain in memberList.',
4: 'ArrayResizer methods are static. (a) public static boolean isNonZeroRow(int[][] array2D, int r): r is a valid row index. Return true exactly when every value in that row is nonzero, otherwise false; leave array2D unchanged. (b) public static int[][] resize(int[][] array2D): at least one column and at least one row with no zeros. Return a new, possibly smaller 2D array containing all and only rows with no zero values, in the SAME order as in the original. Keep the original array unchanged. Provided public static int numNonZeroRows(int[][]) returns the number of rows containing only nonzero values. You must call numNonZeroRows and isNonZeroRow appropriately for full credit. Assume isNonZeroRow works as specified regardless of part (a).'}


def clean(text):
    text = text.replace('ﬁ', 'fi').replace('ﬂ', 'fl').replace('\x81', '•')
    return '\n'.join(line.rstrip() for line in text.splitlines() if not re.search(
        r'AP.?\s*Computer\s+Science\s+A\s+2021|©\s*2021|Visit College Board|GO ON TO THE NEXT PAGE', line, re.I)
        and not re.fullmatch(r'\s*\d+\s*', line)
        and not re.fullmatch(r'\s*Question\s+[1-4](?:\s*\(continued\))?\s*', line)).strip()


def explicit_penalties(text):
    # Recognize actual published deductions, not hypothetical/no-penalty policy.
    patterns = [r'A penalty \([-–]1([v-z])\) was applied[^.]*\.',
                r'Penalty point: 1 point was deducted \([-–]1([v-z])\)[^.]*\.']
    records = {}
    for pattern in patterns:
        for match in re.finditer(pattern, text, re.I):
            code = match[1].lower()
            records[code] = {'code': '-1' + code, 'deduction': 1, 'scope': 'question', 'explicit_source_text': match[0]}
    return list(records.values())


def main():
    raw = ROOT / 'data/raw/history/2021'
    frq_pdf = raw / 'ap21-frq-computer-science-a.pdf'
    frq = frq_pdf.with_suffix('.txt').read_text().split('\f')
    catalog = json.loads((ROOT / 'research/archive-2021-source-catalog.json').read_text())
    qsource = next(x for x in catalog['sources'] if x['original'].endswith(frq_pdf.name))
    if hashlib.sha256(frq_pdf.read_bytes()).hexdigest() != qsource['sha256']: raise ValueError('Question original changed')
    contracts = {'questions': {}}
    questions, cases, labels, excluded, sources = [], [], [], [], []
    for number in [1, 2, 3, 4]:
        qid = f'2021-q{number}'
        pdf = raw / f'ap21-apc-computer-science-a-q{number}.pdf'
        trans_path = ROOT / 'data/transcriptions' / (qid + '.json')
        trans = json.loads(trans_path.read_text())
        if hashlib.sha256(pdf.read_bytes()).hexdigest() != trans['source_pdf_sha256']: raise ValueError('Original changed after image inspection')
        pages = pdf.with_suffix('.txt').read_text().split('\f')
        cells = extract_ordered(pdf)
        current = None
        for page in sorted({x['source_page'] for x in cells.values()}):
            current = page_heading(pdf, page) or current
            for cell in cells.values():
                if cell['source_page'] != page: continue
                scope = dict(current) if current else {'part': None, 'heading': 'Whole class response', 'source_page': page}
                if number == 4 and scope['heading'] == 'isNonZero':
                    scope.update(original_heading='isNonZero', heading='isNonZeroRow', alias_source='Full official question declares isNonZeroRow; rubric uses abbreviated isNonZero heading. No response code or scores used.')
                cell['scope'] = scope
        begin, end = RANGES[number]
        question = {'id': qid, 'year': 2021, 'question_number': number, 'title': TITLES[number], 'max_score': 9,
            'prompt': '\n\n'.join(clean(page) for page in frq[begin-1:end]),
            'criteria': {p: c['criterion'] for p,c in cells.items()},
            'rubric': '\n\n'.join(f"{p[1:]} {c['criterion']}\n{c['decision_rules']}" for p,c in cells.items()),
            'policy': clean(pages[1]), 'sources': {'question_url': qsource['url'], 'question_pdf_sha256': qsource['sha256'],
                'question_pages': list(range(begin, end + 1)), 'rubric_url': trans['source_url'], 'official_asset_url': trans['official_asset_url']}}
        questions.append(question)
        contracts['questions'][qid] = {'year': 2021, 'contract': CONTRACTS[number], 'rubric_points': cells,
            'rubric_source': {'url': trans['source_url'], 'pdf_sha256': trans['source_pdf_sha256'], 'method': 'Coordinate-separated official columns; 5-point mixed-font line tolerance, no sample commentary in inputs.'},
            'scope_source': {'pdf_sha256': trans['source_pdf_sha256'], 'method': 'Original rubric part headings; one abbreviated heading mapped to the explicit official question method declaration.'}, 'question_source': question['sources']}
        start = next(i for i,p in enumerate(pages) if re.search(rf'Sample:\s*{number}[ABC]', p))
        text = re.sub(r'\s+', ' ', ' '.join(clean(p) for p in pages[start:]))
        blocks = re.split(rf'Sample:\s*{number}([ABC])\s+Score:\s*(\d+)', text)
        if len(blocks) != 10: raise ValueError('Expected all three explicit commentary blocks')
        for i in range(1, len(blocks), 3):
            letter, score, explanation = blocks[i:i+3]
            points = explicit_sample_labels(explanation)
            penalty_records = explicit_penalties(explanation)
            penalty = sum(x['deduction'] for x in penalty_records)
            if len(points) != 9 or sum(points.values()) - penalty != int(score): raise ValueError(f'Incomplete/inconsistent explicit labels {qid}-{letter}: {points}')
            sample = trans['samples'][letter];cid = qid + '-' + letter
            case = {'id': cid, 'question_id': qid, 'split': 'development', 'response': sample['code'], 'source_url': trans['source_url'],
                    'source_pages': sample['source_pages'], 'transcription_uncertainties': sample['transcription_uncertainties']}
            reference = {'id': cid, 'total_score': int(score), 'points': points, 'penalty': penalty, 'penalty_records': penalty_records, 'commentary': explanation,
                'source_url': trans['source_url'], 'label_origin': 'Explicit official point-by-point commentary, independent image transcription saved before labels; no score-based code repairs.'}
            if sample.get('eligibility') == 'quarantined_before_inference':
                excluded.append({'id': cid, 'reason': sample['exclusion_reason'], 'stage': 'before reference labels and before inference', 'case': case, 'reference': reference})
            else: cases.append(case);labels.append(reference)
        sources.append({'question_id': qid, 'url': trans['source_url'], 'pdf_sha256': trans['source_pdf_sha256'],
            'transcription_sha256': hashlib.sha256(trans_path.read_bytes()).hexdigest()})
    out = ROOT / 'data/development-2021-archived';out.mkdir(exist_ok=True)
    write_json(out / 'questions.json', questions);write_json(out / 'question_contracts.json', contracts)
    for name, rows in [('responses', cases), ('reference_labels', labels)]:
        (out / (name + '.jsonl')).write_text(''.join(json.dumps(row) + '\n' for row in rows))
    write_json(out / 'excluded_before_inference.json', excluded)
    write_json(out / 'manifest.json', {'role': 'Additional older development data; not part of the immutable active round 10 snapshot', 'year': 2021,
        'available_official_samples': 12, 'included_responses': len(cases), 'point_labels': 9 * len(cases), 'penalty_bearing_responses': [x['id'] for x in labels if x['penalty']], 'sources': sources,
        'question_pdf_sha256': qsource['sha256'], 'question_url': qsource['url'],
        'exclusion_rule': 'Quarantine before inference when visually unresolved algorithmically material tokens or active/erased control-flow boundaries cannot be independently read; retain all originals, code, notes, and labels.',
        'excluded_ids': [x['id'] for x in excluded], 'reserved_2023_or_2026_content_used': False})
    load_dataset(out)
    print(json.dumps({'responses': len(cases), 'points': 9 * len(cases), 'excluded': [x['id'] for x in excluded]}))


if __name__ == '__main__': main()
