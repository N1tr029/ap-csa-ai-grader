"""Add visually inspected official 2024 Q2-Q4 samples to a new development corpus."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

CRITERIA = {
2: ['Declares class header: class Scoreboard',
    'Declares at least one private String instance variable and one private int instance variable',
    'Declares Scoreboard(String, String) constructor header and initializes both team name instance variables using parameters',
    'Declares public void recordPlay(int) and public String getScore() method headers',
    'Recording method checks for parameter value of zero',
    'Recording method increases at least one declared instance variable representing one team score',
    'Recording method switches active team',
    'Recording method adds correct number of points to the active team score (algorithm)',
    'Accessor method builds and returns specified string (algorithm)'],
3: ['Accesses all adjacent pairs of wordList elements without bounds errors',
    'Determines whether an element of the list contains a previous element of the list',
    'Returns appropriate boolean in both cases (algorithm)',
    'Declares and constructs an ArrayList<String>',
    'Accesses all elements of wordList without bounds errors',
    'Identifies strings that begin with target in the context of an if',
    'Constructs a String copying an element with the correct number of initial characters removed',
    'Adds to the constructed list at least one String based on an original-list element',
    'Returns list containing all and only identified and revised strings in appropriate order (algorithm)'],
4: ['Guards against out-of-bounds access of grid elements',
    'Accesses both a grid element to the right and a grid element below row and col',
    'Returns Location of appropriate grid element (algorithm)',
    'Initializes and increases variable to store sum of grid values',
    'Determines path based on successive calls to getNextLoc while current position is not bottom-right, without bounds errors (algorithm)',
    'Calls getNextLoc in the context of a loop',
    'Calls getRow and getCol on a Location object',
    'Accesses a grid element at positions derived from the next-location method call',
    'Computes sum of values along path (algorithm)']}
Q_PAGES = {2: (8, 9), 3: (10, 12), 4: (13, 18)}
TITLES = {2: 'Scoreboard / class design', 3: 'WordChecker / ArrayList', 4: 'GridPath / 2D arrays'}


def clean(text):
    lines = [line.rstrip() for line in text.splitlines() if not re.search(
        r'AP.?\s*Computer\s+Science\s+A\s+2024|©\s*2024|Visit College Board|GO ON TO THE NEXT PAGE', line, re.I)
        and not re.fullmatch(r'\s*\d+\s*', line)]
    return '\n'.join(lines).strip()


def official_labels(text):
    result = {}
    for number, negative in re.findall(r'\bpoint\s*([1-9])\s*(?:was|is)\s*(not\s*)?earned', text, re.I):
        key, value = 'p' + number, not bool(negative)
        if key in result and result[key] != value:
            raise ValueError('Conflicting explicit official point labels')
        result[key] = value
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--output', type=Path, default=Path('data/development-2024-expanded'))
    a = p.parse_args()
    root = a.project.resolve()
    sys.path.insert(0, str(root / 'src'))
    from csa_grader.core import load_dataset, write_json
    from csa_grader.pointwise import point_rules
    questions, cases, gold = load_dataset(root / 'data/development-2024')
    questions = list(questions.values())
    gold = list(gold.values())
    raw = root / 'data/raw/history/2024'
    frq = (raw / 'ap24-frq-comp-sci-a.txt').read_text().split('\f')
    sources = []
    for number in [2, 3, 4]:
        name = f'ap24-apc-computer-science-a-q{number}'
        pages = (raw / (name + '.txt')).read_text().split('\f')
        transcription_path = root / 'data/transcriptions' / f'2024-q{number}.json'
        transcription = json.loads(transcription_path.read_text())
        start = next(i for i, page in enumerate(pages) if re.search(rf'Sample:\s*{number}[ABC]', page))
        commentary = re.sub(r'\s+', ' ', ' '.join(clean(page) for page in pages[start:]))
        blocks = re.split(rf'Sample:\s*{number}([ABC])\s+Score:\s*(\d+)', commentary)
        if len(blocks) != 10:
            raise ValueError('Expected all three official commentary blocks')
        begin, end = Q_PAGES[number]
        question = {'id': f'2024-q{number}', 'year': 2024, 'question_number': number,
                    'title': TITLES[number], 'max_score': 9,
                    'prompt': '\n\n'.join(clean(page) for page in frq[begin-1:end]),
                    'criteria': {f'p{i}': value for i, value in enumerate(CRITERIA[number], 1)},
                    'rubric': '\n\n'.join(clean(page) for page in pages[3:6]),
                    'policy': clean(pages[1]),
                    'sources': {'question_url': 'https://apcentral.collegeboard.org/media/pdf/ap24-frq-comp-sci-a.pdf',
                                'question_pages': list(range(begin, end + 1)),
                                'rubric_url': transcription['source_url']}}
        for point in question['criteria']:
            point_rules(question, point)
        questions.append(question)
        for i in range(1, len(blocks), 3):
            letter, score, explanation = blocks[i:i+3]
            labels = official_labels(explanation)
            if len(labels) != 9 or sum(labels.values()) != int(score):
                raise ValueError(f'Incomplete or inconsistent official labels for {number}{letter}')
            transcribed = transcription['samples'][letter]
            cid = question['id'] + '-' + letter
            cases.append({'id': cid, 'question_id': question['id'], 'split': 'development',
                          'response': transcribed['code'], 'source_url': transcription['source_url'],
                          'source_pages': transcribed['source_pages'],
                          'transcription_uncertainties': transcribed['transcription_uncertainties']})
            gold.append({'id': cid, 'total_score': int(score), 'points': labels, 'penalty': 0,
                         'label_origin': 'Explicit official College Board point-by-point commentary; code from assistant image transcription',
                         'commentary': explanation, 'source_url': transcription['source_url']})
        sources.append({'url': transcription['source_url'],
                        'pdf_sha256': hashlib.sha256((raw / (name + '.pdf')).read_bytes()).hexdigest(),
                        'transcription_sha256': hashlib.sha256(transcription_path.read_bytes()).hexdigest()})
    output = root / a.output
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'questions.json', questions)
    for name, rows in [('responses', cases), ('reference_labels', gold)]:
        (output / (name + '.jsonl')).write_text(''.join(json.dumps(row) + '\n' for row in rows))
    write_json(output / 'manifest.json', {'role': 'Older development data; not final-test evidence',
        'year': 2024, 'responses': len(cases), 'point_labels': 9 * len(cases),
        'source_quality': 'All student-image pages inspected by assistant. Transcription notes are retained; no algorithmic corrections were made from the scores.',
        'sources': sources, 'base_q1_manifest': json.loads((root / 'data/development-2024/manifest.json').read_text()),
        'reserved_2023_or_2026_content_used': False})
    load_dataset(output)
    print(json.dumps({'responses': len(cases), 'point_labels': len(cases) * 9, 'validated': True}))


if __name__ == '__main__':
    main()
