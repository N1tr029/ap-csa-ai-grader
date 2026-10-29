"""Recover official rubric table columns without mixing criteria and exceptions."""
import argparse
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

NS = '{http://www.w3.org/1999/xhtml}'


def lines(words):
    groups = []
    for word in sorted(words, key=lambda w: (w['y'], w['x'])):
        if not groups or abs(groups[-1][0] - word['y']) > 2:
            groups.append((word['y'], [word]))
        else:
            groups[-1][1].append(word)
    return [' '.join(w['text'] for w in sorted(group, key=lambda w: w['x'])) for _, group in groups]


def extract(path):
    count_text = subprocess.check_output(['pdfinfo', str(path)]).decode()
    count = int(re.search(r'^Pages:\s*(\d+)', count_text, re.M)[1])
    points = {}
    for page in range(2, min(count, 10) + 1):
        text = subprocess.check_output(['pdftotext', '-f', str(page), '-l', str(page), '-bbox-layout', str(path), '-']).decode()
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text)
        doc = ET.fromstring(text)
        words = [{'text': w.text or '', 'x': float(w.attrib['xMin']), 'y': float(w.attrib['yMax'])}
                 for w in doc.iter(NS + 'word')]
        text_words = {w['text'] for w in words}
        if 'Sample' in text_words and points:
            break
        markers = sorted([w for w in words if re.fullmatch('[1-9]', w['text'])
                          and 60 <= w['x'] <= 90 and 50 <= w['y'] <= 730], key=lambda w: w['y'])
        response_positions = [w['x'] for w in words if w['text'] == 'Responses' and w['y'] > 50]
        if not markers or not (response_positions or {'Decision', 'Rules', 'Criteria'} <= text_words):
            continue
        decision_x = min(response_positions) if response_positions else 306
        for i, marker in enumerate(markers):
            key = 'p' + marker['text']
            if key in points:
                raise ValueError(f'Repeated rubric point marker {key} on {path.name} page {page}')
            bottom = markers[i+1]['y'] - 1 if i+1 < len(markers) else 730
            totals = [w['y'] for w in words if w['text'] in {'Total', 'Question-specific'} and marker['y'] < w['y'] < bottom]
            if totals:
                bottom = min(totals) - 1
            region = [w for w in words if marker['y']-3 <= w['y'] < bottom]
            criterion = lines([w for w in region if marker['x']+8 <= w['x'] < decision_x-3])
            decisions = lines([w for w in region if decision_x-1 <= w['x'] < 510])
            points[key] = {'criterion': ' '.join(criterion), 'decision_rules': '\n'.join(decisions),
                           'source_page': page}
    if set(points) != {f'p{i}' for i in range(1, 10)}:
        raise ValueError('Expected exactly nine numbered rubric points: ' + str(sorted(points)))
    return points


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--output', type=Path, default=Path('data/question_contracts_v4.json'))
    a = p.parse_args()
    root = a.project.resolve()
    contracts = json.loads((root / 'data/question_contracts.json').read_text())
    requirements = {
        '2024-q2': 'Write the complete Scoreboard class. Constructor Scoreboard(String team1Name, String team2Name) stores both names, initializes both scores to zero, and makes team 1 active. public void recordPlay(int points) receives a nonnegative integer. Positive points are added only to the active team score and the team stays active. Zero points switch the active team, in either direction, without adding points. public String getScore() returns team1Score + "-" + team2Score + "-" + activeTeamName, without changing state. Different Scoreboard objects have independent state.',
        '2024-q3': 'WordChecker has an initialized private ArrayList<String> wordList with no null elements. (a) public boolean isWordChain(): wordList has at least two elements. Return true exactly when each element after the first contains the immediately previous element as a substring; otherwise false. Leave wordList unchanged. (b) public ArrayList<String> createList(String target): return a new list containing each wordList string that STARTS with target, with exactly its initial occurrence of target removed. A word equal to target contributes the empty string. Preserve order and leave wordList unchanged. Strings can be shorter than target, and there may be no matches.',
        '2024-q4': 'GridPath has private int[][] grid, initialized with distinct integer values that never change. Location(int r, int c) stores a row/column and supplies public int getRow() and getCol(). Inputs row and col are valid indices and are not the bottom-right position. (a) public Location getNextLoc(int row, int col): consider the neighbor below and neighbor to the right, when present. If both exist return a new Location for the smaller value; if only one exists return its Location. Do not return the grid value itself. (b) public int sumPath(int row, int col): use successive getNextLoc calls to follow a path to bottom-right and return the sum of all visited values INCLUDING the starting and ending cells. Assume getNextLoc works as intended regardless of part (a). Use coordinates from each returned Location for the next step.'}
    for qid, contract in requirements.items():
        contracts['questions'][qid] = {'year': 2024, 'contract': contract,
            'source_url': 'https://apcentral.collegeboard.org/media/pdf/ap24-frq-comp-sci-a.pdf'}
    for qid, contract in contracts['questions'].items():
        year, number = int(qid[:4]), int(qid[-1])
        if year in {2023, 2026} or year > 2026:
            raise ValueError('Reserved source in development contracts')
        path = (root / f'data/raw/ap25-apc-computer-science-a-q{number}.pdf' if year == 2025
                else root / f'data/raw/history/2024/ap24-apc-computer-science-a-q{number}.pdf')
        points = extract(path)
        contract['rubric_points'] = points
        contract['rubric_source'] = {'url': f'https://apcentral.collegeboard.org/media/pdf/ap{str(year)[2:]}-apc-computer-science-a-q{number}.pdf',
                                     'pdf_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                     'method': 'Poppler bounding-box table-column extraction; no sample code, commentary, or reference scores'}
        print(qid, 'nine rubric cells recovered', flush=True)
    contracts['format'] = 'v4: faithful compact requirements plus separately recovered official rubric cells'
    (root / a.output).write_text(json.dumps(contracts, indent=2) + '\n')


if __name__ == '__main__':
    main()
