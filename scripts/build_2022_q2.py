"""Build three additional official scored responses, preserving source limitations."""
import hashlib
import json
import re
import sys
from pathlib import Path
from extract_rubric_tables import extract
from build_2024_expanded import official_labels

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from csa_grader.core import load_dataset, write_json


def clean(text):
    return '\n'.join(line.rstrip() for line in text.splitlines() if not re.search(
        r'AP.?\s*Computer\s+Science\s+A\s+2022|©\s*2022|Visit College Board|^\s*Question\s+2(?:\s*\(continued\))?\s*$', line, re.I)).strip()


def main():
    raw = ROOT / 'data/raw/history/2022/ap22-apc-computer-science-a-q2.pdf'
    transcription_path = ROOT / 'data/transcriptions/2022-q2.json'
    transcription = json.loads(transcription_path.read_text())
    pages = raw.with_suffix('.txt').read_text().split('\f')
    cells = extract(raw)
    overview = clean(pages[8].split('Sample: 2A')[0])
    requirements = ('Write the complete Textbook subclass of the provided Book class. Book maintains private title and price information and provides a constructor, getTitle, and getBookInfo. '
        'Textbook(String, double, int) initializes the superclass with title and price and maintains only edition information in the subclass. '
        'public int getEdition() returns the edition. public boolean canSubstituteFor(Textbook other) determines whether this book has the same title and an edition greater than or equal to the other book. '
        'public String getBookInfo() extends the superclass book-information string by a hyphen and the edition. Apply each numbered criterion independently, including its explicit exceptions.')
    question = {'id': '2022-q2', 'year': 2022, 'question_number': 2, 'title': 'Textbook / inheritance and class design',
                'max_score': 9, 'prompt': overview, 'criteria': {point: cell['criterion'] for point, cell in cells.items()},
                'rubric': '\n\n'.join(f"{point[1:]} {cell['criterion']}\n{cell['decision_rules']}" for point, cell in cells.items()),
                'policy': clean(pages[1]), 'sources': {'rubric_url': transcription['source_url'],
                    'official_asset_url': transcription['official_asset_url'],
                    'question_prompt_status': 'Original publisher scoring overview and verified compact requirements; full original exam question PDF has not been recovered. Use the supplied compact contract.'}}
    commentary = re.sub(r'\s+', ' ', ' '.join(clean(page) for page in pages[8:])).split('Sample: 2A', 1)[1]
    blocks = re.split(r'Sample:\s*2([ABC])\s+Score:\s*(\d+)', 'Sample: 2A' + commentary)
    if len(blocks) != 10:
        raise ValueError('Expected exactly three explicit commentary blocks')
    cases, labels = [], []
    for index in range(1, len(blocks), 3):
        letter, score, explanation = blocks[index:index+3]
        points = official_labels(explanation)
        if len(points) != 9 or sum(points.values()) != int(score):
            raise ValueError('Incomplete or inconsistent official point labels')
        sample = transcription['samples'][letter]
        case_id = '2022-q2-' + letter
        cases.append({'id': case_id, 'question_id': '2022-q2', 'split': 'development',
                      'response': sample['code'], 'source_url': transcription['source_url'],
                      'source_pages': sample['source_pages'], 'transcription_uncertainties': sample['transcription_uncertainties']})
        labels.append({'id': case_id, 'total_score': int(score), 'points': points, 'penalty': 0,
                       'commentary': explanation, 'source_url': transcription['source_url'],
                       'label_origin': 'Explicit official point-by-point commentary; code from visual transcription'})
    output = ROOT / 'data/development-2022-q2'
    output.mkdir(exist_ok=True)
    write_json(output / 'questions.json', [question])
    for name, rows in [('responses', cases), ('reference_labels', labels)]:
        (output / f'{name}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    write_json(output / 'question_contracts.json', {'questions': {'2022-q2': {'year': 2022, 'contract': requirements,
            'rubric_points': cells, 'rubric_source': {'url': transcription['source_url'], 'pdf_sha256': transcription['source_pdf_sha256'],
            'method': 'Original College Board PDF publicly mirrored by a classroom; coordinate-separated rubric extraction, no reference commentary in input contract.'}}}})
    write_json(output / 'manifest.json', {'role': 'Additional older development responses; not test evidence and not part of the active 24-response evaluation',
            'year': 2022, 'responses': 3, 'point_labels': 27, 'source_url': transcription['source_url'],
            'source_pdf_sha256': transcription['source_pdf_sha256'], 'transcription_sha256': hashlib.sha256(transcription_path.read_bytes()).hexdigest(),
            'source_quality': 'All student-image pages visually inspected; ambiguity notes retained. Full original question PDF unavailable at attempted links; verified compact requirements come from official scoring overview and rubric.',
            'reserved_2023_or_2026_content_used': False})
    load_dataset(output)
    print(json.dumps({'responses': 3, 'point_labels': 27, 'validated': True}))


if __name__ == '__main__':
    main()
