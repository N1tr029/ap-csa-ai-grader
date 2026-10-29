"""Recover official rubric part headings without using sample code or scores."""
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NS = '{http://www.w3.org/1999/xhtml}'


def page_heading(pdf, page):
    xml = subprocess.check_output(['pdftotext', '-f', str(page), '-l', str(page), '-bbox-layout', str(pdf), '-']).decode()
    xml = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', xml)
    words = [{'text': w.text or '', 'x': float(w.attrib['xMin']), 'y': float(w.attrib['yMax'])}
             for w in ET.fromstring(xml).iter(NS + 'word')]
    markers = [w for w in words if re.fullmatch(r'(?:\([a-z]\)|[a-z]\.)', w['text'])
               and 40 <= w['x'] <= 100 and 30 <= w['y'] <= 145]
    if len(markers) > 1:
        raise ValueError(f'Ambiguous rubric part heading in {pdf.name} page {page}')
    if not markers:
        return None
    marker = markers[0]
    heading = ' '.join(w['text'] for w in sorted(words, key=lambda w: w['x'])
                      if abs(w['y'] - marker['y']) <= 5 and marker['x'] + 8 < w['x'] < 340)
    if not heading:
        raise ValueError(f'Rubric part label has no readable heading: {pdf.name} page {page}')
    return {'part': re.search('[a-z]', marker['text'])[0], 'heading': heading, 'source_page': page}


def main():
    source = ROOT / 'data/development-multiyear-v2/question_contracts.json'
    output = ROOT / 'data/question_contracts_v6_scoped.json'
    if output.exists():
        raise ValueError('Choose a fresh immutable contract snapshot')
    contracts = json.loads(source.read_text())
    for qid, contract in contracts['questions'].items():
        year, number = int(qid[:4]), int(qid[-1])
        if year not in {2022, 2024, 2025}:
            raise ValueError('Only already-ingested development years are allowed')
        name = f'ap{str(year)[-2:]}-apc-computer-science-a-q{number}.pdf'
        path = ROOT / ('data/raw' if year == 2025 else f'data/raw/history/{year}') / name
        cells = contract['rubric_points']
        pages = sorted({cell['source_page'] for cell in cells.values()})
        headings = {page: page_heading(path, page) for page in pages}
        current = None
        for page in pages:
            if headings[page]:
                current = headings[page]
            for point, cell in cells.items():
                if cell['source_page'] == page:
                    cell['scope'] = dict(current) if current else {'part': None, 'heading': 'Whole class response', 'source_page': page}
        if any(headings.values()) and any(cell['scope']['part'] is None for cell in cells.values()):
            raise ValueError('A split rubric has an unrecovered initial part heading')
        contract['scope_source'] = {'pdf_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'method': 'Official scoring-table part labels and headings from PDF coordinates; carried onto continuation pages. No sample code or reference labels used.'}
        print(qid, json.dumps({point: cell['scope'] for point, cell in cells.items()}), flush=True)
    contracts['format'] = 'v6: verified compact requirements, official rubric cells, and original part/method scope'
    output.write_text(json.dumps(contracts, indent=2) + '\n')


if __name__ == '__main__':
    main()
