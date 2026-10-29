"""Preserve public copies of original College Board PDFs with explicit mirror provenance."""
import concurrent.futures
import hashlib
import json
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

SOURCES = [
    {'year': 2018, 'question': 1, 'url': 'https://blog.ivy-way.com/wp-content/uploads/2020/06/ap18-computer-science-a-q1.pdf'},
    {'year': 2018, 'question': 2, 'url': 'https://images.examples.com/wp-content/uploads/2024/09/AP-Computer-Science-A-2018-Sample-Responses-Question-2.pdf'},
    {'year': 2018, 'question': 3, 'url': 'https://blog.ivy-way.com/wp-content/uploads/2020/06/ap18-computer-science-a-q3.pdf'},
]


def collect(source, root):
    if source['year'] in {2023, 2026} or source['year'] >= 2026:
        raise ValueError('Reserved content cannot enter development collection')
    folder = root / 'data/raw/history' / str(source['year'])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'mirrored-samples-q{source["question"]}.pdf'
    try:
        if not path.exists():
            with urllib.request.urlopen(source['url'], timeout=35) as response:
                data = response.read(20_000_001)
            if len(data) > 20_000_000 or not data.startswith(b'%PDF-'):
                raise ValueError('Not a bounded PDF download')
            path.write_bytes(data)
        text = subprocess.check_output(['pdftotext', '-layout', str(path), '-']).decode()
        cover = text.split('\f')[0]
        if str(source['year']) not in cover or 'College Board' not in cover or not re.search(r'Computer\s+Science\s+A', cover, re.I):
            raise ValueError('Cover does not identify the expected College Board exam')
        path.with_suffix('.txt').write_text(text)
        return {**source, 'status': 'downloaded', 'file': str(path.relative_to(root)),
                'author': 'College Board', 'host_type': 'public mirror of original primary-source PDF',
                'original_official_url': f'https://apcentral.collegeboard.org/media/pdf/ap18-computer-science-a-q{source["question"]}.pdf',
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'bytes': path.stat().st_size,
                'development_ready': False, 'next_action': 'Inspect student images, full requirements, rubric, and explicit labels before adding to training'}
    except (urllib.error.URLError, ValueError) as exc:
        return {**source, 'status': 'unavailable_or_unverified', 'error': str(exc)}


def main():
    root = Path(__file__).resolve().parents[1]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(lambda source: collect(source, root), SOURCES))
    (root / 'research/mirrored_source_catalog.json').write_text(json.dumps({'reserved_years_downloaded': False, 'sources': records}, indent=2)+'\n')
    for record in records:
        print(record['year'], record['question'], record['status'], flush=True)


if __name__ == '__main__':
    main()
