"""Collect official older AP CSA sources; never download reserved exam years."""
import argparse
import concurrent.futures
import hashlib
import json
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

RESERVED = {2023, 2026}
BASE = 'https://apcentral.collegeboard.org/'


def fetch_one(root, year, kind, filename):
    if year in RESERVED or year >= 2026:
        raise ValueError('Reserved exam content cannot be collected for development')
    folder = root / 'data/raw/history' / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    attempts = []
    if path.exists() and path.read_bytes().startswith(b'%PDF-'):
        data = path.read_bytes()
        return {'year': year, 'kind': kind, 'file': str(path.relative_to(root)),
                'status': 'cached', 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(),
                'url': BASE + 'media/pdf/' + filename}
    for route in ['media/pdf/', 'pdf/']:
        url = BASE + route + filename
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'AP-CSA-Educational-Research/1.0'}), timeout=35) as response:
                final = response.url
                if urllib.parse.urlparse(final).hostname != 'apcentral.collegeboard.org':
                    raise ValueError('Source redirected off the official domain')
                data = response.read(20_000_001)
            if len(data) > 20_000_000 or not data.startswith(b'%PDF-'):
                attempts.append({'url': url, 'final_url': final, 'status': 'not_a_pdf'})
                continue
            if shutil.disk_usage(root).free < len(data) + 500_000_000:
                raise RuntimeError('Insufficient space for the source PDF')
            path.write_bytes(data)
            subprocess.run(['pdftotext', '-layout', str(path), str(path.with_suffix('.txt'))], check=True)
            return {'year': year, 'kind': kind, 'file': str(path.relative_to(root)), 'url': url,
                    'final_url': final, 'status': 'downloaded', 'bytes': len(data),
                    'sha256': hashlib.sha256(data).hexdigest()}
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            attempts.append({'url': url, 'status': 'unavailable', 'error': str(exc)})
    return {'year': year, 'kind': kind, 'status': 'unavailable', 'attempts': attempts}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--years', nargs='+', type=int, default=[2024, 2022, 2021, 2019])
    a = p.parse_args()
    if any(y in RESERVED or y >= 2026 or y < 2000 for y in a.years):
        raise ValueError('Only unreserved older development years may be collected')
    tasks = []
    for year in a.years:
        yy = str(year)[2:]
        for n in range(1, 5):
            tasks.append((year, f'samples_q{n}', f'ap{yy}-apc-computer-science-a-q{n}.pdf'))
        tasks.append((year, 'questions', f'ap{yy}-frq-{"comp-sci-a" if year == 2024 else "computer-science-a"}.pdf'))
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(fetch_one, a.project.resolve(), *task) for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            record = future.result()
            records.append(record)
            print(record['year'], record['kind'], record['status'], flush=True)
    output = a.project / 'research/source_catalog.json'
    output.write_text(json.dumps({'official_domain': 'apcentral.collegeboard.org',
                                 'reserved_content_downloaded': False,
                                 'reserved_years': sorted(RESERVED),
                                 'sources': sorted(records, key=lambda r: (r['year'], r['kind']))}, indent=2) + '\n')


if __name__ == '__main__':
    main()
