"""Recover exact allowed-year official assets via metadata; preserve bad captures too."""
import argparse
import base64
import hashlib
import json
import re
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path


def collect(year, root):
    if year not in {2019, 2021, 2022, 2024, 2025}:
        raise ValueError('Only explicit development years can be collected; reserved content stays sealed')
    folder = root / f'data/raw/history/{year}'
    folder.mkdir(parents=True, exist_ok=True)
    catalog = {'year': year, 'role': 'Raw source collection only; not ingested or counted as examples',
               'reserved_exam_content_requested': False, 'sources': []}
    output = root / f'research/archive-{year}-source-catalog.json'
    names = [f'ap{year % 100}-apc-computer-science-a-q{n}.pdf' for n in range(1, 5)] + [f'ap{year % 100}-frq-computer-science-a.pdf']
    for filename in names:
        original = 'https://apcentral.collegeboard.org/media/pdf/' + filename
        metadata = 'https://web.archive.org/cdx/search/cdx?' + urllib.parse.urlencode({
            'url': original, 'output': 'json', 'filter': 'statuscode:200', 'collapse': 'digest',
            'fl': 'timestamp,original,mimetype,statuscode,digest,length', 'limit': '3'})
        entry = {'original': original, 'metadata_url': metadata, 'year': year, 'attempts': []}
        catalog['sources'].append(entry)
        try:
            with urllib.request.urlopen(metadata, timeout=35) as response:
                snapshots = json.load(response)
            entry['snapshots'] = snapshots
            if len(snapshots) < 2: raise ValueError('No exact-asset archive snapshot')
            target = folder / filename
            for snapshot in snapshots[1:]:
                timestamp, _, _, _, expected, _ = snapshot
                url = 'https://web.archive.org/web/' + timestamp + 'id_/' + original
                attempt = {'timestamp': timestamp, 'url': url, 'archive_digest': expected}
                entry['attempts'].append(attempt)
                try:
                    cached = target.read_bytes() if target.exists() else None
                    if cached and base64.b32encode(hashlib.sha1(cached).digest()).decode() == expected:
                        data = cached
                    else:
                        with urllib.request.urlopen(url, timeout=45) as response:
                            if filename not in response.url: raise ValueError('Unexpected exact-asset redirect')
                            data = response.read(8_000_001)
                    if not data.startswith(b'%PDF-') or len(data) > 8_000_000: raise ValueError('Not a bounded PDF')
                    actual = base64.b32encode(hashlib.sha1(data).digest()).decode()
                    digest = hashlib.sha256(data).hexdigest()
                    attempt.update(sha256=digest, bytes=len(data), archive_digest_matches=(actual == expected))
                    if actual != expected: raise ValueError('Payload differs from archive CDX digest')
                    captured = folder / (Path(filename).stem + '-archive-' + timestamp + '.pdf')
                    if captured.exists() and captured.read_bytes() != data: raise ValueError('Existing archived original changed')
                    captured.write_bytes(data)
                    info = subprocess.run(['pdfinfo', str(captured)], capture_output=True, text=True)
                    text = subprocess.run(['pdftotext', '-layout', str(captured), '-'], capture_output=True, text=True)
                    if info.returncode or text.returncode or 'Syntax Error' in info.stderr + text.stderr:
                        attempt['pdf_diagnostics'] = (info.stderr + text.stderr)[-2500:]
                        raise ValueError('Unreadable/incomplete original archive capture; preserve and try next distinct snapshot')
                    if target.exists() and target.read_bytes() != data:
                        old = target.read_bytes();backup = folder / (Path(filename).stem + '-previous-' + hashlib.sha256(old).hexdigest()[:12] + '.pdf')
                        if not backup.exists(): backup.write_bytes(old)
                    target.write_bytes(data);target.with_suffix('.txt').write_text(text.stdout)
                    attempt['status'] = 'verified_readable'
                    entry.update(status='downloaded_and_verified', url=url, path=str(target.relative_to(root)),
                        sha256=digest, bytes=len(data), archive_digest=actual, pdf_pages=int(re.search(r'^Pages:\s*(\d+)', info.stdout, re.M)[1]))
                    break
                except Exception as exc:
                    attempt.update(status='unavailable', error=str(exc))
            if entry.get('status') != 'downloaded_and_verified':
                entry.update(status='unavailable', error='No readable digest-verified capture among the bounded metadata candidates')
        except Exception as exc:
            entry.update(status='unavailable', error=str(exc))
        output.write_text(json.dumps(catalog, indent=2) + '\n')
        print(filename, entry['status'], flush=True)
    return catalog


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--year', type=int, required=True)
    p.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    args = p.parse_args()
    collect(args.year, args.project.resolve())
