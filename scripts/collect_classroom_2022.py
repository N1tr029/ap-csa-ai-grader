"""Check exact 2022 asset links beside the verified public classroom Q2 copy."""
import hashlib
import json
import re
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://smithcsrobot.weebly.com/uploads/6/0/9/5/60954939/'


def main():
    folder = ROOT / 'data/raw/history/2022'
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for number in [1, 3, 4]:
        name = f'ap22-apc-computer-science-a-q{number}.pdf'
        url = BASE + name
        record = {'year': 2022, 'question_number': number, 'url': url,
                  'discovery': 'Exact-year neighboring filename beside a verified public original PDF; not a content-returning search'}
        try:
            with urllib.request.urlopen(url, timeout=20) as response:
                body = response.read(15 * 1024 * 1024 + 1)
                record['final_url'] = response.geturl()
            if not body.startswith(b'%PDF') or len(body) > 15 * 1024 * 1024:
                raise ValueError('Response is not an acceptable PDF')
            path = folder / name
            path.write_bytes(body)
            title = subprocess.check_output(['pdftotext', '-f', '1', '-l', '1', str(path), '-']).decode()
            if not re.search(r'\b2022\b', title) or not re.search(rf'Question\s*{number}\b', title):
                raise ValueError('PDF title page does not match the requested development year/question; do not inspect it')
            subprocess.run(['pdftotext', '-layout', str(path), str(path.with_suffix('.txt'))], check=True)
            record.update(status='downloaded', sha256=hashlib.sha256(body).hexdigest(),
                          bytes=len(body), local_path=str(path.relative_to(ROOT)))
        except Exception as error:
            record.update(status='unavailable_or_unverified', error=str(error))
        rows.append(record)
        print(json.dumps(record), flush=True)
    (ROOT / 'research/classroom-2022-additional-catalog.json').write_text(
        json.dumps({'reserved_exam_urls_requested': False, 'sources': rows}, indent=2) + '\n')


if __name__ == '__main__':
    main()
