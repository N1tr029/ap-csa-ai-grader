#!/usr/bin/env python3
"""Install a checksum-pinned official Ollama CLI and fetch public study sources."""

import argparse
import hashlib
import platform
import shutil
import subprocess
import tempfile
import venv
from pathlib import Path
from urllib.request import Request, urlopen

VERSION = "0.40.12"
CHECKSUM = "1d1b4c2cf40d2a239f9b08a77384830800a8542c744a55f47247f9baf85b55d2"
ROOT = Path(__file__).resolve().parents[1]


def download(url, destination):
    with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-only", action="store_true")
    parser.add_argument("--analysis", action="store_true", help="Install optional PDF and plotting dependencies in a local cache")
    args = parser.parse_args()
    if not args.sources_only:
        if platform.system() != "Darwin":
            parser.error("This runtime installer targets macOS. Install official Ollama for your platform, then use --sources-only.")
        dest = Path.home() / "Library/Caches/csa-grader" / f"ollama-{VERSION}"
        executable = dest / "ollama"
        verified = executable.exists() and subprocess.run(["codesign", "--verify", str(executable)], capture_output=True).returncode == 0
        if not verified:
            if shutil.disk_usage(ROOT).free < 1_000_000_000:
                parser.error("Need at least 1 GB free for runtime extraction, plus 2.5 GB for the model.")
            with tempfile.TemporaryDirectory(prefix="csa-ollama-") as folder:
                archive = Path(folder) / "ollama.tgz"
                download(f"https://github.com/ollama/ollama/releases/download/v{VERSION}/ollama-darwin.tgz", archive)
                if hashlib.sha256(archive.read_bytes()).hexdigest() != CHECKSUM:
                    raise RuntimeError("Official runtime archive checksum does not match; refusing installation")
                dest.mkdir(parents=True, exist_ok=True)
                subprocess.run(["tar", "-xzf", str(archive), "-C", str(dest)], check=True)
                subprocess.run(["codesign", "--verify", str(executable)], check=True)
        print(f"Verified local runtime: {executable}")
    raw = ROOT / "data/raw"
    raw.mkdir(parents=True, exist_ok=True)
    names = ["ap25-frq-computer-science-a.pdf", "ap25-sg-computer-science-a.pdf"]
    names += [f"ap25-apc-computer-science-a-q{i}.pdf" for i in range(1, 5)]
    for name in names:
        target = raw / name
        if target.exists() and target.read_bytes()[:4] == b"%PDF":
            continue
        with tempfile.TemporaryDirectory(prefix="csa-source-") as folder:
            staged = Path(folder) / name
            download("https://apcentral.collegeboard.org/media/pdf/" + name, staged)
            if staged.read_bytes()[:4] != b"%PDF":
                raise ValueError("Source download is not a PDF")
            shutil.copyfile(staged, target)
        print(f"Downloaded source: {name}")
    if args.analysis:
        environment = Path.home() / "Library/Caches/csa-grader/python"
        venv.EnvBuilder(with_pip=True).create(environment)
        subprocess.run([str(environment / "bin/python"), "-m", "pip", "install", "--no-cache-dir", "-r", str(ROOT / "requirements-local.lock")], check=True)
        print(f"Analysis environment: {environment}")
    print("Next: ./scripts/start_local.sh (terminal 1), ./scripts/pull_model.sh (terminal 2)")


if __name__ == "__main__":
    main()
