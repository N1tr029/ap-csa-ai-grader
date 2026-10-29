"""Verify local single-file or sharded model weights without remote loading."""
import hashlib
import json
import re
from pathlib import Path


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def weight_map_digest(weights):
    if set(weights) == {'model.safetensors'}:
        return weights['model.safetensors']
    return hashlib.sha256(json.dumps(weights, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def local_weight_files(model):
    model = Path(model)
    index = model / 'model.safetensors.index.json'
    if index.exists():
        names = sorted(set(json.loads(index.read_text())['weight_map'].values()))
        if not names or any(not re.fullmatch(r'model(?:-\d+-of-\d+)?\.safetensors', name) for name in names):
            raise ValueError('Invalid local weight index')
    else:
        names = ['model.safetensors']
    files = [model / name for name in names]
    if any(not path.is_file() for path in files):
        raise ValueError('Local model weights are incomplete')
    return files


def verify_model_assets(model):
    model = Path(model)
    manifest = json.loads((model / 'download-manifest.json').read_text())
    hashes = {path.name: file_sha256(path) for path in local_weight_files(model)}
    if weight_map_digest(hashes) != manifest['model_sha256']:
        raise ValueError('Model weights differ from the verified download manifest')
    for name, metadata in manifest.get('files', {}).items():
        if Path(name).name != name:
            raise ValueError('Invalid manifest file path')
        path = model / name
        actual = hashes.get(name) or file_sha256(path)
        if actual != metadata['sha256']:
            raise ValueError('Model asset changed: ' + name)
    return manifest
