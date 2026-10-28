"""Download a pinned MLX model without credentials, verifying the weight hash."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import urlopen

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--revision',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if not a.repo.startswith('mlx-community/') or len(a.revision)!=40:raise ValueError('Use a pinned mlx-community model revision')
    with urlopen('https://huggingface.co/api/models/'+a.repo+'/revision/'+a.revision+'?blobs=true',timeout=60) as r:meta=json.load(r)
    if meta['sha']!=a.revision:raise ValueError('Model revision mismatch')
    a.output.mkdir(parents=True,exist_ok=True)
    files=[f for f in meta['siblings'] if f['rfilename'].endswith(('.json','.safetensors','.jinja','.txt')) and '/' not in f['rfilename']]
    manifest={'repo':a.repo,'revision':a.revision,'files':{}}
    for item in files:
        name=item['rfilename'];path=a.output/name;expected=item.get('lfs',{}).get('sha256')
        if not path.exists():
            if shutil.disk_usage(a.output).free < item['size']+500_000_000:raise RuntimeError('Insufficient free disk for download plus 500 MB reserve')
            temp=path.with_suffix(path.suffix+'.part')
            with urlopen(f'https://huggingface.co/{a.repo}/resolve/{a.revision}/{name}',timeout=180) as r,open(temp,'wb') as out:shutil.copyfileobj(r,out,1024*1024)
            if temp.stat().st_size!=item['size']:raise ValueError('Download size mismatch for '+name)
            temp.replace(path)
        h=hashlib.sha256()
        with open(path,'rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
        if expected and h.hexdigest()!=expected:raise ValueError('SHA-256 mismatch for '+name)
        manifest['files'][name]={'sha256':h.hexdigest(),'bytes':path.stat().st_size}
        print('verified',name,path.stat().st_size,flush=True)
    manifest['model_sha256']=manifest['files']['model.safetensors']['sha256']
    (a.output/'download-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__':main()
