"""Download revision-pinned local weights, resuming bounded transfers and checking SHA-256."""
import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request,urlopen

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from csa_grader.model_assets import file_sha256,local_weight_files,weight_map_digest


def download(url,path,size,expected):
    temp=path.with_suffix(path.suffix+'.part')
    for attempt in range(4):
        offset=temp.stat().st_size if temp.exists() else 0
        if offset>size:raise ValueError('Partial download is larger than expected')
        if offset==size:break
        if shutil.disk_usage(path.parent).free<size-offset+500_000_000:
            raise RuntimeError('Insufficient free space for remaining bytes plus 500 MB reserve')
        headers={'Range':f'bytes={offset}-'} if offset else {}
        try:
            with urlopen(Request(url,headers=headers),timeout=60) as response:
                if offset and response.status==206:
                    if not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                        raise ValueError('Incorrect HTTP resume position')
                    mode='ab'
                else:
                    mode='wb'
                print('downloading',path.name,'from',offset if mode=='ab' else 0,'of',size,flush=True)
                with open(temp,mode) as output:shutil.copyfileobj(response,output,1024*1024)
            if temp.stat().st_size==size:break
        except (URLError,TimeoutError,ConnectionError) as exc:
            print('transfer interrupted',path.name,str(exc),flush=True)
            if attempt==3:raise
            time.sleep(2)
    if not temp.exists() or temp.stat().st_size!=size:raise ValueError('Download size mismatch')
    digest=file_sha256(temp)
    if expected and digest!=expected:raise ValueError('Partial file failed SHA-256 verification; it has not replaced the final model file')
    temp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--revision',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if not re.fullmatch(r'mlx-community/[A-Za-z0-9_.-]+',a.repo) or not re.fullmatch(r'[0-9a-f]{40}',a.revision):
        raise ValueError('Use a pinned mlx-community model revision')
    with urlopen('https://huggingface.co/api/models/'+a.repo+'/revision/'+a.revision+'?blobs=true',timeout=60) as response:meta=json.load(response)
    if meta['sha']!=a.revision:raise ValueError('Model revision mismatch')
    a.output.mkdir(parents=True,exist_ok=True)
    previous=a.output/'download-manifest.json'
    if previous.exists():
        old=json.loads(previous.read_text())
        if old['repo']!=a.repo or old['revision']!=a.revision:raise ValueError('Directory belongs to another model revision')
    files=[f for f in meta['siblings'] if f['rfilename'].endswith(('.json','.safetensors','.jinja','.txt')) and '/' not in f['rfilename']]
    manifest={'repo':a.repo,'revision':a.revision,'files':{}}
    for item in files:
        name=item['rfilename'];path=a.output/name;expected=item.get('lfs',{}).get('sha256')
        if not path.exists():download(f'https://huggingface.co/{a.repo}/resolve/{a.revision}/{name}',path,item['size'],expected)
        if path.stat().st_size!=item['size']:raise ValueError('Existing file size mismatch: '+name)
        digest=file_sha256(path)
        if expected and digest!=expected:raise ValueError('Existing file SHA-256 mismatch: '+name)
        manifest['files'][name]={'sha256':digest,'bytes':path.stat().st_size}
        print('verified',name,path.stat().st_size,flush=True)
    weights={path.name:manifest['files'][path.name]['sha256'] for path in local_weight_files(a.output)}
    manifest['weight_files']=sorted(weights);manifest['model_sha256']=weight_map_digest(weights)
    manifest['weight_hash_method']='single weight SHA-256' if set(weights)=={'model.safetensors'} else 'SHA-256 of canonical filename-to-SHA256 JSON map'
    (a.output/'download-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':main()
