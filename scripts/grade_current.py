"""Run the selected measured profile, or explicitly preview the direct rubric experiment."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--question',required=True)
    parser.add_argument('--response',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--simple',action='store_true',help='Use the direct official-rubric experiment before promotion')
    parser.add_argument('--preview-command',action='store_true',help='Show the local command without loading a model')
    args=parser.parse_args();root=args.project.resolve()
    settings=json.loads((root/'research/current_grader.json').read_text())
    chosen=settings['simple_experiment' if args.simple else 'active']
    if chosen.get('adapter') is not None:raise ValueError('The restored/simple profiles must use the base model')
    command=[sys.executable,str(root/'scripts/grade_pointwise.py'),'--project',str(root),
             '--data',str(root/chosen['data']),'--profile',str(root/chosen['profile']),
             '--model',chosen['model'],'--question',args.question,
             '--response',str(args.response.resolve()),'--output',str(args.output.resolve())]
    if chosen.get('contracts'):command+=['--contracts',str(root/chosen['contracts'])]
    if args.preview_command:
        print(json.dumps({'selected_profile':chosen['name'],'role':chosen['role'],'command':command},indent=2));return
    if not (root/chosen['profile']).exists():raise ValueError('The new evaluation is still starting; its profile is not saved yet')
    raise SystemExit(subprocess.call(command,cwd=root))


if __name__=='__main__':main()
