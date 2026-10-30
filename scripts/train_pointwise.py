"""Local-only MLX QLoRA with prompt masking and an auditable run manifest."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time
import types
from contextlib import nullcontext
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--iters',type=int,default=80);p.add_argument('--learning-rate',type=float,default=5e-5);p.add_argument('--resume',type=Path);p.add_argument('--decision-only',action='store_true');p.add_argument('--bf16-base',action='store_true',help='Cast F16 base parameters to BF16 in training only; preserve FP32 adapters and packed integers');p.add_argument('--guard-gradients',action='store_true');p.add_argument('--num-layers',type=int,default=4);p.add_argument('--val-batches',type=int,default=6);p.add_argument('--steps-per-eval',type=int,default=20);a=p.parse_args()
    if not 1<=a.num_layers<=8:raise ValueError('Use a bounded 1-8-layer local adapter')
    # Prevent implicit remote loading or telemetry. Models and data must already be local.
    os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_DATASETS_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
    sys.path.insert(0,str(a.project/'src'))
    from csa_grader.model_assets import verify_model_assets
    verify_model_assets(a.model)
    data_manifest=json.loads((a.data/'manifest.json').read_text())
    if any(row['year']>=2026 or row['year']==2023 for row in data_manifest['rows']):raise ValueError('Reserved exam found in development data')
    if a.decision_only and not data_manifest.get('binary_output'):raise ValueError('Decision-only loss requires binary training data')
    train_questions={r['question_id'] for r in data_manifest['rows'] if r['split']=='train'}
    valid_questions={r['question_id'] for r in data_manifest['rows'] if r['split']=='valid'}
    if train_questions & valid_questions:raise ValueError('A question family crosses training and validation')
    if data_manifest['max_tokens']>4096:raise ValueError('Training would truncate a supervised example')
    sequence_length=((data_manifest['max_tokens']+255)//256)*256
    if a.output.exists():raise ValueError('Use a fresh adapter directory to preserve earlier experiments')
    sys.path.insert(0,str(a.project/'src'))
    from csa_grader.gpu_job import acquire_gpu_lock
    from training_health import verify_finite_adapter
    resume_numeric_check=verify_finite_adapter(a.resume) if a.resume else None
    gpu_lock=acquire_gpu_lock('training')
    from mlx_lm.lora import CONFIG_DEFAULTS,run
    config={**CONFIG_DEFAULTS,'model':str(a.model.resolve()),'data':str(a.data.resolve()),'adapter_path':str(a.output.resolve()),'train':True,'mask_prompt':True,'batch_size':1,'num_layers':a.num_layers,'iters':a.iters,'learning_rate':a.learning_rate,'steps_per_report':10,'steps_per_eval':a.steps_per_eval,'save_every':20,'val_batches':a.val_batches,'grad_checkpoint':True,'max_seq_length':sequence_length,'seed':42,'report_to':None,'resume_adapter_file':str(a.resume.resolve()) if a.resume else None}
    a.output.mkdir(parents=True)
    started=time.monotonic()
    manifest={'created_at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'config':config,'model':json.loads((a.model/'download-manifest.json').read_text()),'data_sha256':{name:sha(a.data/name) for name in ['train.jsonl','valid.jsonl','manifest.json']},'resume_adapter_sha256':sha(a.resume) if a.resume else None,'resume_numeric_check':resume_numeric_check,'training_source_sha256':{name:sha(a.project/name) for name in ['scripts/train_pointwise.py','scripts/training_health.py','scripts/guarded_optimizer.py','scripts/local_training_data.py','scripts/strict_completion_training.py','scripts/training_precision.py','src/csa_grader/binary_training.py']},'reserved_exam_year':2026,'reserved_exam_opened':False,'packages':{n:importlib.metadata.version(n) for n in ['mlx','mlx-lm','transformers','tokenizers']},'status':'running','decision_only_loss':a.decision_only,'bf16_training_base':a.bf16_base,'loss_padding_policy':'No prompt/EOS/padding loss in decision-only mode; strict exclusive completion-end mask otherwise.','gradient_update_guard':{'enabled':a.guard_gradients,'max_norm':1.0 if a.guard_gradients else None,'rejected_updates_recorded':a.guard_gradients},'nonfinite_loss_guard':'Abort on the first non-finite training/validation loss report before the next checkpoint save; training reports every 10 steps.','method':f'QLoRA, {a.num_layers} final transformer layers, rank 8, '+('class-balanced answer-token-only loss' if a.decision_only else 'mask prompt')+', gradient checkpointing','purpose':'development experiment; no real-exam readiness claim'}
    (a.output/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    try:
        from training_health import guard_loss_reports
        import mlx_lm.lora as lora
        from guarded_optimizer import guard_adam_updates
        gradient_guard=guard_adam_updates(lora,a.output/'training_update_guard.json',max_attempts=a.iters) if a.guard_gradients else nullcontext()
        from local_training_data import local_split_loader
        from training_precision import bf16_training_base
        precision_context=bf16_training_base(lora,a.output/'training_precision_audit.json') if a.bf16_base else nullcontext()
        with local_split_loader(lora), guard_loss_reports(lora), gradient_guard, precision_context:
            if a.decision_only:
                from csa_grader.binary_training import run_decision_training
                run_decision_training(types.SimpleNamespace(**config))
            else:
                from strict_completion_training import run_strict_completion_training
                run_strict_completion_training(types.SimpleNamespace(**config))
        manifest['final_numeric_check']=verify_finite_adapter(a.output/'adapters.safetensors')
        manifest['status']='complete';manifest['adapter_sha256']=sha(a.output/'adapters.safetensors')
    except BaseException as exc:
        manifest['status']='failed';manifest['error']=str(exc);raise
    finally:
        precision_audit=a.output/'training_precision_audit.json'
        if precision_audit.exists():manifest['training_precision_audit']=json.loads(precision_audit.read_text())
        update_audit=a.output/'training_update_guard.json'
        if update_audit.exists():manifest['training_update_audit']=json.loads(update_audit.read_text())
        manifest['elapsed_seconds']=round(time.monotonic()-started,3)
        manifest['finished_at']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
        (a.output/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__':main()
