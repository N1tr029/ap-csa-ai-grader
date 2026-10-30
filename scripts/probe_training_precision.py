"""No-update precision check on known data with exactly the four-layer LoRA trainables."""
import os,sys,json,math,hashlib
from pathlib import Path
from collections import Counter
import numpy as np

def main():
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root/'src'),str(root/'scripts')]
    os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_DATASETS_OFFLINE']='1'
    from csa_grader.gpu_job import acquire_gpu_lock
    lock=acquire_gpu_lock('four-layer known-training precision probe')
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner.trainer import grad_checkpoint
    from csa_grader.binary_training import BinaryDecisionDataset,binary_decision_loss
    folder=Path('/Users/hassanahmed/Library/Caches/csa-grader/adapters/known-rubric-binary-epoch1')
    model,tok=load('/Users/hassanahmed/Library/Caches/csa-grader/training-models/Qwen2.5-Coder-7B-Instruct-4bit',adapter_path=str(folder),tokenizer_config={'trust_remote_code':False})
    model.freeze()
    for _,layer in model.named_modules():
        if 'lora_a' in layer and 'lora_b' in layer:
            layer.unfreeze(recurse=False,keys=['lora_a','lora_b'])
    trainable=tree_flatten(model.trainable_parameters())
    count=sum(p.size for _,p in trainable)
    assert count==2883584 and len(trainable)==56
    assert all(n.rsplit('.',1)[-1] in ['lora_a','lora_b'] for n,_ in trainable)
    grad_checkpoint(model.layers[0])
    model.train()
    data=root/'data/training/pointwise-v19-known-binary'
    rows=[json.loads(l) for l in (data/'train.jsonl').read_text().splitlines()]
    manifest=json.loads((data/'manifest.json').read_text())
    dataset=BinaryDecisionDataset(rows,tok)
    processed=[dataset.process(row) for row in rows]
    ordered=sorted(range(len(rows)),key=lambda i:len(processed[i][0]))
    perm=np.random.RandomState(42).permutation(len(rows))
    selected=[ordered[int(perm[n-1])] for n in [84,90]]
    counts=manifest['train_label_counts'];weights=[len(rows)/(2*counts[k]) for k in ['true','false']]
    ids=[dataset.label_ids[k] for k in ['true','false']]
    output=root/'research/round-19-precision-probe.json'
    if output.exists():raise ValueError('Preserve prior probe results')
    result={'checkpoint':str(folder/'adapters.safetensors'),'checkpoint_sha256':hashlib.sha256((folder/'adapters.safetensors').read_bytes()).hexdigest(),
            'role':'Known-row numeric diagnostic; zero optimizer updates; no accuracy claim.',
            'training_parameter_count':count,'gradient_checkpointing':True,'all_base_parameters_frozen':True,
            'original_probe_status':'Earlier process disappeared across tool-session/environment reconnect; cause unconfirmed, no completed comparison. It had not explicitly frozen base parameters; that unmatched diagnostic is not used as training evidence.',
            'rows':[],'status':'running'}
    def save():output.write_text(json.dumps(result,indent=2)+'\n')
    save()
    for dtype in ['original-float16-base','bfloat16-base']:
        if dtype=='bfloat16-base':
            model.set_dtype(mx.bfloat16,predicate=lambda d:d==mx.float16)
        result[dtype+'_parameter_dtypes']=dict(Counter(str(p.dtype) for _,p in tree_flatten(model.parameters())))
        print('dtype',dtype,'trainable',count,flush=True)
        for i in selected:
            tokens,offset=processed[i]
            cap=min(2816,1+32*((len(tokens)+31)//32))
            padded=np.zeros((1,cap),np.int32);padded[0,:len(tokens)]=tokens
            batch=mx.array(padded);lengths=mx.array([[offset,len(tokens)]])
            def loss(m,b,l):return binary_decision_loss(m,b,l,ids,weights)
            (lv,nt),grad=nn.value_and_grad(model,loss)(model,batch,lengths)
            flat=[g.astype(mx.float32) for _,g in tree_flatten(grad)]
            norm=mx.sqrt(sum(mx.sum(g*g) for g in flat))
            finite=mx.all(mx.stack([mx.all(mx.isfinite(g)) for g in flat]))
            mx.eval(lv,norm,finite)
            value=float(lv.item());gn=float(norm.item())
            row={'dtype':dtype,'training_row':i,'case_id':manifest['rows'][i]['case_id'],'point':manifest['rows'][i]['point'],
                 'tokens':len(tokens),'loss':value if math.isfinite(value) else str(value),'gradient_norm':gn if math.isfinite(gn) else str(gn),'all_gradients_finite':bool(finite.item())}
            result['rows'].append(row);print(json.dumps(row),flush=True);save()
            del grad,flat,lv,norm,finite
            mx.clear_cache()
    result['status']='complete';result['peak_metal_memory_bytes']=mx.get_peak_memory();save()
    print('complete',flush=True)

if __name__=='__main__':main()
