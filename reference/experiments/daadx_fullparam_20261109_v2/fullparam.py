"""Task-path full-parameter FSDP2 with padded collective evaluation and DCP."""
import argparse,datetime,hashlib,json,math,os,random,time,traceback
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.tensor import DTensor
from torch.distributed.fsdp import fully_shard,MixedPrecisionPolicy,CPUOffloadPolicy
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper,CheckpointImpl
from torch.distributed.checkpoint.state_dict import get_state_dict,set_state_dict,StateDictOptions,get_model_state_dict
import baseline_entry as base
from common import load_inputs,read_path,digest,write_new
from schedule import epoch_groups,ordered_predictions,warm_cosine

class Backbone(torch.nn.Module):
    def __init__(self,body):super().__init__();self.body=body
    def get_base_model(self):return self.body
    @property
    def config(self):return self.body.config

def local_hash(value):
    h=hashlib.sha256()
    def add(v):
        if isinstance(v,DTensor):
            h.update(str((v.shape,v.placements)).encode());v=v.to_local()
        if torch.is_tensor(v):
            t=v.detach().cpu().contiguous();h.update(str((t.shape,t.dtype)).encode());h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v,np.ndarray):h.update(v.tobytes())
        elif isinstance(v,dict):
            for k in sorted(v,key=str):h.update(str(k).encode());add(v[k])
        elif isinstance(v,(list,tuple)):
            for item in v:add(item)
        else:h.update(repr(v).encode())
    add(value);return h.hexdigest()

def gather(v):
    values=[None]*dist.get_world_size();dist.all_gather_object(values,v);return values

def rng():return dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),numpy=np.random.get_state(),python=random.getstate())

def construct(spec,local):
    parent=spec['parent_spec'];device=torch.device('cuda',local)
    if spec['variant']=='plain':
        model=base.Model(parent,'lora',device);native=model.native
        owner=native
    else:
        model=base.HostPayloadModel(parent,'motion_cross',device);native=model.native
        owner=native.native
    # Zero-output freshly constructed adapters are removed, not merged/trained.
    assert all(not p.count_nonzero() for n,p in owner.backbone.named_parameters() if 'lora_B' in n)
    raw=owner.backbone.unload()
    raw.gradient_checkpointing_disable()
    vocab_params=sum(p.numel() for p in raw.lm_head.parameters())
    raw.lm_head=torch.nn.Identity()
    raw.requires_grad_(True)
    owner.backbone=Backbone(raw)
    assert not any('lora_' in n for n,_ in model.named_parameters())
    initial_head=local_hash(native.head.state_dict())
    expected=spec['reference_initial_head_sha256']
    # The baseline's own hashing helper defines its head fingerprint.
    head_sha=base.state_sha(native.head.state_dict()) if spec['variant']=='plain' else base.tree_sha(native.head.state_dict())
    assert head_sha==expected,'CORA initialization changed'
    motion_sha=local_hash(native.motion.state_dict()) if spec['variant']=='motion' else None
    before_count=sum(p.numel() for p in raw.parameters())
    assert before_count>20_000_000_000 and all(p.requires_grad for p in raw.parameters())
    ignored=set(native.motion.parameters()) if spec['variant']=='motion' else set()
    policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16,reduce_dtype=torch.float32,cast_forward_inputs=True)
    wrapped=[]
    for name,module in list(model.named_modules()):
        if type(module).__name__ in ('Qwen3_5DecoderLayer','Qwen3_5VisionBlock') or (isinstance(module,torch.nn.Embedding) and 'language_model' in name):
            module.float()
            if type(module).__name__ in ('Qwen3_5DecoderLayer','Qwen3_5VisionBlock'):
                wrapped_module=checkpoint_wrapper(module,checkpoint_impl=CheckpointImpl.NO_REENTRANT)
                parent_name,child_name=name.rsplit('.',1)
                setattr(model.get_submodule(parent_name),child_name,wrapped_module)
                module=wrapped_module
            fully_shard(module,mp_policy=policy,reshard_after_forward=True,offload_policy=CPUOffloadPolicy(pin_memory=True))
            wrapped.append(name)
    assert sum('.layers.' in n for n in wrapped)==64 and sum('.blocks.' in n for n in wrapped)==27
    # Streamed per-block casting above avoids a full unsharded FP32 GPU copy.
    model.float()
    fully_shard(model,mp_policy=MixedPrecisionPolicy(),reshard_after_forward=True,ignored_params=ignored,offload_policy=CPUOffloadPolicy(pin_memory=True))
    params=[dict(params=list(native.head.parameters()),lr=3e-5),dict(params=[p for p in owner.backbone.parameters() if p.requires_grad],lr=2e-5)]
    opt=torch.optim.AdamW(params,weight_decay=.05,foreach=False)
    info=dict(full_task_backbone_parameters=before_count,unused_vocabulary_head_parameters=vocab_params,lora_parameters=0,wrapped_modules=len(wrapped),activation_checkpoint_wrappers=91,hf_checkpointing_disabled=True,cpu_parameter_optimizer_offload=True,reference_head_sha256=head_sha,initial_head_local_sha256=initial_head,I3D_sha256=motion_sha,base='original BF16 weights with sharded FP32 master parameters',parameter_dtype='float32',compute_dtype='bfloat16',optimizer_moments='float32')
    return model,opt,info

def evaluate(model,reader,records):
    model.eval();rank=dist.get_rank();world=dist.get_world_size();local=[]
    with torch.no_grad():
        for offset in range(0,len(records),world):
            idx=offset+rank;valid=idx<len(records);r=records[idx if valid else 0]
            out=model(reader.decode(r));assert all(torch.isfinite(out[k]).all() for k in ('logits','expected','observed'))
            if valid:local.append(dict(name=r['file_name'],label=int(r['maneuver']),probability=out['logits'].softmax(-1)[0].float().cpu().numpy(),expected=out['expected'].softmax(-1)[0].float().cpu().numpy(),observed=out['observed'].softmax(-1)[0].float().cpu().numpy()))
    rows=ordered_predictions(gather(local),[r['file_name'] for r in records]);model.reshard();return rows

def predictions(path,rows):
    if dist.get_rank()==0:
        with path.open('xb') as f:np.savez_compressed(f,names=[r['name'] for r in rows],labels=[r['label'] for r in rows],probabilities=np.stack([r['probability'] for r in rows]),expected=np.stack([r['expected'] for r in rows]),observed=np.stack([r['observed'] for r in rows]))
    dist.barrier()

def save(model,opt,sched,directory,epoch,full,spec_sha):
    if dist.get_rank()==0:directory.mkdir()
    dist.barrier();model.reshard()
    options=StateDictOptions(cpu_offload=True,ignore_frozen_params=True)
    if full:
        ms,osd=get_state_dict(model,opt,options=options);state={'model':ms,'optimizer':osd}
    else:
        ms=get_model_state_dict(model,options=options);state={'model':ms}
    signatures=gather(local_hash(state))
    dcp.save(state,checkpoint_id=str(directory/'shards'))
    torch.save(dict(rng=rng(),scheduler=sched.state_dict(),epoch=epoch),directory/f'rank{dist.get_rank()}.pt')
    dist.barrier()
    if dist.get_rank()==0:write_new(directory/'COMPLETE.json',dict(epoch=epoch,full_training_state=full,spec_sha256=spec_sha,rank_state_sha256=signatures,world_size=dist.get_world_size(),independent_test=False))
    dist.barrier()

def restore(model,opt,sched,directory,spec_sha):
    rec=json.loads((directory/'COMPLETE.json').read_text());assert rec['spec_sha256']==spec_sha and rec['full_training_state']
    options=StateDictOptions(cpu_offload=True,ignore_frozen_params=True)
    ms,osd=get_state_dict(model,opt,options=options);state={'model':ms,'optimizer':osd}
    dcp.load(state,checkpoint_id=str(directory/'shards'))
    assert gather(local_hash(state))==rec['rank_state_sha256'],'DCP loaded shards differ'
    set_state_dict(model,opt,model_state_dict=state['model'],optim_state_dict=state['optimizer'],options=options)
    del state,ms,osd
    r=torch.load(directory/f'rank{dist.get_rank()}.pt',map_location='cpu',weights_only=False);sched.load_state_dict(r['scheduler'])
    rr=r['rng'];torch.set_rng_state(rr['torch']);torch.cuda.set_rng_state(rr['cuda']);np.random.set_state(rr['numpy']);random.setstate(rr['python'])
    assert local_hash(rng())==local_hash(rr)
    return rec['epoch']

def train_epoch(model,reader,records,epoch,weight,opt,sched,objective,diagnostic):
    model.train();rank=dist.get_rank();world=dist.get_world_size();names=[];total=torch.zeros(2,device='cuda',dtype=torch.float64)
    if hasattr(model.native,'motion'):assert not any(m.training for m in model.native.motion.modules())
    groups=epoch_groups(len(records),epoch,world=world);start=time.monotonic()
    for number,group in enumerate(groups):
        opt.zero_grad(set_to_none=True)
        for index in group['ranks'][rank]:
            row=records[index if index is not None else 0]
            out=model(reader.decode(row,epoch));loss=objective(out,torch.tensor([int(row['maneuver'])],device='cuda'),torch.tensor([int(row['gaze_eX'])],device='cuda'),weight)
            assert torch.isfinite(loss);(loss*(0 if index is None else world/group['real'])).backward()
            if index is not None:names.append(row['file_name']);total[0]+=loss.detach().double();total[1]+=1
        # CPU-offloaded shard gradients need a GPU scalar for the NCCL norm reduction.
        squared=0.0
        gradients=[]
        for p in model.parameters():
            if p.grad is None:continue
            g=p.grad.to_local() if isinstance(p.grad,DTensor) else p.grad
            assert not isinstance(p.grad,DTensor) or all(type(x).__name__=='Shard' for x in p.grad.placements)
            gradients.append(g);squared+=float(torch.linalg.vector_norm(g.float()).square())
        norm2=torch.tensor(squared,device='cuda',dtype=torch.float64);dist.all_reduce(norm2)
        norm=float(norm2.sqrt());assert math.isfinite(norm)
        factor=min(1.0,5/(norm+1e-6))
        for g in gradients:g.mul_(factor)
        opt.step();sched.step()
        if rank==0 and (number==0 or (number+1)%10==0 or number+1==len(groups)):
            print(json.dumps(dict(epoch=epoch,update=number+1,updates=len(groups),real=group['real'],seconds=time.monotonic()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30,diagnostic_only=diagnostic)),flush=True)
    found=[n for part in gather(names) for n in part];assert len(found)==len(set(found))==len(records) and set(found)=={r['file_name'] for r in records}
    dist.all_reduce(total);assert int(total[1])==len(records)
    return dict(real_members=len(found),updates=len(groups),loss=float(total[0]/total[1]),seconds=time.monotonic()-start)

def run(args):
    root=args.root;out=root/'run';spec=json.loads((root/'SPEC.json').read_text());spec_sha=digest(root/'SPEC.json')
    for p,h in spec['bindings'].items():assert digest(read_path(p))==h,p
    for p,h in spec['source_sha256'].items():assert digest(read_path(root/'source_snapshot'/p))==h,p
    parent=spec['parent_spec'];report,records,_,timing=load_inputs(Path(parent['project']))
    assert report['retained_members_sha256']==parent['members_sha256']
    if spec['variant']=='plain':
        selected=set(parent['selected_test_names']);train=[r for r in records if r['split']=='train' or r['file_name'] in selected]
        from adapter_model import objective
        reader=base.Reader(parent,timing)
    else:
        selected=set();train=[r for r in records if r['split']=='train']
        from motion_head import objective
        reader=base.Reader(parent['parent_spec']['upstream_spec'],timing)
    test=[r for r in records if r['split']=='test'];assert len(train)==spec['train_count'] and len(test)==148 and not any(r['split']=='val' for r in train)
    diagnostic=args.phase.startswith('smoke')
    smoke_train=([r for r in train if r['split']=='train'][:16]+[r for r in train if r['file_name'] in selected][:2]) if selected else train[:18]
    monitor=([r for r in records if r['split']=='val'][:5]) if diagnostic else test
    if args.phase=='formal':assert (out/'SMOKE_COMPLETE.json').exists()
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    model,opt,info=construct(spec,int(os.environ['LOCAL_RANK']))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda n:warm_cosine(n,100*math.ceil(len(train)/16)))
    frozen_before=local_hash(model.native.motion.state_dict()) if spec['variant']=='motion' else None
    if args.phase in ('smoke_replay','final_replay'):
        lock=None if diagnostic else json.loads((out/'STOP_LOCK.json').read_text())
        directory=out/'smoke_state' if diagnostic else out/lock['checkpoint']
        epoch=restore(model,opt,sched,directory,spec_sha);rows=evaluate(model,reader,monitor)
        with np.load(out/('smoke_predictions.npz' if diagnostic else f'monitor148_epoch_{epoch:03d}.npz'),allow_pickle=False) as prev:
            assert [r['name'] for r in rows]==prev['names'].tolist() and np.array_equal([r['label'] for r in rows],prev['labels'])
            errors={k:float(np.abs(np.stack([r[src] for r in rows])-prev[k]).max()) for k,src in [('probabilities','probability'),('expected','expected'),('observed','observed')]}
            assert max(errors.values())<=1e-6
        if frozen_before:assert local_hash(model.native.motion.state_dict())==frozen_before
        if dist.get_rank()==0:write_new(out/('SMOKE_COMPLETE.json' if diagnostic else 'EVALUATION_COMPLETE.json'),dict(epoch=epoch,count=len(rows),cold_replay_errors=errors,full_model_optimizer_restored=True,independent_test=False))
        return
    # Hash small local slices across early/middle/late vision and language modules.
    audit={}
    for n,p in model.named_parameters():
        if any(s in n for s in ('.blocks.0.','.blocks.13.','.blocks.26.','.layers.0.','.layers.31.','.layers.63.','embed_tokens','head.')) and p.requires_grad:
            v=p.to_local() if isinstance(p,DTensor) else p
            if v.numel():audit[n]=v.detach().flatten()[:4096].cpu().clone()
    if dist.get_rank()==0:write_new(out/(args.phase+'_INITIALIZATION.json'),{**info,'train_count':len(train),'monitor_count':148,'threshold_correct':spec['threshold_correct'],'fresh_original_base':True,'diagnostic_weights_loaded':False,'world_size':dist.get_world_size()})
    counts=np.bincount([int(r['maneuver']) for r in train],minlength=7);w=1/np.sqrt(counts);w/=(w*counts).sum()/counts.sum();w=torch.tensor(w,device='cuda',dtype=torch.float32)
    torch.manual_seed(42+dist.get_rank());np.random.seed(42+dist.get_rank());random.seed(42+dist.get_rank())
    for epoch in range(1,2 if diagnostic else 101):
        started=time.monotonic();training=train_epoch(model,reader,smoke_train if diagnostic else train,epoch,w,opt,sched,objective,diagnostic)
        rows=evaluate(model,reader,monitor)
        if frozen_before:assert local_hash(model.native.motion.state_dict())==frozen_before
        if diagnostic:
            now=dict(model.named_parameters());changed=[]
            for n,before in audit.items():
                v=now[n].to_local() if isinstance(now[n],DTensor) else now[n]
                if not torch.equal(before,v.detach().flatten()[:4096].cpu()):changed.append(n)
            allchanged=[n for part in gather(changed) for n in part]
            assert any('.blocks.0.' in n for n in allchanged) and any('.blocks.26.' in n for n in allchanged)
            assert any('.layers.0.' in n for n in allchanged) and any('.layers.63.' in n for n in allchanged)
            assert any('head.' in n for n in allchanged)
            predictions(out/'smoke_predictions.npz',rows);save(model,opt,sched,out/'smoke_state',epoch,True,spec_sha)
            if dist.get_rank()==0:write_new(out/'SMOKE_TRAIN_SAVE_COMPLETE.json',dict(train=len(smoke_train),val=5,test=0,changed_parameter_samples=sorted(set(allchanged)),full_parameter_training=True,training=training))
            return
        m=base.metrics(rows);assert m['count']==148
        stop=m['correct']>=spec['threshold_correct'];final=stop or epoch==100
        ckpt=f'epoch_{epoch:03d}';predictions(out/f'monitor148_epoch_{epoch:03d}.npz',rows)
        if final or epoch%5==0:save(model,opt,sched,out/ckpt,epoch,final,spec_sha)
        if dist.get_rank()==0:
            rec=dict(epoch=epoch,metrics=m,training=training,epoch_seconds=time.monotonic()-started,threshold_met=stop,checkpoint=ckpt if final or epoch%5==0 else None,predictions_sha256=digest(out/f'monitor148_epoch_{epoch:03d}.npz'),independent_test=False)
            if selected:rec.update(trained74_correct=sum(int(np.argmax(r['probability'])==r['label']) for r in rows if r['name'] in selected))
            write_new(out/f'epoch_{epoch:03d}_summary.json',rec)
            with (out/'history.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
            print(json.dumps(rec),flush=True)
            if final:write_new(out/'STOP_LOCK.json',dict(epoch=epoch,checkpoint=ckpt,threshold_met=stop,metrics=m,independent_test=False))
        dist.barrier()
        if final:return

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--phase',choices=['smoke_train','smoke_replay','formal','final_replay'],required=True);args=p.parse_args()
    local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
    assert torch.cuda.device_count()==8 and torch.cuda.get_device_capability()==(12,0)
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.92,local)
    dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=45))
    try:run(args)
    except BaseException:
        write_new(args.root/'run'/f'FAILURE_{args.phase}_rank{local}.json',dict(traceback=traceback.format_exc(),automatic_retry=False));raise
    finally:dist.destroy_process_group()
