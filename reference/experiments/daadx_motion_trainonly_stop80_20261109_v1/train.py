"""Train994 only; full148 monitor-driven stopping is not independent testing."""
import argparse,datetime,json,math,os,random,time,traceback
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from common import digest,load_inputs,read_path,write_new
from legacy_motion import HostPayloadModel,evaluate,predictions,train_epoch,optimizer_for
from reader import Reader
from state import agree,tree_sha,parameters_sha
from checkpoint_io import save,restore

def metrics(rows):
    y=np.array([r['label'] for r in rows]);p=np.stack([r['probability'] for r in rows]);a=p.argmax(1)
    cm=np.zeros((7,7),int);np.add.at(cm,(y,a),1);den=cm.sum(0)+cm.sum(1)
    f1=np.divide(2*cm.diagonal(),den,out=np.zeros(7),where=den>0)
    return dict(count=len(y),correct=int((y==a).sum()),accuracy=float((y==a).mean()),macro_f1=float(f1.mean()),weighted_f1=float((f1*cm.sum(1)).sum()/len(y)),nll=float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean()),confusion_matrix=cm.tolist())

def run(args):
    root=args.root;out=root/'run';spec=json.loads((root/'SPEC.json').read_text());spec_sha=digest(root/'SPEC.json')
    for p,h in spec['binding_sha256'].items():assert digest(read_path(p))==h,p
    for p,h in spec['source_sha256'].items():assert digest(read_path(root/'source_snapshot'/p))==h,p
    report,records,_,timing=load_inputs(Path(spec['project']));assert report['retained_members_sha256']==spec['members_sha256']
    tr=[r for r in records if r['split']=='train'];val=[r for r in records if r['split']=='val'];test=[r for r in records if r['split']=='test']
    assert [len(tr),len(val),len(test)]==[994,285,148]
    assert not {r['file_name'] for r in tr}&{r['file_name'] for r in val+test}
    diagnostic=args.phase in ('smoke_train','cold_replay')
    monitor=val[:5] if diagnostic else test
    train=tr[:18] if diagnostic else tr
    if args.phase=='formal':assert (out/'DDP_SMOKE_COMPLETE.json').exists()
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    model=HostPayloadModel(spec,'motion_cross',torch.device('cuda',int(os.environ['LOCAL_RANK'])))
    raw=model.native;motion_sha=agree(tree_sha(raw.motion.state_dict()),'frozen I3D');norm_sha=agree(tree_sha(raw.norm.state_dict()),'norm')
    initial={n:p.detach().cpu().clone() for n,p in raw.backbone.named_parameters() if p.requires_grad}
    assert all(not v.count_nonzero() for n,v in initial.items() if 'lora_B' in n)
    initial_head=tree_sha(raw.head.state_dict())
    opt,sched=optimizer_for(model,100*math.ceil(994/16));reader=Reader(spec['parent_spec']['upstream_spec'],timing)
    if args.phase in ('cold_replay','final_replay'):
        lock=None if diagnostic else json.loads((out/'STOP_LOCK.json').read_text())
        path=out/'smoke.pt' if diagnostic else Path(lock['checkpoint'])
        receipt=json.loads((out/'DDP_TRAIN_SAVE_COMPLETE.json').read_text()) if diagnostic else lock
        assert digest(path)==receipt['checkpoint_sha256']
        epoch=restore(model,opt,sched,path,spec_sha,diagnostic)
        rows=evaluate(model,reader,monitor)
        with np.load(out/('smoke_predictions.npz' if diagnostic else f'monitor148_epoch_{epoch:03d}.npz'),allow_pickle=False) as old:
            assert [r['name'] for r in rows]==old['names'].tolist() and np.array_equal([r['label'] for r in rows],old['labels'])
            errors={k:float(np.abs(np.stack([r[src] for r in rows])-old[k]).max()) for k,src in [('probabilities','probability'),('expected','expected'),('observed','observed')]}
            assert max(errors.values())<=1e-6
        assert tree_sha(raw.motion.state_dict())==motion_sha and tree_sha(raw.norm.state_dict())==norm_sha
        if dist.get_rank()==0:write_new(out/('DDP_SMOKE_COMPLETE.json' if diagnostic else 'EVALUATION_COMPLETE.json'),dict(epoch=epoch,count=len(rows),cold_replay_errors=errors,optimizer_scheduler_norm_rank_rng_restored=True,I3D_unchanged=True,test_training_count=0,independent_test=False,spec_sha256=spec_sha))
        return
    ddp=DDP(model,device_ids=[int(os.environ['LOCAL_RANK'])],broadcast_buffers=False,find_unused_parameters=False)
    agree(parameters_sha(model),'fresh parameters')
    if dist.get_rank()==0 and not diagnostic:write_new(out/'INITIALIZATION.json',dict(train_count=994,val_training_count=0,test_training_count=0,monitor_count=148,fresh_lora_B_zero=True,diagnostic_weights_loaded=False,common_warm_train_only=True,head_sha256=initial_head,I3D_sha256=motion_sha,normalization_sha256=norm_sha))
    counts=np.bincount([int(r['maneuver']) for r in tr],minlength=7);assert min(counts)>0
    weight=1/np.sqrt(counts);weight/=(weight*counts).sum()/counts.sum();weight=torch.tensor(weight,device='cuda',dtype=torch.float32)
    torch.manual_seed(42+dist.get_rank());np.random.seed(42+dist.get_rank());random.seed(42+dist.get_rank())
    for epoch in range(1,2 if diagnostic else 101):
        started=time.monotonic();training=train_epoch(ddp,reader,train,epoch,weight,opt,sched,diagnostic)
        rows=evaluate(model,reader,monitor)
        assert agree(tree_sha(raw.motion.state_dict()),'I3D after train')==motion_sha and tree_sha(raw.norm.state_dict())==norm_sha
        if diagnostic:
            now=dict(raw.backbone.named_parameters());changed={g:sum(not torch.equal(v,now[n].detach().cpu()) for n,v in initial.items() if frag in n) for g,frag in [('vision','.visual.'),('decoder','.language_model.')]}
            assert min(changed.values())>0 and tree_sha(raw.head.state_dict())!=initial_head
            save(model,opt,sched,out/'smoke.pt',spec_sha,epoch,True)
            if dist.get_rank()==0:
                predictions(out/'smoke_predictions.npz',rows)
                write_new(out/'DDP_TRAIN_SAVE_COMPLETE.json',dict(train=18,val=5,test=0,changed_adapters=changed,head_changed=True,training=training,checkpoint_sha256=digest(out/'smoke.pt'),I3D_unchanged=True))
            dist.barrier();return
        m=metrics(rows);assert m['count']==148
        stop=m['correct']>=119;path=out/f'epoch_{epoch:03d}.pt'
        save(model,opt,sched,path,spec_sha,epoch,False)
        if dist.get_rank()==0:
            pred=out/f'monitor148_epoch_{epoch:03d}.npz';predictions(pred,rows)
            rec=dict(epoch=epoch,training=training,metrics=m,threshold_met=stop,epoch_seconds=time.monotonic()-started,checkpoint_sha256=digest(path),predictions_sha256=digest(pred),test_training_count=0,independent_test=False)
            write_new(out/f'epoch_{epoch:03d}_summary.json',rec)
            with (out/'history.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
            print(json.dumps(rec),flush=True)
            if stop or epoch==100:write_new(out/'STOP_LOCK.json',dict(epoch=epoch,checkpoint=str(path),checkpoint_sha256=rec['checkpoint_sha256'],metrics=m,threshold_met=stop,reason='first_full148_correct_ge119' if stop else 'max100_unmet',test_training_count=0,independent_test=False))
        dist.barrier()
        if stop or epoch==100:return

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--phase',choices=['smoke_train','cold_replay','formal','final_replay'],required=True);args=p.parse_args()
    local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
    assert torch.cuda.device_count()==4 and torch.cuda.get_device_capability()==(12,0)
    torch.cuda.set_per_process_memory_fraction(.90,local);torch.set_num_threads(4);torch.set_float32_matmul_precision('highest')
    dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=30))
    try:run(args)
    except BaseException:
        write_new(args.root/'run'/f'FAILURE_{args.phase}_rank{local}.json',dict(traceback=traceback.format_exc(),automatic_retry=False));raise
    finally:dist.destroy_process_group()
