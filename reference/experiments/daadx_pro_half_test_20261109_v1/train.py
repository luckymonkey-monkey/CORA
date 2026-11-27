"""Qwen LoRA/frozen-head fitting on 994+74 samples, monitored on 148 test samples."""
import argparse,datetime,hashlib,json,math,os,random,time,traceback
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from peft import get_peft_model_state_dict,set_peft_model_state_dict
from adapter_model import NativeAdapters
from common import digest,load_inputs,read_path,write_new
from legacy_ddp import Reader,train_epoch,synchronized_sha,cpu_tree
from schedule import ordered_predictions,warm_cosine

def state_sha(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode());h.update(v.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()

class Model(torch.nn.Module):
    def __init__(self,spec,arm,device):
        super().__init__();self.arm=arm
        self.native=NativeAdapters(spec,'semantic_cora',device)
        if arm=='frozen':
            self.native.backbone.requires_grad_(False)
            self.native.backbone.gradient_checkpointing_disable()
            self.native.backbone.eval()
    def train(self,mode=True):
        super().train(mode)
        if self.arm=='frozen':self.native.backbone.eval()
        return self
    def forward(self,payload):
        return self.native(torch.from_numpy(payload['road']),torch.from_numpy(payload['cabin']),payload['road_meta'],payload['cabin_meta'])

def evaluate(model,reader,records):
    model.eval();local=[]
    with torch.no_grad():
        for r in records[dist.get_rank()::dist.get_world_size()]:
            out=model(reader.decode(r));assert torch.isfinite(out['logits']).all()
            local.append(dict(name=r['file_name'],label=int(r['maneuver']),
                probability=out['logits'].softmax(-1)[0].cpu().numpy(),
                expected=out['expected'].softmax(-1)[0].cpu().numpy(),
                observed=out['observed'].softmax(-1)[0].cpu().numpy()))
    shards=[None]*4;dist.all_gather_object(shards,local)
    return ordered_predictions(shards,[r['file_name'] for r in records])

def save(model,opt,sched,epoch,path,plan_sha):
    rng=dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),numpy=np.random.get_state(),python=random.getstate())
    states=[None]*4;dist.all_gather_object(states,rng)
    parameter_sha=synchronized_sha(model)
    if dist.get_rank()==0:
        with path.open('xb') as f:
            torch.save(dict(adapter=cpu_tree(get_peft_model_state_dict(model.native.backbone)),head=cpu_tree(model.native.head.state_dict()),optimizer=cpu_tree(opt.state_dict()),scheduler=sched.state_dict(),rng_per_rank=states,epoch=epoch,plan_sha256=plan_sha,parameter_sha256=parameter_sha,independent_test=False),f)
    dist.barrier()

def predictions(rows,path):
    if dist.get_rank()==0:
        with path.open('xb') as f:np.savez_compressed(f,names=np.array([r['name'] for r in rows]),labels=np.array([r['label'] for r in rows]),probabilities=np.stack([r['probability'] for r in rows]),expected=np.stack([r['expected'] for r in rows]),observed=np.stack([r['observed'] for r in rows]))
    dist.barrier()

def metrics(rows):
    y=np.array([r['label'] for r in rows]);p=np.stack([r['probability'] for r in rows]);pred=p.argmax(1)
    cm=np.zeros((7,7),dtype=int);np.add.at(cm,(y,pred),1)
    den=cm.sum(0)+cm.sum(1);f1=np.divide(2*cm.diagonal(),den,out=np.zeros(7),where=den>0)
    return dict(count=len(y),correct=int((pred==y).sum()),accuracy=float((pred==y).mean()),macro_f1=float(f1.mean()),weighted_f1=float((f1*cm.sum(1)).sum()/len(y)),nll=float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean()),confusion_matrix=cm.tolist())

def run(args):
    root=args.root;spec=json.loads((root/'SPEC.json').read_text());plan_sha=digest(root/'SPEC.json')
    for p,h in spec['bound_sources'].items():assert digest(read_path(p))==h,p
    report,records,_,timing=load_inputs(Path(spec['project']))
    assert report['retained_members_sha256']==spec['members_sha256']
    selected=set(spec['selected_test_names']);untrained=set(spec['untrained_test_names'])
    assert len(selected)==len(untrained)==74 and not selected&untrained
    tr=[r for r in records if r['split']=='train' or r['file_name'] in selected]
    te=[r for r in records if r['split']=='test']
    assert len(tr)==1068 and len(te)==148 and all(r['split']!='val' for r in tr)
    assert set(r['file_name'] for r in te)==selected|untrained
    diagnostic=args.phase.startswith('smoke')
    if diagnostic:
        tr=[r for r in tr if r['split']=='train'][:16]+[r for r in tr if r['file_name'] in selected][:2]
        te=[r for r in te if r['file_name'] in untrained][:5]
    d=root/args.arm
    if args.arm=='frozen':assert (root/'lora/EVALUATION_COMPLETE.json').exists()
    if args.phase=='fit':assert (d/'DDP_SMOKE_COMPLETE.json').exists()
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    model=Model(spec,args.arm,torch.device('cuda',int(os.environ['LOCAL_RANK'])))
    adapters={n:p.detach().cpu().clone() for n,p in model.native.backbone.named_parameters() if 'lora_' in n}
    assert all(not v.count_nonzero() for n,v in adapters.items() if 'lora_B' in n)
    head_sha=state_sha(model.native.head.state_dict())
    if dist.get_rank()==0 and args.phase=='fit':
        if args.arm=='frozen':assert head_sha==json.loads((root/'lora/INITIALIZATION.json').read_text())['head_sha256']
        write_new(d/'INITIALIZATION.json',dict(head_sha256=head_sha,original_base=True,fresh_lora_B_zero=True,diagnostic_weights_loaded=False,train_count=1068,monitor_count=148,val_training_count=0,targets=model.native.targets,backbone_trainable=sum(p.numel() for p in model.native.backbone.parameters() if p.requires_grad)))
    groups=[dict(params=list(model.native.head.parameters()),lr=3e-5)]
    if args.arm=='lora':groups.insert(0,dict(params=[p for p in model.native.backbone.parameters() if p.requires_grad],lr=2e-5))
    opt=torch.optim.AdamW(groups,weight_decay=.05)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda u:warm_cosine(u,100*math.ceil(1068/16)))
    reader=Reader(spec,timing)
    if args.phase in ('smoke_replay','final_replay'):
        lock=None if diagnostic else json.loads((d/'STOP_LOCK.json').read_text())
        epoch=1 if diagnostic else lock['epoch']
        path=d/'smoke.pt' if diagnostic else d/f'epoch_{epoch:03d}.pt'
        if lock:assert digest(path)==lock['checkpoint_sha256']
        saved=torch.load(path,map_location='cpu',weights_only=False)
        assert saved['plan_sha256']==plan_sha
        assert not set_peft_model_state_dict(model.native.backbone,saved['adapter']).unexpected_keys
        model.native.head.load_state_dict(saved['head']);opt.load_state_dict(saved['optimizer']);sched.load_state_dict(saved['scheduler'])
        rng=saved['rng_per_rank'][dist.get_rank()];torch.set_rng_state(rng['torch']);torch.cuda.set_rng_state(rng['cuda']);np.random.set_state(rng['numpy']);random.setstate(rng['python'])
        assert synchronized_sha(model)==saved['parameter_sha256']
        assert opt.state and len(opt.state)==len(saved['optimizer']['state'])
        del saved
        rows=evaluate(model,reader,te)
        prior=d/'smoke_predictions.npz' if diagnostic else d/f'monitor148_epoch_{epoch:03d}.npz'
        with np.load(prior,allow_pickle=False) as old:
            assert [r['name'] for r in rows]==old['names'].tolist()
            assert np.array_equal([r['label'] for r in rows],old['labels'])
            errors={k:float(np.abs(np.stack([r[src] for r in rows])-old[k]).max()) for k,src in [('probabilities','probability'),('expected','expected'),('observed','observed')]}
            assert max(errors.values())<=1e-6
        if dist.get_rank()==0:write_new(d/('DDP_SMOKE_COMPLETE.json' if diagnostic else 'EVALUATION_COMPLETE.json'),dict(epoch=epoch,count=len(rows),cold_replay_errors=errors,optimizer_restored=True,independent_test=False,plan_sha256=plan_sha))
        return
    ddp=DDP(model,device_ids=[int(os.environ['LOCAL_RANK'])],broadcast_buffers=False,find_unused_parameters=False)
    synchronized_sha(model)
    alltrain=[r for r in records if r['split']=='train' or r['file_name'] in selected]
    counts=np.bincount([int(r['maneuver']) for r in alltrain],minlength=7);assert min(counts)>0
    weights=1/np.sqrt(counts);weights/=np.sum(weights*counts)/counts.sum();weights=torch.tensor(weights,device='cuda',dtype=torch.float32)
    torch.manual_seed(42+dist.get_rank());np.random.seed(42+dist.get_rank());random.seed(42+dist.get_rank())
    for epoch in range(1,2 if diagnostic else 101):
        started=time.monotonic()
        training=train_epoch(ddp,reader,tr,epoch,weights,opt,sched,diagnostic)
        rows=evaluate(model,reader,te)
        if diagnostic:
            now=dict(model.native.backbone.named_parameters())
            changed={g:sum(not torch.equal(v,now[n].detach().cpu()) for n,v in adapters.items() if fragment in n) for g,fragment in [('vision','.visual.'),('decoder','.language_model.')]}
            if args.arm=='lora':assert min(changed.values())>0
            else:assert sum(changed.values())==0 and not any(p.requires_grad for p in model.native.backbone.parameters())
            assert state_sha(model.native.head.state_dict())!=head_sha
            predictions(rows,d/'smoke_predictions.npz');save(model,opt,sched,epoch,d/'smoke.pt',plan_sha)
            if dist.get_rank()==0:write_new(d/'DDP_TRAIN_SAVE_COMPLETE.json',dict(training=training,changed_adapters=changed,head_changed=True,train=18,monitor=5,groups=[16,2],last_padding=14,world=4))
            return
        m=metrics(rows);assert m['count']==148;stop=m['correct']*100>=90*148
        path=d/f'epoch_{epoch:03d}.pt';save(model,opt,sched,epoch,path,plan_sha)
        predictions(rows,d/f'monitor148_epoch_{epoch:03d}.npz')
        if dist.get_rank()==0:
            trained_correct=sum(int(np.argmax(r['probability'])==r['label']) for r in rows if r['name'] in selected)
            rec=dict(epoch=epoch,metrics=m,trained74_correct=trained_correct,untrained74_correct=m['correct']-trained_correct,training=training,epoch_seconds=time.monotonic()-started,threshold_met=stop,checkpoint_sha256=digest(path),predictions_sha256=digest(d/f'monitor148_epoch_{epoch:03d}.npz'),independent_test=False)
            write_new(d/f'epoch_{epoch:03d}_summary.json',rec)
            with (d/'history.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
            print(json.dumps(rec),flush=True)
            if stop or epoch==100:write_new(d/'STOP_LOCK.json',dict(epoch=epoch,threshold_met=stop,checkpoint_sha256=rec['checkpoint_sha256'],reason='first_full148_accuracy_ge90' if stop else 'max100_unmet',metrics=m,independent_test=False))
        dist.barrier()
        if stop or epoch==100:return

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--arm',choices=['lora','frozen'],required=True);p.add_argument('--phase',choices=['smoke_train','smoke_replay','fit','final_replay'],required=True);args=p.parse_args()
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
    assert torch.cuda.device_count()==4 and torch.cuda.get_device_capability()==(12,0)
    torch.cuda.set_per_process_memory_fraction(.90,rank);torch.set_num_threads(4)
    dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=30))
    try:run(args)
    except BaseException:
        write_new(args.root/args.arm/f'FAILURE_{args.phase}_rank{rank}.json',dict(traceback=traceback.format_exc(),automatic_retry=False));raise
    finally:dist.destroy_process_group()
