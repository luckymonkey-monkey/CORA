"""Exact checkpoint lineage and process-isolated distributed restore helpers."""

import hashlib
import random

import numpy as np
import torch
import torch.distributed as dist
from peft import get_peft_model_state_dict, set_peft_model_state_dict


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_tree(item) for item in value)
    return value


def tree_sha(value):
    result = hashlib.sha256()
    def add(item):
        result.update(type(item).__name__.encode())
        if torch.is_tensor(item):
            tensor = item.detach().cpu().contiguous()
            result.update(str((tensor.dtype, tuple(tensor.shape))).encode())
            result.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, np.ndarray):
            result.update(str((item.dtype, item.shape)).encode())
            result.update(item.tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=repr):
                add(key)
                add(item[key])
        elif isinstance(item, (tuple, list)):
            for child in item:
                add(child)
        else:
            result.update(repr(item).encode())
    add(value)
    return result.hexdigest()


def parameters_sha(model):
    return tree_sha({name: p for name, p in model.named_parameters() if p.requires_grad})


def agree(value, title):
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    if any(item != values[0] for item in values):
        raise RuntimeError(title + ' differs across ranks')
    return values[0]


def rng_state():
    return {'rank': dist.get_rank(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state(), 'numpy': np.random.get_state(),
            'python': random.getstate()}


def save(model, optimizer, scheduler, path, spec_sha, mode, epoch, validation, diagnostic):
    raw = model.native
    local = rng_state()
    rng = [None] * dist.get_world_size()
    dist.all_gather_object(rng, local)
    signature = agree(parameters_sha(model), 'Trainable state at save')
    optimizer_sha = agree(tree_sha(optimizer.state_dict()), 'Optimizer at save')
    scheduler_sha = agree(tree_sha(scheduler.state_dict()), 'Scheduler at save')
    norm_sha = agree(tree_sha(raw.norm.state_dict()), 'Normalization at save')
    motion_sha = agree(tree_sha(raw.motion.state_dict()), 'Frozen I3D at save')
    if dist.get_rank() == 0:
        state = {'adapter': cpu_tree(get_peft_model_state_dict(raw.backbone)),
                 'head': cpu_tree(raw.head.state_dict()), 'normalization': cpu_tree(raw.norm.state_dict()),
                 'optimizer': cpu_tree(optimizer.state_dict()), 'scheduler': scheduler.state_dict(),
                 'rng_per_rank': rng, 'epoch': epoch, 'validation': validation,
                 'spec_sha256': spec_sha, 'mode': mode, 'test_evaluated': False,
                 'diagnostic_only': diagnostic, 'parameter_sha256': signature,
                 'optimizer_sha256': optimizer_sha, 'scheduler_sha256': scheduler_sha,
                 'normalization_sha256': norm_sha, 'frozen_motion_state_sha256': motion_sha}
        with path.open('xb') as handle:
            torch.save(state, handle)
    dist.barrier()
    return {'parameter_sha256': signature, 'optimizer_sha256': optimizer_sha,
            'scheduler_sha256': scheduler_sha, 'normalization_sha256': norm_sha,
            'frozen_motion_state_sha256': motion_sha}


def restore(model, optimizer, scheduler, path, spec_sha, mode):
    state = torch.load(path, map_location='cpu', weights_only=False)
    if (state['spec_sha256'] != spec_sha or state['mode'] != mode
            or state['test_evaluated'] or not state['diagnostic_only']):
        raise RuntimeError('Only this version/mode diagnostic checkpoint may be replayed')
    raw = model.native
    if tree_sha(raw.motion.state_dict()) != state['frozen_motion_state_sha256']:
        raise RuntimeError('Frozen I3D lineage differs on cold start')
    result = set_peft_model_state_dict(raw.backbone, state['adapter'])
    if result.unexpected_keys:
        raise RuntimeError('Unexpected LoRA restore keys')
    raw.head.load_state_dict(state['head'], strict=True)
    raw.norm.load_state_dict(state['normalization'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    checks = {'parameter': parameters_sha(model), 'optimizer': tree_sha(optimizer.state_dict()),
              'scheduler': tree_sha(scheduler.state_dict()),
              'normalization': tree_sha(raw.norm.state_dict())}
    for key, value in checks.items():
        if agree(value, 'Cold restored ' + key) != state[key + '_sha256']:
            raise RuntimeError('Cold restored ' + key + ' changed')
    local = state['rng_per_rank'][dist.get_rank()]
    if local['rank'] != dist.get_rank():
        raise RuntimeError('RNG rank mismatch')
    torch.set_rng_state(local['torch'])
    torch.cuda.set_rng_state(local['cuda'])
    np.random.set_state(local['numpy'])
    random.setstate(local['python'])
    if tree_sha(rng_state()) != tree_sha(local):
        raise RuntimeError('Rank RNG state failed to restore')
    return state
