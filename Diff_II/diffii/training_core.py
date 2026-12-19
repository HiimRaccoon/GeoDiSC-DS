"""Confirmed shared classifier learning-rate schedule."""
import math


def steps_per_epoch(anchors):
    if type(anchors) is not int or anchors < 1:
        raise ValueError('anchor count must be positive')
    return (anchors + 127) // 128


def learning_rate(step, steps):
    if type(step) is not int or type(steps) is not int or steps < 1 or not 0 <= step <= 20 * steps:
        raise ValueError('invalid optimizer step')
    epoch = step / steps
    if epoch < 1:
        return 3e-4 * (0.1 + 0.9 * epoch)
    return 1e-6 + 0.5 * (3e-4 - 1e-6) * (1 + math.cos(math.pi * (epoch - 1) / 19))


def _rng_state(generator):
    import random
    import numpy as np
    import torch
    numpy_state=np.random.get_state()
    safe_numpy=(numpy_state[0],numpy_state[1].tolist(),numpy_state[2],numpy_state[3],numpy_state[4])
    return {'python':random.getstate(), 'numpy':safe_numpy, 'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            'loader':generator.get_state()}


def _restore_rng(state, generator):
    import random
    import numpy as np
    import torch
    random.setstate(state['python'])
    numpy_state=state['numpy']
    np.random.set_state((numpy_state[0],np.asarray(numpy_state[1],dtype=np.uint32),numpy_state[2],numpy_state[3],numpy_state[4]))
    torch.set_rng_state(state['torch']); generator.set_state(state['loader'])
    if state['cuda'] is not None:
        if not torch.cuda.is_available(): raise ValueError('checkpoint requires CUDA RNG state')
        torch.cuda.set_rng_state_all(state['cuda'])


def _atomic_checkpoint(path, data):
    import os
    import torch
    temp=path.with_name(path.name+'.staging')
    if temp.is_symlink():raise ValueError('checkpoint temporary path cannot be a symlink')
    descriptor=os.open(temp,os.O_WRONLY|os.O_CREAT|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(descriptor,'wb') as stream:
        if os.fstat(stream.fileno()).st_nlink!=1:raise ValueError('checkpoint temporary file cannot be linked')
        stream.truncate(0)
        torch.save(data,stream); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp,path)


def build_optimizer(model):
    import torch
    return torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4,betas=(.9,.999),eps=1e-8,
        amsgrad=False,maximize=False,foreach=False,fused=False,capturable=False,differentiable=False)


def classifier_update(model,optimizer,images,labels):
    import torch
    optimizer.zero_grad(set_to_none=True)
    logits=model(images)
    loss=torch.nn.functional.cross_entropy(logits,labels,reduction='mean',label_smoothing=0.0)
    if not torch.isfinite(loss): raise ValueError('nonfinite training loss')
    loss.backward();optimizer.step()
    return loss.detach()


def _cpu_snapshot(value):
    import copy
    import torch
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):
        result=copy.copy(value)
        for key,item in value.items():result[key]=_cpu_snapshot(item)
        return result
    if isinstance(value,list):return [_cpu_snapshot(item) for item in value]
    if isinstance(value,tuple):return tuple(_cpu_snapshot(item) for item in value)
    return value


def train_epochs(model, train_loader, validation_loader, groups, loader_generator, checkpoint_dir, *, identity, device='cpu', on_epoch=None, mixup_seed=None):
    """Require the confirmed loader contract before entering the training core."""
    from torch.utils.data import RandomSampler, SequentialSampler
    for loader in (train_loader, validation_loader):
        if (loader.batch_size != 128 or loader.drop_last or loader.num_workers != 4 or not loader.pin_memory
                or loader.persistent_workers or loader.prefetch_factor != 2):
            raise ValueError('loader differs from confirmed runtime')
    if (not isinstance(train_loader.sampler, RandomSampler) or train_loader.sampler.replacement
            or train_loader.sampler.num_samples != len(train_loader.dataset)
            or train_loader.sampler.generator is not loader_generator
            or not isinstance(validation_loader.sampler, SequentialSampler)
            or len(train_loader) != steps_per_epoch(len(train_loader.dataset))):
        raise ValueError('loader traversal differs from confirmed runtime')
    return _train_epochs(model,train_loader,validation_loader,groups,loader_generator,checkpoint_dir,
                         identity=identity,device=device,on_epoch=on_epoch,mixup_seed=mixup_seed)


def _train_epochs(model, train_loader, validation_loader, groups, loader_generator, checkpoint_dir, *, identity, device='cpu', on_epoch=None, mixup_seed=None):
    """Train the common 20 epochs and commit recoverable epoch-boundary state."""
    import copy
    from pathlib import Path
    import torch
    from .metrics import compute_metrics
    if torch.is_autocast_enabled('cuda') or torch.is_autocast_enabled('cpu'):
        raise ValueError('training requires autocast OFF')
    if not isinstance(identity,str) or not identity or not isinstance(loader_generator,torch.Generator):
        raise ValueError('run identity and dedicated loader generator are required')
    count=len(train_loader)
    if count < 1:
        raise ValueError('training loader must be nonempty')
    root=Path(checkpoint_dir); root.mkdir(parents=True,exist_ok=True)
    path=root/'last_checkpoint.pt'
    model=model.to(device=device,dtype=torch.float32)
    optimizer=build_optimizer(model)
    if mixup_seed is not None and (type(mixup_seed) is not int or mixup_seed not in (42,123,2026) or not hasattr(train_loader.dataset, 'real_pool')):
        raise ValueError('invalid Mixup seed or dataset')
    state={'schema_version':3,'identity':identity,'completed_epoch':0,'global_step':0,'steps_per_epoch':count,'best_score':None,
           'best_epoch':None,'best_state':None,'best_snapshot':None,'best_metrics':None,'history':[],'lr_history':[], 'mixup_seed':mixup_seed, 'mixup_history':[]}
    if path.exists():
        if path.is_symlink():
            raise ValueError('checkpoint path cannot be a symlink')
        saved=torch.load(path,map_location='cpu',weights_only=True)
        if saved.get('schema_version') != 3 or type(saved.get('schema_version')) is not int:
            raise ValueError('unsupported checkpoint schema')
        if not set(state).union({'model','optimizer','rng'}).issubset(saved):
            raise ValueError('incomplete checkpoint schema')
        if saved['identity'] != identity or saved['steps_per_epoch'] != count:
            raise ValueError('checkpoint identity or schedule mismatch')
        if saved.get('mixup_seed') != mixup_seed:
            raise ValueError('checkpoint Mixup identity mismatch')
        if (type(saved['completed_epoch']) is not int or not 0 <= saved['completed_epoch'] <= 20
                or saved['global_step'] != saved['completed_epoch'] * count
                or len(saved['history']) != saved['completed_epoch']
                or len(saved['lr_history']) != saved['global_step']
                or len(saved['mixup_history']) != (saved['completed_epoch'] if mixup_seed is not None else 0)):
            raise ValueError('checkpoint progress mismatch')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        state={key:saved[key] for key in state}
        _restore_rng(saved['rng'],loader_generator)
        if state['best_state'] is not None:
            _atomic_checkpoint(root/'best_checkpoint.pt', state['best_snapshot'])
    for epoch in range(state['completed_epoch']+1,21):
        model.train(); examples=0; loss_total=0.0; steps=0;anchor_ids=[]
        if mixup_seed is not None:
            from .augmentation.mixup import select_batches, mix_batch
            selected = set(select_batches(count, training_seed=mixup_seed, epoch=epoch))
            mixup_records = []
        for batch_index, batch in enumerate(train_loader):
            if isinstance(batch,dict):anchor_ids.extend(batch['image_id'])
            if mixup_seed is None:
                images, labels = (batch['images'],batch['labels']) if isinstance(batch,dict) else batch
            else:
                from .images import MEAN, STD
                eligible = [int(label) for label, kind, original, ntrain in zip(batch['labels'], batch['sample_type'], batch['n_original'], batch['n_train'])
                            if kind == 'final_synthetic' and int(original) != 1 and int(ntrain) < 20]
                context = {'selected':batch_index in selected, 'batch_index':batch_index,
                           'training_seed':mixup_seed, 'epoch':epoch,
                           'real_pool':train_loader.dataset.real_pool(eligible) if batch_index in selected else {}}
                mixed, evidence = mix_batch(batch, context)
                images, labels = mixed['images'], mixed['labels']
                images = (images - images.new_tensor(MEAN)[None,:,None,None]) / images.new_tensor(STD)[None,:,None,None]
                mixup_records.append({'batch_index':batch_index, **evidence})
            images=images.to(device=device,dtype=torch.float32); labels=labels.to(device=device,dtype=torch.long)
            if not len(labels): raise ValueError('empty batch')
            rate=learning_rate(state['global_step'],count)
            for group in optimizer.param_groups: group['lr']=rate
            loss=classifier_update(model,optimizer,images,labels)
            state['lr_history'].append({'step':state['global_step'],'epoch':epoch,'step_in_epoch':steps,'lr':rate})
            state['global_step']+=1; steps+=1; examples+=len(labels); loss_total+=float(loss.detach())*len(labels)
        if steps != count or examples == 0:
            raise ValueError('incomplete training traversal')
        if anchor_ids and (len(anchor_ids)!=len(train_loader.dataset) or len(set(anchor_ids))!=len(anchor_ids)):
            raise ValueError('missing or duplicate anchor traversal')
        rng=_rng_state(loader_generator)
        try:
            model.eval(); ys=[]; predictions=[]; val_loss=0.0; val_samples=0
            with torch.inference_mode():
                for images,labels in validation_loader:
                    logits=model(images.to(device=device,dtype=torch.float32)).cpu()
                    labels=labels.cpu()
                    val_loss+=float(torch.nn.functional.cross_entropy(logits,labels,reduction='sum'))
                    val_samples+=len(labels)
                    ys.append(labels); predictions.append(logits)
            if not ys: raise ValueError('empty validation')
            metrics=compute_metrics(torch.cat(ys),torch.cat(predictions),groups)
        finally:
            _restore_rng(rng,loader_generator)
        score=metrics['macro_f1']
        improved=state['best_score'] is None or score > state['best_score']
        if improved:
            state['best_score']=score; state['best_epoch']=epoch
            state['best_state']=copy.deepcopy(model.state_dict())
            state['best_metrics']=metrics
        tail = metrics['groups'].get('extreme-tail', {}).get('macro_f1')
        state['history'].append({'epoch':epoch,'loss':loss_total/examples,'train_loss':loss_total/examples,
                                 'validation_loss':val_loss/val_samples,'samples':examples,'optimizer_steps':steps,
                                 'lr':state['lr_history'][-1]['lr'],'macro_f1':score,'tail_f1':tail})
        if anchor_ids:
            import hashlib,json
            state['history'][-1]['anchor_permutation_sha256']=hashlib.sha256(json.dumps(anchor_ids,separators=(',', ':')).encode()).hexdigest()
        if mixup_seed is not None:
            state['mixup_history'].append({'epoch':epoch,'selected_batches':sorted(selected),'batches':mixup_records})
        state['completed_epoch']=epoch
        if improved:
            state['best_snapshot']=_cpu_snapshot({**{key:value for key,value in state.items() if key not in ('best_snapshot','best_state')},
                'epoch':state['best_epoch'],'score':state['best_score'],'model':model.state_dict(),
                'optimizer':optimizer.state_dict(),'rng':_rng_state(loader_generator)})
        checkpoint={**state,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':_rng_state(loader_generator)}
        _atomic_checkpoint(path,checkpoint)
        _atomic_checkpoint(root/'best_checkpoint.pt',state['best_snapshot'])
        if on_epoch is not None: on_epoch(epoch)
    return state


def _require_classifier_runtime(seed):
    """Enforce the confirmed deterministic single-GPU execution context."""
    import os
    import random
    import numpy as np
    import torch
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise ValueError('classifier training requires a Slurm CUDA allocation')
    if os.environ.get('PYTHONHASHSEED') != str(seed) or os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise ValueError('deterministic interpreter environment is required')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
