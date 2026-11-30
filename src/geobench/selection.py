"""Select one strength from three complete, fair seed-2027 validation runs."""
import math


def select_strength(records):
    strengths = (.25, .35, .5)
    seeds = (2027,)
    expected = {(strength, seed) for strength in strengths for seed in seeds}
    values = {}
    for record in records:
        if not isinstance(record, dict) or set(record) != {'strength','seed','tail_f1','complete'}:
            raise ValueError('invalid candidate record')
        key = (record['strength'], record['seed'])
        value = record['tail_f1']
        if (type(record['seed']) is not int or type(record['strength']) not in (int, float)
                or key not in expected or key in values or record['complete'] is not True
                or isinstance(value, bool) or not isinstance(value, (int,float))
                or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError('invalid, incomplete or duplicate candidate')
        values[key] = value
    if set(values) != expected:
        raise ValueError('all three candidate runs are required')
    scores = {strength: values[strength,2027] for strength in strengths}
    winner = min(strengths, key=lambda strength: (-scores[strength], strength))
    return {'strength': winner, 'scores': scores}


def select_strength_from_locks(root, references):
    """Verify complete checkpoint lineage and fairness before selecting."""
    import json
    from pathlib import Path
    from .artifacts import _inside, sha256_file, verify_lock
    root = Path(root).resolve()
    from .tuning import resolve_tuning,verify_fairness
    if not isinstance(references, list) or len(references) != 3:
        raise ValueError('three locked runs are required')
    numeric = [];runs=[]
    for reference in references:
        if not isinstance(reference, dict) or set(reference) != {'strength','seed','path','sha256'}:
            raise ValueError('invalid tuning reference')
        strength, seed = reference['strength'], reference['seed']
        if type(strength) is not float or strength not in (.25,.35,.5) or type(seed) is not int or seed != 2027:
            raise ValueError('invalid tuning identity')
        try:
            path=_inside(root,reference['path'])
            if path!=root/f'tuning/E2/strength_{strength}/seed_2027/checkpoint_lock.json':
                raise ValueError('noncanonical tuning checkpoint path')
            if sha256_file(path) != reference['sha256']:
                raise ValueError('tuning lock hash mismatch')
            lock=verify_lock(path,boundary=root)
            if lock['identity'] != f'tuning:E2:{strength}:{seed}':
                raise ValueError('tuning identity mismatch')
            required={'history.json','validation_at_best.json','best_checkpoint.pt','last_checkpoint.pt',
                      'run_descriptor.json','config.yaml','run_metadata.json','history.csv','lr_steps.csv','training_metrics.json'}
            if not required <= set(lock['files']) or any('test' in name.lower() for name in lock['files']):
                raise ValueError('incomplete tuning artifacts')
            run=resolve_tuning(root,strength,seed);runs.append(run)
            descriptor={'run_id':f'tuning/E2/{strength}/{seed}','condition':'E1E2',**run}
            if json.loads((path.parent/'run_descriptor.json').read_text())!=descriptor:
                raise ValueError('tuning checkpoint descriptor lineage mismatch')
            deps={r['path']:r['sha256'] for r in run['dependencies'].values()}
            deps.update({'tuning/E2/lock.json':sha256_file(root/'tuning/E2/lock.json'),
                         'deployment/data_readiness/lock.json':sha256_file(root/'deployment/data_readiness/lock.json')})
            if lock['dependencies']!=deps:raise ValueError('tuning checkpoint dependency lineage mismatch')
            history=json.loads((path.parent/'history.json').read_text(encoding='utf-8'))
            selected=json.loads((path.parent/'validation_at_best.json').read_text(encoding='utf-8'))
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError('invalid tuning evidence') from exc
        if not isinstance(history,list) or len(history)!=20:
            raise ValueError('complete 20-epoch history required')
        for index, row in enumerate(history,1):
            if (not isinstance(row,dict) or row.get('epoch') != index or isinstance(row.get('macro_f1'),bool)
                    or not isinstance(row.get('macro_f1'),(int,float)) or not math.isfinite(row['macro_f1'])
                    or not 0 <= row['macro_f1'] <= 1):
                raise ValueError('invalid validation history')
        best=max(history,key=lambda row: (row['macro_f1'], -row['epoch']))
        if (not isinstance(selected,dict) or selected.get('epoch') != best['epoch']
                or selected.get('macro_f1') != best['macro_f1']
                or selected.get('checkpoint_sha256') != lock['files']['best_checkpoint.pt']):
            raise ValueError('selected checkpoint is not overall-validation best')
        if 'tail_f1' not in best or selected.get('tail_f1') != best['tail_f1']:
            raise ValueError('selected tail score does not match best-epoch history')
        _verify_checkpoint(root,path,lock,descriptor,history,selected)
        numeric.append({'strength':strength,'seed':seed,'tail_f1':selected.get('tail_f1'),'complete':True})
    verify_fairness(root,runs)
    return select_strength(numeric)


def _state_equal(a,b):
    import torch
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if type(a)!=type(b):return False
    if isinstance(a,dict):return a.keys()==b.keys() and all(_state_equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(_state_equal(x,y) for x,y in zip(a,b))
    return a==b


def _verify_rng(rng):
    import random,numpy as np,torch
    try:
        random.Random().setstate(rng['python'])
        value=rng['numpy']
        np.random.RandomState().set_state((value[0],np.asarray(value[1],dtype=np.uint32),value[2],value[3],value[4]))
        for key in ('torch','loader'):torch.Generator().set_state(rng[key])
        cuda=rng['cuda']
        if cuda is not None and (not isinstance(cuda,list) or len(cuda)!=1 or any(
                not isinstance(state,torch.Tensor) or state.dtype!=torch.uint8 or state.ndim!=1 or state.numel()==0 for state in cuda)):
            raise ValueError('invalid CUDA RNG')
    except (KeyError,TypeError,ValueError,RuntimeError,IndexError) as exc:
        raise ValueError('incomplete tuning RNG state') from exc


def _verify_optimizer(optimizer,parameters,*,step,settings,rate):
    import torch
    groups=optimizer.get('param_groups',[])
    expected={k:(tuple(v) if k=='betas' else v) for k,v in settings.items() if k not in ('name','single_parameter_group')}
    if (len(groups)!=1 or len(groups[0].get('params',[]))!=len(parameters)
            or any(groups[0].get(k)!=v for k,v in expected.items()) or groups[0].get('lr')!=rate
            or len(set(groups[0]['params']))!=len(parameters) or set(optimizer.get('state',{}))!=set(groups[0]['params'])):
        raise ValueError('incomplete tuning optimizer state')
    for key,parameter in zip(groups[0]['params'],parameters):
        state=optimizer['state'][key]
        if (not {'step','exp_avg','exp_avg_sq'}<=state.keys() or not isinstance(state['step'],torch.Tensor)
                or state['step'].numel()!=1 or state['step'].item()!=step
                or any(not isinstance(state[k],torch.Tensor) or state[k].shape!=parameter.shape or state[k].dtype!=torch.float32
                       or not torch.isfinite(state[k]).all() for k in ('exp_avg','exp_avg_sq'))):
            raise ValueError('incomplete tuning optimizer state')


def _verify_traversal(anchors,history,last_rng,best_rng,best_epoch):
    import hashlib,json,torch
    from torch.utils.data import RandomSampler
    generator=torch.Generator().manual_seed(2027)
    for epoch,row in enumerate(history,1):
        # Each nonpersistent DataLoader iterator consumes its worker base seed first.
        torch.empty((),dtype=torch.int64).random_(generator=generator)
        indices=list(RandomSampler(anchors,generator=generator))
        ids=[anchors[index]['image_id'] for index in indices]
        digest=hashlib.sha256(json.dumps(ids,separators=(',', ':')).encode()).hexdigest()
        if row.get('anchor_permutation_sha256')!=digest:raise ValueError('tuning seeded anchor traversal mismatch')
        if epoch==best_epoch and not torch.equal(generator.get_state(),best_rng):
            raise ValueError('tuning best traversal RNG mismatch')
    if not torch.equal(generator.get_state(),last_rng):raise ValueError('tuning last traversal RNG mismatch')


def _verify_checkpoint(root,path,lock,descriptor,history,selected):
    import csv,json,torch
    from .config import validate_configuration
    from .training import learning_rate,steps_per_epoch
    from .artifacts import sha256_file,verify_lock
    refs=descriptor['dependencies']; parent=path.parent
    config=json.loads((parent/'config.yaml').read_text());configuration=validate_configuration(config.get('configuration'))
    data_path=root/refs['data']['path'];data=verify_lock(data_path,boundary=root)
    runtime_path=root/refs['runtime']['path'];runtime=verify_lock(runtime_path,boundary=root)
    recorded=json.loads((runtime_path.parent/'runtime.json').read_text())
    if (config.get('run')!=descriptor or config.get('runtime')!=recorded
            or configuration!=json.loads((data_path.parent/'configuration.json').read_text())
            or any(validate_configuration(recorded.get('configuration'))['sha256'][role]!=configuration['sha256'][role]
                   for role in ('benchmark','methods'))):
        raise ValueError('tuning research/runtime configuration mismatch')
    model_path=root/'models/efficientnet/lock.json';model=verify_lock(model_path,boundary=root)
    weight_path=root/recorded['weights']
    if (model['identity']!='classifier-weights' or runtime['dependencies'].get('models/efficientnet/lock.json')!=sha256_file(model_path)
            or model['files'].get(weight_path.relative_to(model_path.parent).as_posix())!=recorded['weights_sha256']):
        raise ValueError('tuning model lineage mismatch')
    if data['dependencies'].get('deployment/data_readiness/lock.json')!=lock['dependencies']['deployment/data_readiness/lock.json']:
        raise ValueError('tuning data readiness lineage mismatch')
    with (root/refs['pool']['path']).with_name('manifest.csv').open(newline='',encoding='utf-8') as stream:anchors=list(csv.DictReader(stream))
    steps=steps_per_epoch(len(anchors));last=torch.load(parent/'last_checkpoint.pt',map_location='cpu',weights_only=True)
    best=torch.load(parent/'best_checkpoint.pt',map_location='cpu',weights_only=True)
    from .classifier import build_classifier
    with torch.random.fork_rng(devices=[]):
        model=build_classifier(weight_path,recorded['weights_sha256'],seed=2027)
    parameters=list(model.parameters())
    initial=torch.load((root/refs['initialization']['path']).with_name('initial_state.pt'),map_location='cpu',weights_only=True)
    required={'schema_version','identity','completed_epoch','global_step','steps_per_epoch','history','lr_history',
              'model','optimizer','rng','mixup_seed','mixup_history','best_score','best_epoch','best_metrics'}
    for checkpoint in (last,best):
        if not isinstance(checkpoint,dict) or not required<=checkpoint.keys() or checkpoint['schema_version']!=3:
            raise ValueError('incomplete tuning checkpoint schema')
        if (checkpoint['identity']!=lock['identity'] or checkpoint['steps_per_epoch']!=steps
                or checkpoint['global_step']!=checkpoint['completed_epoch']*steps or checkpoint['mixup_seed'] is not None
                or checkpoint['mixup_history'] or not isinstance(checkpoint['rng'],dict)
                or not {'python','numpy','torch','cuda','loader'}<=checkpoint['rng'].keys()
                or not isinstance(checkpoint['optimizer'],dict) or not {'state','param_groups'}<=checkpoint['optimizer'].keys()):
            raise ValueError('tuning checkpoint identity/progress/RNG mismatch')
        classifier=configuration['values']['benchmark']['classifier']
        _verify_optimizer(checkpoint['optimizer'],parameters,step=checkpoint['global_step'],
            settings={**classifier['optimizer'],'weight_decay':classifier['weight_decay']},rate=learning_rate(checkpoint['global_step']-1,steps))
        _verify_rng(checkpoint['rng'])
        if (initial.keys()!=checkpoint['model'].keys() or any(initial[k].shape!=checkpoint['model'][k].shape
                or initial[k].dtype!=checkpoint['model'][k].dtype or not torch.isfinite(checkpoint['model'][k]).all() for k in initial)):
            raise ValueError('tuning model/initialization lineage mismatch')
    if (last['completed_epoch']!=20 or last['history']!=history or last['best_epoch']!=selected['epoch']
            or last['best_score']!=selected['macro_f1'] or best['completed_epoch']!=selected['epoch']
            or best['history']!=history[:selected['epoch']] or not _state_equal(last.get('best_snapshot'),best)
            or not _state_equal(last.get('best_state'),best['model'])):
        raise ValueError('tuning best/last checkpoint lineage mismatch')
    for checkpoint in (last,best):
        rates=checkpoint['lr_history']
        expected=[{'step':i,'epoch':i//steps+1,'step_in_epoch':i%steps,'lr':learning_rate(i,steps)} for i in range(checkpoint['global_step'])]
        if rates!=expected:raise ValueError('tuning scheduler lineage mismatch')
    if any(row.get('samples')!=len(anchors) or row.get('optimizer_steps')!=steps or len(row.get('anchor_permutation_sha256',''))!=64 for row in history):
        raise ValueError('tuning anchor traversal mismatch')
    _verify_traversal(anchors,history,last['rng']['loader'],best['rng']['loader'],selected['epoch'])
    metrics=json.loads((parent/'training_metrics.json').read_text())
    if (metrics!={'validation':last['best_metrics'],'test':None} or best['best_metrics']!=last['best_metrics']
            or metrics['validation']['macro_f1']!=selected['macro_f1']
            or metrics['validation']['groups']['extreme-tail']['macro_f1']!=selected['tail_f1']):
        raise ValueError('tuning validation checkpoint metrics mismatch')
    metadata=json.loads((parent/'run_metadata.json').read_text())
    if any(metadata.get(k)!=v for k,v in {'run_id':descriptor['run_id'],'identity':lock['identity'],'condition':'E1E2',
            'seed':2027,'status':'training_completed','dependencies':lock['dependencies'],'best_epoch':selected['epoch'],'best_score':selected['macro_f1']}.items()):
        raise ValueError('tuning run metadata lineage mismatch')
    for name,rows in (('history.csv',history),('lr_steps.csv',last['lr_history'])):
        with (parent/name).open(newline='',encoding='utf-8') as stream:exported=list(csv.DictReader(stream))
        expected=[{key:'' if value is None else str(value) for key,value in row.items()} for row in rows]
        if exported!=expected:raise ValueError('tuning exported history mismatch')


def verify_selected_strength(root):
    """Downstream workloads must reject old or inconsistent selection protocols."""
    import json
    from pathlib import Path
    from .artifacts import verify_lock
    root=Path(root).resolve();path=root/'tuning/E2/selection/selection_lock.json'
    lock=verify_lock(path,boundary=root)
    if lock['identity']!='selected-strength' or 'selected_strength.json' not in lock['files']:
        raise ValueError('selected strength protocol required')
    record=json.loads(path.with_name('selected_strength.json').read_text())
    if (not isinstance(record,dict) or set(record)!={'protocol_version','selected_strength','tuning_seed','scores','runs'}
            or record['protocol_version']!=2 or record['tuning_seed']!=2027):
        raise ValueError('unsupported selected strength protocol')
    result=select_strength_from_locks(root,record['runs'])
    if (record['selected_strength']!=result['strength'] or record['scores']!={str(k):v for k,v in result['scores'].items()}
            or lock['dependencies']!={entry['path']:entry['sha256'] for entry in record['runs']}):
        raise ValueError('selected strength protocol evidence mismatch')
    return record


def publish_strength_selection(root, references, *, owner_token):
    import hashlib
    import json
    from pathlib import Path
    from .artifacts import _inside,active_writer, claim_writer, staging_path, complete_temporary, publish_lock
    if not isinstance(owner_token,str) or not owner_token:
        raise ValueError('owner token required')
    root = Path(root).resolve()
    with active_writer(root):
        result = select_strength_from_locks(root, references)
        dependencies = {entry['path']:entry['sha256'] for entry in references}
        if len(dependencies) != 3:
            raise ValueError('three distinct run locks required')
        target = _inside(root,'tuning/E2/selection')
        token_value = hashlib.sha256(('selection\0'+owner_token).encode()).hexdigest()
        token = claim_writer(target,'selected-strength',token=token_value,resume=(target/'.writer').exists())
        try:
            stage = staging_path(target,token)
            record = {'protocol_version':2,'selected_strength':result['strength'],
                      'tuning_seed':2027,'scores':{str(k):v for k,v in result['scores'].items()},
                      'runs':sorted(references,key=lambda item:(item['strength'],item['seed']))}
            complete_temporary(stage/'selected_strength.json',(json.dumps(record,sort_keys=True,separators=(',', ':'),allow_nan=False)+'\n').encode())
            return publish_lock(target,{'identity':'selected-strength','files':['selected_strength.json'],
                                       'dependencies':dependencies,'artifact_root':root,'claim':token,'lock_name':'selection_lock.json'})
        finally:
            token.close()
