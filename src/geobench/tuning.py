"""Immutable three-strength search with an independent training seed."""
import hashlib
import json
from pathlib import Path

from .artifacts import _inside,active_writer, claim_writer, complete_temporary, publish_lock, sha256_file, staging_path, verify_lock

STRENGTHS = (.25, .35, .5)
SEEDS = (2027,)


def prepare_tuning(root, *, owner_token):
    if not isinstance(owner_token,str) or not owner_token:
        raise ValueError('owner token required')
    root=Path(root).resolve(strict=True)
    def reference(path, expected=None):
        lock=verify_lock(root/path,boundary=root)
        if expected is not None and lock['identity'] != expected:
            raise ValueError('tuning dependency identity mismatch')
        return {'path':path,'sha256':sha256_file(root/path),'identity':lock['identity']}
    data=reference('splits/lock.json')
    if not data['identity'].startswith('common-data:') or len(data['identity'].removeprefix('common-data:')) != 64:
        raise ValueError('invalid tuning data identity')
    fingerprint=data['identity'].removeprefix('common-data:')
    runtime=reference('runtime/lock.json','shared-runtime')
    e0=reference('pools/E0/pool_lock.json','e0:'+fingerprint)
    e1=reference('pools/E1/pool_lock.json','e1')
    spec=reference('specs/E1E2/lock.json','spec:E1E2')
    runs=[]; all_refs=[data,runtime,e0,e1,spec]
    for strength in STRENGTHS:
        pool=reference(f'pools/E1E2/candidates/strength_{strength}/pool_lock.json',f'candidate-pool:{strength}')
        lock=verify_lock(root/pool['path'],boundary=root)
        if any(lock['dependencies'].get(ref['path']) != ref['sha256'] for ref in (data,e0,e1)):
            raise ValueError('tuning pool lineage mismatch')
        all_refs.append(pool)
        for seed in SEEDS:
            initialization=reference(f'initializations/seed_{seed}/lock.json',f'initialization:{seed}')
            init_lock=verify_lock(root/initialization['path'],boundary=root)
            if init_lock['dependencies'].get(runtime['path']) != runtime['sha256']:
                raise ValueError('initialization runtime mismatch')
            all_refs.append(initialization)
            runs.append({'strength':strength,'seed':seed,'dependencies':{'data':data,'pool':pool,'runtime':runtime,
                         'initialization':initialization,'spec':spec,'e1':e1}})
    verify_fairness(root,runs)
    protocol={'schema_version':2,'strengths':list(STRENGTHS),'seeds':list(SEEDS),'selection':'tail_f1_at_overall_best',
              'tie_break':'smallest_strength','runs':runs}
    dependencies={ref['path']:ref['sha256'] for ref in all_refs}
    target=_inside(root,'tuning/E2')
    token_value=hashlib.sha256(('tuning-protocol\0'+owner_token).encode()).hexdigest()
    with active_writer(target):
        token=claim_writer(target,'tuning-protocol:E2',token=token_value,resume=(target/'.writer').exists())
        try:
            stage=staging_path(target,token)
            complete_temporary(stage/'protocol.json',(json.dumps(protocol,sort_keys=True,separators=(',', ':'),allow_nan=False)+'\n').encode())
            return publish_lock(target,{'identity':'tuning-protocol:E2','files':['protocol.json'],'dependencies':dependencies,
                                        'artifact_root':root,'claim':token})
        finally:
            token.close()


def resolve_tuning(root, strength, seed):
    if type(strength) is not float or strength not in STRENGTHS or type(seed) is not int or seed not in SEEDS:
        raise ValueError('invalid tuning identity')
    root=Path(root).resolve(strict=True); path=root/'tuning/E2/lock.json'
    lock=verify_lock(path,boundary=root)
    if lock['identity'] != 'tuning-protocol:E2' or 'protocol.json' not in lock['files']:
        raise ValueError('invalid tuning protocol')
    protocol=json.loads((path.parent/'protocol.json').read_text(encoding='utf-8'))
    runs=protocol.get('runs',[])
    if (protocol.get('schema_version') != 2 or protocol.get('strengths') != list(STRENGTHS) or protocol.get('seeds') != list(SEEDS)
            or protocol.get('selection') != 'tail_f1_at_overall_best' or protocol.get('tie_break') != 'smallest_strength'
            or len(runs) != 3 or {(run['strength'],run['seed']) for run in runs} != {(s,n) for s in STRENGTHS for n in SEEDS}):
        raise ValueError('invalid tuning protocol contents')
    run=next(item for item in runs if item['strength']==strength and item['seed']==seed)
    refs=run.get('dependencies')
    if not isinstance(refs,dict) or set(refs) != {'data','pool','runtime','initialization','spec','e1'}:
        raise ValueError('invalid tuning dependency roles')
    expected={'pool':f'candidate-pool:{strength}','runtime':'shared-runtime',
              'initialization':f'initialization:{seed}','spec':'spec:E1E2','e1':'e1'}
    paths={'pool':f'pools/E1E2/candidates/strength_{strength}/pool_lock.json','runtime':'runtime/lock.json',
           'initialization':f'initializations/seed_{seed}/lock.json','spec':'specs/E1E2/lock.json',
           'e1':'pools/E1/pool_lock.json','data':'splits/lock.json'}
    for role,reference in refs.items():
        if not isinstance(reference,dict) or set(reference) != {'path','sha256','identity'}:
            raise ValueError('invalid tuning dependency record')
        if lock['dependencies'].get(reference['path']) != reference['sha256']:
            raise ValueError('tuning protocol dependency mismatch')
        if reference['path']!=paths[role]:raise ValueError('noncanonical tuning dependency path')
        if role == 'data':
            if not reference['identity'].startswith('common-data:') or len(reference['identity'].removeprefix('common-data:')) != 64:
                raise ValueError('invalid tuning data identity')
        elif reference['identity'] != expected[role]:
            raise ValueError('invalid tuning dependency identity')
        actual=verify_lock(root/reference['path'],boundary=root)
        if actual['identity'] != reference['identity']:
            raise ValueError('tuning lock identity mismatch')
    pool=verify_lock(root/refs['pool']['path'],boundary=root)
    init=verify_lock(root/refs['initialization']['path'],boundary=root)
    e0=root/'pools/E0/pool_lock.json';e0_lock=verify_lock(e0,boundary=root)
    if (any(pool['dependencies'].get(refs[role]['path']) != refs[role]['sha256'] for role in ('data','e1'))
            or e0_lock['identity']!='e0:'+refs['data']['identity'].removeprefix('common-data:')
            or pool['dependencies'].get('pools/E0/pool_lock.json')!=sha256_file(e0)
            or init['dependencies'].get(refs['runtime']['path']) != refs['runtime']['sha256']):
        raise ValueError('tuning run lineage mismatch')
    return run


def verify_fairness(root,runs):
    """Only strength may differ: shared identities, real/E1 membership and budgets."""
    import csv
    from collections import Counter
    root=Path(root); baseline=None
    for run in runs:
        refs=run['dependencies']; shared={role:refs[role] for role in ('data','runtime','initialization','spec','e1')}
        path=_inside(root,refs['pool']['path']); pool=verify_lock(path,boundary=root)
        if 'manifest.csv' not in pool['files']:
            raise ValueError('tuning fairness requires a locked candidate manifest')
        with (path.parent/'manifest.csv').open(encoding='utf-8',newline='') as stream:
            rows=list(csv.DictReader(stream))
        if not rows or len({r['image_id'] for r in rows})!=len(rows):raise ValueError('invalid tuning pool membership')
        if any(r.get('sample_type') not in ('real','traditional','final_synthetic') for r in rows):
            raise ValueError('invalid tuning sample type')
        shared_rows=sorted((r for r in rows if r['sample_type']!='final_synthetic'),key=lambda r:(int(r['class_id']),r['image_id']))
        budget=Counter((int(r['class_id']),r['sample_type']) for r in rows)
        sources=Counter((int(r['class_id']),r.get('source_id')) for r in rows if r['sample_type']=='final_synthetic')
        generation_policy=None
        if sources:
            strength=run['strength']; e2_path=f'pools/E2/strength_{strength}/pool_lock.json'
            generation_path=f'augmentation/E2/strength_{strength}/lock.json'
            if not (root/e2_path).is_file() or pool['dependencies'].get(e2_path)!=sha256_file(root/e2_path):
                raise ValueError('missing tuning generation lineage')
            e2=verify_lock(root/e2_path,boundary=root)
            if e2['dependencies'].get(generation_path)!=sha256_file(root/generation_path):
                raise ValueError('missing tuning generation lineage')
            generation=verify_lock(root/generation_path,boundary=root)
            policy=json.loads((root/generation_path).with_name('config.json').read_text())
            if (e2['identity']!=f'e2:{strength}' or generation['identity']!=f'e2-generation:{strength}'
                    or policy.get('strength')!=strength or generation['dependencies'].get('runtime/generation/lock.json')!=sha256_file(root/'runtime/generation/lock.json')):
                raise ValueError('invalid tuning generation lineage')
            generation_policy={key:policy[key] for key in ('configuration','model_sha256','generator_identity','model')}
        current=(shared,shared_rows,budget,sources,generation_policy)
        if baseline is not None and current!=baseline:raise ValueError('tuning fairness mismatch: only strength may differ')
        baseline=current
