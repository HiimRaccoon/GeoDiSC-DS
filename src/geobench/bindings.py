"""Official descriptors and immutable selected-pool bindings."""
import json
from pathlib import Path
from .artifacts import _inside, active_writer, complete_temporary, publish_records, sha256_file, verify_lock

CONDITIONS=('E0','E1E2','E3-A1','E3-A2','E3-A3','E3-A4')
SEEDS=(42,123,2026)


def encoded(value):
    return (json.dumps(value,sort_keys=True,separators=(',', ':'),allow_nan=False)+'\n').encode()


def reference(root,path):
    lock=verify_lock(_inside(root,path),boundary=root)
    return {'path':path,'sha256':sha256_file(Path(root)/path),'identity':lock['identity']}


def prepare_run(root, run_id, *, owner_token):
    from .config import resolve_run
    root=Path(root).resolve()
    parts=run_id.split('/')
    if len(parts)!=2 or parts[0] not in CONDITIONS or parts[1] not in tuple(map(str,SEEDS)):
        raise ValueError('invalid official identity')
    condition=parts[0]; seed=int(parts[1])
    if condition!='E0':
        from .selection import verify_selected_strength
        verify_selected_strength(root)
    paths={'data':'splits/lock.json','runtime':'runtime/lock.json','initialization':f'initializations/seed_{seed}/lock.json',
           'spec':f'specs/{condition}/lock.json','pool':f'pools/{"E3-A3" if condition=="E3-A4" else condition}/pool_lock.json'}
    if condition!='E0': paths.update(strength='tuning/E2/selection/selection_lock.json',e1='pools/E1/pool_lock.json')
    if condition.startswith('E3-'): paths['references']='augmentation/E3/A2/references/bank_lock.json'
    if condition in ('E3-A2','E3-A3','E3-A4'): paths['mining']='augmentation/E3/A2/mining_lock.json'
    refs={role:reference(root,path) for role,path in paths.items()}
    descriptor={'run_id':run_id,'condition':condition,'seed':seed,'dependencies':refs}
    target=_inside(root,f'runs/{condition}/seed_{seed}')
    # resolve_run is the authority; a mismatched existing descriptor is never replaced.
    with active_writer(target):
        complete_temporary(target/'descriptor.json',encoded(descriptor))
        resolve_run(root,run_id)
    contents={'descriptor.json':encoded(descriptor)}
    if condition=='E3-A4':
        from .training import steps_per_epoch
        import csv
        manifest=(root/refs['pool']['path']).parent/'manifest.csv'
        with manifest.open(encoding='utf-8',newline='') as stream: anchors=list(csv.DictReader(stream))
        if any(row.get('sample_type') not in ('real','traditional','final_synthetic') for row in anchors):
            raise ValueError('invalid A3 anchor membership')
        contents['pool_binding.json']=encoded({'condition':'E3-A4','canonical_condition':'E3-A3','pool':refs['pool'],
            'manifest_sha256':sha256_file(manifest),'anchors':len(anchors),'steps_per_epoch':steps_per_epoch(len(anchors)),
            'total_steps':20*steps_per_epoch(len(anchors)),'new_images':0})
    return publish_records(root,f'descriptors/{condition}/seed_{seed}',f'descriptor:{run_id}',
        contents,{r['path']:r['sha256'] for r in refs.values()},owner_token=owner_token)


def freeze_specs(root,*,owner_token):
    from .config import verified_configuration
    source=Path(__file__).resolve().parents[2]/'docs'
    mapping={'E0':'01_E0_original.md','E1E2':'02_E1E2_hybrid_baseline.md',
             **{f'E3-A{i}':'03_E3_geodisc_ds.md' for i in range(1,5)}}
    results=[]
    for condition in CONDITIONS:
        contents={name:(source/'specs'/name).read_bytes() for name in ('00_common.md','04_evaluation.md',mapping[condition])}
        contents['configuration.json']=encoded(verified_configuration())
        results.append(publish_records(root,f'specs/{condition}',f'spec:{condition}',contents,{},owner_token=owner_token))
    return results


def freeze_selected_pool(root, *, owner_token):
    root=Path(root).resolve()
    from .selection import verify_selected_strength
    selected=verify_selected_strength(root)
    selection=reference(root,'tuning/E2/selection/selection_lock.json')
    s=selected['selected_strength']; source=f'pools/E1E2/candidates/strength_{s}/pool_lock.json'
    candidate=verify_lock(root/source,boundary=root)
    if candidate['identity']!=f'candidate-pool:{s}': raise ValueError('candidate pool mismatch')
    files={name:(root/source).parent.joinpath(name).read_bytes() for name in ('manifest.csv','pool.json')}
    deps={**candidate['dependencies'],selection['path']:selection['sha256'],source:sha256_file(root/source)}
    return publish_records(root,'pools/E1E2','pool:E1E2',files,deps,owner_token=owner_token,lock_name='pool_lock.json')
