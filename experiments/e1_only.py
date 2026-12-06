"""Supplementary E1-only runs through the unchanged, frozen benchmark trainer."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import uuid

from geobench.artifacts import (
    _inside, active_writer, claim_writer, complete_temporary, publish_lock,
    publish_records, sha256_file, staging_path, verify_lock,
)

SEEDS = (42, 123, 2026)
PREFIX = 'auxiliary/E1_only'


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def table(rows):
    out = io.StringIO(newline='')
    fields = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(out, fields, lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
    return out.getvalue().encode()


def read_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def reference(root, path, identity=None):
    lock = verify_lock(_inside(root, path), boundary=root)
    if identity is not None and lock['identity'] != identity:
        raise ValueError('auxiliary dependency identity mismatch: '+path)
    return path, sha256_file(root/path)


def pool_rows(real, additions, groups):
    mapping = {int(g['class_id']): g for g in groups}
    if len(mapping) != len(groups):
        raise ValueError('duplicate groups')
    actual = Counter(int(r['class_id']) for r in real)
    if any(not 0 <= c < 124 or int(g['n_train']) < 1 or g['group'] != (
            'head' if int(g['n_train']) >= 100 else 'medium' if int(g['n_train']) >= 20 else 'extreme-tail')
            for c, g in mapping.items()):
        raise ValueError('invalid class groups')
    if actual != {c: int(g['n_train']) for c, g in mapping.items()}:
        raise ValueError('real membership differs from frozen groups')
    sources = {r['image_id']: r for r in real}
    seen = set(sources)
    if len(seen) != len(real) or any(r.get('split') != 'train' or r.get('is_synthetic') != 'false'
                                   or r.get('sample_type') not in (None, '', 'real') for r in real):
        raise ValueError('invalid real training membership')
    result = [{**r, 'sample_type': 'real'} for r in real]
    counts = Counter()
    for row in additions:
        c = int(row['class_id']); group = mapping.get(c)
        source = sources.get(row.get('source_id'))
        if (not group or not 20 <= int(group['n_train']) < 100
                or row.get('sample_type') != 'traditional' or row.get('method') != 'E1'
                or row['image_id'] in seen or not source or int(source['class_id']) != c
                or row.get('source_sha256') != source['sha256']
                or row.get('source_pixel_sha256') != source['decoded_pixel_sha256']):
            raise ValueError('invalid E1 addition or source lineage')
        seen.add(row['image_id']); counts[c] += 1
        result.append({**row, 'class_name': group['class_name']})
    expected = {c: 100-int(g['n_train']) for c, g in mapping.items() if 20 <= int(g['n_train']) < 100}
    if counts != expected:
        raise ValueError('incomplete E1 quotas')
    return result


def prepare(root, site_lock, *, owner_token):
    from geobench.augmentation.jobs import validate_shared_research
    from geobench.deployment import validate_runtime_environment
    from geobench.preflight import assess_readiness, validate_profile
    root = Path(root).resolve(strict=True)
    site = verify_lock(_inside(root, site_lock), boundary=root)
    if site['identity'] != 'V03':
        raise ValueError('verified classifier site required')
    evidence = json.loads((root/site_lock).with_name('evidence.json').read_text())
    profile = validate_profile(evidence['profile'])
    if profile['artifact_root'] != str(root) or not assess_readiness(
            root, evidence['readiness'], expected_profile=profile,
            expected_roles={'classifier'})['roles']['classifier']:
        raise ValueError('classifier readiness required')
    grace = evidence['signal_grace_seconds']
    if type(grace) is not int or not 1 <= grace <= 65535 or grace < evidence['worst_epoch_seconds']+evidence['checkpoint_seconds']:
        raise ValueError('verified epoch/checkpoint grace required')
    deps = dict(reference(root, p, identity) for p, identity in (
        ('pools/E1/pool_lock.json', 'e1'), ('runtime/lock.json', 'shared-runtime'),
        ('deployment/data_readiness/lock.json', 'data-readiness')))
    deps.update([reference(root, 'splits/lock.json'), reference(root, 'pools/E0/pool_lock.json')])
    configuration = validate_shared_research(root, root/'splits/lock.json')
    runtime = json.loads((root/'runtime/runtime.json').read_text())
    validate_runtime_environment(runtime, include_device=False)
    real = read_rows(root/'splits/train.csv')
    groups = read_rows(root/'splits/class_groups.csv')
    additions = read_rows(root/'pools/E1/manifest.csv')
    rows = pool_rows(real, additions, groups)
    e0 = json.loads((root/'pools/E0/pool.json').read_text())
    if e0['manifest_sha256'] != sha256_file(root/'splits/train.csv'):
        raise ValueError('E0 real manifest mismatch')
    metadata = dict(condition='E1-only', scope='auxiliary', real_count=len(real),
                    traditional_count=len(additions), synthetic_count=0,
                    per_class_counts=dict(Counter(r['class_id'] for r in rows)),
                    tail_policy='unchanged real membership')
    publish_records(root, PREFIX+'/pool', 'auxiliary-pool:E1-only',
                    {'manifest.csv': table(rows), 'pool.json': encoded(metadata)}, deps,
                    owner_token=owner_token, lock_name='pool_lock.json')
    template = (Path(__file__).resolve().parents[1]/'scripts/slurm/gpu.sbatch').read_text()
    old = 'srun --ntasks=1 python -m geobench execute-job --root "$1" --manifest "$2" --index "${SLURM_ARRAY_TASK_ID:?}" &'
    if old not in template:
        raise ValueError('shared Slurm wrapper changed')
    wrapper = template.replace('export CUBLAS_WORKSPACE_CONFIG=:4096:8',
                               'export CUBLAS_WORKSPACE_CONFIG=:4096:8\nexport PYTHONHASHSEED="${2:?}"')
    wrapper = wrapper.replace(old, 'srun --ntasks=1 python "$1/'+PREFIX+'/protocol/driver.py" train --root "$1" --seed "$2" &')
    source = Path(__file__).read_bytes()
    policy = dict(condition='E1-only', scope='auxiliary', seeds=list(SEEDS), configuration=configuration,
                  driver_sha256=hashlib.sha256(source).hexdigest(), epochs=20, mixup=False,
                  checkpoint_selection='overall_validation_macro_f1_earliest_tie',
                  profile=profile, site_lock=site_lock, signal_grace_seconds=grace)
    deps = dict([reference(root, PREFIX+'/pool/pool_lock.json'), reference(root, site_lock),
                 reference(root, 'runtime/lock.json')])
    for seed in SEEDS:
        deps.update([reference(root, f'initializations/seed_{seed}/lock.json', f'initialization:{seed}')])
    return publish_records(root, PREFIX+'/protocol', 'auxiliary-protocol:E1-only',
                           {'protocol.json': encoded(policy), 'driver.py': source,
                            'gpu.sbatch': wrapper.encode()}, deps, owner_token=owner_token)


def protocol(root):
    from geobench.config import validate_configuration
    record = verify_lock(root/(PREFIX+'/protocol/lock.json'), boundary=root)
    value = json.loads((root/(PREFIX+'/protocol/protocol.json')).read_text())
    validate_configuration(value.get('configuration'))
    if (record['identity'] != 'auxiliary-protocol:E1-only' or value['seeds'] != list(SEEDS)
            or value['condition'] != 'E1-only' or value['epochs'] != 20 or value['mixup'] is not False
            or sha256_file(__file__) != value['driver_sha256']):
        raise ValueError('auxiliary protocol or driver drift')
    return value


def train(root, seed, *, owner_token, device='cuda'):
    import torch
    from geobench import classifier, deployment, training, training_data
    root = Path(root).resolve(strict=True)
    if seed not in SEEDS:
        raise ValueError('invalid auxiliary seed')
    policy = protocol(root)
    deps = dict(reference(root, p) for p in (PREFIX+'/protocol/lock.json', PREFIX+'/pool/pool_lock.json',
                'splits/lock.json', 'runtime/lock.json', f'initializations/seed_{seed}/lock.json',
                'deployment/data_readiness/lock.json'))
    descriptor = dict(condition='E1-only', scope='auxiliary', seed=seed, dependencies=deps)
    identity = f'auxiliary:E1-only:{seed}:'+hashlib.sha256(encoded(descriptor)).hexdigest()
    target = _inside(root, PREFIX+f'/runs/seed_{seed}')
    existing = target/'checkpoint_lock.json'
    if existing.exists():
        saved = verify_lock(existing, boundary=root)
        if saved['identity'] != identity or saved['dependencies'] != deps:
            raise ValueError('existing auxiliary checkpoint differs')
        return existing
    training._require_classifier_runtime(seed)
    runtime = json.loads((root/'runtime/runtime.json').read_text())
    deployment.validate_runtime_environment(runtime)
    if policy['configuration']['sha256'] != runtime['configuration']['sha256']:
        raise ValueError('auxiliary configuration differs from shared runtime')
    allocation = deployment.capture_allocation()
    if any(allocation.get(k) != v for k, v in policy['profile'].items() if k != 'artifact_root'):
        raise ValueError('auxiliary resource profile differs from verified classifier')
    dataset = Path(json.loads((root/'deployment/data_readiness/V01.json').read_text())['dataset_root'])
    data, validation = training_data.load_locked_datasets(root, dataset, root/'splits/lock.json',
                                                        root/(PREFIX+'/pool/pool_lock.json'))
    loader, val_loader, generator = training_data.make_loaders(data, validation, seed=seed)
    groups = {'head': [], 'medium': [], 'extreme-tail': []}
    for row in read_rows(root/'splits/class_groups.csv'):
        groups[row['group']].append(int(row['class_id']))
    model = classifier.build_classifier(_inside(root, runtime['weights']), runtime['weights_sha256'], seed=seed)
    initial = root/f'initializations/seed_{seed}/initial_state.pt'
    model.load_state_dict(torch.load(initial, map_location='cpu', weights_only=True), strict=True)
    token_value = hashlib.sha256((identity+'\0'+owner_token).encode()).hexdigest()
    with active_writer(target):
        token = claim_writer(target, identity, token=token_value, resume=(target/'.writer').exists())
        try:
            stage = staging_path(target, token)
            complete_temporary(stage/'run_descriptor.json', encoded(descriptor))
            events = stage/'.events'
            if events.is_symlink(): raise ValueError('linked event directory')
            events.mkdir(exist_ok=True)
            def event(kind, **details):
                name = uuid.uuid4().hex
                temporary = events/(name+'.tmp')
                complete_temporary(temporary, encoded(dict(
                    event=kind, timestamp=datetime.now(timezone.utc).isoformat(), **details)))
                os.link(temporary, events/(name+'.json')); temporary.unlink()
            stop = []
            handlers = {}
            for name in ('SIGUSR1', 'SIGTERM'):
                if hasattr(signal, name):
                    number = getattr(signal, name)
                    handlers[number] = signal.signal(number, lambda n, frame: stop.append(n))
            def boundary(epoch):
                if stop: raise InterruptedError('auxiliary stop after committed epoch')
            finalizing = (stage/'run_metadata.json').exists()
            if not finalizing: event('resume' if (stage/'last_checkpoint.pt').exists() else 'start')
            try:
                state = training.train_epochs(model, loader, val_loader, groups, generator, stage,
                                              identity=identity, device=device, on_epoch=boundary)
            except BaseException as exc:
                if not finalizing: event('failure', error_type=type(exc).__name__)
                raise
            finally:
                for number, handler in handlers.items(): signal.signal(number, handler)
            if state['completed_epoch'] != 20 or state['global_step'] != 20*len(loader):
                raise ValueError('incomplete auxiliary training')
            if not finalizing:
                event('completed')
                history = sorted((json.loads(p.read_text()) for p in events.glob('*.json')), key=lambda v: v['timestamp'])
                metadata = dict(condition='E1-only', scope='auxiliary', seed=seed,
                                status='training_completed', execution_history=history,
                                counts=dict(Counter(r[-1] for r in data.rows)),
                                best_epoch=state['best_epoch'], best_score=state['best_score'])
                complete_temporary(stage/'run_metadata.json', encoded(metadata))
            best = state['history'][state['best_epoch']-1]
            outputs = {
                'config.yaml': encoded(dict(protocol=policy, runtime=runtime, run=descriptor)),
                'history.json': encoded(state['history']), 'history.csv': table(state['history']),
                'lr_steps.csv': table(state['lr_history']),
                'training_metrics.json': encoded(dict(validation=state['best_metrics'], test=None)),
                'validation_at_best.json': encoded(dict(epoch=state['best_epoch'], macro_f1=state['best_score'],
                    tail_f1=best['tail_f1'], checkpoint_sha256=sha256_file(stage/'best_checkpoint.pt'))),
            }
            for name, value in outputs.items(): complete_temporary(stage/name, value)
            files = list(outputs)+['run_descriptor.json', 'run_metadata.json', 'best_checkpoint.pt', 'last_checkpoint.pt']
            return publish_lock(target, dict(identity=identity, files=files, dependencies=deps,
                                artifact_root=root, claim=token, lock_name='checkpoint_lock.json'))
        finally:
            token.close()


def latest_submission(root, relative, seed, dependencies):
    base = root/relative
    intents = [base/'intent/lock.json', *base.glob('attempts/*/intent/lock.json')]
    if any(p.exists() and not p.parents[1].joinpath('lock.json').exists() for p in intents):
        raise ValueError('unknown auxiliary submission outcome; inspect before retry')
    paths = [p for p in [base/'lock.json', *base.glob('attempts/*/lock.json')] if p.exists()]
    records = {}
    for path in paths:
        locked = verify_lock(path, boundary=root)
        record = json.loads(path.with_name('submission.json').read_text())
        predecessor = record.get('replacement')
        expected = dict(dependencies)
        if predecessor is not None:
            expected[predecessor] = sha256_file(_inside(root, predecessor))
        if (locked['identity'] != 'auxiliary-submission' or locked['dependencies'] != expected
                or record.get('condition') != 'E1-only' or record.get('seed') != seed
                or record.get('state') != 'submitted' or not isinstance(record.get('job_id'), str)
                or not record['job_id'].isdigit()):
            raise ValueError('auxiliary submission identity mismatch')
        records[path.relative_to(root).as_posix()] = record
    if not records:
        return None
    previous = [r['replacement'] for r in records.values() if r.get('replacement') is not None]
    leaves = set(records)-set(previous)
    roots = [p for p, r in records.items() if r.get('replacement') is None]
    if (len(set(previous)) != len(previous) or len(leaves) != 1 or set(previous)-set(records)
            or roots != [relative+'/lock.json']):
        raise ValueError('ambiguous auxiliary replacement chain')
    path = leaves.pop()
    return path, records[path]


def require_terminal(job):
    live = subprocess.check_output(['squeue', '--noheader', '--format=%i'], text=True)
    if any(row.strip().split('_', 1)[0] == job for row in live.splitlines()):
        raise ValueError('auxiliary predecessor is still live')
    output = subprocess.check_output(['sacct', '--noheader', '--parsable2', '--allocations',
                                      '--jobs='+job, '--format=State%32'], text=True)
    states = [row.split('|')[0].split()[0] for row in output.splitlines() if row.split('|')[0].strip()]
    terminal = {'COMPLETED','FAILED','TIMEOUT','CANCELLED','PREEMPTED','NODE_FAIL','OUT_OF_MEMORY','BOOT_FAIL','DEADLINE'}
    if not states or any(state not in terminal for state in states):
        raise ValueError('auxiliary replacement requires terminal accounting')


def submit(root, *, owner_token, replace=False):
    root = Path(root).resolve(strict=True)
    policy = protocol(root); p = policy['profile']
    logs = root/'logs/slurm'; logs.mkdir(parents=True, exist_ok=True)
    results = []
    with active_writer(root/(PREFIX+'/jobs')):
        for seed in SEEDS:
            relative = PREFIX+f'/jobs/seed_{seed}'
            deps = dict([reference(root, PREFIX+'/protocol/lock.json'),
                         reference(root, f'initializations/seed_{seed}/lock.json')])
            previous = latest_submission(root, relative, seed, deps)
            predecessor = None
            if previous is not None:
                predecessor, record = previous
                output = root/(PREFIX+f'/runs/seed_{seed}/checkpoint_lock.json')
                if output.exists():
                    complete = verify_lock(output, boundary=root)
                    if not complete['identity'].startswith(f'auxiliary:E1-only:{seed}:'):
                        raise ValueError('auxiliary completed-output identity mismatch')
                    results.append(record['job_id']); continue
                if not replace:
                    results.append(record['job_id']); continue
                require_terminal(record['job_id'])
                deps[predecessor] = sha256_file(root/predecessor)
                relative += '/attempts/'+uuid.uuid4().hex
            argv = ['sbatch', '--parsable', '--ntasks=1', f'--job-name=geobench-E1-only-{seed}',
                    f'--cpus-per-task={p["cpu_count"]}', f'--mem={p["memory"]}', f'--time={p["walltime"]}',
                    f'--account={p["account"]}', f'--partition={p["partition"]}', f'--qos={p["qos"]}',
                    f'--gres={p["gres"]}', f'--signal=B:USR1@{policy["signal_grace_seconds"]}',
                    f'--output={logs}/aux-E1-only-{seed}-%j.out', f'--error={logs}/aux-E1-only-{seed}-%j.err',
                    str(root/(PREFIX+'/protocol/gpu.sbatch')), str(root), str(seed)]
            intent = dict(condition='E1-only', scope='auxiliary', seed=seed, argv=argv, replacement=predecessor,
                          output=PREFIX+f'/runs/seed_{seed}/checkpoint_lock.json')
            publish_records(root, relative+'/intent', 'auxiliary-submission-intent',
                            {'intent.json': encoded(intent)}, deps, owner_token=owner_token)
            result = subprocess.run(argv, check=True, capture_output=True, text=True)
            job = result.stdout.strip().split(';')[0]
            if not job.isdigit(): raise RuntimeError('unknown auxiliary submission result')
            publish_records(root, relative, 'auxiliary-submission',
                            {'submission.json': encoded(dict(intent, state='submitted', job_id=job))},
                            deps, owner_token=owner_token)
            results.append(job); print(f'E1-only/{seed}: {job}', flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('command', choices=('prepare', 'submit', 'train'))
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--site-lock')
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--replace', action='store_true', help='replace terminal unfinished auxiliary submissions')
    args = parser.parse_args()
    owner = os.environ.get('GEOBENCH_OWNER_TOKEN')
    if not owner: raise ValueError('owner token required')
    if args.command == 'prepare':
        if not args.site_lock: parser.error('--site-lock required')
        print(prepare(args.root, args.site_lock, owner_token=owner))
    elif args.command == 'submit': print(submit(args.root, owner_token=owner, replace=args.replace))
    else:
        if args.seed is None: parser.error('--seed required')
        print(train(args.root, args.seed, owner_token=owner))


if __name__ == '__main__':
    main()
