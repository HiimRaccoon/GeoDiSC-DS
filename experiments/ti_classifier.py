"""Deferred classifier training and evaluation for the isolated learned-token pools.

These entry points reuse the frozen benchmark's loaders, trainer and metrics. They
never submit jobs or resolve/modify the original benchmark's run descriptors.
"""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import time
import uuid

import torch

from experiments import a3_ti
from geobench.artifacts import (_inside, active_writer, claim_writer, complete_temporary,
    publish_lock, publish_records, sha256_file, staging_path, verify_lock)

CONDITIONS = ('E3-A3-TI', 'E3-A4-TI')
SEEDS = (42, 123, 2026)
POOL = 'pools/E3-A3-TI/pool_lock.json'


def _scope(condition, seed, owner_token):
    if condition not in CONDITIONS or type(seed) is not int or seed not in SEEDS:
        raise ValueError('invalid TI classifier condition or seed')
    if not isinstance(owner_token, str) or not owner_token:
        raise ValueError('owner token required')


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _descriptor(root, condition, seed):
    from geobench.augmentation.jobs import validate_shared_research
    from geobench.config import validate_configuration
    from geobench.deployment import validate_runtime_environment

    policy, _ = a3_ti.protocol(root)
    paths = {'data': ('splits/lock.json', None),
        'runtime': ('runtime/lock.json', 'shared-runtime'),
        'initialization': (f'initializations/seed_{seed}/lock.json', f'initialization:{seed}'),
        'readiness': ('deployment/data_readiness/lock.json', 'data-readiness'),
        'protocol': (a3_ti.PREFIX + '/protocol/lock.json', 'geo-ti-protocol:v1'),
        'bundle': (a3_ti.PREFIX + '/bundle/lock.json', 'geo-ti-bundle:v1'),
        'pool': (POOL, 'pool:E3-A3-TI'),
        'weights': ('models/efficientnet/lock.json', 'classifier-weights')}
    records = {role: a3_ti.ref(root, path, identity) for role, (path, identity) in paths.items()}
    deps = {paths[role][0]: record[2] for role, record in records.items()}
    data_path, data, _ = records['data']
    if (not data['identity'].startswith('common-data:')
            or not {'train.csv', 'val.csv', 'test.csv', 'class_groups.csv'} <= set(data['files'])
            or data['dependencies'].get(paths['readiness'][0]) != records['readiness'][2]):
        raise ValueError('TI classifier requires complete frozen real splits and readiness')
    configuration = validate_shared_research(root, data_path)
    runtime = _json(records['runtime'][0].with_name('runtime.json'))
    validate_configuration(runtime.get('configuration'))
    validate_runtime_environment(runtime, include_device=False)
    if runtime['configuration']['sha256'] != configuration['sha256']:
        raise ValueError('TI classifier configuration differs from shared runtime')
    if (records['initialization'][1]['dependencies'].get(paths['runtime'][0]) != records['runtime'][2]
            or 'initial_state.pt' not in records['initialization'][1]['files']):
        raise ValueError('TI classifier requires the pristine shared initialization')
    weights_path = _inside(root, runtime['weights'])
    model_path, model_lock, model_hash = records['weights']
    if (records['runtime'][1]['dependencies'].get(paths['weights'][0]) != model_hash
            or not weights_path.is_relative_to(model_path.parent)
            or model_lock['files'].get(weights_path.relative_to(model_path.parent).as_posix())
               != runtime['weights_sha256']):
        raise ValueError('TI classifier weights differ from frozen model receipt')
    bundle_path, bundle_lock, _ = records['bundle']
    bundle = _json(bundle_path.with_name('bundle.json'))
    if (bundle_lock['dependencies'].get(paths['protocol'][0]) != records['protocol'][2]
            or bundle.get('protocol_sha256') != records['protocol'][2]
            or bundle.get('source_hashes') != a3_ti.sources()
            or bundle.get('countries') != policy['countries']):
        raise ValueError('TI classifier bundle/protocol lineage mismatch')
    pool_path, pool_lock, _ = records['pool']
    info = _json(pool_path.with_name('pool.json'))
    if ('manifest.csv' not in pool_lock['files']
            or info.get('manifest_sha256') != sha256_file(pool_path.with_name('manifest.csv'))
            or any(pool_lock['dependencies'].get(paths[role][0]) != records[role][2]
                   for role in ('data', 'bundle'))):
        raise ValueError('TI classifier canonical pool lineage mismatch')
    mixup = condition == 'E3-A4-TI'
    if mixup:
        relative = 'pools/E3-A4-TI/pool_lock.json'
        path, record, digest = a3_ti.ref(root, relative, 'pool-alias:E3-A4-TI')
        alias = _json(path.with_name('pool.json'))
        if (set(record['files']) != {'pool.json'} or record['dependencies'] != {POOL: records['pool'][2]}
                or alias.get('canonical_pool') != POOL or alias.get('new_images') != 0
                or alias.get('manifest_sha256') != info['manifest_sha256']
                or alias.get('mixup') != 'unchanged_confirmed_policy'):
            raise ValueError('TI A4 must alias the canonical A3 pool without new images')
        deps[relative] = digest
    return dict(schema=1, run_id=f'{condition}/{seed}', condition=condition, seed=seed,
        scope='learned_country_textual_inversion', pool=POOL, mixup=mixup, epochs=20,
        checkpoint_selection='overall_validation_macro_f1_earliest_tie',
        configuration=configuration, textual_inversion=policy['configuration'],
        classifier_sha256=sha256_file(__file__), source_hashes=a3_ti.sources(), dependencies=deps)


def prepare_run(root, condition, seed, *, owner_token):
    """Publish an immutable descriptor for one new TI condition/seed."""
    _scope(condition, seed, owner_token)
    root = Path(root).resolve(strict=True)
    descriptor = _descriptor(root, condition, seed)
    relative = f'descriptors/{condition}/seed_{seed}'
    return publish_records(root, relative, f'ti-classifier-descriptor:{condition}:{seed}',
        {'descriptor.json': a3_ti.encoded(descriptor)}, descriptor['dependencies'], owner_token=owner_token)


def _run(root, condition, seed, owner_token):
    path = prepare_run(root, condition, seed, owner_token=owner_token)
    descriptor = _json(path.with_name('descriptor.json'))
    deps = {**descriptor['dependencies'], path.relative_to(root).as_posix(): sha256_file(path)}
    identity = f'ti-classifier:{condition}:{seed}:' + sha256_file(path.with_name('descriptor.json'))
    return descriptor, deps, identity, _inside(root, f'runs/{condition}/seed_{seed}')


def _groups(root):
    rows = a3_ti.read_rows(root / 'splits/class_groups.csv')
    return rows, {name: [int(row['class_id']) for row in rows if row['group'] == name]
                  for name in ('head', 'medium', 'extreme-tail')}


def _dataset_root(root):
    dataset = Path(_json(root / 'deployment/data_readiness/V01.json')['dataset_root']).resolve(strict=True)
    if dataset == root or dataset.is_relative_to(root) or root.is_relative_to(dataset):
        raise ValueError('original dataset and TI artifacts must be separate')
    return dataset


def _model(root, seed):
    from geobench import classifier
    runtime = _json(root / 'runtime/runtime.json')
    model = classifier.build_classifier(_inside(root, runtime['weights']), runtime['weights_sha256'], seed=seed)
    state = torch.load(root / f'initializations/seed_{seed}/initial_state.pt',
                       map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    return model, runtime


def _events(stage, name):
    directory = stage / name
    if directory.is_symlink():
        raise ValueError('linked TI classifier event directory')
    directory.mkdir(exist_ok=True)
    history = sorted((_json(path) for path in directory.glob('*.json')), key=lambda row: row['sequence'])

    def record(kind, **details):
        row = dict(event=kind, sequence=len(history), timestamp=datetime.now(timezone.utc).isoformat(), **details)
        temporary = directory / (uuid.uuid4().hex + '.tmp')
        complete_temporary(temporary, a3_ti.encoded(row))
        os.link(temporary, temporary.with_suffix('.json')); temporary.unlink()
        history.append(row)

    return history, record


def _existing(path, root, identity, deps):
    if not path.exists():
        return False
    record = verify_lock(path, boundary=root)
    if record['identity'] != identity or record['dependencies'] != deps:
        raise ValueError('published TI classifier identity/dependencies differ')
    return True


def train(root, condition, seed, *, owner_token, device='cuda'):
    """Run the shared 20 epochs and publish only training/validation evidence."""
    from geobench import deployment, training, training_data

    _scope(condition, seed, owner_token)
    root = Path(root).resolve(strict=True)
    descriptor, deps, identity, target = _run(root, condition, seed, owner_token)
    existing = target / 'checkpoint_lock.json'
    if _existing(existing, root, identity, deps):
        return existing
    started = time.perf_counter()
    training._require_classifier_runtime(seed)
    model, runtime = _model(root, seed)
    deployment.validate_runtime_environment(runtime)
    data, validation = training_data.load_locked_datasets(root, _dataset_root(root), root / 'splits/lock.json',
                                                        root / POOL, mixup=descriptor['mixup'])
    loader, val_loader, generator = training_data.make_loaders(data, validation, seed=seed)
    _, groups = _groups(root)
    value = hashlib.sha256((identity + '\0' + owner_token).encode()).hexdigest()
    with active_writer(target):
        token = claim_writer(target, identity, token=value, resume=(target / '.writer').exists())
        try:
            stage = staging_path(target, token)
            complete_temporary(stage / 'run_descriptor.json', a3_ti.encoded(descriptor))
            events, event = _events(stage, '.events')
            publication = stage / 'training_publication.pt'
            if publication.is_symlink():
                raise ValueError('linked TI classifier publication memo')
            finalizing = publication.exists()
            if not finalizing:
                event('resume' if (stage / 'last_checkpoint.pt').exists() else 'start')
            stop, handlers = [], {}

            def request_stop(number, frame):
                stop.append(number)

            def boundary(epoch):
                if stop:
                    raise InterruptedError('TI classifier stop after committed epoch')

            for name in ('SIGUSR1', 'SIGTERM'):
                if hasattr(signal, name):
                    number = getattr(signal, name)
                    handlers[number] = signal.signal(number, request_stop)
            try:
                state = training.train_epochs(model, loader, val_loader, groups, generator, stage,
                    identity=identity, device=device, on_epoch=boundary,
                    mixup_seed=seed if descriptor['mixup'] else None)
            except BaseException as exc:
                if not finalizing:
                    event('failure', error_type=type(exc).__name__, seconds=time.perf_counter() - started)
                raise
            finally:
                for number, handler in handlers.items():
                    signal.signal(number, handler)
            if (state['completed_epoch'] != 20 or state['global_step'] != 20 * len(loader)
                    or len(state['history']) != 20):
                raise ValueError('incomplete TI classifier training')
            chosen = max(state['history'], key=lambda row: (row['macro_f1'], -row['epoch']))
            if chosen['epoch'] != state['best_epoch'] or chosen['macro_f1'] != state['best_score']:
                raise ValueError('TI classifier checkpoint selection mismatch')
            counts = Counter(row[-1] for row in data.rows)
            if not finalizing:
                event('completed', seconds=time.perf_counter() - started)
                metadata = dict(identity=identity, run_id=descriptor['run_id'], condition=condition, seed=seed,
                    status='training_completed', execution_history=events, dependencies=deps,
                    counts={kind: counts[kind] for kind in ('real', 'traditional', 'final_synthetic', 'reference')},
                    best_epoch=state['best_epoch'], best_score=state['best_score'],
                    seconds=sum(row.get('seconds', 0) for row in events))
                training._atomic_checkpoint(publication, metadata)
            else:
                metadata = torch.load(publication, map_location='cpu', weights_only=True)
            if (not isinstance(metadata, dict) or metadata.get('identity') != identity
                    or metadata.get('dependencies') != deps):
                raise ValueError('TI classifier finalization identity mismatch')
            complete_temporary(stage / 'run_metadata.json', a3_ti.encoded(metadata))
            best = state['history'][state['best_epoch'] - 1]
            outputs = {'config.yaml': a3_ti.encoded(dict(run=descriptor, runtime=runtime)),
                'history.json': a3_ti.encoded(state['history']), 'history.csv': a3_ti.table(state['history']),
                'lr_steps.csv': a3_ti.table(state['lr_history']),
                'training_metrics.json': a3_ti.encoded(dict(validation=state['best_metrics'], test=None)),
                'validation_at_best.json': a3_ti.encoded(dict(epoch=state['best_epoch'], macro_f1=state['best_score'],
                    tail_f1=best['tail_f1'], checkpoint_sha256=sha256_file(stage / 'best_checkpoint.pt')))}
            if descriptor['mixup']:
                outputs['mixup_history.json'] = a3_ti.encoded(state['mixup_history'])
            for name, content in outputs.items():
                complete_temporary(stage / name, content)
            return publish_lock(target, dict(identity=identity, files=list(outputs) + [
                'run_descriptor.json', 'run_metadata.json', 'training_publication.pt',
                'best_checkpoint.pt', 'last_checkpoint.pt'],
                dependencies=deps, artifact_root=root, claim=token, lock_name='checkpoint_lock.json'))
        finally:
            token.close()


def evaluate(root, condition, seed, *, owner_token):
    """Replay the frozen best validation result before touching real test images."""
    from geobench import deployment, evaluation, training, training_data

    _scope(condition, seed, owner_token)
    root = Path(root).resolve(strict=True)
    descriptor, training_deps, identity, target = _run(root, condition, seed, owner_token)
    source = target / 'checkpoint_lock.json'
    if not _existing(source, root, identity, training_deps):
        raise ValueError('TI classifier training must complete before evaluation')
    locked = verify_lock(source, boundary=root)
    required = {'best_checkpoint.pt', 'last_checkpoint.pt', 'history.json',
                'validation_at_best.json', 'training_metrics.json', 'run_descriptor.json'}
    if not required <= set(locked['files']) or _json(target / 'run_descriptor.json') != descriptor:
        raise ValueError('incomplete TI training evidence')
    history = _json(target / 'history.json')
    best = _json(target / 'validation_at_best.json')
    if len(history) != 20 or best['checkpoint_sha256'] != locked['files']['best_checkpoint.pt']:
        raise ValueError('TI checkpoint completeness mismatch')
    chosen = max(history, key=lambda row: (row['macro_f1'], -row['epoch']))
    if chosen['epoch'] != best['epoch'] or chosen['macro_f1'] != best['macro_f1']:
        raise ValueError('TI checkpoint selection mismatch')
    deps = {**training_deps, source.relative_to(root).as_posix(): sha256_file(source)}
    existing = target / 'evaluation_lock.json'
    if _existing(existing, root, identity, deps):
        return existing
    state = torch.load(target / 'best_checkpoint.pt', map_location='cpu', weights_only=True)
    last = torch.load(target / 'last_checkpoint.pt', map_location='cpu', weights_only=True)
    for snapshot in (state, last):
        if (snapshot.get('schema_version') != 3 or snapshot.get('identity') != identity
                or type(snapshot.get('steps_per_epoch')) is not int or snapshot['steps_per_epoch'] < 1
                or type(snapshot.get('completed_epoch')) is not int
                or type(snapshot.get('global_step')) is not int
                or snapshot['global_step'] != snapshot['completed_epoch'] * snapshot['steps_per_epoch']):
            raise ValueError('TI checkpoint schema, identity or optimizer progress mismatch')
    if (last['completed_epoch'] != 20 or last.get('history') != history
            or last.get('best_epoch') != best['epoch'] or last.get('best_score') != best['macro_f1']
            or state.get('epoch') != best['epoch'] or state['completed_epoch'] != best['epoch']
            or state['steps_per_epoch'] != last['steps_per_epoch']
            or state.get('history') != history[:best['epoch']]):
        raise ValueError('TI checkpoint completion or selected epoch mismatch')
    del last
    rng_generator = torch.Generator().manual_seed(seed)
    rng = training._rng_state(rng_generator)
    try:
        training._require_classifier_runtime(seed)
        model, runtime = _model(root, seed)
        deployment.validate_runtime_environment(runtime)
        model.load_state_dict(state['model'], strict=True)
        classes, groups = _groups(root)
        dataset_root = _dataset_root(root)
        value = hashlib.sha256((identity + '\0' + owner_token).encode()).hexdigest()
        with active_writer(target):
            token = claim_writer(target, identity, token=value, resume=(target / '.writer').exists())
            try:
                stage = staging_path(target, token)
                events, event = _events(stage, '.evaluation_events')
                publication = stage / 'evaluation_publication.pt'
                if publication.is_symlink():
                    raise ValueError('linked TI evaluation publication memo')
                finalizing = publication.exists()
                if not finalizing:
                    event('resume' if events else 'start')
                started = time.perf_counter()
                contents, results, coverage = {}, {}, {}
                try:
                    for split in ('val', 'test'):
                        path = root / f'splits/{split}.csv'
                        rows = sorted(a3_ti.read_rows(path), key=lambda row: (int(row['class_id']), row['relative_path']))
                        if any(row['split'] != split or row['is_synthetic'] != 'false' for row in rows):
                            raise ValueError('TI evaluation requires only real split members')
                        dataset = training_data.ImageDataset(rows, dataset_root, root)
                        _, loader, generator = training_data.make_loaders(dataset, dataset, seed=seed)
                        split_rng = training._rng_state(generator)
                        try:
                            logits = evaluation._predict(model, loader)
                        finally:
                            training._restore_rng(split_rng, generator)
                        exports, metrics = evaluation.prediction_exports(rows, logits, groups, classes)
                        if split == 'val':
                            expected = _json(target / 'training_metrics.json')['validation']
                            if metrics['macro_f1'] != best['macro_f1'] or metrics != expected:
                                raise ValueError('TI validation replay differs from frozen best evidence')
                        for kind, content in exports.items():
                            extension = 'npy' if kind == 'logits' else 'csv'
                            contents[f'{kind}_{split}.{extension}'] = content
                        results[split] = metrics
                        coverage[split] = dict(samples=len(rows), manifest_sha256=sha256_file(path))
                    contents['metrics.json'] = a3_ti.encoded(dict(validation=results['val'], test=results['test']))
                    contents['group_metrics.json'] = a3_ti.encoded({split: {name: {**values,
                        'evaluated_class_ids': [country for country in groups[name] if metrics['per_class'][country]['evaluable']]}
                        for name, values in metrics['groups'].items()} for split, metrics in results.items()})
                    if not finalizing:
                        event('completed', seconds=time.perf_counter() - started)
                        metadata = dict(identity=identity, run_id=descriptor['run_id'], condition=condition, seed=seed,
                            checkpoint_sha256=best['checkpoint_sha256'], selected_epoch=best['epoch'], coverage=coverage,
                            status='evaluation_completed', dependencies=deps, execution_history=events,
                            seconds=sum(row.get('seconds', 0) for row in events),
                            class_groups_sha256=sha256_file(root / 'splits/class_groups.csv'))
                        training._atomic_checkpoint(publication, metadata)
                    else:
                        metadata = torch.load(publication, map_location='cpu', weights_only=True)
                    if (not isinstance(metadata, dict) or metadata.get('identity') != identity
                            or metadata.get('dependencies') != deps):
                        raise ValueError('TI evaluation finalization identity mismatch')
                    complete_temporary(stage / 'evaluation_metadata.json', a3_ti.encoded(metadata))
                    for name, content in contents.items():
                        complete_temporary(stage / name, content)
                    return publish_lock(target, dict(identity=identity,
                        files=list(contents) + ['evaluation_metadata.json', 'evaluation_publication.pt'], dependencies=deps,
                        artifact_root=root, claim=token, lock_name='evaluation_lock.json'))
                except BaseException as exc:
                    if not finalizing and not publication.exists():
                        event('failure', error_type=type(exc).__name__, seconds=time.perf_counter() - started)
                    raise
            finally:
                token.close()
    finally:
        training._restore_rng(rng, rng_generator)
