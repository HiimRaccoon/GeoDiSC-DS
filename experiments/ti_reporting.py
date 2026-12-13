"""Recompute the amended official matrix without changing legacy report authority."""
import csv
import json
import math
from pathlib import Path

import numpy as np

from geobench.artifacts import publish_records, sha256_file, verify_lock
from geobench.bindings import encoded
from geobench.evaluation import csv_bytes, official_checkpoint, prediction_exports
from geobench.metrics import aggregate_seeds, format_aggregate
from geobench.reporting import OVERALL, cross_variant_duplicates, generation_exposure

CONDITIONS = ('E0', 'E1E2', 'E3-A1', 'E3-A2', 'E3-A3-TI', 'E3-A4-TI')
SEEDS = (42, 123, 2026)
COMPARISON_FIELDS = ('alias', 'condition', 'scope', 'metric', 'evaluated_classes',
                     'real_support', 'display_percent')


def _json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def _resolve(root, condition, seed, owner_token):
    """Resolve real frozen lineage; fixtures replace only this environment boundary."""
    if condition.endswith('-TI'):
        from experiments import ti_classifier
        descriptor, deps, identity, target = ti_classifier._run(root, condition, seed, owner_token)
        if _json(target / 'run_descriptor.json') != descriptor:
            raise ValueError('TI checkpoint descriptor differs from current lineage')
        source = target / 'checkpoint_lock.json'
        data, pool = root / 'splits/lock.json', root / ti_classifier.POOL
    else:
        descriptor, source, authority, _, identity = official_checkpoint(root, f'{condition}/{seed}')
        if source != authority:
            raise ValueError('report requires independent official checkpoint authority')
        refs = descriptor['dependencies']
        deps = {r['path']: r['sha256'] for r in refs.values()}
        data, pool = root / refs['data']['path'], root / refs['pool']['path']
    return dict(run_id=f'{condition}/{seed}', checkpoint=source, identity=identity,
                dependencies=deps, data=data, pool=pool)


def _learning_cost(root):
    path = root / 'augmentation/E3/TI/bundle/lock.json'
    lock = verify_lock(path, boundary=root)
    if lock['identity'] != 'geo-ti-bundle:v1' or 'bundle.json' not in lock['files']:
        raise ValueError('TI learning bundle is missing')
    bundle = _json(path.with_name('bundle.json')); training = bundle['training']
    countries = bundle['countries']
    if (not countries or len(set(countries)) != len(countries)
            or sorted(r['class_id'] for r in training) != sorted(countries)):
        raise ValueError('TI bundle country coverage mismatch')
    for row in training:
        exposures = list(row['exposures'].values())
        if (type(row['completed_steps']) is not int or row['completed_steps'] != 1000
                or any(type(n) is not int or n < 0 for n in exposures) or sum(exposures) != 4000
                or not math.isfinite(row['seconds']) or row['seconds'] <= 0
                or (row['peak_memory_bytes'] is not None
                    and (type(row['peak_memory_bytes']) is not int or row['peak_memory_bytes'] <= 0))):
            raise ValueError('TI learning evidence is incomplete or nonfinal')
    peaks = [r['peak_memory_bytes'] for r in training if r['peak_memory_bytes'] is not None]
    return path, dict(countries=countries, optimizer_updates=sum(r['completed_steps'] for r in training),
        image_presentations=sum(sum(r['exposures'].values()) for r in training),
        seconds=sum(r['seconds'] for r in training),
        seconds_scope='sum_of_final_attempt_durations_lower_bound_excludes_interrupted_attempts',
        peak_memory_bytes=max(peaks) if peaks else None,
        execution_runtime=bundle.get('execution_runtime'), training=training,
        bundle_sha256=sha256_file(path))


def report(root, *, owner_token):
    """Publish a separate report only after all eighteen official evaluations verify."""
    if not isinstance(owner_token, str) or not owner_token:
        raise ValueError('owner token required')
    root = Path(root).resolve(strict=True)
    bundle, cost = _learning_cost(root)
    deps = {bundle.relative_to(root).as_posix(): sha256_file(bundle)}
    manual = all((root / f'runs/E3-A3/seed_{s}/evaluation_lock.json').exists() for s in SEEDS)
    per_seed, values, class_values, support, provenance, pools = [], {}, {}, {}, [], set()
    for condition in CONDITIONS + (('E3-A3',) if manual else ()):
        for seed in SEEDS:
            state = _resolve(root, condition, seed, owner_token)
            source, data, pool = state['checkpoint'], state['data'], state['pool']
            checkpoint = verify_lock(source, boundary=root)
            if (checkpoint['identity'] != state['identity']
                    or any(checkpoint['dependencies'].get(k) != v for k, v in state['dependencies'].items())
                    or not {'best_checkpoint.pt', 'last_checkpoint.pt', 'history.json',
                            'validation_at_best.json'} <= set(checkpoint['files'])):
                raise ValueError('checkpoint authority or dependency mismatch')
            history, best = _json(source.with_name('history.json')), _json(source.with_name('validation_at_best.json'))
            if ([r['epoch'] for r in history] != list(range(1, 21))
                    or any(not math.isfinite(r['macro_f1']) or not 0 <= r['macro_f1'] <= 1 for r in history)):
                raise ValueError('checkpoint requires twenty complete epochs')
            chosen = max(history, key=lambda r: (r['macro_f1'], -r['epoch']))
            if (best['epoch'] != chosen['epoch'] or best['macro_f1'] != chosen['macro_f1']
                    or best['checkpoint_sha256'] != checkpoint['files']['best_checkpoint.pt']):
                raise ValueError('checkpoint best selection mismatch')
            target = source.parent; path = target / 'evaluation_lock.json'
            lock = verify_lock(path, boundary=root); metadata = _json(target / 'evaluation_metadata.json')
            required = {'metrics.json', 'evaluation_metadata.json'}
            if (not required <= set(lock['files']) or lock['identity'] != state['identity']
                    or lock['dependencies'].get(source.relative_to(root).as_posix()) != sha256_file(source)
                    or metadata['run_id'] != state['run_id'] or metadata['selected_epoch'] != best['epoch']
                    or metadata['checkpoint_sha256'] != best['checkpoint_sha256']
                    or metadata['status'] != 'evaluation_completed'
                    or metadata['dependencies'] != lock['dependencies']):
                raise ValueError('evaluation checkpoint metadata/authority mismatch')
            data_lock = verify_lock(data, boundary=root)
            if (not {'val.csv', 'test.csv', 'class_groups.csv'} <= set(data_lock['files'])
                    or lock['dependencies'].get(data.relative_to(root).as_posix()) != sha256_file(data)
                    or metadata['class_groups_sha256'] != data_lock['files']['class_groups.csv']):
                raise ValueError('evaluation real manifest lineage mismatch')
            classes = _rows(data.with_name('class_groups.csv'))
            groups = {g: [int(r['class_id']) for r in classes if r['group'] == g]
                      for g in ('head', 'medium', 'extreme-tail')}
            recorded = _json(target / 'metrics.json')
            for split in ('val', 'test'):
                rows = sorted(_rows(data.with_name(split + '.csv')), key=lambda r: (int(r['class_id']), r['relative_path']))
                if any(r['split'] != split or r['is_synthetic'] != 'false' for r in rows):
                    raise ValueError('report requires locked real evaluation manifest')
                if metadata['coverage'][split] != dict(samples=len(rows), manifest_sha256=data_lock['files'][split + '.csv']):
                    raise ValueError('evaluation manifest coverage mismatch')
                logits = np.load(target / f'logits_{split}.npy', allow_pickle=False)
                exports, metrics = prediction_exports(rows, logits, groups, classes)
                for kind, content in exports.items():
                    name = f'{kind}_{split}.{"npy" if kind == "logits" else "csv"}'
                    if name not in lock['files'] or (target / name).read_bytes() != content:
                        raise ValueError('prediction recomputation mismatch')
                if recorded['validation' if split == 'val' else 'test'] != metrics:
                    raise ValueError('stored metrics differ from raw predictions')
                if split == 'val' and metrics['macro_f1'] != best['macro_f1']:
                    raise ValueError('validation differs from selected checkpoint')
                if split == 'val' and 'training_metrics.json' in checkpoint['files']:
                    if _json(target / 'training_metrics.json')['validation'] != metrics:
                        raise ValueError('validation differs from frozen training metrics')
                current = dict(classes=classes, manifest_sha256=data_lock['files'][split + '.csv'],
                    class_groups_sha256=data_lock['files']['class_groups.csv'], samples=len(rows),
                    supports=[r['support'] for r in metrics['per_class']], groups=metrics['groups'])
                # Group scores may differ; only supports and membership define comparison fairness.
                current['groups'] = {g: {k: v[k] for k in ('support', 'num_evaluable_classes')}
                                     for g, v in metrics['groups'].items()}
                if split in support and support[split] != current:
                    raise ValueError('evaluation support or manifest differs across conditions')
                support[split] = current
                scopes = {'overall': {k: metrics[k] for k in OVERALL}, **{
                    g: {k: v[k] for k in ('macro_f1', 'macro_recall')} for g, v in metrics['groups'].items()}}
                for scope, results in scopes.items():
                    for metric, value in results.items():
                        values.setdefault((condition, split, scope, metric), []).append(dict(seed=seed, value=value))
                        per_seed.append(dict(condition=condition, seed=seed, split=split, scope=scope, metric=metric,
                            value=value, selected_epoch=best['epoch'], checkpoint_sha256=best['checkpoint_sha256'],
                            support=metrics['support'] if scope == 'overall' else metrics['groups'][scope]['support'],
                            evaluated_classes=metrics['num_evaluable_classes'] if scope == 'overall'
                                else metrics['groups'][scope]['num_evaluable_classes'], source=state['identity']))
                for c, result in enumerate(metrics['per_class']):
                    for metric in ('f1', 'recall'):
                        class_values.setdefault((condition, split, c, metric), []).append(dict(seed=seed, value=result[metric]))
            deps[path.relative_to(root).as_posix()] = sha256_file(path)
            pool_lock = verify_lock(pool, boundary=root); pools.add(pool.relative_to(root).as_posix())
            provenance.append(dict(run_id=state['run_id'], evaluation_lock=path.relative_to(root).as_posix(),
                source_lock=source.relative_to(root).as_posix(),
                dependencies=state['dependencies'], selected_epoch=best['epoch'],
                evaluation_history=metadata.get('execution_history', []),
                training_exposure=dict(epochs=20, samples=sum(r.get('samples', 0) for r in history),
                    optimizer_steps=sum(r.get('optimizer_steps', 0) for r in history)),
                generation_exposure=generation_exposure(root, pool_lock)))
    aggregate = [dict(condition=c, split=s, scope=g, metric=m, seeds=records, **aggregate_seeds(records))
                 for (c, s, g, m), records in values.items()]
    per_class = []
    for (condition, split, country, metric), records in class_values.items():
        info = next(r for r in support[split]['classes'] if int(r['class_id']) == country)
        summary = aggregate_seeds(records)
        per_class.append(dict(condition=condition, split=split, **info, metric=metric,
            support=support[split]['supports'][country], **summary, display=format_aggregate(summary)))

    def comparison(aliases):
        result = []
        for alias, condition in aliases:
            for item in aggregate:
                if item['condition'] == condition and item['split'] == 'test':
                    scope = item['scope']; supported = support['test']
                    result.append(dict(alias=alias, condition=condition, scope=scope, metric=item['metric'],
                        evaluated_classes=sum(n > 0 for n in supported['supports']) if scope == 'overall'
                            else supported['groups'][scope]['num_evaluable_classes'],
                        real_support=supported['samples'] if scope == 'overall' else supported['groups'][scope]['support'],
                        display_percent=format_aggregate(item)))
        return csv_bytes(result, COMPARISON_FIELDS)

    official = [r for r in aggregate if r['condition'] in CONDITIONS]
    contents = {'aggregate_metrics.json': encoded(dict(results=official,
        supplementary_results=[r for r in aggregate if r['condition'] == 'E3-A3'], provenance=provenance)),
        'evaluation_support.json': encoded(support), 'textual_inversion_exposure.json': encoded(cost),
        'cross_variant_duplicates.json': encoded(cross_variant_duplicates(root, pools)),
        'main_comparison.csv': comparison([(c, c) for c in ('E0', 'E1E2', 'E3-A4-TI')]),
        'ablation_comparison.csv': comparison([('Base', 'E1E2'), ('A1', 'E3-A1'), ('A2', 'E3-A2'),
            ('A3-TI', 'E3-A3-TI'), ('A4-TI', 'E3-A4-TI')]),
        'supplementary_comparison.csv': comparison([('A3-manual', 'E3-A3')] if manual else [])}
    for prefix, subset in (('', CONDITIONS), ('supplementary_', ('E3-A3',))):
        for name, rows in (('per_seed_metrics', per_seed), ('per_class_comparison', per_class)):
            contents[prefix + name + '.csv'] = csv_bytes([r for r in rows if r['condition'] in subset], list(rows[0]))
    text = ['# A3-TI benchmark report', '',
        'RQ1: E0 versus E1E2. RQ2: E1E2 versus E3-A4-TI. Primary metric: supported-class Macro F1.',
        '18 official identities; 21 classifier executions = 3 validation-only seed-2027 tuning runs + 18 official runs.',
        'TI uses final embeddings after 1,000 fixed optimizer updates per country, without validation/test tuning.',
        'The added TI learning cost prevents a claim of equal total compute. seconds sums final-attempt durations only, a lower bound excluding interrupted attempts; peak memory is the maximum observed final-attempt peak.',
        'A2 to A3-TI jointly adds the existing Geo templates/baseline and TI; A4-TI uses the exact A3-TI pool with unchanged Mixup.',
        'A3-manual is supplementary only and never fills a missing official TI seed; E1-only is outside this matrix.',
        'Three-seed mean ± sample standard deviation uses unchanged metrics; unsupported classes remain N/A.', '',
        '| Condition | Test Macro F1 (%) |', '|---|---|']
    text.extend(f'| {r["condition"]} | {format_aggregate(r)} |' for r in official
                if r['split'] == 'test' and r['scope'] == 'overall' and r['metric'] == 'macro_f1')
    text += ['', 'Raw per-seed, per-class, support, aggregate, main/ablation/supplementary tables and learning/generation exposure are retained alongside this report.',
        'Fixed real splits, shared initialization and reference/mining identities remain unchanged. Few-shot support and three-seed variability limit conclusions; no additional classifier metrics or significance claims are introduced.',
        'Tuning checkpoints are never tested or promoted; reporting neither trains models nor authorizes cancelled E3 classifier submissions.']
    for item in provenance:
        directory = item['evaluation_lock'].removesuffix('evaluation_lock.json')
        text.append(f'- {item["run_id"]}: [validation confusion](../../{directory}confusion_matrix_val.csv), [test confusion](../../{directory}confusion_matrix_test.csv).')
    contents['final_report.md'] = ('\n'.join(text) + '\n').encode()
    return publish_records(root, 'reports/A3-TI', 'benchmark-report:A3-TI', contents, deps,
                           owner_token=owner_token, lock_name='report_lock.json')
