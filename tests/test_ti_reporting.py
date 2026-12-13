"""TI reports consume locked predictions without replacing historical report files."""
import csv
import hashlib
import io
import json

import numpy as np
import pytest

from geobench.artifacts import publish_records, sha256_file, verify_lock
from geobench.bindings import encoded
from geobench.evaluation import csv_bytes, prediction_exports


CONDITIONS = ('E0', 'E1E2', 'E3-A1', 'E3-A2', 'E3-A3-TI', 'E3-A4-TI')
SEEDS = (42, 123, 2026)


def fixture(root, monkeypatch, *, manual=0, different_support=False):
    from experiments import ti_reporting as m

    def publish(relative, identity, files, deps=None, name='lock.json'):
        return publish_records(root, relative, identity, files, deps or {},
                               owner_token='fixture', lock_name=name)

    classes = [dict(class_id=str(c), class_name=f'Country{c}', group='extreme-tail',
                    n_original='2', n_train='1', singleton='false') for c in range(124)]
    rows = [dict(image_id=f'real{c}', relative_path=f'{c}.jpg', class_id=str(c),
                 split='val', is_synthetic='false') for c in (0, 1)]
    data = publish('splits', 'common-data:fixture', {
        'val.csv': csv_bytes(rows, list(rows[0])),
        'test.csv': csv_bytes([{**r, 'split': 'test'} for r in rows], list(rows[0])),
        'class_groups.csv': csv_bytes(classes, list(classes[0]))})
    bundle = publish('augmentation/E3/TI/bundle', 'geo-ti-bundle:v1', {
        'bundle.json': encoded(dict(countries=[0], training=[dict(class_id=0,
            completed_steps=1000, exposures={'real0': 4000}, seconds=2.5,
            peak_memory_bytes=4096)]))})
    pools = {}
    for condition in CONDITIONS + ('E3-A3',):
        canonical = 'E3-A3-TI' if condition == 'E3-A4-TI' else condition
        if canonical not in pools:
            pools[canonical] = publish(f'pools/{canonical}', f'pool:{canonical}',
                {'manifest.csv': b'image_id,class_id,sample_type,sha256,decoded_pixel_sha256\n'},
                name='pool_lock.json')
        pools[condition] = pools[canonical]
    states = {}
    for condition in CONDITIONS + (('E3-A3',) if manual else ()):
        for seed in SEEDS[:manual] if condition == 'E3-A3' else SEEDS:
            current_rows, current_data = rows, data
            if different_support and condition == 'E3-A4-TI' and seed == 2026:
                current_rows = rows[:1]
                current_data = publish('other-splits', 'common-data:other', {
                    'val.csv': csv_bytes(current_rows, list(rows[0])),
                    'test.csv': csv_bytes([{**r, 'split': 'test'} for r in current_rows], list(rows[0])),
                    'class_groups.csv': csv_bytes(classes, list(classes[0]))})
            relative = f'runs/{condition}/seed_{seed}'
            run_id, identity = f'{condition}/{seed}', f'fixture:{condition}:{seed}'
            cp_deps = {current_data.relative_to(root).as_posix(): sha256_file(current_data),
                       pools[condition].relative_to(root).as_posix(): sha256_file(pools[condition])}
            history = [dict(epoch=i, macro_f1=1.0, samples=2, optimizer_steps=1) for i in range(1, 21)]
            best_hash = hashlib.sha256(b'checkpoint').hexdigest()
            checkpoint = publish(relative, identity, {'best_checkpoint.pt': b'checkpoint',
                'last_checkpoint.pt': b'last', 'history.json': encoded(history),
                'validation_at_best.json': encoded(dict(epoch=1, macro_f1=1.0,
                    checkpoint_sha256=best_hash))}, cp_deps, 'checkpoint_lock.json')
            scores = np.zeros((len(current_rows), 124), dtype=np.float32)
            scores[np.arange(len(current_rows)), np.arange(len(current_rows))] = 1
            groups = {'head': [], 'medium': [], 'extreme-tail': list(range(124))}
            contents, results, coverage = {}, {}, {}
            for split in ('val', 'test'):
                split_rows = [{**r, 'split': split} for r in current_rows]
                exports, metrics = prediction_exports(split_rows, scores, groups, classes)
                for kind, content in exports.items():
                    contents[f'{kind}_{split}.{"npy" if kind == "logits" else "csv"}'] = content
                results['validation' if split == 'val' else 'test'] = metrics
                coverage[split] = dict(samples=len(current_rows),
                    manifest_sha256=sha256_file(current_data.with_name(split + '.csv')))
            eval_deps = {**cp_deps, checkpoint.relative_to(root).as_posix(): sha256_file(checkpoint)}
            contents.update({'metrics.json': encoded(results), 'evaluation_metadata.json': encoded(dict(
                run_id=run_id, checkpoint_sha256=best_hash, selected_epoch=1,
                coverage=coverage, status='evaluation_completed', dependencies=eval_deps,
                class_groups_sha256=sha256_file(current_data.with_name('class_groups.csv'))))})
            publish(relative, identity, contents, eval_deps, 'evaluation_lock.json')
            states[condition, seed] = dict(run_id=run_id, checkpoint=checkpoint,
                identity=identity, dependencies=cp_deps, data=current_data, pool=pools[condition])
    monkeypatch.setattr(m, '_resolve', lambda root, condition, seed, owner_token: states[condition, seed])
    return m


def csv_rows(path):
    return list(csv.DictReader(io.StringIO(path.read_text(encoding='utf-8'))))


@pytest.mark.parametrize('manual', [0, 2, 3])
def test_report_keeps_ti_official_manual_supplementary_and_legacy_files(tmp_path, monkeypatch, manual):
    m = fixture(tmp_path, monkeypatch, manual=manual)
    legacy = tmp_path / 'reports/final_report.md'; legacy.parent.mkdir(); legacy.write_bytes(b'legacy report')
    lock = m.report(tmp_path, owner_token='fixture')
    assert lock == tmp_path / 'reports/A3-TI/report_lock.json'
    assert verify_lock(lock, boundary=tmp_path)['identity'] == 'benchmark-report:A3-TI'
    assert legacy.read_bytes() == b'legacy report'
    main, ablation = csv_rows(lock.parent / 'main_comparison.csv'), csv_rows(lock.parent / 'ablation_comparison.csv')
    assert {r['condition'] for r in main} == {'E0', 'E1E2', 'E3-A4-TI'}
    assert {r['condition'] for r in ablation if r['alias'] == 'Base'} == {'E1E2'}
    assert {r['alias'] for r in ablation} == {'Base', 'A1', 'A2', 'A3-TI', 'A4-TI'}
    assert all(r['display_percent'] == '100.00 ± 0.00' for r in main if r['scope'] == 'overall')
    aggregate = json.loads((lock.parent / 'aggregate_metrics.json').read_text())
    assert {r['condition'] for r in aggregate['results']} == set(CONDITIONS)
    per_class = csv_rows(lock.parent / 'per_class_comparison.csv')
    assert len(per_class) == 6 * 2 * 124 * 2
    assert any(r['class_id'] == '123' and r['mean'] == '' for r in per_class)
    assert {r['condition'] for r in csv_rows(lock.parent / 'per_seed_metrics.csv')} == set(CONDITIONS)
    supplementary = csv_rows(lock.parent / 'supplementary_comparison.csv')
    assert {r['alias'] for r in supplementary} == ({'A3-manual'} if manual == 3 else set())
    cost = json.loads((lock.parent / 'textual_inversion_exposure.json').read_text())
    assert cost['optimizer_updates'] == 1000 and cost['image_presentations'] == 4000
    assert cost['seconds'] == 2.5 and cost['peak_memory_bytes'] == 4096
    assert cost['seconds_scope'] == 'sum_of_final_attempt_durations_lower_bound_excludes_interrupted_attempts'
    text = (lock.parent / 'final_report.md').read_text(encoding='utf-8')
    assert 'equal total compute' in text and '1,000' in text and 'test' in text
    assert m.report(tmp_path, owner_token='fixture') == lock


@pytest.mark.parametrize('corruption', ['missing-ti-seed', 'prediction', 'metrics', 'authority',
                                       'metadata', 'best-selection', 'short-history', 'nonfinal-token'])
def test_report_rejects_missing_or_resigned_inconsistent_evidence(tmp_path, monkeypatch, corruption):
    m = fixture(tmp_path, monkeypatch, manual=3)
    target = tmp_path / 'runs/E3-A3-TI/seed_42'
    lock = target / 'evaluation_lock.json'
    if corruption == 'missing-ti-seed':
        lock.unlink()
    elif corruption == 'nonfinal-token':
        path = tmp_path / 'augmentation/E3/TI/bundle/bundle.json'
        value = json.loads(path.read_text()); value['training'][0]['completed_steps'] = 999
        path.write_bytes(encoded(value)); sign = path.with_name('lock.json')
        record = json.loads(sign.read_text()); record['files'][path.name] = sha256_file(path)
        sign.write_bytes(encoded(record))
    elif corruption in ('short-history', 'best-selection'):
        path = target / ('history.json' if corruption == 'short-history' else 'validation_at_best.json')
        value = json.loads(path.read_text())
        if corruption == 'short-history': value.pop()
        else: value['epoch'] = 2
        path.write_bytes(encoded(value)); sign = target / 'checkpoint_lock.json'
        record = json.loads(sign.read_text()); record['files'][path.name] = sha256_file(path)
        sign.write_bytes(encoded(record))
        record = json.loads(lock.read_text()); record['dependencies'][sign.relative_to(tmp_path).as_posix()] = sha256_file(sign)
        lock.write_bytes(encoded(record))
    else:
        record = json.loads(lock.read_text())
        if corruption == 'authority':
            record['dependencies'].pop('runs/E3-A3-TI/seed_42/checkpoint_lock.json')
        else:
            path = target / {'prediction': 'predictions_test.csv', 'metrics': 'metrics.json',
                             'metadata': 'evaluation_metadata.json'}[corruption]
            if corruption == 'prediction':
                values = csv_rows(path); values[0]['true_class_id'] = '123'
                path.write_bytes(csv_bytes(values, list(values[0])))
            else:
                value = json.loads(path.read_text())
                if corruption == 'metrics': value['test']['macro_f1'] = 0.5
                else: value['run_id'] = 'E3-A3/42'
                path.write_bytes(encoded(value))
            record['files'][path.name] = sha256_file(path)
        lock.write_bytes(encoded(record))
    with pytest.raises((ValueError, FileNotFoundError)):
        m.report(tmp_path, owner_token='fixture')
    assert not (tmp_path / 'reports/A3-TI/report_lock.json').exists()


def test_report_requires_the_same_locked_real_support_across_conditions(tmp_path, monkeypatch):
    m = fixture(tmp_path, monkeypatch, different_support=True)
    with pytest.raises(ValueError, match='support|manifest'):
        m.report(tmp_path, owner_token='fixture')
