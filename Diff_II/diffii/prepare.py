"""Freeze shared inputs without changing the existing benchmark."""
import shutil
import time
from collections import Counter

from .common import (atomic_json, complete, context, inside, read_csv, read_json,
                     sha, source_path, train_inputs, write_csv)


def run(deployment):
    started = time.monotonic()
    p, c, out = context(deployment)
    shared = __import__('pathlib').Path(p['shared_artifacts'])
    target = out / 'inputs'
    target.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in ['train.csv', 'val.csv', 'test.csv', 'class_groups.csv']:
        source = shared / 'splits' / name
        expected = read_json(shared / 'splits/lock.json')['files'][name]
        if sha(source) != expected:
            raise ValueError('shared split hash mismatch')
        destination = target / name
        if destination.exists() and sha(destination) != expected:
            raise ValueError('frozen input differs')
        shutil.copyfile(source, destination)
        files[name] = expected
    split_rows = [read_csv(target / (s + '.csv')) for s in ['train', 'val', 'test']]
    for field in ['image_id', 'decoded_pixel_sha256', 'duplicate_group_id']:
        sets = [{r[field] for r in rows} for rows in split_rows]
        if any(sets[a] & sets[b] for a, b in [(0, 1), (0, 2), (1, 2)]):
            raise ValueError('split leakage')
    atomic_json(target / 'lock.json', {'files': files})
    rows, groups, index = train_inputs(p, out)
    assert [len(x) for x in split_rows] == [39978, 5007, 5012]
    # Verify all real train contents once. Concept/generation also verify on access.
    for row in rows:
        source_path(p, row)
    e1_lock = read_json(shared / 'augmentation/E1/lock.json')
    e1_path = shared / 'augmentation/E1/manifest.csv'
    if sha(e1_path) != e1_lock['files']['manifest.csv']:
        raise ValueError('E1 manifest hash mismatch')
    e1 = read_csv(e1_path)
    counts = Counter(int(r['class_id']) for r in e1)
    ntrain = {int(g['class_id']): int(g['n_train']) for g in groups}
    train_by_id = {r['image_id']: r for r in rows}
    for row in e1:
        label = int(row['class_id'])
        source = train_by_id.get(row['source_id'])
        if source is None or int(source['class_id']) != label or not 20 <= ntrain[label] < 100:
            raise ValueError('invalid E1 source or class')
        if counts[label] != 100 - ntrain[label]:
            raise ValueError('E1 budget mismatch')
        image = inside(shared, row['relative_path'])
        if sha(image) != row['sha256'] or e1_lock['files'].get(str(image.relative_to(e1_path.parent))) != row['sha256']:
            raise ValueError('E1 content changed')
    assert len(e1) == 1513
    write_csv(target / 'e1.csv', e1)
    for seed in c['seeds']:
        source = shared / f'initializations/seed_{seed}/initial_state.pt'
        lock = read_json(source.parent / 'lock.json')
        if sha(source) != lock['files']['initial_state.pt']:
            raise ValueError('initialization hash mismatch')
        destination = target / f'initial_{seed}.pt'
        if not destination.exists():
            destination.symlink_to(source.resolve())
        files[destination.name] = sha(destination)
    # Validate the pinned snapshot and share it read-only instead of duplicating GBs.
    source = shared / 'models/sd15'
    model_info = read_json(source / 'model.json')
    if model_info['revision'] != c['sd_revision']:
        raise ValueError('SD revision differs from approved configuration')
    model_lock = read_json(source / 'lock.json')
    for name, digest in model_lock['files'].items():
        if not name.startswith('snapshot/'):
            continue
        origin = source / name
        if sha(origin) != digest:
            raise ValueError('SD snapshot differs')
    destination = out / 'model'
    if destination.is_symlink():
        if destination.resolve() != (source / 'snapshot').resolve():
            raise ValueError('unexpected shared SD snapshot link')
    elif destination.exists():
        raise ValueError('model destination must be a fresh read-only reference')
    else:
        destination.symlink_to((source / 'snapshot').resolve(), target_is_directory=True)
    files['e1.csv'] = sha(target / 'e1.csv')
    atomic_json(target / 'lock.json', {'files': files, 'split_lock_sha256': sha(shared / 'splits/lock.json'),
                                     'e1_lock_sha256': sha(shared / 'augmentation/E1/lock.json'),
                                     'sd_lock_sha256': sha(source / 'lock.json')})
    stats = {'train': len(rows), 'classes': len(groups), 'circle_classes': sum(2 <= len(v) < 20 for v in index.values()),
             'gaussian_classes': sum(len(v) == 1 for v in index.values()),
             'synthetic': sum(4 * len(v) for v in index.values() if len(v) < 20),
             'total_train': len(rows) + len(e1) + sum(4 * len(v) for v in index.values() if len(v) < 20)}
    assert stats['synthetic'] == 916 and stats['total_train'] == 42407
    atomic_json(target / 'statistics.json', stats)
    complete(out, 'prepare', started, [target / 'lock.json', target / 'statistics.json'])
