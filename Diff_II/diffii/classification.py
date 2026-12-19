"""Independent classifier orchestration using the frozen common training core."""
import json
import os
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .common import (atomic_json, complete, context, inside, read_csv, read_json,
                     require_complete, save_tensor, sha, train_inputs)
from .images import classifier_geometry, decode, decoded_pixel_sha256, normalize_classifier
from .metrics import compute_metrics
from .training_core import (_require_classifier_runtime, train_epochs)


def groups_for(class_rows):
    ranges = {'head': (100, 1000000), 'medium': (20, 99), 'extreme-tail': (1, 19),
              'n_train_1': (1, 1), 'n_train_2_4': (2, 4),
              'n_train_5_9': (5, 9), 'n_train_10_19': (10, 19),
              'tail_ge_2': (2, 19)}
    return {name: [int(g['class_id']) for g in class_rows if lo <= int(g['n_train']) <= hi]
            for name, (lo, hi) in ranges.items()}


class Images(Dataset):
    def __init__(self, records, *, metadata=False):
        self.records = records
        self.metadata = metadata
        ids = [r['image_id'] for r in records]
        if len(ids) != len(set(ids)):
            raise ValueError('duplicate classifier sample')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        row = self.records[i]
        if sha(row['path']) != row['sha256']:
            raise ValueError('classifier image content changed')
        if row.get('decoded_pixel_sha256') and decoded_pixel_sha256(row['path']) != row['decoded_pixel_sha256']:
            raise ValueError('classifier pixel identity changed')
        x = normalize_classifier(classifier_geometry(decode(row['path'])))
        label = int(row['class_id'])
        if self.metadata:
            return {'images': x, 'labels': label, 'image_id': row['image_id']}
        return x, label


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)


def loader(dataset, *, shuffle=False, generator=None):
    return DataLoader(dataset, batch_size=128, num_workers=4, pin_memory=True,
                      persistent_workers=False, prefetch_factor=2, drop_last=False,
                      worker_init_fn=seed_worker, shuffle=shuffle, generator=generator)


def model_from_initial(out, seed):
    from torchvision.models import efficientnet_b0
    # Match build_classifier RNG advancement through original 1000-way construction
    # and the subsequent 124-way head before restoring the shared state.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = efficientnet_b0(weights=None)
        model.classifier = torch.nn.Sequential(torch.nn.Dropout(.2), torch.nn.Linear(1280, 124))
    initial = out / f'inputs/initial_{seed}.pt'
    if sha(initial) != read_json(out / 'inputs/lock.json')['files'][initial.name]:
        raise ValueError('shared initialization changed')
    model.load_state_dict(torch.load(initial, map_location='cpu', weights_only=True), strict=True)
    return model.float()


def real_records(p, out, split):
    path = out / f'inputs/{split}.csv'
    lock = read_json(out / 'inputs/lock.json')
    if sha(path) != lock['files'][path.name]:
        raise ValueError('split manifest changed')
    rows = read_csv(path)
    if any(r['split'] != split or r['is_synthetic'] != 'false' for r in rows):
        raise ValueError('invalid classifier split')
    return [{**r, 'path': str(inside(p['dataset_root'], r['relative_path']))} for r in rows]


def prepare_pool(deployment):
    started = time.monotonic()
    p, c, out = context(deployment)
    require_complete(out, 'generate')
    _, class_rows, _ = train_inputs(p, out)
    records = real_records(p, out, 'train')
    e1_file = out / 'inputs/e1.csv'
    if sha(e1_file) != read_json(out / 'inputs/lock.json')['files']['e1.csv']:
        raise ValueError('E1 manifest changed')
    records += [{**r, 'path': str(inside(p['shared_artifacts'], r['relative_path']))}
                for r in read_csv(e1_file)]
    synthetic = read_json(out / 'synthetic/manifest.json')
    records += [{**r, 'path': str(inside(out, r['relative_path']))} for r in synthetic]
    records.sort(key=lambda r: (int(r['class_id']), r['image_id']))
    assert len(records) == 42407 and len({r['image_id'] for r in records}) == 42407
    counts = Counter(int(r['class_id']) for r in records)
    for g in class_rows:
        n = int(g['n_train'])
        assert counts[int(g['class_id'])] == (5 * n if n < 20 else 100 if n < 100 else n)
    manifest = out / 'pool/train.json'
    atomic_json(manifest, records)
    complete(out, 'pool', started, [manifest])


def train(deployment, seed):
    started = time.monotonic()
    p, c, out = context(deployment)
    if seed not in c['seeds']:
        raise ValueError('unsupported seed')
    _require_classifier_runtime(seed)
    require_complete(out, 'pool')
    _, class_rows, _ = train_inputs(p, out)
    records = read_json(out / 'pool/train.json')
    train_set = Images(records, metadata=True)
    val_set = Images(real_records(p, out, 'val'))
    generator = torch.Generator().manual_seed(seed)
    train_loader = loader(train_set, shuffle=True, generator=generator)
    val_loader = loader(val_set)
    model = model_from_initial(out, seed)
    target = out / f'runs/seed_{seed}'
    identity = sha(out / 'binding.json') + ':' + sha(out / 'pool/train.json') + ':' + str(seed)
    def on_epoch(epoch):
        print(f'seed {seed} completed epoch {epoch}/20', flush=True)
    state = train_epochs(model, train_loader, val_loader, groups_for(class_rows), generator, target,
                         identity=identity, device='cuda', on_epoch=on_epoch)
    atomic_json(target / 'history.json', state['history'])
    best = target / 'best_checkpoint.pt'
    atomic_json(target / 'validation_at_best.json', {'epoch': state['best_epoch'],
                'macro_f1': state['best_score'], 'metrics': state['best_metrics'], 'checkpoint_sha256': sha(best)})
    complete(out, f'runs/seed_{seed}/train', started,
             [best, target / 'last_checkpoint.pt', target / 'history.json', target / 'validation_at_best.json'])


@torch.inference_mode()
def evaluate(deployment, seed):
    started = time.monotonic()
    p, c, out = context(deployment)
    _require_classifier_runtime(seed)
    require_complete(out, f'runs/seed_{seed}/train')
    target = out / f'runs/seed_{seed}'
    if (target / 'evaluation_lock.json').exists():
        lock = read_json(target / 'evaluation_lock.json')
        for name, digest in lock['files'].items():
            if sha(target / name) != digest:
                raise ValueError('evaluation evidence changed')
        complete(out, f'runs/seed_{seed}/evaluate', started,
                 [target / 'evaluation_lock.json', target / 'metrics.json', target / 'predictions.pt'])
        return
    _, class_rows, _ = train_inputs(p, out)
    groups = groups_for(class_rows)
    records = real_records(p, out, 'test')
    test_loader = loader(Images(records))
    best = read_json(target / 'validation_at_best.json')
    checkpoint = torch.load(target / 'best_checkpoint.pt', map_location='cpu', weights_only=True)
    model = model_from_initial(out, seed)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.to('cuda').eval()
    scores, labels = [], []
    for x, y in test_loader:
        scores.append(model(x.to(device='cuda', dtype=torch.float32)).cpu())
        labels.append(y)
    scores = torch.cat(scores)
    labels = torch.cat(labels)
    assert len(labels) == 5012
    metrics = compute_metrics(labels, scores, groups)
    atomic_json(target / 'metrics.json', {'seed': seed, 'selected_epoch': best['epoch'],
                                         'split': 'test', **metrics})
    save_tensor(target / 'predictions.pt', {'image_ids': [r['image_id'] for r in records],
                                          'labels': labels, 'logits': scores})
    atomic_json(target / 'evaluation_lock.json',
                {'seed': seed, 'checkpoint_sha256': sha(target / 'best_checkpoint.pt'),
                 'files': {name: sha(target / name) for name in ['metrics.json', 'predictions.pt']}})
    complete(out, f'runs/seed_{seed}/evaluate', started,
             [target / 'evaluation_lock.json', target / 'metrics.json', target / 'predictions.pt'])


def report(deployment):
    private, c, out = context(deployment)
    records = []
    for seed in c['seeds']:
        require_complete(out, f'runs/seed_{seed}/evaluate')
        records.append(read_json(out / f'runs/seed_{seed}/metrics.json'))
    values = {'tail_macro_f1': [r['groups']['extreme-tail']['macro_f1'] for r in records],
              'accuracy': [r['top1_accuracy'] for r in records],
              'macro_f1': [r['macro_f1'] for r in records]}
    for name in ['head', 'medium', 'n_train_1', 'n_train_2_4', 'n_train_5_9', 'n_train_10_19', 'tail_ge_2']:
        values[name + '_macro_f1'] = [r['groups'][name]['macro_f1'] for r in records]
    summary = {name: {'per_seed_percent': dict(zip(c['seeds'], [v * 100 for v in xs])),
                      'mean_percent': statistics.mean(xs) * 100, 'sample_std_percent': statistics.stdev(xs) * 100}
               for name, xs in values.items()}
    # Report observed per-stage resource measurements. Slurm accounting may be
    # attached later, including retries, rather than inferred from wall-clock time.
    costs = {str(p.relative_to(out)): read_json(p) for p in sorted(out.rglob('*.completed.json'))}
    atomic_json(out / 'report/summary.json', {'seeds': c['seeds'], 'primary': 'tail_macro_f1',
                'metrics': summary, 'costs': costs, 'comparisons': 'deferred by user'})
    lines = ['# Diff-II GeoGuessr test results', '', '| Metric (%) | Mean | Sample SD |', '|---|---:|---:|']
    lines += [f'| {name} | {v["mean_percent"]:.4f} | {v["sample_std_percent"]:.4f} |' for name, v in summary.items()]
    (out / 'report/results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    from .accounting import collect
    collect(out, private.get('previous_output_roots', []))
