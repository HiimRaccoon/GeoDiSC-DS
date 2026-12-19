"""Bound configuration, atomic artifacts and train-only inputs."""
import csv
import hashlib
import json
import os
import time
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    os.replace(temp, path)


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def inside(root, relative):
    root = Path(root).resolve()
    result = (root / relative).resolve()
    if not result.is_relative_to(root):
        raise ValueError('path escapes declared root')
    return result


def context(deployment):
    private = read_json(deployment)
    config_path = Path(__file__).resolve().parents[1] / 'configs/diffii.json'
    config = read_json(config_path)
    out = Path(private['output_root']).resolve()
    out.mkdir(parents=True, exist_ok=True)
    binding = out / 'binding.json'
    code = {str(p.relative_to(config_path.parents[1])): sha(p)
            for pattern in ['diffii/*.py', 'scripts/*.py', 'scripts/*.sbatch', 'configs/*.json']
            for p in sorted(config_path.parents[1].glob(pattern))}
    value = {'configuration_sha256': sha(config_path), 'code': code,
             'deployment_sha256': sha(deployment)}
    if binding.exists() and read_json(binding) != value:
        raise ValueError('source/config/deployment changed for existing output namespace')
    if not binding.exists():
        atomic_json(binding, value)
    return private, config, out


def train_inputs(private, out):
    rows = read_csv(out / 'inputs/train.csv')
    groups = read_csv(out / 'inputs/class_groups.csv')
    if len(rows) != 39978 or len(groups) != 124:
        raise ValueError('unexpected train membership')
    index = {int(g['class_id']): [] for g in groups}
    for r in rows:
        if r['split'] != 'train' or r['is_synthetic'] != 'false':
            raise ValueError('concept/generation input must be real train')
        index[int(r['class_id'])].append(r)
    for g in groups:
        if len(index[int(g['class_id'])]) != int(g['n_train']):
            raise ValueError('class count mismatch')
    lock = read_json(out / 'inputs/lock.json')
    for name in ['train.csv', 'class_groups.csv']:
        if sha(out / 'inputs' / name) != lock['files'][name]:
            raise ValueError('train input changed')
    return rows, groups, index


def source_path(private, row):
    path = inside(private['dataset_root'], row['relative_path'])
    if sha(path) != row['sha256']:
        raise ValueError('source content changed')
    return path


def save_tensor(path, value):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temp)
    os.replace(temp, path)


def complete(out, stage, started, files):
    import torch
    value = {'stage': stage, 'elapsed_seconds': time.monotonic() - started,
             'job_id': os.environ.get('SLURM_JOB_ID'),
             'array_task_id': os.environ.get('SLURM_ARRAY_TASK_ID'),
             'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
             'peak_vram_bytes': torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
             'files': {str(Path(f).relative_to(out)): sha(f) for f in files}}
    atomic_json(out / (stage + '.completed.json'), value)
    return value


def require_complete(out, stage):
    marker = out / (stage + '.completed.json')
    record = read_json(marker)
    for name, digest in record['files'].items():
        if sha(inside(out, name)) != digest:
            raise ValueError('completed stage content changed: ' + stage)
    return record
