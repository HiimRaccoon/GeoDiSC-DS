"""Observed allocation costs for this graph only."""
import subprocess
from pathlib import Path

from .common import atomic_json, read_json


def collect(out, previous_roots=()):
    graph = read_json(out / 'dispatch/graph.json')
    jobs = list(graph.values())
    roots = [out] + [Path(p) for p in previous_roots]
    for previous in roots[1:]:
        jobs.extend(read_json(previous / 'dispatch/graph.json').values())
    jobs = list(dict.fromkeys(jobs))
    command = ['sacct', '-X', '-n', '-P', '-j', ','.join(jobs),
               '--format=JobID,State,ElapsedRaw,AllocTRES,Start,End']
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    if result.returncode:
        atomic_json(out / 'report/accounting.json', {'status': 'unavailable', 'stderr': result.stderr})
        return
    rows, total_gpu_hours = [], 0.
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        job, state, seconds, tres, start, end, *_ = line.split('|')
        if not any(job == expected or job.startswith(expected + '_') for expected in jobs):
            raise ValueError('unexpected accounting job')
        resources = dict(item.split('=', 1) for item in tres.split(',') if '=' in item)
        gpus = int(resources.get('gres/gpu', '0'))
        hours = int(seconds) * gpus / 3600
        total_gpu_hours += hours
        rows.append({'job_id': job, 'state': state, 'elapsed_seconds': int(seconds),
                     'alloc_tres': tres, 'start': start, 'end': end, 'gpu_hours': hours})
    size = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    atomic_json(out / 'report/accounting.json', {'status': 'observed', 'allocations': rows,
                'allocated_gpu_hours': total_gpu_hours, 'artifact_bytes': size,
                'attempts': [read_json(p) for root in roots for p in sorted((root / 'attempts').glob('*.json'))]})
