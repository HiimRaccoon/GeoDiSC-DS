import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument('stage', choices=['prepare', 'concept', 'caption', 'invert', 'generate', 'pool', 'train', 'evaluate', 'report'])
parser.add_argument('--deployment', required=True)
parser.add_argument('--seed', type=int)
args = parser.parse_args()
import time
from pathlib import Path
from .common import atomic_json, read_json

started = time.monotonic()
output = Path(read_json(args.deployment)['output_root'])
attempt_file = output / 'attempts' / f'{args.stage}-{args.seed}-{os.environ.get("SLURM_JOB_ID", "local")}-{time.time_ns()}.json'
attempt = {'stage': args.stage, 'seed': args.seed, 'job_id': os.environ.get('SLURM_JOB_ID'),
           'array_job_id': os.environ.get('SLURM_ARRAY_JOB_ID'), 'state': 'started'}
atomic_json(attempt_file, attempt)
try:
    if args.stage in ['train', 'evaluate']:
        from . import classification
        getattr(classification, args.stage)(args.deployment, args.seed)
    elif args.stage in ['pool', 'report']:
        from . import classification
        getattr(classification, 'prepare_pool' if args.stage == 'pool' else 'report')(args.deployment)
    elif args.stage in ['invert', 'generate']:
        from . import generate
        getattr(generate, args.stage)(args.deployment)
    else:
        from importlib import import_module
        import_module('.' + args.stage, __package__).run(args.deployment)
    attempt['state'] = 'completed'
finally:
    attempt['elapsed_seconds'] = time.monotonic() - started
    if attempt['state'] != 'completed':
        attempt['state'] = 'failed'
    atomic_json(attempt_file, attempt)
