"""Submit one idempotent production dependency graph from a private site config."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diffii.common import atomic_json, context, read_json, sha

parser = argparse.ArgumentParser()
parser.add_argument('--deployment', required=True)
args = parser.parse_args()
private, config, out = context(args.deployment)
root = Path(__file__).resolve().parents[1]
site = private['slurm']
receipts = out / 'dispatch'
receipts.mkdir(exist_ok=True)
environment = os.environ.copy()
environment['DIFFII_PYTHON'] = private['python']
environment['DIFFII_DEPLOYMENT'] = str(Path(args.deployment).resolve())
environment['HF_HUB_OFFLINE'] = '1'
environment['TRANSFORMERS_OFFLINE'] = '1'
jobs = {}


def submit(stage, profile, dependencies=None, array=False):
    name = f'diffii-{private["run_id"]}-{stage}'
    receipt = receipts / (stage + '.json')
    intent = receipts / (stage + '.intent.json')
    if receipt.exists():
        prior = read_json(receipt)
        if prior['deployment_sha256'] != sha(args.deployment):
            raise ValueError('dispatch deployment changed')
        jobs[stage] = prior['job_id']
        return
    if intent.exists():
        # Never repeat sbatch after an uncertain outcome.
        raise RuntimeError('Uncertain earlier submission for ' + stage +
                           '. Reconcile job name ' + name + ' with squeue/sacct and save receipt first.')
    resources = site['profiles'][profile]
    command = ['sbatch', '--parsable', '--ntasks=1', '--job-name=' + name,
               '--account=' + site['account'], '--partition=' + site['partition'],
               '--qos=' + resources['qos'], '--cpus-per-task=' + str(resources['cpus']),
               '--mem=' + resources['memory'], '--time=' + site['walltime'],
               '--chdir=' + str(root), '--export=ALL',
               '--output=' + str(receipts / (stage + '-%A_%a.out')),
               '--error=' + str(receipts / (stage + '-%A_%a.err'))]
    if resources.get('gres'):
        command.append('--gres=' + resources['gres'])
    if array:
        command.append('--array=0-2%3')
    if dependencies:
        command.append('--dependency=' + dependencies)
    command += [str(root / 'scripts/worker.sbatch'), stage]
    atomic_json(intent, {'argv': command, 'deployment_sha256': sha(args.deployment)})
    result = subprocess.run(command, env=environment, text=True, capture_output=True, timeout=90)
    if result.returncode:
        raise RuntimeError('sbatch failed; reconcile before retry: ' + result.stderr)
    job_id = result.stdout.strip().split(';')[0]
    if not job_id.isdigit():
        raise RuntimeError('ambiguous sbatch reply; reconcile before retry')
    atomic_json(receipt, {'argv': command, 'job_id': job_id, 'deployment_sha256': sha(args.deployment)})
    jobs[stage] = job_id
    print(stage, job_id, flush=True)


submit('prepare', 'cpu')
submit('concept', 'diffusion', 'afterok:' + jobs['prepare'])
submit('caption', 'diffusion', 'afterok:' + jobs['prepare'])
submit('invert', 'diffusion', 'afterok:' + jobs['concept'])
submit('generate', 'diffusion', 'afterok:' + jobs['invert'] + ':' + jobs['caption'])
submit('pool', 'cpu', 'afterok:' + jobs['generate'])
submit('train', 'training', 'afterok:' + jobs['pool'], array=True)
submit('evaluate', 'inference', 'aftercorr:' + jobs['train'], array=True)
submit('report', 'cpu', 'afterok:' + jobs['evaluate'])
atomic_json(receipts / 'graph.json', jobs)
