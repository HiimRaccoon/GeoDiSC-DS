"""Frozen Slurm arrays, verified execution and explicit submission records."""
import json
import hashlib
import os
from pathlib import Path
import re
import subprocess
import uuid
import math
from .artifacts import _inside, _ownership, active_writer, publish_records, sha256_file, verify_lock
from .bindings import encoded
from .preflight import validate_profile

COMMANDS={'prepare-data','generate-e1','generate-e2','generate-e3','mine-confusers','initialize','train','train-tuning',
          'prepare-tuning','select-tuning','prepare-run','freeze-selected-pool','evaluate','report','preflight',
          'probe-gpu','freeze-runtime','freeze-specs','audit-prompts'}
SCIENTIFIC_COMMANDS={'generate-e1','generate-e2','generate-e3','mine-confusers','train','train-tuning','evaluate',
                     'select-tuning','freeze-selected-pool','report'}
FILE_ARGUMENTS={'--descriptor','--profile','--evidence'}


def _file_arguments(argv):
    for index,value in enumerate(argv):
        option,separator,combined=value.partition('=')
        if option in FILE_ARGUMENTS:
            if not separator and index+1>=len(argv):raise ValueError('missing task file argument')
            yield index,option,combined if separator else argv[index+1],bool(separator)


def _overrides_root(argv):
    return any(value=='--root' or value.startswith('--root=') for value in argv)


def _argument_value(argv,option):
    values=[]
    for index,value in enumerate(argv):
        if value==option:
            if index+1>=len(argv):raise ValueError('missing task option value')
            values.append(argv[index+1])
        elif value.startswith(option+'='):values.append(value[len(option)+1:])
    if len(values)!=1:raise ValueError('task option must occur exactly once: '+option)
    return values[0]


def freeze_array(root,name,tasks,*,owner_token):
    if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',name) or not isinstance(tasks,list) or not tasks:
        raise ValueError('array name and tasks required')
    tasks=json.loads(json.dumps(tasks,allow_nan=False));contents={};deps={}; ids=set();writers={}
    for task in tasks:
        if (not isinstance(task,dict) or set(task)!={'id','argv','dependencies','outputs'} or not isinstance(task['id'],str)
                or not task['id'] or task['id'] in ids or not isinstance(task['argv'],list) or not task['argv']
                or any(not isinstance(a,str) or not a for a in task['argv']) or task['argv'][0] not in COMMANDS
                or _overrides_root(task['argv']) or not isinstance(task['dependencies'],dict) or not isinstance(task['outputs'],list) or not task['outputs']):
            raise ValueError('invalid or duplicate array task')
        ids.add(task['id'])
        for path,digest in task['dependencies'].items():
            lock=_inside(root,path);verify_lock(lock,boundary=root)
            if sha256_file(lock)!=digest: raise ValueError('task dependency mismatch')
            deps[path]=digest
        for path in task['outputs']:
            writer=_inside(root,path).parent
            if writer in writers and writers[writer]!=task['id']:raise ValueError('array tasks share a writer directory')
            writers[writer]=task['id']
        for index,option,value,combined in list(_file_arguments(task['argv'])):
            source=Path(value);source=source if source.is_absolute() else Path(root)/source
            content=source.read_bytes();digest=hashlib.sha256(content).hexdigest();filename=f'inputs/{digest}.json'
            contents[filename]=content;frozen=f'deployment/jobs/arrays/{name}/{filename}'
            if combined:task['argv'][index]=option+'='+frozen
            else:task['argv'][index+1]=frozen
    contents['array.json']=encoded(tasks)
    return publish_records(root,f'deployment/jobs/arrays/{name}',f'job-array:{name}',contents,deps,owner_token=owner_token)


def execute_job(root,manifest,index):
    import sys
    root=Path(root).resolve();path=_inside(root,manifest);lock=verify_lock(path,boundary=root)
    if not lock['identity'].startswith('job-array:') or 'array.json' not in lock['files']:
        raise ValueError('frozen array required')
    tasks=json.loads((path.parent/'array.json').read_text())
    if type(index) is not int or not 0<=index<len(tasks): raise ValueError('array index out of range')
    task=tasks[index]
    for relative,digest in task['dependencies'].items():
        dep=_inside(root,relative);verify_lock(dep,boundary=root)
        if sha256_file(dep)!=digest: raise ValueError('execution dependency mismatch')
    if task['argv'][0] not in COMMANDS or _overrides_root(task['argv']): raise ValueError('unsupported array command')
    argv=list(task['argv']);seed=314159
    for index,option,value,combined in list(_file_arguments(argv)):
        file_path=_inside(root,value)
        if not file_path.is_relative_to(path.parent) or file_path.relative_to(path.parent).as_posix() not in lock['files']:
            raise ValueError('task input is not frozen in its array')
        if combined:argv[index]=option+'='+str(file_path)
        else:argv[index+1]=str(file_path)
    if argv[0] in ('train','evaluate'):
        seed=int(_argument_value(argv,'--run').rsplit('/',1)[1])
    elif argv[0]=='train-tuning':
        seed=int(_argument_value(argv,'--seed'))
        if seed!=2027:raise ValueError('tuning requires the separate seed 2027')
    elif argv[0]=='probe-gpu' and _argument_value(argv,'--role')=='classifier':seed=42
    env=dict(os.environ,PYTHONHASHSEED=str(seed),CUBLAS_WORKSPACE_CONFIG=':4096:8')
    import signal
    child=None;pending=[];handlers={}
    def forward(signum,frame):
        if child is None:pending.append(signum)
        else:
            try:child.send_signal(signum)
            except ProcessLookupError:pass
    try:
        for name in ('SIGUSR1','SIGTERM'):
            if hasattr(signal,name):
                signum=getattr(signal,name);handlers[signum]=signal.signal(signum,forward)
        command=[sys.executable,'-m','geobench',argv[0],'--root',str(root),*argv[1:]]
        child=subprocess.Popen(command,env=env)
        for signum in pending:child.send_signal(signum)
        status=child.wait()
        if status!=0:raise subprocess.CalledProcessError(status,command)
    finally:
        for signum,handler in handlers.items():signal.signal(signum,handler)
    for output in task['outputs']: verify_lock(_inside(root,output),boundary=root)
    return 0


def submit_array(root,manifest,profile,*,site_lock,owner_token,kind='gpu',afterok=(),replacement=None,scientific_approved=False):
    """No jobs are submitted by preparation or tests; the operator calls this explicitly."""
    with active_writer(Path(root)/'deployment/jobs/submissions'):
        return _submit_array(root,manifest,profile,site_lock=site_lock,owner_token=owner_token,kind=kind,
                             afterok=afterok,replacement=replacement,scientific_approved=scientific_approved)


def _submission(root,path):
    path=_inside(root,path);lock=verify_lock(path,boundary=root)
    if lock['identity']!='submission' or 'submission.json' not in lock['files']:
        raise ValueError('submitted JobID record required')
    record=json.loads((path.parent/'submission.json').read_text())
    if record.get('state')!='submitted' or not isinstance(record.get('job_id'),str) or not re.fullmatch(r'[0-9]+',record['job_id']):
        raise ValueError('invalid submitted JobID')
    return record


def _task_identity(root,task):
    task=json.loads(json.dumps(task))
    for index,option,value,combined in list(_file_arguments(task['argv'])):
        digest=sha256_file(_inside(root,value))
        if combined:task['argv'][index]=option+'='+digest
        else:task['argv'][index+1]=digest
    return encoded(task)


def _submit_array(root,manifest,profile,*,site_lock,owner_token,kind,afterok,replacement,scientific_approved):
    if kind not in ('cpu','gpu'): raise ValueError('unknown resource role')
    root=Path(root).resolve();array=_inside(root,manifest);array_lock=verify_lock(array,boundary=root)
    if not array_lock['identity'].startswith('job-array:') or 'array.json' not in array_lock['files']:
        raise ValueError('frozen array required')
    tasks=json.loads((array.parent/'array.json').read_text())
    if not tasks:raise ValueError('empty array')
    if scientific_approved is not True and any(task['argv'][0] in SCIENTIFIC_COMMANDS for task in tasks):
        raise ValueError('separate scientific execution approval required')
    profile=validate_profile(profile,role=kind)
    site=_inside(root,site_lock);site_record=verify_lock(site,boundary=root)
    if site_record['identity']!='V03' or 'evidence.json' not in site_record['files']: raise ValueError('verified site evidence required')
    evidence=json.loads((site.parent/'evidence.json').read_text())
    if evidence.get('status')!='verified' or evidence.get('profile')!=profile or evidence.get('max_walltime')!=profile['walltime']:
        raise ValueError('resource profile or maximum walltime not verified')
    grace=None
    if any(task['argv'][0] in ('train','train-tuning') for task in tasks):
        grace=evidence.get('signal_grace_seconds');epoch=evidence.get('worst_epoch_seconds');checkpoint=evidence.get('checkpoint_seconds')
        if (type(grace) is not int or not 1<=grace<=65535 or type(epoch) not in (int,float) or type(checkpoint) not in (int,float)
                or not math.isfinite(epoch) or not math.isfinite(checkpoint) or epoch<=0 or checkpoint<=0 or grace<epoch+checkpoint):raise ValueError('measured epoch/checkpoint signal grace required')
        days,clock=profile['walltime'].split('-');hours,minutes,seconds=map(int,clock.split(':'))
        walltime=int(days)*86400+hours*3600+minutes*60+seconds
        # Slurm can send the warning up to 60 seconds early; allow one safe epoch before it.
        if walltime<=grace+60+epoch+checkpoint:raise ValueError('maximum walltime cannot fit an epoch/checkpoint and signal window')
    from .preflight import assess_readiness
    readiness=evidence.get('readiness')
    task_roles=[('classifier' if task['argv'][0] in ('train','train-tuning','evaluate','initialize') else
                 'diffusion' if task['argv'][0] in ('generate-e2','generate-e3') else
                 'dino' if task['argv'][0]=='mine-confusers' else None) for task in tasks]
    roles=assess_readiness(root,readiness if isinstance(readiness,dict) else {},
                           **({'expected_profile':profile,'expected_roles':{role for role in task_roles if role is not None}}
                              if kind=='gpu' else {}))['roles']
    for task,role in zip(tasks,task_roles):
        command=task['argv'][0]
        if kind=='cpu' and command in ('train','train-tuning','evaluate','generate-e2','generate-e3','mine-confusers','probe-gpu','freeze-runtime'):
            raise ValueError('GPU command requires a GPU allocation')
        if role is not None and not roles[role]:raise ValueError(f'{role} deployment verification incomplete')
        if command=='generate-e3' and _argument_value(task['argv'],'--variant')=='A3' and not roles.get('diffusion_geo',False):
            raise ValueError('Geo diffusion deployment verification incomplete')
    maximum=evidence.get('array_max_tasks');concurrency=evidence.get('array_concurrency')
    if (type(maximum) is not int or type(concurrency) is not int or maximum<1 or concurrency<1
            or len(tasks)>maximum or concurrency>maximum):raise ValueError('verified array limits required')
    predecessors=[]
    for path in afterok:
        if path==replacement:raise ValueError('replacement cannot depend afterok on its failed predecessor')
        record=_submission(root,path)
        for candidate in (root/'deployment/jobs/submissions').glob('*/lock.json'):
            successor=_submission(root,candidate.relative_to(root).as_posix())
            if successor['replacement']==path:raise ValueError('afterok must reference the latest predecessor JobID')
        predecessors.append(record['job_id'])
    if replacement is not None:
        previous=_submission(root,replacement)
        token=hashlib.sha256(('submission\0'+owner_token).encode()).hexdigest()
        _ownership(_inside(root,replacement).parent,token)
        original={task['id']:_task_identity(root,task) for task in previous['tasks']}
        if any(original.get(task['id'])!=_task_identity(root,task) for task in tasks):
            raise ValueError('replacement must preserve each frozen task identity')
        for task in tasks:
            outputs=[_inside(root,output) for output in task['outputs']]
            if all(output.exists() for output in outputs):
                for output in outputs:verify_lock(output,boundary=root)
                raise ValueError('replacement must exclude completed task rows')
        result=subprocess.run(['sacct','--noheader','--parsable2','--allocations','--jobs='+previous['job_id'],'--format=State%32'],
                              text=True,capture_output=True,check=True)
        states=[row.split('|')[0].split()[0] for row in result.stdout.splitlines() if row.strip() and row.split('|')[0].strip()]
        terminal={'COMPLETED','FAILED','TIMEOUT','CANCELLED','PREEMPTED','NODE_FAIL','OUT_OF_MEMORY','BOOT_FAIL','DEADLINE'}
        if not states or any(state not in terminal for state in states):raise ValueError('replacement requires verified terminal scheduler state')
        # Listing avoids squeue's invalid-JobID error once the completed job has left memory.
        queued=subprocess.run(['squeue','--noheader','--format=%i'],text=True,capture_output=True,check=True)
        if any(row.strip().split('_',1)[0]==previous['job_id'] for row in queued.stdout.splitlines()):
            raise ValueError('replacement requires a terminal job absent from the live queue')
    writers={_inside(root,output).parent for task in tasks for output in task['outputs']}
    records=[]
    for intent_path in (root/'deployment/jobs/submissions').glob('*/intent/lock.json'):
        verify_lock(intent_path,boundary=root)
        old=json.loads((intent_path.parent/'intent.json').read_text())
        old_writers={_inside(root,output).parent for task in old['tasks'] for output in task['outputs']}
        if not writers.intersection(old_writers):continue
        record_path=intent_path.parents[1]/'lock.json'
        if not record_path.exists():raise ValueError('pending submission outcome must be inspected before retrying')
        record=_submission(root,record_path.relative_to(root).as_posix())
        records.append((record_path.relative_to(root).as_posix(),record))
        if replacement is None:raise ValueError('explicit replacement submission required')
    superseded={record['replacement'] for _,record in records}
    if any(path!=replacement and path not in superseded for path,_ in records):
        raise ValueError('replacement must reference the latest submission JobID')
    logs=_inside(root,'logs/slurm');logs.mkdir(parents=True,exist_ok=True)
    script=Path(__file__).resolve().parents[2]/f'scripts/slurm/{kind}.sbatch'
    argv=['sbatch','--parsable','--ntasks=1',f'--cpus-per-task={profile["cpu_count"]}',f'--mem={profile["memory"]}',
          f'--time={profile["walltime"]}',f'--account={profile["account"]}',f'--partition={profile["partition"]}',f'--qos={profile["qos"]}',
          f'--array=0-{len(tasks)-1}%{concurrency}',f'--output={logs}/%A_%a.out',f'--error={logs}/%A_%a.err']
    if grace is not None:argv.append(f'--signal=B:USR1@{grace}')
    if kind=='gpu': argv += [f'--gres={profile["gres"]}']
    if predecessors: argv.append('--dependency=afterok:'+':'.join(predecessors))
    argv += [str(script),str(root),manifest]
    attempt=uuid.uuid4().hex;relative=f'deployment/jobs/submissions/{attempt}'
    deps={manifest:sha256_file(array),site_lock:sha256_file(site)}
    if isinstance(readiness,dict):
        deps.update({reference['path']:reference['sha256'] for reference in readiness.values()})
    for previous in [*afterok,*([replacement] if replacement is not None else [])]:
        deps[previous]=sha256_file(_inside(root,previous))
    intent={'argv':argv,'replacement':replacement,'predecessors':list(afterok),'state':'submission_pending',
            'array_sha256':sha256_file(array),'tasks':tasks}
    publish_records(root,relative+'/intent','submission-intent',{'intent.json':encoded(intent)},deps,owner_token=owner_token)
    result=subprocess.run(argv,text=True,capture_output=True,check=True)
    job_id=result.stdout.strip().split(';')[0]
    if not re.fullmatch(r'[0-9]+',job_id): raise RuntimeError('unknown submission result; inspect pending intent before retrying')
    record={**intent,'state':'submitted','job_id':job_id,'array_sha256':sha256_file(array)}
    return publish_records(root,relative,'submission',{'submission.json':encoded(record)},deps,owner_token=owner_token)
