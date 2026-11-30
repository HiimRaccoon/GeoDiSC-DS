import json
from pathlib import Path
import subprocess
import pytest
from geobench.artifacts import publish_records,sha256_file
from geobench.slurm import freeze_array,execute_job


@pytest.fixture
def scheduler(tmp_path,monkeypatch):
    profile={'artifact_root':'/fixture/root','cpu_count':8,'memory':'64G','walltime':'0-00:10:00',
             'account':'uit','partition':'normal','qos':'mig3-71','gres':'gpu:3g.71gb:1'}
    def site(**overrides):
        evidence={'status':'verified','profile':profile,'max_walltime':profile['walltime'],
                  'signal_grace_seconds':300,'worst_epoch_seconds':200,'checkpoint_seconds':20,
                  'array_max_tasks':100,'array_concurrency':2,**overrides}
        return publish_records(tmp_path,'site','V03',{'evidence.json':json.dumps(evidence).encode()},{},owner_token='fixture')
    task={'id':'run','argv':['train','--run','E0/42'],'dependencies':{},'outputs':['run/lock.json']}
    array=freeze_array(tmp_path,'fixture',[task],owner_token='fixture')
    calls=[]
    state=['TIMEOUT']
    def command(argv,**kwargs):
        calls.append(argv)
        stdout=state[0]+'|\n' if argv[0]=='sacct' else '' if argv[0]=='squeue' else str(100+sum(call[0]=='sbatch' for call in calls))+';cluster\n'
        return subprocess.CompletedProcess(argv,0,stdout,'')
    monkeypatch.setattr('geobench.slurm.subprocess.run',command)
    monkeypatch.setattr('geobench.preflight.assess_readiness',lambda root,evidence,**kwargs:{'roles':{'classifier':True,'diffusion':True,'dino':True}})
    def submit(site_path=None,**kwargs):
        from geobench.slurm import submit_array
        site_path=site() if site_path is None else site_path
        return submit_array(tmp_path,array.relative_to(tmp_path).as_posix(),profile,
            site_lock=site_path.relative_to(tmp_path).as_posix(),owner_token=kwargs.pop('owner_token','fixture'),scientific_approved=True,**kwargs)
    return submit,site,calls,state,profile,array


@pytest.mark.parametrize('walltime,epoch,checkpoint,grace',[
    ('0-00:03:00',200,20,300),('0-00:05:00',200,20,300),('0-00:05:01',200,20,300)])
def test_training_rejects_budget_without_epoch_and_signal_window(scheduler,walltime,epoch,checkpoint,grace):
    submit,site,calls,state,profile,array=scheduler
    profile['walltime']=walltime
    with pytest.raises(ValueError,match='walltime'):
        submit(site(worst_epoch_seconds=epoch,checkpoint_seconds=checkpoint,signal_grace_seconds=grace))
    assert calls==[]


@pytest.mark.parametrize('commands,roles',[
    (['train'],{'classifier'}),(['generate-e2'],{'diffusion'}),(['mine-confusers'],{'dino'}),
    (['train','mine-confusers'],{'classifier','dino'}),(['probe-gpu'],set()),
])
def test_submission_constrains_profiles_only_for_consumed_roles(scheduler,tmp_path,monkeypatch,commands,roles):
    _,site,_,_,profile,_=scheduler
    tasks=[{'id':str(index),'argv':[command], 'dependencies':{},'outputs':[f'output-{index}/lock.json']}
           for index,command in enumerate(commands)]
    array=freeze_array(tmp_path,'role-profile',tasks,owner_token='fixture')
    assessed=[]
    def readiness(root,evidence,**kwargs):
        assessed.append(kwargs)
        return {'roles':dict.fromkeys(('classifier','diffusion','dino'),True)}
    monkeypatch.setattr('geobench.preflight.assess_readiness',readiness)
    from geobench.slurm import submit_array
    submit_array(tmp_path,array.relative_to(tmp_path).as_posix(),profile,
        site_lock=site().relative_to(tmp_path).as_posix(),owner_token='fixture',scientific_approved=True)
    assert assessed[0].get('expected_roles')==roles


@pytest.mark.parametrize('argv',[
    ['generate-e2'],['generate-e3','--variant','A1'],['generate-e3','--variant','A2'],
    ['generate-e3','--variant','A3'],['generate-e3','--variant=A3'],
])
def test_geo_readiness_only_gates_a3_generation_submission(scheduler,tmp_path,monkeypatch,argv):
    _,site,calls,_,profile,_=scheduler
    monkeypatch.setattr('geobench.preflight.assess_readiness',lambda *args,**kwargs:{
        'roles':{'classifier':True,'diffusion':True,'diffusion_geo':False,'dino':True}})
    array=freeze_array(tmp_path,'geo-role',[{'id':'generation','argv':argv,'dependencies':{},'outputs':['generated/lock.json']}],owner_token='fixture')
    from geobench.slurm import submit_array
    def submit():
        return submit_array(tmp_path,array.relative_to(tmp_path).as_posix(),profile,
            site_lock=site().relative_to(tmp_path).as_posix(),owner_token='fixture',scientific_approved=True)
    if 'A3' in argv or '--variant=A3' in argv:
        with pytest.raises(ValueError,match='Geo'):submit()
        assert not calls
    else:
        submit()
        assert any(call[0]=='sbatch' for call in calls)


def test_duplicate_submission_requires_explicit_recovery(scheduler):
    submit,site,calls,*_=scheduler
    first=submit()
    with pytest.raises(ValueError,match='replacement|pending'):
        submit()
    assert sum(call[0]=='sbatch' for call in calls)==1


@pytest.mark.parametrize('state',['RUNNING','PENDING','REQUEUED',''])
def test_replacement_rejects_live_or_unknown_job(scheduler,state):
    submit,site,calls,states,*_=scheduler
    first=submit();states[0]=state
    with pytest.raises(ValueError,match='terminal'):
        submit(replacement=first.relative_to(first.parents[4]).as_posix())
    assert sum(call[0]=='sbatch' for call in calls)==1


def test_replacement_requires_original_owner(scheduler):
    submit,site,calls,*_=scheduler
    first=submit()
    with pytest.raises(ValueError,match='writer token'):
        submit(replacement=first.relative_to(first.parents[4]).as_posix(),owner_token='other-owner')
    assert sum(call[0]=='sbatch' for call in calls)==1


def test_replacement_rejects_requeued_job_despite_old_terminal_accounting(scheduler,monkeypatch,tmp_path):
    submit,site,calls,*_=scheduler
    first=submit()
    def command(argv,**kwargs):
        calls.append(argv)
        stdout='101\n' if argv[0]=='squeue' else 'TIMEOUT|\n' if argv[0]=='sacct' else '102\n'
        return subprocess.CompletedProcess(argv,0,stdout,'')
    monkeypatch.setattr('geobench.slurm.subprocess.run',command)
    with pytest.raises(ValueError,match='terminal'):
        submit(replacement=first.relative_to(tmp_path).as_posix())


def test_replacement_ignores_other_live_jobs(scheduler,monkeypatch,tmp_path):
    submit,site,calls,*_=scheduler
    first=submit()
    def command(argv,**kwargs):
        calls.append(argv)
        stdout='999_[1-3]\n' if argv[0]=='squeue' else 'TIMEOUT|\n' if argv[0]=='sacct' else '102\n'
        return subprocess.CompletedProcess(argv,0,stdout,'')
    monkeypatch.setattr('geobench.slurm.subprocess.run',command)
    replacement=submit(replacement=first.relative_to(tmp_path).as_posix())
    assert json.loads((replacement.parent/'submission.json').read_text())['job_id']=='102'


def test_pending_scheduler_result_blocks_ambiguous_retry(scheduler,monkeypatch):
    submit,site,calls,*_=scheduler
    monkeypatch.setattr('geobench.slurm.subprocess.run',lambda argv,**kwargs:subprocess.CompletedProcess(argv,0,'unrecognized',''))
    with pytest.raises(RuntimeError,match='unknown submission result'):submit()
    with pytest.raises(ValueError,match='pending'):submit()


def test_overlapping_arrays_cannot_launch_duplicate_writers(scheduler,tmp_path):
    submit,site,calls,state,profile,array=scheduler
    submit()
    tasks=json.loads((array.parent/'array.json').read_text())
    other=freeze_array(tmp_path,'other-name',tasks,owner_token='fixture')
    from geobench.slurm import submit_array
    with pytest.raises(ValueError,match='replacement'):
        submit_array(tmp_path,other.relative_to(tmp_path).as_posix(),profile,site_lock=site().relative_to(tmp_path).as_posix(),
                     owner_token='fixture',scientific_approved=True)


def test_recovery_accepts_only_unchanged_missing_rows(scheduler,tmp_path):
    submit,site,calls,state,profile,array=scheduler
    first=submit()
    tasks=json.loads((array.parent/'array.json').read_text())
    changed=freeze_array(tmp_path,'changed',[{**tasks[0],'argv':['train','--run','E0/123']}],owner_token='fixture')
    from geobench.slurm import submit_array
    kwargs={'site_lock':site().relative_to(tmp_path).as_posix(),'owner_token':'fixture','scientific_approved':True,
            'replacement':first.relative_to(tmp_path).as_posix()}
    with pytest.raises(ValueError,match='identity'):
        submit_array(tmp_path,changed.relative_to(tmp_path).as_posix(),profile,**kwargs)
    publish_records(tmp_path,'run','run',{'done.json':b'{}'},{},owner_token='fixture')
    with pytest.raises(ValueError,match='completed'):
        submit_array(tmp_path,array.relative_to(tmp_path).as_posix(),profile,**kwargs)


def test_recovery_can_submit_an_exact_subset_of_original_tasks(scheduler,tmp_path):
    submit,site,calls,state,profile,array=scheduler
    tasks=json.loads((array.parent/'array.json').read_text())
    tasks.append({'id':'second','argv':['train','--run','E0/123'],'dependencies':{},'outputs':['second/lock.json']})
    pair=freeze_array(tmp_path,'pair',tasks,owner_token='fixture')
    from geobench.slurm import submit_array
    first=submit_array(tmp_path,pair.relative_to(tmp_path).as_posix(),profile,
        site_lock=site().relative_to(tmp_path).as_posix(),owner_token='fixture',scientific_approved=True)
    replacement=submit(replacement=first.relative_to(tmp_path).as_posix())
    record=json.loads((replacement.parent/'submission.json').read_text())
    assert record['job_id']=='102' and record['replacement']==first.relative_to(tmp_path).as_posix()


def test_recovery_rejects_superseded_jobid(scheduler,tmp_path):
    submit,site,calls,*_=scheduler
    first=submit()
    submit(replacement=first.relative_to(tmp_path).as_posix())
    with pytest.raises(ValueError,match='latest'):
        submit(replacement=first.relative_to(tmp_path).as_posix())


def test_afterok_rejects_superseded_predecessor(scheduler,tmp_path):
    submit,site,calls,state,profile,array=scheduler
    first=submit()
    second=submit(replacement=first.relative_to(tmp_path).as_posix())
    tasks=[{'id':'independent','argv':['train','--run','E0/123'],'dependencies':{},'outputs':['independent/lock.json']}]
    downstream=freeze_array(tmp_path,'downstream',tasks,owner_token='fixture')
    from geobench.slurm import submit_array
    with pytest.raises(ValueError,match='latest'):
        submit_array(tmp_path,downstream.relative_to(tmp_path).as_posix(),profile,
            site_lock=site().relative_to(tmp_path).as_posix(),owner_token='fixture',scientific_approved=True,
            afterok=[first.relative_to(tmp_path).as_posix()])


def test_array_rejects_shared_writer_directory(tmp_path):
    tasks=[{'id':str(index),'argv':['train','--run',f'E0/{seed}'],'dependencies':{},'outputs':[f'run/{lock}']}
           for index,seed,lock in [(0,42,'lock.json'),(1,123,'checkpoint_lock.json')]]
    with pytest.raises(ValueError,match='writer'):
        freeze_array(tmp_path,'writers',tasks,owner_token='fixture')


@pytest.mark.parametrize('command',['bind-selected','plan-fresh-e1e2'])
def test_obsolete_reuse_commands_cannot_be_frozen(tmp_path,command):
    with pytest.raises(ValueError):
        freeze_array(tmp_path,'obsolete',[{'id':'obsolete','argv':[command],'dependencies':{},'outputs':['out/lock.json']}],owner_token='fixture')


def test_tuning_dispatch_rejects_official_seed(tmp_path,monkeypatch):
    publish_records(tmp_path,'out','run',{'done.json':b'{}'},{},owner_token='fixture')
    monkeypatch.setattr('geobench.slurm.subprocess.Popen',lambda argv,**kwargs:type('Child',(),{'wait':lambda self:0})())
    manifest=freeze_array(tmp_path,'tuning',[{'id':'tuning','argv':['train-tuning','--strength','0.25','--seed','42'],
        'dependencies':{},'outputs':['out/lock.json']}],owner_token='fixture')
    with pytest.raises(ValueError,match='2027'):
        execute_job(tmp_path,manifest.relative_to(tmp_path).as_posix(),0)


@pytest.mark.parametrize('kind',['cpu','gpu'])
@pytest.mark.parametrize('signum,recipient,event,exit_status',[
    ('USR1','batch','checkpoint',23),('TERM','batch','checkpoint',23),('TERM','step','killed',137),
])
def test_batch_wrapper_slurm2505_signals_and_exit_status(tmp_path,kind,signum,recipient,event,exit_status):
    import os,shutil
    bash=shutil.which('bash') if os.name!='nt' else 'C:/Program Files/Git/bin/bash.exe'
    if not bash or not Path(bash).is_file():pytest.skip('Bash unavailable')
    (tmp_path/'activate.sh').write_text('conda() { :; }\n')
    (tmp_path/'srun').write_text('''#!/usr/bin/env bash
# Slurm 25.05 rejects --ignore-signals; accept only the wrapper's supported option.
while [[ "$1" == --* ]]; do
    case "$1" in
        --ntasks=1) shift ;;
        *) printf 'srun: unrecognized option %s\\n' "$1" >&2; exit 1 ;;
    esac
done
trap 'printf "checkpoint\\n" >> "$EVENTS"; sleep 0.1; exit 23' USR1
trap 'printf "killed\\n" >> "$EVENTS"; exit 137' TERM
printf "%s\\n" "$BASHPID" > "$READY"
while :; do sleep 0.02; done
''')
    driver=tmp_path/'driver.sh'
    driver.write_text('''#!/usr/bin/env bash
set -eu
fixture=$(cd "$2" && pwd)
export PATH="$fixture:$PATH" EVENTS="$fixture/events" READY="$fixture/ready"
export GEOBENCH_CONDA_SH="$fixture/activate.sh" GEOBENCH_CONDA_ENV=fixture SLURM_ARRAY_TASK_ID=0
chmod +x "$2/srun"
bash "$1" root manifest &
job=$!
trap 'kill -KILL "$job" 2>/dev/null || true' EXIT
for ((i=0; i<200; i++)); do
    [[ -f "$READY" ]] && break
    kill -0 "$job" 2>/dev/null || break
    sleep 0.02
done
if [[ -f "$READY" ]]; then
    target=$job
    if [[ "$4" == step ]]; then target=$(cat "$READY"); fi
    kill -"$3" "$target"
fi
status=0
wait "$job" || status=$?
if [[ -f "$EVENTS" ]]; then cat "$EVENTS"; fi
exit "$status"
''')
    script=Path(__file__).resolve().parents[1]/f'scripts/slurm/{kind}.sbatch'
    result=subprocess.run([bash,str(driver),script.as_posix(),tmp_path.as_posix(),signum,recipient],text=True,capture_output=True,timeout=15)
    assert result.stdout.strip()==event,result.stderr
    assert result.returncode==exit_status


@pytest.mark.parametrize('run_argv',[['--run','E0/42'],['--run=E0/42']])
def test_array_identity_and_incomplete_stage_rejection(tmp_path,monkeypatch,run_argv):
    dep=publish_records(tmp_path,'dep','dependency',{'input.json':b'{}'},{},owner_token='fixture')
    tasks=[{'id':'E0/42','argv':['train',*run_argv],'dependencies':{'dep/lock.json':sha256_file(dep)},
            'outputs':['out/lock.json']}]
    path=freeze_array(tmp_path,'train',tasks,owner_token='fixture')
    assert json.loads((path.parent/'array.json').read_text())==tasks
    calls=[]
    def fake(argv,**kwargs):
        calls.append((argv,kwargs));return type('Child',(),{'wait':lambda self:0})()
    monkeypatch.setattr('geobench.slurm.subprocess.Popen',fake)
    with pytest.raises(ValueError):execute_job(tmp_path,path.relative_to(tmp_path).as_posix(),0)
    assert calls[0][1]['env']['PYTHONHASHSEED']=='42'
    publish_records(tmp_path,'out','run',{'done.json':b'{}'},{},owner_token='fixture')
    assert execute_job(tmp_path,path.relative_to(tmp_path).as_posix(),0)==0
    with pytest.raises(ValueError):freeze_array(tmp_path,'bad',tasks+tasks,owner_token='fixture')
    with pytest.raises(ValueError):execute_job(tmp_path,path.relative_to(tmp_path).as_posix(),1)


def test_submission_requires_separate_scientific_approval(tmp_path):
    from geobench.slurm import submit_array
    manifest=freeze_array(tmp_path,'approval',[{'id':'train','argv':['train','--run','E0/42'],'dependencies':{},
        'outputs':['out/lock.json']}],owner_token='fixture')
    with pytest.raises(ValueError,match='approval'):
        submit_array(tmp_path,manifest.relative_to(tmp_path).as_posix(),{},site_lock='missing',owner_token='fixture')


def test_classifier_probe_dispatch_uses_required_hash_seed(tmp_path,monkeypatch):
    output=publish_records(tmp_path,'probe','probe:classifier',{'probe.json':b'{}'},{},owner_token='fixture')
    manifest=freeze_array(tmp_path,'probe',[{'id':'classifier-probe','argv':['probe-gpu','--role','classifier'],
        'dependencies':{},'outputs':[output.relative_to(tmp_path).as_posix()]}],owner_token='fixture')
    calls=[]
    def child(argv,**kwargs):
        calls.append(kwargs['env']);return type('Child',(),{'wait':lambda self:0})()
    monkeypatch.setattr('geobench.slurm.subprocess.Popen',child)
    execute_job(tmp_path,manifest.relative_to(tmp_path).as_posix(),0)
    assert calls[0]['PYTHONHASHSEED']=='42'


def test_execute_job_forwards_termination_and_waits_for_child(tmp_path,monkeypatch):
    import signal
    output=publish_records(tmp_path,'out','run',{'done.json':b'{}'},{},owner_token='fixture')
    manifest=freeze_array(tmp_path,'signals',[{'id':'run','argv':['train','--run','E0/42'],
        'dependencies':{},'outputs':[output.relative_to(tmp_path).as_posix()]}],owner_token='fixture')
    signals=[]
    class Child:
        def send_signal(self,signum):signals.append(signum)
        def wait(self):
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM,None)
            assert signals==[signal.SIGTERM]
            return 0
    before=signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr('geobench.slurm.subprocess.Popen',lambda argv,**kwargs:Child())
    execute_job(tmp_path,manifest.relative_to(tmp_path).as_posix(),0)
    assert signal.getsignal(signal.SIGTERM)==before


def test_submission_records_resources_afterok_and_replacement(tmp_path,monkeypatch):
    from geobench.slurm import submit_array
    profile={'artifact_root':'/fixture/root','cpu_count':8,'memory':'64G','walltime':'3-00:00:00',
             'account':'uit','partition':'normal','qos':'mig3-71','gres':'gpu:3g.71gb:1'}
    site=publish_records(tmp_path,'site','V03',{'evidence.json':json.dumps({'status':'verified','profile':profile,
        'max_walltime':profile['walltime'],'signal_grace_seconds':300,'worst_epoch_seconds':200,'checkpoint_seconds':20,
        'array_max_tasks':100,'array_concurrency':2}).encode()},{},owner_token='fixture')
    array=freeze_array(tmp_path,'fixture',[{'id':'run','argv':['train','--run','E0/42'],'dependencies':{},'outputs':['run/lock.json']}],owner_token='fixture')
    calls=[]
    def fake(argv,**kwargs):
        if argv[0]=='sacct':return subprocess.CompletedProcess(argv,0,'TIMEOUT|\n','')
        if argv[0]=='squeue':return subprocess.CompletedProcess(argv,0,'','')
        calls.append(argv);return type('Result',(),{'stdout':str(100+len(calls))+';cluster\n'})()
    monkeypatch.setattr('geobench.slurm.subprocess.run',fake)
    monkeypatch.setattr('geobench.preflight.assess_readiness',lambda root,evidence,**kwargs:{'roles':{'classifier':True,'diffusion':True,'dino':True}})
    kwargs={'site_lock':site.relative_to(tmp_path).as_posix(),'owner_token':'fixture','scientific_approved':True}
    first=submit_array(tmp_path,array.relative_to(tmp_path).as_posix(),profile,**kwargs)
    upstream=publish_records(tmp_path,'upstream','submission',{'submission.json':json.dumps(
        {'state':'submitted','job_id':'77','replacement':None}).encode()},{},owner_token='fixture')
    second=submit_array(tmp_path,array.relative_to(tmp_path).as_posix(),profile,
                        afterok=[upstream.relative_to(tmp_path).as_posix()],replacement=first.relative_to(tmp_path).as_posix(),**kwargs)
    assert '--dependency=afterok:77' in calls[-1]
    assert '--signal=B:USR1@300' in calls[-1]
    assert '--time=3-00:00:00' in calls[-1] and '--gres=gpu:3g.71gb:1' in calls[-1]
    record=json.loads((second.parent/'submission.json').read_text())
    assert record['replacement']==first.relative_to(tmp_path).as_posix() and record['job_id']=='102'


def test_cpu_profile_has_explicit_qos_without_gpu_request():
    from geobench.preflight import validate_profile
    profile={'artifact_root':'/fixture/root','cpu_count':8,'memory':'64G','walltime':'3-00:00:00',
             'account':'uit','partition':'normal','qos':'fixture-cpu'}
    assert validate_profile(profile,role='cpu')==profile
    with pytest.raises(ValueError):validate_profile({**profile,'gres':'gpu:3g.71gb:1'},role='cpu')


def test_probe_submission_has_no_scientific_or_epoch_measurement_cycle(tmp_path,monkeypatch):
    from geobench.slurm import submit_array
    profile={'artifact_root':'/fixture/root','cpu_count':8,'memory':'64G','walltime':'3-00:00:00',
             'account':'uit','partition':'normal','qos':'mig3-71','gres':'gpu:3g.71gb:1'}
    site=publish_records(tmp_path,'site','V03',{'evidence.json':json.dumps({'status':'verified','profile':profile,
        'max_walltime':profile['walltime'],'array_max_tasks':100,'array_concurrency':1}).encode()},{},owner_token='fixture')
    array=freeze_array(tmp_path,'bootstrap',[{'id':'probe','argv':['probe-gpu','--role','classifier'],
        'dependencies':{},'outputs':['probe/lock.json']}],owner_token='fixture')
    calls=[]
    def fake(argv,**kwargs):calls.append(argv);return type('Result',(),{'stdout':'123\n'})()
    monkeypatch.setattr('geobench.slurm.subprocess.run',fake)
    submit_array(tmp_path,array.relative_to(tmp_path).as_posix(),profile,
        site_lock=site.relative_to(tmp_path).as_posix(),owner_token='fixture')
    assert len(calls)==1 and not any('--signal' in value for value in calls[0])


def test_array_freezes_descriptor_bytes_and_forbids_root_override(tmp_path,monkeypatch):
    descriptor=tmp_path/'generation.json';descriptor.write_text('{"strength":0.25}')
    tasks=[{'id':'generation','argv':['generate-e2','--descriptor',str(descriptor)],'dependencies':{},'outputs':['out/lock.json']}]
    manifest=freeze_array(tmp_path,'inputs',tasks,owner_token='fixture')
    descriptor.write_text('{"strength":0.5}')
    publish_records(tmp_path,'out','pool',{'done.json':b'{}'},{},owner_token='fixture')
    calls=[]
    def child(argv,**kwargs):
        from pathlib import Path
        calls.append(json.loads(Path(argv[argv.index('--descriptor')+1]).read_text()))
        return type('Child',(),{'wait':lambda self:0})()
    monkeypatch.setattr('geobench.slurm.subprocess.Popen',child)
    execute_job(tmp_path,manifest.relative_to(tmp_path).as_posix(),0)
    assert calls==[{'strength':.25}]
    with pytest.raises(ValueError):
        freeze_array(tmp_path,'override',[{**tasks[0],'argv':['train','--run','E0/42','--root=/outside']}],owner_token='fixture')
