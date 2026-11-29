import json
import pytest
from geobench.artifacts import publish_records,sha256_file
from geobench.slurm import freeze_array,execute_job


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
        calls.append(argv);return type('Result',(),{'stdout':str(100+len(calls))+';cluster\n'})()
    monkeypatch.setattr('geobench.slurm.subprocess.run',fake)
    monkeypatch.setattr('geobench.preflight.assess_readiness',lambda root,evidence:{'roles':{'classifier':True,'diffusion':True,'dino':True}})
    kwargs={'site_lock':site.relative_to(tmp_path).as_posix(),'owner_token':'fixture','scientific_approved':True}
    first=submit_array(tmp_path,array.relative_to(tmp_path).as_posix(),profile,**kwargs)
    second=submit_array(tmp_path,array.relative_to(tmp_path).as_posix(),profile,
                        afterok=[first.relative_to(tmp_path).as_posix()],replacement=first.relative_to(tmp_path).as_posix(),**kwargs)
    assert '--dependency=afterok:101' in calls[-1]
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
