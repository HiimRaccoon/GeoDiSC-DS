import json
import pytest
from geobench.artifacts import sha256_file,verify_lock
from geobench.deployment import stage_model,prepare_probe


def test_allocation_observes_slurm_resources_instead_of_environment_claims(monkeypatch):
    from geobench.deployment import capture_allocation
    monkeypatch.setenv('SLURM_JOB_ID','123');monkeypatch.setenv('SLURM_CPUS_PER_TASK','999')
    monkeypatch.setattr('subprocess.run',lambda argv,**kwargs:type('Result',(),{'stdout':
        'JobId=123 Account=uit Partition=normal QOS=mig3-71 NumCPUs=8 TimeLimit=3-00:00:00 '
        'AllocTRES=cpu=8,mem=64G,node=1,gres/gpu=1,gres/gpu:3g.71gb=1'})())
    value=capture_allocation()
    assert value=={'job_id':'123','account':'uit','partition':'normal','qos':'mig3-71','cpu_count':8,
                   'memory':'64G','walltime':'3-00:00:00','gres':'gpu:3g.71gb:1'}


@pytest.mark.parametrize('observation',[
    'JobId=321 Account=uit Partition=normal QOS=mig3-71 NumCPUs=8 TimeLimit=3-00:00:00 AllocTRES=cpu=8,mem=64G,gres/gpu=1,gres/gpu:3g.71gb=1',
    'JobId=123 Account=uit Partition=normal QOS=mig3-71 NumCPUs=8 TimeLimit=3-00:00:00 AllocTRES=cpu=8,mem=64G,gres/gpu=2,gres/gpu:3g.71gb=2',
    'JobId=123 Account=uit Partition=normal QOS=mig3-71 NumCPUs=8 TimeLimit=3-00:00:00 AllocTRES=cpu=8,mem=64G,gres/gpu=1',
])
def test_allocation_rejects_wrong_job_or_unidentified_gpu_profile(monkeypatch,observation):
    from geobench.deployment import capture_allocation
    monkeypatch.setenv('SLURM_JOB_ID','123')
    monkeypatch.setattr('subprocess.run',lambda *args,**kwargs:type('Result',(),{'stdout':observation})())
    with pytest.raises(ValueError,match='allocation'):capture_allocation()


def test_model_materialization_and_locked_probe_inputs(tmp_path):
    source=tmp_path/'source';source.mkdir();(source/'weights.pth').write_bytes(b'verified fixture weights')
    descriptor={'repository':'fixture/efficientnet','revision':'a'*40,'files':{'weights.pth':sha256_file(source/'weights.pth')}}
    root=tmp_path/'artifacts'
    lock=stage_model(root,'classifier',source,descriptor,owner_token='fixture')
    assert verify_lock(lock,boundary=root)['identity']=='classifier-weights'
    assert (lock.parent/'weights.pth').read_bytes()==(source/'weights.pth').read_bytes()
    assert stage_model(root,'classifier',source,descriptor,owner_token='fixture')==lock
    probe=prepare_probe(root,'classifier',lock.relative_to(root).as_posix(),owner_token='fixture')
    assert verify_lock(probe,boundary=root)['dependencies'][lock.relative_to(root).as_posix()]==sha256_file(lock)
    with pytest.raises(ValueError):prepare_probe(root,'dino',lock.relative_to(root).as_posix(),owner_token='fixture')
    (source/'weights.pth').write_bytes(b'changed')
    with pytest.raises(ValueError):stage_model(root,'classifier',source,descriptor,owner_token='fixture')


def test_site_inspection_uses_private_inputs_and_read_only_commands(tmp_path,monkeypatch):
    from site_evidence import publish_site
    from geobench.preflight import inspect_site
    publish_site(tmp_path);calls=[]
    def fake(argv,**kwargs):
        calls.append(argv);return type('Result',(),{'returncode':0,'stdout':'fixture observation','stderr':''})()
    monkeypatch.setattr('subprocess.run',fake)
    path=inspect_site(tmp_path,owner_token='fixture')
    record=json.loads((path.parent/'inspection.json').read_text())
    assert record['status']=='observed' and len(calls)==4
    assert all(argv[:5]==['ssh','-o','BatchMode=yes','-p','22'] for argv in calls)
    assert all('user@fixture.invalid' in argv for argv in calls)


@pytest.mark.parametrize('drift',[False,True])
@pytest.mark.parametrize('explicit',[False,True])
def test_runtime_freeze_binds_disposable_probe_model_environment_and_source(tmp_path,monkeypatch,drift,explicit):
    import torch
    from geobench.artifacts import publish_records
    from geobench.deployment import freeze_runtime
    source=tmp_path/'source';source.mkdir();(source/'weights.pth').write_bytes(b'fixture')
    root=tmp_path/'artifacts'
    model=stage_model(root,'classifier',source,{'repository':'fixture/weights','revision':'a'*40,
        'files':{'weights.pth':sha256_file(source/'weights.pth')}},owner_token='fixture')
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda:'fixture GPU')
    monkeypatch.setattr(torch.cuda,'get_device_properties',lambda index:type('Properties',(),{'total_memory':1024})())
    monkeypatch.setenv('CONDA_EXE','fixture-conda')
    monkeypatch.setattr('geobench.deployment.inspect_environment',lambda names:{'packages':{
        name:{'version':'fixture','origin':'fixture'} for name in names}})
    calls=[]
    def fake(argv,**kwargs):
        calls.append(argv);return type('Result',(),{'stdout':'fixture export'})()
    monkeypatch.setattr('subprocess.run',fake)
    from geobench.deployment import capture_runtime
    from geobench.config import verified_configuration
    measured=capture_runtime()
    if drift:measured['environment']['packages']['torch']['version']='different'
    relative='deployment/probes/classifier/observations/mig7-smoke' if explicit else 'deployment/probes/classifier'
    probe=publish_records(root,relative,'probe:classifier',{'probe.json':json.dumps({
        'role':'classifier','state_discarded':True,'job_id':'fixture','max_memory_bytes':1024,
        'execution_runtime':measured,'configuration_sha256':verified_configuration()['sha256']}).encode()},
        {model.relative_to(root).as_posix():sha256_file(model)},owner_token='fixture')
    kwargs={'probe_lock':probe.relative_to(root).as_posix()} if explicit else {}
    if explicit:
        publish_records(root,'deployment/probes/classifier','probe:classifier',{'probe.json':b'{"stale":true}'},{},owner_token='fixture')
    if drift:
        with pytest.raises(ValueError,match='runtime'):freeze_runtime(root,owner_token='fixture',**kwargs)
        return
    lock=freeze_runtime(root,owner_token='fixture',**kwargs)
    record=json.loads((lock.parent/'runtime.json').read_text())
    assert record['weights_sha256']==sha256_file(source/'weights.pth') and record['code_sha256']['training.py']
    assert {'pip_freeze.txt','conda_explicit.txt'}<=set(verify_lock(lock,boundary=root)['files'])
    assert (lock.parent/'pip_freeze.txt').read_text()=='fixture export'
    assert record['probe_lock']==probe.relative_to(root).as_posix() and record['probe_sha256']==sha256_file(probe)
    assert verify_lock(lock,boundary=root)['dependencies'][probe.relative_to(root).as_posix()]==sha256_file(probe)


def test_probe_cli_forwards_explicit_receipt_and_runtime_selection(tmp_path,monkeypatch):
    from geobench.cli import main
    calls=[]
    monkeypatch.setenv('GEOBENCH_OWNER_TOKEN','fixture')
    monkeypatch.setattr('geobench.preflight.probe_gpu',lambda root,role,**kwargs:calls.append(('probe',role,kwargs)))
    monkeypatch.setattr('geobench.deployment.freeze_runtime',lambda root,**kwargs:calls.append(('runtime',kwargs)))
    main(['probe-gpu','--root',str(tmp_path),'--role','classifier','--receipt-id','mig7-smoke'])
    main(['freeze-runtime','--root',str(tmp_path),'--probe-lock','deployment/probes/classifier/observations/mig7-smoke/lock.json'])
    assert calls==[('probe','classifier',{'receipt_id':'mig7-smoke'}),('runtime',{
        'owner_token':'fixture','probe_lock':'deployment/probes/classifier/observations/mig7-smoke/lock.json'})]


def test_runtime_freeze_requires_explicit_selection_when_versioned_receipts_exist(tmp_path):
    from geobench.artifacts import publish_records
    from geobench.deployment import freeze_runtime
    publish_records(tmp_path,'models/efficientnet','classifier-weights',{'model.json':b'{}'},{},owner_token='fixture')
    for relative in ('deployment/probes/classifier','deployment/probes/classifier/observations/new-profile'):
        publish_records(tmp_path,relative,'probe:classifier',{'probe.json':b'{}'},{},owner_token='fixture')
    with pytest.raises(ValueError,match='explicit.*probe'):
        freeze_runtime(tmp_path,owner_token='fixture')


@pytest.mark.parametrize('field',['code_sha256','environment','device','cuda','cudnn','driver_version','device_memory_bytes'])
def test_locked_runtime_rejects_execution_drift(field):
    from runtime_evidence import runtime_receipt
    from geobench.deployment import validate_runtime_environment
    receipt=runtime_receipt()
    assert validate_runtime_environment(receipt)==receipt
    receipt[field]='changed'
    with pytest.raises(ValueError,match='runtime drift'):validate_runtime_environment(receipt)
