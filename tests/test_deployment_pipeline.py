import json
import pytest
from geobench.artifacts import sha256_file,verify_lock
from geobench.deployment import stage_model,prepare_probe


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


def test_runtime_freeze_binds_disposable_probe_model_environment_and_source(tmp_path,monkeypatch):
    import torch
    from geobench.artifacts import publish_records
    from geobench.deployment import freeze_runtime
    source=tmp_path/'source';source.mkdir();(source/'weights.pth').write_bytes(b'fixture')
    root=tmp_path/'artifacts'
    model=stage_model(root,'classifier',source,{'repository':'fixture/weights','revision':'a'*40,
        'files':{'weights.pth':sha256_file(source/'weights.pth')}},owner_token='fixture')
    publish_records(root,'deployment/probes/classifier','probe:classifier',{'probe.json':json.dumps({
        'role':'classifier','state_discarded':True,'job_id':'fixture','max_memory_bytes':1024}).encode()},
        {model.relative_to(root).as_posix():sha256_file(model)},owner_token='fixture')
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
    lock=freeze_runtime(root,owner_token='fixture')
    record=json.loads((lock.parent/'runtime.json').read_text())
    assert record['weights_sha256']==sha256_file(source/'weights.pth') and record['code_sha256']['training.py']
    assert {'pip_freeze.txt','conda_explicit.txt'}<=set(verify_lock(lock,boundary=root)['files'])
    assert len(calls)==3


@pytest.mark.parametrize('field',['code_sha256','environment','device','cuda','cudnn','driver_version','device_memory_bytes'])
def test_locked_runtime_rejects_execution_drift(field):
    from runtime_evidence import runtime_receipt
    from geobench.deployment import validate_runtime_environment
    receipt=runtime_receipt()
    assert validate_runtime_environment(receipt)==receipt
    receipt[field]='changed'
    with pytest.raises(ValueError,match='runtime drift'):validate_runtime_environment(receipt)
