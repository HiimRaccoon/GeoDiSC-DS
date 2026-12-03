import pytest
from geobench.preflight import validate_profile, readiness_by_role


def valid():
    return {'artifact_root':'/tmp/benchmark','cpu_count':8,'memory':'64G','walltime':'3-00:00:00',
            'account':'uit','partition':'normal','qos':'mig3-71','gres':'gpu:3g.71gb:1'}


@pytest.mark.parametrize('field', ['artifact_root','cpu_count','memory','walltime'])
def test_unknown_resources_are_rejected(field):
    profile=valid(); profile[field]=None
    with pytest.raises(ValueError): validate_profile(profile)


def test_invalid_gpu_pair_and_research_override_rejected():
    profile=valid(); profile['gres']='gpu:7g.141gb:1'
    with pytest.raises(ValueError): validate_profile(profile)
    profile=valid(); profile['batch_size']=32
    with pytest.raises(ValueError): validate_profile(profile)


def test_missing_dino_does_not_block_classifier_and_diffusion():
    roles=readiness_by_role({'site':True,'storage':True,'base_models':True,'dino':False})
    assert roles['classifier'] and roles['diffusion'] and not roles['dino']
import hashlib
import json
import pytest
from geobench.preflight import inspect_deployment, verify_snapshot, probe_gpu
from geobench.artifacts import verify_lock


def test_inspection_publishes_pending_evidence_without_private_profile(tmp_path):
    report = inspect_deployment(tmp_path, {'profile': None}, owner_token='owner')
    lock = verify_lock(report, boundary=tmp_path)
    value = json.loads((report.parent/'preflight.json').read_text())
    assert value['status']['site'] == 'pending'
    assert value['status']['dino'] == 'pending'
    assert not value['roles']['dino']
    assert lock['identity'] == 'deployment-preflight'


def test_snapshot_requires_pinned_revision_and_matching_files(tmp_path):
    (tmp_path/'config.json').write_text('model')
    digest = hashlib.sha256(b'model').hexdigest()
    desc={'repository':'example/model','revision':'a'*40,'files':{'config.json':digest}}
    assert verify_snapshot(tmp_path,desc)['files']['config.json'] == digest
    (tmp_path/'config.json').write_text('different')
    with pytest.raises(ValueError): verify_snapshot(tmp_path,desc)
    desc['revision']='main'
    with pytest.raises(ValueError): verify_snapshot(tmp_path,desc)


def test_probe_refuses_to_run_outside_slurm(tmp_path, monkeypatch):
    monkeypatch.delenv('SLURM_JOB_ID', raising=False)
    with pytest.raises(ValueError, match='Slurm'): probe_gpu(tmp_path,'classifier')


def test_environment_and_storage_inspection_records_actual_observations(tmp_path):
    from geobench.preflight import inspect_environment, inspect_storage
    environment = inspect_environment(['json', 'geobench_missing_fixture_package'])
    assert environment['python']['version']
    assert environment['packages']['geobench_missing_fixture_package']['status'] == 'unavailable'
    storage = inspect_storage(tmp_path)
    assert storage['free_bytes'] > 0 and storage['status'] == 'observed'


def test_environment_resolves_pillow_distribution_to_its_real_import():
    import importlib.metadata
    import importlib.util
    from geobench.preflight import inspect_environment
    packages = inspect_environment(['Pillow'])['packages']
    assert set(packages) == {'Pillow'}
    assert packages['Pillow'] == {
        'status': 'observed',
        'version': importlib.metadata.version('Pillow'),
        'origin': importlib.util.find_spec('PIL').origin,
    }


def test_probe_delegates_only_to_shared_provider(tmp_path, monkeypatch):
    import types
    import geobench.preflight as preflight
    calls=[]
    fake=types.SimpleNamespace(probe_gpu=lambda root: calls.append(root) or 'shared-result')
    monkeypatch.setenv('SLURM_JOB_ID','1234')
    monkeypatch.setattr('importlib.import_module', lambda name: fake)
    assert preflight.probe_gpu(tmp_path,'classifier') == 'shared-result'
    assert calls == [tmp_path]


def test_dino_snapshot_rejects_wrong_checkpoint(tmp_path):
    from geobench.preflight import verify_model_snapshot
    (tmp_path/'weights').write_bytes(b'weights')
    import hashlib
    descriptor={'repository':'wrong/model','revision':'a'*40,'files':{'weights':hashlib.sha256(b'weights').hexdigest()}}
    with pytest.raises(ValueError): verify_model_snapshot(tmp_path,'dino',descriptor)


def test_scoped_conformance_flags_cannot_replace_actual_gpu_probe_evidence(tmp_path):
    from geobench.preflight import CONFORMANCE_CHECKS,ROLE_REQUIREMENTS,assess_readiness
    from geobench.artifacts import publish_records,sha256_file
    evidence={}
    for name in ROLE_REQUIREMENTS['classifier']:
        dependencies={}
        record={'status':'verified','verification':name,'evidence_files':['observations.txt'],
                'conformance':dict.fromkeys(CONFORMANCE_CHECKS[name],True)}
        if name=='V09':
            probe=publish_records(tmp_path,'probe','probe:classifier',{'probe.json':json.dumps({'role':'classifier',
                'state_discarded':True,'job_id':'fixture','max_memory_bytes':1024,'seconds':1}).encode()},{},owner_token='fixture')
            record['probe_lock']='probe/lock.json';dependencies['probe/lock.json']=sha256_file(probe)
        path=publish_records(tmp_path,f'evidence/{name}',name,{'evidence.json':json.dumps(record).encode(),
                'observations.txt':b'fixture operator observations'},dependencies,owner_token='fixture')
        evidence[name]={'path':path.relative_to(tmp_path).as_posix(),'sha256':sha256_file(path)}
    with pytest.raises(ValueError):assess_readiness(tmp_path,evidence)


def test_tokenizer_audit_persists_geo_overflow_without_blocking_base(tmp_path,monkeypatch):
    import sys,types
    from geobench.artifacts import publish_records,verify_lock
    from geobench.preflight import audit_model_prompts
    from geobench.config import METHODS
    publish_records(tmp_path,'models/sd15','sd15-snapshot',{'model.json':json.dumps({'family':'stable-diffusion-v1-5',
        'repository':'fixture/sd15','revision':'a'*40,'snapshot':'snapshot'}).encode(),
        'snapshot/tokenizer/tokenizer_config.json':b'{}'},{},owner_token='fixture')
    publish_records(tmp_path,'splits','common-data:fixture',{'class_groups.csv':b'class_name\nx\n'},{},owner_token='fixture')
    class Tokenizer:
        def __call__(self,text,**kwargs):
            return {'input_ids':list(range(80 if text.startswith(('Realistic','illustration')) else 3))}
    module=types.ModuleType('transformers')
    module.CLIPTokenizer=type('Loader',(),{'from_pretrained':staticmethod(lambda *args,**kwargs:Tokenizer())})
    monkeypatch.setitem(sys.modules,'transformers',module)
    path=audit_model_prompts(tmp_path,'models/sd15/lock.json',owner_token='fixture')
    assert verify_lock(path,boundary=tmp_path)['identity']=='prompt-audit'
    record=json.loads((path.parent/'audit.json').read_text())
    assert record['overflow_roles']==['geo'] and record['templates']['geo']==METHODS['geo']
    assert any(r['count']==80 and len(r['token_ids'])==80 for r in record['records'])


def test_preflight_cli_is_available_and_requires_owner(tmp_path, monkeypatch):
    from geobench.cli import main
    monkeypatch.delenv('GEOBENCH_OWNER_TOKEN', raising=False)
    with pytest.raises(ValueError):
        main(['preflight','--root',str(tmp_path)])


def test_preflight_cli_rejects_duplicate_json_profile_fields(tmp_path,monkeypatch):
    from geobench.cli import main
    profile=tmp_path/'profile.json';profile.write_text('{"memory":"64G","memory":"32G"}')
    monkeypatch.setenv('GEOBENCH_OWNER_TOKEN','fixture')
    with pytest.raises(ValueError,match='duplicate JSON key'):
        main(['preflight','--root',str(tmp_path/'root'),'--profile',str(profile)])


def test_role_gates_require_verified_lock_evidence(tmp_path):
    from geobench.preflight import assess_readiness
    from geobench.artifacts import claim_writer, staging_path, publish_lock, sha256_file
    evidence={}
    for key in ('V01','V02','V03','V04','V05','V07_base','V08','V09','V13'):
        path=tmp_path/'deployment'/key
        token=claim_writer(path,key); stage=staging_path(path,token)
        (stage/'evidence.json').write_text(json.dumps({'status':'verified','verification':key,'evidence_files':['observation.txt']}))
        (stage/'observation.txt').write_text('fixture observation')
        lock=publish_lock(path,{'identity':key,'files':['evidence.json','observation.txt'],'dependencies':{},'claim':token})
        evidence[key]={'path':lock.relative_to(tmp_path).as_posix(),'sha256':sha256_file(lock)}
    result=assess_readiness(tmp_path,evidence)
    assert not result['roles']['classifier'] and not result['roles']['diffusion']
    assert result['checks']['V05'] == 'evidence_present'
    assert not result['roles']['dino'] and result['checks']['V06']=='pending'
    (tmp_path/'deployment/V05/evidence.json').write_text('changed')
    with pytest.raises(ValueError): assess_readiness(tmp_path,evidence)


def test_snapshot_rejects_unlisted_files(tmp_path):
    from geobench.preflight import verify_snapshot
    import hashlib
    (tmp_path/'a').write_text('a'); (tmp_path/'b').write_text('b')
    descriptor={'repository':'example/model','revision':'a'*40,'files':{'a':hashlib.sha256(b'a').hexdigest()}}
    with pytest.raises(ValueError): verify_snapshot(tmp_path,descriptor)


def test_preflight_cli_produces_a_locked_pending_report(tmp_path, monkeypatch, capsys):
    from geobench.cli import main
    monkeypatch.setenv('GEOBENCH_OWNER_TOKEN','fixture-owner')
    assert main(['preflight','--root',str(tmp_path)]) == 0
    lock = tmp_path/'deployment/preflight/lock.json'
    assert str(lock) in capsys.readouterr().out
    assert verify_lock(lock, boundary=tmp_path)['identity'] == 'deployment-preflight'


def test_prompt_audit_detects_overflow_without_changing_text():
    from geobench.preflight import audit_prompts
    class Tokenizer:
        def __call__(self, text, truncation=False):
            assert truncation is False
            return {'input_ids': list(range(78 if 'long' in text else 3))}
    result=audit_prompts(Tokenizer(), {'base':['normal'], 'geo':['long prompt']})
    assert result['overflow_roles']==['geo']
    assert result['records'][1]['text']=='long prompt'


def test_snapshot_accepts_only_symlinks_inside_explicit_cache(tmp_path):
    from geobench.preflight import verify_snapshot
    import hashlib
    cache=tmp_path/'cache'; cache.mkdir(); blobs=cache/'blobs'; blobs.mkdir(); snap=cache/'snapshots'/'a'; snap.mkdir(parents=True)
    (blobs/'data').write_bytes(b'weights')
    try: (snap/'weights').symlink_to(blobs/'data')
    except OSError: pytest.skip('symlink creation unavailable')
    desc={'repository':'example/model','revision':'a'*40,'files':{'weights':hashlib.sha256(b'weights').hexdigest()}}
    assert verify_snapshot(snap,desc,cache_root=cache)['files']==desc['files']
    with pytest.raises(ValueError): verify_snapshot(snap,desc,cache_root=snap)
def test_storage_gate_does_not_require_operator_waived_quota_inspection():
    from geobench.preflight import CONFORMANCE_CHECKS
    assert CONFORMANCE_CHECKS['V02'] == {
        'storage_bytes_inodes_available', 'compute_visibility',
        'atomic_publication', 'exclusive_ownership',
    }
