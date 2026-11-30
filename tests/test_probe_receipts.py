"""A reviewed rerun selects its own receipt while earlier observations remain locked."""
import json
from geobench.artifacts import publish_records,sha256_file,verify_lock
from geobench.preflight import assess_readiness
from probe_evidence import evidence_fixture


def test_deployment_artifact_root_uses_a_nonhidden_project_directory(tmp_path):
    hidden=tmp_path/'.uit/artifacts'
    lock=publish_records(hidden,'models/example','model',{'model.json':b'{}'},{},owner_token='fixture')
    import pytest
    with pytest.raises(ValueError,match='authoritative'):
        verify_lock(lock,boundary=hidden)
    root=tmp_path/'uit-artifacts'
    lock=publish_records(root,'models/example','model',{'model.json':b'{}'},{},owner_token='fixture')
    assert verify_lock(lock,boundary=root)['identity']=='model'


def test_readiness_follows_explicit_versioned_probe_for_changed_profile(tmp_path,monkeypatch):
    evidence,profile=evidence_fixture(tmp_path,monkeypatch,'classifier')
    original=tmp_path/'deployment/probes/classifier/lock.json'
    original_hash=sha256_file(original)
    lock=verify_lock(original,boundary=tmp_path)
    observed=json.loads((original.parent/'probe.json').read_text())
    observed['job_id']='124'
    observed['allocation'].update(job_id='124',memory='128G')
    versioned=publish_records(tmp_path,'deployment/probes/classifier/observations/mig3-more-host-memory',
        'probe:classifier',{'probe.json':json.dumps(observed).encode()},lock['dependencies'],owner_token='fixture')
    profile=dict(profile,memory='128G')
    for name in ('V03','V09'):
        previous=tmp_path/evidence[name]['path']
        record=json.loads((previous.parent/'evidence.json').read_text())
        record['profile']=profile
        dependencies={}
        if name=='V09':
            record['probe_lock']=versioned.relative_to(tmp_path).as_posix()
            dependencies[record['probe_lock']]=sha256_file(versioned)
        updated=publish_records(tmp_path,'evidence/profile-rerun/'+name,name,
            {'evidence.json':json.dumps(record).encode(),'observations.txt':b'fixture'},dependencies,owner_token='fixture')
        evidence[name]={'path':updated.relative_to(tmp_path).as_posix(),'sha256':sha256_file(updated)}
    assert assess_readiness(tmp_path,evidence,expected_profile=profile,expected_roles={'classifier'})['roles']['classifier']
    assert sha256_file(original)==original_hash
