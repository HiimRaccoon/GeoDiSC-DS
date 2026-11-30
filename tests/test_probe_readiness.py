import pytest
from geobench.preflight import assess_readiness
from probe_evidence import evidence_fixture


def independent_role_evidence(root,monkeypatch):
    import json
    from geobench.artifacts import publish_records,sha256_file
    classifier,profile=evidence_fixture(root,monkeypatch,'classifier')
    dino_profile=dict(profile,memory='32G')
    def change(probe,record,deps):
        record['profile']=dino_profile
        probe['allocation']['memory']='32G'
    dino,_=evidence_fixture(root,monkeypatch,'dino',change=change)
    evidence={**classifier,**dino}
    original=root/evidence['V03']['path']
    record=json.loads((original.parent/'evidence.json').read_text())
    record['role_profiles']={'dino':dino_profile}
    site=publish_records(root,'evidence/role-site','V03',
        {'evidence.json':json.dumps(record).encode(),'observations.txt':b'fixture'}, {},owner_token='fixture')
    evidence['V03']={'path':site.relative_to(root).as_posix(),'sha256':sha256_file(site)}
    return evidence,profile,dino_profile


def test_readiness_accepts_separately_reviewed_role_profiles(tmp_path,monkeypatch):
    evidence,_,_=independent_role_evidence(tmp_path,monkeypatch)
    roles=assess_readiness(tmp_path,evidence)['roles']
    assert roles['classifier'] and roles['dino']


def test_profile_inspection_accepts_independent_roles_under_reviewed_primary_profile(tmp_path,monkeypatch):
    evidence,profile,_=independent_role_evidence(tmp_path,monkeypatch)
    assert assess_readiness(tmp_path,evidence,expected_profile=profile)['roles']['dino']


@pytest.mark.parametrize('role',['classifier','dino'])
def test_requested_allocation_only_constrains_requested_role(tmp_path,monkeypatch,role):
    evidence,classifier_profile,dino_profile=independent_role_evidence(tmp_path,monkeypatch)
    profile=classifier_profile if role=='classifier' else dino_profile
    assert assess_readiness(tmp_path,evidence,expected_profile=profile,expected_roles={role})['roles'][role]


def test_mixed_role_allocation_must_match_each_reviewed_profile(tmp_path,monkeypatch):
    evidence,profile,_=independent_role_evidence(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='profile'):
        assess_readiness(tmp_path,evidence,expected_profile=profile,expected_roles={'classifier','dino'})


@pytest.mark.parametrize('role',['classifier','diffusion','dino'])
def test_readiness_accepts_complete_role_workload_bound_to_actual_profile(tmp_path,monkeypatch,role):
    evidence,profile=evidence_fixture(tmp_path,monkeypatch,role)
    assert assess_readiness(tmp_path,evidence,expected_profile=profile)['roles'][role]


@pytest.mark.parametrize('role',['classifier','diffusion','dino'])
@pytest.mark.parametrize('mutation',[
    'expected_profile','allocation','runtime','packages','code','cuda','model','configuration','data_dependency',
    'input_dependency','memory','warmup','throughput','coverage',
])
def test_readiness_rejects_flags_without_matching_runtime_resources_and_workload(tmp_path,monkeypatch,role,mutation):
    def change(probe,record,deps):
        if mutation=='expected_profile':record['profile']['memory']='32G'
        elif mutation=='allocation':probe['allocation']['gres']='gpu:7g.141gb:1'
        elif mutation=='runtime':probe['execution_runtime']['device']='different GPU'
        elif mutation=='packages':probe['execution_runtime']['environment']['packages']['torch']['version']='changed'
        elif mutation=='code':probe['execution_runtime']['code_sha256']['probes.py']='0'*64
        elif mutation=='cuda':probe['execution_runtime']['cuda']='changed'
        elif mutation=='model':record['model_lock']='models/other/lock.json'
        elif mutation=='configuration':probe['configuration_sha256']['methods']='0'*64
        elif mutation=='data_dependency':deps.pop('splits/lock.json')
        elif mutation=='input_dependency':deps.pop('deployment/probe_inputs/'+role+'/lock.json')
        elif mutation=='memory':probe['max_memory_bytes']=probe['execution_runtime']['device_memory_bytes']+1
        elif mutation=='warmup':probe['warmup_discarded']=False
        elif mutation=='throughput':probe['examples_per_second']=float('inf')
        elif mutation=='coverage':probe['observations'].pop()
    evidence,_=evidence_fixture(tmp_path,monkeypatch,role,change=change)
    with pytest.raises(ValueError):assess_readiness(tmp_path,evidence)


def test_readiness_rejects_different_requested_submission_profile(tmp_path,monkeypatch):
    evidence,profile=evidence_fixture(tmp_path,monkeypatch,'diffusion');profile=dict(profile,memory='32G')
    with pytest.raises(ValueError):assess_readiness(tmp_path,evidence,expected_profile=profile)


@pytest.mark.parametrize('mutation',['package','source','cuda','oversized_gpu','missing_driver'])
def test_readiness_rejects_incompatible_runtime_even_when_review_record_matches(tmp_path,monkeypatch,mutation):
    def change(probe,record,deps):
        runtime=probe['execution_runtime']
        if mutation=='package':runtime['environment']['packages']['torch']['version']='different'
        elif mutation=='source':runtime['code_sha256']['probes.py']='0'*64
        elif mutation=='cuda':runtime['cuda']='different'
        elif mutation=='oversized_gpu':runtime['device_memory_bytes']=141*1024**3
        elif mutation=='missing_driver':runtime['driver_version']=None
        import copy
        record['execution_runtime']=copy.deepcopy(runtime)
    evidence,_=evidence_fixture(tmp_path,monkeypatch,'diffusion',change=change)
    with pytest.raises(ValueError):assess_readiness(tmp_path,evidence)


@pytest.mark.parametrize('mutation',['source_country','confuser_country','source_shape','native_padding','branches','steps','variant'])
def test_diffusion_readiness_checks_observed_geometry_labels_and_guidance(tmp_path,monkeypatch,mutation):
    def change(probe,record,deps):
        row=probe['observations'][0]
        if mutation=='source_country':row['country']='b'
        elif mutation=='confuser_country':row['confuser_country']='unknown-country'
        elif mutation=='source_shape':row['shape']=[3,384,896]
        elif mutation=='native_padding':row['padding']['padded_size']=[896,384]
        elif mutation=='branches':row['branches']=2
        elif mutation=='steps':row['active_steps']=50
        else:row['variant']='E2'
    evidence,_=evidence_fixture(tmp_path,monkeypatch,'diffusion',change=change)
    with pytest.raises(ValueError):assess_readiness(tmp_path,evidence)


@pytest.mark.parametrize('geo_overflow',[False,True])
def test_geo_prompt_overflow_only_blocks_geo_diffusion_readiness(tmp_path,monkeypatch,geo_overflow):
    from geobench.config import METHODS
    def change(probe,record,deps):
        prompts={'base':['',*[METHODS['diffusion']['prompt'].format(country_name=name) for name in ('a','b')]],
                 'geo':[METHODS['geo']['negative_prompt'],*[METHODS['geo']['prompt'].format(country_name=name) for name in ('a','b')]]}
        probe['prompt_audit']={'overflow_roles':['geo'] if geo_overflow else [],'records':[
            {'role':role,'text':text,'count':80 if role=='geo' and geo_overflow else 3,
             'token_ids':list(range(80 if role=='geo' and geo_overflow else 3))}
            for role,texts in prompts.items() for text in texts]}
        if geo_overflow:
            probe['observations']=[row for row in probe['observations'] if row['variant']=='A2']
            probe['measured_examples']=6;probe['examples_per_second']=.5
    evidence,profile=evidence_fixture(tmp_path,monkeypatch,'diffusion',change=change)
    roles=assess_readiness(tmp_path,evidence,expected_profile=profile)['roles']
    assert roles['diffusion'] and roles['diffusion_geo'] is (not geo_overflow)


def test_partial_diffusion_coverage_cannot_claim_geo_scope_without_prompt_audit(tmp_path,monkeypatch):
    def change(probe,record,deps):
        probe['observations']=[row for row in probe['observations'] if row['variant']=='A2']
        probe['measured_examples']=6;probe['examples_per_second']=.5
    evidence,_=evidence_fixture(tmp_path,monkeypatch,'diffusion',change=change)
    with pytest.raises(ValueError,match='coverage'):
        assess_readiness(tmp_path,evidence)
