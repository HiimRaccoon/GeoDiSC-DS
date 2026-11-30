import json
import pytest
from geobench.artifacts import claim_writer, staging_path, publish_lock, sha256_file, verify_lock


def test_tuning_protocol_freezes_three_seed_2027_identities(tmp_path):
    from geobench.tuning import prepare_tuning, resolve_tuning
    def make(path, identity, deps=None, name='lock.json'):
        dest=tmp_path/path;token=claim_writer(dest,identity);stage=staging_path(dest,token)
        filename='manifest.csv' if identity.startswith('candidate-pool:') else 'record.json'
        (stage/filename).write_text('image_id,class_id,sample_type\na,0,real\n' if filename=='manifest.csv' else '{}')
        lock=publish_lock(dest,{'identity':identity,'files':[filename],'dependencies':deps or {},
                                'artifact_root':tmp_path,'claim':token,'lock_name':name})
        return lock.relative_to(tmp_path).as_posix(),sha256_file(lock)
    data=make('splits','common-data:'+'a'*64)
    runtime=make('runtime','shared-runtime')
    e0=make('pools/E0','e0:'+'a'*64,{data[0]:data[1]},'pool_lock.json')
    e1=make('pools/E1','e1',{data[0]:data[1],e0[0]:e0[1]},'pool_lock.json')
    make('specs/E1E2','spec:E1E2')
    for seed in (2027,):
        make(f'initializations/seed_{seed}',f'initialization:{seed}',{runtime[0]:runtime[1]})
    for strength in (.25,.35,.5):
        make(f'pools/E1E2/candidates/strength_{strength}',f'candidate-pool:{strength}',
             {data[0]:data[1],e0[0]:e0[1],e1[0]:e1[1]},'pool_lock.json')
    lock=prepare_tuning(tmp_path,owner_token='fixture')
    assert verify_lock(lock,boundary=tmp_path)['identity']=='tuning-protocol:E2'
    protocol=json.loads((lock.parent/'protocol.json').read_text())
    assert len(protocol['runs'])==3 and protocol['seeds']==[2027]
    for strength in (.25,.35,.5):
        for seed in (2027,):
            descriptor=resolve_tuning(tmp_path,strength,seed)
            assert descriptor['strength']==strength and descriptor['seed']==seed
            assert descriptor['dependencies']['pool']['identity']==f'candidate-pool:{strength}'
    with pytest.raises(ValueError): resolve_tuning(tmp_path,.4,2027)
    for seed in (42,123,2026):
        with pytest.raises(ValueError): resolve_tuning(tmp_path,.25,seed)
    assert prepare_tuning(tmp_path,owner_token='fixture')==lock
    from geobench.training import train_tuning
    outside=tmp_path.parent/(tmp_path.name+'-escaped');outside.mkdir()
    parent=tmp_path/'tuning/E2/strength_0.25';parent.mkdir()
    try:(parent/'seed_2027').symlink_to(outside,target_is_directory=True)
    except OSError:pytest.skip('directory symlinks unavailable')
    with pytest.raises(ValueError,match='escapes'):train_tuning(tmp_path,.25,2027,owner_token='fixture')
    assert not (outside/'.writer').exists()


def test_tuning_fairness_requires_generation_lineage_for_synthetic_rows(tmp_path):
    from geobench.artifacts import publish_records
    from geobench.tuning import verify_fairness
    runs=[]
    common={role:{'path':role,'sha256':'a'*64,'identity':role} for role in ('data','runtime','initialization','spec','e1')}
    for strength in (.25,.35,.5):
        path=publish_records(tmp_path,f'pools/E1E2/candidates/strength_{strength}',f'candidate-pool:{strength}',
            {'manifest.csv':b'image_id,class_id,sample_type,source_id\nx,0,final_synthetic,source\n'},
            {},owner_token='fixture',lock_name='pool_lock.json')
        runs.append({'strength':strength,'seed':2027,'dependencies':{**common,'pool':{'path':path.relative_to(tmp_path).as_posix()}}})
    with pytest.raises(ValueError,match='generation lineage'):
        verify_fairness(tmp_path,runs)
