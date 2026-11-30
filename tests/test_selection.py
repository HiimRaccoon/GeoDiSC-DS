import pytest
from geobench.selection import select_strength


def records():
    return [{'strength':strength, 'seed':seed, 'tail_f1':score, 'complete':True}
            for strength,score in ((.25,.4),(.35,.5),(.5,.5)) for seed in (2027,)]


def test_selects_tuning_seed_tail_score_with_smaller_strength_tie():
    result=select_strength(records())
    assert result['strength']==.35
    assert result['scores']=={.25:.4,.35:.5,.5:.5}


def test_official_training_seeds_cannot_enter_tuning_selection():
    for seed in (42,123,2026):
        with pytest.raises(ValueError):
            select_strength([{**row,'seed':seed} for row in records()])


def test_missing_duplicate_failed_and_nonfinite_records_block_selection():
    samples=records()
    with pytest.raises(ValueError): select_strength(samples[:-1])
    with pytest.raises(ValueError): select_strength(samples+[samples[0]])
    failed=records();failed[0]['complete']=False
    with pytest.raises(ValueError): select_strength(failed)
    invalid=records();invalid[0]['tail_f1']=float('nan')
    with pytest.raises(ValueError): select_strength(invalid)


def test_selection_rejects_legacy_or_incomplete_checkpoint_evidence(tmp_path):
    from geobench.artifacts import publish_records,sha256_file
    from geobench.selection import select_strength_from_locks
    with pytest.raises(ValueError,match='three'):
        select_strength_from_locks(tmp_path,[{}]*9)
    refs=[]
    for strength in (.25,.35,.5):
        lock=publish_records(tmp_path,f'tuning/E2/strength_{strength}/seed_2027',f'tuning:E2:{strength}:2027',
            {'history.json':b'[]'}, {},owner_token='fixture',lock_name='checkpoint_lock.json')
        refs.append({'strength':strength,'seed':2027,'path':lock.relative_to(tmp_path).as_posix(),'sha256':sha256_file(lock)})
    with pytest.raises(ValueError,match='incomplete'):
        select_strength_from_locks(tmp_path,refs)


@pytest.mark.parametrize('field,value',[('python',None),('numpy',None),('torch',b''),('loader',b''),('cuda',[b''])])
def test_tuning_rng_state_requires_restorable_generator_states(field,value):
    import torch
    from geobench.selection import _verify_rng
    from geobench.training import _rng_state
    rng=_rng_state(torch.Generator().manual_seed(2027))
    _verify_rng(rng)
    with pytest.raises(ValueError,match='RNG'):_verify_rng({**rng,field:value})


def test_tuning_optimizer_requires_weight_decay_and_parameter_moment_shapes():
    import copy,torch
    from geobench.selection import _verify_optimizer
    from geobench.training import build_optimizer,classifier_update
    from geobench.config import RESEARCH
    model=torch.nn.Linear(3,124);optimizer=build_optimizer(model)
    classifier_update(model,optimizer,torch.ones(1,3),torch.tensor([0]))
    settings={**RESEARCH['classifier']['optimizer'],'weight_decay':1e-4}
    def verify(state):_verify_optimizer(state,list(model.parameters()),step=1,settings=settings,rate=3e-4)
    state=optimizer.state_dict();verify(state)
    bad=copy.deepcopy(state);bad['param_groups'][0]['weight_decay']=0
    with pytest.raises(ValueError,match='optimizer'):verify(bad)
    bad=copy.deepcopy(state);bad['state'][0]['exp_avg']=torch.zeros(1)
    with pytest.raises(ValueError,match='optimizer'):verify(bad)


def test_tuning_anchor_hashes_and_sampler_state_must_match_seed_2027():
    import hashlib,json,torch
    from torch.utils.data import DataLoader
    from geobench.selection import _verify_traversal
    anchors=[{'image_id':str(i)} for i in range(7)]
    generator=torch.Generator().manual_seed(2027)
    loader=DataLoader(anchors,batch_size=128,shuffle=True,generator=generator)
    history=[];best=None
    for epoch in range(1,21):
        ids=[image_id for batch in loader for image_id in batch['image_id']]
        history.append({'anchor_permutation_sha256':hashlib.sha256(json.dumps(ids,separators=(',', ':')).encode()).hexdigest()})
        if epoch==2:best=generator.get_state()
    _verify_traversal(anchors,history,generator.get_state(),best,2)
    history[0]['anchor_permutation_sha256']='a'*64
    with pytest.raises(ValueError,match='traversal'):
        _verify_traversal(anchors,history,generator.get_state(),best,2)


def test_legacy_selection_is_rejected_even_with_a_valid_published_lock(tmp_path):
    from geobench.artifacts import publish_records
    from geobench.bindings import encoded
    from geobench.selection import verify_selected_strength
    publish_records(tmp_path,'tuning/E2/selection','selected-strength',
        {'selected_strength.json':encoded({'selected_strength':.25,'means':{'.25':1},'runs':[{}]*9})},
        {},owner_token='fixture',lock_name='selection_lock.json')
    with pytest.raises(ValueError,match='protocol'):verify_selected_strength(tmp_path)


def test_augmented_entrypoints_share_the_current_selection_guard(tmp_path,monkeypatch):
    import geobench.selection as selection
    from geobench import training,evaluation,bindings,config
    from geobench.augmentation.e3 import generate_e3
    root=tmp_path;folder=root/'runs/E1E2/seed_42';folder.mkdir(parents=True)
    (folder/'descriptor.json').write_text('{}')
    monkeypatch.setattr(config,'resolve_run',lambda *args:{'condition':'E1E2','seed':42})
    def reject(root):raise ValueError('legacy selection protocol')
    monkeypatch.setattr(selection,'verify_selected_strength',reject)
    calls=(lambda:training.train_run(root,'E1E2/42',owner_token='fixture'),
           lambda:evaluation.official_checkpoint(root,'E1E2/42'),
           lambda:bindings.prepare_run(root,'E1E2/42',owner_token='fixture'),
           lambda:bindings.freeze_selected_pool(root,owner_token='fixture'),
           lambda:generate_e3(root,{},variant='A1',owner_token='fixture'))
    for call in calls:
        with pytest.raises(ValueError,match='legacy selection protocol'):call()
