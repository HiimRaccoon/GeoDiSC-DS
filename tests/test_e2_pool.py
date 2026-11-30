import csv, json
from PIL import Image
import signal
import pytest
import torch
from geobench.artifacts import claim_writer, staging_path, publish_lock, sha256_file, verify_lock
from geobench.images import decoded_pixel_sha256
from geobench.augmentation.diffusion import generate_pool, build_hybrid_pool


@pytest.fixture(autouse=True)
def mocked_upstream_strength_search(monkeypatch):
    # These generation fixtures isolate the sampler; production selection has its own integration test.
    monkeypatch.setattr('geobench.selection.verify_selected_strength',
        lambda root:json.loads((root/'tuning/E2/selection/selected_strength.json').read_text()))


def locked(root,relative,identity,files,dependencies=None,name='lock.json'):
    import hashlib
    target=root/relative
    value=hashlib.sha256(b'mining\0fixture').hexdigest() if identity=='mining' else None
    token=claim_writer(target,identity,token=value); stage=staging_path(target,token)
    for filename,content in files.items():
        path=stage/filename; path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(content)
    return publish_lock(target,{'identity':identity,'files':list(files),'dependencies':dependencies or {},'artifact_root':root,'claim':token,'lock_name':name})


def csv_bytes(fields,rows):
    import io
    out=io.StringIO(newline=''); writer=csv.DictWriter(out,fieldnames=fields,lineterminator='\n'); writer.writeheader();writer.writerows(rows)
    return out.getvalue().encode()


@pytest.fixture
def generation_inputs(tmp_path,monkeypatch):
    from geobench.config import verified_configuration
    dataset=tmp_path/'dataset';dataset.mkdir();path=dataset/'one.png';Image.new('RGB',(8,8),(50,60,70)).save(path)
    root=tmp_path/'root'
    row={'image_id':'real','relative_path':'one.png','class_id':'0','class_name':'x','split':'train','is_synthetic':'false',
         'sha256':sha256_file(path),'decoded_pixel_sha256':decoded_pixel_sha256(path)}
    group={'class_id':'0','class_name':'x','n_original':'2','n_train':'1','singleton':'false','group':'extreme-tail'}
    data=locked(root,'splits','common-data:fixture',{'train.csv':csv_bytes(list(row),[row]),'val.csv':csv_bytes(list(row),[]),
        'test.csv':csv_bytes(list(row),[]),'class_groups.csv':csv_bytes(list(group),[group]),'configuration.json':json.dumps(verified_configuration()).encode()})
    e0=locked(root,'pools/E0','e0:fixture',{'pool.json':json.dumps({'manifest_sha256':sha256_file(root/'splits/train.csv')}).encode()},
        {'splits/lock.json':sha256_file(data)},'pool_lock.json')
    locked(root,'pools/E1','e1',{'manifest.csv':b'image_id,class_id,sample_type\n'},
        {'splits/lock.json':sha256_file(data),'pools/E0/pool_lock.json':sha256_file(e0)},'pool_lock.json')
    model=locked(root,'models/sd15','sd15-snapshot',{'model.json':json.dumps({'family':'stable-diffusion-v1-5',
        'repository':'fixture/sd15','revision':'a'*40,'snapshot':'snapshot'}).encode(),'snapshot/config.json':b'{}'})
    class Tokenizer:
        def __call__(self,text,**kwargs):return {'input_ids':[1,2]}
    monkeypatch.setattr('geobench.augmentation.diffusion._load_runtime',lambda snapshot:{'tokenizer':Tokenizer()})
    monkeypatch.setattr('geobench.deployment.capture_runtime',lambda:{'fixture':'generation-ledger'})
    descriptor={'strength':.25,'model_lock':'models/sd15/lock.json','model_sha256':sha256_file(model),'dataset_root':str(dataset)}
    return root,descriptor


def test_cross_strength_duplicates_are_logged_and_accepted(generation_inputs,monkeypatch):
    root,descriptor=generation_inputs
    counters={}
    def image(source,country,strength,**kwargs):
        counters[strength]=counters.get(strength,0)+1
        return torch.full((3,8,8),counters[strength]/10),{}
    monkeypatch.setattr('geobench.augmentation.diffusion.generate_image',image)
    first=generate_pool(root,descriptor,owner_token='fixture')
    second=generate_pool(root,{**descriptor,'strength':.35},owner_token='fixture')
    events=[json.loads(line) for line in (root/'augmentation/E2/strength_0.35/candidates.jsonl').read_text().splitlines()]
    assert len(events)==4 and all(event['status']=='accepted' for event in events)
    assert all(event['cross_variant_duplicates'][0]['strength']==.25 for event in events)
    assert all(event['cross_variant_duplicates'][0]['pixel_match'] for event in events)
    # A newly completed peer must not change the first pool's frozen comparison set on replay.
    assert generate_pool(root,descriptor,owner_token='fixture')==first
    assert generate_pool(root,{**descriptor,'strength':.35},owner_token='fixture')==second
    assert counters=={.25:4,.35:4}


def test_e3_final_duplicate_of_e2_is_logged_and_accepted(generation_inputs,monkeypatch):
    from geobench.augmentation.e3 import generate_e3
    root,descriptor=generation_inputs
    calls=[]
    def image(source,country,strength,**kwargs):
        calls.append(kwargs)
        if kwargs.get('role')=='reference':value=.5+kwargs['slot']/100
        else:value=(kwargs['slot']+1)/10 if 'slot' in kwargs else len(calls)/10
        return torch.full((3,8,8),value),{'guidance':[{'step':0,'gamma':0.,'t_norm':1.}]}
    monkeypatch.setattr('geobench.augmentation.diffusion.generate_image',image)
    e2=generate_pool(root,descriptor,owner_token='fixture')
    locked(root,'tuning/E2/selection','selected-strength',{'selected_strength.json':b'{"selected_strength":0.25}'},
        {e2.relative_to(root).as_posix():sha256_file(e2)},'selection_lock.json')
    generate_e3(root,descriptor,variant='A1',reference=True,owner_token='fixture')
    final=generate_e3(root,descriptor,variant='A1',owner_token='fixture')
    events=[json.loads(line) for line in (final.parent/'candidates.jsonl').read_text().splitlines()]
    assert len(events)==4 and all(event['status']=='accepted' and event['attempt']==0 for event in events)
    assert all(event['cross_variant_duplicates'][0]['variant']=='E2' for event in events)
    assert all(event['cross_variant_duplicates'][0]['pixel_match'] for event in events)
    assert len((final.parent/'guidance.jsonl').read_text().splitlines())==4


@pytest.mark.parametrize('failure_kind',['tensor','holdout'])
def test_post_sampler_failure_retains_candidate_guidance(generation_inputs,monkeypatch,failure_kind):
    from geobench.augmentation.quality import HoldoutCollision
    root,descriptor=generation_inputs
    calls=[]
    provenance={'guidance':[{'step':0,'t_norm':1.,'gamma':0.,'positive_noise_seed':123}]}
    def image(*args,**kwargs):
        calls.append(kwargs)
        return torch.full((3,8,8),float('nan') if failure_kind=='tensor' and len(calls)==1 else len(calls)/10),provenance
    monkeypatch.setattr('geobench.augmentation.diffusion.generate_image',image)
    if failure_kind=='holdout':
        def collision(*args,**kwargs):raise HoldoutCollision('fixture')
        monkeypatch.setattr('geobench.augmentation.quality.audit_candidate',collision)
        with pytest.raises(HoldoutCollision):generate_pool(root,descriptor,owner_token='fixture')
        ledger=root/'augmentation/E2/strength_0.25/.staging/candidates.jsonl'
    else:
        generate_pool(root,descriptor,owner_token='fixture')
        ledger=root/'augmentation/E2/strength_0.25/candidates.jsonl'
    event=json.loads(ledger.read_text().splitlines()[0])
    assert event['provenance']==provenance


def test_interrupted_attempt_replays_same_seed_and_durable_trace_prefix(generation_inputs,monkeypatch):
    root,descriptor=generation_inputs
    calls=[]
    row={'step':0,'N':12,'t_sched':11,'t_norm':1.,'gamma':0.,'positive_noise_seed':123,
         'scheduler_update_index':0,'status':'valid','reason':None}
    failure={**row,'step':1,'scheduler_update_index':None,'status':'interrupted','reason':'fixture interruption'}
    def image(*args,**kwargs):
        calls.append(kwargs['latent_seed'])
        kwargs['diagnostic_callback']([row])
        if len(calls)==1:
            error=RuntimeError('fixture interruption');error.guidance=[row,failure];error.provenance={'guidance':[row,failure]}
            raise error
        return torch.full((3,8,8),(len(calls)-1)/10),{'guidance':[row]}
    monkeypatch.setattr('geobench.augmentation.diffusion.generate_image',image)
    with pytest.raises(RuntimeError,match='fixture interruption'):generate_pool(root,descriptor,owner_token='fixture')
    stage=root/'augmentation/E2/strength_0.25/.staging'
    traces=list((stage/'traces').glob('*/guidance.jsonl'))
    assert len(traces)==1 and len(traces[0].read_text().splitlines())==1
    interrupted=json.loads((stage/'interruptions.jsonl').read_text().splitlines()[0])
    assert interrupted['provenance']['guidance']==[row,failure] and interrupted['attempt']==0
    snapshots=list((stage/'traces').glob('*/interruption_*.jsonl'))
    assert len(snapshots)==1
    failed_steps=[json.loads(line) for line in snapshots[0].read_text().splitlines()]
    assert failed_steps[-1]['step']==1 and failed_steps[-1]['status']=='interrupted'
    generate_pool(root,descriptor,owner_token='fixture')
    assert calls[0]==calls[1] and len(calls)==5
    generation=root/'augmentation/E2/strength_0.25'
    assert len(list((generation/'traces').glob('*/guidance.jsonl')))==4
    assert all(len(path.read_text().splitlines())==1 for path in (generation/'traces').glob('*/guidance.jsonl'))
    assert 'interruptions.jsonl' in verify_lock(generation/'lock.json',boundary=root)['files']
    assert snapshots[0].relative_to(stage).as_posix() in verify_lock(generation/'lock.json',boundary=root)['files']


def test_reference_retry_retains_interrupted_steps_in_flat_aggregate(generation_inputs,monkeypatch):
    from geobench.augmentation.e3 import generate_e3
    root,descriptor=generation_inputs
    calls=[]
    row={'step':0,'N':12,'t_sched':11,'t_norm':1.,'gamma':0.,'scheduler_update_index':0,'status':'valid','reason':None}
    failure={**row,'step':1,'scheduler_update_index':None,'status':'interrupted','reason':'fixture interruption'}
    def image(*args,**kwargs):
        if kwargs.get('role')=='reference':
            calls.append(kwargs['latent_seed'])
            kwargs['diagnostic_callback']([row])
            if len(calls)==1:
                error=RuntimeError('fixture interruption');error.provenance={'guidance':[row,failure]}
                raise error
            return torch.full((3,8,8),.5+kwargs['slot']/100),{'guidance':[row]}
        value=.1+len(finals)/10
        finals.append(1)
        return torch.full((3,8,8),value),{}
    finals=[]
    monkeypatch.setattr('geobench.augmentation.diffusion.generate_image',image)
    e2=generate_pool(root,descriptor,owner_token='fixture')
    locked(root,'tuning/E2/selection','selected-strength',{'selected_strength.json':b'{"selected_strength":0.25}'},
        {e2.relative_to(root).as_posix():sha256_file(e2)},'selection_lock.json')
    with pytest.raises(RuntimeError,match='fixture interruption'):
        generate_e3(root,descriptor,variant='A1',reference=True,owner_token='fixture')
    bank=generate_e3(root,descriptor,variant='A1',reference=True,owner_token='fixture')
    diagnostics=[json.loads(line) for line in (bank.parent/'guidance.jsonl').read_text().splitlines()]
    interrupted=[detail for detail in diagnostics if detail['status']=='interrupted']
    assert len(interrupted)==1 and interrupted[0]['step']==1 and interrupted[0]['attempt']==0
    assert calls[0]==calls[1] and len(calls)==21


@pytest.mark.parametrize('name',[name for name in ('SIGUSR1','SIGTERM') if hasattr(signal,name)])
@pytest.mark.parametrize('stop_slot',[0,3])
def test_generation_signal_finishes_current_slot_and_resumes_remaining_slots(generation_inputs,monkeypatch,name,stop_slot):
    root,descriptor=generation_inputs
    calls=[]
    signum=getattr(signal,name)
    previous=signal.signal(signum,lambda signum,frame:None)
    expected_handler=signal.getsignal(signum)
    def image(*args,**kwargs):
        calls.append(kwargs['latent_seed'])
        if len(calls)==stop_slot+1:signal.getsignal(signum)(signum,None)
        return torch.full((3,8,8),len(calls)/10),{}
    monkeypatch.setattr('geobench.augmentation.diffusion.generate_image',image)
    try:
        with pytest.raises(InterruptedError,match='slot'):
            generate_pool(root,descriptor,owner_token='fixture')
        assert signal.getsignal(signum)==expected_handler
        assert len(calls)==stop_slot+1 and not (root/'pools/E2/strength_0.25/pool_lock.json').exists()
        ledger=root/'augmentation/E2/strength_0.25/.staging/candidates.jsonl'
        events=[json.loads(line) for line in ledger.read_text().splitlines()]
        assert len(events)==stop_slot+1 and all(row['status']=='accepted' and row['attempt']==0 for row in events)
        lock=generate_pool(root,descriptor,owner_token='fixture')
        assert len(calls)==4 and verify_lock(lock,boundary=root)['identity']=='e2:0.25'
        assert signal.getsignal(signum)==expected_handler
    finally:signal.signal(signum,previous)


def test_replay_rejects_truncated_completed_guidance(generation_inputs,monkeypatch):
    root,descriptor=generation_inputs
    rows=[{'step':0,'status':'valid'},{'step':1,'status':'valid'}]
    calls=[]
    def image(*args,**kwargs):
        calls.append(1)
        kwargs['diagnostic_callback'](rows if len(calls)==1 else rows[:1])
        if len(calls)==1:raise RuntimeError('interrupted')
        return torch.full((3,8,8),len(calls)/10),{'guidance':rows[:1]}
    monkeypatch.setattr('geobench.augmentation.diffusion.generate_image',image)
    with pytest.raises(RuntimeError,match='interrupted'):generate_pool(root,descriptor,owner_token='fixture')
    with pytest.raises(ValueError,match='trace replay mismatch'):generate_pool(root,descriptor,owner_token='fixture')
    assert not (root/'augmentation/E2/strength_0.25/lock.json').exists()


@pytest.mark.parametrize('class_count',[1,2])
def test_e2_pool_builds_four_synthetics_from_verified_training_source(tmp_path, monkeypatch,class_count):
    dataset=tmp_path/'dataset'; dataset.mkdir(); image=dataset/'one.png';Image.new('RGB',(8,8),(50,60,70)).save(image)
    row={'image_id':'source','relative_path':'one.png','class_name':'x','class_id':'0','split':'train','sha256':sha256_file(image),'decoded_pixel_sha256':decoded_pixel_sha256(image),'is_synthetic':'false'}
    fields=list(row); groups=[{'class_id':'0','class_name':'x','n_original':'2','n_train':'1','singleton':'false','group':'extreme-tail'}]
    train_rows=[row]
    if class_count==2:
        other=dataset/'two.png';Image.new('RGB',(8,8),(80,90,100)).save(other)
        train_rows.append({**row,'image_id':'source2','relative_path':'two.png','class_name':'y','class_id':'1',
                           'sha256':sha256_file(other),'decoded_pixel_sha256':decoded_pixel_sha256(other)})
        groups.append({**groups[0],'class_id':'1','class_name':'y'})
    root=tmp_path/'artifacts'
    from geobench.config import verified_configuration
    data=locked(root,'splits','common-data:fixture',{'train.csv':csv_bytes(fields,train_rows),'val.csv':csv_bytes(fields,[]),'test.csv':csv_bytes(fields,[]),'class_groups.csv':csv_bytes(list(groups[0]),groups),'configuration.json':json.dumps(verified_configuration()).encode()})
    e0=locked(root,'pools/E0','e0:fixture',{'pool.json':json.dumps({'manifest_sha256':sha256_file(root/'splits/train.csv')}).encode()},{'splits/lock.json':sha256_file(data)},'pool_lock.json')
    e1=locked(root,'pools/E1','e1',{'manifest.csv':b'image_id,class_id,relative_path,sample_type\n'},{'splits/lock.json':sha256_file(data),'pools/E0/pool_lock.json':sha256_file(e0)},'pool_lock.json')
    model=locked(root,'models/sd15','sd15-snapshot',{'model.json':json.dumps({'family':'stable-diffusion-v1-5','repository':'fixture/sd15','revision':'a'*40,'snapshot':'snapshot'}).encode(), 'snapshot/config.json':b'{}'})
    calls=[]
    def fake(image,country,strength,**kwargs):
        from geobench.augmentation.quality import TechnicalRejection
        calls.append((kwargs['vae_seed'],kwargs['latent_seed']))
        if len(calls)<=2:
            raise TechnicalRejection('nonfinite_pixels')
        return torch.full((3,8,8),.2+len(calls)/30), {'configured_steps':50,'active_steps':12,'timesteps':list(range(12))}
    class Tokenizer:
        def __call__(self,text,truncation=False): return {'input_ids':[1,2,3]}
    monkeypatch.setattr('geobench.augmentation.diffusion._load_runtime',lambda path: {'tokenizer':Tokenizer()})
    monkeypatch.setattr('geobench.augmentation.diffusion.generate_image',fake)
    descriptor={'strength':.25,'model_lock':'models/sd15/lock.json','model_sha256':sha256_file(model),'dataset_root':str(dataset)}
    lock=generate_pool(root,descriptor,owner_token='fixture')
    assert verify_lock(lock,boundary=root)['identity']=='e2:0.25'
    with (lock.parent/'manifest.csv').open(newline='') as stream: output=list(csv.DictReader(stream))
    assert len(output)==4*class_count and {r['source_id'] for r in output}=={r['image_id'] for r in train_rows} and len(calls)==4*class_count+2
    ledger=root/'augmentation/E2/strength_0.25/candidates.jsonl'
    events=[json.loads(line) for line in ledger.read_text().splitlines()]
    assert events[0]['reason']=='nonfinite_pixels' and events[1]['attempt']==1
    assert events[2]['attempt']==2 and events[2]['status']=='accepted'
    assert not any(e.get('slot')==0 and e.get('class_id')==0 and e.get('attempt',0)>2 for e in events)
    assert calls[0] != calls[1]
    assert generate_pool(root,descriptor,owner_token='fixture')==lock
    assert len(calls)==4*class_count+2
    runtime_lock=root/'runtime/generation/lock.json'
    generation_lock=root/'augmentation/E2/strength_0.25/lock.json'
    assert verify_lock(lock,boundary=root)['dependencies'][generation_lock.relative_to(root).as_posix()]==sha256_file(generation_lock)
    assert verify_lock(generation_lock,boundary=root)['dependencies']['runtime/generation/lock.json']==sha256_file(runtime_lock)
    runtime=json.loads((runtime_lock.parent/'runtime.json').read_text())
    original_runtime_hash=sha256_file(runtime_lock)
    with monkeypatch.context() as changed:
        changed.setattr('geobench.deployment.capture_runtime',lambda:{**runtime['execution_runtime'],'driver_version':'changed'})
        with pytest.raises(ValueError,match='mismatch'):
            generate_pool(root,{**descriptor,'strength':.35},owner_token='fixture')
    assert sha256_file(runtime_lock)==original_runtime_hash and len(calls)==4*class_count+2
    assert not (root/'augmentation/E2/strength_0.35').exists()
    hybrid=build_hybrid_pool(root,.25,owner_token='fixture')
    assert verify_lock(hybrid,boundary=root)['identity']=='candidate-pool:0.25'
    with (hybrid.parent/'manifest.csv').open(newline='') as stream: combined=list(csv.DictReader(stream))
    assert len(combined)==5*class_count and [row['sample_type'] for row in combined].count('real')==class_count
    locked(root,'tuning/E2/selection','selected-strength',{'selected_strength.json':b'{"selected_strength":0.25}'},
           {lock.relative_to(root).as_posix():sha256_file(lock)},'selection_lock.json')
    generated=[]
    def guided(image,country,strength,**kwargs):
        generated.append(kwargs)
        if kwargs['role']=='reference' and len(generated)==1:value=.3 # selected E2's first accepted pixel
        elif kwargs['role']=='final' and kwargs['class_id']==0 and kwargs['slot']==0 and kwargs['attempt']==0:value=2/255
        else:value=len(generated)/255
        return torch.full((3,8,8),value), {'guidance':[{'gamma':1,'t_norm':0}]}
    monkeypatch.setattr('geobench.augmentation.diffusion.generate_image',guided)
    from geobench.augmentation.e3 import generate_e3
    bank=generate_e3(root,descriptor,variant='A1',reference=True,owner_token='fixture')
    assert verify_lock(bank,boundary=root)['identity']=='reference-bank'
    with (bank.parent/'manifest.csv').open(newline='') as stream: refs=list(csv.DictReader(stream))
    assert len(refs)==20*class_count and {row['sample_type'] for row in refs}=={'reference'}
    assert generated[0]['vae_seed'] != calls[0][0]
    assert generate_e3(root,descriptor,variant='A1',reference=True,owner_token='fixture')==bank
    assert len(generated)==20*class_count+1
    with (bank.parent/'candidates.jsonl').open() as stream:reference_decisions=[json.loads(line) for line in stream]
    assert reference_decisions[0]['reason']=='reference_final_exact_duplicate' and reference_decisions[1]['attempt']==1
    final=generate_e3(root,descriptor,variant='A1',owner_token='fixture')
    assert verify_lock(final,boundary=root)['identity']=='e3-generation:A1'
    with (final.parent/'manifest.csv').open(newline='') as stream: rows=list(csv.DictReader(stream))
    assert len(rows)==4*class_count and {r['sample_type'] for r in rows}=={'final_synthetic'}
    with (final.parent/'candidates.jsonl').open() as stream: decisions=[json.loads(line) for line in stream]
    assert decisions[0]['reason']=='reference_final_exact_duplicate' and decisions[1]['attempt']==1
    assert generated[20*class_count+1]['vae_seed']==calls[0][0]
    from geobench.augmentation.e3 import build_e3_pool
    pool=build_e3_pool(root,'A1',owner_token='fixture')
    assert verify_lock(pool,boundary=root)['identity']=='pool:E3-A1'
    with (pool.parent/'manifest.csv').open(newline='') as stream: membership=list(csv.DictReader(stream))
    assert len(membership)==5*class_count and not any(r['sample_type']=='reference' for r in membership)
    if class_count==2:
        locked(root,'augmentation/E3/A2','mining',{'confusers.json':b'{"0":1,"1":0}'},
               {bank.relative_to(root).as_posix():sha256_file(bank)},'mining_lock.json')
        for variant in ('A2','A3'):
            generated_lock=generate_e3(root,descriptor,variant=variant,owner_token='fixture')
            hybrid=build_e3_pool(root,variant,owner_token='fixture')
            assert verify_lock(hybrid,boundary=root)['identity']==f'pool:E3-{variant}'
            assert generated[-1]['variant']==variant and generated[-1]['confuser_country']=='x'
            assert generate_e3(root,descriptor,variant=variant,owner_token='fixture')==generated_lock
    from geobench.augmentation.quality import TechnicalRejection
    failed=[]
    def reject(*args,**kwargs):
        failed.append(kwargs['latent_seed']);raise TechnicalRejection('nonfinite_pixels')
    monkeypatch.setattr('geobench.augmentation.diffusion.generate_image',reject)
    rejected={**descriptor,'strength':.35}
    with pytest.raises(ValueError,match='shortage'):generate_pool(root,rejected,owner_token='fixture')
    assert len(failed)==5 and not (root/'pools/E2/strength_0.35/pool_lock.json').exists()
    with pytest.raises(ValueError,match='shortage'):generate_pool(root,rejected,owner_token='fixture')
    assert len(failed)==5
    from geobench.augmentation.quality import HoldoutCollision
    collision_calls=[]
    def valid(*args,**kwargs):
        collision_calls.append(1);return torch.full((3,8,8),.85),{}
    def collision(*args,**kwargs):raise HoldoutCollision('fixture holdout collision')
    monkeypatch.setattr('geobench.augmentation.diffusion.generate_image',valid)
    monkeypatch.setattr('geobench.augmentation.quality.audit_candidate',collision)
    collision_descriptor={**descriptor,'strength':.5}
    with pytest.raises(HoldoutCollision):generate_pool(root,collision_descriptor,owner_token='fixture')
    assert len(collision_calls)==1 and not (root/'pools/E2/strength_0.5/pool_lock.json').exists()


def test_generation_never_writes_inside_dataset_root(tmp_path):
    descriptor={'strength':.25,'model_lock':'models/lock.json','model_sha256':'0'*64,'dataset_root':str(tmp_path)}
    with pytest.raises(ValueError,match='separate'):
        generate_pool(tmp_path,descriptor,owner_token='fixture')


def test_e2_cli_requires_owner_before_reading_descriptor(tmp_path,monkeypatch):
    from geobench.cli import main
    monkeypatch.delenv('GEOBENCH_OWNER_TOKEN',raising=False)
    with pytest.raises(ValueError,match='owner token'):
        main(['generate-e2','--root',str(tmp_path),'--descriptor',str(tmp_path/'missing.json')])


def test_singleton_receives_twenty_references_and_no_final_synthetic(tmp_path,monkeypatch):
    from geobench.config import verified_configuration
    from geobench.augmentation.e3 import generate_e3,build_e3_pool
    dataset=tmp_path/'dataset';dataset.mkdir();path=dataset/'one.png';Image.new('RGB',(8,8),(50,60,70)).save(path)
    root=tmp_path/'root'
    row={'image_id':'real','relative_path':'one.png','class_id':'0','class_name':'x','split':'train','is_synthetic':'false',
         'sha256':sha256_file(path),'decoded_pixel_sha256':decoded_pixel_sha256(path)}
    group={'class_id':'0','class_name':'x','n_original':'1','n_train':'1','singleton':'true','group':'extreme-tail'}
    data=locked(root,'splits','common-data:fixture',{'train.csv':csv_bytes(list(row),[row]),'val.csv':csv_bytes(list(row),[]),
        'test.csv':csv_bytes(list(row),[]),'class_groups.csv':csv_bytes(list(group),[group]),'configuration.json':json.dumps(verified_configuration()).encode()})
    e0=locked(root,'pools/E0','e0:fixture',{'pool.json':json.dumps({'manifest_sha256':sha256_file(root/'splits/train.csv')}).encode()},
              {'splits/lock.json':sha256_file(data)},'pool_lock.json')
    locked(root,'pools/E1','e1',{'manifest.csv':b'image_id,class_id,sample_type\n'},
           {'splits/lock.json':sha256_file(data),'pools/E0/pool_lock.json':sha256_file(e0)},'pool_lock.json')
    model=locked(root,'models/sd15','sd15-snapshot',{'model.json':json.dumps({'family':'stable-diffusion-v1-5',
        'repository':'fixture/sd15','revision':'a'*40,'snapshot':'snapshot'}).encode(),'snapshot/config.json':b'{}'})
    class Tokenizer:
        def __call__(self,text,**kwargs):return {'input_ids':[1,2]}
    calls=[]
    monkeypatch.setattr('geobench.augmentation.diffusion._load_runtime',lambda snapshot:{'tokenizer':Tokenizer()})
    def image(*args,**kwargs):
        calls.append(kwargs);return torch.full((3,8,8),len(calls)/255),{}
    monkeypatch.setattr('geobench.augmentation.diffusion.generate_image',image)
    descriptor={'strength':.25,'model_lock':'models/sd15/lock.json','model_sha256':sha256_file(model),'dataset_root':str(dataset)}
    e2=generate_pool(root,descriptor,owner_token='fixture')
    assert len(calls)==0
    locked(root,'tuning/E2/selection','selected-strength',{'selected_strength.json':b'{"selected_strength":0.25}'},
           {e2.relative_to(root).as_posix():sha256_file(e2)},'selection_lock.json')
    bank=generate_e3(root,descriptor,variant='A1',reference=True,owner_token='fixture')
    assert len(calls)==20 and len({c['vae_seed'] for c in calls})==20
    generate_e3(root,descriptor,variant='A1',owner_token='fixture')
    pool=build_e3_pool(root,'A1',owner_token='fixture')
    with (pool.parent/'manifest.csv').open(newline='') as stream:rows=list(csv.DictReader(stream))
    assert len(rows)==1 and rows[0]['sample_type']=='real' and len(calls)==20
