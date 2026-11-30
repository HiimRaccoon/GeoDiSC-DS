import csv,io,json
import torch
import pytest
from PIL import Image
from geobench.artifacts import publish_records,sha256_file
from geobench.images import decoded_pixel_sha256
from geobench.config import METHODS


def diffusion_inputs(tmp_path,monkeypatch,*,missing_size=False,geo_overflow=False,base_overflow=False):
    root=tmp_path/'artifacts';dataset=tmp_path/'dataset';dataset.mkdir()
    def publish(relative,identity,files,dependencies=None):
        return publish_records(root,relative,identity,files,dependencies or {},owner_token='fixture')
    def table(rows):
        out=io.StringIO(newline='');writer=csv.DictWriter(out,list(rows[0]));writer.writeheader();writer.writerows(rows);return out.getvalue().encode()
    rows=[]
    for index,size in enumerate([(8,8),(1536,662)] if missing_size else [(8,8),(1536,662),(1030,703)]):
        path=dataset/f'{index}.png';Image.new('RGB',size).save(path)
        rows.append({'image_id':str(index),'class_id':str(index%2),'class_name':['a','b'][index%2],
            'relative_path':path.name,'width':size[0],'height':size[1],
            'sha256':sha256_file(path),'decoded_pixel_sha256':decoded_pixel_sha256(path)})
    model=publish('models/sd15','sd15-snapshot',{'model.json':json.dumps({'snapshot':'snapshot',
        'family':'stable-diffusion-v1-5','repository':'fixture/sd15','revision':'a'*40}).encode(),'snapshot/config.json':b'{}'})
    model_ref=model.relative_to(root).as_posix()
    publish('deployment/probe_inputs/diffusion','probe-input:diffusion',{'input.json':json.dumps({'model_lock':model_ref}).encode()},{model_ref:sha256_file(model)})
    publish('splits','common-data:fixture',{'train.csv':table(rows),'class_groups.csv':b'class_id,class_name\n0,a\n1,b\n'})
    publish('deployment/data_readiness','data-readiness',{'V01.json':json.dumps({'dataset_root':str(dataset)}).encode()})
    monkeypatch.setenv('SLURM_JOB_ID','123')
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    for name in ('reset_peak_memory_stats','synchronize','empty_cache'):monkeypatch.setattr(torch.cuda,name,lambda:None)
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda:1024)
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda:'fixture GPU')
    monkeypatch.setattr('geobench.deployment.capture_runtime',lambda **kwargs:{'environment':{'packages':{}},'cuda':'12',
        'cudnn':1,'code_sha256':{'probes.py':'a'*64},'device':'fixture GPU','device_memory_bytes':4096,'driver_version':'fixture'})
    monkeypatch.setattr('geobench.deployment.capture_allocation',lambda:{'job_id':'123','account':'uit'},raising=False)
    def tokenizer(text,*,truncation):
        assert truncation is False
        geo=text.startswith(('Realistic','illustration'))
        return {'input_ids':list(range(80 if (geo and geo_overflow) or (not geo and base_overflow) else 3))}
    monkeypatch.setattr('geobench.augmentation.diffusion._load_runtime',lambda snapshot:{'tokenizer':tokenizer})
    def generate(image,country,strength,**kwargs):
        # The shared provider boundary must receive the actual source label.
        assert country==('b' if image.size==(1536,662) else 'a')
        assert kwargs['class_id']==(1 if country=='b' else 0)
        assert kwargs['confuser_country']!=country
        from geobench.images import pad_native
        _,padding=pad_native(image)
        return torch.zeros(3,image.height,image.width),{'active_steps':int(50*strength),'padding':padding,
            'configured_steps':50,'guidance':[{'N':int(50*strength)}]*int(50*strength)}
    monkeypatch.setattr('geobench.augmentation.diffusion.generate_image',generate)
    return root


def test_diffusion_probe_covers_native_sizes_strengths_and_maximum_guidance(tmp_path,monkeypatch):
    from geobench.probes import run_probe
    root=diffusion_inputs(tmp_path,monkeypatch)
    lock=run_probe(root,'diffusion',owner_token='fixture')
    result=json.loads((lock.parent/'probe.json').read_text());observations=result['observations']
    assert len(observations)==12 and result['measured_examples']==12
    assert {(tuple(row['source_size']),row['strength'],row['variant']) for row in observations}=={
        (size,strength,variant) for size in ((1536,662),(1030,703)) for strength in (.25,.35,.5) for variant in ('A2','A3')}
    assert all(row['branches']==3 and row['shape']==[3,*reversed(row['source_size'])] for row in observations)
    assert result['allocation']['job_id']=='123' and result['execution_runtime']['cuda']=='12'


def test_diffusion_probe_refuses_missing_native_size(tmp_path,monkeypatch):
    from geobench.probes import run_probe
    root=diffusion_inputs(tmp_path,monkeypatch,missing_size=True)
    with pytest.raises(ValueError,match='native'):run_probe(root,'diffusion',owner_token='fixture')


def test_geo_overflow_preserves_base_diffusion_probe_and_full_token_evidence(tmp_path,monkeypatch):
    from geobench.probes import run_probe
    root=diffusion_inputs(tmp_path,monkeypatch,geo_overflow=True)
    lock=run_probe(root,'diffusion',owner_token='fixture')
    result=json.loads((lock.parent/'probe.json').read_text())
    assert result['measured_examples']==6 and {row['variant'] for row in result['observations']}=={'A2'}
    assert result['prompt_audit']['overflow_roles']==['geo']
    geo=[row for row in result['prompt_audit']['records'] if row['role']=='geo']
    assert len(geo)==3 and all(row['count']==80 and row['token_ids']==list(range(80)) for row in geo)


def test_base_overflow_still_blocks_diffusion_probe(tmp_path,monkeypatch):
    from geobench.probes import run_probe
    root=diffusion_inputs(tmp_path,monkeypatch,base_overflow=True)
    with pytest.raises(ValueError,match='base.*prompt'):
        run_probe(root,'diffusion',owner_token='fixture')


@pytest.mark.parametrize('receipt_id',[None,'mig7-141-smoke-2'])
def test_probe_rerun_preserves_earlier_receipts_and_binds_new_allocation(tmp_path,monkeypatch,receipt_id):
    from geobench.probes import run_probe
    from geobench.artifacts import verify_lock
    root=diffusion_inputs(tmp_path,monkeypatch)
    legacy=publish_records(root,'deployment/probes/diffusion','probe:diffusion',{'probe.json':b'{"legacy":true}'},{},owner_token='fixture')
    legacy_hash=sha256_file(legacy)
    first=run_probe(root,'diffusion',owner_token='fixture')
    first_hash=sha256_file(first)
    monkeypatch.setenv('SLURM_JOB_ID','124')
    monkeypatch.setattr('geobench.deployment.capture_allocation',lambda:{'job_id':'124','account':'uit','gres':'gpu:7g.141gb:1','memory':'128G'})
    second=run_probe(root,'diffusion',owner_token='fixture',receipt_id=receipt_id)
    assert second!=first and first!=legacy
    assert sha256_file(legacy)==legacy_hash and sha256_file(first)==first_hash
    assert verify_lock(first,boundary=root)['identity']==verify_lock(second,boundary=root)['identity']=='probe:diffusion'
    observed=json.loads((second.parent/'probe.json').read_text())
    assert observed['job_id']=='124' and observed['allocation']['gres']=='gpu:7g.141gb:1'
    assert first.parent.parent==second.parent.parent==root/'deployment/probes/diffusion/observations'
    if receipt_id is not None:assert second.parent.name==receipt_id


@pytest.mark.parametrize('receipt_id',['../outside','/outside','',7])
def test_probe_receipt_id_must_be_one_safe_path_component(tmp_path,receipt_id):
    from geobench.probes import run_probe
    with pytest.raises(ValueError,match='receipt'):
        run_probe(tmp_path,'diffusion',owner_token='fixture',receipt_id=receipt_id)


def test_dino_probe_calls_shared_extractor_and_records_observed_evidence(tmp_path,monkeypatch):
    from geobench.probes import run_probe
    dataset=tmp_path/'dataset';dataset.mkdir();root=tmp_path/'artifacts';root.mkdir()
    path=dataset/'a.png';Image.new('RGB',(8,8)).save(path)
    def publish(relative,identity,files):
        return publish_records(root,relative,identity,files,{},owner_token='fixture')
    model=publish('models/dino','dinov3-snapshot',{'model.json':json.dumps({'snapshot':'snapshot',
        'repository':METHODS['mining']['model'],'revision':METHODS['mining']['revision']}).encode(),'snapshot/config.json':b'{}'})
    publish('deployment/probe_inputs/dino','probe-input:dino',{'input.json':json.dumps({'model_lock':model.relative_to(root).as_posix()}).encode()})
    def table(rows):
        out=io.StringIO(newline='');writer=csv.DictWriter(out,list(rows[0]));writer.writeheader();writer.writerows(rows);return out.getvalue().encode()
    rows=[{'image_id':str(i),'relative_path':'a.png','sha256':sha256_file(path),'decoded_pixel_sha256':decoded_pixel_sha256(path)} for i in range(33)]
    publish('splits','common-data:fixture',{'train.csv':table(rows),'class_groups.csv':b'class_id,class_name\n0,x\n'})
    publish('deployment/data_readiness','data-readiness',{'V01.json':json.dumps({'dataset_root':str(dataset)}).encode()})
    monkeypatch.setenv('SLURM_JOB_ID','fixture');monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    for name in ('reset_peak_memory_stats','synchronize','empty_cache'):monkeypatch.setattr(torch.cuda,name,lambda:None)
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda:1024)
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda:'fixture')
    monkeypatch.setattr('geobench.deployment.capture_allocation',lambda:{'job_id':'fixture'})
    monkeypatch.setattr('geobench.deployment.capture_runtime',lambda **kwargs:{'device':'fixture'})
    monkeypatch.setattr('geobench.augmentation.mining._load_dino',lambda snapshot:(object(),object(),'cpu'))
    calls=[]
    def extract(model,processor,images,device,*,observations=None):
        if observations is not None:observations.append({'pixel_shape':[len(images),3,8,8],'pixel_dtype':'torch.float32'})
        calls.append(len(images));return torch.ones(len(images),768)
    monkeypatch.setattr('geobench.augmentation.mining.extract_cls',extract)
    lock=run_probe(root,'dino',owner_token='fixture')
    result=json.loads((lock.parent/'probe.json').read_text())
    assert calls==[32,32,1] and result['status']=='observed' and result['state_discarded']
    assert result['warmup_discarded'] and result['measured_examples']==33 and result['examples_per_second']>0
