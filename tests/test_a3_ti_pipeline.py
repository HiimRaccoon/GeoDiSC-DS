import copy
import csv
import hashlib
import io
import json
from pathlib import Path

import pytest
import torch
from PIL import Image


def module():
    from experiments import a3_ti
    return a3_ti


def table(rows,fields=None):
    out=io.StringIO(newline='')
    writer=csv.DictWriter(out,fields or list(rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    return out.getvalue().encode()


@pytest.fixture
def ti_inputs(tmp_path,monkeypatch):
    from geobench.artifacts import publish_records,sha256_file
    from geobench.images import decoded_pixel_sha256
    from geobench.config import verified_configuration
    monkeypatch.setattr('geobench.deployment.capture_runtime',lambda **kwargs:{'fixture':'ti-runtime'})
    root=tmp_path/'root';root.mkdir()
    dataset=tmp_path/'dataset';dataset.mkdir()
    train=[];groups=[]
    for c in range(124):
        path=dataset/f'{c}.png';Image.new('RGB',(8,8),(c,40,80)).save(path)
        train.append(dict(image_id=f'real-{c}',relative_path=path.name,class_id=str(c),class_name=f'Country{c}',
            width='8',height='8',split='train',is_synthetic='false',
            sha256=sha256_file(path),decoded_pixel_sha256=decoded_pixel_sha256(path)))
        groups.append(dict(class_id=str(c),class_name=f'Country{c}',n_train='1',
            n_original='2' if c==0 else '1',singleton='false' if c==0 else 'true',group='extreme-tail'))
    def lock(relative,identity,files,deps=None,name='lock.json'):
        path=publish_records(root,relative,identity,files,deps or {},owner_token='fixture',lock_name=name)
        return path, {path.relative_to(root).as_posix():sha256_file(path)}
    ready,_=lock('deployment/data_readiness','data-readiness',{'V01.json':json.dumps({'dataset_root':str(dataset)}).encode()})
    data,dep=lock('splits','common-data:fixture',{'train.csv':table(train),
        'val.csv':table([],list(train[0])),'test.csv':table([],list(train[0])),
        'class_groups.csv':table(groups),'configuration.json':json.dumps(verified_configuration()).encode()})
    e0,e0dep=lock('pools/E0','e0:fixture',{'pool.json':json.dumps({'manifest_sha256':sha256_file(data.parent/'train.csv')}).encode()},dep,'pool_lock.json')
    lock('pools/E1','e1',{'manifest.csv':b'image_id,class_id,sample_type\n'},{**dep,**e0dep},'pool_lock.json')
    model,_=lock('models/sd15','sd15-snapshot',{'model.json':json.dumps(dict(family='stable-diffusion-v1-5',
        repository='fixture/sd15',revision='a'*40,snapshot='snapshot')).encode(),'snapshot/model_index.json':b'{}'})
    bank,bankdep=lock('augmentation/E3/A2/references','reference-bank',{'manifest.csv':b'image_id,class_id,sha256,decoded_pixel_sha256\n'},dep,'bank_lock.json')
    lock('augmentation/E3/A2','mining',{'confusers.json':json.dumps({str(c):(c+1)%124 for c in range(124)}).encode()},bankdep,'mining_lock.json')
    lock('tuning/E2/selection','selected-strength',{'selected_strength.json':b'{"selected_strength":0.35}'},dep,'selection_lock.json')
    monkeypatch.setattr('geobench.selection.verify_selected_strength',lambda root:{'selected_strength':.35})
    return root,dataset,train,groups


def test_ti_config_strict_and_baseline_configuration_unchanged():
    m=module()
    before=Path('configs/methods.json').read_bytes()
    config=m.configuration()
    assert config['learning_rate']==.002 and config['optimizer_steps']==1000
    assert config['micro_batch_size']*config['gradient_accumulation_steps']==4
    assert config['scale_lr'] is False and config['horizontal_flip'] is False
    bad=copy.deepcopy(config);bad['learning_rate']=.0005
    with pytest.raises(ValueError):m.configuration(bad)
    assert Path('configs/methods.json').read_bytes()==before


def test_prepare_freezes_exact_training_country_union_and_separate_policy(ti_inputs):
    from geobench.artifacts import verify_lock
    root,dataset,train,groups=ti_inputs;m=module()
    path=m.prepare_ti(root,owner_token='fixture')
    locked=verify_lock(path,boundary=root)
    protocol=json.loads(path.with_name('protocol.json').read_text())
    assert protocol['countries']==[0,1]
    assert protocol['targets']==[0]
    assert protocol['configuration']['optimizer_steps']==1000
    assert locked['dependencies']['splits/lock.json']
    assert locked['dependencies']['augmentation/E3/A2/mining_lock.json']
    assert m.prepare_ti(root,owner_token='fixture')==path
    assert not (root/'augmentation/E3/A3').exists()


def test_protocol_rejects_synthetic_or_holdout_inputs(ti_inputs):
    root,dataset,train,groups=ti_inputs;m=module()
    for change in ({'split':'test'},{'is_synthetic':'true'},{'sample_type':'traditional'}):
        bad=[{**train[0],**change}]
        with pytest.raises(ValueError):m.validate_rows(bad,0,train)
    assert m.validate_rows([train[0]],0,train)==[train[0]]
    with pytest.raises(ValueError):m.validate_rows([train[1]],0,train)


def test_bundle_refuses_incomplete_country_bank(ti_inputs):
    root,*_=ti_inputs;m=module();m.prepare_ti(root,owner_token='fixture')
    with pytest.raises((ValueError,FileNotFoundError)):m.freeze_embeddings(root,owner_token='fixture')
    assert not (root/'augmentation/E3/TI/bundle/lock.json').exists()


def test_token_routing_preserves_manual_templates_and_restores_shared_provider(monkeypatch):
    from geobench.augmentation import diffusion
    m=module();calls=[]
    def image(source,country,strength,**kwargs):
        calls.append((country,kwargs));return 'fixture'
    def load(snapshot):return 'runtime'
    monkeypatch.setattr(diffusion,'generate_image',image)
    monkeypatch.setattr(diffusion,'_load_runtime',load)
    mapping={'Vietnam':'<geo_001>','Thailand':'<geo_002>'}
    with m.token_provider(mapping,lambda runtime:runtime):
        assert diffusion.generate_image(None,'Vietnam',.35,confuser_country='Thailand',variant='A3')=='fixture'
        assert calls[0][0]=='<geo_001>'
        assert calls[0][1]['confuser_country']=='<geo_002>'
        assert calls[0][1]['variant']=='A3'
    assert diffusion.generate_image is image and diffusion._load_runtime is load
    with m.token_provider(mapping,lambda runtime:runtime):
        with pytest.raises(ValueError):diffusion.generate_image(None,'Missing',.35,confuser_country='Thailand')


class BundleTokenizer:
    model_max_length=77
    def __init__(self):self.vocab={'the':0,'other':1}
    def __len__(self):return len(self.vocab)
    def add_tokens(self,name):
        if name in self.vocab:return 0
        self.vocab[name]=len(self.vocab);return 1
    def convert_tokens_to_ids(self,name):return self.vocab[name]
    def encode(self,text,add_special_tokens=False):return [self.vocab[text]]
    def __call__(self,text,**kwargs):return {'input_ids':[0,1]}


class BundleEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__();self.embedding=torch.nn.Embedding(2,768)
    def get_input_embeddings(self):return self.embedding
    def resize_token_embeddings(self,count):
        before=self.embedding.weight.detach().clone()
        self.embedding=torch.nn.Embedding(count,768)
        with torch.no_grad():self.embedding.weight[:len(before)].copy_(before)


def train_fixture_tokens(m,root,monkeypatch):
    calls=[]
    monkeypatch.setattr(m,'load_components',lambda snapshot:{})
    def fit(components,rows,load_image,path,**kwargs):
        image=load_image(rows[0])
        assert image.shape==(3,8,8) and image.dtype==torch.float32
        assert kwargs['steps']==1000 and kwargs['accumulation']==4
        calls.append(kwargs['class_id'])
        torch.save({'identity':kwargs['identity'],'completed_steps':1000},path)
        return dict(vector=torch.full((768,),kwargs['class_id']/100,dtype=torch.float32),
                    history=[dict(step=1000,loss=.1)],exposures={rows[0]['image_id']:4000},completed_steps=1000,
                    token_identity=dict(token=m.ti.token_name(kwargs['class_id']),token_id=2,
                        initializer='the',initializer_id=0,initial_embedding_sha256='a'*64))
    monkeypatch.setattr(m.ti,'train_embedding',fit)
    monkeypatch.setattr(m,'load_tokenizer',lambda snapshot:BundleTokenizer())
    for country in (0,1):m.train_token(root,country,owner_token='fixture',device='cpu')
    return calls


def test_country_export_bundle_generation_and_a4_share_exact_pool(ti_inputs,monkeypatch):
    from geobench.artifacts import verify_lock
    from geobench.augmentation import diffusion
    root,*_=ti_inputs;m=module();m.prepare_ti(root,owner_token='fixture')
    calls=train_fixture_tokens(m,root,monkeypatch)
    assert calls==[0,1]
    bank=m.freeze_embeddings(root,owner_token='fixture')
    verify_lock(bank,boundary=root)
    metadata=json.loads(bank.with_name('bundle.json').read_text())
    assert metadata['countries']==[0,1]
    assert [metadata['tokens'][str(c)]['token_id'] for c in (0,1)]==[2,3]
    assert [record['token_identity']['token_id'] for record in metadata['training']]==[2,2]
    prompts=json.loads(bank.with_name('prompts.json').read_text())
    assert prompts['training']==[m.ti.PROMPT.format(token=m.ti.token_name(c)) for c in (0,1)]
    audit=json.loads(bank.with_name('token_audit.json').read_text())
    training=[record for record in audit['records'] if record['role']=='training']
    assert [record['text'] for record in training]==prompts['training']
    assert all(record['count']==2 and record['token_ids']==[0,1] for record in training)
    assert set(torch.load(bank.with_name('embeddings.pt'),weights_only=True))=={'<geo_000>','<geo_001>'}
    observed=[]
    def sample(source,country,strength,**kwargs):
        observed.append((country,kwargs['confuser_country'],kwargs['variant']))
        return torch.full((3,8,8),.1+kwargs['slot']/10),{'guidance':[{'step':0,'gamma':0.}]}
    monkeypatch.setattr(diffusion,'_load_runtime',lambda snapshot:dict(tokenizer=BundleTokenizer(),text_encoder=BundleEncoder(),device='cpu'))
    monkeypatch.setattr(diffusion,'generate_image',sample)
    monkeypatch.setattr('geobench.deployment.capture_runtime',lambda **kwargs:{'fixture':'ti-runtime'})
    pool=m.generate(root,owner_token='fixture')
    saved=verify_lock(pool,boundary=root)
    assert saved['identity']=='pool:E3-A3-TI'
    assert observed==[('<geo_000>','<geo_001>','A3')]*4
    manifest=m.read_rows(pool.with_name('manifest.csv'))
    assert len(manifest)==128 and sum(r['sample_type']=='final_synthetic' for r in manifest)==4
    alias=verify_lock(root/'pools/E3-A4-TI/pool_lock.json',boundary=root)
    info=json.loads((root/'pools/E3-A4-TI/pool.json').read_text())
    assert info['canonical_pool']=='pools/E3-A3-TI/pool_lock.json'
    assert info['manifest_sha256']==hashlib.sha256(pool.with_name('manifest.csv').read_bytes()).hexdigest()
    assert alias['dependencies']=={'pools/E3-A3-TI/pool_lock.json':hashlib.sha256(pool.read_bytes()).hexdigest()}
    assert not (root/'augmentation/E3/A3').exists()
    assert m.generate(root,owner_token='fixture')==pool and len(observed)==4


def test_country_export_recovers_interrupted_final_publication(ti_inputs,monkeypatch):
    root,*_=ti_inputs;m=module();m.prepare_ti(root,owner_token='fixture')
    original=m.publish_lock
    def interrupt(target,descriptor):
        if str(target).endswith('/countries/0'):raise InterruptedError('publication interrupted')
        return original(target,descriptor)
    monkeypatch.setattr(m,'publish_lock',interrupt)
    with pytest.raises(InterruptedError):train_fixture_tokens(m,root,monkeypatch)
    monkeypatch.setattr(m,'publish_lock',original)
    assert m.train_token(root,0,owner_token='fixture',device='cpu').exists()


def test_protocol_rejects_fitting_software_runtime_drift(ti_inputs,monkeypatch):
    root,*_=ti_inputs;m=module()
    monkeypatch.setattr('geobench.deployment.capture_runtime',lambda **kwargs:{'software':'original'})
    m.prepare_ti(root,owner_token='fixture')
    monkeypatch.setattr('geobench.deployment.capture_runtime',lambda **kwargs:{'software':'changed'})
    with pytest.raises(ValueError,match='runtime'):m.protocol(root)


def test_fitting_rejects_unlisted_preferred_snapshot_weights(ti_inputs,monkeypatch):
    root,*_=ti_inputs;m=module();m.prepare_ti(root,owner_token='fixture')
    (root/'models/sd15/snapshot/preferred.safetensors').write_bytes(b'unlocked replacement')
    loaded=[]
    monkeypatch.setattr(m,'load_components',lambda snapshot:loaded.append(snapshot) or {})
    with pytest.raises(ValueError,match='snapshot'):m.train_token(root,0,owner_token='fixture',device='cpu')
    assert not loaded


@pytest.mark.parametrize('extra',['2','001','foreign'])
def test_bundle_rejects_unexpected_country_directories(ti_inputs,monkeypatch,extra):
    root,*_=ti_inputs;m=module();m.prepare_ti(root,owner_token='fixture')
    train_fixture_tokens(m,root,monkeypatch)
    (root/m.PREFIX/'countries'/extra).mkdir()
    with pytest.raises(ValueError,match='countr'):
        m.freeze_embeddings(root,owner_token='fixture')
    assert not (root/m.PREFIX/'bundle/lock.json').exists()


@pytest.mark.parametrize('field,bad',[
    ('initializer','road'),('initializer_id',1),('token_id',3),
    ('initial_embedding_sha256','bad'),('initial_embedding_sha256','b'*64)])
def test_bundle_rejects_incompatible_fit_token_initializer_identity(ti_inputs,monkeypatch,field,bad):
    from geobench.artifacts import sha256_file
    root,*_=ti_inputs;m=module();m.prepare_ti(root,owner_token='fixture')
    train_fixture_tokens(m,root,monkeypatch)
    path=root/m.PREFIX/'countries/1/training.json'
    record=json.loads(path.read_text());record['token_identity'][field]=bad
    path.write_bytes(m.encoded(record))
    lock=path.with_name('lock.json');locked=json.loads(lock.read_text())
    locked['files']['training.json']=sha256_file(path);lock.write_bytes(m.encoded(locked))
    with pytest.raises(ValueError,match='initializer|token'):
        m.freeze_embeddings(root,owner_token='fixture')
    assert not (root/m.PREFIX/'bundle/lock.json').exists()


def test_bundle_uses_encoded_initializer_id_instead_of_raw_bpe_fragment(ti_inputs,monkeypatch):
    root,*_=ti_inputs;m=module();m.prepare_ti(root,owner_token='fixture')
    train_fixture_tokens(m,root,monkeypatch)

    class WordEndTokenizer(BundleTokenizer):
        def convert_tokens_to_ids(self,name):
            return 1 if name=='the' else super().convert_tokens_to_ids(name)

    monkeypatch.setattr(m,'load_tokenizer',lambda snapshot:WordEndTokenizer())
    path=m.freeze_embeddings(root,owner_token='fixture')
    metadata=json.loads(path.with_name('bundle.json').read_text())
    assert all(record['token_identity']['initializer_id']==0 for record in metadata['training'])


def test_bundle_rejects_initializer_that_encodes_to_multiple_tokens(ti_inputs,monkeypatch):
    root,*_=ti_inputs;m=module();m.prepare_ti(root,owner_token='fixture')
    train_fixture_tokens(m,root,monkeypatch)

    class SplitInitializerTokenizer(BundleTokenizer):
        def encode(self,text,add_special_tokens=False):return [0,1]

    monkeypatch.setattr(m,'load_tokenizer',lambda snapshot:SplitInitializerTokenizer())
    with pytest.raises(ValueError,match='initializer'):
        m.freeze_embeddings(root,owner_token='fixture')
