import csv,io,json,random
import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader
from geobench.artifacts import publish_records,sha256_file,verify_lock
from geobench.bindings import encoded,prepare_run
from geobench.images import decoded_pixel_sha256


def test_a4_official_orchestration_matches_uninterrupted_shared_training(tmp_path,monkeypatch):
    # The upstream three-run search is exercised without this seam in test_training_run.py.
    monkeypatch.setattr('geobench.selection.verify_selected_strength',lambda root:{'selected_strength':.25})
    from geobench import training,training_data as td,classifier
    from geobench.config import verified_configuration
    root=tmp_path/'artifacts';root.mkdir();dataset=tmp_path/'dataset';dataset.mkdir()
    def lock(relative,identity,files=None,deps=None,name='lock.json'):
        result=publish_records(root,relative,identity,files or {'record.json':b'{}'},deps or {},owner_token='fixture',lock_name=name)
        return {result.relative_to(root).as_posix():sha256_file(result)}
    def table(rows):
        out=io.StringIO(newline='');writer=csv.DictWriter(out,list(rows[0]));writer.writeheader();writer.writerows(rows);return out.getvalue().encode()
    def picture(path,value):
        path.parent.mkdir(parents=True,exist_ok=True)
        Image.new('RGB',(8,8),(value%256,(value//256)%256,100)).save(path)
        return {'sha256':sha256_file(path),'decoded_pixel_sha256':decoded_pixel_sha256(path)}
    train=[];val=[];synthetic=[];groups=[]
    for c in range(124):
        real=dataset/f'{c}.png';hashes=picture(real,c)
        row={'image_id':f'real-{c}','relative_path':real.name,'class_id':str(c),'class_name':str(c),'split':'train','is_synthetic':'false',**hashes}
        train.append(row)
        holdout=dataset/f'val-{c}.png';hashes=picture(holdout,1000+c)
        val.append({**row,'image_id':f'val-{c}','relative_path':holdout.name,'split':'val',**hashes})
        groups.append({'class_id':str(c),'class_name':str(c),'n_original':'3','n_train':'1','singleton':'false','group':'extreme-tail'})
        for i in range(4):
            relative=f'augmentation/E3/A3/images/{c}-{i}.png';hashes=picture(root/relative,2000+4*c+i)
            synthetic.append({'image_id':f'synthetic-{c}-{i}','relative_path':relative,'class_id':str(c),'class_name':str(c),
                              'sample_type':'final_synthetic','source_id':row['image_id'],**hashes})
    readiness=lock('deployment/data_readiness','data-readiness',{'V01.json':encoded({'dataset_root':str(dataset)})})
    data=lock('splits','common-data:'+'a'*64,{'train.csv':table(train),'val.csv':table(val),'class_groups.csv':table(groups),
        'configuration.json':encoded(verified_configuration())},readiness)
    weights=lock('models/efficientnet','classifier-weights',{'weights.pt':b'fixture'})
    from runtime_evidence import runtime_receipt
    runtime=lock('runtime','shared-runtime',{'runtime.json':encoded(runtime_receipt(weights='models/efficientnet/weights.pt',
        weights_sha256=sha256_file(root/'models/efficientnet/weights.pt')))},weights)
    def network():return torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Dropout(.2),torch.nn.Linear(3,124))
    torch.manual_seed(99);initial=network().state_dict();out=io.BytesIO();torch.save(initial,out)
    lock('initializations/seed_42','initialization:42',{'initial_state.pt':out.getvalue()},runtime)
    e1=lock('pools/E1','e1',{'manifest.csv':b'image_id\n'},data,'pool_lock.json')
    strength=lock('tuning/E2/selection','selected-strength',{'selected_strength.json':encoded({'selected_strength':.25})},name='selection_lock.json')
    bank=lock('augmentation/E3/A2/references','reference-bank',deps={**data,**strength},name='bank_lock.json')
    mining=lock('augmentation/E3/A2','mining',deps=bank,name='mining_lock.json')
    real_rows=[{**r,'sample_type':'real'} for r in train];combined=real_rows+synthetic
    fields=sorted(set().union(*(r.keys() for r in combined)))
    out=io.StringIO(newline='');writer=csv.DictWriter(out,fields);writer.writeheader();writer.writerows(combined)
    pool=lock('pools/E3-A3','pool:E3-A3',{'manifest.csv':out.getvalue().encode()},
              {**data,**runtime,**e1,**strength,**bank,**mining},'pool_lock.json')
    lock('specs/E3-A4','spec:E3-A4')
    prepare_run(root,'E3-A4/42',owner_token='fixture')
    def seed(value):random.seed(value);np.random.seed(value);torch.manual_seed(value)
    def model(*args,**kwargs):
        with torch.random.fork_rng():
            result=network();result.load_state_dict(initial);return result
    monkeypatch.setattr(training,'_require_classifier_runtime',seed)
    monkeypatch.setattr(classifier,'build_classifier',model)
    monkeypatch.setattr(td,'classifier_geometry',lambda image:torch.from_numpy(np.array(image,copy=True)).permute(2,0,1).float()/255)
    def loaders(train,val,*,seed):
        generator=torch.Generator().manual_seed(seed)
        return DataLoader(train,batch_size=128,shuffle=True,generator=generator),DataLoader(val,batch_size=128),generator
    monkeypatch.setattr(td,'make_loaders',loaders)
    train_data,val_data=td.load_locked_datasets(root,dataset,root/'splits/lock.json',root/'pools/E3-A3/pool_lock.json',mixup=True)
    train_loader,val_loader,generator=loaders(train_data,val_data,seed=42)
    seed(42);reference_model=model()
    reference=training._train_epochs(reference_model,train_loader,val_loader,{'head':[],'medium':[],'extreme-tail':list(range(124))},
        generator,tmp_path/'reference',identity='reference',mixup_seed=42)
    attempts=[]
    def fixture_training(*args,**kwargs):
        kwargs['device']='cpu'
        if not attempts:
            attempts.append(1)
            epoch_callback=kwargs['on_epoch']
            def stop(epoch):
                if epoch==3:
                    import signal
                    handler=signal.getsignal(signal.SIGTERM)
                    assert callable(handler)
                    handler(signal.SIGTERM,None)
                epoch_callback(epoch)
            kwargs['on_epoch']=stop
        return training._train_epochs(*args,**kwargs)
    monkeypatch.setattr(training,'train_epochs',fixture_training)
    with pytest.raises(InterruptedError):training.train_run(root,'E3-A4/42',owner_token='fixture')
    assert not (root/'runs/E3-A4/seed_42/checkpoint_lock.json').exists()
    result=training.train_run(root,'E3-A4/42',owner_token='fixture')
    assert verify_lock(result,boundary=root)['files']['mixup_history.json']
    saved=torch.load(result.parent/'last_checkpoint.pt',weights_only=True)
    assert saved['history']==reference['history'] and saved['mixup_history']==reference['mixup_history']
    assert any(batch['mixed_count'] for epoch in saved['mixup_history'] for batch in epoch['batches'])
    assert saved['global_step']==100
    assert all(torch.equal(value,reference_model.state_dict()[key]) for key,value in saved['model'].items())
