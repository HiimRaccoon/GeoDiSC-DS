"""Isolated A3 learned-country extension over the unchanged benchmark providers."""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import signal
import time

import torch

from geobench.artifacts import (_inside, active_writer, claim_writer, complete_temporary,
    publish_lock, publish_records, sha256_file, staging_path, verify_lock)
from geobench.bindings import encoded
from experiments import textual_inversion as ti

PREFIX = 'augmentation/E3/TI'
GENERATION = 'augmentation/E3/A3-TI'
POOL = 'pools/E3-A3-TI'
DEFAULT = {
    'schema':1,'method':'A3-TI','backbone':'stable-diffusion-v1-5','initializer':'the',
    'tokens_per_country':1,'embedding_dimension':768,'optimizer':'AdamW','learning_rate':.002,
    'betas':[.9,.999],'epsilon':1e-8,'weight_decay':.01,'optimizer_steps':1000,
    'micro_batch_size':1,'gradient_accumulation_steps':4,'effective_batch_size':4,
    'lr_scheduler':'constant','warmup_steps':0,'scale_lr':False,'precision':'FP32',
    'amp':False,'tf32':False,'gradient_checkpointing':True,'resolution':'native_reflection_pad_8',
    'horizontal_flip':False,'rotation':False,
    'training_prompt':'A realistic street-level road photograph in {token}.',
    'training_scheduler':'DDPM_from_snapshot','prediction_type':'epsilon','seed':314159,
    'country_scope':'eligible_targets_union_frozen_confusers','data':'original_real_training_only',
    'embedding_selection':'final_fixed_step','classifier_seeds':[42,123,2026],
}


def configuration(value=None):
    from geobench.config import _unique_pairs
    if value is None:
        path=Path(__file__).resolve().parents[1]/'configs/textual_inversion.json'
        value=json.loads(path.read_text(),object_pairs_hook=_unique_pairs)
    if not isinstance(value,dict) or encoded(value)!=encoded(DEFAULT):
        raise ValueError('TI configuration differs from the approved protocol')
    return json.loads(encoded(value))


def read_rows(path):
    with Path(path).open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def table(rows):
    fields=sorted(set().union(*(r.keys() for r in rows)))
    out=io.StringIO(newline='');writer=csv.DictWriter(out,fields,lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    return out.getvalue().encode()


def sources():
    return {p.name:sha256_file(p) for p in (Path(__file__),Path(ti.__file__))}


def require_owner(owner_token):
    if not isinstance(owner_token,str) or not owner_token:raise ValueError('owner token required')


def ref(root,relative,identity=None):
    path=_inside(root,relative);record=verify_lock(path,boundary=root)
    if identity is not None and record['identity']!=identity:
        raise ValueError('incompatible TI dependency: '+relative)
    return path,record,sha256_file(path)


def validate_rows(rows,class_id,canonical):
    allowed={r['image_id']:r for r in canonical if int(r['class_id'])==class_id}
    if not rows or len({r['image_id'] for r in rows})!=len(rows):
        raise ValueError('empty or duplicate country training rows')
    for row in rows:
        if (row.get('split')!='train' or row.get('is_synthetic')!='false'
                or row.get('sample_type','real')!='real' or int(row['class_id'])!=class_id
                or row['image_id'] not in allowed
                or any(row.get(k)!=allowed[row['image_id']].get(k) for k in
                       ('relative_path','class_id','sha256','decoded_pixel_sha256'))):
            raise ValueError('TI requires exact original real training membership')
    return rows


def prepare_ti(root,*,owner_token):
    from geobench.augmentation.jobs import validate_shared_research
    from geobench.selection import verify_selected_strength
    from geobench.deployment import capture_runtime
    require_owner(owner_token)
    root=Path(root).resolve(strict=True);config=configuration()
    paths={'data':'splits/lock.json','model':'models/sd15/lock.json',
           'readiness':'deployment/data_readiness/lock.json',
           'bank':'augmentation/E3/A2/references/bank_lock.json',
           'mining':'augmentation/E3/A2/mining_lock.json',
           'selection':'tuning/E2/selection/selection_lock.json'}
    identities={'model':'sd15-snapshot','readiness':'data-readiness',
                'bank':'reference-bank','mining':'mining','selection':'selected-strength'}
    references={role:ref(root,p,identities.get(role)) for role,p in paths.items()}
    validate_shared_research(root,references['data'][0])
    selected=verify_selected_strength(root)
    mining=references['mining'][1]
    if mining['dependencies'].get(paths['bank'])!=references['bank'][2]:
        raise ValueError('TI confuser mapping has another reference bank')
    groups=read_rows(root/'splits/class_groups.csv')
    if {int(g['class_id']) for g in groups}!=set(range(124)) or len(groups)!=124:
        raise ValueError('TI requires complete frozen class identities')
    confusers=json.loads(references['mining'][0].with_name('confusers.json').read_text())
    countries=ti.required_countries(groups,confusers)
    targets=sorted(int(g['class_id']) for g in groups if int(g['n_train'])<20 and int(g['n_original'])>1)
    train=read_rows(root/'splits/train.csv')
    counts=Counter(int(r['class_id']) for r in train)
    if counts!={int(g['class_id']):int(g['n_train']) for g in groups}:
        raise ValueError('TI train membership differs from class groups')
    for c in countries:validate_rows([r for r in train if int(r['class_id'])==c],c,train)
    site=json.loads(references['readiness'][0].with_name('V01.json').read_text())
    dataset=Path(site['dataset_root']).resolve(strict=True)
    if dataset==root or dataset.is_relative_to(root) or root.is_relative_to(dataset):
        raise ValueError('original dataset and artifacts must be separate')
    metadata=json.loads(references['model'][0].with_name('model.json').read_text())
    if (metadata.get('family')!=config['backbone'] or not isinstance(metadata.get('repository'),str)
            or not re.fullmatch('[0-9a-f]{40}',metadata.get('revision',''))):
        raise ValueError('pinned SD1.5 required')
    deps={path:references[role][2] for role,path in paths.items()}
    value=dict(schema=1,configuration=config,source_hashes=sources(),
        software_runtime=capture_runtime(include_device=False),countries=countries,targets=targets,
        names={g['class_id']:g['class_name'] for g in groups},confusers=confusers,
        train_manifest_sha256=sha256_file(root/'splits/train.csv'),
        selected_strength=selected['selected_strength'],model=metadata,dependencies=deps)
    return publish_records(root,PREFIX+'/protocol','geo-ti-protocol:v1',
        {'protocol.json':encoded(value),'configuration.json':encoded(config)},deps,owner_token=owner_token)


def protocol(root):
    from geobench.deployment import capture_runtime
    root=Path(root).resolve(strict=True)
    path,record,_=ref(root,PREFIX+'/protocol/lock.json','geo-ti-protocol:v1')
    value=json.loads(path.with_name('protocol.json').read_text())
    configuration(value['configuration'])
    if value['source_hashes']!=sources() or value['dependencies']!=record['dependencies']:
        raise ValueError('TI protocol source or dependency drift')
    if value['software_runtime']!=capture_runtime(include_device=False):
        raise ValueError('TI fitting software runtime drift')
    train=read_rows(root/'splits/train.csv');groups=read_rows(root/'splits/class_groups.csv')
    if (sha256_file(root/'splits/train.csv')!=value['train_manifest_sha256']
            or value['countries']!=ti.required_countries(groups,value['confusers'])):
        raise ValueError('TI country set or training manifest drift')
    return value,train


def snapshot_path(root,value):
    model=root/'models/sd15'
    snapshot=_inside(model,value['model']['snapshot'])
    locked=json.loads((model/'lock.json').read_text())
    prefix=value['model']['snapshot']+'/'
    expected={name for name in locked['files'] if name.startswith(prefix)}
    files=list(snapshot.rglob('*'))
    actual={p.relative_to(model).as_posix() for p in files if p.is_file()}
    if not expected or actual!=expected or any(p.is_symlink() for p in files):
        raise ValueError('SD1.5 snapshot inventory differs from immutable model lock')
    return snapshot


def load_components(snapshot):
    from diffusers import DDPMScheduler
    from geobench.augmentation.diffusion import _load_runtime
    runtime=_load_runtime(snapshot)
    runtime['scheduler']=DDPMScheduler.from_pretrained(str(snapshot),subfolder='scheduler',local_files_only=True)
    return runtime


def train_token(root,class_id,*,owner_token,device='cuda'):
    from geobench.images import decode,decoded_pixel_sha256,pad_native
    from geobench.deployment import capture_runtime
    require_owner(owner_token)
    root=Path(root).resolve(strict=True);value,train=protocol(root)
    if type(class_id) is not int or class_id not in value['countries']:
        raise ValueError('country is outside the frozen TI bank')
    if device=='cuda' and (not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available()):
        raise ValueError('TI fitting requires a Slurm CUDA allocation')
    rows=validate_rows([r for r in train if int(r['class_id'])==class_id],class_id,train)
    deps={PREFIX+'/protocol/lock.json':sha256_file(root/(PREFIX+'/protocol/lock.json'))}
    identity=f'geo-ti-country:{class_id}:{next(iter(deps.values()))}'
    target=root/(PREFIX+f'/countries/{class_id}')
    existing=target/'lock.json'
    if existing.exists():
        saved=verify_lock(existing,boundary=root)
        if saved['identity']!=identity or saved['dependencies']!=deps:raise ValueError('country embedding lineage mismatch')
        return existing
    dataset=Path(json.loads((root/'deployment/data_readiness/V01.json').read_text())['dataset_root'])
    def image(row):
        path=_inside(dataset,row['relative_path'])
        if sha256_file(path)!=row['sha256'] or decoded_pixel_sha256(path)!=row['decoded_pixel_sha256']:
            raise ValueError('original TI training image changed')
        padded,_=pad_native(decode(path))
        return padded*2-1
    snapshot=snapshot_path(root,value)
    execution_runtime=capture_runtime(include_device=device=='cuda')
    fitting_identity=identity+':'+hashlib.sha256(encoded(execution_runtime)).hexdigest()
    with active_writer(target):
        token_value=hashlib.sha256((identity+'\0'+owner_token).encode()).hexdigest()
        claim=claim_writer(target,identity,token=token_value,resume=(target/'.writer').exists())
        try:
            stage=staging_path(target,claim)
            stop=[];handlers={}
            def boundary(step):
                if stop:raise InterruptedError('TI interruption after committed optimizer update')
            def request_stop(number,frame):stop.append(number)
            for name in ('SIGUSR1','SIGTERM'):
                if hasattr(signal,name):
                    number=getattr(signal,name);handlers[number]=signal.signal(number,request_stop)
            started=time.perf_counter()
            try:
                components=load_components(snapshot)
                result=ti.train_embedding(components,rows,image,stage/'last_checkpoint.pt',identity=fitting_identity,
                    class_id=class_id,steps=value['configuration']['optimizer_steps'],
                    accumulation=value['configuration']['gradient_accumulation_steps'],on_step=boundary,device=device)
            finally:
                for number,handler in handlers.items():signal.signal(number,handler)
            vector=result['vector']
            if vector.shape!=(768,) or vector.dtype!=torch.float32 or not torch.isfinite(vector).all():
                raise ValueError('expected finite FP32 CLIP768 embedding')
            buffer=io.BytesIO();torch.save({ti.token_name(class_id):vector.cpu()},buffer)
            complete_temporary(stage/'embedding.pt',buffer.getvalue())
            metadata=dict(class_id=class_id,class_name=value['names'][str(class_id)],token=ti.token_name(class_id),
                identity=identity,protocol_sha256=next(iter(deps.values())),completed_steps=result['completed_steps'],
                train_image_ids=[r['image_id'] for r in rows],train_rows_sha256=hashlib.sha256(encoded(rows)).hexdigest(),
                exposures=result['exposures'],history=result['history'],seconds=time.perf_counter()-started,
                token_identity=result['token_identity'],
                execution_runtime=execution_runtime,
                peak_memory_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None)
            if metadata['completed_steps']!=1000 or sum(metadata['exposures'].values())!=4000:
                raise ValueError('incomplete TI optimization budget')
            # Freeze attempt timing before publication so a retry preserves staged bytes.
            memo=stage/'publication.pt'
            if memo.is_symlink():raise ValueError('linked TI publication metadata')
            if memo.exists():
                previous=torch.load(memo,map_location='cpu',weights_only=True)
                if any(previous.get(k)!=v for k,v in metadata.items() if k not in ('seconds','peak_memory_bytes')):
                    raise ValueError('TI publication metadata differs from completed optimizer state')
                metadata=previous
            else:
                from geobench.training import _atomic_checkpoint
                _atomic_checkpoint(memo,metadata)
            complete_temporary(stage/'training.json',encoded(metadata))
            return publish_lock(target,dict(identity=identity,files=['embedding.pt','training.json','last_checkpoint.pt','publication.pt'],
                dependencies=deps,artifact_root=root,claim=claim))
        finally:claim.close()


def load_tokenizer(snapshot):
    from transformers import CLIPTokenizer
    return CLIPTokenizer.from_pretrained(str(snapshot),subfolder='tokenizer',local_files_only=True)


def freeze_embeddings(root,*,owner_token):
    from geobench.config import METHODS
    from geobench.augmentation.diffusion import BASE_PROMPT
    from geobench.preflight import audit_prompts
    require_owner(owner_token)
    root=Path(root).resolve(strict=True);value,train=protocol(root)
    deps={PREFIX+'/protocol/lock.json':sha256_file(root/(PREFIX+'/protocol/lock.json'))}
    countries=root/PREFIX/'countries'
    if not countries.is_dir() or countries.is_symlink():
        raise ValueError('country embedding directory is missing or linked')
    members=list(countries.iterdir())
    if ({path.name for path in members}!={str(c) for c in value['countries']}
            or any(not path.is_dir() or path.is_symlink() for path in members)):
        raise ValueError('country embedding directories differ from the expected country set')
    tokenizer=load_tokenizer(snapshot_path(root,value))
    original_vocabulary_size=len(tokenizer)
    initializer_ids=tokenizer.encode('the',add_special_tokens=False)
    if len(initializer_ids)!=1:raise ValueError('initializer must encode to exactly one existing token')
    initializer_id=initializer_ids[0]
    vectors={};metadata=[]
    execution_runtime=None
    initial_embedding_sha256=None
    for c in value['countries']:
        relative=PREFIX+f'/countries/{c}/lock.json'
        path,locked,hash_value=ref(root,relative)
        if locked['identity']!=f'geo-ti-country:{c}:{deps[PREFIX+"/protocol/lock.json"]}':
            raise ValueError('incompatible country embedding identity')
        deps[relative]=hash_value
        record=json.loads(path.with_name('training.json').read_text())
        if record['completed_steps']!=1000 or sum(record['exposures'].values())!=4000:
            raise ValueError('incomplete country embedding')
        rows=validate_rows([r for r in train if int(r['class_id'])==c],c,train)
        if (record.get('class_id')!=c or record.get('token')!=ti.token_name(c)
                or record.get('protocol_sha256')!=deps[PREFIX+'/protocol/lock.json']
                or record.get('train_image_ids')!=[r['image_id'] for r in rows]
                or set(record['exposures'])!={r['image_id'] for r in rows}
                or record.get('train_rows_sha256')!=hashlib.sha256(encoded(rows)).hexdigest()):
            raise ValueError('country embedding training provenance mismatch')
        identity=record.get('token_identity')
        if (not isinstance(identity,dict) or identity.get('token')!=ti.token_name(c)
                or identity.get('initializer')!='the'
                or type(identity.get('initializer_id')) is not int or identity['initializer_id']!=initializer_id
                or type(identity.get('token_id')) is not int or identity['token_id']!=original_vocabulary_size
                or not isinstance(identity.get('initial_embedding_sha256'),str)
                or not re.fullmatch('[0-9a-f]{64}',identity['initial_embedding_sha256'])):
            raise ValueError('country token initializer identity mismatch')
        if initial_embedding_sha256 is None:initial_embedding_sha256=identity['initial_embedding_sha256']
        if identity['initial_embedding_sha256']!=initial_embedding_sha256:
            raise ValueError('country token initializer embedding hashes differ')
        if not isinstance(record.get('execution_runtime'),dict):
            raise ValueError('country fitting runtime provenance missing')
        if execution_runtime is None:execution_runtime=record['execution_runtime']
        if execution_runtime!=record['execution_runtime']:
            raise ValueError('country fitting runtime provenance differs')
        saved=torch.load(path.with_name('embedding.pt'),map_location='cpu',weights_only=True)
        name=ti.token_name(c)
        if set(saved)!={name} or saved[name].shape!=(768,) or saved[name].dtype!=torch.float32 or not torch.isfinite(saved[name]).all():
            raise ValueError('invalid country token embedding')
        vectors[name]=saved[name];metadata.append(record)
    for name in vectors:
        if tokenizer.add_tokens(name)!=1:raise ValueError('country token collides with original vocabulary')
    texts={'geo':[METHODS['geo']['prompt'].format(country_name=ti.token_name(c)) for c in value['targets']],
           'training':[ti.PROMPT.format(token=ti.token_name(c)) for c in value['countries']],
           'base':[BASE_PROMPT.format(country_name=ti.token_name(c)) for c in value['countries']],
           'artifact':[METHODS['geo']['negative_prompt']]}
    audit=audit_prompts(tokenizer,texts)
    if audit['overflow_roles']:raise ValueError('learned-token prompt exceeds CLIP context')
    buffer=io.BytesIO();torch.save(vectors,buffer)
    info=dict(countries=value['countries'],targets=value['targets'],source_hashes=sources(),
        execution_runtime=execution_runtime,
        protocol_sha256=deps[PREFIX+'/protocol/lock.json'],training=metadata,
        tokens={str(c):dict(name=ti.token_name(c),token_id=tokenizer.convert_tokens_to_ids(ti.token_name(c))) for c in value['countries']})
    return publish_records(root,PREFIX+'/bundle','geo-ti-bundle:v1',
        {'embeddings.pt':buffer.getvalue(),'bundle.json':encoded(info),'prompts.json':encoded(texts),
         'token_audit.json':encoded(audit)},deps,owner_token=owner_token)


@contextmanager
def token_provider(mapping,install):
    """Limit token substitution to this extension's generation process."""
    from geobench.augmentation import diffusion
    original_image,original_load=diffusion.generate_image,diffusion._load_runtime
    def image(source,country,strength,**kwargs):
        confuser=kwargs.get('confuser_country')
        if country not in mapping or confuser not in mapping:raise ValueError('missing learned country token')
        return original_image(source,mapping[country],strength,
            **{**kwargs,'confuser_country':mapping[confuser]})
    def load(snapshot):return install(original_load(snapshot))
    diffusion.generate_image,diffusion._load_runtime=image,load
    try:yield
    finally:diffusion.generate_image,diffusion._load_runtime=original_image,original_load


def generate(root,*,owner_token):
    from geobench.augmentation import diffusion,guidance
    from geobench.selection import verify_selected_strength
    require_owner(owner_token)
    root=Path(root).resolve(strict=True);value,_=protocol(root)
    selected=verify_selected_strength(root)
    bundle_path,bundle_lock,bundle_hash=ref(root,PREFIX+'/bundle/lock.json','geo-ti-bundle:v1')
    bundle=json.loads(bundle_path.with_name('bundle.json').read_text())
    if bundle['countries']!=value['countries'] or bundle['source_hashes']!=sources():
        raise ValueError('incompatible learned-token bank')
    vectors=torch.load(bundle_path.with_name('embeddings.pt'),map_location='cpu',weights_only=True)
    mapping={value['names'][str(c)]:ti.token_name(c) for c in value['countries']}
    def install(runtime):
        tokenizer,encoder=runtime['tokenizer'],runtime['text_encoder']
        before=len(tokenizer)
        for c in value['countries']:
            token=ti.token_name(c)
            if tokenizer.add_tokens(token)!=1:raise ValueError('country token collision')
            if tokenizer.convert_tokens_to_ids(token)!=bundle['tokens'][str(c)]['token_id']:
                raise ValueError('tokenizer row identity mismatch')
        original=encoder.get_input_embeddings().weight.detach().clone()
        encoder.resize_token_embeddings(len(tokenizer))
        with torch.no_grad():
            for token,vector in vectors.items():
                encoder.get_input_embeddings().weight[tokenizer.convert_tokens_to_ids(token)].copy_(vector.to(runtime['device']))
        if not torch.equal(original,encoder.get_input_embeddings().weight[:before]):
            raise ValueError('original generation vocabulary changed')
        encoder.requires_grad_(False);encoder.eval()
        return runtime
    descriptor=dict(strength=selected['selected_strength'],model_lock='models/sd15/lock.json',
        model_sha256=value['dependencies']['models/sd15/lock.json'],
        dataset_root=json.loads((root/'deployment/data_readiness/V01.json').read_text())['dataset_root'])
    bank=read_rows(root/'augmentation/E3/A2/references/manifest.csv')
    deps={**value['dependencies'],PREFIX+'/bundle/lock.json':bundle_hash}
    confusers={str(c):value['names'][str(other)] for c,other in value['confusers'].items()}
    plan=dict(variant='A3',role='final',prefix=GENERATION,identity='e3-generation:A3-TI',
        code_sha256=sha256_file(__file__),guidance_sha256=sha256_file(guidance.__file__),
        dependencies=deps,confusers=confusers,
        excluded_files=sorted({r['sha256'] for r in bank}),
        excluded_pixels=sorted({r['decoded_pixel_sha256'] for r in bank}),
        textual_inversion=dict(bundle_lock=PREFIX+'/bundle/lock.json',bundle_sha256=bundle_hash,
                               source_hashes=sources(),tokens=bundle['tokens']))
    if not (root/(GENERATION+'/lock.json')).exists():
        with token_provider(mapping,install):
            diffusion.generate_pool(root,descriptor,owner_token=owner_token,_e3=plan)
    return build_pool(root,owner_token=owner_token)


def build_pool(root,*,owner_token):
    from geobench.images import decoded_pixel_sha256
    require_owner(owner_token)
    root=Path(root).resolve(strict=True)
    paths=['splits/lock.json','pools/E0/pool_lock.json','pools/E1/pool_lock.json',
        'augmentation/E3/A2/references/bank_lock.json','augmentation/E3/A2/mining_lock.json',
        'tuning/E2/selection/selection_lock.json',PREFIX+'/bundle/lock.json',GENERATION+'/lock.json']
    locked={p:ref(root,p) for p in paths};generation=locked[GENERATION+'/lock.json'][1]
    if generation['identity']!='e3-generation:A3-TI':raise ValueError('TI generation identity mismatch')
    if any(generation['dependencies'].get(p)!=locked[p][2] for p in paths if p!=GENERATION+'/lock.json'):
        raise ValueError('TI generation lineage mismatch')
    real=read_rows(root/'splits/train.csv');e1=read_rows(root/'pools/E1/manifest.csv')
    synthetic=read_rows(root/GENERATION/'manifest.csv');groups=read_rows(root/'splits/class_groups.csv')
    bank=read_rows(root/'augmentation/E3/A2/references/manifest.csv')
    sources_by_id={r['image_id']:r for r in real}
    exclusions={r['sha256'] for r in bank},{r['decoded_pixel_sha256'] for r in bank}
    for records,kind in ((e1,'traditional'),(synthetic,'final_synthetic')):
        for row in records:
            source=sources_by_id.get(row['source_id']);path=_inside(root,row['relative_path'])
            if (not source or source['class_id']!=row['class_id'] or row['sample_type']!=kind
                    or row['source_sha256']!=source['sha256'] or row['source_pixel_sha256']!=source['decoded_pixel_sha256']
                    or sha256_file(path)!=row['sha256'] or decoded_pixel_sha256(path)!=row['decoded_pixel_sha256']):
                raise ValueError('TI final source/content mismatch')
            if kind=='final_synthetic' and (row['sha256'] in exclusions[0] or row['decoded_pixel_sha256'] in exclusions[1]):
                raise ValueError('reference image leaked into TI final pool')
    for g in groups:
        c=g['class_id'];n=int(g['n_train'])
        if sum(r['class_id']==c for r in e1)!=(100-n if 20<=n<100 else 0):
            raise ValueError('TI E1 quota mismatch')
        if sum(r['class_id']==c for r in synthetic)!=(min(100,5*n)-n if n<20 and int(g['n_original'])>1 else 0):
            raise ValueError('TI synthetic quota mismatch')
    rows=[{**r,'sample_type':'real'} for r in real]+e1+synthetic
    rows.sort(key=lambda r:(int(r['class_id']),r['image_id']))
    if len({r['image_id'] for r in rows})!=len(rows):raise ValueError('duplicate TI pool IDs')
    info=dict(variant='A3-TI',real_count=len(real),traditional_count=len(e1),synthetic_count=len(synthetic),
              reference_count=0,manifest_sha256=hashlib.sha256(table(rows)).hexdigest())
    result=publish_records(root,POOL,'pool:E3-A3-TI',{'manifest.csv':table(rows),'pool.json':encoded(info)},
        {p:v[2] for p,v in locked.items()},owner_token=owner_token,lock_name='pool_lock.json')
    publish_records(root,'pools/E3-A4-TI','pool-alias:E3-A4-TI',
        {'pool.json':encoded(dict(canonical_pool=POOL+'/pool_lock.json',manifest_sha256=info['manifest_sha256'],
                                 new_images=0,mixup='unchanged_confirmed_policy'))},
        {POOL+'/pool_lock.json':sha256_file(result)},owner_token=owner_token,lock_name='pool_lock.json')
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('command',choices=('prepare-ti','train-token','freeze-embeddings','generate','status',
                                         'prepare-run','train','evaluate','report'))
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--class-id',type=int)
    parser.add_argument('--index',type=int)
    parser.add_argument('--condition',choices=('E3-A3-TI','E3-A4-TI'))
    parser.add_argument('--seed',type=int,choices=(42,123,2026))
    args=parser.parse_args(argv);owner_token=os.environ.get('GEOBENCH_OWNER_TOKEN')
    if args.command=='report':
        from experiments.ti_reporting import report
        result=report(args.root,owner_token=owner_token)
    elif args.command in ('prepare-run','train','evaluate'):
        if args.condition is None or args.seed is None:parser.error('classifier command requires condition and seed')
        from experiments import ti_classifier
        result=getattr(ti_classifier,args.command.replace('-','_'))(
            args.root,args.condition,args.seed,owner_token=owner_token)
    elif args.command=='prepare-ti':result=prepare_ti(args.root,owner_token=owner_token)
    elif args.command=='train-token':
        value,_=protocol(args.root)
        if (args.class_id is None)==(args.index is None):parser.error('select exactly one country ID or array index')
        if args.index is not None and not 0<=args.index<len(value['countries']):parser.error('country array index out of range')
        class_id=args.class_id if args.class_id is not None else value['countries'][args.index]
        result=train_token(args.root,class_id,owner_token=owner_token)
    elif args.command=='freeze-embeddings':result=freeze_embeddings(args.root,owner_token=owner_token)
    elif args.command=='generate':result=generate(args.root,owner_token=owner_token)
    else:
        value,_=protocol(args.root)
        result=dict(countries=value['countries'],completed=[c for c in value['countries']
            if (args.root/(PREFIX+f'/countries/{c}/lock.json')).exists()])
    print(result,flush=True)


if __name__=='__main__':main()
