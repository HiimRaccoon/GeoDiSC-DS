"""Validation of explicit deployment inputs; no implicit site discovery."""
import re

PAIRS = {'mig3-71': 'gpu:3g.71gb:1', 'mig7-141': 'gpu:7g.141gb:1'}
FIELDS = {'artifact_root', 'cpu_count', 'memory', 'walltime', 'account', 'partition', 'qos', 'gres'}


def validate_profile(profile,role='gpu'):
    if role not in ('cpu','gpu'):raise ValueError('unknown resource role')
    fields=FIELDS if role=='gpu' else FIELDS-{'gres'}
    if not isinstance(profile, dict) or set(profile) != fields:
        raise ValueError('deployment profile requires exactly the declared fields')
    if any(not isinstance(profile[k], str) or not profile[k].strip() for k in fields - {'cpu_count'}):
        raise ValueError('deployment fields must be explicit')
    if type(profile['cpu_count']) is not int or profile['cpu_count'] < 1:
        raise ValueError('CPU count must be positive')
    if not profile['artifact_root'].startswith('/') or not re.fullmatch(r'[1-9][0-9]*[KMGTP]', profile['memory']):
        raise ValueError('invalid artifact root or host memory')
    if (not re.fullmatch(r'[0-9]+-[0-2][0-9]:[0-5][0-9]:[0-5][0-9]', profile['walltime'])
            or int(profile['walltime'].split('-')[1][:2]) > 23):
        raise ValueError('walltime must be an explicit Slurm duration')
    if role=='gpu' and PAIRS.get(profile['qos']) != profile['gres']:
        raise ValueError('unsupported QoS/GRES combination')
    return dict(profile)


def readiness_by_role(evidence):
    required = {'site', 'storage', 'base_models', 'dino'}
    if not isinstance(evidence, dict) or set(evidence) != required or any(type(value) is not bool for value in evidence.values()):
        raise ValueError('evidence status must be explicit')
    common = evidence['site'] and evidence['storage']
    return {'classifier': common and evidence['base_models'],
            'diffusion': common and evidence['base_models'],
            'dino': common and evidence['dino']}


def verify_snapshot(snapshot, descriptor, *, cache_root=None):
    """Verify a materialized snapshot without downloading or selecting revisions."""
    from pathlib import Path
    from .artifacts import sha256_file
    root = Path(snapshot).resolve()
    cache = Path(cache_root).resolve() if cache_root is not None else root
    if not root.is_relative_to(cache):
        raise ValueError('snapshot is outside the trusted cache')
    if not isinstance(descriptor, dict) or set(descriptor) != {'repository', 'revision', 'files'}:
        raise ValueError('invalid snapshot descriptor')
    if not isinstance(descriptor['repository'], str) or not descriptor['repository'] or not re.fullmatch(r'[0-9a-f]{40}', descriptor['revision']):
        raise ValueError('immutable model revision required')
    if not isinstance(descriptor['files'], dict) or not descriptor['files']:
        raise ValueError('snapshot file hashes are required')
    if not root.is_dir():
        raise ValueError('snapshot directory missing')
    paths = list(root.rglob('*'))
    if any(path.is_symlink() and (path.is_dir() or not path.resolve().is_relative_to(cache)) for path in paths):
        raise ValueError('snapshot symlink escapes the trusted cache or points to a directory')
    if {path.relative_to(root).as_posix() for path in paths if path.is_file()} != set(descriptor['files']):
        raise ValueError('snapshot inventory mismatch')
    for name, expected in descriptor['files'].items():
        try:
            if (not isinstance(name, str) or not name or '\\' in name
                    or any(part in {'', '.', '..'} for part in name.split('/'))
                    or Path(name).is_absolute()):
                raise ValueError('invalid snapshot path')
            target = (root / name).resolve(strict=True)
            if not target.is_relative_to(cache) or sha256_file(target) != expected:
                raise ValueError('snapshot file hash mismatch')
        except OSError as exc:
            raise ValueError('snapshot file unavailable') from exc
    return dict(descriptor)


def inspect_deployment(root, profile, *, owner_token):
    """Publish an inspection record, keeping unmeasured checks pending."""
    import json
    import platform
    from pathlib import Path
    from .artifacts import _inside,claim_writer, staging_path, publish_lock, complete_temporary
    from .config import verified_configuration
    root = Path(root).resolve()
    if not isinstance(profile, dict) or not {'profile'} <= set(profile) or set(profile) - {'profile', 'evidence'}:
        raise ValueError('invalid inspection descriptor')
    resolved = None if profile['profile'] is None else validate_profile(profile['profile'])
    config = verified_configuration()
    evidence = profile.get('evidence', {})
    assessment = assess_readiness(root, evidence,expected_profile=resolved)
    result = {'status': {'site': assessment['checks']['V01'], 'dino': assessment['checks']['V06']},
              'verification': assessment['checks'], 'roles': assessment['roles'],
              'python': platform.python_version(), 'configuration_sha256': config['sha256'],
              'profile_resolved': resolved is not None,
              'environment': inspect_environment(['torch', 'torchvision', 'diffusers', 'transformers', 'numpy', 'Pillow'])}
    root.mkdir(parents=True,exist_ok=True)
    result['storage']=inspect_storage(root)
    import hashlib
    version=hashlib.sha256(json.dumps(result,sort_keys=True,separators=(',', ':')).encode()).hexdigest()
    target = _inside(root,'deployment/preflight')
    if (target/'lock.json').exists():target=_inside(root,f'deployment/preflight/inspections/{version}')
    token = claim_writer(target, 'deployment-preflight', token=owner_token, resume=(target/'.writer').exists())
    try:
        path = staging_path(target, token) / 'preflight.json'
        complete_temporary(path, (json.dumps(result, sort_keys=True, separators=(',', ':')) + '\n').encode())
        dependencies = {reference['path']: reference['sha256'] for reference in evidence.values()}
        return publish_lock(target, {'identity': 'deployment-preflight', 'files': ['preflight.json'], 'dependencies': dependencies, 'artifact_root': root, 'claim': token})
    finally:
        token.close()


def inspect_site(root,*,owner_token):
    """Collect read-only SSH observations using a separately verified private site."""
    import hashlib,json,shlex,subprocess
    from pathlib import Path
    from .data import _private_site
    from .artifacts import publish_records,sha256_file
    if not isinstance(owner_token,str) or not owner_token:raise ValueError('owner token required')
    root=Path(root).resolve();site,path=_private_site(root)
    target=site['ssh_target'];workspace=site['workspace']
    match=re.fullmatch(r'([A-Za-z0-9_.@-]+)(?::([0-9]+))?',target)
    if match is None or target.startswith('-'):
        raise ValueError('invalid private SSH target')
    host,port=match.groups()
    if port is not None and not 1<=int(port)<=65535:raise ValueError('invalid private SSH port')
    commands={'login_identity':'id -un','login_host':'hostname -f','workspace_storage':'df -Pk '+shlex.quote(workspace),
              'workspace_access':'test -d '+shlex.quote(workspace)+' && test -r '+shlex.quote(workspace)}
    observations={}
    for name,command in commands.items():
        argv=['ssh','-o','BatchMode=yes',*(['-p',port] if port is not None else []),host,command]
        result=subprocess.run(argv,text=True,capture_output=True,timeout=60,check=False)
        observations[name]={'exit_code':result.returncode,'stdout':result.stdout,'stderr':result.stderr}
    record={'status':'observed','observations':observations,'site_sha256':sha256_file(path)}
    content=(json.dumps(record,sort_keys=True,separators=(',', ':'))+'\n').encode()
    version=hashlib.sha256(content).hexdigest()
    return publish_records(root,f'deployment/inspections/site/{version}','site-inspection',{'inspection.json':content},
        {path.relative_to(root).as_posix():sha256_file(path)},owner_token=owner_token)


def probe_gpu(root, role,*,receipt_id=None):
    """Invoke a shared provider only from a scheduler allocation."""
    import importlib
    import os
    if role not in {'classifier', 'diffusion', 'dino'}:
        raise ValueError('unknown probe role')
    if not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('GPU probes require a Slurm allocation')
    module = {'classifier': 'geobench.classifier', 'diffusion': 'geobench.augmentation.diffusion', 'dino': 'geobench.augmentation.mining'}[role]
    try:
        provider = importlib.import_module(module)
    except ImportError as exc:
        raise RuntimeError(f'{role} shared provider is not available') from exc
    if not hasattr(provider, 'probe_gpu'):
        raise RuntimeError(f'{role} shared probe provider is not available')
    return provider.probe_gpu(root,**({'receipt_id':receipt_id} if receipt_id is not None else {}))


def inspect_environment(packages):
    """Collect local interpreter and installed package metadata without GPU use."""
    import importlib.metadata
    import importlib.util
    import platform
    import sys
    if not isinstance(packages, list) or any(not isinstance(name, str) or not name for name in packages):
        raise ValueError('explicit package names required')
    found = {}
    for name in packages:
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            version = None
        try:
            # Distribution names can differ from their import names.
            spec = importlib.util.find_spec({'Pillow': 'PIL'}.get(name, name))
            origin = spec.origin if spec else None
        except (ValueError, ImportError, ModuleNotFoundError):
            origin = None
        found[name] = {'status': 'observed' if version else 'unavailable', 'version': version, 'origin': origin}
    return {'python': {'version': platform.python_version(), 'executable': sys.executable}, 'packages': found}


def inspect_storage(path):
    """Observe available space; quota and compute-node visibility remain pending."""
    import os
    import shutil
    from pathlib import Path
    path = Path(path).resolve(strict=True)
    if not path.is_dir():
        raise ValueError('storage inspection requires an existing directory')
    usage = shutil.disk_usage(path)
    try:
        stat = os.statvfs(path)
        inodes = stat.f_favail
    except (AttributeError, OSError):
        inodes = None
    return {'status': 'observed', 'free_bytes': usage.free, 'free_inodes': inodes,
            'quota': 'pending', 'compute_visibility': 'pending', 'atomic_semantics': 'pending'}


def verify_model_snapshot(snapshot, role, descriptor, *, cache_root=None):
    if role not in {'classifier', 'diffusion', 'dino'}:
        raise ValueError('unknown model role')
    if role == 'dino' and (descriptor.get('repository') != 'facebook/dinov3-vitb16-pretrain-lvd1689m'
                           or descriptor.get('revision') != '5931719e67bbdb9737e363e781fb0c67687896bc'):
        raise ValueError('DINO snapshot does not match the confirmed model and revision')
    return verify_snapshot(snapshot, descriptor, cache_root=cache_root)


ROLE_REQUIREMENTS = {
    'classifier': {'V01','V02','V03','V04','V05','V09','V13'},
    'diffusion': {'V01','V02','V03','V04','V05','V07_base','V08','V13'},
    'dino': {'V01','V02','V03','V04','V06','V10','V13'},
}

CONFORMANCE_CHECKS = {
    'V01':{'private_site_matches','dataset_path_verified','separate_code_checkout'},
    'V02':{'storage_bytes_inodes_available','compute_visibility','atomic_publication','exclusive_ownership'},
    'V03':{'account_partition_qos_verified','maximum_walltime_verified','array_limits_verified','cpu_memory_verified'},
    'V04':{'inventory_49997_124','decoder_locked','file_pixel_hashes_verified','duplicates_split_supports_verified'},
    'V05':{'environment_exports_locked','cuda_driver_compatible','determinism_verified','base_model_snapshots_verified'},
    'V06':{'pinned_dinov3_weights_verified','official_processor_verified','processor_shape_verified'},
    'V07_base':{'all_base_prompts_audited','special_tokens_included','no_overflow','no_truncation'},
    'V08':{'shared_sampler_used','native_geometry_verified','strength_grid_verified','three_branches_verified','profile_fits'},
    'V09':{'shared_trainer_used','batch128_fp32_backward_update','loader_verified','a4_path_verified','pristine_state_reloaded','profile_fits'},
    'V10':{'shared_extractor_used','batch32_and_partial_verified','official_processor_used','fp32_frozen_cls','profile_fits'},
    'V13':{'compute_smoke_passed','signal_forwarding_verified','requeue_policy_verified','epoch_resume_verified','checkpoint_grace_measured'},
}


def _verify_probe(root,role,record,probe_path,profile):
    """Bind the measured workload to the reviewed role runtime and allocation."""
    import csv,json,math
    from .artifacts import _inside,sha256_file,verify_lock
    from .config import verified_configuration
    from .deployment import capture_runtime
    probe=verify_lock(probe_path,boundary=root)
    if probe['identity']!=f'probe:{role}' or 'probe.json' not in probe['files']:raise ValueError('probe role mismatch')
    observed=json.loads((probe_path.parent/'probe.json').read_text(encoding='utf-8'))
    def positive(value):return type(value) in (int,float) and math.isfinite(value) and value>0
    if (observed.get('role')!=role or observed.get('status')!='observed' or observed.get('state_discarded') is not True
            or observed.get('warmup_discarded') is not True or not observed.get('job_id')
            or any(not positive(observed.get(key)) for key in ('max_memory_bytes','seconds','measured_examples','examples_per_second'))
            or not math.isclose(observed['examples_per_second'],observed['measured_examples']/observed['seconds'],rel_tol=1e-9)):
        raise ValueError('invalid measured probe evidence')
    runtime=observed.get('execution_runtime')
    if not isinstance(runtime,dict) or runtime!=record.get('execution_runtime'):raise ValueError('reviewed role runtime mismatch')
    if any(runtime.get(key)!=value for key,value in capture_runtime(include_device=False).items()):
        raise ValueError('probe source, package or CUDA runtime drift')
    if (any(not isinstance(runtime.get(key),str) or not runtime[key] for key in ('cuda','driver_version','device'))
            or not positive(runtime.get('device_memory_bytes')) or observed['max_memory_bytes']>runtime['device_memory_bytes']):
        raise ValueError('probe GPU identity or memory mismatch')
    required={'torch','torchvision','numpy','Pillow'}|({'diffusers','transformers'} if role=='diffusion' else {'transformers'} if role=='dino' else set())
    packages=runtime.get('environment',{}).get('packages',{})
    if any(not isinstance(packages.get(name),dict) or not packages[name].get('version') or not packages[name].get('origin') for name in required):
        raise ValueError('unresolved role runtime packages')
    if not isinstance(runtime.get('code_sha256'),dict) or not runtime['code_sha256']:raise ValueError('probe source identity missing')
    if observed.get('configuration_sha256')!=verified_configuration()['sha256']:raise ValueError('probe configuration drift')
    profile=validate_profile(profile)
    capacity={'gpu:3g.71gb:1':71,'gpu:7g.141gb:1':141}[profile['gres']]*1024**3
    if runtime['device_memory_bytes']>capacity:raise ValueError('probe device exceeds declared GPU slice')
    if record.get('profile')!=profile:raise ValueError('reviewed role profile mismatch')
    allocation=observed.get('allocation')
    if not isinstance(allocation,dict) or allocation.get('job_id')!=observed['job_id']:raise ValueError('probe allocation identity mismatch')
    def memory(value):
        match=re.fullmatch(r'([1-9][0-9]*)([KMGTP])',str(value))
        if not match:raise ValueError('probe allocation memory invalid')
        return int(match[1])*1024**('KMGTP'.index(match[2])+1)
    def duration(value):
        match=re.fullmatch(r'(?:(\d+)-)?(\d+):([0-5]\d):([0-5]\d)',str(value))
        if not match:raise ValueError('probe allocation walltime invalid')
        days,hours,minutes,seconds=match.groups()
        return int(days or 0)*86400+int(hours)*3600+int(minutes)*60+int(seconds)
    for key in ('account','partition','qos','cpu_count','gres'):
        if allocation.get(key)!=profile[key]:raise ValueError('probe allocation profile mismatch: '+key)
    if memory(allocation.get('memory'))!=memory(profile['memory']) or duration(allocation.get('walltime'))!=duration(profile['walltime']):
        raise ValueError('probe allocation resources mismatch')
    model_ref=record.get('model_lock')
    if not isinstance(model_ref,str) or observed.get('model_lock')!=model_ref:raise ValueError('probe model identity mismatch')
    expected={'classifier':'classifier-weights','diffusion':'sd15-snapshot','dino':'dinov3-snapshot'}[role]
    references={model_ref:expected,'splits/lock.json':None,'deployment/data_readiness/lock.json':'data-readiness',
                f'deployment/probe_inputs/{role}/lock.json':f'probe-input:{role}'}
    locks={}
    for reference,identity in references.items():
        path=_inside(root,reference)
        if probe['dependencies'].get(reference)!=sha256_file(path):raise ValueError('probe dependency mismatch: '+reference)
        locked=verify_lock(path,boundary=root);locks[reference]=locked
        if identity is not None and locked['identity']!=identity:raise ValueError('probe dependency identity mismatch')
    data=locks['splits/lock.json']
    if not data['identity'].startswith('common-data:') or not {'train.csv','class_groups.csv'}<=set(data['files']):raise ValueError('probe source membership missing')
    input_ref=f'deployment/probe_inputs/{role}/lock.json';inputs=locks[input_ref]
    if ('input.json' not in inputs['files'] or inputs['dependencies'].get(model_ref)!=sha256_file(_inside(root,model_ref))
            or json.loads((_inside(root,input_ref).parent/'input.json').read_text())!={'model_lock':model_ref}):
        raise ValueError('probe input model binding mismatch')
    if 'model.json' not in locks[model_ref]['files']:raise ValueError('probe model receipt missing')
    metadata=json.loads((_inside(root,model_ref).parent/'model.json').read_text())
    if not metadata.get('repository') or not re.fullmatch('[0-9a-f]{40}',str(metadata.get('revision',''))):raise ValueError('probe immutable model identity missing')
    if role=='dino':
        from .config import METHODS
        if metadata['repository']!=METHODS['mining']['model'] or metadata['revision']!=METHODS['mining']['revision']:raise ValueError('probe DINO checkpoint mismatch')
    with (root/'splits/train.csv').open(encoding='utf-8',newline='') as stream:sources={row['image_id']:row for row in csv.DictReader(stream)}
    with (root/'splits/class_groups.csv').open(encoding='utf-8',newline='') as stream:countries={int(row['class_id']):row['class_name'] for row in csv.DictReader(stream)}
    observations=observed.get('observations')
    if not isinstance(observations,list) or not observations or any(not isinstance(row,dict) for row in observations):raise ValueError('probe workload missing')
    if role=='diffusion':
        variants=('A2','A3');audit=observed.get('prompt_audit')
        if audit is not None:
            from .config import METHODS
            prompts={('base',text) for text in ['',*[METHODS['diffusion']['prompt'].format(country_name=name) for name in countries.values()]]}
            prompts|={('geo',text) for text in [METHODS['geo']['negative_prompt'],*[METHODS['geo']['prompt'].format(country_name=name) for name in countries.values()]]}
            if not isinstance(audit,dict) or not isinstance(audit.get('records'),list):raise ValueError('probe prompt audit missing')
            rendered=[];overflow=set()
            for row in audit['records']:
                if (not isinstance(row,dict) or not isinstance(row.get('token_ids'),list)
                        or any(type(token) is not int for token in row['token_ids']) or row.get('count')!=len(row['token_ids'])
                        or (row.get('role'),row.get('text')) not in prompts):
                    raise ValueError('probe prompt token evidence mismatch')
                rendered.append((row['role'],row['text']))
                if row['count']>77:overflow.add(row['role'])
            if (len(rendered)!=len(prompts) or set(rendered)!=prompts or audit.get('overflow_roles')!=sorted(overflow) or 'base' in overflow):
                raise ValueError('probe base prompt audit incomplete or overflowing')
            if 'geo' in overflow:variants=('A2',)
        expected_work={(w,h,strength,variant) for w,h in ((1536,662),(1030,703)) for strength in (.25,.35,.5) for variant in variants}
        coverage=[]
        for row in observations:
            source=sources.get(row.get('source_id'))
            size=row.get('source_size')
            if not source or size!=[int(source['width']),int(source['height'])]:raise ValueError('probe native source identity mismatch')
            w,h=size;left,top=((-w)%8)//2,((-h)%8)//2
            padding={'original_size':size,'padded_size':[w+(-w)%8,h+(-h)%8],'offsets':[left,top,(-w)%8-left,(-h)%8-top],
                     'crop_bbox':[left,top,left+w,top+h]}
            strength=row.get('strength');steps=int(50*strength) if strength in (.25,.35,.5) else None
            if (row.get('shape')!=[3,h,w] or row.get('padding')!=padding or row.get('branches')!=3
                    or row.get('configured_steps')!=50 or row.get('active_steps')!=steps or row.get('guidance_steps')!=steps
                    or row.get('class_id')!=int(source['class_id']) or row.get('country')!=source['class_name']
                    or countries.get(row.get('class_id'))!=row.get('country')
                    or row.get('confuser_country') not in countries.values() or row['confuser_country']==row['country'] or not positive(row.get('seconds'))):
                raise ValueError('probe native geometry or guidance workload mismatch')
            coverage.append((w,h,strength,row.get('variant')))
        if len(coverage)!=len(expected_work) or set(coverage)!=expected_work or observed['measured_examples']!=len(expected_work):raise ValueError('probe diffusion coverage incomplete')
        return 'A3' in variants
    elif role=='classifier':
        coverage=[]
        for row in observations:
            batch=row.get('batch');phase=row.get('phase')
            if row.get('input_shape')!=[batch,3,384,896]:raise ValueError('probe classifier geometry mismatch')
            if phase=='training':
                if row.get('a4_mixed') is not True or not positive(row.get('loss')):raise ValueError('probe classifier update missing')
            elif phase!='inference' or row.get('shape')!=[batch,124]:raise ValueError('probe classifier inference missing')
            coverage.append((phase,batch))
        if sorted(coverage)!=[('inference',1),('inference',128),('training',1),('training',128)] or observed['measured_examples']!=258:
            raise ValueError('probe classifier batch coverage incomplete')
    else:
        batches=[]
        for row in observations:
            shape=row.get('shape');processor=row.get('processor')
            if (not isinstance(shape,list) or len(shape)!=2 or shape[1]!=768 or not isinstance(processor,list) or len(processor)!=1
                    or processor[0].get('pixel_dtype')!='torch.float32' or len(processor[0].get('pixel_shape',[]))!=4
                    or processor[0]['pixel_shape'][:2]!=[shape[0],3] or any(type(value) is not int or value<1 for value in processor[0]['pixel_shape'])):
                raise ValueError('probe DINO processor or feature mismatch')
            batches.append(shape[0])
        if batches!=[32,1] or observed['measured_examples']!=33:raise ValueError('probe DINO batch coverage incomplete')


def assess_readiness(root, evidence,*,expected_profile=None,expected_roles=None):
    """Verify explicit locked evidence; absent observations remain pending."""
    from pathlib import Path
    import json
    from .artifacts import _inside, sha256_file, verify_lock
    root = Path(root).resolve()
    known = set().union(*ROLE_REQUIREMENTS.values())
    if not isinstance(evidence, dict) or set(evidence) - known:
        raise ValueError('unknown evidence roles')
    if expected_roles is not None and (not isinstance(expected_roles,(set,frozenset)) or expected_roles-set(ROLE_REQUIREMENTS)):
        raise ValueError('unknown requested workload roles')
    checks = {name: 'pending' for name in sorted(known)}
    records={};probes=[]
    for name, reference in evidence.items():
        if not isinstance(reference, dict) or set(reference) != {'path','sha256'}:
            raise ValueError('invalid evidence reference')
        path = _inside(root, reference['path'])
        try:
            if sha256_file(path) != reference['sha256']:
                raise ValueError('evidence hash mismatch')
            lock = verify_lock(path, boundary=root)
        except OSError as exc:
            raise ValueError('evidence missing') from exc
        if lock['identity'] != name:
            raise ValueError('evidence identity mismatch')
        if 'evidence.json' not in lock['files']:
            raise ValueError('evidence record missing')
        try:
            record = json.loads((path.parent / 'evidence.json').read_text(encoding='utf-8'))
            if (not isinstance(record, dict) or record.get('status') != 'verified'
                    or record.get('verification') != name or not isinstance(record.get('evidence_files'), list)
                    or not record['evidence_files']
                    or any(not isinstance(item, str) or item == 'evidence.json' or item not in lock['files'] for item in record['evidence_files'])):
                raise ValueError('verification record incomplete')
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError('invalid verification record') from exc
        checks[name] = 'evidence_present'
        records[name]=record
        # Operator-reviewed, scoped observations must accompany the raw evidence.
        conformance=record.get('conformance')
        if (isinstance(conformance,dict) and set(conformance)==CONFORMANCE_CHECKS[name]
                and all(value is True for value in conformance.values())):
            if name in {'V08','V09','V10'}:
                role={'V08':'diffusion','V09':'classifier','V10':'dino'}[name]
                probe_path=record.get('probe_lock')
                if not isinstance(probe_path,str) or probe_path not in lock['dependencies']:
                    raise ValueError('shared probe dependency required')
                probes.append((role,record,_inside(root,probe_path)))
            checks[name] = 'verified'
    site=records.get('V03',{})
    profiles=site.get('role_profiles',{})
    if not isinstance(profiles,dict) or set(profiles)-set(ROLE_REQUIREMENTS):raise ValueError('invalid reviewed role profiles')
    profiles={role:validate_profile(profile) for role,profile in profiles.items()}
    if probes and expected_profile is not None and expected_roles is None and expected_profile!=site.get('profile'):
        raise ValueError('requested GPU profile differs from verified site profile')
    geo_verified=False
    for role,record,path in probes:
        profile=profiles.get(role,site.get('profile'))
        if expected_profile is not None and expected_roles is not None and role in expected_roles and expected_profile!=profile:
            raise ValueError('requested GPU profile differs from verified role profile')
        covered=_verify_probe(root,role,record,path,profile)
        if role=='diffusion':geo_verified=covered
    roles={role:all(checks[key]=='verified' for key in requirements) for role,requirements in ROLE_REQUIREMENTS.items()}
    roles['diffusion_geo']=roles['diffusion'] and geo_verified
    return {'checks':checks,'roles':roles}


def audit_prompts(tokenizer, prompts):
    """Return untruncated token evidence and role-scoped overflow reports."""
    if not isinstance(prompts, dict) or not prompts:
        raise ValueError('rendered prompts are required')
    records, overflow = [], set()
    for role, texts in prompts.items():
        if not isinstance(role, str) or not role or not isinstance(texts, list) or not texts:
            raise ValueError('invalid prompt role')
        for text in texts:
            if not isinstance(text, str):
                raise ValueError('prompt must be text')
            tokens = tokenizer(text, truncation=False)['input_ids']
            if not isinstance(tokens, list) or any(type(token) is not int for token in tokens):
                raise ValueError('invalid tokenizer output')
            records.append({'role': role, 'text': text, 'token_ids': tokens, 'count': len(tokens)})
            if len(tokens) > 77:
                overflow.add(role)
    return {'records': records, 'overflow_roles': sorted(overflow)}


def audit_model_prompts(root,model_lock,*,owner_token):
    import csv,hashlib,json
    from pathlib import Path
    from .artifacts import _inside,publish_records,sha256_file,verify_lock
    from .config import METHODS
    from .bindings import encoded
    if not isinstance(owner_token,str) or not owner_token:raise ValueError('owner token required')
    root=Path(root).resolve();path=_inside(root,model_lock);model=verify_lock(path,boundary=root)
    if model['identity']!='sd15-snapshot' or 'model.json' not in model['files']:raise ValueError('locked SD1.5 tokenizer required')
    metadata=json.loads((path.parent/'model.json').read_text())
    if metadata.get('family')!='stable-diffusion-v1-5':raise ValueError('SD1.5 family mismatch')
    snapshot=_inside(path.parent,metadata['snapshot'])
    files={name.removeprefix(metadata['snapshot']+'/'):digest for name,digest in model['files'].items() if name.startswith(metadata['snapshot']+'/')}
    verify_snapshot(snapshot,{'repository':metadata['repository'],'revision':metadata['revision'],'files':files})
    data=root/'splits/lock.json';locked_data=verify_lock(data,boundary=root)
    if 'class_groups.csv' not in locked_data['files']:raise ValueError('locked country mapping required')
    with (data.parent/'class_groups.csv').open(encoding='utf-8',newline='') as stream:names=[row['class_name'] for row in csv.DictReader(stream)]
    from transformers import CLIPTokenizer
    tokenizer=CLIPTokenizer.from_pretrained(str(snapshot/'tokenizer'),local_files_only=True)
    prompts={'base':['',*[METHODS['diffusion']['prompt'].format(country_name=name) for name in names]],
             'geo':[METHODS['geo']['negative_prompt'],*[METHODS['geo']['prompt'].format(country_name=name) for name in names]]}
    result=audit_prompts(tokenizer,prompts)
    record={'status':'observed','model_sha256':sha256_file(path),'templates':{key:METHODS[key] for key in ('diffusion','geo')},**result}
    content=encoded(record);version=hashlib.sha256(content).hexdigest()
    return publish_records(root,f'deployment/prompt_audits/{version}','prompt-audit',{'audit.json':content},
        {model_lock:sha256_file(path),data.relative_to(root).as_posix():sha256_file(data)},owner_token=owner_token)
