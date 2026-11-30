"""Synthetic GPU receipts for rejection tests; no real deployment claims."""
import csv,io,json
from geobench.artifacts import publish_records,sha256_file
from geobench.config import METHODS,verified_configuration
from geobench.preflight import CONFORMANCE_CHECKS,ROLE_REQUIREMENTS


def evidence_fixture(root,monkeypatch,role,*,change=None):
    profile={'artifact_root':'/fixture/artifacts','cpu_count':8,'memory':'64G','walltime':'3-00:00:00',
             'account':'uit','partition':'normal','qos':'mig3-71','gres':'gpu:3g.71gb:1'}
    execution={'environment':{'python':{'version':'3.11','executable':'/python'},'packages':{
        name:{'version':'fixture','origin':'/fixture/'+name,'status':'observed'}
        for name in ('torch','torchvision','numpy','Pillow','diffusers','transformers')}},
        'code_sha256':{'probes.py':'a'*64,'training.py':'b'*64},'cuda':'12.4','cudnn':9000,
        'device':'NVIDIA H200 MIG 3g.71gb','driver_version':'fixture-driver','device_memory_bytes':71*1024**3}
    monkeypatch.setattr('geobench.deployment.capture_runtime',lambda **kwargs:{
        key:value for key,value in execution.items() if key not in ('device','driver_version','device_memory_bytes')})
    def publish(relative,identity,files,dependencies=None):
        return publish_records(root,relative,identity,files,dependencies or {},owner_token='fixture')
    def table(rows):
        out=io.StringIO(newline='');writer=csv.DictWriter(out,list(rows[0]));writer.writeheader();writer.writerows(rows);return out.getvalue().encode()
    rows=[{'image_id':str(i),'class_id':str(i%2),'class_name':['a','b'][i%2],'width':w,'height':h,
           'relative_path':str(i)+'.png','sha256':'a'*64,'decoded_pixel_sha256':'b'*64}
          for i,(w,h) in enumerate([(1536,662),(1030,703)]*65)]
    data=publish('splits','common-data:fixture',{'train.csv':table(rows),'class_groups.csv':b'class_id,class_name\n0,a\n1,b\n'})
    readiness=publish('deployment/data_readiness','data-readiness',{'V01.json':b'{}'})
    identity={'classifier':'classifier-weights','diffusion':'sd15-snapshot','dino':'dinov3-snapshot'}[role]
    metadata={'family':{'classifier':'efficientnet-b0','diffusion':'stable-diffusion-v1-5','dino':'dinov3-vitb16'}[role],
        'repository':METHODS['mining']['model'] if role=='dino' else 'fixture/model',
        'revision':METHODS['mining']['revision'] if role=='dino' else 'a'*40}
    model=publish('models/'+role,identity,{'model.json':json.dumps(metadata).encode(),'weights.pth':b'fixture'})
    model_ref=model.relative_to(root).as_posix()
    inputs=publish('deployment/probe_inputs/'+role,'probe-input:'+role,{'input.json':json.dumps({'model_lock':model_ref}).encode()},
        {model_ref:sha256_file(model)})
    if role=='diffusion':
        observations=[]
        for i,(w,h,pw,ph,offsets) in enumerate([(1536,662,1536,664,[0,1,0,1]),(1030,703,1032,704,[1,0,1,1])]):
            for strength,steps in ((.25,12),(.35,17),(.5,25)):
                for variant in ('A2','A3'):
                    observations.append({'source_id':str(i),'source_size':[w,h],'class_id':i,'country':['a','b'][i],
                        'confuser_country':['b','a'][i],'shape':[3,h,w],'strength':strength,'active_steps':steps,
                        'configured_steps':50,'variant':variant,'branches':3,'guidance_steps':steps,'seconds':1,
                        'padding':{'original_size':[w,h],'padded_size':[pw,ph],'offsets':offsets,
                                   'crop_bbox':[offsets[0],offsets[1],offsets[0]+w,offsets[1]+h]}})
        measured=12
    elif role=='classifier':
        observations=[{'phase':phase,'batch':batch,'input_shape':[batch,3,384,896],
                       **({'loss':1.0,'a4_mixed':True} if phase=='training' else {'shape':[batch,124]})}
                      for phase in ('training','inference') for batch in (128,1)]
        measured=258
    else:
        observations=[{'shape':[batch,768],'processor':[{'pixel_shape':[batch,3,224,224],'pixel_dtype':'torch.float32'}]}
                      for batch in (32,1)];measured=33
    probe_record={'role':role,'status':'observed','state_discarded':True,'warmup_discarded':True,'job_id':'123',
        'max_memory_bytes':1024,'seconds':12,'measured_examples':measured,'examples_per_second':measured/12,
        'execution_runtime':json.loads(json.dumps(execution)),'model_lock':model_ref,
        'configuration_sha256':verified_configuration()['sha256'],'observations':observations,
        'allocation':{key:value for key,value in profile.items() if key!='artifact_root'}}
    probe_record['allocation']['job_id']='123'
    deps={p.relative_to(root).as_posix():sha256_file(p) for p in (data,readiness,model,inputs)}
    record={'status':'verified','verification':{'classifier':'V09','diffusion':'V08','dino':'V10'}[role],
        'evidence_files':['observations.txt'],'profile':dict(profile),'execution_runtime':json.loads(json.dumps(execution)),
        'model_lock':model_ref,'probe_lock':'deployment/probes/'+role+'/lock.json'}
    if change:change(probe_record,record,deps)
    probe=publish('deployment/probes/'+role,'probe:'+role,{'probe.json':json.dumps(probe_record).encode()},deps)
    evidence={}
    for name in ROLE_REQUIREMENTS[role]:
        item=dict(record) if name==record['verification'] else {'status':'verified','verification':name,'evidence_files':['observations.txt']}
        item['conformance']=dict.fromkeys(CONFORMANCE_CHECKS[name],True)
        if name=='V03':item['profile']=profile
        dependencies={record['probe_lock']:sha256_file(probe)} if name==record['verification'] else {}
        path=publish('evidence/'+name,name,{'evidence.json':json.dumps(item).encode(),'observations.txt':b'fixture'},dependencies)
        evidence[name]={'path':path.relative_to(root).as_posix(),'sha256':sha256_file(path)}
    return evidence,profile
