import torch
import pytest
from PIL import Image
from geobench.augmentation.diffusion import generate_image


class Posterior:
    def sample(self, generator=None): return torch.zeros(1,4,2,2)
class VAE:
    class config: scaling_factor=1.0
    def encode(self, x):
        assert x.shape == (1,3,16,16)
        return type('Enc',(),{'latent_dist':Posterior()})()
    def decode(self, x): return type('Dec',(),{'sample':torch.zeros(1,3,16,16)})()
class Tokenizer:
    model_max_length=77
    def __call__(self, text, **kwargs):
        return {'input_ids':torch.ones(1,77,dtype=torch.long)}
class Text:
    def __call__(self, ids): return (torch.zeros(1,77,2),)
class UNet:
    def __call__(self, latent, timestep, encoder_hidden_states=None):
        return type('Pred',(),{'sample':torch.zeros_like(latent)})()
class Scheduler:
    def __init__(self):
        self.calls=0
        self.config={'algorithm_type':'dpmsolver++','solver_order':2,'solver_type':'midpoint',
                     'timestep_spacing':'linspace','lower_order_final':True,'thresholding':False,'use_karras_sigmas':False}
    def set_timesteps(self,n,device=None): self.timesteps=torch.arange(n-1,-1,-1)
    def set_begin_index(self,i): self.begin=i
    def add_noise(self,latents,noise,timestep): return latents+noise
    def scale_model_input(self,latents,timestep): return latents
    def step(self,pred,timestep,latents):
        self.calls+=1
        return type('Step',(),{'prev_sample':latents})()


def test_native_geometry_active_steps_and_seed_replay():
    image=Image.new('RGB',(15,15),'white'); scheduler=Scheduler()
    args=dict(vae=VAE(),unet=UNet(),tokenizer=Tokenizer(),text_encoder=Text(),scheduler=scheduler,device='cpu',vae_seed=3,latent_seed=4)
    output, metadata=generate_image(image,'Example',.25,**args)
    assert output.shape==(3,15,15)
    assert metadata['active_steps']==12 and scheduler.calls==12 and scheduler.begin==38
    assert torch.allclose(output,torch.full((3,15,15),.5))


def test_invalid_strength_fails_before_model_call():
    with pytest.raises(ValueError):
        generate_image(Image.new('RGB',(15,15)), 'Example', .6, vae=None,unet=None,tokenizer=None,text_encoder=None,scheduler=None,device='cpu',vae_seed=1,latent_seed=2)


def test_latent_noise_is_paired_across_strengths():
    class Capture(Scheduler):
        def add_noise(self, latents, noise, timestep):
            self.noise=noise.clone()
            return super().add_noise(latents,noise,timestep)
    captures=[]
    for strength in (.25,.35,.5):
        scheduler=Capture()
        generate_image(Image.new('RGB',(15,15)), 'Example', strength, vae=VAE(), unet=UNet(), tokenizer=Tokenizer(), text_encoder=Text(), scheduler=scheduler, device='cpu', vae_seed=3, latent_seed=4)
        captures.append(scheduler.noise)
    assert all(torch.equal(captures[0], noise) for noise in captures[1:])


def test_prompt_overflow_blocks_before_vae():
    class TooLong(Tokenizer):
        def __call__(self,text,**kwargs): return {'input_ids':torch.ones(1,78,dtype=torch.long)}
    with pytest.raises(ValueError,match='prompt exceeds'):
        generate_image(Image.new('RGB',(15,15)), 'Example', .25, vae=None,unet=UNet(),tokenizer=TooLong(),text_encoder=Text(),scheduler=Scheduler(),device='cpu',vae_seed=1,latent_seed=2)


def test_sampler_rejects_incompatible_scheduler():
    scheduler=Scheduler()
    scheduler.config['solver_order']=1
    with pytest.raises(ValueError,match='scheduler'):
        generate_image(Image.new('RGB',(15,15)), 'Example', .25, vae=VAE(),unet=UNet(),tokenizer=Tokenizer(),text_encoder=Text(),scheduler=scheduler,device='cpu',vae_seed=1,latent_seed=2)


def test_sampler_rejects_train_mode_module():
    model=torch.nn.Linear(2,2)
    assert model.training
    with pytest.raises(ValueError,match='FP32 eval'):
        generate_image(Image.new('RGB',(15,15)), 'Example', .25, vae=model,unet=UNet(),tokenizer=Tokenizer(),text_encoder=Text(),scheduler=Scheduler(),device='cpu',vae_seed=1,latent_seed=2)


def test_guided_loop_steps_scheduler_once_per_active_timestep():
    class VariedText:
        def __call__(self, ids): return (torch.arange(154,dtype=torch.float32).reshape(1,77,2),)
    scheduler=Scheduler()
    output,meta=generate_image(Image.new('RGB',(15,15)), 'Example', .25, vae=VAE(),unet=UNet(),tokenizer=Tokenizer(),text_encoder=VariedText(),scheduler=scheduler,device='cpu',vae_seed=1,latent_seed=2,
                               variant='A2',confuser_country='Other',role='final',class_id=1,slot=0,attempt=0)
    assert output.shape==(3,15,15)
    assert scheduler.calls==meta['active_steps']==len(meta['guidance'])==12
    assert meta['guidance'][0]['positive_noise_seed'] != meta['guidance'][0]['confuser_noise_seed']


def test_sampler_rejects_autocast():
    with torch.autocast(device_type='cpu'):
        with pytest.raises(ValueError, match='autocast'):
            generate_image(Image.new('RGB',(15,15)),'Example',.25,vae=VAE(),unet=UNet(),tokenizer=Tokenizer(),text_encoder=Text(),scheduler=Scheduler(),device='cpu',vae_seed=1,latent_seed=2)


def test_e2_policy_records_all_shared_generation_code(monkeypatch,tmp_path):
    from geobench.augmentation.diffusion import e2_policy
    import geobench.augmentation.jobs as jobs
    before=e2_policy()
    changed=tmp_path/'jobs.py';changed.write_text('changed')
    monkeypatch.setattr(jobs,'__file__',str(changed))
    after=e2_policy()
    assert before['shared']['dependency_code_sha256'][jobs.__name__] != after['shared']['dependency_code_sha256'][jobs.__name__]


def test_guidance_failure_records_nullable_strict_json_diagnostics():
    import json
    from geobench.augmentation.quality import TechnicalRejection
    with pytest.raises(TechnicalRejection,match='invalid_condition_std') as failure:
        generate_image(Image.new('RGB',(15,15)),'Example',.25,vae=VAE(),unet=UNet(),tokenizer=Tokenizer(),
            text_encoder=Text(),scheduler=Scheduler(),device='cpu',vae_seed=1,latent_seed=2,
            variant='A1',role='final',class_id=0,slot=0,attempt=0)
    row=failure.value.guidance[0]
    assert row['N']==12 and row['status']=='rejected' and row['d_pos'] is None and row['alpha'] is None
    assert {'t_sched','t_norm','baseline_type','positive_statistics','confuser_statistics','scheduler_update_index'}<=set(row)
    assert row['t_norm']==1.0 and row['gamma']==0.0
    assert isinstance(row['positive_noise_seed'],int)
    assert row['positive_statistics']['original_std']==0.0
    json.dumps(row,allow_nan=False)


@pytest.mark.parametrize('variant',['A1','A2','A3'])
@pytest.mark.parametrize('value',[float('nan'),1e30])
def test_nonfinite_unet_output_is_retryable_with_strict_failure_trace(variant,value):
    from geobench.augmentation.quality import TechnicalRejection
    class VariedText:
        def __call__(self,ids):return (torch.arange(154,dtype=torch.float32).reshape(1,77,2),)
    class InvalidUNet:
        def __call__(self,latent,timestep,**kwargs):return type('Output',(),{'sample':torch.full_like(latent,value)})()
    with pytest.raises(TechnicalRejection,match='nonfinite_guidance') as failure:
        generate_image(Image.new('RGB',(15,15)),'Example',.25,vae=VAE(),unet=InvalidUNet(),tokenizer=Tokenizer(),
            text_encoder=VariedText(),scheduler=Scheduler(),device='cpu',vae_seed=1,latent_seed=2,
            variant=variant,confuser_country='Other' if variant!='A1' else None,class_id=0,slot=0,attempt=0)
    assert failure.value.guidance[0]['status']=='rejected'
    row=failure.value.guidance[0]
    assert row['t_norm']==1.0 and row['gamma']==0.0
    assert isinstance(row['positive_noise_seed'],int) and row['positive_statistics']['corrupted_std']>0
    assert row['baseline_norm'] is None


@pytest.mark.parametrize('failure_stage',['noise','scheduler','decode'])
def test_late_numerical_rejection_keeps_guidance_and_seed_provenance(failure_stage):
    import json
    from geobench.augmentation.quality import TechnicalRejection
    class VariedText:
        def __call__(self,ids):return (torch.arange(154,dtype=torch.float32).reshape(1,77,2),)
    class BrokenScheduler(Scheduler):
        def add_noise(self,*args):
            result=super().add_noise(*args)
            return result*float('nan') if failure_stage=='noise' else result
        def step(self,*args):
            result=super().step(*args)
            if failure_stage=='scheduler':result.prev_sample.fill_(float('nan'))
            return result
    class BrokenVAE(VAE):
        def decode(self,latent):
            result=super().decode(latent)
            if failure_stage=='decode':result.sample.fill_(float('nan'))
            return result
    with pytest.raises(TechnicalRejection) as failure:
        generate_image(Image.new('RGB',(15,15)),'Example',.25,vae=BrokenVAE(),unet=UNet(),tokenizer=Tokenizer(),
            text_encoder=VariedText(),scheduler=BrokenScheduler(),device='cpu',vae_seed=1,latent_seed=2,
            variant='A1',role='final',class_id=0,slot=0,attempt=0)
    trace=failure.value.guidance
    assert failure.value.provenance['vae_seed']==1 and failure.value.provenance['latent_seed']==2
    if failure_stage!='noise':
        assert trace and trace[-1]['positive_noise_seed'] is not None
        assert trace[-1]['gamma'] is not None
    json.dumps(failure.value.provenance,allow_nan=False)


def test_infrastructure_error_exposes_completed_prefix_and_current_step():
    class VariedText:
        def __call__(self,ids):return (torch.arange(154,dtype=torch.float32).reshape(1,77,2),)
    class InterruptedScheduler(Scheduler):
        def step(self,*args):
            if self.calls==1:raise RuntimeError('fixture interruption')
            return super().step(*args)
    committed=[]
    with pytest.raises(RuntimeError,match='fixture interruption') as failure:
        generate_image(Image.new('RGB',(15,15)),'Example',.25,vae=VAE(),unet=UNet(),tokenizer=Tokenizer(),
            text_encoder=VariedText(),scheduler=InterruptedScheduler(),device='cpu',vae_seed=1,latent_seed=2,
            variant='A1',role='final',class_id=0,slot=0,attempt=0,diagnostic_callback=lambda rows:committed.append(list(rows)))
    assert len(committed[-1])==1 and committed[-1][0]['scheduler_update_index']==0
    assert len(failure.value.guidance)==2
    assert failure.value.guidance[-1]['status']=='interrupted'
    assert failure.value.guidance[-1]['step']==1 and failure.value.guidance[-1]['t_norm']==pytest.approx(10/11)
    assert failure.value.guidance[-1]['scheduler_update_index'] is None


def test_scaling_interruption_keeps_known_timestep_fields():
    class InterruptedScheduler(Scheduler):
        def scale_model_input(self,*args):raise RuntimeError('scaling interrupted')
    with pytest.raises(RuntimeError,match='scaling interrupted') as failure:
        generate_image(Image.new('RGB',(15,15)),'Example',.25,vae=VAE(),unet=UNet(),tokenizer=Tokenizer(),
            text_encoder=Text(),scheduler=InterruptedScheduler(),device='cpu',vae_seed=1,latent_seed=2,
            variant='A1',role='final',class_id=0,slot=0,attempt=0)
    row=failure.value.guidance[0]
    assert row['t_norm']==1. and row['gamma']==0. and row['N']==12
    assert row['positive_noise_seed'] is None and row['baseline_type']=='empty'


def test_runtime_loader_explicitly_selects_confirmed_standard_attention(monkeypatch,tmp_path):
    import sys,types
    from geobench.augmentation.diffusion import _load_runtime
    class Attention:pass
    class Component:
        def eval(self):return self
        def set_attn_processor(self,value):self.processor=value
        def disable_slicing(self):self.slicing=False
        def disable_tiling(self):self.tiling=False
    pipeline=types.SimpleNamespace(vae=Component(),unet=Component(),text_encoder=Component(),
        tokenizer=Tokenizer(),scheduler=types.SimpleNamespace(config={}))
    pipeline.to=lambda device:pipeline
    calls=[]
    class Loader:
        @staticmethod
        def from_pretrained(path,**kwargs):calls.append(kwargs);return pipeline
    module=types.ModuleType('diffusers');module.StableDiffusionImg2ImgPipeline=Loader
    processor=types.ModuleType('diffusers.models.attention_processor');processor.AttnProcessor=Attention
    monkeypatch.setitem(sys.modules,'diffusers',module)
    monkeypatch.setitem(sys.modules,'diffusers.models',types.ModuleType('diffusers.models'))
    monkeypatch.setitem(sys.modules,'diffusers.models.attention_processor',processor)
    monkeypatch.setenv('SLURM_JOB_ID','fixture');monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr('geobench.augmentation.diffusion.build_scheduler',lambda config:Scheduler())
    result=_load_runtime(tmp_path)
    assert isinstance(result['unet'].processor,Attention) and isinstance(result['vae'].processor,Attention)
    assert pipeline.vae.slicing is False and pipeline.vae.tiling is False
    assert calls[0]['local_files_only'] and calls[0]['torch_dtype']==torch.float32 and calls[0]['safety_checker'] is None
