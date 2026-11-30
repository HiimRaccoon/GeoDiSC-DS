import pytest
import torch
from geobench.augmentation.guidance import active_time, gamma_schedule, corrupt_condition, combine_predictions


def test_schedule_endpoints_and_single_step():
    assert active_time(0,1)==0
    assert active_time(0,3)==1 and active_time(2,3)==0
    assert gamma_schedule(1)==0 and gamma_schedule(.5)==1
    assert gamma_schedule(.7)==pytest.approx(.5)


def test_condition_statistics_are_per_sample_population():
    condition=torch.tensor([[[0.,1.],[2.,3.]], [[10.,12.],[14.,16.]]])
    noise=torch.tensor([[[1.,-1.],[.5,-.5]], [[-1.,2.],[0.,1.]]])
    output=corrupt_condition(condition,noise,.5)
    assert torch.allclose(output.mean((1,2)),condition.mean((1,2)),atol=1e-6)
    assert torch.allclose(output.std((1,2),correction=0),condition.std((1,2),correction=0),atol=1e-6)
    with pytest.raises(ValueError): corrupt_condition(torch.ones(1,2,2),noise[:1],.5)


def test_positive_distance_uses_cfg_sum():
    baseline=torch.zeros(1,1,1,2); positive=torch.ones_like(baseline); negative=torch.zeros_like(baseline)
    result,stats=combine_predictions(baseline,positive,negative,gamma=1)
    assert stats['d_pos'].item()==8
    assert torch.isfinite(result).all()
    expected_positive=4*torch.sigmoid(torch.tensor(.8*8))
    assert stats['w_pos'].item()==pytest.approx(float(expected_positive))
    assert stats['w_neg'].item()==-2
    assert torch.allclose(result,torch.full_like(result,.8*2+.2*float(expected_positive)))


def test_predict_step_uses_independent_condition_streams_and_geo_baseline():
    from geobench.augmentation.guidance import predict_step
    class Net:
        def __init__(self): self.conditions=[]
        def __call__(self, latent, timestep, encoder_hidden_states):
            self.conditions.append(encoder_hidden_states.clone())
            value=encoder_hidden_states.mean()
            return type('Prediction',(),{'sample':torch.ones_like(latent)*value})()
    positive=torch.tensor([[[0.,1.],[2.,3.]]]); confuser=positive+10
    net=Net(); context={'unet':net,'latent':torch.zeros(1,1,2,2),'timestep':99,'index':0,'count':3,
                        'positive':positive,'confuser':confuser,'baseline':torch.ones_like(positive),
                        'role':'final','class_id':1,'slot':2,'attempt':0,'variant':'A3'}
    result,diagnostics=predict_step(context)
    assert len(net.conditions)==3 and torch.equal(net.conditions[0],context['baseline'])
    assert diagnostics['positive_noise_seed'] != diagnostics['confuser_noise_seed']
    assert diagnostics['gamma']==0 and result.shape==(1,1,2,2)
    second,details=predict_step({**context,'unet':Net()})
    assert torch.equal(result,second) and details['positive_noise_seed']==diagnostics['positive_noise_seed']


def test_invalid_gamma_and_zero_corrupted_statistics_rejected():
    condition=torch.tensor([[[0.,1.],[2.,3.]]])
    with pytest.raises(ValueError): corrupt_condition(condition,torch.ones_like(condition),1.1)
    with pytest.raises(ValueError): corrupt_condition(condition,torch.ones_like(condition),0.)
    with pytest.raises(ValueError): combine_predictions(torch.zeros(1,1,1,1),torch.ones(1,1,1,1),torch.zeros(1,1,1,1),gamma=float('nan'))


@pytest.mark.parametrize('failure',['negative_norm','distance'])
def test_failed_confuser_branch_keeps_available_prior_branch_evidence(failure):
    import json
    from geobench.augmentation.guidance import predict_step
    from geobench.augmentation.quality import TechnicalRejection
    class Net:
        def __init__(self):self.calls=0
        def __call__(self,latent,timestep,encoder_hidden_states):
            self.calls+=1
            value=([0.,1.,float('nan')] if failure=='negative_norm' else [1e19,-1e19,0.])[self.calls-1]
            return type('Prediction',(),{'sample':torch.full_like(latent,value)})()
    positive=torch.tensor([[[0.,1.],[2.,3.]]])
    context={'unet':Net(),'latent':torch.zeros(1,1,1,1),'timestep':99,'index':0,'count':3,
             'positive':positive,'confuser':positive+10,'baseline':torch.ones_like(positive),
             'role':'final','class_id':1,'slot':2,'attempt':0,'variant':'A2'}
    with pytest.raises(TechnicalRejection) as error:predict_step(context)
    row=error.value.diagnostic
    assert row['gamma']==0 and row['t_norm']==1
    assert isinstance(row['positive_noise_seed'],int) and isinstance(row['confuser_noise_seed'],int)
    assert row['positive_noise_seed']!=row['confuser_noise_seed']
    assert row['baseline_norm'] is not None and row['positive_prediction_norm'] is not None
    assert row['positive_statistics']['corrupted_std']>0 and row['confuser_statistics']['corrupted_std']>0
    if failure=='distance':
        assert row['d_pos']==[None] and row['d_neg'][0]==pytest.approx(1e38)
        assert row['temperature']==0. and row['alpha']==.8
    json.dumps(row,allow_nan=False)
