"""Exercise real installed checkpointing APIs without downloading model weights."""
from types import SimpleNamespace

import pytest
import torch


def test_actual_clip_unet_checkpointing_backpropagates_only_to_country_vector(tmp_path):
    diffusers=pytest.importorskip('diffusers')
    transformers=pytest.importorskip('transformers')
    from diffusers.models.attention_processor import AttnProcessor
    from experiments.textual_inversion import train_embedding
    from test_textual_inversion import Tokenizer,VAE,rows,load_image
    previous=torch.get_num_threads();torch.set_num_threads(1)
    try:
        torch.manual_seed(7)
        encoder=transformers.CLIPTextModel(transformers.CLIPTextConfig(vocab_size=2,hidden_size=8,
            intermediate_size=16,num_hidden_layers=1,num_attention_heads=2,max_position_embeddings=77,
            attention_dropout=0.,bos_token_id=0,eos_token_id=1,pad_token_id=0))
        unet=diffusers.UNet2DConditionModel(sample_size=8,in_channels=3,out_channels=3,
            down_block_types=('CrossAttnDownBlock2D',),up_block_types=('CrossAttnUpBlock2D',),
            block_out_channels=(8,),layers_per_block=1,cross_attention_dim=8,attention_head_dim=2,
            norm_num_groups=4,dropout=0.)
        unet.set_attn_processor(AttnProcessor())
        original=encoder.get_input_embeddings().weight.detach().clone()
        scheduler=diffusers.DDPMScheduler(num_train_timesteps=10,prediction_type='epsilon')
        result=train_embedding(dict(vae=VAE(),unet=unet,text_encoder=encoder,
            tokenizer=Tokenizer(),scheduler=scheduler),rows(),load_image,tmp_path/'checkpoint.pt',
            identity='installed-provider-fixture',class_id=3,steps=1,device='cpu')
        assert result['completed_steps']==1 and torch.isfinite(result['vector']).all()
        assert not torch.equal(result['vector'],original[1])
        assert torch.equal(encoder.get_input_embeddings().weight[:2],original)
        assert all(not p.requires_grad and p.grad is None for p in encoder.parameters())
        assert all(not p.requires_grad and p.grad is None for p in unet.parameters())
    finally:torch.set_num_threads(previous)
