"""Diff-II model components, corrected embedding restore and pixel conversion."""
import math
import random

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.transforms.functional import InterpolationMode, resize

from .common import read_json, save_tensor

CANVAS = (896, 384)


def fit_geometry(image):
    array = np.array(image.convert('RGB'), copy=True)
    x = torch.from_numpy(array).permute(2, 0, 1).float() / 255
    h, w = x.shape[-2:]
    scale = min(CANVAS[0] / w, CANVAS[1] / h)
    nw, nh = (min(CANVAS[i], max(1, math.floor(n * scale + .5)))
              for i, n in enumerate([w, h]))
    x = resize(x, [nh, nw], interpolation=InterpolationMode.BILINEAR, antialias=True)
    left, top = (CANVAS[0] - nw) // 2, (CANVAS[1] - nh) // 2
    x = torch.nn.functional.pad(x, (left, CANVAS[0] - nw - left, top, CANVAS[1] - nh - top), mode='reflect')
    return x * 2 - 1, [left, top, left + nw, top + nh]


def decode_pixels(decoded, crop):
    # Exactly one [-1,1] -> [0,255] conversion. No uint8 multiplication.
    x = ((decoded.detach().float().cpu() / 2 + .5).clamp(0, 1) * 255).round()
    if x.ndim == 4:
        if x.shape[0] != 1:
            raise ValueError('expected one generated image')
        x = x[0]
    pixels = x.permute(1, 2, 0).to(torch.uint8).numpy()
    return Image.fromarray(pixels, mode='RGB').crop(tuple(crop))


class LoRALinear(nn.Module):
    """Original Diffusers LoRALinearLayer initialization and unscaled rank update."""
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False).to(device=base.weight.device, dtype=torch.float32)
        self.up = nn.Linear(rank, base.out_features, bias=False).to(device=base.weight.device, dtype=torch.float32)
        nn.init.normal_(self.down.weight, std=1 / rank)
        nn.init.zeros_(self.up.weight)
        self.base.requires_grad_(False)

    def forward(self, x):
        value = self.up(self.down(x.to(self.down.weight.dtype)))
        return self.base(x) + value.to(x.dtype)


def install_lora(unet, rank):
    modules = dict(unet.named_modules())
    names = [name for name, module in modules.items()
             if isinstance(module, nn.Linear) and any(name.endswith(s) for s in
                  ['.to_q', '.to_k', '.to_v', '.to_out.0'])]
    if not names:
        raise ValueError('no U-Net attention projections found')
    for name in names:
        parent_name, attribute = name.rsplit('.', 1)
        setattr(modules[parent_name], attribute, LoRALinear(modules[name], rank))
    return names


def lora_state(unet):
    return {k: v.detach().cpu() for k, v in unet.state_dict().items()
            if '.down.weight' in k or '.up.weight' in k}


def restore_embeddings(text_encoder, tokenizer, checkpoint):
    """Restore on the embedding device after adding every token exactly once."""
    names = checkpoint['name2placeholder']
    vectors = checkpoint['learned_embeds_dict']
    if len(set(names.values())) != len(names) or set(names.values()) != set(vectors):
        raise ValueError('concept token mapping mismatch')
    for token in vectors:
        if token in tokenizer.get_vocab():
            raise ValueError('concept token already exists: ' + token)
    if tokenizer.add_tokens(list(vectors)) != len(vectors):
        raise ValueError('failed to add all concept tokens')
    text_encoder.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    weights = text_encoder.get_input_embeddings().weight
    with torch.no_grad():
        for token, vector in vectors.items():
            vector = torch.as_tensor(vector).reshape(-1)
            if vector.shape != weights.shape[1:] or not torch.isfinite(vector).all():
                raise ValueError('invalid learned embedding shape or values')
            token_id = tokenizer.convert_tokens_to_ids(token)
            weights[token_id].copy_(vector.to(device=weights.device, dtype=weights.dtype))
    return names


def base_pipeline(out, dtype=torch.float32):
    from diffusers import StableDiffusionPipeline
    pipe = StableDiffusionPipeline.from_pretrained(str(out / 'model'), local_files_only=True,
                torch_dtype=dtype, safety_checker=None, requires_safety_checker=False)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def learned_pipeline(out, config):
    pipe = base_pipeline(out, torch.float32)
    checkpoint = torch.load(out / 'concept/final.pt', map_location='cpu', weights_only=True)
    names = restore_embeddings(pipe.text_encoder, pipe.tokenizer, checkpoint)
    install_lora(pipe.unet, config['concept']['rank'])
    state = pipe.unet.state_dict()
    if set(lora_state(pipe.unet)) != set(checkpoint['lora']):
        raise ValueError('LoRA layout mismatch')
    for key, value in checkpoint['lora'].items():
        state[key].copy_(value)
    pipe.to(device='cuda', dtype=torch.float16)
    pipe.unet.eval()
    pipe.vae.eval()
    pipe.text_encoder.eval()
    return pipe, names


def circle(z1, z2, rng):
    if z1.shape != z2.shape or not torch.isfinite(z1).all() or not torch.isfinite(z2).all():
        raise ValueError('incompatible inversion pair')
    a, b = z1.float(), z2.float()
    norm = a.norm() * b.norm()
    if float(norm) <= 0:
        raise ValueError('zero inversion norm')
    theta = torch.acos(((a * b).sum() / norm).clamp(-1, 1))
    if abs(float(torch.sin(theta))) < 1e-6:
        raise ValueError('degenerate inversion pair')
    lam = rng.random() * (2 * math.pi / float(theta))
    z = (torch.sin((1 + lam) * theta) * a - torch.sin(lam * theta) * b) / torch.sin(theta)
    if not torch.isfinite(z).all():
        raise ValueError('nonfinite circle result')
    return z, {'theta': float(theta), 'lambda': lam}
