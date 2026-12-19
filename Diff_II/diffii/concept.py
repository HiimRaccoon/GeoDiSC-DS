"""Joint train-only Textual Inversion and shared U-Net LoRA."""
import random
import time

import numpy as np
import torch
from PIL import Image

from .common import (atomic_json, complete, context, read_json, require_complete,
                     save_tensor, source_path, train_inputs)
from .model import base_pipeline, fit_geometry, install_lora, lora_state
from .training_core import _restore_rng, _rng_state


def run(deployment):
    started = time.monotonic()
    p, config, out = context(deployment)
    require_complete(out, 'prepare')
    rows, groups, index = train_inputs(p, out)
    cfg = config['concept']
    seed = config['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    pipe = base_pipeline(out)
    pipe.vae.requires_grad_(False).to(device='cuda', dtype=torch.float16)
    pipe.unet.requires_grad_(False).to('cuda')
    pipe.text_encoder.requires_grad_(False).to('cuda')
    mapping = {g['class_name']: f'<geo_{int(g["class_id"]):03d}>' for g in groups}
    original_count = len(pipe.tokenizer)
    assert pipe.tokenizer.add_tokens(list(mapping.values())) == 124
    pipe.text_encoder.resize_token_embeddings(len(pipe.tokenizer), mean_resizing=False)
    embedding = pipe.text_encoder.get_input_embeddings().weight
    with torch.no_grad():
        embedding[original_count:] = embedding[cfg['initializer_token_id']].clone()
    originals = embedding[:original_count].detach().clone()
    embedding.requires_grad_(True)
    projections = install_lora(pipe.unet, cfg['rank'])
    lora_params = [parameter for name, parameter in pipe.unet.named_parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW([{'params': lora_params, 'lr': cfg['learning_rate']},
                                  {'params': [embedding], 'lr': cfg['ti_learning_rate']}],
                                 betas=tuple(cfg['betas']), eps=cfg['eps'], weight_decay=cfg['weight_decay'])
    scaler = torch.amp.GradScaler('cuda')
    from diffusers import DDPMScheduler
    scheduler = DDPMScheduler.from_pretrained(out / 'model', subfolder='scheduler', local_files_only=True)
    if scheduler.config.prediction_type != 'epsilon':
        raise ValueError('concept training requires epsilon prediction')
    # WeightedRandomSampler weights match Diff-Mix imbalanced mode.
    weights = torch.tensor([1 / len(index[int(r['class_id'])]) for r in rows], dtype=torch.double)
    sampler_generator = torch.Generator().manual_seed(seed)
    order = torch.multinomial(weights, len(rows), replacement=True, generator=sampler_generator)
    position, step = 0, 0
    target = out / 'concept'
    target.mkdir(exist_ok=True)
    resume = target / 'last.pt'
    if resume.exists():
        saved = torch.load(resume, map_location='cpu', weights_only=True)
        own_state = pipe.unet.state_dict()
        for key, value in saved['lora'].items():
            own_state[key].copy_(value)
        with torch.no_grad():
            for token, value in saved['learned_embeds_dict'].items():
                embedding[pipe.tokenizer.convert_tokens_to_ids(token)].copy_(value.to('cuda'))
        optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        step, order, position = saved['step'], saved['order'], saved['position']
        _restore_rng(saved['rng'], sampler_generator)
    pipe.unet.train()
    pipe.text_encoder.train()
    atomic_json(target / 'layout.json', {'projections': projections, 'name2placeholder': mapping})
    def snapshot():
        return {'step': step, 'name2placeholder': mapping,
                'learned_embeds_dict': {token: embedding[pipe.tokenizer.convert_tokens_to_ids(token)].detach().cpu().clone()
                                       for token in mapping.values()},
                'lora': lora_state(pipe.unet), 'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                'rng': _rng_state(sampler_generator), 'order': order, 'position': position}
    while step < cfg['steps']:
        selected = []
        for _ in range(cfg['batch_size']):
            if position == len(order):
                order = torch.multinomial(weights, len(rows), replacement=True, generator=sampler_generator)
                position = 0
            selected.append(rows[int(order[position])])
            position += 1
        tensors, prompts = [], []
        for row in selected:
            with Image.open(source_path(p, row)) as image:
                from PIL import ImageOps
                tensor, _ = fit_geometry(ImageOps.exif_transpose(image).convert('RGB'))
            tensors.append(tensor)
            prompts.append(cfg['prompt'].format(token=mapping[row['class_name']]))
        images = torch.stack(tensors).to(device='cuda', dtype=torch.float16)
        input_ids = pipe.tokenizer(prompts, padding='max_length', max_length=pipe.tokenizer.model_max_length,
                                   truncation=True, return_tensors='pt').input_ids.to('cuda')
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            latent = pipe.vae.encode(images).latent_dist.sample() * pipe.vae.config.scaling_factor
        noise = torch.randn_like(latent)
        timestep = torch.randint(0, scheduler.config.num_train_timesteps, (len(selected),), device='cuda')
        with torch.autocast('cuda', dtype=torch.float16):
            encoded = pipe.text_encoder(input_ids)[0]
            prediction = pipe.unet(scheduler.add_noise(latent, noise, timestep), timestep,
                                   encoder_hidden_states=encoded).sample
            loss = torch.nn.functional.mse_loss(prediction.float(), noise.float())
        if not torch.isfinite(loss):
            raise ValueError('nonfinite concept loss')
        scaler.scale(loss).backward()
        # Only concept token gradients are eligible for optimization.
        embedding.grad[:original_count] = 0
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(lora_params, cfg['max_lora_grad_norm'])
        scaler.step(optimizer)
        scaler.update()
        with torch.no_grad():
            embedding[:original_count].copy_(originals)
        step += 1
        if step % 100 == 0:
            print(f'concept step={step}/{cfg["steps"]} loss={float(loss):.6f}', flush=True)
            atomic_json(target / 'progress.json', {'step': step, 'loss': float(loss),
                         'elapsed_seconds_this_attempt': time.monotonic() - started})
        if step % cfg['checkpoint_steps'] == 0:
            state = snapshot()
            save_tensor(resume, state)
            save_tensor(target / f'step_{step}.pt', {k: state[k] for k in
                        ['step', 'name2placeholder', 'learned_embeds_dict', 'lora']})
    final = target / 'final.pt'
    state = snapshot()
    save_tensor(final, {k: state[k] for k in ['step', 'name2placeholder', 'learned_embeds_dict', 'lora']})
    if not torch.equal(embedding[:original_count], originals):
        raise ValueError('pretrained embedding rows changed')
    complete(out, 'concept', started, [final, target / 'layout.json'])
