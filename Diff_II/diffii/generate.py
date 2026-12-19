"""DDIM inversion pool, same-country circles and singleton Gaussian generation."""
import itertools
import random
import time

import numpy as np
import torch
from PIL import Image, ImageOps

from .common import (atomic_json, complete, context, read_json, require_complete,
                     save_tensor, sha, source_path, train_inputs, write_csv)
from .model import circle, decode_pixels, fit_geometry, learned_pipeline


@torch.inference_mode()
def invert(deployment):
    started = time.monotonic()
    p, c, out = context(deployment)
    require_complete(out, 'concept')
    _, _, index = train_inputs(p, out)
    from diffusers import DDIMInverseScheduler
    pipe, names = learned_pipeline(out, c)
    pipe.scheduler = DDIMInverseScheduler.from_config(pipe.scheduler.config)
    target = out / 'inversions'
    target.mkdir(exist_ok=True)
    entries = []
    for class_id, rows in index.items():
        if not 2 <= len(rows) < 20:
            continue
        for row in rows:
            path = target / f'{row["image_id"]}.pt'
            metadata = target / f'{row["image_id"]}.json'
            if not metadata.exists():
                with Image.open(source_path(p, row)) as image:
                    x, crop = fit_geometry(ImageOps.exif_transpose(image).convert('RGB'))
                prompt = c['concept']['prompt'].format(token=names[row['class_name']])
                latent = pipe.vae.encode(x.unsqueeze(0).to(device='cuda', dtype=torch.float16)).latent_dist.mean
                latent = latent * pipe.vae.config.scaling_factor
                pipe.scheduler.set_timesteps(c['inversion']['steps'], device='cuda')
                encoded, _ = pipe.encode_prompt(prompt, 'cuda', 1, False)
                for timestep in pipe.scheduler.timesteps:
                    model_input = pipe.scheduler.scale_model_input(latent, timestep)
                    noise = pipe.unet(model_input, timestep, encoder_hidden_states=encoded).sample
                    latent = pipe.scheduler.step(noise, timestep, latent).prev_sample
                if latent.shape != (1, 4, 48, 112) or not torch.isfinite(latent).all():
                    raise ValueError('invalid inversion')
                save_tensor(path, latent.cpu())
                atomic_json(metadata, {'image_id': row['image_id'], 'class_id': class_id,
                            'crop': crop, 'sha256': sha(path), 'source_sha256': row['sha256'],
                            'duplicate_group_id': row['duplicate_group_id']})
            meta = read_json(metadata)
            if meta['image_id'] != row['image_id'] or meta['class_id'] != class_id or meta['sha256'] != sha(path):
                raise ValueError('inversion identity or content differs')
            entries.append({'path': str(path.relative_to(out)), **meta})
            print('inversion', len(entries), '/210', flush=True)
    assert len(entries) == 210
    manifest = target / 'manifest.json'
    atomic_json(manifest, entries)
    complete(out, 'invert', started, [manifest] + [target / f'{e["image_id"]}.pt' for e in entries])


def slot_seed(class_id, slot, root=42):
    from hashlib import sha256
    return int.from_bytes(sha256(f'{root}:Diff-II:{class_id}:{slot}'.encode()).digest()[:4], 'big')


@torch.inference_mode()
def generate(deployment):
    started = time.monotonic()
    p, c, out = context(deployment)
    require_complete(out, 'concept')
    require_complete(out, 'invert')
    require_complete(out, 'caption')
    _, groups, index = train_inputs(p, out)
    from diffusers import DDIMScheduler
    pipe, names = learned_pipeline(out, c)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    suffixes = read_json(out / 'captions/suffixes.json')['suffixes']
    inversions = {e['image_id']: e for e in read_json(out / 'inversions/manifest.json')}
    target = out / 'synthetic'
    target.mkdir(exist_ok=True)
    manifest = []
    for g in groups:
        class_id, n = int(g['class_id']), int(g['n_train'])
        if n >= 20:
            continue
        rows = index[class_id]
        pairs = []
        if n >= 2:
            for a, b in itertools.combinations(rows, 2):
                first, second = inversions[a['image_id']], inversions[b['image_id']]
                if first['duplicate_group_id'] != second['duplicate_group_id'] and first['crop'] == second['crop']:
                    pairs.append((first, second))
            if not pairs:
                raise ValueError('no compatible distinct train pair')
        for slot in range(4 * n):
            seed = slot_seed(class_id, slot, c['seed'])
            image_id = f'diffii-{class_id:03d}-{slot:04d}'
            path = target / 'images' / f'{image_id}.png'
            provenance = target / 'provenance' / f'{image_id}.json'
            if provenance.exists():
                record = read_json(provenance)
                if sha(path) != record['sha256'] or record['seed'] != seed:
                    raise ValueError('synthetic resume mismatch')
                manifest.append(record)
                continue
            rng = random.Random(seed)
            suffix = rng.choice(suffixes)
            prompt = c['concept']['prompt'].format(token=names[g['class_name']]) + ' ' + suffix
            generator = torch.Generator(device='cpu').manual_seed(seed)
            interpolation = None
            if n == 1:
                # All singleton train classes, including original-dataset singletons.
                latent = torch.randn((1, 4, 48, 112), generator=generator, dtype=torch.float32)
                source_ids = [rows[0]['image_id']]
                with Image.open(source_path(p, rows[0])) as image:
                    _, crop = fit_geometry(ImageOps.exif_transpose(image).convert('RGB'))
                mode = 'gaussian'
            else:
                first, second = rng.choice(pairs)
                z1 = torch.load(out / first['path'], map_location='cpu', weights_only=True)
                z2 = torch.load(out / second['path'], map_location='cpu', weights_only=True)
                latent, interpolation = circle(z1, z2, rng)
                crop = first['crop']
                source_ids = [first['image_id'], second['image_id']]
                mode = 'circle'
            # Source-code long-tail strength=1 uses the suffixed prompt at every step.
            latent = latent.to(device='cuda', dtype=torch.float16) * pipe.scheduler.init_noise_sigma
            encoded, negative = pipe.encode_prompt(prompt, 'cuda', 1, True, negative_prompt='')
            embeddings = torch.cat([negative, encoded])
            pipe.scheduler.set_timesteps(c['generation']['steps'], device='cuda')
            for timestep in pipe.scheduler.timesteps:
                model_input = pipe.scheduler.scale_model_input(torch.cat([latent, latent]), timestep)
                uncond, cond = pipe.unet(model_input, timestep, encoder_hidden_states=embeddings).sample.chunk(2)
                prediction = uncond + c['generation']['guidance_scale'] * (cond - uncond)
                latent = pipe.scheduler.step(prediction, timestep, latent, eta=0.0).prev_sample
            decoded = pipe.vae.decode(latent / pipe.vae.config.scaling_factor).sample
            if not torch.isfinite(decoded).all():
                raise ValueError('nonfinite decoded image')
            image = decode_pixels(decoded, crop)
            path.parent.mkdir(exist_ok=True)
            temporary = path.with_suffix('.tmp.png')
            image.save(temporary, format='PNG')
            temporary.replace(path)
            record = {'image_id': image_id, 'class_id': class_id, 'class_name': g['class_name'],
                      'n_train': n, 'mode': mode, 'slot': slot, 'seed': seed, 'source_ids': source_ids,
                      'interpolation': interpolation, 'prompt': prompt, 'crop': crop,
                      'relative_path': str(path.relative_to(out)), 'sha256': sha(path),
                      'sample_type': 'final_synthetic'}
            atomic_json(provenance, record)
            manifest.append(record)
            print(f'generate {len(manifest)}/916 {g["class_name"]} {mode}', flush=True)
    assert len(manifest) == 916
    assert sum(r['mode'] == 'gaussian' for r in manifest) == 76
    for g in groups:
        n = int(g['n_train'])
        if n < 20:
            assert sum(r['class_id'] == int(g['class_id']) for r in manifest) == 4 * n
    manifest_path = target / 'manifest.json'
    atomic_json(manifest_path, manifest)
    complete(out, 'generate', started, [manifest_path] + [out / r['relative_path'] for r in manifest])
