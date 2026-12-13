"""Country textual inversion with a single independent FP32 embedding parameter.

Artifact ownership, frozen split verification and image padding belong to the caller.
This module deliberately has no diffusers dependency so the optimizer is CPU-testable.
"""
import hashlib
import json
import time
from pathlib import Path

import torch


PROMPT = 'A realistic street-level road photograph in {token}.'


def _integer(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f'invalid {label}')
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f'invalid {label}') from exc


def _country(value):
    value = _integer(value, 'country')
    if not 0 <= value < 124:
        raise ValueError('country must be in 0..123')
    return value


def required_countries(groups, confusers):
    """Union eligible target countries and their frozen nearest confusers."""
    if not isinstance(confusers, dict):
        raise ValueError('full frozen confuser mapping required')
    mapping = {}
    for source, target in confusers.items():
        source, target = _country(source), _country(target)
        if source in mapping or source == target:
            raise ValueError('duplicate or self confuser')
        mapping[source] = target
    if set(mapping) != set(range(124)):
        raise ValueError('all 124 frozen mining keys required')
    selected, seen = set(), set()
    for row in groups:
        country = _country(row['class_id'])
        original = _integer(row['n_original'], 'original count')
        train = _integer(row['n_train'], 'train count')
        if country in seen or original < 1 or train < 1:
            raise ValueError('invalid class groups')
        seen.add(country)
        if train < 20 and original > 1:
            selected.update((country, mapping[country]))
    return sorted(selected)


def token_name(class_id):
    return f'<geo_{_country(class_id):03d}>'


def country_seed(class_id, base=314159):
    if type(base) is not int or base < 0:
        raise ValueError('invalid seed base')
    return (base + _country(class_id)) % (2**63 - 1)


class NewTokenEmbedding:
    """Replace new-token activations without optimizing any vocabulary matrix row."""

    def __init__(self, text_encoder, tokenizer, token, initializer='the'):
        ids = tokenizer.encode(initializer, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError('initializer must encode to exactly one existing token')
        initial = text_encoder.get_input_embeddings().weight[ids[0]].detach().clone()
        self.initializer_id = ids[0]
        self.initial_vector_sha256 = hashlib.sha256(
            initial.to(dtype=torch.float32).cpu().contiguous().numpy().tobytes()).hexdigest()
        if tokenizer.add_tokens(token) != 1:
            raise ValueError('country token already registered')
        text_encoder.resize_token_embeddings(len(tokenizer))
        for parameter in text_encoder.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None
        self.token_id = tokenizer.convert_tokens_to_ids(token)
        embedding = text_encoder.get_input_embeddings()
        with torch.no_grad():
            embedding.weight[self.token_id].copy_(initial)
        self.vector = torch.nn.Parameter(initial.to(device=embedding.weight.device,
                                                     dtype=torch.float32))

        def replace(module, inputs, output):
            mask = (inputs[0] == self.token_id).unsqueeze(-1)
            return torch.where(mask, self.vector.to(dtype=output.dtype), output)

        self._hook = embedding.register_forward_hook(replace)

    def close(self):
        self._hook.remove()

    def export_vector(self):
        return self.vector.detach().cpu().clone()


def _validate_rows(rows, class_id):
    if not isinstance(rows, list) or not rows:
        raise ValueError('nonempty country train rows required')
    seen = set()
    for row in rows:
        if (not isinstance(row, dict) or _country(row.get('class_id')) != class_id
                or row.get('split') != 'train' or row.get('sample_type', 'real') != 'real'
                or row.get('is_synthetic') not in (False, 'false')):
            raise ValueError('only country real train rows are permitted')
        image_id = row.get('image_id')
        if not isinstance(image_id, str) or not image_id or image_id in seen:
            raise ValueError('unique image IDs required')
        seen.add(image_id)
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _freeze_component(model, device, *, checkpointing=False):
    model.to(device=device, dtype=torch.float32)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    if checkpointing:
        # CLIP and older diffusers versions gate gradient checkpointing on training.
        # Enabling that gate is safe only when it cannot activate stochastic dropout.
        for module in model.modules():
            if isinstance(module, torch.nn.modules.dropout._DropoutNd) and module.p:
                raise ValueError('checkpointed frozen components require zero dropout')
            config = getattr(module, 'config', None)
            for name in ('dropout', 'attention_dropout', 'hidden_dropout_prob',
                         'attention_probs_dropout_prob'):
                if config is not None and getattr(config, name, 0):
                    raise ValueError('checkpointed frozen components require zero dropout')
        enabled = False
        for name in ('gradient_checkpointing_enable', 'enable_gradient_checkpointing'):
            method = getattr(model, name, None)
            if method is not None:
                method()
                enabled = True
                break
        if enabled:
            model.train()


def _validate_checkpoint(saved, identity, config, image_ids):
    required = {'schema_version', 'identity', 'config', 'vector', 'optimizer', 'rng',
                'noise_rng', 'order', 'cursor', 'exposures', 'history', 'completed_steps'}
    if not isinstance(saved, dict) or not required.issubset(saved):
        raise ValueError('incomplete textual inversion checkpoint')
    if saved['schema_version'] != 1 or saved['identity'] != identity or saved['config'] != config:
        raise ValueError('textual inversion checkpoint identity/config mismatch')
    completed = saved['completed_steps']
    if (type(completed) is not int or not 0 <= completed <= config['steps']
            or not isinstance(saved['history'], list) or len(saved['history']) != completed
            or set(saved['exposures']) != set(image_ids)
            or any(type(value) is not int or value < 0 for value in saved['exposures'].values())
            or sum(saved['exposures'].values()) != completed * config['accumulation']
            or sorted(saved['order']) != list(range(len(image_ids)))
            or type(saved['cursor']) is not int or not 0 <= saved['cursor'] <= len(image_ids)):
        raise ValueError('textual inversion checkpoint progress mismatch')
    if (not isinstance(saved['vector'], torch.Tensor) or saved['vector'].dtype != torch.float32
            or not torch.isfinite(saved['vector']).all()):
        raise ValueError('invalid learned vector checkpoint')


def train_embedding(components, rows, load_image, output_path, *, identity, class_id,
                    steps=1000, accumulation=4, on_step=None, device='cuda',
                    checkpoint_every=100):
    """Learn one country vector, committing recoverable optimizer-update boundaries.

    ``on_step`` runs after a durable checkpoint; it can raise to stop safely. With
    no callback, checkpoints follow ``checkpoint_every`` and always include the end.
    ``steps`` is configurable for CPU verification; production uses 1000.
    """
    from geobench.training import _atomic_checkpoint, _rng_state, _restore_rng

    started = time.monotonic()
    class_id = _country(class_id)
    fingerprint = _validate_rows(rows, class_id)
    if not isinstance(identity, str) or not identity:
        raise ValueError('nonempty training identity required')
    if (type(steps) is not int or steps < 1 or accumulation != 4 or type(accumulation) is not int
            or type(checkpoint_every) is not int or checkpoint_every < 1):
        raise ValueError('invalid optimizer schedule; accumulation must be four')
    if torch.is_autocast_enabled('cuda') or torch.is_autocast_enabled('cpu'):
        raise ValueError('textual inversion requires autocast OFF')
    device = torch.device(device)
    seed = country_seed(class_id)
    config = dict(class_id=class_id, seed=seed, steps=steps, accumulation=accumulation,
                  rows_sha256=fingerprint, prompt=PROMPT, initializer='the', lr=.002,
                  betas=[.9, .999], eps=1e-8, weight_decay=.01, dtype='float32',
                  gradient_checkpointing=True, device_type=device.type)
    path = Path(output_path)
    if path.is_symlink():
        raise ValueError('checkpoint path cannot be a symlink')
    saved = torch.load(path, map_location='cpu', weights_only=True) if path.exists() else None
    image_ids = [row['image_id'] for row in rows]
    if saved is not None:
        _validate_checkpoint(saved, identity, config, image_ids)
    scheduler = components['scheduler']
    if getattr(scheduler.config, 'prediction_type', 'epsilon') != 'epsilon':
        raise ValueError('textual inversion requires DDPM epsilon prediction')
    timesteps = getattr(scheduler.config, 'num_train_timesteps', None)
    if type(timesteps) is not int or timesteps < 1:
        raise ValueError('invalid DDPM forward scheduler')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    shuffle = torch.Generator(device='cpu').manual_seed(seed)
    noise_generator = torch.Generator(device=device).manual_seed(seed + 1)
    vae, unet, encoder = (components[name] for name in ('vae', 'unet', 'text_encoder'))
    _freeze_component(vae, device)
    _freeze_component(unet, device, checkpointing=True)
    _freeze_component(encoder, device, checkpointing=True)
    tokenizer = components['tokenizer']
    token = NewTokenEmbedding(encoder, tokenizer, token_name(class_id))
    optimizer = torch.optim.AdamW([token.vector], lr=.002, betas=(.9, .999), eps=1e-8,
                                 weight_decay=.01, foreach=False, fused=False)
    state = dict(completed_steps=0, history=[], exposures=dict.fromkeys(image_ids, 0),
                 order=torch.randperm(len(rows), generator=shuffle).tolist(), cursor=0)
    try:
        if saved is not None:
            if saved['vector'].shape != token.vector.shape:
                raise ValueError('checkpoint vector shape mismatch')
            with torch.no_grad():
                token.vector.copy_(saved['vector'].to(device))
            optimizer.load_state_dict(saved['optimizer'])
            state = {name: saved[name] for name in state}
            _restore_rng(saved['rng'], shuffle)
            noise_generator.set_state(saved['noise_rng'])
        prompt = PROMPT.format(token=token_name(class_id))
        full_ids = tokenizer.encode(prompt, add_special_tokens=True)
        if len(full_ids) > tokenizer.model_max_length:
            raise ValueError('approved training prompt would be truncated')
        ids = tokenizer(prompt, padding='max_length',
                        truncation=True, max_length=tokenizer.model_max_length,
                        return_tensors='pt').input_ids.to(device)
        if not (ids == token.token_id).any():
            raise ValueError('country token missing from training prompt')
        path.parent.mkdir(parents=True, exist_ok=True)
        for step in range(state['completed_steps'] + 1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for _ in range(accumulation):
                if state['cursor'] == len(rows):
                    state['order'] = torch.randperm(len(rows), generator=shuffle).tolist()
                    state['cursor'] = 0
                index = state['order'][state['cursor']]
                row = rows[index]
                image = load_image(row)
                if (not isinstance(image, torch.Tensor) or image.dtype != torch.float32
                        or image.ndim != 3 or image.shape[0] != 3
                        or min(image.shape[1:]) < 8 or any(size % 8 for size in image.shape[1:])
                        or not torch.isfinite(image).all() or image.min() < -1 or image.max() > 1):
                    raise ValueError('images must be finite FP32 native padded CHW in [-1,1]')
                with torch.no_grad():
                    latents = vae.encode(image.unsqueeze(0).to(device)).latent_dist.sample(
                        generator=noise_generator) * vae.config.scaling_factor
                noise = torch.randn(latents.shape, dtype=torch.float32, device=device,
                                    generator=noise_generator)
                timestep = torch.randint(0, timesteps, (1,), device=device,
                                         generator=noise_generator, dtype=torch.long)
                noisy = scheduler.add_noise(latents, noise, timestep).requires_grad_(True)
                hidden = encoder(ids)[0]
                prediction = unet(noisy, timestep, encoder_hidden_states=hidden).sample
                if prediction.dtype != torch.float32:
                    raise ValueError('diffusion prediction must be FP32')
                loss = torch.nn.functional.mse_loss(prediction, noise, reduction='mean')
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite diffusion loss')
                (loss / accumulation).backward()
                losses.append(float(loss.detach()))
                state['cursor'] += 1
                state['exposures'][row['image_id']] += 1
            if (token.vector.grad is None or token.vector.grad.dtype != torch.float32
                    or not torch.isfinite(token.vector.grad).all()):
                raise ValueError('nonfinite or missing FP32 token gradient')
            optimizer.step()
            if not torch.isfinite(token.vector).all():
                raise ValueError('nonfinite updated country vector')
            state['completed_steps'] = step
            state['history'].append(dict(step=step, loss=sum(losses) / accumulation))
            if step % checkpoint_every == 0 or step == steps or on_step is not None:
                _atomic_checkpoint(path, dict(schema_version=1, identity=identity, config=config,
                    vector=token.export_vector(), optimizer=optimizer.state_dict(), **state,
                    rng=_rng_state(shuffle), noise_rng=noise_generator.get_state()))
            if on_step is not None:
                on_step(step)
        token_identity = dict(token=token_name(class_id), token_id=token.token_id, initializer='the',
            initializer_id=token.initializer_id, initial_embedding_sha256=token.initial_vector_sha256)
        return dict(vector=token.export_vector(), identity=identity, config=config, **state,
                    token_identity=token_identity,
                    elapsed_seconds=time.monotonic() - started)
    finally:
        token.close()
