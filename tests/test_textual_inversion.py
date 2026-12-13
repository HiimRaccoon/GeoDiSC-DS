"""CPU contracts for country token learning; no diffusers downloads required."""
import copy
import hashlib
from types import SimpleNamespace

import pytest
import torch


class Tokenizer:
    model_max_length = 8

    def __init__(self):
        self.vocab = {'<pad>': 0, 'the': 1}

    def __len__(self):
        return len(self.vocab)

    def add_tokens(self, token):
        if token in self.vocab:
            return 0
        self.vocab[token] = len(self.vocab)
        return 1

    def convert_tokens_to_ids(self, token):
        return self.vocab[token]

    def encode(self, token, add_special_tokens=False):
        return [self.vocab.get(word, 0) for word in token.replace('.', ' .').split()]

    def __call__(self, text, **kwargs):
        ids = self.encode(text)
        maximum = kwargs.get('max_length', self.model_max_length)
        if kwargs.get('truncation'):
            ids = ids[:maximum]
        return SimpleNamespace(input_ids=torch.tensor([ids + [0] * (maximum - len(ids))]))


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding.from_pretrained(
            torch.tensor([[0.1, 0.2], [0.3, -0.2]]), freeze=False)
        self.projection = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.projection.weight.copy_(torch.eye(2))
        self.checkpointing = False
        self.activations = []

    def get_input_embeddings(self):
        return self.embedding

    def resize_token_embeddings(self, count):
        old = self.embedding.weight.detach().clone()
        self.embedding = torch.nn.Embedding(count, 2)
        with torch.no_grad():
            self.embedding.weight[:len(old)].copy_(old)
        return self.embedding

    def gradient_checkpointing_enable(self):
        self.checkpointing = True

    def forward(self, ids):
        hidden = self.projection(self.embedding(ids))
        if hidden.requires_grad:
            hidden.retain_grad()
            self.activations.append(hidden)
        return (hidden,)


class Posterior:
    def __init__(self, images):
        self.images = images

    def sample(self, generator=None):
        return self.images + 0.01 * torch.randn(
            self.images.shape, generator=generator, device=self.images.device)


class VAE(torch.nn.Module):
    config = SimpleNamespace(scaling_factor=0.5)

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def encode(self, images):
        return SimpleNamespace(latent_dist=Posterior(images * self.weight))


class UNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.7))
        self.checkpointing = False

    def enable_gradient_checkpointing(self):
        self.checkpointing = True

    def forward(self, noisy, timesteps, encoder_hidden_states):
        value = encoder_hidden_states.mean() * self.weight
        return SimpleNamespace(sample=value.expand_as(noisy))


class Scheduler:
    config = SimpleNamespace(num_train_timesteps=10, prediction_type='epsilon')

    def __init__(self):
        self.noises = []

    def add_noise(self, latents, noise, timesteps):
        self.noises.append(noise.detach().clone())
        return latents + noise


def components():
    return dict(tokenizer=Tokenizer(), text_encoder=Encoder(), vae=VAE(),
                unet=UNet(), scheduler=Scheduler())


def rows():
    return [dict(image_id=f'im-{i}', class_id=3, split='train', sample_type='real', is_synthetic='false')
            for i in range(3)]


def load_image(row):
    return torch.full((3, 8, 8), int(row['image_id'][-1]) / 4, dtype=torch.float32)


def test_country_union_contains_eligible_targets_and_their_confusers():
    from experiments.textual_inversion import required_countries
    groups = [dict(class_id=0, n_train=19, n_original=2),
              dict(class_id=1, n_train=20, n_original=2),
              dict(class_id=2, n_train=2, n_original=1)]
    confusers = {str(i): (i + 1) % 124 for i in range(124)}
    confusers['0'] = 8
    assert required_countries(groups, confusers) == [0, 8]


@pytest.mark.parametrize('change', ['missing', 'self', 'out_of_range'])
def test_country_union_rejects_invalid_frozen_mining(change):
    from experiments.textual_inversion import required_countries
    confusers = {str(i): (i + 1) % 124 for i in range(124)}
    if change == 'missing':
        confusers.pop('123')
    else:
        confusers['123'] = 123 if change == 'self' else 124
    with pytest.raises(ValueError):
        required_countries([dict(class_id=0, n_train=1, n_original=2)], confusers)


def test_country_union_rejects_zero_real_training_count():
    from experiments.textual_inversion import required_countries
    confusers = {str(i): (i + 1) % 124 for i in range(124)}
    with pytest.raises(ValueError):
        required_countries([dict(class_id=0, n_train=0, n_original=2)], confusers)


def test_token_learning_changes_only_separate_vector_even_with_weight_decay():
    from experiments.textual_inversion import NewTokenEmbedding, token_name
    encoder, tokenizer = Encoder(), Tokenizer()
    before = copy.deepcopy(encoder.state_dict())
    token = NewTokenEmbedding(encoder, tokenizer, token_name(3))
    assert token.initializer_id == 1
    expected_hash = hashlib.sha256(torch.tensor([.3, -.2], dtype=torch.float32).numpy().tobytes()).hexdigest()
    assert token.initial_vector_sha256 == expected_hash
    original = token.export_vector()
    optimizer = torch.optim.AdamW([token.vector], lr=.002, weight_decay=.01)
    for _ in range(3):
        optimizer.zero_grad()
        loss = encoder(torch.tensor([[0, token.token_id, 1]]))[0].square().mean()
        loss.backward()
        assert token.vector.grad is not None
        optimizer.step()
    assert not torch.equal(token.export_vector(), original)
    assert all(not parameter.requires_grad for parameter in encoder.parameters())
    assert torch.equal(encoder.embedding.weight[:2], before['embedding.weight'])
    assert torch.equal(encoder.projection.weight, before['projection.weight'])
    assert token.export_vector().device.type == 'cpu'
    token.close()
    assert not encoder(torch.tensor([[token.token_id]]))[0].requires_grad


def test_training_uses_mean_of_four_actual_diffusion_losses(tmp_path):
    from experiments.textual_inversion import train_embedding
    parts = components()
    frozen = {name: copy.deepcopy(parts[name].state_dict())
              for name in ('vae', 'unet', 'text_encoder')}
    result = train_embedding(parts, rows(), load_image, tmp_path / 'last.pt',
                             identity='fixture', class_id=3, steps=1, device='cpu')
    # The frozen encoder maps seven padding rows + one learned token to a scalar.
    vector = torch.nn.Parameter(torch.tensor([.3, -.2]))
    optimizer = torch.optim.AdamW([vector], lr=.002, betas=(.9, .999), eps=1e-8,
                                 weight_decay=.01, foreach=False)
    hidden_mean = (7 * torch.tensor([.1, .2]) + vector).mean() / 8
    losses = [(hidden_mean * .7 - noise).square().mean()
              for noise in parts['scheduler'].noises]
    expected_loss = sum(losses) / 4
    expected_loss.backward()
    optimizer.step()
    assert len(losses) == 4
    assert result['history'][0]['loss'] == pytest.approx(float(expected_loss.detach()))
    assert torch.equal(result['vector'], vector.detach())
    assert sum(result['exposures'].values()) == 4
    assert result['completed_steps'] == 1
    assert result['token_identity'] == dict(token='<geo_003>', token_id=2, initializer='the',
        initializer_id=1, initial_embedding_sha256=hashlib.sha256(
            torch.tensor([.3, -.2], dtype=torch.float32).numpy().tobytes()).hexdigest())
    # Independently check each chain-rule gradient, before AdamW can obscure a
    # missing accumulation division through its approximate scale invariance.
    for hidden, noise in zip(parts['text_encoder'].activations, parts['scheduler'].noises):
        expected_gradient = (2 * (hidden_mean.detach() * .7 - noise).mean()
                             * .7 / 16 / 4)
        torch.testing.assert_close(hidden.grad, torch.full_like(hidden, float(expected_gradient)))
    for name in ('vae', 'unet'):
        assert all(torch.equal(value, parts[name].state_dict()[key])
                   for key, value in frozen[name].items())
    assert torch.equal(frozen['text_encoder']['embedding.weight'],
                       parts['text_encoder'].embedding.weight[:2])
    assert parts['text_encoder'].checkpointing and parts['unet'].checkpointing


def test_training_rejects_prompt_truncation_even_when_country_token_survives(tmp_path):
    from experiments.textual_inversion import train_embedding
    parts = components()
    # Seven tokens retain the country token, but drop the approved prompt's period.
    parts['tokenizer'].model_max_length = 7
    path = tmp_path / 'last.pt'
    with pytest.raises(ValueError, match='prompt'):
        train_embedding(parts, rows(), load_image, path, identity='x', class_id=3,
                        steps=1, device='cpu')
    assert not path.exists()


def test_interruption_resume_matches_uninterrupted_tensor_history_and_exposures(tmp_path):
    from experiments.textual_inversion import train_embedding
    whole = train_embedding(components(), rows(), load_image, tmp_path / 'whole.pt',
                            identity='same', class_id=3, steps=5, device='cpu')

    def stop(step):
        if step == 2:
            raise InterruptedError('stop after durable update')

    path = tmp_path / 'resumed.pt'
    with pytest.raises(InterruptedError):
        train_embedding(components(), rows(), load_image, path, identity='same',
                        class_id=3, steps=5, device='cpu', on_step=stop)
    saved = torch.load(path, weights_only=True)
    assert saved['completed_steps'] == 2
    torch.manual_seed(999)
    resumed = train_embedding(components(), rows(), load_image, path, identity='same',
                              class_id=3, steps=5, device='cpu')
    assert torch.equal(whole['vector'], resumed['vector'])
    assert whole['history'] == resumed['history']
    assert whole['exposures'] == resumed['exposures']
    assert resumed['completed_steps'] == 5


@pytest.mark.parametrize('change', ['identity', 'steps', 'class_id', 'rows'])
def test_incompatible_resume_fails_without_overwriting_checkpoint(tmp_path, change):
    from experiments.textual_inversion import train_embedding
    path = tmp_path / 'last.pt'
    kwargs = dict(identity='original', class_id=3, steps=1, device='cpu')
    train_embedding(components(), rows(), load_image, path, **kwargs)
    content = path.read_bytes()
    changed_rows = rows()
    if change == 'rows':
        changed_rows[0]['image_id'] = 'different'
    else:
        kwargs[change] = {'identity': 'other', 'steps': 2, 'class_id': 4}[change]
    with pytest.raises(ValueError):
        train_embedding(components(), changed_rows, load_image, path, **kwargs)
    assert path.read_bytes() == content


@pytest.mark.parametrize('change', ['empty', 'duplicate', 'validation', 'synthetic', 'country'])
def test_training_rejects_invalid_rows_before_writing(tmp_path, change):
    from experiments.textual_inversion import train_embedding
    examples = rows()
    if change == 'empty':
        examples = []
    elif change == 'duplicate':
        examples[1] = examples[0]
    else:
        key, value = {'validation': ('split', 'validation'),
                      'synthetic': ('sample_type', 'traditional'),
                      'country': ('class_id', 5)}[change]
        examples[0][key] = value
    path = tmp_path / 'last.pt'
    with pytest.raises(ValueError):
        train_embedding(components(), examples, load_image, path, identity='x',
                        class_id=3, steps=1, device='cpu')
    assert not path.exists()


def test_seed_is_stable_and_country_specific():
    from experiments.textual_inversion import country_seed, token_name
    assert token_name(3) == '<geo_003>'
    assert country_seed(3) == country_seed(3)
    assert country_seed(3) != country_seed(4)
    for invalid in (-1, 124, True):
        with pytest.raises(ValueError):
            token_name(invalid)
