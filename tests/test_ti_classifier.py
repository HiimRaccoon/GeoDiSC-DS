"""Isolated TI classifier runs use the unchanged shared training/evaluation core."""
import hashlib
import io
import json
import signal

import pytest
import torch
from PIL import Image


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    from experiments import a3_ti
    from geobench import classifier, deployment, training, training_data
    from geobench.artifacts import publish_records, sha256_file
    from geobench.config import verified_configuration
    from geobench.images import decoded_pixel_sha256
    from torch.utils.data import DataLoader

    root = tmp_path / 'root'; root.mkdir()
    dataset = tmp_path / 'dataset'; dataset.mkdir()

    def lock(relative, identity, files, deps=None, name='lock.json'):
        path = publish_records(root, relative, identity, files, deps or {},
                               owner_token='fixture', lock_name=name)
        return {path.relative_to(root).as_posix(): sha256_file(path)}

    ready = lock('deployment/data_readiness', 'data-readiness',
                 {'V01.json': a3_ti.encoded(dict(dataset_root=str(dataset)))})
    real, groups = [], []
    for country in range(124):
        count = 2 if country == 123 else 1
        for index in range(count):
            path = dataset / f'{country}-{index}.png'
            Image.new('RGB', (8, 8), (country, 40 + index, 80)).save(path)
            real.append(dict(image_id=f'real-{country}-{index}', relative_path=path.name,
                class_id=str(country), class_name=f'Country{country}', split='train',
                is_synthetic='false', sha256=sha256_file(path),
                decoded_pixel_sha256=decoded_pixel_sha256(path)))
        original = 2 if country in (0, 123) else 1
        groups.append(dict(class_id=str(country), class_name=f'Country{country}',
            n_train=str(count), n_original=str(original), group='extreme-tail',
            singleton=str(original == 1).lower()))
    validation = [{**row, 'image_id': 'val-' + row['image_id'], 'split': 'val'} for row in real[:2]]
    test = [{**row, 'image_id': 'test-' + row['image_id'], 'split': 'test'} for row in real[:2]]
    data = lock('splits', 'common-data:fixture', {'train.csv': a3_ti.table(real),
        'val.csv': a3_ti.table(validation), 'test.csv': a3_ti.table(test),
        'class_groups.csv': a3_ti.table(groups),
        'configuration.json': a3_ti.encoded(verified_configuration())}, ready)
    policy = dict(configuration=a3_ti.configuration(), source_hashes=a3_ti.sources(),
        software_runtime=deployment.capture_runtime(include_device=False),
        countries=[0, 1, 123], targets=[0, 123],
        names={str(c): f'Country{c}' for c in range(124)},
        confusers={str(c): (c + 1) % 124 for c in range(124)},
        train_manifest_sha256=sha256_file(root / 'splits/train.csv'), dependencies={**data, **ready})
    protocol = lock(a3_ti.PREFIX + '/protocol', 'geo-ti-protocol:v1',
                    {'protocol.json': a3_ti.encoded(policy)}, policy['dependencies'])
    bundle = lock(a3_ti.PREFIX + '/bundle', 'geo-ti-bundle:v1', {'bundle.json': a3_ti.encoded(
        dict(countries=policy['countries'], source_hashes=a3_ti.sources(),
             protocol_sha256=next(iter(protocol.values()))))}, protocol)
    additions = []
    for country, count in ((0, 4), (123, 8)):
        for index in range(count):
            path = root / f'generated/{country}-{index}.png'; path.parent.mkdir(exist_ok=True)
            Image.new('RGB', (8, 8), (country, index + 50, 90)).save(path)
            additions.append(dict(image_id=f'synthetic-{country}-{index}', class_id=str(country),
                class_name=f'Country{country}', sample_type='final_synthetic',
                relative_path=path.relative_to(root).as_posix(), sha256=sha256_file(path),
                decoded_pixel_sha256=decoded_pixel_sha256(path)))
    manifest = a3_ti.table([{**row, 'sample_type': 'real'} for row in real] + additions)
    canonical = lock('pools/E3-A3-TI', 'pool:E3-A3-TI', {'manifest.csv': manifest,
        'pool.json': a3_ti.encoded(dict(manifest_sha256=hashlib.sha256(manifest).hexdigest(),
            real_count=125, traditional_count=0, synthetic_count=12, reference_count=0))},
        {**data, **bundle, **protocol}, 'pool_lock.json')
    lock('pools/E3-A4-TI', 'pool-alias:E3-A4-TI', {'pool.json': a3_ti.encoded(dict(
        canonical_pool='pools/E3-A3-TI/pool_lock.json', manifest_sha256=hashlib.sha256(manifest).hexdigest(),
        new_images=0, mixup='unchanged_confirmed_policy'))}, canonical, 'pool_lock.json')
    weights = lock('models/efficientnet', 'classifier-weights', {'weights.pt': b'fixture'})
    runtime = lock('runtime', 'shared-runtime', {'runtime.json': a3_ti.encoded(dict(
        weights='models/efficientnet/weights.pt',
        weights_sha256=sha256_file(root / 'models/efficientnet/weights.pt'),
        configuration=verified_configuration()))}, weights)

    def model():
        return torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                                   torch.nn.Linear(3, 124))

    buffer = io.BytesIO(); torch.save(model().state_dict(), buffer)
    for seed in (42, 123, 2026):
        lock(f'initializations/seed_{seed}', f'initialization:{seed}',
             {'initial_state.pt': buffer.getvalue()}, runtime)
    monkeypatch.setattr(training, '_require_classifier_runtime', lambda seed: None)
    monkeypatch.setattr(deployment, 'validate_runtime_environment', lambda *args, **kwargs: None)
    monkeypatch.setattr(classifier, 'build_classifier', lambda *args, **kwargs: model())
    import numpy as np
    monkeypatch.setattr(training_data, 'classifier_geometry', lambda image: torch.from_numpy(
        np.array(image).copy()).permute(2, 0, 1).float() / 255)

    def loaders(train, val, *, seed):
        generator = torch.Generator().manual_seed(seed)
        return (DataLoader(train, batch_size=128, shuffle=True, generator=generator),
                DataLoader(val, batch_size=128), generator)

    monkeypatch.setattr(training_data, 'make_loaders', loaders)
    monkeypatch.setattr(training, 'train_epochs', training._train_epochs)
    return root


@pytest.mark.parametrize('condition', ['E3-A3-TI', 'E3-A4-TI'])
def test_prepare_freezes_separate_descriptors_and_canonical_pool(inputs, condition):
    from experiments import ti_classifier as m
    from geobench.artifacts import verify_lock
    path = m.prepare_run(inputs, condition, 42, owner_token='fixture')
    assert path == inputs / f'descriptors/{condition}/seed_42/lock.json'
    locked = verify_lock(path, boundary=inputs)
    descriptor = json.loads(path.with_name('descriptor.json').read_text())
    assert descriptor['condition'] == condition and descriptor['seed'] == 42
    assert descriptor['run_id'] == f'{condition}/42'
    assert descriptor['pool'] == 'pools/E3-A3-TI/pool_lock.json'
    assert descriptor['mixup'] == (condition == 'E3-A4-TI')
    assert 'augmentation/E3/TI/bundle/lock.json' in locked['dependencies']
    assert 'initializations/seed_42/lock.json' in locked['dependencies']
    assert not (inputs / 'runs/E3-A3').exists()
    assert m.prepare_run(inputs, condition, 42, owner_token='fixture') == path


@pytest.mark.parametrize('condition,seed', [('E3-A3', 42), ('E3-A4', 42),
                                         ('E3-A3-TI', 2027), ('E3-A3-TI', True)])
def test_prepare_rejects_foreign_conditions_or_seeds(inputs, condition, seed):
    from experiments import ti_classifier as m
    with pytest.raises(ValueError):
        m.prepare_run(inputs, condition, seed, owner_token='fixture')


def test_a4_rejects_alias_that_claims_new_images(inputs):
    from experiments import ti_classifier as m
    from geobench.artifacts import sha256_file
    path = inputs / 'pools/E3-A4-TI/pool.json'
    value = json.loads(path.read_text()); value['new_images'] = 1
    path.write_text(json.dumps(value))
    locked = path.with_name('pool_lock.json')
    record = json.loads(locked.read_text()); record['files']['pool.json'] = sha256_file(path)
    locked.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        m.prepare_run(inputs, 'E3-A4-TI', 42, owner_token='fixture')


def test_training_interrupts_resumes_publishes_and_never_evaluates_test(inputs, monkeypatch):
    from experiments import ti_classifier as m
    from geobench import training
    from geobench.artifacts import verify_lock
    attempts = []

    def epochs(*args, **kwargs):
        assert args[1].dataset.mixup is False
        assert kwargs['mixup_seed'] is None
        if not attempts:
            attempts.append(1)
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        return training._train_epochs(*args, **kwargs)

    monkeypatch.setattr(training, 'train_epochs', epochs)
    with pytest.raises(InterruptedError):
        m.train(inputs, 'E3-A3-TI', 42, owner_token='fixture', device='cpu')
    target = inputs / 'runs/E3-A3-TI/seed_42'
    assert torch.load(target / '.staging/last_checkpoint.pt', weights_only=True)['completed_epoch'] == 1
    path = m.train(inputs, 'E3-A3-TI', 42, owner_token='fixture', device='cpu')
    verify_lock(path, boundary=inputs)
    assert len(json.loads((target / 'history.json').read_text())) == 20
    metadata = json.loads((target / 'run_metadata.json').read_text())
    assert {'failure', 'resume', 'completed'} <= {row['event'] for row in metadata['execution_history']}
    assert metadata['counts'] == dict(real=125, traditional=0, final_synthetic=12, reference=0)
    assert json.loads((target / 'training_metrics.json').read_text())['test'] is None
    assert not (target / 'evaluation_lock.json').exists()
    assert not (inputs / 'runs/E3-A3').exists()
    assert m.train(inputs, 'E3-A3-TI', 42, owner_token='fixture', device='cpu') == path


def test_a4_uses_shared_pre_normalized_mixup_and_a3_manifest(inputs, monkeypatch):
    from experiments import ti_classifier as m
    from geobench import training

    def epochs(*args, **kwargs):
        data = args[1].dataset
        assert data.mixup is True and kwargs['mixup_seed'] == 42
        assert data[0]['images'].min() >= 0 and data[0]['images'].max() <= 1
        return training._train_epochs(*args, **kwargs)

    monkeypatch.setattr(training, 'train_epochs', epochs)
    path = m.train(inputs, 'E3-A4-TI', 42, owner_token='fixture', device='cpu')
    history = json.loads(path.with_name('mixup_history.json').read_text())
    assert len(history) == 20
    assert all(len(epoch['selected_batches']) == 1 for epoch in history)
    assert any(batch['mixed_count'] for epoch in history for batch in epoch['batches'])
    descriptor = json.loads(path.with_name('run_descriptor.json').read_text())
    assert descriptor['pool'] == 'pools/E3-A3-TI/pool_lock.json'


def test_training_recovers_publication_with_identical_metadata(inputs, monkeypatch):
    from experiments import ti_classifier as m
    publish = m.publish_lock

    def fail(*args, **kwargs):
        raise InterruptedError('publication interruption')

    monkeypatch.setattr(m, 'publish_lock', fail)
    with pytest.raises(InterruptedError):
        m.train(inputs, 'E3-A3-TI', 42, owner_token='fixture', device='cpu')
    stage = inputs / 'runs/E3-A3-TI/seed_42/.staging'
    metadata = (stage / 'run_metadata.json').read_bytes()
    monkeypatch.setattr(m, 'publish_lock', publish)
    path = m.train(inputs, 'E3-A3-TI', 42, owner_token='fixture', device='cpu')
    assert path.with_name('run_metadata.json').read_bytes() == metadata


def test_evaluation_replays_validation_before_test_and_preserves_training_lock(inputs, monkeypatch):
    from experiments import ti_classifier as m
    from geobench import evaluation
    path = m.train(inputs, 'E3-A3-TI', 42, owner_token='fixture', device='cpu')
    training_lock = path.read_bytes()
    calls = []

    def predict(model, loader):
        calls.append([row[4] for row in loader.dataset.rows])
        with torch.inference_mode():
            return torch.cat([model(images) for images, labels in loader])

    monkeypatch.setattr(evaluation, '_predict', predict)
    result = m.evaluate(inputs, 'E3-A3-TI', 42, owner_token='fixture')
    assert all(image.startswith('val-') for image in calls[0])
    assert all(image.startswith('test-') for image in calls[1])
    assert path.read_bytes() == training_lock
    assert result.name == 'evaluation_lock.json'
    metrics = json.loads(result.with_name('metrics.json').read_text())
    assert metrics['test'] is not None
    assert m.evaluate(inputs, 'E3-A3-TI', 42, owner_token='fixture') == result
    assert len(calls) == 2


@pytest.mark.parametrize('mutation', ['best_schema', 'last_epoch'])
def test_evaluation_rejects_incomplete_checkpoint_state_before_predictions(inputs, monkeypatch, mutation):
    from experiments import ti_classifier as m
    from geobench import evaluation
    from geobench.artifacts import sha256_file
    lock = m.train(inputs, 'E3-A3-TI', 42, owner_token='fixture', device='cpu')
    target = lock.parent
    filename = 'best_checkpoint.pt' if mutation == 'best_schema' else 'last_checkpoint.pt'
    path = target / filename
    state = torch.load(path, weights_only=True)
    if mutation == 'best_schema':
        state['schema_version'] = 2
    else:
        state['completed_epoch'] = 19
        state['global_step'] = 19 * state['steps_per_epoch']
    torch.save(state, path)
    record = json.loads(lock.read_text())
    record['files'][filename] = sha256_file(path)
    if mutation == 'best_schema':
        metadata = target / 'validation_at_best.json'
        value = json.loads(metadata.read_text()); value['checkpoint_sha256'] = sha256_file(path)
        metadata.write_text(json.dumps(value))
        record['files'][metadata.name] = sha256_file(metadata)
    lock.write_text(json.dumps(record))

    def forbidden(*args, **kwargs):
        pytest.fail('incompatible training checkpoint reached image prediction')

    monkeypatch.setattr(evaluation, '_predict', forbidden)
    with pytest.raises(ValueError, match='checkpoint'):
        m.evaluate(inputs, 'E3-A3-TI', 42, owner_token='fixture')
    assert not (target / 'evaluation_lock.json').exists()


@pytest.mark.parametrize('phase', ['train', 'evaluate'])
def test_metadata_prefix_interruption_retries_complete_identical_json(inputs, monkeypatch, phase):
    from experiments import ti_classifier as m
    from geobench import evaluation

    def predict(model, loader):
        with torch.inference_mode():
            return torch.cat([model(images) for images, labels in loader])

    monkeypatch.setattr(evaluation, '_predict', predict)
    if phase == 'evaluate':
        m.train(inputs, 'E3-A3-TI', 42, owner_token='fixture', device='cpu')
    metadata_name = 'run_metadata.json' if phase == 'train' else 'evaluation_metadata.json'
    lock_name = 'checkpoint_lock.json' if phase == 'train' else 'evaluation_lock.json'
    complete = m.complete_temporary
    expected = []

    def interrupt(path, content):
        if path.name == metadata_name and not expected:
            expected.append(content)
            complete(path, content[:len(content) // 3])
            raise InterruptedError('metadata matching prefix interrupted')
        return complete(path, content)

    monkeypatch.setattr(m, 'complete_temporary', interrupt)

    def run():
        if phase == 'train':
            return m.train(inputs, 'E3-A3-TI', 42, owner_token='fixture', device='cpu')
        return m.evaluate(inputs, 'E3-A3-TI', 42, owner_token='fixture')

    with pytest.raises(InterruptedError):
        run()
    target = inputs / 'runs/E3-A3-TI/seed_42'
    assert not (target / lock_name).exists()
    assert (target / '.staging' / metadata_name).read_bytes() == expected[0][:len(expected[0]) // 3]
    monkeypatch.setattr(m, 'complete_temporary', complete)
    result = run()
    content = result.with_name(metadata_name).read_bytes()
    assert json.loads(content)['status'].endswith('_completed')
    assert content == expected[0]
