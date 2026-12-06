import importlib.util
from pathlib import Path

import pytest


def driver():
    path = Path(__file__).parents[1] / 'experiments/e1_only.py'
    spec = importlib.util.spec_from_file_location('e1_only', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows():
    groups = [dict(class_id=str(c), class_name=str(c), n_train=str(n), group=g)
              for c, n, g in ((0, 1, 'extreme-tail'), (1, 19, 'extreme-tail'),
                               (2, 20, 'medium'), (3, 100, 'head'))]
    real = [dict(image_id=f'{c}-{i}', class_id=str(c), class_name=str(c),
                 sha256='a'*64, decoded_pixel_sha256='b'*64, relative_path=f'{c}/{i}.jpg',
                 split='train', is_synthetic='false')
            for c, n in ((0, 1), (1, 19), (2, 20), (3, 100)) for i in range(n)]
    additions = [dict(image_id=f'e1-{i}', class_id='2', source_id='2-0',
                      source_sha256='a'*64, source_pixel_sha256='b'*64,
                      relative_path=f'augmentation/E1/{i}.png', sha256='c'*64,
                      decoded_pixel_sha256='d'*64, sample_type='traditional', method='E1')
                 for i in range(80)]
    return real, additions, groups


def test_e1_only_preserves_exact_tail_and_real_membership():
    real, additions, groups = rows()
    result = driver().pool_rows(real, additions, groups)
    assert len(result) == 220
    assert [r['image_id'] for r in result if r['sample_type'] == 'real'] == [r['image_id'] for r in real]
    assert {r['image_id'] for r in result if int(r['class_id']) < 2} == {
        r['image_id'] for r in real if int(r['class_id']) < 2}
    assert sum(r['class_id'] == '2' for r in result) == 100
    assert sum(r['class_id'] == '3' for r in result) == 100
    assert all(r['sample_type'] != 'final_synthetic' for r in result)


@pytest.mark.parametrize('mutation', ['tail', 'e2', 'source', 'shortage', 'duplicate'])
def test_e1_only_rejects_wrong_additions(mutation):
    real, additions, groups = rows()
    if mutation == 'tail': additions[0]['class_id'] = '1'
    elif mutation == 'e2': additions[0]['sample_type'] = 'final_synthetic'
    elif mutation == 'source': additions[0]['source_sha256'] = 'e'*64
    elif mutation == 'shortage': additions.pop()
    elif mutation == 'duplicate': additions[0]['image_id'] = real[0]['image_id']
    with pytest.raises(ValueError):
        driver().pool_rows(real, additions, groups)


def experiment_fixture(tmp_path, monkeypatch):
    import io
    import json
    import torch
    from PIL import Image
    from geobench.artifacts import publish_records, sha256_file
    from geobench.images import decoded_pixel_sha256
    from geobench import classifier, deployment, training, training_data
    from geobench.config import verified_configuration
    from torch.utils.data import DataLoader
    m = driver()
    root = tmp_path/'root'; root.mkdir()
    dataset = tmp_path/'dataset'; dataset.mkdir()
    real, additions, groups = rows()
    for index, row in enumerate(real+additions):
        path = (dataset if index < len(real) else root)/row['relative_path']
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (8, 8), (index % 256, index*7 % 256, index*19 % 256)).save(path)
        row.update(sha256=sha256_file(path), decoded_pixel_sha256=decoded_pixel_sha256(path))
    source = next(r for r in real if r['image_id'] == '2-0')
    for row in additions:
        row.update(source_sha256=source['sha256'], source_pixel_sha256=source['decoded_pixel_sha256'])
    def lock(relative, identity, files, deps=None, name='lock.json'):
        path = publish_records(root, relative, identity, files, deps or {}, owner_token='fixture', lock_name=name)
        return {path.relative_to(root).as_posix(): sha256_file(path)}
    ready = lock('deployment/data_readiness', 'data-readiness', {'V01.json':json.dumps({'dataset_root':str(dataset)}).encode()})
    data = lock('splits', 'common-data:fixture', {'train.csv':m.table(real),
        'val.csv':m.table([{**real[0], 'split':'val'}, {**real[20], 'split':'val'}]),
        'class_groups.csv':m.table(groups)}, ready)
    pool = lock(m.PREFIX+'/pool', 'auxiliary-pool:E1-only',
                {'manifest.csv':m.table(m.pool_rows(real, additions, groups))}, data, 'pool_lock.json')
    weights = lock('models/efficientnet', 'classifier-weights', {'weights.pt':b'fixture'})
    runtime = lock('runtime', 'shared-runtime', {'runtime.json':json.dumps({
        'weights':'models/efficientnet/weights.pt', 'weights_sha256':sha256_file(root/'models/efficientnet/weights.pt'),
        'configuration':verified_configuration()}).encode()}, weights)
    def model():
        return torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, 124))
    buffer = io.BytesIO(); torch.save(model().state_dict(), buffer)
    initial = {}
    for seed in m.SEEDS:
        initial.update(lock(f'initializations/seed_{seed}', f'initialization:{seed}',
                            {'initial_state.pt':buffer.getvalue()}, runtime))
    profile = dict(artifact_root=str(root), account='uit', partition='normal', qos='mig7-141',
                   gres='gpu:7g.141gb:1', cpu_count=16, memory='128G', walltime='3-00:00:00')
    policy = dict(condition='E1-only', seeds=list(m.SEEDS), epochs=20, mixup=False,
                  driver_sha256=sha256_file(m.__file__), profile=profile,
                  signal_grace_seconds=1000, configuration=verified_configuration())
    lock(m.PREFIX+'/protocol', 'auxiliary-protocol:E1-only',
         {'protocol.json':m.encoded(policy)}, {**pool, **runtime, **initial})
    monkeypatch.setattr(training, '_require_classifier_runtime', lambda seed: None)
    monkeypatch.setattr(deployment, 'validate_runtime_environment', lambda *a, **k: None)
    monkeypatch.setattr(deployment, 'capture_allocation', lambda: {k:v for k,v in profile.items() if k!='artifact_root'})
    monkeypatch.setattr(classifier, 'build_classifier', lambda *a, **k:model())
    import numpy as np
    monkeypatch.setattr(training_data, 'classifier_geometry', lambda image: torch.from_numpy(np.array(image).copy()).permute(2,0,1).float()/255)
    def loaders(train, val, *, seed):
        generator = torch.Generator().manual_seed(seed)
        return DataLoader(train, batch_size=128, shuffle=True, generator=generator), DataLoader(val, batch_size=128), generator
    monkeypatch.setattr(training_data, 'make_loaders', loaders)
    return m, root


def test_auxiliary_training_interrupts_resumes_and_publishes_separately(tmp_path, monkeypatch):
    import json
    import signal
    import torch
    from geobench import training
    from geobench.artifacts import verify_lock
    m, root = experiment_fixture(tmp_path, monkeypatch)
    attempts = []
    def epochs(*args, **kwargs):
        if not attempts:
            attempts.append(1)
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        return training._train_epochs(*args, **kwargs)
    monkeypatch.setattr(training, 'train_epochs', epochs)
    with pytest.raises(InterruptedError): m.train(root, 42, owner_token='fixture', device='cpu')
    target = root/(m.PREFIX+'/runs/seed_42')
    assert not (target/'checkpoint_lock.json').exists()
    assert torch.load(target/'.staging/last_checkpoint.pt', weights_only=True)['completed_epoch'] == 1
    path = m.train(root, 42, owner_token='fixture', device='cpu')
    locked = verify_lock(path, boundary=root)
    assert locked['identity'].startswith('auxiliary:E1-only:42:')
    assert not (root/'runs').exists()
    assert len(json.loads((target/'history.json').read_text())) == 20
    metadata = json.loads((target/'run_metadata.json').read_text())
    assert metadata['counts'] == {'real':140, 'traditional':80}
    assert {'failure','resume','completed'} <= {r['event'] for r in metadata['execution_history']}
    assert json.loads((target/'training_metrics.json').read_text())['test'] is None
    assert m.train(root, 42, owner_token='fixture', device='cpu') == path


def test_auxiliary_submission_records_ids_and_refuses_unknown_outcomes(tmp_path, monkeypatch):
    import types
    import json
    m, root = experiment_fixture(tmp_path, monkeypatch)
    calls = []
    def sbatch(argv, **kwargs):
        calls.append(argv)
        return types.SimpleNamespace(stdout=str(100+len(calls))+'\n')
    monkeypatch.setattr(m.subprocess, 'run', sbatch)
    assert m.submit(root, owner_token='fixture') == ['101','102','103']
    assert m.submit(root, owner_token='fixture') == ['101','102','103'] and len(calls) == 3
    assert all('--gres=gpu:7g.141gb:1' in argv and '--signal=B:USR1@1000' in argv for argv in calls)
    record = root/(m.PREFIX+'/jobs/seed_42/submission.json')
    assert json.loads(record.read_text())['seed'] == 42


def test_auxiliary_submission_does_not_repeat_ambiguous_sbatch(tmp_path, monkeypatch):
    m, root = experiment_fixture(tmp_path, monkeypatch)
    def unknown(*args, **kwargs): raise RuntimeError('unknown submission result')
    monkeypatch.setattr(m.subprocess, 'run', unknown)
    with pytest.raises(RuntimeError): m.submit(root, owner_token='fixture')
    def forbidden(*args, **kwargs): pytest.fail('must not submit again')
    monkeypatch.setattr(m.subprocess, 'run', forbidden)
    with pytest.raises(ValueError, match='unknown auxiliary'): m.submit(root, owner_token='fixture')


def test_auxiliary_programmatic_entry_rejects_forged_configuration(tmp_path, monkeypatch):
    import json
    from geobench.artifacts import sha256_file
    m, root = experiment_fixture(tmp_path, monkeypatch)
    folder = root/(m.PREFIX+'/protocol')
    policy = json.loads((folder/'protocol.json').read_text()); policy['configuration'] = {}
    (folder/'protocol.json').write_bytes(m.encoded(policy))
    lock = json.loads((folder/'lock.json').read_text())
    lock['files']['protocol.json'] = sha256_file(folder/'protocol.json')
    (folder/'lock.json').write_text(json.dumps(lock))
    with pytest.raises(ValueError): m.train(root, 42, owner_token='fixture', device='cpu')


def test_auxiliary_replacement_keeps_completed_seeds_and_prior_records(tmp_path, monkeypatch):
    import types
    from geobench import training
    m, root = experiment_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(training, 'train_epochs', training._train_epochs)
    m.train(root, 42, owner_token='fixture', device='cpu')
    calls = []
    def sbatch(argv, **kwargs):
        calls.append(argv); return types.SimpleNamespace(stdout=str(100+len(calls))+'\n')
    monkeypatch.setattr(m.subprocess, 'run', sbatch)
    m.submit(root, owner_token='fixture')
    original = root/(m.PREFIX+'/jobs/seed_123/lock.json')
    saved = original.read_bytes()
    monkeypatch.setattr(m.subprocess, 'check_output', lambda argv, **kwargs: 'FAILED|\n' if argv[0]=='sacct' else '')
    assert m.submit(root, owner_token='fixture', replace=True) == ['101','104','105']
    assert original.read_bytes() == saved
    assert m.submit(root, owner_token='fixture') == ['101','104','105']
    assert len(calls) == 5


@pytest.mark.parametrize('accounting,live', [('', ''), ('RUNNING|\n', ''), ('FAILED|\n', '101\n')])
def test_auxiliary_replacement_rejects_unknown_or_live_predecessor(tmp_path, monkeypatch, accounting, live):
    import types
    m, root = experiment_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(m.subprocess, 'run', lambda *a, **k:types.SimpleNamespace(stdout='101\n'))
    m.submit(root, owner_token='fixture')
    monkeypatch.setattr(m.subprocess, 'check_output', lambda argv, **kwargs: accounting if argv[0]=='sacct' else live)
    monkeypatch.setattr(m.subprocess, 'run', lambda *a, **k:pytest.fail('unsafe replacement'))
    with pytest.raises(ValueError): m.submit(root, owner_token='fixture', replace=True)
