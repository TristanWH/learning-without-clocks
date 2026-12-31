"""Run the controlled four-arm, 44-epoch SHD Config A fit."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from .data import FitData, digest, require_hash
from .model import FOUR_ARMS, QUERIES, counts, initialize_rms, model_for, scan_input
from .optimization import training_batch


SEEDS = (23, 1, 2)
EPOCHS = 44
BATCH = 16
LR = .001
WEIGHT_DECAY = .0001
ARCHIVE_PROTOCOL_SHA256 = '642920c5bb1578dd67cba14d1cb09961d59237ba281ed10af1ff4f4b7900746a'
ADD_E16_SHA256 = {
    23: '08883f1af2beafd792d7b1bc5ad64275acd03587bb82a9e644bcb4f75963285c',
    1: '4237c95eab2f8b73eff5cba27670cad83cc07255d5597c978760980586eb1edf',
    2: 'd99effa41aff03131a804cb883d34249799480b90985f74e8ed97d5d4f427e68',
}


@contextmanager
def run_lock(folder):
    with (folder / '.run.lock').open('ab+') as stream:
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def write_json(path, value):
    staging = path.with_suffix('.json.part')
    staging.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    staging.replace(path)


def save_model(path, value):
    staging = path.with_suffix('.pt.part')
    torch.save(value, staging)
    staging.replace(path)


def read_json(path):
    return json.loads(path.read_bytes())


def restore_rng(checkpoint, generator, device):
    generator.bit_generator.state = checkpoint['rng']
    torch.set_rng_state(checkpoint['torch_rng'])
    if device == 'cuda':
        torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])


def restore_archived_add(path, seed, model, optimizer, generator):
    require_hash(path, ADD_E16_SHA256[seed])
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint['epoch'] != 16 or checkpoint['protocol_sha'] != ARCHIVE_PROTOCOL_SHA256:
        raise ValueError('The archived ADD checkpoint has a different training registration')
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    restore_rng({**checkpoint, 'rng': checkpoint['sampler_rng']}, generator, 'cuda')
    np.random.set_state(checkpoint['numpy_rng'])
    random.setstate(checkpoint['python_rng'])
    per_epoch = (8156 + BATCH - 1) // BATCH
    history = [
        dict(epoch=r['epoch'], lr=r['lr'], loss=r['loss'], correct=round(r['train_accuracy'] * 8156),
             steps=r['epoch'] * per_epoch, seconds=r['seconds'])
        for r in checkpoint['history']
    ]
    return history, 16 * per_epoch


def preflight(args, data, model, optimizer):
    initialize_rms(model, data)
    ids = data.fit[:2]
    loss, correct, gradient = training_batch(model, optimizer, data, ids, [12, 19])
    with torch.inference_mode():
        model.eval()
        z = model([scan_input(data.recording(data.held[0]), model.scales)])
    if not gradient > 0 or z.shape != (1, 10, 20) or not torch.isfinite(z).all():
        raise RuntimeError('The training-side preflight did not pass')
    print(json.dumps(dict(arm=args.arm, seed=args.seed, steps=1, loss=loss / len(ids), correct=correct,
                          gradient=gradient, parameters=counts(model), test_accessed=False)))


def fit(args, data, model, optimizer, generator):
    ids = np.arange(len(data.labels), dtype='i8')
    data.fit = ids
    out = args.out / f'{args.arm}_s{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    with run_lock(out):
        lock = out / 'FIT_LOCK.json'
        result = out / 'RESULT.json'
        trigger = out / 'RESUME.pt'
        final = out / 'FINAL.pt'
        source = Path(__file__).parent
        spec = dict(arm=args.arm, seed=args.seed, device=args.device, epochs=EPOCHS, batch=BATCH, microbatch=1,
                    fit_count=len(ids), input_sha256=data.hashes,
                    lr=LR, weight_decay=WEIGHT_DECAY, clip=1.0, label_smoothing=.05,
                    queries_us=QUERIES.tolist(), parameters=counts(model), selection='fixed final epoch',
                    source_sha256={p.name: digest(p) for p in sorted(source.glob('*.py'))},
                    archived_add_sha256=ADD_E16_SHA256[args.seed] if args.archived_add else None,
                    test_accessed=False)
        if args.archived_add:
            require_hash(args.archived_add, ADD_E16_SHA256[args.seed])
        if lock.exists():
            if read_json(lock) != spec:
                raise ValueError('Run configuration differs from the existing fit lock')
        else:
            write_json(lock, spec)
        lock_hash = digest(lock)
        if result.exists():
            saved = read_json(result)
            if saved['fit_lock_sha256'] != lock_hash or saved['checkpoint_sha256'] != digest(final):
                raise ValueError('Existing final checkpoint does not match its result')
            print(json.dumps(saved))
            return
        history, steps = [], 0
        if trigger.exists():
            state = torch.load(trigger, map_location='cpu', weights_only=False)
            if state['lock'] != lock_hash:
                raise ValueError('Resume checkpoint belongs to a different fit')
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optim'])
            restore_rng(state, generator, args.device)
            history, steps = state['history'], state['steps']
            del state
        elif args.archived_add:
            history, steps = restore_archived_add(args.archived_add, args.seed, model, optimizer, generator)
        else:
            write_json(out / 'RMS.json', initialize_rms(model, data))
        for epoch in range(len(history) + 1, EPOCHS + 1):
            started = time.monotonic()
            model.train()
            order = ids[torch.randperm(len(ids)).numpy()]
            loss = correct = 0
            for first in range(0, len(order), BATCH):
                batch = order[first:first + BATCH]
                value, hits, _ = training_batch(model, optimizer, data, batch,
                                                generator.integers(0, 2**63 - 1, len(batch)))
                loss += value
                correct += hits
                steps += 1
            row = dict(epoch=epoch, steps=steps, lr=LR, loss=loss / len(ids), correct=correct,
                       seconds=time.monotonic() - started)
            history.append(row)
            save_model(trigger, dict(model=model.state_dict(), optim=optimizer.state_dict(),
                                     history=history, steps=steps, rng=generator.bit_generator.state,
                                     torch_rng=torch.get_rng_state(), lock=lock_hash,
                                     cuda_rng=torch.cuda.get_rng_state_all() if args.device == 'cuda' else []))
            write_json(out / 'CURVE.json', history)
            print(json.dumps(row), flush=True)
        save_model(final, dict(model=model.state_dict()))
        proof = dict(**spec, steps=steps, fit_lock_sha256=lock_hash, checkpoint_sha256=digest(final))
        write_json(result, proof)
        print(json.dumps(proof))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('train', 'preflight'))
    parser.add_argument('--train-source', required=True, type=Path, help='Verified SHD training HDF5 or prepared training directory')
    parser.add_argument('--arm', required=True, choices=FOUR_ARMS)
    parser.add_argument('--seed', type=int, choices=SEEDS, default=23)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--out', type=Path, default=Path('runs/shd_config_a'))
    parser.add_argument('--archived-add', type=Path, help='Optional, hash-verified epoch-16 ADD checkpoint for this seed')
    args = parser.parse_args()
    if args.archived_add and (args.arm, args.mode, args.device) != ('ADD', 'train', 'cuda'):
        parser.error('--archived-add requires ADD training on CUDA')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    generator = np.random.default_rng(args.seed)
    with FitData(args.train_source) as data:
        model = model_for(args.arm, args.seed).to(args.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        if args.mode == 'preflight':
            preflight(args, data, model, optimizer)
        else:
            fit(args, data, model, optimizer, generator)


if __name__ == '__main__':
    main()
