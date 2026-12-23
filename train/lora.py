"""Trains the LoRA add-on for Whisper large-v3 on a 6 GB card. Stops after --minutes and goes on from there next time.

python -m train.lora <run name> --set data/sets/train.jsonl --epochs 2 --minutes 80
Everything needed to go on is saved in runs/<name>: add-on, optimiser, step and random state.
"""
import argparse, json, math, os, random, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE='1', USE_HUB_KERNELS='0')  # every file is on disk; transformers otherwise looks for optional extras online and can hang

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from pipeline.store import RATE, ROOT, audio, load
from train.augment import augment, hide
from train.model import add_lora, lora_state

WINDOW = 30 * RATE


class Mel:
    """Whisper's sound picture, computed on the graphics card."""
    def __init__(self, folder, device):
        from transformers import WhisperFeatureExtractor
        e = WhisperFeatureExtractor.from_pretrained(folder)
        self.filters = torch.tensor(np.asarray(e.mel_filters).T, dtype=torch.float32, device=device)
        self.window, self.device = torch.hann_window(400, device=device), device

    def __call__(self, waves):
        x = torch.from_numpy(np.stack([np.pad(w[:WINDOW], (0, WINDOW - len(w[:WINDOW]))) for w in waves])).to(self.device)
        power = torch.stft(x, 400, 160, window=self.window, return_complex=True)[..., :-1].abs() ** 2
        m = torch.clamp(self.filters @ power, min=1e-10).log10()
        return (torch.maximum(m, m.amax((1, 2), keepdim=True) - 8) + 4) / 4


def joined(row):
    """Sound and text of one training window: one clip, or several with a short silence between."""
    parts = row.get('pieces') or [row]
    sound = []
    for i, p in enumerate(parts):
        if i:
            sound.append(np.zeros(int(p.get('gap', .3) * RATE), 'float32'))
        sound.append(audio(p))
    return np.concatenate(sound), ' '.join(p['text'] for p in parts)


class Labels:
    def __init__(self, folder):
        from transformers import WhisperTokenizer
        self.tok = WhisperTokenizer.from_pretrained(folder, language='sq', task='transcribe', predict_timestamps=False)

    def __call__(self, texts):
        ids = [self.tok(' ' + t.strip()).input_ids[:448] for t in texts]  # start, sq, transcribe, notimestamps, text, end
        longest = max(map(len, ids))
        inputs = torch.tensor([i + [self.tok.pad_token_id] * (longest - len(i)) for i in ids])
        targets = torch.tensor([[-100] * 3 + i[4:] + [-100] * (longest - len(i)) for i in ids])
        return inputs[:, :-1], targets


def main():
    p = argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--set', default='data/sets/train.jsonl')
    p.add_argument('--base', default='models/whisper-large-v3')
    p.add_argument('--epochs', type=float, default=2)
    p.add_argument('--minutes', type=float, default=80)
    p.add_argument('--rank', type=int, default=16)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--accumulate', type=int, default=4)
    p.add_argument('--steps', type=int, help='stop early, for speed tests')
    a = p.parse_args()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    out = ROOT / 'runs' / a.name
    out.mkdir(parents=True, exist_ok=True)
    began = time.time()

    from transformers import WhisperForConditionalGeneration
    model = WhisperForConditionalGeneration.from_pretrained(a.base, dtype=torch.bfloat16, attn_implementation='sdpa', use_kernels=False)
    model = add_lora(model.cuda(), a.rank, a.rank)
    model.gradient_checkpointing_enable({'use_reentrant': False})
    model.config.use_cache = False
    model.train()
    chosen = [q for q in model.parameters() if q.requires_grad]
    print(f'{sum(q.numel() for q in chosen) / 1e6:.1f} million of {sum(q.numel() for q in model.parameters()) / 1e6:.0f} million numbers are trained', flush=True)

    rows = load(a.set)
    per_epoch = len(rows) // (a.batch * a.accumulate)
    total = int(per_epoch * a.epochs)
    opt = torch.optim.AdamW(chosen, lr=a.lr, weight_decay=.01, betas=(.9, .98))
    warm = min(100, total // 10 + 1)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, .02 + .98 * .5 * (1 + math.cos(math.pi * min(1, s / max(1, total))))))
    step = 0
    if (out / 'state.pt').exists():
        saved = torch.load(out / 'state.pt', weights_only=False)
        model.load_state_dict(load_file(out / 'last.safetensors'), strict=False)
        opt.load_state_dict(saved['opt'])
        plan.load_state_dict(saved['plan'])
        step = saved['step']
        assert saved['total'] == total, 'the training set or length changed since this run began'
        print(f'going on from step {step}', flush=True)

    mel, labels = Mel(a.base, 'cuda'), Labels(a.base)
    noises, music = (load(n) if (ROOT / f'data/clips/{n}.jsonl').exists() else [] for n in ('noise', 'music'))

    def order(epoch):
        idx = list(range(len(rows)))
        random.Random(epoch).shuffle(idx)
        return idx

    def batch(k):
        """The k-th small batch of the whole run. Depends only on k, so a resumed run sees the same data."""
        epoch, at = divmod(k * a.batch, per_epoch * a.batch * a.accumulate)
        rnd = np.random.default_rng([7, k])
        idx = orders.setdefault(epoch, order(epoch))[at:at + a.batch]
        waves, texts = zip(*(joined(rows[i]) for i in idx))
        voice = [(r.get('pieces') or [r])[0] for r in (rows[rnd.integers(len(rows))] for _ in range(2))]
        return [augment(w, rnd, noises, music, voice) for w in waves], texts, rnd

    def forward(waves, texts, rnd=None):
        m = mel(waves)
        if rnd is not None:
            for x in m:
                hide(x, rnd)
        inputs, targets = labels(texts)
        inputs, targets = inputs.cuda(), targets.cuda()
        logits = model(input_features=m.to(torch.bfloat16), decoder_input_ids=inputs).logits
        return torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), targets, ignore_index=-100)

    devs = {f.stem[4:]: load(f)[:48] for f in sorted((ROOT / 'data/sets').glob('dev-*.jsonl')) if 'video' not in f.stem}

    @torch.no_grad()
    def check():
        model.eval()
        got = {}
        for name, part in devs.items():
            losses = []
            for k in range(0, len(part), a.batch):
                waves, texts = zip(*(joined(r) for r in part[k:k + a.batch]))
                losses.append(forward(waves, texts).item())
            got[name] = round(float(np.mean(losses)), 4)
        model.train()
        return got

    def keep():
        save_file(lora_state(model), out / 'last.tmp')
        (out / 'last.tmp').replace(out / 'last.safetensors')
        torch.save({'opt': opt.state_dict(), 'plan': plan.state_dict(), 'step': step, 'total': total}, out / 'state.tmp')
        (out / 'state.tmp').replace(out / 'state.pt')

    def note(**row):
        with open(out / 'log.jsonl', 'a') as f:
            f.write(json.dumps({'step': step, 'of': total, **row}) + '\n')
        print(step, total, row, flush=True)

    orders, losses = {}, []
    if step == 0 and not a.steps:
        note(dev=check())
    started, first = time.time(), step
    with ThreadPoolExecutor(6) as pool:
        waiting = {}
        while step < total and not (a.steps and step - first >= a.steps):
            for j in range(a.accumulate):
                k = step * a.accumulate + j
                for ahead in range(k, min(k + 10, total * a.accumulate)):
                    if ahead not in waiting:
                        waiting[ahead] = pool.submit(batch, ahead)
                loss = forward(*waiting.pop(k).result())
                (loss / a.accumulate).backward()
                losses.append(loss.item())
            torch.nn.utils.clip_grad_norm_(chosen, 1.)
            opt.step()
            plan.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0:
                note(loss=round(float(np.mean(losses[-10 * a.accumulate:])), 4), s=round((time.time() - started) / (step - first), 2),
                     gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
            if step % 100 == 0:
                note(dev=check())
                keep()
            if (time.time() - began) / 60 > a.minutes:
                break
    if a.steps:
        return
    keep()
    note(dev=check(), done=step >= total)
    if step % 1 == 0:
        save_file({k: v.to(torch.float16) for k, v in lora_state(model).items()}, out / f'step-{step}.safetensors')


if __name__ == '__main__':
    main()
