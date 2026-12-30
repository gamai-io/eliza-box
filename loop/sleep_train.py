#!/usr/bin/env python3
"""Sleep/consolidation pilot on loop_clean_run (bs-65k, looped-inject-gain, 8.65M).
Arms:
  naive      - CE on new domain (code) only
  replay     - 50% new CE + 50% old (bosnian/wiki) CE
  sleep_kl   - 50% new CE + 50% KL(student||frozen teacher) on old replay
  sleep_prio - 50% new CE + 50% KL on top-25% hardest old windows (prioritized replay)
Base checkpoint = ./loop_clean_run/ckpt.pt (pre-sleep). Teacher = frozen copy of base.
"""
import copy, json, os, sys, time, math, argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.environ.get('SCHLEIFE_PATH', './Schleife'))
from schleife.model import Config, Model
from schleife.train import make_optimizer, upcast

CTX = 256

class Pool:
    def __init__(self, path, ctx=CTX):
        self.data = np.memmap(path, dtype=np.uint16, mode='r')
        self.ctx = ctx
        self.n = (len(self.data) - 1) // ctx
    def get(self, idxs):
        rows = [self.data[int(i)*self.ctx : int(i)*self.ctx + self.ctx + 1] for i in idxs]
        x = torch.from_numpy(np.stack(rows).astype(np.int64))
        return x[:, :-1], x[:, 1:]

def lr_at(step, steps, lr, min_lr, warmup):
    if step < warmup: return lr * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - warmup)
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * t))

@torch.no_grad()
def eval_loss(model, pool, idxs, micro=8):
    model.eval(); total = 0.0; n = 0
    for i in range(0, len(idxs), micro):
        x, y = pool.get(idxs[i:i+micro])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(x.cuda())
        total += F.cross_entropy(upcast(logits).flatten(0, 1), y.cuda().flatten(), reduction='sum').item()
        n += y.numel()
    model.train()
    return total / n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=['naive','replay','sleep_kl','sleep_prio'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--base', default=os.environ.get('BASE_RUN', './runs/loop_clean_run'))
    ap.add_argument('--data', default=os.environ.get('SLEEP_DATA', './data/sleep_data'))
    ap.add_argument('--steps', type=int, default=512)
    ap.add_argument('--lr', type=float, default=6e-4)
    ap.add_argument('--min-lr', type=float, default=6e-5)
    ap.add_argument('--warmup', type=int, default=32)
    ap.add_argument('--micro', type=int, default=4)
    ap.add_argument('--accum', type=int, default=4)
    ap.add_argument('--seed', type=int, default=17)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda')
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    run = json.load(open(os.path.join(args.base, 'run.json')))
    cfg = Config(**run['config'])
    state = torch.load(os.path.join(args.base, 'ckpt.pt'), map_location='cpu')
    base = Model(cfg).to(device)
    base.load_state_dict(state['model'])
    base.eval()
    for p in base.parameters(): p.requires_grad_(False)
    student = Model(cfg).to(device)
    student.load_state_dict(state['model'])
    student.train()
    opt = make_optimizer(student, args.lr, 0.1, False)

    old_tr = Pool(os.path.join(args.data, 'old_train.bin'))
    new_tr = Pool(os.path.join(args.data, 'new_train.bin'))
    old_dv = Pool(os.path.join(args.data, 'old_dev.bin'))
    new_dv = Pool(os.path.join(args.data, 'new_dev.bin'))

    eval_old = list(range(min(300, old_dv.n)))
    eval_new = list(range(min(300, new_dv.n)))
    m0 = {'old_loss': eval_loss(student, old_dv, eval_old), 'new_loss': eval_loss(student, new_dv, eval_new)}
    print('BEFORE', args.arm, m0, flush=True)

    # precompute hardest old windows for prioritized replay (top 25% loss among 2000 windows)
    prio_idx = None
    if args.arm == 'sleep_prio':
        cand = rng.choice(old_tr.n, size=min(2000, old_tr.n), replace=False)
        losses = []
        with torch.no_grad():
            for i in range(0, len(cand), 16):
                batch_idx = cand[i:i+16]
                x, y = old_tr.get(batch_idx)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = base(x.to(device))
                ce = F.cross_entropy(upcast(logits).flatten(0, 1), y.to(device).flatten(), reduction='none')
                ce = ce.view(len(batch_idx), -1).mean(dim=1).cpu().numpy()
                losses.append(ce)
        losses = np.concatenate(losses)
        k = max(100, len(cand)//4)
        prio_idx = cand[np.argsort(losses)[-k:]]
        print('prio pool', len(prio_idx), 'loss range', float(losses.min()), float(losses.max()), flush=True)

    seqs = args.micro * args.accum
    log = open(os.path.join(args.out, 'log.jsonl'), 'w')
    t0 = time.time()
    for step in range(args.steps):
        lr = lr_at(step, args.steps, args.lr, args.min_lr, args.warmup)
        for g in opt.param_groups: g['lr'] = lr
        opt.zero_grad(set_to_none=True)
        # new-domain batch
        if args.arm == 'naive':
            n_new, n_old = args.accum, 0
        else:
            n_new, n_old = args.accum // 2, args.accum - args.accum // 2
        loss_total = 0.0; ce_new = 0.0; ce_old = 0.0; kl_old = 0.0
        for m in range(n_new):
            idxs = rng.integers(0, new_tr.n, size=args.micro)
            x, y = new_tr.get(idxs)
            x, y = x.to(device), y.to(device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = student(x)
                loss = F.cross_entropy(upcast(logits).flatten(0, 1), y.flatten()) / args.accum
            loss.backward(); loss_total += loss.detach().item(); ce_new += loss.detach().item()
        for m in range(n_old):
            if args.arm == 'sleep_prio':
                idxs = rng.choice(prio_idx, size=args.micro)
            else:
                idxs = rng.integers(0, old_tr.n, size=args.micro)
            x, y = old_tr.get(idxs)
            x, y = x.to(device), y.to(device)
            if args.arm == 'replay':
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = student(x)
                    loss = F.cross_entropy(upcast(logits).flatten(0, 1), y.flatten()) / args.accum
                loss.backward(); loss_total += loss.detach().item(); ce_old += loss.detach().item()
            else:
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    tlog = upcast(base(x)).float()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    slog = upcast(student(x)).float()
                T = 2.0
                kl = F.kl_div(F.log_softmax(slog / T, dim=-1), F.softmax(tlog / T, dim=-1),
                              reduction='batchmean', log_target=False) * (T * T)
                # normalize by tokens (batchmean divides by batch, convert to per-token-ish)
                kl = kl / (slog.shape[1])
                loss = kl / args.accum
                loss.backward(); loss_total += loss.detach().item(); kl_old += loss.detach().item()
        norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if (step + 1) % 128 == 0 or step == args.steps - 1:
            rec = {'step': step + 1, 'loss': loss_total, 'ce_new': ce_new, 'ce_old': ce_old, 'kl_old': kl_old,
                   'lr': lr, 'gnorm': float(norm), 'sec': round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + '\n'); log.flush()
            print('step', step + 1, {k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}, flush=True)

    m1 = {'old_loss': eval_loss(student, old_dv, eval_old), 'new_loss': eval_loss(student, new_dv, eval_new)}
    metrics = {'arm': args.arm, 'before': m0, 'after': m1,
               'old_delta': m1['old_loss'] - m0['old_loss'], 'new_delta': m1['new_loss'] - m0['new_loss'],
               'args': vars(args), 'params': student.n_params(), 'sec': round(time.time() - t0, 1)}
    json.dump(metrics, open(os.path.join(args.out, 'metrics.json'), 'w'), indent=1)
    torch.save({'model': student.state_dict(), 'step': args.steps, 'opt': opt.state_dict()}, os.path.join(args.out, 'ckpt.pt'))
    print('RESULT', json.dumps(metrics), flush=True)

if __name__ == '__main__':
    main()
