#!/usr/bin/env python3
"""Extended Schleife trainer: random pass schedule (balanced multiset, never includes 1),
optional loss at every pass (deep supervision), same optimizer/checkpoint format as train.py.
Run with PYTHONPATH pointing at the Schleife repo.
"""
import argparse, json, sys, time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from schleife.model import PRESETS, Config, Model
from schleife.train import (Batches, lr_at, make_optimizer, upcast, pass_schedule,
                            pick_device, evaluate, sync)

def micro_loss(model, x, y, passes=None, loss_all=False):
    trace = [] if (loss_all and passes and passes > 1) else None
    logits = model(x, passes=passes, trace=trace)
    if trace is None or not trace:
        return F.cross_entropy(upcast(logits).flatten(0, 1), y.flatten())
    # include all intermediate pass outputs + final output
    total = 0.0
    for h in trace:
        lg = F.linear(model.norm(h), model.embed.weight)
        total = total + F.cross_entropy(upcast(lg).flatten(0, 1), y.flatten())
    return total / len(trace)

def train_step(model, opt, micro_batches, clip, autocast, passes=None, loss_all=False):
    opt.zero_grad(set_to_none=True)
    total = 0.0
    passes = passes or [None] * len(micro_batches)
    for (x, y), p in zip(micro_batches, passes, strict=True):
        with autocast:
            loss = micro_loss(model, x, y, p, loss_all) / len(micro_batches)
        loss.backward()
        total += loss.detach()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    opt.step()
    return total, norm

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=PRESETS, required=True)
    ap.add_argument("--passes", help='"3" fixed or range "2-4"/"2-6" balanced shuffled')
    ap.add_argument("--loss-all", action="store_true")
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="./bos_data")
    ap.add_argument("--steps", type=int, default=4096)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2.4e-3)
    ap.add_argument("--min-lr", type=float, default=2.4e-4)
    ap.add_argument("--warmup", type=int, default=256)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--decay-adapter", action="store_true")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    ap.add_argument("--eval-every", type=int, default=512)
    ap.add_argument("--eval-windows", type=int, default=512)
    ap.add_argument("--ckpt-every", type=int, default=1024)
    ap.add_argument("--log-every", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    meta = json.loads((Path(args.data) / "meta.json").read_text())
    cfg = Config(vocab=meta["vocab"], ctx=args.ctx, **PRESETS[args.model])

    torch.manual_seed(args.seed)
    model = Model(cfg).to(device)
    opt = make_optimizer(model, args.lr, args.wd, args.decay_adapter)
    train = Batches(Path(args.data) / "train.bin", cfg.ctx, args.seed)
    dev = Batches(Path(args.data) / "dev.bin", cfg.ctx, seed=0)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16) if args.dtype == "bf16" else nullcontext()

    step = 0
    ckpt = out / "ckpt.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"]); step = state["step"]
        print(f"resumed at step {step}")
    else:
        run = {"args": vars(args), "config": asdict(cfg), "params": model.n_params(),
               "device": str(device), "torch": torch.__version__}
        (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(f"{args.model}: {model.n_params():,} params on {device} loss_all={args.loss_all}", flush=True)

    def save():
        state = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step}
        torch.save(state, out / "ckpt.tmp")
        (out / "ckpt.tmp").replace(ckpt)

    schedule = pass_schedule(args.passes or str(cfg.n_passes), args.steps * args.accum, args.seed)
    seqs_per_step = args.micro * args.accum
    tokens_per_step = seqs_per_step * cfg.ctx
    stop = min(args.steps, args.max_steps or args.steps)
    log = open(out / "log.jsonl", "a")
    sync(device)
    t0, t_last, step_last = time.perf_counter(), time.perf_counter(), step

    while step < stop:
        lr = lr_at(step, args.steps, args.lr, args.min_lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        first = step * seqs_per_step
        micro = []
        for m in range(args.accum):
            x, y = train.get(first + m * args.micro, args.micro)
            micro.append((x.to(device), y.to(device)))
        passes = schedule[step * args.accum:(step + 1) * args.accum]
        loss, norm = train_step(model, opt, micro, args.clip, autocast, passes, args.loss_all)
        step += 1

        if step % args.log_every == 0 or step == stop:
            loss, norm = loss.item(), norm.item()
            sync(device)
            now = time.perf_counter()
            tps = (step - step_last) * tokens_per_step / (now - t_last)
            t_last, step_last = now, step
            rec = {"step": step, "tokens": step * tokens_per_step, "loss": loss,
                   "grad_norm": norm, "lr": lr, "tok_s": round(tps), "time": now - t0}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"step {step:5d}  loss {loss:.4f}  gnorm {norm:.3f}  {tps:,.0f} tok/s", flush=True)

        if step % args.eval_every == 0 or step == stop:
            dev_loss = evaluate(model, dev, args.eval_windows, args.micro * 4, device, autocast,
                                passes=cfg.n_passes)
            log.write(json.dumps({"step": step, "tokens": step * tokens_per_step, "dev_loss": dev_loss}) + "\n")
            log.flush()
            print(f"step {step:5d}  dev {dev_loss:.4f}", flush=True)
            t_last, step_last = time.perf_counter(), step

        if step % args.ckpt_every == 0 or step == stop:
            save()

if __name__ == "__main__":
    main()
