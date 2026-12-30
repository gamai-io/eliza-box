#!/usr/bin/env python3
import json, os, sys, time, torch, numpy as np
sys.path.insert(0, os.environ.get('SCHLEIFE_PATH', './Schleife'))
from schleife.sample import load, generate
from schleife.train import Batches, evaluate
from schleife.data import EOS

mp = sys.argv[1]
data = sys.argv[2] if len(sys.argv) > 2 else os.environ.get('DATA_DIR', './data/bos_data')
passes_list = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '1,2,3,4,5,6,8').split(',')]
gen_passes = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else '3,4').split(',')]
model, tok = load(mp, 'cuda')
device = torch.device('cuda')
autocast = torch.autocast('cuda', dtype=torch.bfloat16)
dev = Batches(data + '/dev.bin', model.cfg.ctx, seed=0)
res = {}
for p in passes_list:
    t0 = time.time()
    loss = evaluate(model, dev, min(512, len(dev)), 8, device, autocast, passes=p)
    res[str(p)] = {'loss': round(float(loss), 4), 'ppl': round(float(np.exp(loss)), 2), 'sec': round(time.time() - t0, 2)}
    print('PASS_EVAL', p, res[str(p)], flush=True)
json.dump(res, open(mp + '/eval_passes.json', 'w'), indent=1)
eos = tok.token_to_id(EOS)
for prompt in ["Jednom davno", "U Bosni je", "Korisnik pita"]:
    for p in gen_passes:
        ids = [eos] + tok.encode(prompt).ids
        out = generate(model, ids, 48, passes=p, temperature=0.8, top_k=40, eos=eos, seed=0)
        print(f"GEN | {prompt} | passes={p} | {prompt}{tok.decode(out)[:200]}".replace('\n', ' '), flush=True)
print('EVAL_DONE', flush=True)
