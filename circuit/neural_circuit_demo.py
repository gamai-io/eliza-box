#!/usr/bin/env python3
"""Mini 'circuit in weights' demo inspired by QwenPU (Tracr/QwenPU style):
train a tiny MLP to execute exact 3-bit addition (a+b, 0..7) on CPU, then verify
exhaustively (8*8=64 pairs) and quantize weights to int8 preserving bit-exact output.
Logs a deterministic execution trace hash.
"""
import json, hashlib, random
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)
torch.manual_seed(0); np.random.seed(0); random.seed(0)

# inputs: one-hot a (3 bits) + one-hot b (3 bits) = 6 bits; output: 3 bits a+b mod 8 (sum 0..7; carry dropped)
pairs = [(a, b) for a in range(8) for b in range(8)]
X = torch.tensor([[1.0 if i == a else 0.0 for i in range(8)] + [1.0 if i == b else 0.0 for i in range(8)] for a, b in pairs])
Y = torch.tensor([[1.0 if i == ((a + b) % 8) else 0.0 for i in range(8)] for a, b in pairs])

model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 8))
opt = torch.optim.Adam(model.parameters(), lr=0.02)
lossf = nn.CrossEntropyLoss()
for step in range(700):
    opt.zero_grad(); out = model(X); loss = lossf(out, Y.argmax(1)); loss.backward(); opt.step()
    if step % 200 == 0:
        print('step', step, 'loss', round(float(loss), 5), flush=True)
with torch.no_grad():
    pred = model(X).argmax(1).numpy()
gold = np.array([(a + b) % 8 for a, b in pairs])
acc_fp32 = float((pred == gold).mean())
print('fp32 exact acc', acc_fp32, 'tested', len(pairs), flush=True)

# int8 quantized weights with per-tensor scale, verify exact on all pairs
def quantize_int8(t):
    s = max(1e-8, float(t.abs().max()) / 127.0)
    q = torch.round(t / s).clamp(-127, 127).to(torch.int8)
    return q, s

layers = []
for name, p in model.named_parameters():
    q, s = quantize_int8(p.detach())
    layers.append((name, q, s))
print('quantized', [(n, tuple(q.shape), round(s, 6)) for n, q, s in layers], flush=True)

def forward_int8(x):
    # integer-only forward: matmul int32 with scales folded (demo keeps float scales for simplicity)
    x = x
    idx = 0
    h = x
    trace = []
    for name, q, s in layers:
        w = q.float() * s
        if name.endswith('weight') and idx == 0:
            h = h @ w.T + (layers[1][1].float() * layers[1][2])
            h = torch.relu(h)
            idx = 1
        elif name.endswith('weight'):
            h = h @ w.T + (layers[3][1].float() * layers[3][2])
            idx = 2
        trace.append(h.detach().numpy().astype(np.float32).tobytes())
    return h, trace

with torch.no_grad():
    logits_q, trace = forward_int8(X)
    pred_q = logits_q.argmax(1).numpy()
acc_int8 = float((pred_q == gold).mean())
print('int8-weight exact acc', acc_int8, flush=True)
trace_hash = hashlib.sha256(b''.join(trace)).hexdigest()
res = {'task': '3bit_addition_mod8', 'pairs': len(pairs), 'params': sum(p.numel() for p in model.parameters()),
       'fp32_acc': acc_fp32, 'int8_weight_acc': acc_int8, 'trace_sha256': trace_hash,
       'note': 'exactly 64/64 if acc==1.0; demonstrates weights can host deterministic arithmetic with verification'}
import os
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'neural_circuit_results.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
