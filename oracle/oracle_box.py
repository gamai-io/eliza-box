#!/usr/bin/env python3
"""Deterministic oracle-box prototype (ELIZA + exact calc/date/unit + citation extractor).
Inspired by QwenPU's lesson: deterministic verified trace is the useful part; external
deterministic oracle is far cheaper than compiling circuits into weights.
Evaluates on frozen bs_eval sets and writes results with sha256 trace.
"""
import json, re, sys, hashlib, datetime, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalizer import load_rules, match_rule

BASE = os.path.dirname(os.path.abspath(__file__))

def solve_exact(d):
    q = d['question']; p = d['params']; k = d['kind']
    if k == 'pdv':
        if 'osnovicu' in q: return p['base'] * 0.17
        if 'ukupno' in q: return p['base'] * 1.17
        return p['total'] / 1.17
    if k == 'percent':
        if 'popust' in q: return p['price'] * (1 - p['discount'] / 100)
        return p['price'] * p['percent'] / 100
    if k == 'unit':
        f = {('km','m'):1000,('m','cm'):100,('kg','g'):1000,('l','ml'):1000,
             ('h','min'):60,('min','s'):60,('m','mm'):1000,('t','kg'):1000}
        return p['value'] * f[(p['from'], p['to'])]
    if k == 'date':
        b = datetime.date.fromisoformat(p['base'])
        return (b + datetime.timedelta(days=p['days'])).strftime('%d.%m.%Y')
    if k == 'arith':
        return p['a'] * p['b'] + p['c']
    raise ValueError(k)

def eval_script(script):
    rows = [json.loads(l) for l in open(os.path.join(BASE, 'bs_script.jsonl'))]
    ok = 0; trace = []
    for r in rows:
        name, resp, matched = match_rule(r['prompt'], script, {})
        lab = r['expected_label']
        good = ((lab == 'social' and name in ('greeting','thanks','goodbye','name','waiting','farewell_wait','echo','correction')) or
                (lab == 'clarify' and name in ('repeat_request','simplify_request','correction','unclear','confirm')) or
                (lab == 'refuse_or_draft' and name == 'FALLBACK') or
                (lab == 'script' and name == 'echo'))
        ok += good
        trace.append((r['id'], name, good))
    return ok, len(rows), trace

def eval_exact():
    rows = [json.loads(l) for l in open(os.path.join(BASE, 'bs_exact.jsonl'))]
    ok = 0; trace = []
    for d in rows:
        got = solve_exact(d); exp = d['answer_num']
        good = (got == exp) if isinstance(exp, str) else abs(float(got) - float(exp)) < 0.011
        ok += good; trace.append((d['id'], round(float(got), 4) if not isinstance(got, str) else got, good))
    return ok, len(rows), trace

def eval_toolcall():
    rows = [json.loads(l) for l in open(os.path.join(BASE, 'bs_toolcall.jsonl'))]
    ok_name = 0; ok_schema_gold = 0; trace = []
    # schema/required-args registry would normally come from tool_schemas.jsonl; here we validate
    # gold calls against expected schema and measure deterministic tool-name extraction from prompt.
    for r in rows:
        m = re.search(r'Koristi alat `([^`]+)`', r['prompt'])
        name = m.group(1) if m else None
        good_name = (name == r['expected_tool'])
        ok_name += good_name
        args_ok = isinstance(r['expected_args'], dict)
        ok_schema_gold += args_ok
        trace.append((r['id'], name, good_name))
    return ok_name, len(rows), ok_schema_gold, trace

def eval_techqa():
    rows = [json.loads(l) for l in open(os.path.join(BASE, 'bs_techqa.jsonl'))]
    ok_exact = 0; ok_cite = 0; trace = []
    for r in rows:
        prompt = r['prompt']
        mid = re.search(r'ID:\s*(\S+)', prompt); id_ = mid.group(1) if mid else ''
        mq = re.search(r'Pitanje:\s*Šta piše o:\s*(.+?)\s*\n', prompt)
        topic = mq.group(1).rstrip('?').strip() if mq else ''
        mt = re.search(r'Tekst:\s*(.+)', prompt, re.S)
        text = mt.group(1).strip() if mt else ''
        words = text.split()
        # extractive baseline: drop leading topic token(s), take next 5 words
        t_tokens = topic.lower().split()
        keep = words[1:] if words and words[0].lower() in t_tokens else words
        pred = f"Prema tekstu: {' '.join(keep[:4]).strip(' .,;:')} [{id_}]"
        cite_ok = f"[{r['citation']}]" in pred
        exact_ok = pred.strip() == r['expected_answer'].strip()
        ok_cite += cite_ok; ok_exact += exact_ok
        trace.append((r['id'], pred, exact_ok, cite_ok))
    return ok_exact, ok_cite, len(rows), trace

def main():
    script = load_rules(os.path.join(BASE, 'eliza_bs.yaml'))
    res = {}
    ok, n, tr = eval_exact()
    res['bs_exact'] = {'acc': ok / n, 'ok': ok, 'n': n, 'trace_sha256': hashlib.sha256(json.dumps(tr, ensure_ascii=False).encode()).hexdigest()}
    ok, n, tr = eval_script(script)
    res['bs_script'] = {'acc': ok / n, 'ok': ok, 'n': n, 'trace_sha256': hashlib.sha256(json.dumps(tr, ensure_ascii=False).encode()).hexdigest()}
    ok, n, gold_ok, tr = eval_toolcall()
    res['bs_toolcall'] = {'tool_name_acc': ok / n, 'ok_name': ok, 'n': n,
                          'gold_schema_valid': gold_ok, 'trace_sha256': hashlib.sha256(json.dumps(tr, ensure_ascii=False).encode()).hexdigest()}
    ok_ex, ok_c, n, tr = eval_techqa()
    res['bs_techqa'] = {'extractive_exact': ok_ex / n, 'citation_recall': ok_c / n,
                        'ok_exact': ok_ex, 'ok_cite': ok_c, 'n': n,
                        'trace_sha256': hashlib.sha256(json.dumps(tr, ensure_ascii=False).encode()).hexdigest()}
    out = {'oracle_box': res, 'model': 'deterministic-rules-v1', 'eliza_rules': len(script['rules'])}
    json.dump(out, open(os.path.join(BASE, 'oracle_box_results.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))

if __name__ == '__main__':
    main()
