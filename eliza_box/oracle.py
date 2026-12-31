#!/usr/bin/env python3
"""Deterministicki oracle-box: exact calc/date/unit/percent/PDV + evaluacije.

Ista logika i isti trace format kao /root/work/deep_research_loop/bs_eval/oracle_box.py,
pa su trace_sha256 vrijednosti reproducibilne 1:1.
"""
import datetime
import hashlib
import json
import os
import re

from .normalizer import load_rules
from .rules import label_ok

DEFAULT_EVAL_DIR = os.environ.get(
    "BS_EVAL_DIR", "/root/work/deep_research_loop/bs_eval"
)


def solve_exact(d):
    """Rijesi jedan exact zadatak iz bs_exact formata (question/params/kind)."""
    q = d["question"]
    p = d["params"]
    k = d["kind"]
    if k == "pdv":
        if "osnovicu" in q:
            return p["base"] * 0.17
        if "ukupno" in q:
            return p["base"] * 1.17
        return p["total"] / 1.17
    if k == "percent":
        if "popust" in q:
            return p["price"] * (1 - p["discount"] / 100)
        return p["price"] * p["percent"] / 100
    if k == "unit":
        f = {
            ("km", "m"): 1000,
            ("m", "cm"): 100,
            ("kg", "g"): 1000,
            ("l", "ml"): 1000,
            ("h", "min"): 60,
            ("min", "s"): 60,
            ("m", "mm"): 1000,
            ("t", "kg"): 1000,
        }
        return p["value"] * f[(p["from"], p["to"])]
    if k == "date":
        b = datetime.date.fromisoformat(p["base"])
        return (b + datetime.timedelta(days=p["days"])).strftime("%d.%m.%Y")
    if k == "arith":
        return p["a"] * p["b"] + p["c"]
    raise ValueError(k)


def _num(s):
    return float(s.replace(",", "."))


def solve_text(question):
    """Laksi parser iz prirodnog pitanja (kad nema params). Vraca (kind, answer)."""
    q = question.lower()
    # unit: "Pretvori 2.5 km u m."
    m = re.search(r"pretvori\s+([\d.,]+)\s+([a-z]+)\s+u\s+([a-z]+)", q)
    if m:
        d = {"kind": "unit", "question": question,
             "params": {"value": _num(m.group(1)), "from": m.group(2), "to": m.group(3)}}
        return "unit", solve_exact(d)
    # date: "Koji datum je 5 dana poslije 01.01.2026?"
    m = re.search(r"(\d+)\s+dana\s+poslije\s+(\d{2})\.(\d{2})\.(\d{4})", q)
    if m:
        base = datetime.date(int(m.group(4)), int(m.group(3)), int(m.group(2)))
        return "date", (base + datetime.timedelta(days=int(m.group(1)))).strftime("%d.%m.%Y")
    # percent: popust ili "d% od p"
    m = re.search(r"([\d.,]+)\s*km.*popust\s+(\d+(?:[.,]\d+)?)\s*%", q)
    if m:
        d = {"kind": "percent", "question": "popust",
             "params": {"price": _num(m.group(1)), "discount": _num(m.group(2))}}
        return "percent", solve_exact(d)
    m = re.search(r"([\d.,]+)\s*%\s*od\s+([\d.,]+)", q)
    if m:
        d = {"kind": "percent", "question": "x% od y",
             "params": {"price": _num(m.group(2)), "percent": _num(m.group(1))}}
        return "percent", solve_exact(d)
    # pdv 17%
    m = re.search(r"([\d.,]+)\s*km", q)
    if m and "pdv" in q:
        v = _num(m.group(1))
        if "osnovicu" in q:
            d = {"kind": "pdv", "question": "osnovicu", "params": {"base": v}}
        elif "ukupno" in q or "bez pdv-a" in q:
            d = {"kind": "pdv", "question": "ukupno", "params": {"base": v}}
        else:
            d = {"kind": "pdv", "question": "total", "params": {"total": v}}
        return "pdv", solve_exact(d)
    # arith: "kutija ima A komada, imamo B kutija i jos C komada"
    m = re.search(r"ima\s+(\d+)\s+komada.*?imamo\s+(\d+)\s+kutija.*?jo[sš]\s+(\d+)\s+komada", q)
    if m:
        d = {"kind": "arith", "question": "arith",
             "params": {"a": int(m.group(1)), "b": int(m.group(2)), "c": int(m.group(3))}}
        return "arith", solve_exact(d)
    raise ValueError("cannot parse question")


def _eval_dir(base_dir=None):
    return base_dir or DEFAULT_EVAL_DIR


def eval_exact(base_dir=None):
    with open(os.path.join(_eval_dir(base_dir), "bs_exact.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    ok = 0
    trace = []
    for d in rows:
        got = solve_exact(d)
        exp = d["answer_num"]
        good = (got == exp) if isinstance(exp, str) else abs(float(got) - float(exp)) < 0.011
        ok += good
        trace.append((d["id"], round(float(got), 4) if not isinstance(got, str) else got, good))
    return ok, len(rows), trace


def eval_script(script, base_dir=None):
    with open(os.path.join(_eval_dir(base_dir), "bs_script.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    from .normalizer import match_rule

    ok = 0
    trace = []
    for r in rows:
        name, resp, matched = match_rule(r["prompt"], script, {})
        lab = r["expected_label"]
        good = label_ok(lab, name)
        ok += good
        trace.append((r["id"], name, good))
    return ok, len(rows), trace


def eval_toolcall(base_dir=None):
    with open(os.path.join(_eval_dir(base_dir), "bs_toolcall.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    ok_name = 0
    ok_schema_gold = 0
    trace = []
    for r in rows:
        m = re.search(r"Koristi alat `([^`]+)`", r["prompt"])
        name = m.group(1) if m else None
        good_name = (name == r["expected_tool"])
        ok_name += good_name
        args_ok = isinstance(r["expected_args"], dict)
        ok_schema_gold += args_ok
        trace.append((r["id"], name, good_name))
    return ok_name, len(rows), ok_schema_gold, trace


def eval_techqa(base_dir=None):
    with open(os.path.join(_eval_dir(base_dir), "bs_techqa.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    ok_exact = 0
    ok_cite = 0
    trace = []
    for r in rows:
        prompt = r["prompt"]
        mid = re.search(r"ID:\s*(\S+)", prompt)
        id_ = mid.group(1) if mid else ""
        mq = re.search(r"Pitanje:\s*Šta piše o:\s*(.+?)\s*\n", prompt)
        topic = mq.group(1).rstrip("?").strip() if mq else ""
        mt = re.search(r"Tekst:\s*(.+)", prompt, re.S)
        text = mt.group(1).strip() if mt else ""
        words = text.split()
        t_tokens = topic.lower().split()
        keep = words[1:] if words and words[0].lower() in t_tokens else words
        pred = f"Prema tekstu: {' '.join(keep[:4]).strip(' .,;:')} [{id_}]"
        cite_ok = f"[{r['citation']}]" in pred
        exact_ok = pred.strip() == r["expected_answer"].strip()
        ok_cite += cite_ok
        ok_exact += exact_ok
        trace.append((r["id"], pred, exact_ok, cite_ok))
    return ok_exact, ok_cite, len(rows), trace


def _sha(trace):
    return hashlib.sha256(json.dumps(trace, ensure_ascii=False).encode()).hexdigest()


def eval_all(base_dir=None, script_path=None):
    """Pokreni sva 4 mjerenja i vrati rezultat u formatu oracle_box_results.json."""
    base = _eval_dir(base_dir)
    script = load_rules(script_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "eliza_bs.yaml"))
    res = {}
    ok, n, tr = eval_exact(base)
    res["bs_exact"] = {"acc": ok / n, "ok": ok, "n": n, "trace_sha256": _sha(tr)}
    ok, n, tr = eval_script(script, base)
    res["bs_script"] = {"acc": ok / n, "ok": ok, "n": n, "trace_sha256": _sha(tr)}
    ok, n, gold_ok, tr = eval_toolcall(base)
    res["bs_toolcall"] = {
        "tool_name_acc": ok / n,
        "ok_name": ok,
        "n": n,
        "gold_schema_valid": gold_ok,
        "trace_sha256": _sha(tr),
    }
    ok_ex, ok_c, n, tr = eval_techqa(base)
    res["bs_techqa"] = {
        "extractive_exact": ok_ex / n,
        "citation_recall": ok_c / n,
        "ok_exact": ok_ex,
        "ok_cite": ok_c,
        "n": n,
        "trace_sha256": _sha(tr),
    }
    return {"oracle_box": res, "model": "deterministic-rules-v1", "eliza_rules": len(script["rules"])}
