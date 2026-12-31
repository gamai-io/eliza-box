#!/usr/bin/env python3
"""ELIZA-BOX CLI: verify / exact / tool."""
import argparse
import json
import sys

try:
    from .verifier import verify, trace_sha256, load_contexts, REFUSAL
    from .oracle import solve_exact, solve_text
    from .tool_schema import parse_and_validate_text, validate_tool_call, extract_json
except ImportError:  # direct script execution
    from verifier import verify, trace_sha256, load_contexts, REFUSAL
    from oracle import solve_exact, solve_text
    from tool_schema import parse_and_validate_text, validate_tool_call, extract_json


def _load_json_arg(s):
    """Primi JSON string, @fajl, ili '-' (stdin)."""
    if s is None:
        return None
    if s == "-":
        s = sys.stdin.read()
    elif s.startswith("@"):
        with open(s[1:], encoding="utf-8") as f:
            s = f.read()
    s = s.strip()
    try:
        return json.loads(s)
    except Exception:
        # mozda JSONL - uzmi prvu liniju
        for line in s.splitlines():
            line = line.strip()
            if line:
                try:
                    return json.loads(line)
                except Exception:
                    pass
        raise


def cmd_verify(args):
    answer = args.answer
    if answer is None and args.answer_file:
        with open(args.answer_file, encoding="utf-8") as f:
            answer = f.read()
    ctxs = []
    if args.contexts_json is not None:
        raw_ctx = _load_json_arg(args.contexts_json)
        ctxs = load_contexts(raw_ctx, default_id=args.chunk_id or "ctx0")
    if not ctxs and args.text is not None:
        ctxs = [{"id": args.chunk_id or "ctx0", "text": args.text}]
    if not ctxs:
        raise SystemExit("verify: potreban --contexts-json ili --text")
    if args.chunk_id:
        cid = args.chunk_id
    else:
        cid = ctxs[0]["id"]
    allowed = args.allowed_id if args.allowed_id else [c["id"] for c in ctxs]
    if cid not in allowed:
        allowed = list(allowed) + [cid]
    meta = {
        "chunk_id": cid,
        "text": "\n".join(c["text"] for c in ctxs),
        "kind": args.kind or "answerable",
        "answer": args.gold_answer or "",
    }
    final, trace = verify(meta, answer or "", allowed_ids=allowed)
    out = {
        "final_answer": final,
        "changed": final != (answer or "").strip(),
        "trace": trace,
        "trace_sha256": trace_sha256(trace),
    }
    print(json.dumps(out, ensure_ascii=False))
    return 0


def cmd_exact(args):
    payload = _load_json_arg(args.json)
    if isinstance(payload, list):
        results = []
        for d in payload:
            if isinstance(d, dict) and "kind" in d and "params" in d:
                val = solve_exact(d)
            else:
                q = d.get("question", "") if isinstance(d, dict) else str(d)
                kind, val = solve_text(q)
                d = {"kind": kind, "answer": val}
            results.append({"id": d.get("id"), "kind": d["kind"], "answer": val})
        print(json.dumps({"results": results}, ensure_ascii=False))
        return 0
    if isinstance(payload, dict) and "kind" in payload and "params" in payload:
        val = solve_exact(payload)
        print(json.dumps({"id": payload.get("id"), "kind": payload["kind"], "answer": val}, ensure_ascii=False))
        return 0
    question = payload.get("question", "") if isinstance(payload, dict) else str(payload)
    kind, val = solve_text(question)
    print(json.dumps({"question": question, "kind": kind, "answer": val}, ensure_ascii=False))
    return 0


def cmd_tool(args):
    payload = _load_json_arg(args.json)
    if isinstance(payload, str):
        ok, errors, call = parse_and_validate_text(payload, expected_tool=args.expected_tool)
    else:
        ok, errors, call = validate_tool_call(payload, expected_tool=args.expected_tool)
    print(json.dumps({"valid": bool(ok), "errors": errors, "tool_call": call}, ensure_ascii=False))
    return 0 if ok else 1


def build_parser():
    p = argparse.ArgumentParser(prog="eliza_box", description="ELIZA-BOX deterministic layer CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    pv = sub.add_parser("verify", help="verifikuj RAG odgovor (citat + grounding)")
    pv.add_argument("--answer", help="odgovor modela (string)")
    pv.add_argument("--answer-file", help="fajl sa odgovorom")
    pv.add_argument("--contexts-json", help="JSON lista/dict konteksta {id,text} ili @fajl")
    pv.add_argument("--text", help="pojednostavljeni kontekst (jedan string)")
    pv.add_argument("--chunk-id", help="ID chunk-a (default: prvi iz konteksta)")
    pv.add_argument("--allowed-id", action="append", help="dozvoljeni ID (moze vise puta)")
    pv.add_argument("--kind", help="answerable|unanswerable")
    pv.add_argument("--gold-answer", help="zlatni odgovor (samo meta)")
    pv.set_defaults(func=cmd_verify)

    pe = sub.add_parser("exact", help="deterministicki exact racun")
    pe.add_argument("--json", required=True, help="JSON zadatka ili @fajl")
    pe.set_defaults(func=cmd_exact)

    pt = sub.add_parser("tool", help="validacija JSON tool-call-a")
    pt.add_argument("--json", required=True, help="JSON/tekst tool-call-a ili @fajl")
    pt.add_argument("--expected-tool", help="ocekivano ime alata")
    pt.set_defaults(func=cmd_tool)
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
