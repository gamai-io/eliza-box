#!/usr/bin/env python3
"""Mali HTTP server (http.server, bez novih zavisnosti): /health, /verify, /exact, /tool.

Pokretanje: python -m eliza_box.api [--host 127.0.0.1] [--port 7130]
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

try:
    from .verifier import verify, trace_sha256, load_contexts
    from .oracle import solve_exact, solve_text
    from .tool_schema import parse_and_validate_text, validate_tool_call, extract_json
    from . import __version__
except ImportError:  # direct script execution
    from verifier import verify, trace_sha256, load_contexts
    from oracle import solve_exact, solve_text
    from tool_schema import parse_and_validate_text, validate_tool_call, extract_json
    from __init__ import __version__


def handle_verify(body):
    answer = body.get("answer", "")
    contexts = body.get("contexts")
    if contexts is None and body.get("context") is not None:
        contexts = body["context"]
    if contexts is None and "text" in body:
        contexts = [{"id": body.get("chunk_id", body.get("id", "ctx0")), "text": body.get("text", "")}]
    ctxs = load_contexts(contexts or [], default_id=body.get("chunk_id", body.get("id", "ctx0")))
    if not ctxs:
        raise ValueError("missing contexts")
    cid = body.get("chunk_id") or body.get("id") or ctxs[0]["id"]
    allowed = body.get("allowed_ids")
    if allowed is None:
        allowed = [c["id"] for c in ctxs]
        if cid not in allowed:
            allowed.append(cid)
    meta = {
        "chunk_id": cid,
        "text": body.get("full_text") or "\n".join(c["text"] for c in ctxs),
        "kind": body.get("kind", "answerable"),
        "answer": body.get("gold_answer", body.get("answer", "")),
    }
    final, trace = verify(meta, answer, allowed_ids=allowed)
    return {
        "final_answer": final,
        "changed": final != (answer or "").strip(),
        "trace": trace,
        "trace_sha256": trace_sha256(trace),
    }


def handle_exact(body):
    if "kind" in body and "params" in body:
        val = solve_exact(body)
        return {"kind": body["kind"], "answer": val}
    question = body.get("question", "")
    if not question:
        raise ValueError("missing question or kind+params")
    kind, val = solve_text(question)
    return {"question": question, "kind": kind, "answer": val}


def handle_tool(body):
    expected = body.get("expected_tool")
    if isinstance(body.get("text"), str):
        ok, errors, call = parse_and_validate_text(body["text"], expected_tool=expected)
    else:
        payload = body.get("tool_call", body.get("call", body))
        if isinstance(payload, str):
            ok, errors, call = parse_and_validate_text(payload, expected_tool=expected)
        else:
            ok, errors, call = validate_tool_call(payload, expected_tool=expected)
    return {"valid": bool(ok), "errors": errors, "tool_call": call}


ROUTES = {
    "/verify": handle_verify,
    "/exact": handle_exact,
    "/tool": handle_tool,
}


class Handler(BaseHTTPRequestHandler):
    service = "eliza_box"

    def _send(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):  # tiho
        pass

    def do_GET(self):
        if self.path.split("?")[0] in ("/health", "/"):
            self._send(200, {"status": "ok", "service": self.service, "version": __version__})
            return
        self._send(404, {"error": "not_found"})

    def do_POST(self):
        route = self.path.split("?")[0]
        fn = ROUTES.get(route)
        if fn is None:
            self._send(404, {"error": "not_found"})
            return
        try:
            n = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(n) if n > 0 else b"{}"
            body = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(body, dict):
                raise ValueError("body must be JSON object")
            res = fn(body)
            self._send(200, res)
        except Exception as e:
            self._send(400, {"error": str(e)})


def make_server(host="127.0.0.1", port=7130):
    return HTTPServer((host, port), Handler)


def main(argv=None):
    p = argparse.ArgumentParser(prog="eliza_box.api")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7130)
    a = p.parse_args(argv)
    srv = make_server(a.host, a.port)
    print(f"eliza_box api on http://{a.host}:{a.port} (POST /verify /exact /tool, GET /health)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
