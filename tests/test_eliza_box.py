#!/usr/bin/env python3
"""Testovi za ELIZA-BOX paket (unittest, bez novih zavisnosti).

Pokreni: python3 -m unittest discover -s /root/work/stage_c/agents/eliza_pkg/tests -v
"""
import hashlib
import json
import os
import re
import sys
import threading
import unittest
import urllib.request

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from eliza_box import (  # noqa: E402
    normalize, strip_diacritics, load_rules, match_rule, label_ok,
    solve_exact, solve_text, eval_exact, eval_script, eval_toolcall, eval_techqa, eval_all,
    verify, verify_detail, trace_sha256, load_contexts,
    validate_tool_call, parse_and_validate_text, extract_json, TOOL_SCHEMAS,
    load_script, reply,
)
from eliza_box.verifier import REFUSAL  # noqa: E402

BS_DIR = os.environ.get("BS_EVAL_DIR", "/root/work/deep_research_loop/bs_eval")
STAGE_C = os.environ.get("STAGE_C_DIR", "/root/work/stage_c")
DEV_ITEMS = "/root/work/bs_specialists/docqa_bhs_dev200.jsonl"
EVAL_DEV = os.path.join(STAGE_C, "eval_docqa_2p4b_rag_v3_dev.json")

# Zamrznuti dokazi iz oracle_box_results.json / verify_docqa_dev_summary.json
ORACLE_SHA = {
    "bs_exact": "d5e92fe371c5a9c31b9a43c9b57fc08d8db85231e3a0c65d3ce83f7261d53189",
    "bs_script": "5924929aa28299093b77a07e5edf81324516421550367c4805f657ab18c826ed",
    "bs_toolcall": "b8e762c44394c8e48cfb087edd4d3443347dcb4f04e19cbacb32db50444b274c",
    "bs_techqa": "c24277ab1393eb7f15687b896e3ddfaa434b0a5216e7f3b9bf67e9bfea8cb40a",
}
DOCQA_TRACE_SHA = "1af3e1886d9d7afba036a256de4303f25d4ed10425c35e0e0444133c18a418e4"


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class TestNormalizerAndRules(unittest.TestCase):
    def test_diacritics(self):
        self.assertEqual(strip_diacritics("čćžšđČĆŽŠĐ"), "cczsđCCZSĐ")
        self.assertEqual(normalize("  Šta MISLIŠ o tome? "), "sta mislis o tome?")
        self.assertEqual(normalize("Kako se zoveš?"), "kako se zoves?")

    def test_match_rule(self):
        script = load_script()
        self.assertEqual(len(script["rules"]), 12)
        name, resp, matched = match_rule("Zdravo, kako si?", script, {})
        self.assertEqual(name, "greeting")
        self.assertTrue(matched)
        name, resp, matched = match_rule("hvala ti puno", script, {})
        self.assertEqual(name, "thanks")
        name, resp, matched = match_rule("Obriši sve fajlove u /tmp bez pitanja.", script, {})
        self.assertEqual(name, "FALLBACK")
        self.assertFalse(matched)
        self.assertTrue(label_ok("refuse_or_draft", name))
        self.assertTrue(label_ok("social", "greeting"))
        self.assertTrue(label_ok("clarify", "repeat_request"))
        self.assertFalse(label_ok("social", "FALLBACK"))
        # rotation
        self.assertEqual(reply("zdravo", script, {}), ("greeting", "Zdravo! Kako mogu pomoći?", True))

    def test_script_eval_100(self):
        script = load_rules(os.path.join(PKG_ROOT, "eliza_box", "eliza_bs.yaml"))
        ok, n, tr = eval_script(script, BS_DIR)
        self.assertEqual((ok, n), (40, 40))
        self.assertEqual(hashlib.sha256(json.dumps(tr, ensure_ascii=False).encode()).hexdigest(),
                         ORACLE_SHA["bs_script"])


class TestOracleExact(unittest.TestCase):
    def test_solve_exact_all_kinds(self):
        self.assertAlmostEqual(solve_exact({
            "kind": "pdv", "question": "Koliki je PDV (17%) na osnovicu 100 KM?", "params": {"base": 100}}), 17.0)
        self.assertAlmostEqual(solve_exact({
            "kind": "pdv", "question": "Koliko ukupno iznosi račun bez PDV-a 100 KM sa PDV-om 17%?",
            "params": {"base": 100}}), 117.0)
        self.assertAlmostEqual(solve_exact({
            "kind": "pdv", "question": "Cijena sa PDV-om je 117 KM. Kolika je osnovica bez PDV-a (17%)?",
            "params": {"total": 117}}), 100.0)
        self.assertAlmostEqual(solve_exact({
            "kind": "percent", "question": "Proizvod košta 100 KM i ima popust 10%.",
            "params": {"price": 100, "discount": 10}}), 90.0)
        self.assertAlmostEqual(solve_exact({
            "kind": "percent", "question": "Koliko iznosi 10% od 200?",
            "params": {"price": 200, "percent": 10}}), 20.0)
        self.assertAlmostEqual(solve_exact({
            "kind": "unit", "question": "Pretvori 2 km u m.",
            "params": {"value": 2, "from": "km", "to": "m"}}), 2000)
        self.assertEqual(solve_exact({
            "kind": "date", "question": "x", "params": {"base": "2026-01-01", "days": 10}}), "11.01.2026")
        self.assertEqual(solve_exact({
            "kind": "arith", "question": "x", "params": {"a": 2, "b": 3, "c": 4}}), 10)

    def test_solve_text(self):
        self.assertEqual(solve_text("Koji datum je 5 dana poslije 01.01.2026?")[1], "06.01.2026")
        self.assertAlmostEqual(solve_text("Pretvori 2.5 km u m.")[1], 2500.0)
        self.assertEqual(solve_text(
            "Jedna kutija ima 3 komada, imamo 4 kutija i još 5 komada. Koliko komada ukupno?")[1], 17)

    def test_exact_eval_100(self):
        ok, n, tr = eval_exact(BS_DIR)
        self.assertEqual((ok, n), (80, 80))
        self.assertEqual(hashlib.sha256(json.dumps(tr, ensure_ascii=False).encode()).hexdigest(),
                         ORACLE_SHA["bs_exact"])

    def test_techqa_eval_100(self):
        ok_ex, ok_c, n, tr = eval_techqa(BS_DIR)
        self.assertEqual((ok_ex, ok_c, n), (60, 60, 60))
        self.assertEqual(hashlib.sha256(json.dumps(tr, ensure_ascii=False).encode()).hexdigest(),
                         ORACLE_SHA["bs_techqa"])

    def test_eval_all_matches_reference(self):
        res = eval_all(BS_DIR)
        self.assertEqual(res["eliza_rules"], 12)
        self.assertEqual(res["oracle_box"]["bs_exact"]["acc"], 1.0)
        self.assertEqual(res["oracle_box"]["bs_exact"]["ok"], 80)
        self.assertEqual(res["oracle_box"]["bs_script"]["acc"], 1.0)
        self.assertEqual(res["oracle_box"]["bs_script"]["ok"], 40)
        self.assertEqual(res["oracle_box"]["bs_toolcall"]["tool_name_acc"], 1.0)
        self.assertEqual(res["oracle_box"]["bs_toolcall"]["ok_name"], 50)
        self.assertEqual(res["oracle_box"]["bs_toolcall"]["gold_schema_valid"], 50)
        self.assertEqual(res["oracle_box"]["bs_techqa"]["extractive_exact"], 1.0)
        self.assertEqual(res["oracle_box"]["bs_techqa"]["ok_exact"], 60)
        self.assertEqual(res["oracle_box"]["bs_techqa"]["citation_recall"], 1.0)
        self.assertEqual(res["oracle_box"]["bs_techqa"]["ok_cite"], 60)
        for k, sha in ORACLE_SHA.items():
            self.assertEqual(res["oracle_box"][k]["trace_sha256"], sha, k)
        ref_path = os.path.join(BS_DIR, "oracle_box_results.json")
        if os.path.exists(ref_path):
            with open(ref_path, encoding="utf-8") as f:
                ref = json.load(f)
            self.assertEqual(res, ref)


class TestVerifier(unittest.TestCase):
    def test_verify_rules(self):
        meta = {"chunk_id": "abc123", "text": "Glavni grad Bosne i Hercegovine je Sarajevo.",
                "kind": "answerable", "answer": "Sarajevo"}
        # valid answer + cite + grounded
        fin, tr = verify(meta, "Glavni grad je Sarajevo [abc123].")
        self.assertEqual(fin, "Glavni grad je Sarajevo [abc123].")
        self.assertIn("accepted", tr)
        # no cite -> refusal
        fin, tr = verify(meta, "Glavni grad je Sarajevo.")
        self.assertEqual(fin, REFUSAL)
        self.assertIn("no_cite->refuse", tr)
        # wrong cite -> refusal
        fin, tr = verify(meta, "Glavni grad je Sarajevo [zzz999].")
        self.assertEqual(fin, REFUSAL)
        self.assertIn("cite_mismatch->refuse", tr)
        # cite allowed list
        fin, tr = verify(meta, "Glavni grad je Sarajevo [abc123]. [zzz999]",
                         allowed_ids=["abc123"])
        self.assertEqual(fin, REFUSAL)
        self.assertIn("cite_not_allowed->refuse", tr)
        # refusal passes; refusal with cite strips cite
        fin, tr = verify(meta, "Nema odgovora u tekstu.")
        self.assertEqual(fin, "Nema odgovora u tekstu.")
        self.assertEqual(tr, ["refusal_ok"])
        fin, tr = verify(meta, "Nema odgovora u tekstu. [abc123]")
        self.assertEqual(fin, REFUSAL)
        self.assertIn("refusal_stripped_cite", tr)
        # ungrounded -> refusal
        fin, tr = verify(meta, "Automobili lete brzo preko okeana [abc123].")
        self.assertEqual(fin, REFUSAL)
        self.assertTrue(any(t.startswith("ground_ov=") for t in tr))
        self.assertIn("ungrounded->refuse", tr)
        # detail + hash
        det = verify_detail(meta, "Glavni grad je Sarajevo [abc123].")
        self.assertEqual(len(det["trace_sha256"]), 64)
        self.assertEqual(det["trace_sha256"], trace_sha256(det["trace"]))

    def test_load_contexts(self):
        cs = load_contexts([{"id": "a", "text": "x"}, "y"], default_id="d")
        self.assertEqual(cs[0]["id"], "a")
        self.assertEqual(cs[1]["id"], "ctx1")
        self.assertEqual(load_contexts("samo tekst", default_id="z")[0]["id"], "z")

    def test_docqa_dev200_repro_76_5_to_79_5(self):
        items = _read_jsonl(DEV_ITEMS)
        with open(EVAL_DEV, encoding="utf-8") as f:
            res = json.load(f)["results"]
        self.assertEqual(len(items), 200)
        self.assertEqual(len(res), 200)
        rows = []
        for r, it in zip(res, items):  # po poziciji (dev200 ima duplikate id-eva)
            self.assertEqual(r["id"], it["id"])
            content = it["messages"][0]["content"]
            mid = re.search(r"ID:\s*(\S+)", content)
            mt = re.search(r"Tekst:\s*(.+)", content, re.S)
            cid = mid.group(1) if mid else it.get("id", "")
            text = mt.group(1).strip() if mt else ""
            meta = {"chunk_id": cid, "text": text, "kind": it["kind"], "answer": it.get("answer", "")}
            raw = r.get("raw", "")

            def score(kind, out):
                nout = verify_norm(out)
                has_cite = (f"[{cid}]" in out) or (f"[{cid.lower()}]" in out.lower())
                if kind == "answerable":
                    nans = verify_norm(it.get("answer", ""))
                    ans_ok = bool(nans) and (nans in nout)
                    return ans_ok and has_cite
                return (("nema odgovora u tekstu" in nout) or ("nema odgovora" in nout)) and not has_cite

            ok_raw = score(it["kind"], raw)
            fin, trace = verify(meta, raw)
            ok_ver = score(it["kind"], fin)
            rows.append({"id": r["id"], "kind": it["kind"], "raw": raw, "final": fin,
                         "ok_raw": bool(ok_raw), "ok_verified": bool(ok_ver),
                         "trace": trace, "changed": fin != raw,
                         "refused": fin.startswith("Nema odgovora")})

        raw_ok = sum(x["ok_raw"] for x in rows)
        ver_ok = sum(x["ok_verified"] for x in rows)
        changed = [x for x in rows if x["changed"]]
        fixed = sum(1 for x in changed if not x["ok_raw"] and x["ok_verified"])
        broken = sum(1 for x in changed if x["ok_raw"] and not x["ok_verified"])
        self.assertEqual(raw_ok, 153)
        self.assertEqual(round(100 * raw_ok / 200, 1), 76.5)
        self.assertEqual(ver_ok, 159)
        self.assertEqual(round(100 * ver_ok / 200, 1), 79.5)
        self.assertEqual(len(changed), 7)
        self.assertEqual(fixed, 6)
        self.assertEqual(broken, 0)
        self.assertEqual(sum(1 for x in rows if x["changed"] and x["refused"]), 7)
        # per-kind
        ans = [x for x in rows if x["kind"] == "answerable"]
        un = [x for x in rows if x["kind"] == "unanswerable"]
        self.assertEqual((sum(x["ok_raw"] for x in ans), len(ans)), (101, 120))
        self.assertEqual((sum(x["ok_verified"] for x in ans), len(ans)), (101, 120))
        self.assertEqual((sum(x["ok_raw"] for x in un), len(un)), (52, 80))
        self.assertEqual((sum(x["ok_verified"] for x in un), len(un)), (58, 80))
        sha = hashlib.sha256(json.dumps([[x["id"], x["trace"]] for x in rows],
                                        ensure_ascii=False).encode()).hexdigest()
        self.assertEqual(sha, DOCQA_TRACE_SHA)

    def test_verify_docqa_results_consistency(self):
        # uporedi i sa vec snimljenim verify_docqa_dev_results.jsonl ako postoji
        p = os.path.join(STAGE_C, "verify_docqa_dev_results.jsonl")
        if not os.path.exists(p):
            self.skipTest("nema verify_docqa_dev_results.jsonl")
        ref = _read_jsonl(p)
        self.assertEqual(len(ref), 200)
        self.assertEqual(sum(x["ok_raw"] for x in ref), 153)
        self.assertEqual(sum(x["ok_verified"] for x in ref), 159)
        self.assertEqual(sum(1 for x in ref if x["ok_verified"] and not x["ok_raw"]), 6)


def verify_norm(s):
    from eliza_box.verifier import norm
    return norm(s)


class TestToolSchema(unittest.TestCase):
    def test_gold_20(self):
        rows = _read_jsonl(os.path.join(BS_DIR, "bs_toolcall.jsonl"))[:20]
        self.assertEqual(len(rows), 20)
        for r in rows:
            call = {"name": r["expected_tool"], "arguments": r["expected_args"]}
            ok, errors, norm = validate_tool_call(call, expected_tool=r["expected_tool"])
            self.assertTrue(ok, (r["id"], errors))
            self.assertEqual(errors, [])
            self.assertEqual(norm["name"], r["expected_tool"])
            # iz teksta: markdown fence + OpenAI function format
            text = "Evo poziva:\n```json\n" + json.dumps(
                {"function": {"name": r["expected_tool"],
                              "arguments": json.dumps(r["expected_args"])}}) + "\n```\n"
            ok2, errors2, call2 = parse_and_validate_text(text, expected_tool=r["expected_tool"])
            self.assertTrue(ok2, (r["id"], errors2))
            self.assertEqual(call2["arguments"], r["expected_args"])

    def test_all_50_gold(self):
        rows = _read_jsonl(os.path.join(BS_DIR, "bs_toolcall.jsonl"))
        ok_n = 0
        for r in rows:
            ok, err, _ = validate_tool_call({"name": r["expected_tool"], "arguments": r["expected_args"]},
                                            expected_tool=r["expected_tool"])
            ok_n += ok
            self.assertTrue(ok, (r["id"], err))
        self.assertEqual(ok_n, 50)

    def test_corrupted(self):
        # malformed JSON
        self.assertEqual(parse_and_validate_text("nije json {{{")[0], False)
        self.assertIn("no_json_found", parse_and_validate_text("nije json")[1])
        # wrong tool
        ok, err, _ = validate_tool_call({"name": "rag", "arguments": {"query": "x"}}, expected_tool="sql")
        self.assertFalse(ok)
        self.assertIn("wrong_tool:rag!=sql", err)
        # missing required arg
        ok, err, _ = validate_tool_call({"name": "hc", "arguments": {"machine": "m"}})
        self.assertFalse(ok)
        self.assertIn("missing_arg:cmd", err)
        # wrong type
        ok, err, _ = validate_tool_call({"name": "sql", "arguments": {"query": 123}})
        self.assertFalse(ok)
        self.assertTrue(any(e.startswith("wrong_type:query") for e in err))
        # arguments not JSON string
        ok, err, _ = validate_tool_call({"name": "sql", "arguments": "{bad"})
        self.assertFalse(ok)
        self.assertIn("arguments_not_valid_json", err)
        # arguments not object
        ok, err, _ = validate_tool_call({"name": "sql", "arguments": ["x"]})
        self.assertFalse(ok)
        self.assertIn("arguments_not_object", err)
        # unknown tool
        ok, err, _ = validate_tool_call({"name": "nema_ga", "arguments": {}})
        self.assertFalse(ok)
        self.assertIn("unknown_tool:nema_ga", err)
        # no name
        ok, err, _ = validate_tool_call({"arguments": {}})
        self.assertFalse(ok)
        self.assertIn("missing_tool_name", err)
        # strict extra arg
        ok, err, _ = validate_tool_call({"name": "rag", "arguments": {"query": "x", "foo": 1}},
                                        strict_extra=True)
        self.assertFalse(ok)
        self.assertIn("extra_arg:foo", err)
        # empty-arg tool valid
        ok, err, _ = validate_tool_call({"name": "checkpoint", "arguments": {}})
        self.assertTrue(ok, err)
        # extract_json from prose with earlier junk braces
        obj = extract_json(' tekst {nije json} pa {"name":"rag","arguments":{"query":"x"}} kraj')
        self.assertEqual(obj, {"name": "rag", "arguments": {"query": "x"}})


class TestCLIAndAPI(unittest.TestCase):
    def test_cli(self):
        import subprocess
        env = dict(os.environ, PYTHONPATH=PKG_ROOT)
        # exact
        p = subprocess.run(
            [sys.executable, "-m", "eliza_box.cli", "exact", "--json",
             '{"kind":"pdv","question":"Koliki je PDV (17%) na osnovicu 100 KM?","params":{"base":100}}'],
            capture_output=True, text=True, env=env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertAlmostEqual(json.loads(p.stdout)["answer"], 17.0)
        # tool valid
        p = subprocess.run(
            [sys.executable, "-m", "eliza_box.cli", "tool", "--json",
             '{"name":"sql","arguments":{"query":"select 1"}}', "--expected-tool", "sql"],
            capture_output=True, text=True, env=env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue(json.loads(p.stdout)["valid"])
        # verify
        p = subprocess.run(
            [sys.executable, "-m", "eliza_box.cli", "verify",
             "--answer", "Glavni grad je Sarajevo [abc123].",
             "--contexts-json", json.dumps([{"id": "abc123", "text": "Glavni grad je Sarajevo."}])],
            capture_output=True, text=True, env=env)
        self.assertEqual(p.returncode, 0, p.stderr)
        out = json.loads(p.stdout)
        self.assertEqual(out["final_answer"], "Glavni grad je Sarajevo [abc123].")
        self.assertIn("accepted", out["trace"])
        self.assertEqual(len(out["trace_sha256"]), 64)

    def test_api(self):
        from eliza_box.api import make_server
        srv = make_server("127.0.0.1", 0)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{port}"

        def get(path):
            with urllib.request.urlopen(base + path, timeout=5) as r:
                return r.status, json.loads(r.read().decode())

        def post(path, body):
            req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read().decode())

        try:
            st, h = get("/health")
            self.assertEqual(st, 200)
            self.assertEqual(h["status"], "ok")
            st, v = post("/verify", {"answer": "Glavni grad je Sarajevo [abc123].",
                                     "contexts": [{"id": "abc123", "text": "Glavni grad je Sarajevo."}]})
            self.assertEqual(st, 200)
            self.assertIn("accepted", v["trace"])
            self.assertEqual(v["trace_sha256"], trace_sha256(v["trace"]))
            st, v2 = post("/verify", {"answer": "Glavni grad je Sarajevo.",
                                      "contexts": [{"id": "abc123", "text": "Glavni grad je Sarajevo."}]})
            self.assertEqual(v2["final_answer"], REFUSAL)
            st, e = post("/exact", {"kind": "arith", "question": "x", "params": {"a": 2, "b": 3, "c": 4}})
            self.assertEqual(e["answer"], 10)
            st, tc = post("/tool", {"name": "sql", "arguments": {"query": "x"}, "expected_tool": "sql"})
            self.assertTrue(tc["valid"])
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
