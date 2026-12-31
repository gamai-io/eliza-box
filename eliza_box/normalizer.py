#!/usr/bin/env python3
"""Bosnian deterministic normalizer + ELIZA-style rule matcher (fallback layer)."""
import re
import unicodedata
import json

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None


def strip_diacritics(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def normalize(s):
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = strip_diacritics(s)
    s = re.sub(r"[^a-z0-9čćžšđ\-\?\!\.\,\:\s]", "", s)
    return s.strip()


def load_rules(path):
    if yaml is None:
        raise RuntimeError("pyyaml missing")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def match_rule(text, script, state=None):
    """Deterministic keyword-rank match. Returns (rule_name, response, matched) or fallback."""
    norm = normalize(text)
    best = None
    for rule in script["rules"]:
        for kw in rule["keywords"]:
            if normalize(kw) in norm:
                rank = rule.get("rank", 0)
                if best is None or rank > best[0]:
                    best = (rank, rule)
    if best is None:
        fb = script.get("fallback", {})
        resps = fb.get("responses", ["Nisam siguran."])
        r = resps[(state or {}).get("fallback_i", 0) % len(resps)]
        if state is not None:
            state["fallback_i"] = (state or {}).get("fallback_i", 0) + 1
        return ("FALLBACK", r, False)
    rule = best[1]
    resps = rule["responses"]
    i = (state or {}).get(rule["name"], 0) % len(resps)
    if state is not None:
        state[rule["name"]] = i + 1
    return (rule["name"], resps[i], True)


if __name__ == "__main__":
    import sys

    script = load_rules(sys.argv[1] if len(sys.argv) > 1 else "eliza_bs.yaml")
    for line in sys.stdin:
        line = line.strip()
        if line:
            print(json.dumps({"in": line, "match": match_rule(line, script, {})}, ensure_ascii=False))
