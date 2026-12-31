#!/usr/bin/env python3
"""ELIZA-BOX verifier za RAG odgovore.

Pravila (identicna verify_stage_c.py):
  1) refusal fraze prolaze; ako refusal sadrzi citat -> ukloni citat (refusal_stripped_cite)
  2) odgovor mora imati citat [ID]; bez citata -> "Nema odgovora u tekstu."
  3) citat mora biti u listi dozvoljenih ID-jeva (default: meta['chunk_id'])
  4) grounding: content-word overlap odgovora (bez citata) sa kontekstom >= 0.5,
     inace -> "Nema odgovora u tekstu."
Vraca (final_answer, trace_list); trace_sha256(trace) daje sha256.
"""
import hashlib
import json
import re
import unicodedata

REFUSAL = "Nema odgovora u tekstu."
STOP = set(
    "i u na se da je su za od od sa iz do po o a ali kao šta koji koja koje prema tekstu nije li te toga tome".split()
)


def norm(s):
    s = unicodedata.normalize("NFKD", str(s or ""))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r"\s+", " ", s).strip(" .,!?;:\"'")


def cwords(s):
    return {w for w in re.findall(r"[a-z0-9]+", norm(s)) if len(w) > 2 and w not in STOP}


def is_refusal(nout):
    return ("nema odgovora u tekstu" in nout) or ("nema odgovora" in nout)


def verify(meta, raw, allowed_ids=None):
    """Verifikuj RAG odgovor.

    meta: dict sa chunk_id, text, (opciono kind, answer)
    raw: sirovi odgovor modela
    allowed_ids: lista dozvoljenih ID-jeva (default: [meta['chunk_id']])
    Vraca (final_answer, trace_list).
    """
    cid = meta["chunk_id"]
    token = meta.get("trace_token", cid)
    allowed = set(allowed_ids) if allowed_ids is not None else {cid}
    trace = []
    out = (raw or "").strip()
    nout = norm(out)
    # 1) refusal passes through (citat se skida)
    if is_refusal(nout):
        if re.search(r"\[[^\]]+\]", out):
            out = REFUSAL
            trace.append("refusal_stripped_cite")
        else:
            trace.append("refusal_ok")
        return out, trace
    # 2) citat mora postojati i biti dozvoljen ID
    cites = re.findall(r"\[([^\]]+)\]", out)
    if not cites:
        trace.append("no_cite->refuse")
        return REFUSAL, trace
    # 2b) repair common citation typos (leading zeros / 1-char diff) against allowed IDs
    repaired = False
    for c in list(cites):
        cs = c.strip()
        if cs in allowed:
            continue
        for aid in allowed:
            a = str(aid)
            if cs.lstrip("0") == a.lstrip("0") and cs != "" and len(cs) <= len(a) + 2:
                out = out.replace("[" + c + "]", "[" + a + "]"); repaired = True; break
            if len(cs) == len(a) and sum(x != y for x, y in zip(cs, a)) <= 1:
                out = out.replace("[" + c + "]", "[" + a + "]"); repaired = True; break
    if repaired:
        trace.append("cite_repaired")
        cites = re.findall(r"\[([^\]]+)\]", out)
    if cid not in cites or cid not in allowed:
        trace.append("cite_mismatch->refuse")
        return REFUSAL, trace
    if any(c not in allowed for c in cites):
        trace.append("cite_not_allowed->refuse")
        return REFUSAL, trace
    # 3) grounding: content words odgovora moraju biti pokriveni kontekstom
    ans_body = re.sub(r"\[[^\]]+\]", " ", out)
    aw = cwords(ans_body)
    cw = cwords(meta["text"])
    if aw:
        ov = len(aw & cw) / len(aw)
        trace.append(f"ground_ov={ov:.2f}")
        if ov < 0.5:
            trace.append("ungrounded->refuse")
            return REFUSAL, trace
    trace.append("accepted")
    return out, trace


def trace_sha256(trace):
    return hashlib.sha256(json.dumps(trace, ensure_ascii=False).encode()).hexdigest()


def verify_detail(meta, raw, allowed_ids=None):
    final, trace = verify(meta, raw, allowed_ids)
    return {"final_answer": final, "trace": trace, "trace_sha256": trace_sha256(trace)}


def load_contexts(contexts, default_id="ctx0"):
    """Normalizuje contexts u listu dictova {id, text}.

    Prihvata: listu stringova, listu {"id","text"} dictova, dict id->text,
    ili jedan string (jedan kontekst sa default_id).
    """
    if contexts is None:
        return []
    if isinstance(contexts, str):
        return [{"id": default_id, "text": contexts}]
    if isinstance(contexts, dict):
        if "text" in contexts and "id" in contexts:
            return [{"id": str(contexts["id"]), "text": str(contexts["text"])}]
        return [{"id": str(k), "text": str(v)} for k, v in contexts.items()]
    out = []
    for i, c in enumerate(contexts):
        if isinstance(c, str):
            out.append({"id": default_id if len(contexts) == 1 else f"ctx{i}", "text": c})
        elif isinstance(c, dict):
            out.append({"id": str(c.get("id", default_id if len(contexts) == 1 else f"ctx{i}")),
                        "text": str(c.get("text", ""))})
        else:
            out.append({"id": f"ctx{i}", "text": str(c)})
    return out
