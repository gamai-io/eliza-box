#!/usr/bin/env python3
"""Build Bosnian packed uint16 train/dev for Schleife looped model (BPE 4096 + EOS)."""
import argparse, hashlib, json, os, zipfile, re, time
import numpy as np
from tokenizers import Tokenizer, models, decoders, pre_tokenizers, trainers
EOS="<|eos|>"
def norm(s): return re.sub(r"\s+"," ",s).strip()
def iter_chunks(zip_path):
    z=zipfile.ZipFile(zip_path)
    names=[n for n in z.namelist() if "/corpus/genres/" in n and n.endswith(".txt")]
    for n in sorted(names):
        with z.open(n) as f:
            buf=[]; blen=0
            for line in f:
                s=line.decode("utf-8","ignore").strip()
                if not s:
                    if buf: yield "\n".join(buf); buf=[]; blen=0
                    continue
                buf.append(s); blen+=len(s)+1
                if blen>=800:
                    yield "\n".join(buf); buf=[]; blen=0
            if buf: yield "\n".join(buf)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--zip", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--tok-docs", type=int, default=30000)
    ap.add_argument("--max-train-tokens", type=int, default=100_000_000)
    ap.add_argument("--max-dev-tokens", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=17)
    a=ap.parse_args(); os.makedirs(a.out,exist_ok=True); t0=time.time()
    # collect sampler docs & tokenize
    sample=[]; docs=[]; nchars=0
    # First pass: gather sample docs up to tok_docs (shuffled deterministically by streaming)
    rng=np.random.default_rng(a.seed); seen=0
    for s in iter_chunks(a.zip):
        if not s.strip(): continue
        seen+=1
        if len(sample)<a.tok_docs:
            sample.append(s)
        if seen>=a.tok_docs and len(docs)==0:
            break
    print("sampler docs", len(sample), flush=True)
    tok=Tokenizer(models.BPE()); tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False); tok.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(vocab_size=a.vocab, special_tokens=[EOS], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(sample, trainer=trainer); tok.save(os.path.join(a.out,"tokenizer.json"))
    eos=tok.token_to_id(EOS); print("vocab",tok.get_vocab_size(),"eos",eos,flush=True)
    # second pass encode all docs until token budgets met; deterministic doc-level 99/1 split
    tr_ids=[]; dv_ids=[]; trn=0; dvn=0; ntr=0; ndv=0
    batch=[]; batch_kind=[]
    def flush():
        nonlocal tr_ids,dv_ids,trn,dvn,ntr,ndv
        if not batch: return
        encs=tok.encode_batch(batch)
        for kind,e in zip(batch_kind,encs):
            arr=np.asarray(e.ids+[eos],dtype=np.uint16)
            if kind==0: tr_ids.append(arr); trn+=len(arr); ntr+=1
            else: dv_ids.append(arr); dvn+=len(arr); ndv+=1
        batch.clear(); batch_kind.clear()
    for s in iter_chunks(a.zip):
        if not s.strip(): continue
        h=int(hashlib.sha1(s.encode("utf-8","ignore")).hexdigest()[:8],16)%100
        kind=1 if h<1 else 0
        if kind==0 and trn>=a.max_train_tokens: continue
        if kind==1 and dvn>=a.max_dev_tokens: continue
        batch.append(s); batch_kind.append(kind)
        if len(batch)>=2000: flush()
        if trn>=a.max_train_tokens and dvn>=a.max_dev_tokens: break
    flush()
    np.concatenate(tr_ids).tofile(os.path.join(a.out,"train.bin")) if tr_ids else open(os.path.join(a.out,"train.bin"),"wb").close()
    np.concatenate(dv_ids).tofile(os.path.join(a.out,"dev.bin")) if dv_ids else open(os.path.join(a.out,"dev.bin"),"wb").close()
    meta={"vocab":tok.get_vocab_size(),"eos_id":eos,"seed":a.seed,"source":"bosnian_corpus_v1 genres","train":{"stories":ntr,"tokens":trn},"dev":{"stories":ndv,"tokens":dvn},"elapsed_s":round(time.time()-t0,1)}
    json.dump(meta,open(os.path.join(a.out,"meta.json"),"w"),ensure_ascii=False,indent=1)
    print(json.dumps(meta),flush=True)
if __name__=="__main__": main()
