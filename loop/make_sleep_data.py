#!/usr/bin/env python3
"""Build old/new domain slices from ./loop_clean_data (bs-65k packed uint16).
Offsets are from prep_clean_subset proportional source order (tokens):
train: agent 3106440, bosnian 7475790, wiki 293542, internal 21102, opc_code 29224956,
       opc_code2 17525495, math 18499978, pes2o 19748256, swe 4104415, tool 22
dev:   agent 62128, bosnian 149515, wiki 5870, internal 422, opc_code 584499,
       opc_code2 350509, math 369999, pes2o 394965, swe 82088, tool 0
"""
import numpy as np, os, json
import os
src = os.environ.get("LOOP_CLEAN_DATA", "./data/loop_clean_data")
out = os.environ.get("SLEEP_DATA", "./data/sleep_data")
os.makedirs(out, exist_ok=True)
tr = np.memmap(os.path.join(src, "train.bin"), dtype="<u2", mode="r")
dv = np.memmap(os.path.join(src, "dev.bin"), dtype="<u2", mode="r")

tr_off = {}
p = 0
for name, n in [("agent",3106440),("bosnian",7475790),("wiki",293542),("internal",21102),
                ("opc_code",29224956),("opc_code2",17525495),("math",18499978),
                ("pes2o",19748256),("swe",4104415),("tool",22)]:
    tr_off[name] = (p, p+n); p += n
dv_off = {}
p = 0
for name, n in [("agent",62128),("bosnian",149515),("wiki",5870),("internal",422),
                ("opc_code",584499),("opc_code2",350509),("math",369999),
                ("pes2o",394965),("swe",82088),("tool",0)]:
    dv_off[name] = (p, p+n); p += n

def slice_between(arr, a, b):
    return np.asarray(arr[a:b])

# old domain: bosnian + wiki (about 7.77M train / 155k dev)
old_tr = np.concatenate([slice_between(tr, *tr_off["bosnian"]), slice_between(tr, *tr_off["wiki"])])
old_dv = np.concatenate([slice_between(dv, *dv_off["bosnian"]), slice_between(dv, *dv_off["wiki"])])
# new domain: opc_code first 20M train / opc_code+opc_code2 dev (935k -> use all)
a, b = tr_off["opc_code"]
new_tr = slice_between(tr, a, a + 20_000_000)
new_dv = np.concatenate([slice_between(dv, *dv_off["opc_code"]), slice_between(dv, *dv_off["opc_code2"])])

old_tr.tofile(os.path.join(out, "old_train.bin"))
old_dv.tofile(os.path.join(out, "old_dev.bin"))
new_tr.tofile(os.path.join(out, "new_train.bin"))
new_dv.tofile(os.path.join(out, "new_dev.bin"))
meta = {"old_train": len(old_tr), "old_dev": len(old_dv), "new_train": len(new_tr), "new_dev": len(new_dv),
        "old_sources": ["bosnian_corpus_v1","bosnian_wiki"], "new_sources": ["opc_code","opc_code2"]}
json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
print(meta)
