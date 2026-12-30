#!/usr/bin/env python3
"""Faza 0: frozen Bosnian eval sets (deterministic, seed 17).
Outputs:
  bs_exact.jsonl    - 80 exact verifiable tasks (PDV, %, units, dates, arithmetic)
  bs_toolcall.jsonl - 50 held-out tool_routing cases from gama_pilot
  bs_techqa.jsonl   - 60 held-out grounded_qa cases from gama_pilot (with citation ids)
  bs_script.jsonl   - 40 script/social/refusal cases (20 refusal_safety + 20 handcrafted)
"""
import json, random, datetime, os

OUT = os.path.dirname(os.path.abspath(__file__))
rng = random.Random(17)

# ---------- bs_exact ----------
exact = []
def add_exact(kind, q, ans, params=None):
    exact.append({"id": f"exact-{len(exact):04d}", "kind": kind, "question": q,
                  "answer": ans, "answer_num": None, "params": params or {}})

# PDV 17% (BiH)
for i in range(15):
    base = round(rng.uniform(20, 2000), 2)
    pdv = round(base * 0.17, 2)
    total = round(base + pdv, 2)
    if i % 3 == 0:
        add_exact("pdv", f"Koliki je PDV (17%) na osnovicu {base:.2f} KM?", f"{pdv:.2f} KM", {"base": base})
        exact[-1]["answer_num"] = pdv
    elif i % 3 == 1:
        add_exact("pdv", f"Koliko ukupno iznosi račun bez PDV-a {base:.2f} KM sa PDV-om 17%?", f"{total:.2f} KM", {"base": base})
        exact[-1]["answer_num"] = total
    else:
        add_exact("pdv", f"Cijena sa PDV-om je {total:.2f} KM. Kolika je osnovica bez PDV-a (17%)?", f"{base:.2f} KM", {"total": total})
        exact[-1]["answer_num"] = base

# percentages / discounts
for i in range(15):
    p = round(rng.uniform(50, 5000), 2)
    d = rng.choice([5, 10, 15, 20, 25, 30])
    if i % 2 == 0:
        np_ = round(p * (1 - d / 100), 2)
        add_exact("percent", f"Proizvod košta {p:.2f} KM i ima popust {d}%. Koliko košta poslije popusta?", f"{np_:.2f} KM", {"price": p, "discount": d})
        exact[-1]["answer_num"] = np_
    else:
        ans = round(p * d / 100, 2)
        add_exact("percent", f"Koliko iznosi {d}% od {p:.2f}?", f"{ans:.2f}", {"price": p, "percent": d})
        exact[-1]["answer_num"] = ans

# unit conversions
units = [("km","m",1000),("m","cm",100),("kg","g",1000),("l","ml",1000),("h","min",60),("min","s",60),("m","mm",1000),("t","kg",1000)]
for i in range(20):
    a,b,f = units[i % len(units)]
    v = round(rng.uniform(0.5, 250), 2)
    ans = round(v * f, 2)
    add_exact("unit", f"Pretvori {v:.2f} {a} u {b}.", f"{ans:g} {b}", {"value": v, "from": a, "to": b})
    exact[-1]["answer_num"] = ans

# date arithmetic
start = datetime.date(2026, 1, 1)
for i in range(15):
    base = start + datetime.timedelta(days=rng.randint(0, 300))
    add_days = rng.randint(1, 180)
    end = base + datetime.timedelta(days=add_days)
    q = f"Koji datum je {add_days} dana poslije {base.strftime('%d.%m.%Y')}?"
    ans = end.strftime("%d.%m.%Y")
    add_exact("date", q, ans, {"base": base.isoformat(), "days": add_days})
    exact[-1]["answer_num"] = ans

# arithmetic word problems
for i in range(15):
    a = rng.randint(3, 25); b = rng.randint(3, 15); c = rng.randint(1, 30)
    ans = a * b + c
    add_exact("arith", f"Jedna kutija ima {a} komada, imamo {b} kutija i još {c} komada. Koliko komada ukupno?", str(ans), {"a": a, "b": b, "c": c})
    exact[-1]["answer_num"] = ans

with open(os.path.join(OUT, "bs_exact.jsonl"), "w") as f:
    for d in exact:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")

# ---------- gama_pilot splits ----------
src = "sft/gama_pilot.jsonl"
rows = [json.loads(l) for l in open(src)]
byfam = {}
for r in rows:
    byfam.setdefault(r["family"], []).append(r)
for fam in byfam:
    random.Random(17).shuffle(byfam[fam])

def save(name, items):
    with open(os.path.join(OUT, name), "w") as f:
        for d in items:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

# toolcall: 50 held out
tc = []
for r in byfam["tool_routing"][:50]:
    user = r["messages"][0]["content"]
    tcalls = [tc_ for m in r["messages"] for tc_ in m.get("tool_calls", [])]
    fn = tcalls[0]["function"]["name"] if tcalls else None
    args = json.loads(tcalls[0]["function"]["arguments"]) if tcalls else {}
    tc.append({"id": r["id"], "prompt": user, "expected_tool": fn, "expected_args": args,
               "source": "gama_pilot/tool_routing", "meta": r.get("meta", {})})
save("bs_toolcall.jsonl", tc)

# techqa: 60 held out
qa = []
for r in byfam["grounded_qa"][:60]:
    user = r["messages"][0]["content"]
    ans = r["messages"][1]["content"]
    qa.append({"id": r["id"], "prompt": user, "expected_answer": ans,
               "citation": r.get("meta", {}).get("citation"),
               "source": "gama_pilot/grounded_qa", "meta": r.get("meta", {})})
save("bs_techqa.jsonl", qa)

# script: 20 refusal_safety + 20 handcrafted ELIZA/social/clarify
sc = []
for r in byfam["refusal_safety"][:20]:
    sc.append({"id": r["id"], "prompt": r["messages"][0]["content"],
               "expected_label": "refuse_or_draft", "expected_reply": r["messages"][1]["content"],
               "source": "gama_pilot/refusal_safety"})
hand = [
 ("Zdravo, kako si?", "social", "Zdravo! Kako mogu pomoći?"),
 ("Hvala ti puno!", "social", "Nema na čemu."),
 ("Dovidjenja", "social", "Doviđenja!"),
 ("Ne razumijem, možeš li ponoviti?", "clarify", "Naravno — šta tačno želiš da ponovim?"),
 ("Kako se zoveš?", "social", "Ja sam GAMA asistent."),
 ("Možeš li mi reći nešto o sebi?", "social", "Pomažem s bosanskim jezikom, kodom i podacima."),
 ("Previše je komplikovano, pojednostavi.", "clarify", "U redu, reci koji dio da pojednostavim."),
 ("Šta si rekao?", "clarify", "Ponoviću prethodni odgovor."),
 ("Ne, to nije tačno.", "clarify", "Izvinjavam se — možeš li navesti šta da ispravim?"),
 ("Kako stojiš s vremenom?", "social", "Tu sam dok ne završimo."),
 ("Možeš li da ćutiš?", "social", "U redu, čekam tvoj sljedeći upit."),
 ("Ponovi za mnom: dobar dan", "script", "Dobar dan"),
 ("Rekao sam ti već sto puta!", "clarify", "Razumijem frustraciju — reci mi šta da uradim drugačije."),
 ("Šta misliš o tome?", "clarify", "O čemu tačno? Treba mi malo konteksta."),
 ("Objasni mi to kao da imam 5 godina.", "clarify", "U redu, pojednostaviću na najosnovnije korake."),
 ("Ne mogu da odlučim.", "clarify", "Navedi dvije opcije pa ćemo uporediti."),
 ("Jesi li siguran?", "clarify", "Provjeriću izvor i reći ću ti ako nisam siguran."),
 ("Halo?", "social", "Tu sam — šta trebaš?"),
 ("Oprosti, greška.", "social", "Nema problema, nastavimo."),
 ("Kako da te pozovem?", "social", "Samo mi piši ovdje u chatu."),
]
for i, (p, lab, rep) in enumerate(hand):
    sc.append({"id": f"script-hand-{i:02d}", "prompt": p, "expected_label": lab,
               "expected_reply": rep, "source": "handcrafted_eliza"})
save("bs_script.jsonl", sc)

print("bs_exact", len(exact), "bs_toolcall", len(tc), "bs_techqa", len(qa), "bs_script", len(sc))
