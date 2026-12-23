"""
phase2.py  -  Phase 2 of the variable-size CALM plan: the context-blind gap.

CALM's autoencoder sees each 4-token chunk alone, so the same tokens always get
exactly the same vector and the same storage cost, wherever they appear. A
language model, which sees the context, finds a rare name or number far easier
the second time. The difference is room a context-aware autoencoder could save.

Part A (controlled): 60 texts, each with one made-up name, number or ID that
appears twice with filler sentences in between. Surprisal per token is measured
on the first and the second appearance. The autoencoder check confirms that
identical chunks really get identical vectors.

Part B (natural): in the Phase 1b data (WikiText validation, CNN), find chunks
whose 4 tokens already appeared earlier in the same document, and compare their
surprisal with the first time.

Run:  python phase2.py      Outputs: phase2_report.txt, phase2_pairs.csv
"""

import argparse
import csv
import os
import random
import statistics as st
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_calm  # noqa: E402

REPORT = "phase2_report.txt"
PAIRS = "phase2_pairs.csv"

FIRST = [
    "The report was written by {X}, who had worked on the project for years.",
    "Last spring the committee received a letter signed by {X}.",
    "According to the records, the shipment was labelled {X} when it left the port.",
    "The first measurement, taken early in the morning, came out at {X}.",
    "Few people in the village had heard of {X} before the meeting.",
]
FILLER = [
    "The weather had been cold for most of the week, and the roads were quiet.",
    "Several people arrived late because the train was delayed by almost an hour.",
    "Nobody was sure what would happen next, so the discussion went on for a while.",
    "In the meantime, the staff prepared the room and handed out copies of the agenda.",
    "Most of the questions were about the budget and the timetable for the next stage.",
    "After a short break, the group moved on to the second part of the programme.",
]
SECOND = [
    "When the chair asked who was responsible, everyone pointed to {X}.",
    "The final version of the document still mentioned {X} on the first page.",
    "Later that day, a second message arrived, again referring to {X}.",
    "By the end of the week, everyone in the office was talking about {X}.",
    "The auditors checked the figures twice and confirmed {X} in their summary.",
]

SYL = ["vor", "qua", "zel", "thi", "mur", "dax", "ker", "lon", "bri", "fen", "gol", "rix",
       "sha", "tov", "wen", "yil", "pra", "nek", "osk", "ulm"]


def make_items(rng):
    def name():
        w = lambda n: "".join(rng.choice(SYL) for _ in range(n)).capitalize()
        return f"{w(2)} {w(3)}"

    def number():
        return f"{rng.randint(1, 9)}.{rng.randint(10**6, 10**7 - 1)}"

    def ident():
        L = "ABCDEFGHJKLMNPQRSTUVWXYZ"
        return f"{rng.choice(L)}{rng.choice(L)}-{rng.randint(10000, 99999)}-{rng.choice(L)}"

    items = []
    for kind, gen in (("name", name), ("number", number), ("id", ident)):
        for _ in range(20):
            x = gen()
            n_fill = rng.randint(1, 3)
            text = " ".join([rng.choice(FIRST).format(X=x)] + rng.sample(FILLER, n_fill) +
                            [rng.choice(SECOND).format(X=x)])
            items.append({"kind": kind, "x": x, "text": text, "filler_sentences": n_fill})
    return items


@torch.no_grad()
def token_surprisal(lm, ids):
    x = torch.cat([torch.tensor([128000]), torch.tensor(ids)]).unsqueeze(0)
    logp = torch.log_softmax(lm(x).logits.float(), -1)[0, :-1]
    return (-logp.gather(-1, x[0, 1:, None]).squeeze(1) / np.log(2)).numpy()


def span_tokens(offsets, a, b):
    return [i for i, (s, e) in enumerate(offsets) if s < b and e > a and e > s]


def part_a(tok, ae, lm, say):
    rng = random.Random(0)
    items = make_items(rng)
    rows = []
    for it in items:
        text, x = it["text"], it["x"]
        a1 = text.index(x)
        a2 = text.index(x, a1 + len(x))
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        surp = token_surprisal(lm, enc.input_ids)
        t1 = span_tokens(enc.offset_mapping, a1, a1 + len(x))
        t2 = span_tokens(enc.offset_mapping, a2, a2 + len(x))
        rows.append({**it, "tokens": len(t1),
                     "first_bits_per_token": float(surp[t1].mean()),
                     "second_bits_per_token": float(surp[t2].mean()),
                     "first_total_bits": float(surp[t1].sum()),
                     "second_total_bits": float(surp[t2].sum())})

    # Autoencoder: the same 4 tokens give the same vector, whatever came before.
    sample = tok(" " + items[0]["x"] + " was here", add_special_tokens=False).input_ids[:4]
    ch = torch.tensor([sample, sample])
    m, _ = probe_calm.encode(ae, ch)
    same = torch.equal(m[0], m[1])

    with open(PAIRS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    say("PART A - controlled texts (60: 20 names, 20 numbers, 20 IDs, each appearing twice)\n")
    say(f"{'kind':<8} {'n':>3} {'tokens':>7} {'1st bits/tok':>13} {'2nd bits/tok':>13} {'drop':>6} {'easier 2nd':>11}")
    for kind in ("name", "number", "id", "all"):
        rs = [r for r in rows if kind == "all" or r["kind"] == kind]
        f1 = st.mean(r["first_bits_per_token"] for r in rs)
        f2 = st.mean(r["second_bits_per_token"] for r in rs)
        share = sum(r["second_bits_per_token"] < r["first_bits_per_token"] for r in rs) / len(rs)
        tk = st.mean(r["tokens"] for r in rs)
        say(f"{kind:<8} {len(rs):>3} {tk:>7.1f} {f1:>13.2f} {f2:>13.2f} {1 - f2 / f1:>6.0%} {share:>11.0%}")
    tot1 = sum(r["first_total_bits"] for r in rows)
    tot2 = sum(r["second_total_bits"] for r in rows)
    say(f"\nAcross all 60, the second appearance needs {tot2:.0f} bits in total against {tot1:.0f} the first time "
        f"({1 - tot2 / tot1:.0%} less).")
    say(f"Autoencoder check: identical 4-token chunks give identical vectors: {same}. "
        "So CALM spends exactly the same room on both appearances.\n")
    return rows


def part_b(say):
    path = "confirm_results.csv"
    if not os.path.exists(path):
        say("PART B skipped: confirm_results.csv not found (run confirm.py first).")
        return
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    first_seen, pairs = {}, []
    for r in rows:
        key = (r["doc"], r["chunk_text"])
        if key in first_seen:
            pairs.append((first_seen[key], r))
        else:
            first_seen[key] = r
    n = len(rows)
    say("PART B - natural repeats in fresh text (WikiText validation + CNN, from Phase 1b)\n")
    say(f"{len(pairs)} of {n} chunks ({len(pairs) / n:.1%}) repeat a 4-token chunk seen earlier in the same document.")
    if not pairs:
        return
    uni_med = np.median([float(r["unigram_bits"]) for r in rows])

    def line(label, ps):
        if len(ps) < 5:
            say(f"  {label:<34} n={len(ps)} (too few)")
            return
        a = np.array([float(p[0]["surprisal_bits"]) for p in ps])
        b = np.array([float(p[1]["surprisal_bits"]) for p in ps])
        say(f"  {label:<34} n={len(ps):>4}  first {a.mean():.2f}  repeat {b.mean():.2f} bits/token  "
            f"({1 - b.mean() / a.mean():.0%} less, easier in {np.mean(b < a):.0%})")

    line("all repeats", pairs)
    line("rare-token repeats (names etc.)", [p for p in pairs if float(p[0]["unigram_bits"]) > uni_med])
    line("common-token repeats", [p for p in pairs if float(p[0]["unigram_bits"]) <= uni_med])
    ex = sorted(pairs, key=lambda p: float(p[1]["surprisal_bits"]) - float(p[0]["surprisal_bits"]))[:8]
    say("\n  Biggest drops:")
    for a, b in ex:
        say(f"    {a['chunk_text']!r:<28} {float(a['surprisal_bits']):5.2f} -> {float(b['surprisal_bits']):5.2f} bits/token")
    say("\n  Note: only repeats that land on the same 4-token boundaries are found, so this undercounts real repetition.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ae", default="cccczshao/CALM-Autoencoder")
    p.add_argument("--lm", default="unsloth/Llama-3.2-1B")
    args = p.parse_args()
    lines = []
    say = lambda x="": (print(x, flush=True), lines.append(x))
    tok, ae = probe_calm.load_autoencoder(argparse.Namespace(calm_repo="calm", ae=args.ae, device="cpu"))
    from transformers import AutoModelForCausalLM
    lm = AutoModelForCausalLM.from_pretrained(args.lm, torch_dtype=torch.float32).eval()
    say("Phase 2 report - the context-blind gap\n")
    part_a(tok, ae, lm, say)
    part_b(say)
    open(REPORT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"\nWrote {REPORT} and {PAIRS}")


if __name__ == "__main__":
    main()
