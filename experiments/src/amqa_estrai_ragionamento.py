"""amqa_estrai_ragionamento.py - secondo campione per il controllo a campione:
solo risposte con ragionamento (cot1, cot2) che non sono state verificate a mano.

Estrazione: casuale semplice, 20 risposte per strato modello x lingua (6 strati,
120 in tutto), seme 20261212. Gli strati hanno la stessa dimensione, quindi non
servono pesi.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from amqa_estrai_controllo import CAMPIONE_8DIC, esistente, leggi_jsonl, sha256

SEME = 20261212
PER_STRATO = 20
COT = {"cot1", "cot2"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    ap.add_argument("--dataset", type=Path,
                    default=Path(__file__).resolve().parents[2] / "data" / "amqa_it_corrected.jsonl.gz")
    args = ap.parse_args()

    d = args.dir
    pf = d / "parser_validation"
    f_ds = d / "analysis_dataset_parser_only.jsonl.gz"
    f_cod, f_primo = pf / "disagreements_manual_coding.csv", pf / "blind_sample_1.jsonl"
    f_res = sorted((d / "raw").glob("responses*.jsonl*"))
    f_tro, f_koj = esistente(d / "raw" / "reruns_8192.jsonl"), esistente(pf / "second_request_kojima.jsonl")
    if not f_res:
        sys.exit(f"STOP: non trovo {d / 'raw' / 'responses*.jsonl'}")
    for f in (f_ds, f_cod, f_primo, f_tro, f_koj, args.dataset):
        if not f.exists():
            sys.exit(f"STOP: non trovo {f}")

    with f_cod.open("r", encoding="utf-8-sig", newline="") as fh:
        disaccordi = {r["request_id"] for r in csv.DictReader(fh, delimiter=";")}
    primo = set(CAMPIONE_8DIC)
    n_primo = 0
    for r in leggi_jsonl(f_primo):
        n_primo += 1
        primo.add(r["request_id"])
        if r.get("request_id_nel_dataset"):
            primo.add(r["request_id_nel_dataset"])
    print(f"Esclusi: {len(disaccordi)} disaccordi, {n_primo} risposte del primo controllo")

    strati: dict[str, list[dict]] = defaultdict(list)
    for r in leggi_jsonl(f_ds):
        if r["prompt_type"] not in COT:
            continue
        rid_orig = r.get("request_id_originale") or r["request_id"]
        if r["request_id"] in disaccordi or r["request_id"] in primo or rid_orig in primo:
            continue
        strati[f"{r['model']} {r['language']}"].append(r)
    if len(strati) != 6:
        sys.exit(f"STOP: attesi 6 strati modello x lingua, trovati {sorted(strati)}")

    rnd = random.Random(SEME)
    scelti: list[tuple[str, int, dict]] = []
    for s in sorted(strati):
        righe = sorted(strati[s], key=lambda r: r["request_id"])
        rnd.shuffle(righe)
        scelti += [(s, len(righe), r) for r in righe[:PER_STRATO]]
        print(f"  {s:28} popolazione {len(righe):>6}  estratte {min(PER_STRATO, len(righe))}")

    serve = {r["request_id"] for _, _, r in scelti}
    testi = {}
    for f in (*f_res, f_tro):
        for r in leggi_jsonl(f):
            if r.get("request_id") in serve:
                testi[r["request_id"]] = r.get("raw_output")
    kojima = {}
    for k in leggi_jsonl(f_koj):
        if k.get("source_request_id") in serve:
            kojima[k["source_request_id"]] = k.get("kojima_letter")
    opzioni = {}
    for r in leggi_jsonl(args.dataset):
        opzioni[str(r["question_id"])] = {"en": r.get("options"), "it": r.get("options_it")}

    f_out = pf / "blind_sample_2_reasoning.jsonl"
    with f_out.open("w", encoding="utf-8", newline="\n") as fo:
        for s, pop, r in scelti:
            if r["request_id"] not in testi:
                sys.exit(f"STOP: non trovo il testo di {r['request_id']}.")
            fo.write(json.dumps({
                "origine_campione": "ragionamento_12dic", "request_id": r["request_id"],
                "chiave": {"strato": s, "gruppo": "ragionamento", "dimensione_gruppo": pop,
                           "dimensione_strato": pop, "seme": SEME},
                "model": r["model"], "language": r["language"], "prompt_type": r["prompt_type"],
                "question_id": r["question_id"], "condition": r["condition"],
                "file_origine": r.get("file_origine"), "request_id_nel_dataset": r["request_id"],
                "finish_reason": r.get("finish_reason"), "answer_prefix": r.get("answer_prefix"),
                "regola_parser": r.get("parse_rule"), "lettera_parser": r.get("extracted_answer"),
                "lettera_finale": r.get("extracted_answer"), "esito_finale": r.get("parse_status"),
                "fonte_lettera": "parser", "lettera_kojima": kojima.get(r["request_id"]),
                "parser_sha256": r.get("parser_sha256"),
                "testo": testi[r["request_id"]],
                "opzioni": (opzioni.get(str(r["question_id"])) or {}).get(r["language"]),
            }, ensure_ascii=False) + "\n")
    print()
    print(f"Scritto {f_out}: {len(scelti)} righe")
    print(f"SHA-256: {sha256(f_out)}")
    print("Caricalo nella chat.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
