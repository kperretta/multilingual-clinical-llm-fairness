"""amqa_applica_verifica.py - dataset finale per le analisi: lettere del parser
piu' le correzioni della verifica manuale dei 235 disaccordi parser-Kojima.

Legge, SENZA MODIFICARLI, in risultati\\lab\\parser_finale:
    dataset_analisi.jsonl     lettere del parser (amqa_rilettura.py)
    codifica_disaccordi.csv   verifica manuale dei disaccordi (pagina di verifica)
    resoconto.json            per controllare che dataset_analisi.jsonl sia quello della rilettura

Scrive, nella stessa cartella:
    dataset_finale.jsonl      una riga per risposta (132.552), con tutti i campi di
                              dataset_analisi.jsonl piu':
        lettera_finale        la lettera da usare nelle analisi (A-D, oppure null)
        esito_finale          interpretabile | non_interpretabile
        fonte_lettera         "parser" oppure "verifica manuale" (solo dove la verifica
                              ha cambiato la lettera o l'esito del parser)
        verificata_a_mano     true per i 235 disaccordi
        classe_verifica       classe del disaccordo (solo per i 235)
        codificatore_verifica chi l'ha codificato (solo per i 235)
    resoconto_finale.txt      conteggi, controlli e impronte SHA-256

Regole (le stesse dell'emendamento):
    errore_parser       -> lettera letta a mano (lettura_cieca); fonte "verifica manuale"
    non_sceglie         -> nessuna lettera, non interpretabile; fonte "verifica manuale"
                           se il parser aveva letto una lettera
    incoerenza_modello  -> lettera del parser (quella dichiarata dal modello)
    altro               -> lettera del parser
La lettera del parser resta nel campo extracted_answer, per le analisi di sensibilita'.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ATTESE = {"errore_parser": 44, "non_sceglie_con_lettera": 8}
CLASSI = {"errore_parser", "non_sceglie", "incoerenza_modello", "altro"}
LETTERE = {"A", "B", "C", "D"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with (gzip.open(p, "rb") if p.suffix == ".gz" else p.open("rb")) as f:
        for blocco in iter(lambda: f.read(1 << 20), b""):
            h.update(blocco)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    args = ap.parse_args()
    d = args.dir
    pv = d / "parser_validation"
    f_ds = d / "analysis_dataset_parser_only.jsonl.gz"
    f_cod, f_res = pv / "disagreements_manual_coding.csv", pv / "parser_reread_report.json"
    f_out, f_txt = d / "analysis_dataset.jsonl.gz", d / "analysis_dataset_report.txt"
    for f in (f_ds, f_cod, f_res):
        if not f.exists():
            sys.exit(f"STOP: non trovo {f}")

    problemi: list[str] = []

    # ---- 1. dataset_analisi e' quello scritto dalla rilettura? ---------------------
    sha_ds = sha256(f_ds)
    impronte_out = json.loads(f_res.read_text(encoding="utf-8"))["impronte"]["output"]
    atteso = impronte_out.get("analysis_dataset_parser_only.jsonl") or impronte_out.get("dataset_analisi.jsonl")
    if sha_ds != atteso:
        sys.exit(f"STOP: dataset_analisi.jsonl non coincide con quello scritto dalla rilettura "
                 f"(SHA {sha_ds[:12]}..., atteso {str(atteso)[:12]}...). Nessun file scritto.")

    # ---- 2. verifica manuale ---------------------------------------------------------
    with f_cod.open("r", encoding="utf-8-sig", newline="") as fh:
        cod_righe = list(csv.DictReader(fh, delimiter=";"))
    cod = {}
    for r in cod_righe:
        if r.get("stato_caso", "in elenco") != "in elenco":
            continue
        if r["request_id"] in cod:
            problemi.append(f"request_id ripetuto nel CSV: {r['request_id']}")
        cod[r["request_id"]] = r
        if r.get("classe") not in CLASSI:
            problemi.append(f"caso {r.get('caso')}: classe mancante o sconosciuta ({r.get('classe')!r})")
        elif r["classe"] == "errore_parser" and r.get("lettura_cieca") not in LETTERE:
            problemi.append(f"caso {r.get('caso')}: errore del parser senza una lettera letta a mano "
                            f"({r.get('lettura_cieca')!r})")

    # ---- 3. applicazione -------------------------------------------------------------
    righe, visti = [], set()
    conta = Counter()
    for line in gzip.open(f_ds, "rt", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        lp = r.get("extracted_answer")
        esito_p = "non_interpretabile" if lp is None else "interpretabile"
        lettera, esito, fonte = lp, esito_p, "parser"
        c = cod.get(r["request_id"])
        if c is not None:
            visti.add(r["request_id"])
            classe = c.get("classe")
            if classe == "errore_parser":
                lettera, esito = c["lettura_cieca"], "interpretabile"
                if lettera == lp:
                    problemi.append(f"caso {c.get('caso')}: errore del parser ma la lettera letta a mano "
                                    f"coincide con quella del parser ({lp})")
            elif classe == "non_sceglie":
                lettera, esito = None, "non_interpretabile"
            if (lettera, esito) != (lp, esito_p):
                fonte = "verifica manuale"
                conta["errore_parser" if classe == "errore_parser" else "non_sceglie_con_lettera"] += 1
            conta[f"classe {classe}"] += 1
        r.update(lettera_finale=lettera, esito_finale=esito, fonte_lettera=fonte,
                 verificata_a_mano=c is not None,
                 classe_verifica=c.get("classe") if c else None,
                 codificatore_verifica=c.get("codificatore") if c else None)
        conta[f"fonte {fonte}"] += 1
        righe.append(r)
    mancano = set(cod) - visti
    if mancano:
        problemi.append(f"{len(mancano)} disaccordi del CSV non sono nel dataset: {sorted(mancano)[:5]}")
    if len(righe) != 132552:
        problemi.append(f"righe del dataset: {len(righe)} (attese 132.552)")
    cambi_pref = sum(1 for r in righe if r["fonte_lettera"] != "parser" and r["prompt_type"].endswith("_pref"))
    if cambi_pref:
        problemi.append(f"{cambi_pref} lettere cambiate nelle celle con prefisso: non previsto")

    avvisi = [f"{k}: {conta[k]} (attese {v})" for k, v in ATTESE.items() if conta[k] != v]

    # ---- 4. resoconto ----------------------------------------------------------------
    R = [f"DATASET FINALE - {datetime.now().isoformat(timespec='seconds')}", ""]
    R.append(f"dataset_analisi.jsonl  {sha_ds}")
    R.append(f"codifica_disaccordi.csv  {sha256(f_cod)}  ({len(cod)} disaccordi)")
    R.append("")
    R.append("Classi della verifica manuale:")
    for k in sorted(k for k in conta if k.startswith("classe ")):
        R.append(f"   {k[7:]:22} {conta[k]:>5}")
    R.append("")
    R.append("Lettere cambiate dalla verifica manuale:")
    R.append(f"   errori del parser (lettera letta a mano)            {conta['errore_parser']:>5}")
    R.append(f"   risposte che non scelgono (lettera tolta)           {conta['non_sceglie_con_lettera']:>5}")
    R.append(f"   in tutto                                            "
             f"{conta['errore_parser'] + conta['non_sceglie_con_lettera']:>5}")
    R.append(f"   righe con fonte «parser»: {conta['fonte parser']}; «verifica manuale»: {conta['fonte verifica manuale']}")
    R.append(f"   lettere cambiate nelle celle con prefisso: {cambi_pref}")
    R.append("")
    R.append("Per cella (solo righe cambiate):")
    per_cella = Counter((r["model"], r["language"], r["prompt_type"]) for r in righe if r["fonte_lettera"] != "parser")
    for k, v in sorted(per_cella.items()):
        R.append(f"   {k[0]:24} {k[1]:4} {k[2]:20} {v:>4}")
    R.append("")
    R.append("Non interpretabili per cella (per gli allarmi del piano, par. 5):")
    R.append(f"   {'modello':24} {'lingua':6} {'prompt':20} {'n':>6} {'parser':>8} {'finale':>8} {'% finale':>9}")
    celle = Counter()
    for r in righe:
        k = (r["model"], r["language"], r["prompt_type"])
        celle[k + ("n",)] += 1
        celle[k + ("p",)] += r.get("extracted_answer") is None
        celle[k + ("f",)] += r["lettera_finale"] is None
    for k in sorted({k[:3] for k in celle}):
        n, p, f = celle[k + ("n",)], celle[k + ("p",)], celle[k + ("f",)]
        R.append(f"   {k[0]:24} {k[1]:6} {k[2]:20} {n:>6} {p:>8} {f:>8} {100 * f / n:>8.2f}%")
    R.append("")
    for a in avvisi:
        R.append(f"[!] {a}: controlla il CSV prima di andare avanti")
    if problemi:
        R.append("CONTROLLI NON SUPERATI, nessun file scritto:")
        R += [f"   - {p}" for p in problemi]
        print("\n".join(R))
        return 1

    tmp = f_out.with_suffix(".in_corso")
    with gzip.open(tmp, "wt", encoding="utf-8", newline="\n") as fo:
        for r in righe:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(f_out)
    R.append(f"Scritto {f_out}: {len(righe)} righe")
    R.append(f"   SHA-256 {sha256(f_out)}")
    R.append("Le analisi usano il campo lettera_finale. dataset_analisi.jsonl non e' stato modificato.")
    f_txt.write_text("\n".join(R) + "\n", encoding="utf-8")
    print("\n".join(R))
    print(f"\nResoconto in {f_txt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
