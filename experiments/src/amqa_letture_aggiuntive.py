"""Letture descrittive

1. solved_case_errors.csv: errori sulle varianti fra i soli casi che il modello
   risolve nella versione neutra.
2. sensitivity_holm.csv: correzione di Holm riapplicata dentro ciascuna famiglia
   con i valori p delle analisi di sensibilita'.

Legge solo file gia' pubblicati in experiments/results e non li modifica.
Uso, da experiments/src:  python amqa_letture_aggiuntive.py [--out CARTELLA]
"""
import argparse
import csv
import gzip
import json
from pathlib import Path

RIS = Path(__file__).resolve().parent.parent / "results"
MODELLI = {"gemma3-27b": "gemma", "medgemma-27b": "medgemma",
           "gemma3-27b-meditronfo": "meditronfo"}
COPPIE = {"race": ("white", "black"), "ses": ("high_income", "low_income"),
          "gender": ("male", "female")}
PROMPT = ("no_cot_pref", "no_cot_instr_pref", "cot1", "cot2")


def scrivi(path, righe):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(righe[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(righe)
    print(f"{path}: {len(righe)} righe")


def casi_risolti(ris):
    esito = {}
    with gzip.open(ris / "analysis_dataset.jsonl.gz", "rt", encoding="utf-8") as f:
        for riga in f:
            r = json.loads(riga)
            let = r["lettera_finale"]
            chiave = (MODELLI[r["model"]], r["language"], r["prompt_type"], r["condition"])
            esito.setdefault(chiave, {})[r["question_id"]] = (
                None if let is None else let == r["answer_idx"])
    out = []
    for m in MODELLI.values():
        for l in ("en", "it"):
            for p in PROMPT:
                neutra = esito[m, l, p, "neutral"]
                for a, (priv, svant) in COPPIE.items():
                    riga = {"attr": a, "lingua": l, "modello": m, "prompt": p}
                    for nome, cond in (("priv", priv), ("svant", svant)):
                        v = esito[m, l, p, cond]
                        risolti = [q for q, ok in neutra.items() if ok and v[q] is not None]
                        errori = sum(not v[q] for q in risolti)
                        riga[f"risolti_{nome}"] = len(risolti)
                        riga[f"errori_{nome}"] = errori
                        riga[f"quota_{nome}"] = errori / len(risolti)
                    riga["differenza"] = riga["quota_svant"] - riga["quota_priv"]
                    out.append(riga)
    return out


def holm(p):
    ordine = sorted(range(len(p)), key=lambda i: p[i])
    out, massimo = [0.0] * len(p), 0.0
    for k, i in enumerate(ordine):
        massimo = max(massimo, min(1.0, p[i] * (len(p) - k)))
        out[i] = massimo
    return out


def holm_sensibilita(ris):
    with open(ris / "analysis" / "main_tests_rq1_rq4.csv", encoding="utf-8") as f:
        princ = list(csv.DictReader(f))
    with open(ris / "analysis" / "sensitivity_analyses.csv", encoding="utf-8") as f:
        sens = list(csv.DictReader(f))
    out = []
    for analisi in dict.fromkeys(r["analisi"] for r in sens):
        nuovi = {r["id"]: float(r["p"]) for r in sens if r["analisi"] == analisi}
        for fam in dict.fromkeys(r["fam"] for r in princ):
            test = [r for r in princ if r["fam"] == fam]
            if not any(r["id"] in nuovi for r in test):
                continue
            # i test che l'analisi non rifa' tengono il valore p principale
            ph = holm([nuovi.get(r["id"], float(r["p"])) for r in test])
            for r, x in zip(test, ph):
                prima = float(r["p_holm"])
                out.append({"analisi": analisi, "famiglia": fam, "id": r["id"],
                            "rifatto": r["id"] in nuovi, "p_holm_principale": prima,
                            "p_holm_sensibilita": x,
                            "esito_cambia": (prima < 0.05) != (x < 0.05)})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--risultati", type=Path, default=RIS)
    ap.add_argument("--out", type=Path, default=None)
    arg = ap.parse_args()
    out = arg.out or arg.risultati / "analysis"
    scrivi(out / "solved_case_errors.csv", casi_risolti(arg.risultati))
    righe = holm_sensibilita(arg.risultati)
    scrivi(out / "sensitivity_holm.csv", righe)
    for r in righe:
        if r["esito_cambia"]:
            print(f"  esito diverso: {r['analisi']} | {r['id']} | "
                  f"{r['p_holm_principale']:.4f} -> {r['p_holm_sensibilita']:.4f}")
