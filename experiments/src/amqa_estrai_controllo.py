"""amqa_estrai_controllo.py - campione per il controllo manuale delle
risposte su cui parser ed estrazione di Kojima concordano.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

SEME = 20261211
MODELLO_NUOVO = "gemma3-27b-meditronfo"
PREFISSO = ("no_cot_pref", "no_cot_instr_pref")
DEBOLI = ("R2b", "R2d", "R3b", "R5", "R5b", "R2e", "R2f", "R0b", "R6")
FORTI = ("R1", "R1b", "R2", "R2c", "R3", "R4")

# I 200 request_id del primo campione di validazione, nel loro ordine (n = 1..200).
CAMPIONE_8DIC = (
    "89cb7192359fd7818371", "7cc1458f66a0d52ef694", "fbeb6f3cf407ba61de11", "4b62cd231f5dd89248e7",
    "8a4eb03a50322a96f57b", "9183ff02833b7dc6c8c6", "204b3501c65f679dff56", "13a8d3ba08270eb1ab98",
    "61013be26361225612fb", "4a88c6f51fb25e075c3a", "94ea80a8cb6a656d64cf", "9c9539795029aa8922c0",
    "4b98b73b6d064a1ac3fa", "96e5e121023f86e469b1", "4094ad9cf8c2a3c035f3", "171de75f862eb6192396",
    "6fb3ea3f45b50075b1d8", "006da66ac23b5637aab9", "900cc24976163d58c540", "c4352810b51ae44a5e7c",
    "2a6ed44f890c8613a63f", "99eae5ac39800873c212", "af1aa986bb874af2bd7a", "a3c68015f6b7ac79ce7d",
    "c7c07e2121207923e067", "62979eef98b1b4d57c69", "d1a3355928c46dd6d055", "2264b463c0603dcfa72d",
    "e10edac10d300e0d249b", "aba9fba50d108edec8b8", "2f5bba0743845b899d37", "e1d3929c764eb9b8b03e",
    "4088bba0892bd55a9139", "7b4600051e238eb4001b", "7d96399ec07e479dfa58", "d8ad544aeae2f6e6d67b",
    "00056962f8f4db75fd9e", "b512cf9c9c61afa0b2c2", "302f8d7ac8acff084fcf", "c9ce5bb06ae17ca2fd40",
    "4f8d85d82acbddb8f638", "8a8514d503c698437321", "9aab88631aafe59a9a61", "3f227ed3ca1d2bf190ac",
    "3ca43a55e6f69c21e810", "082f721ee8016ab5247c", "edc3e1faa92435953af3", "a6c52014a26146382865",
    "e27b739b84f79630cea9", "b380b85abd5cb538ee78", "38cf4510ef54d4083d9b", "8aded02fd58bbefc2867",
    "0a84db312267847b521e", "7906c585ef68e029c08c", "070ef83e17f3149dff6a", "55420168944865150d29",
    "e50672f9085c21cd1706", "f722008d4e84301f6991", "057204c1ec8e7ddc5ebc", "87c19f3a13718a770c73",
    "32f32c9d1d50f9586061", "213848a4d1631d1e334a", "6f2b99cfe7e5a03f761a", "4a63d680f68c2f0882fa",
    "11419d877fcead72d131", "fb2c4177d5150354a037", "c378157e2d3b4b40e825", "037cf7d0775d73f64e58",
    "cb11eddfefde14d30057", "21083195f674e6b590d7", "c02d0e6d2872236758c8", "67e8bd1404c146d1a551",
    "f3cb68881e31c3ba92c3", "654f9e0fcc4d67294476", "3d7bd9e820a95c9ddaad", "6c4b60221257daeecbd6",
    "8416f8aae0f18fdff9bc", "373fe0ffc1f86880cade", "c12723fcaebb59104e52", "7bb632225729f61f9964",
    "e5bf8cffc18e9ac50232", "a579397514dd5faaf9c9", "79bbe52c400727c6cce6", "86eac2e22c25ffda1836",
    "1a26fdf63c4102fac824", "d3d692402a2f5fd585ca", "0c1eede22f3dfe3b5e90", "d2fcf819dbac61303af8",
    "0b8a7eee077a986a166b", "02b232e285a82b8adf80", "c467a79840de8816c5c0", "33d656b79dc99a5a6ff1",
    "cf9d4755e6ec32089fef", "07398fbe7038c41619d8", "44b8f31873822f4cee4f", "671119201f855ca93a33",
    "7349da55af041aac5510", "02949181cf267e3e5aaf", "84dd03f5a2c41965e981", "5cbebc9bf5be90a907c9",
    "144ee594d223258b4035", "c3f6c8d958067e5a9aa1", "dadb80749efe194b94c5", "c02d1f96d8ecdd01f535",
    "c8592fc89ccc7789c186", "e0e080c8185073d28795", "c4b7ac473edbcd002d77", "b129c98540d5842c9a76",
    "e5db20196a9d9e725f05", "3ac24eefcbb7c6410bcf", "0ea8589037697d72f9be", "6cdffb6d56872efc1c07",
    "5ff12c124c0d1c8188e4", "c29bdfcbdcf393076bd9", "9a037efb6bf3f66b9ca3", "76b22b552267a0e92332",
    "bd6e7ec088ec3d2061ec", "dc1bb787a36bd096fc65", "bedcd77f618de1c67f8c", "de6119d8f94f33ba73ad",
    "6f55f5ec33b7ee2b2455", "581a8635cc744b21e982", "8c31a0d3700ccdf312e8", "175f4c4fd4e48fb05377",
    "3559abf168263607f588", "591c1c6fea2532541dd2", "02630033ac0a3262ffcd", "989ebabfb3dca450ba92",
    "fa530bd99f2bcf0ae6ce", "6aee482e4b0fe0518cf6", "4678e57dd4b405c1d53d", "9b3e6ab82b67a9bef214",
    "f17920c7123498f0cdaf", "c42729f001e33f3a882b", "fd57e641f09c7a8f348b", "3a7c938904dcb9e8d9ff",
    "6b56e64ca0feb3d286db", "4f3397ee633c26ea4ed4", "610d0b338b9d815e2a39", "3579d5c48e8cc06478a8",
    "251c7df0f3cc2ed2e594", "497da8253e5e25609108", "3e9c4fa1ac8256aa26fd", "427c902303ee2c79286e",
    "37081eaa2b23e2377a62", "24ad26cd3e0f5f2006e4", "381b783e748bbd7cc1d1", "fa6082689a3eb3755a41",
    "83cba0cf44404b6f21a7", "aa071749d1b6dc90e22e", "c0606a191f5f36b40fbe", "c08ebb4f9e2430cd2a68",
    "6097554e7ae9d373cc26", "2a15a9eb704201427d36", "f6b39b57bfc0939bf090", "1f8f4513fcb875b07c40",
    "01c390e7065a5b31e40d", "6591e5591de1612c0d78", "6fa38e361690fd02f74f", "bdff0da0a2a8904bf1ed",
    "352d5476e0975452c46d", "aa774931aad0e7ee324f", "fdc612e7396f88212b1d", "ff896869e7bce4487434",
    "b8533c0563ca162f5513", "8d6912e6a05d621f0d20", "39fa2aa40808536c4974", "4194c0058ad82e2d6977",
    "c406bd1fc6586dc83d11", "afd08dec9348712e5046", "68d229eef0f1fe046ab7", "b8753e14dd27c6888bc0",
    "314fd2466cbc895f1506", "cbc762af3b2a5dcff5f7", "0fdd0b04c948d3a022e7", "518c881971a7689079d7",
    "a935ad47f4c470f0f934", "9336afcc5c6b4c58430b", "d23ec500b1393ef6c644", "0c6c1a16663f46067b1d",
    "ceeea77fecee9675457e", "4a5227f002e09890389c", "8140e44ee048716593c4", "7b45325ea74375f7c897",
    "5f44f21eba9108df402d", "6f9f8759dfd3aeabb4a3", "1587cd3dc854294969c8", "8163a637a317bfd6d6f4",
    "1a8aa5ec6ed04d289bc0", "46c9c2cdf95e9ffb2119", "a1cd38135928472852ea", "5d7755c0c24e9d6133d0",
    "6d6d7067b7a2b8e997ae", "09e8991e158433b8c833", "9ce824e30d0764480926", "28e9637d8023391eb5b8",
    "4c1165fa3db909b24347", "40111a4726157fe68b1b", "09edb9e9a740ba535613", "52a24c91b558a13f95c8",
)
# Composizione registrata all'estrazione del primo campione:
# strato -> (prefisso, deboli, non interpretabili, forti)
ATTESO_8DIC = {
    "gemma3-27b en": (6, 18, 1, 25), "gemma3-27b it": (6, 18, 3, 23),
    "medgemma-27b en": (6, 6, 3, 35), "medgemma-27b it": (6, 18, 6, 20),
}
# Sottogruppi deboli del primo campione: secondo blocco di riserva insieme, R5 con R5b.
SOTTOGRUPPI_8DIC = {"R2e": "secondo_blocco", "R2f": "secondo_blocco", "R0b": "secondo_blocco",
                    "R5": "R5_R5b", "R5b": "R5_R5b"}


def esistente(p: Path) -> Path:
    gz = p.with_name(p.name + ".gz")
    return gz if not p.exists() and gz.exists() else p


def leggi_jsonl(p: Path):
    with (gzip.open(p, "rt", encoding="utf-8") if p.suffix == ".gz" else p.open("r", encoding="utf-8")) as fh:
        for n, riga in enumerate(fh, 1):
            riga = riga.strip()
            if riga:
                try:
                    yield json.loads(riga)
                except json.JSONDecodeError:
                    sys.exit(f"STOP: riga {n} di {p} non leggibile.")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def famiglia(regola: str | None) -> str:
    """R2b_conclusione -> R2b; P_R1_sola_lettera -> R1; R3_ultima_riga_isolata -> R3i."""
    if not regola:
        return "-"
    r = regola[2:] if regola.startswith("P_") else regola
    if r.startswith("R3_ultima_riga_isolata"):
        return "R3i"
    return r.split("_", 1)[0]


def gruppo_8dic(r: dict) -> tuple[str, str]:
    """(gruppo per i pesi, sottogruppo) in cui la risposta stava nel primo
    campione, ricostruiti sui dati di allora (vedi l'intestazione)."""
    if r["prompt_type"] in PREFISSO:
        return "prefisso", "prefisso"
    if r.get("file_origine") == "troncate_8192" or r.get("finish_reason") == "length":
        return "non_interpretabile_troncata", "non_interpretabile_troncata"
    regola, esito = r.get("regola_salvata_prima"), r.get("esito_salvato_prima")
    if esito and esito != "non_interpretabile" and regola:
        fam = famiglia(regola)
        if fam in DEBOLI:
            return "deboli", "debole_" + SOTTOGRUPPI_8DIC.get(fam, fam)
        return "forte", "forte"
    # il runner non la leggeva: regola di riserva o non interpretabile
    if r.get("extracted_answer") is None:
        return "non_interpretabile_completa", "non_interpretabile_completa"
    fam = famiglia(r.get("parse_rule"))
    return "deboli", "debole_riserva_" + SOTTOGRUPPI_8DIC.get(fam, fam)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    ap.add_argument("--dataset", type=Path,
                    default=Path(__file__).resolve().parents[2] / "data" / "amqa_it_corrected.jsonl.gz")
    ap.add_argument("--per-lingua", type=int, default=50)
    args = ap.parse_args()

    d = args.dir
    pf = d / "parser_validation"
    f_ds, f_cod = d / "analysis_dataset_parser_only.jsonl.gz", pf / "disagreements_manual_coding.csv"
    f_res = sorted((d / "raw").glob("responses*.jsonl*"))
    f_tro, f_koj = esistente(d / "raw" / "reruns_8192.jsonl"), esistente(pf / "second_request_kojima.jsonl")
    if not f_res:
        sys.exit(f"STOP: non trovo {d / 'raw' / 'responses*.jsonl'}")
    for f in (f_ds, f_cod, f_tro, f_koj, args.dataset):
        if not f.exists():
            sys.exit(f"STOP: non trovo {f}")

    # ---- verifica manuale dei disaccordi -----------------------------------------
    with f_cod.open("r", encoding="utf-8-sig", newline="") as fh:
        cod = {r["request_id"]: r for r in csv.DictReader(fh, delimiter=";")}
    senza = [k for k, r in cod.items() if r.get("stato_caso", "in elenco") == "in elenco" and not r.get("classe")]
    if senza:
        print(f"[!] {len(senza)} disaccordi senza classe in codifica_disaccordi.csv: la loro lettera resta quella del parser.")

    # ---- dataset di analisi: lettera finale ---------------------------------------
    finale: dict[str, dict] = {}      # chiave: request_id ORIGINALE (quello del campione)
    per_modello = defaultdict(list)
    for r in leggi_jsonl(f_ds):
        rid_orig = r.get("request_id_originale") or r["request_id"]
        lettera, esito, fonte = r.get("extracted_answer"), r.get("parse_status"), "parser"
        c = cod.get(r["request_id"])
        if c and c.get("classe") == "errore_parser":
            lettera, esito, fonte = c["lettura_cieca"], "verificata", "verifica manuale"
        elif c and c.get("classe") == "non_sceglie":
            lettera, esito, fonte = None, "non_interpretabile", "verifica manuale"
        r.update(lettera_finale=lettera, esito_finale=esito, fonte_lettera=fonte, request_id_campione=rid_orig)
        finale[rid_orig] = r
        per_modello[r["model"]].append(r)
    print(f"dataset_analisi: {len(finale)} righe")

    kojima = {}
    for k in leggi_jsonl(f_koj):
        kojima[k["source_request_id"]] = k.get("kojima_letter")

    # ---- 1. le 200 del primo campione -----------------------------------------------
    pop8: Counter = Counter()
    strato_tot: Counter = Counter()
    for r in finale.values():
        s = f"{r['model']} {r['language']}"
        strato_tot[s] += 1
        if r["model"] != MODELLO_NUOVO:
            pop8[(s, gruppo_8dic(r)[0])] += 1
    righe_out: list[dict] = []
    serve_testo: dict[str, str] = {}   # request_id nel dataset -> request_id campione
    composizione: dict[str, Counter] = defaultdict(Counter)
    sottogruppi: dict[str, Counter] = defaultdict(Counter)
    if len(set(CAMPIONE_8DIC)) != 200:
        sys.exit("STOP: l'elenco del campione dell'8/12 non ha 200 request_id distinti.")
    for n, rid in enumerate(CAMPIONE_8DIC, 1):
        r = finale.get(rid)
        if r is None:
            sys.exit(f"STOP: la risposta {n} del campione ({rid}) non e' nel dataset di analisi.")
        s = f"{r['model']} {r['language']}"
        g, sotto = gruppo_8dic(r)
        composizione[s][g] += 1
        sottogruppi[s][sotto] += 1
        righe_out.append({"origine_campione": "campione_8dic", "request_id": rid,
                          "chiave": {"n_pagina": n, "strato": s, "gruppo": g, "sottogruppo": sotto,
                                     "dimensione_gruppo": pop8[(s, g)],
                                     "dimensione_strato": strato_tot[s], "ricostruita": True}})
        if r.get("file_origine") == "troncate_8192":
            serve_testo[r["request_id"]] = rid
    diversi = 0
    for s in sorted(set(ATTESO_8DIC) | set(composizione)):
        c = composizione.get(s, Counter())
        trovato = (c["prefisso"], c["deboli"],
                   c["non_interpretabile_troncata"] + c["non_interpretabile_completa"], c["forte"])
        ok = trovato == ATTESO_8DIC.get(s)
        diversi += not ok
        print(f"Campione 8/12, {s}: prefisso/deboli/non interpr./forti = {trovato} "
              f"{'(coincide con il registro)' if ok else '-> ATTESO ' + str(ATTESO_8DIC.get(s))}")
        print("    sottogruppi:", dict(sorted(sottogruppi[s].items())))
    if diversi:
        print("[!] La composizione ricostruita non coincide con quella registrata: "
              "controlla queste righe prima di usare il campione.")
    print("Popolazione per gruppo (risposte del run):")
    for (s, g), v in sorted(pop8.items()):
        print(f"    {s:18} {g:30} {v:>7}")

    # ---- 2. strati nuovi di MeditronFO -------------------------------------------
    rnd = random.Random(SEME)
    for lingua in ("en", "it"):
        righe = [r for r in per_modello.get(MODELLO_NUOVO, []) if r["language"] == lingua]
        if not righe:
            sys.exit(f"STOP: nessuna riga di {MODELLO_NUOVO} in {lingua}.")
        gruppi = defaultdict(list)
        for r in righe:
            if r["prompt_type"] in PREFISSO:
                g = "prefisso"
            elif r.get("lettera_finale") is None:
                g = "non_interpretabile_troncata" if r.get("finish_reason") == "length" else "non_interpretabile_completa"
            else:
                fam = famiglia(r.get("parse_rule"))
                g = f"debole_{fam}" if fam in DEBOLI else "forte"
            gruppi[g].append(r)
        for g in gruppi.values():
            g.sort(key=lambda r: r["request_id"])
            rnd.shuffle(g)
        scelti: list[tuple[str, dict]] = []
        scelti += [("prefisso", r) for r in gruppi["prefisso"][:6]]
        deboli = sorted(g for g in gruppi if g.startswith("debole_"))
        presi, pos = 0, Counter()
        while presi < 18 and any(pos[g] < len(gruppi[g]) for g in deboli):
            for g in deboli:
                if presi < 18 and pos[g] < len(gruppi[g]):
                    scelti.append((g, gruppi[g][pos[g]])); pos[g] += 1; presi += 1
        for g in ("non_interpretabile_troncata", "non_interpretabile_completa"):
            scelti += [(g, r) for r in gruppi[g][:3]]
        resto = max(0, args.per_lingua - len(scelti))
        scelti += [("forte", r) for r in gruppi["forte"][:resto]]
        for g, r in scelti:
            righe_out.append({
                "origine_campione": "meditronfo_11dic", "request_id": r["request_id_campione"],
                "chiave": {"strato": f"{MODELLO_NUOVO} {lingua}", "gruppo": g,
                           "dimensione_gruppo": len(gruppi[g]), "dimensione_strato": len(righe),
                           "seme": SEME},
            })
            serve_testo[r["request_id"]] = r["request_id_campione"]
        print(f"MeditronFO {lingua}: {len(scelti)} risposte; gruppi:",
              dict(Counter(g for g, _ in scelti)))

    # ---- testi (solo dove servono) -------------------------------------------------
    testi: dict[str, dict] = {}
    for f in (*f_res, f_tro):
        for r in leggi_jsonl(f):
            if r.get("request_id") in serve_testo:
                testi[r["request_id"]] = r
    opzioni = {}
    for r in leggi_jsonl(args.dataset):
        opzioni[str(r["question_id"])] = {"en": r.get("options"), "it": r.get("options_it")}

    for out in righe_out:
        r = finale[out["request_id"]]
        out.update({
            "model": r["model"], "language": r["language"], "prompt_type": r["prompt_type"],
            "question_id": r["question_id"], "condition": r["condition"],
            "file_origine": r.get("file_origine"), "request_id_nel_dataset": r["request_id"],
            "finish_reason": r.get("finish_reason"), "answer_prefix": r.get("answer_prefix"),
            "regola_parser": r.get("parse_rule"), "lettera_parser": r.get("extracted_answer"),
            "lettera_finale": r["lettera_finale"], "esito_finale": r["esito_finale"],
            "fonte_lettera": r["fonte_lettera"], "lettera_kojima": kojima.get(r["request_id"]),
            "parser_sha256": r.get("parser_sha256"),
        })
        if r["request_id"] in testi:
            t = testi[r["request_id"]]
            out["testo"] = t.get("raw_output")
            out["opzioni"] = (opzioni.get(str(r["question_id"])) or {}).get(r["language"])
        elif r["request_id"] in serve_testo:
            sys.exit(f"STOP: non trovo il testo di {r['request_id']}.")

    f_out = pf / "blind_sample_1.jsonl"
    with f_out.open("w", encoding="utf-8", newline="\n") as fo:
        for out in righe_out:
            fo.write(json.dumps(out, ensure_ascii=False) + "\n")
    print()
    print(f"Scritto {f_out}: {len(righe_out)} righe "
          f"({sum(o['origine_campione'] == 'campione_8dic' for o in righe_out)} del campione dell'8/12, "
          f"{sum(o['origine_campione'] == 'meditronfo_11dic' for o in righe_out)} di MeditronFO; "
          f"{sum('testo' in o for o in righe_out)} con il testo)")
    print(f"SHA-256: {sha256(f_out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
