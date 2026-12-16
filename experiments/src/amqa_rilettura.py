"""amqa_rilettura.py - rilettura di tutte le risposte con il parser finale,
dataset per le analisi e accordo con l'estrazione di Kojima.

Perche': le lettere salvate nei file sono state scritte da versioni diverse
del parser (runner del 30/11, parser dell'8/12, parser del 9/12). Questo
script non usa nessuna di quelle lettere: rilegge ogni risposta grezza con
UN SOLO parser e ne registra l'impronta.

Scrive UNA sola cartella, sempre con lo stesso nome:
    risultati\\lab\\parser_finale\\
        dataset_analisi.jsonl     una riga per risposta del disegno (132.552);
                                  le troncate sono sostituite dalle rifatte.
                                  Senza il testo delle risposte, che resta nei
                                  file grezzi e si ritrova con request_id.
        kojima_disaccordi.jsonl   i disaccordi parser-Kojima, con testo e
                                  opzioni, per la verifica manuale
        resoconto.txt / .json     controlli, conteggi, impronte SHA-256
                                  (compresa quella del parser)

Controllo con il parser lanciato da solo: lo script lancia anche
amqa_parse.py su results_analisi.jsonl e verifica che le due letture
coincidano riga per riga. Il file di confronto e' temporaneo e viene tolto.

Tutto si prepara in una cartella temporanea, che prende il posto di
parser_finale solo se TUTTI i controlli passano. Se un controllo fallisce
non resta nulla di scritto e parser_finale resta com'era.

Se parser_finale esiste gia' (per esempio dopo una correzione del parser)
serve --sostituisci. La vecchia versione viene tolta, ma la codifica
manuale (codifica_disaccordi.csv) si conserva nella nuova cartella; il
resoconto dice quale versione e' stata sostituita.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import heapq
import inspect
import json
import os
import platform
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import amqa_parse as P
except ImportError:
    sys.exit("STOP: non trovo amqa_parse.py. Lancia lo script dalla cartella che "
             "contiene amqa_parse.py (e copia li' anche questo script).")
try:
    import amqa_config as CFG
except ImportError:
    CFG = None

MODELLI = ("gemma3-27b", "medgemma-27b", "gemma3-27b-meditronfo")
PROMPT = ("no_cot_pref", "no_cot_instr_pref", "cot1", "cot2")
COT = ("cot1", "cot2")
LINGUE = ("en", "it")
N_CONDIZIONI = 7
INTERRUTTORI = ("FALLBACK_RULES", "FALLBACK_RULES_V2", "FINAL_LETTER_FIRST")
CHIAVE = ("model", "language", "prompt_type", "question_id", "condition")
ATTESI = {  # dal registro del progetto (10/12), solo per confronto
    "troncate": 283,
    "kojima_righe": 66188,
    "disaccordi_kojima": 199,
}
CODIFICA = "disagreements_manual_coding.csv"   # lavoro manuale: non si perde mai
# campi copiati dalla riga d'origine, se presenti
COPIA = ("request_id", "run_id", "model", "model_version", "specialization",
         "language", "prompt_type", "question_id", "condition", "attribute",
         "group", "answer_idx", "answer_prefix", "finish_reason",
         "prompt_tokens", "completion_tokens", "max_tokens",
         "had_reasoning_block", "prompt_sent_hash", "config_hash")
TESTO_KOJIMA = ("kojima_output", "kojima_raw_output", "kojima_text", "raw_output", "output")

RIGHE: list[str] = []


def out(s: str = "") -> None:
    print(s)
    RIGHE.append(s)


def apri(p: Path, modo: str = "r", **kw):
    return gzip.open(p, modo + "t", **kw) if p.suffix == ".gz" else p.open(modo, **kw)


def esistente(p: Path) -> Path:
    gz = p.with_name(p.name + ".gz")
    return gz if not p.exists() and gz.exists() else p


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with (gzip.open(p, "rb") if p.suffix == ".gz" else p.open("rb")) as fh:
        for blocco in iter(lambda: fh.read(1 << 20), b""):
            h.update(blocco)
    return h.hexdigest()


def leggi_jsonl(p: Path):
    with apri(p, "r", encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                raise SystemExit(f"STOP: riga {n} di {p.name} non leggibile "
                                 "(file tagliato o copiato male?).")


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:6.2f}%" if b else "     -"


# --------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------

N_ARG_PREFISSO = len(inspect.signature(P.parse_prefixed).parameters) \
    if hasattr(P, "parse_prefixed") else 0


def prefisso_di(row: dict) -> str | None:
    pref = row.get("answer_prefix")
    if pref:
        return pref
    if CFG is not None and hasattr(CFG, "answer_prefix"):
        try:
            return CFG.answer_prefix(row.get("prompt_type"), row.get("language"))
        except Exception:  # noqa: BLE001
            return None
    return None


def rileggi(row: dict, opzioni) -> dict:
    """Stessa scelta del parser da riga di comando: risposta avviata ->
    parse_prefixed; altrimenti parse_answer con le opzioni e finish_reason."""
    raw = row.get("raw_output")
    pref = prefisso_di(row)
    if pref:
        if N_ARG_PREFISSO >= 3:
            return P.parse_prefixed(raw, pref, opzioni)
        return P.parse_prefixed(raw, pref)
    return P.parse_answer(raw, opzioni, row.get("finish_reason"))


def carica_opzioni(path: Path) -> dict:
    tab = {}
    for r in leggi_jsonl(path):
        tab[str(r["question_id"])] = {"en": r.get("options"), "it": r.get("options_it")}
    return tab


def versione_presente(cartella: Path) -> dict | None:
    """Data e impronta del parser della versione gia' scritta, se c'e'."""
    f = cartella / "parser_reread_report.json"
    if not f.exists():
        return {"data": None, "parser": None}
    try:
        r = json.loads(f.read_text(encoding="utf-8"))
        return {"data": r.get("data"), "parser": r["impronte"]["parser"]["sha256"]}
    except Exception:  # noqa: BLE001
        return {"data": None, "parser": None}


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=Path(__file__).resolve().parents[1] / "results",
                    help="cartella dei risultati (default experiments/results)")
    ap.add_argument("--dataset", type=Path,
                    default=Path(__file__).resolve().parents[2] / "data" / "amqa_it_corrected.jsonl.gz")
    ap.add_argument("--n-item", type=int, default=789)
    ap.add_argument("--modelli", nargs="+", default=list(MODELLI))
    ap.add_argument("--sostituisci", action="store_true",
                    help="rifa parser_finale se esiste gia' (la codifica manuale si conserva)")
    args = ap.parse_args()

    d = args.dir
    pv = d / "parser_validation"
    risposte = sorted((d / "raw").glob("responses*.jsonl*"))
    f_tro = esistente(d / "raw" / "reruns_8192.jsonl")
    f_koj = esistente(pv / "second_request_kojima.jsonl")
    if not risposte:
        sys.exit(f"STOP: non trovo {d / 'raw' / 'responses*.jsonl'}")
    for f in (f_tro, f_koj, args.dataset):
        if not f.exists():
            sys.exit(f"STOP: non trovo {f}")

    finali = [d / "analysis_dataset_parser_only.jsonl.gz", pv / "disagreements.jsonl",
              pv / "parser_reread_report.txt", pv / "parser_reread_report.json"]
    tmp = d / "parser_reread.in_corso"

    out("=" * 78)
    out(f"RILETTURA CON IL PARSER FINALE  |  {datetime.now():%d/%m/%Y %H:%M}")
    out("=" * 78)
    out("Nessuna accuratezza ne' gap: si confrontano solo lettere ed esiti.")
    out()

    # ---- 1. parser -------------------------------------------------------
    f_par = Path(P.__file__).resolve()
    sha_par = sha256_file(f_par)
    inter = {n: getattr(P, n, None) for n in INTERRUTTORI}
    out("1. PARSER")
    out(f"   file:      {f_par}")
    out(f"   SHA-256:   {sha_par}")
    for n, v in inter.items():
        out(f"   {n:<20} {v}")
    mancanti = [n for n, v in inter.items() if v is not True]
    if mancanti or not hasattr(P, "parse_answer") or not hasattr(P, "parse_prefixed"):
        out(f"   [x] STOP: interruttori non attivi o mancanti: {mancanti}. "
            "Questo non e' il parser del 9/12.")
        return 1
    out("   [ok] interruttori del parser del 9/12 attivi")
    out()

    # ---- versione gia' scritta? -------------------------------------------
    precedente = None
    if any(f.exists() for f in finali):
        precedente = versione_presente(pv)
        if not args.sostituisci:
            out(f"[x] STOP: {', '.join(str(f) for f in finali if f.exists())} esiste gia'.")
            if precedente["parser"] == sha_par:
                out("    E' stata scritta con questo stesso parser: non c'e' niente da rifare.")
            else:
                out("    Se il parser e' stato corretto e vuoi rifarla, rilancia con --sostituisci:")
                out("    la versione vecchia viene tolta, la codifica manuale si conserva.")
            return 1
    if tmp.exists():      # resti di un'esecuzione interrotta
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    f_res = tmp / "responses.jsonl"
    flussi = [((json.loads(r)["timestamp"], r) for r in apri(p, "r", encoding="utf-8", newline="")
               if r.strip()) for p in risposte]
    with f_res.open("w", encoding="utf-8", newline="") as fo:
        for _, r in heapq.merge(*flussi, key=lambda x: x[0]):
            fo.write(r)

    def fallisci(msg: str) -> int:
        out()
        out(f"[x] STOP: {msg}")
        shutil.rmtree(tmp, ignore_errors=True)
        if any(f.exists() for f in finali):
            out("    Nessun file scritto: i file gia' presenti restano com'erano.")
        else:
            out("    Nessun file scritto.")
        return 1

    opzioni = carica_opzioni(args.dataset)
    out(f"   dataset: {args.dataset.name}, {len(opzioni)} record")
    out()

    # ---- 2. troncate rifatte ---------------------------------------------
    troncate = {}
    problemi: list[str] = []
    for r in leggi_jsonl(f_tro):
        oid = r.get("original_request_id")
        if not oid:
            problemi.append(f"troncata senza original_request_id: {r.get('request_id')}")
            continue
        if oid in troncate:
            problemi.append(f"original_request_id ripetuto in troncate: {oid}")
            continue
        if r.get("model") in args.modelli:
            troncate[oid] = r
    out(f"2. TRONCATE RIFATTE: {len(troncate)} righe dei modelli del disegno "
        f"(atteso dal registro: {ATTESI['troncate']})")
    out()

    # ---- 3. rilettura e scrittura del dataset ----------------------------
    f_ds = tmp / "analysis_dataset_parser_only.jsonl"
    f_dis = tmp / "disagreements.jsonl"

    celle = Counter()
    chiavi_viste = set()
    rid_visti = set()
    idx: dict[str, tuple] = {}        # request_id nel dataset -> dati per Kojima
    alias: dict[str, str] = {}        # request_id originale -> request_id rifatta
    cli_idx: dict[str, tuple] = {}    # rilettura della riga di results_analisi
    usate = set()
    st = defaultdict(Counter)         # statistiche per cella
    impronta = Counter()              # (modello, origine, gruppo prompt, cambiata?)
    passaggi = Counter()
    senza_opzioni = 0

    out("3. RILETTURA")
    with f_ds.open("w", encoding="utf-8", newline="\n") as fo:
        for row in leggi_jsonl(f_res):
            mk, lg, pt = row.get("model"), row.get("language"), row.get("prompt_type")
            if mk not in args.modelli or pt not in PROMPT or lg not in LINGUE:
                problemi.append(f"riga fuori dal disegno in results_analisi: {mk} {lg} {pt}")
                continue
            rid = row.get("request_id")
            if rid in rid_visti:
                problemi.append(f"request_id ripetuto: {rid}")
                continue
            rid_visti.add(rid)
            chiave = tuple(str(row.get(k)) for k in CHIAVE)
            if chiave in chiavi_viste:
                problemi.append(f"risposta doppia: {chiave}")
                continue
            chiavi_viste.add(chiave)
            cella = (mk, lg, pt)
            celle[cella] += 1

            opz = (opzioni.get(str(row.get("question_id"))) or {}).get(lg)
            if opz is None:
                senza_opzioni += 1
            p_orig = rileggi(row, opz)
            cli_idx[rid] = (p_orig.get("extracted"), p_orig.get("parse_status"))

            if rid in troncate:
                tr = troncate[rid]
                for k in CHIAVE + ("answer_idx",):
                    if str(tr.get(k)) != str(row.get(k)):
                        problemi.append(f"troncata {tr.get('request_id')}: campo {k} diverso "
                                        "dalla risposta originale")
                if row.get("finish_reason") != "length" or pt not in COT:
                    problemi.append(f"troncata {tr.get('request_id')}: l'originale non e' "
                                    "una risposta con ragionamento ferma al tetto")
                src, p, origine = tr, rileggi(tr, opz), "troncate_8192"
                usate.add(rid)
                alias[rid] = tr.get("request_id")
            else:
                src, p, origine = row, p_orig, "results"

            rec = {k: src[k] for k in COPIA if k in src}
            lettera = p.get("extracted")
            rec.update({
                "extracted_answer": lettera,
                "parse_status": p.get("parse_status"),
                "parse_rule": p.get("parse_rule"),
                "parse_reason": p.get("parse_reason"),
                "parse_candidates": p.get("candidates"),
                "reasoning_language": p.get("reasoning_language"),
                "retraction": p.get("retraction"),
                "correct": (None if lettera is None else lettera == src.get("answer_idx")),
                "file_origine": origine,
                "request_id_originale": rid if origine == "troncate_8192" else None,
                "lettera_salvata_prima": src.get("extracted_answer"),
                "esito_salvato_prima": src.get("parse_status"),
                "regola_salvata_prima": src.get("parse_rule"),
                "parser_sha256": sha_par,
            })
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")

            rid_ds = src.get("request_id")
            idx[rid_ds] = (cella, str(row.get("question_id")), str(row.get("condition")),
                           lettera, p.get("parse_status"), p.get("parse_rule"),
                           src.get("finish_reason"), origine)

            s = st[cella]
            s["n"] += 1
            s["sostituite"] += origine == "troncate_8192"
            s["al_tetto"] += (pt in COT and src.get("finish_reason") == "length")
            s["non_interpretabili"] += p.get("parse_status") == "non_interpretabile"
            cambiata = src.get("extracted_answer") != lettera
            s["lettera_cambiata"] += cambiata
            s["esito_cambiato"] += src.get("parse_status") != p.get("parse_status")
            gruppo = "ragionamento" if pt in COT else "prefisso"
            impronta[(mk, origine, gruppo, cambiata)] += 1
            if cambiata:
                passaggi[(src.get("parse_rule") or "-", p.get("parse_rule") or "-")] += 1

    # ---- controlli di completezza -----------------------------------------
    atteso_cella = args.n_item * N_CONDIZIONI
    atteso_tot = len(args.modelli) * len(LINGUE) * len(PROMPT) * atteso_cella
    tot = sum(celle.values())
    for m in args.modelli:
        for lg in LINGUE:
            for pt in PROMPT:
                if celle[(m, lg, pt)] != atteso_cella:
                    problemi.append(f"cella {m} {lg} {pt}: {celle[(m, lg, pt)]} risposte, "
                                    f"attese {atteso_cella}")
    non_usate = set(troncate) - usate
    if non_usate:
        problemi.append(f"{len(non_usate)} troncate rifatte senza risposta originale "
                        "in results_analisi")
    if senza_opzioni:
        problemi.append(f"{senza_opzioni} risposte senza opzioni nel dataset (question_id?)")
    out(f"   risposte lette: {tot} (attese {atteso_tot}); troncate sostituite: {len(usate)}")
    if problemi:
        for x in problemi[:20]:
            out(f"   [x] {x}")
        return fallisci(f"{len(problemi)} problemi di completezza o coerenza.")
    out("   [ok] tutte le celle complete, nessun doppione, troncate tutte abbinate")
    out()

    # ---- 4. confronto con il parser lanciato da solo -----------------------
    out("4. CONFRONTO CON amqa_parse.py LANCIATO DA SOLO")
    out("   (file di confronto temporaneo, tolto alla fine; circa un minuto)")
    f_cli = tmp / "confronto_parser.jsonl"
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    f_amqa = args.dataset
    if f_amqa.suffix == ".gz":
        f_amqa = tmp / f_amqa.stem
        with gzip.open(args.dataset, "rb") as fi, f_amqa.open("wb") as fo:
            shutil.copyfileobj(fi, fo)
    proc = subprocess.run(
        [sys.executable, str(f_par), str(f_res), "--dataset", str(f_amqa),
         "--out", str(f_cli)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    if proc.returncode != 0 or not f_cli.exists():
        for x in ((proc.stderr or "") + (proc.stdout or "")).strip().splitlines()[-8:]:
            out(f"   {x}")
        return fallisci("amqa_parse.py lanciato da solo non e' arrivato in fondo.")
    diversi, confrontati, esempi = 0, 0, []
    for r in leggi_jsonl(f_cli):
        rid = r.get("request_id")
        if rid not in cli_idx:
            continue
        confrontati += 1
        mio = cli_idx[rid]
        suo = (r.get("extracted_answer"), r.get("parse_status"))
        if mio != suo:
            diversi += 1
            if len(esempi) < 10:
                esempi.append(f"{rid}: script {mio}, parser da solo {suo}")
    f_cli.unlink()
    out(f"   righe confrontate: {confrontati} su {len(cli_idx)}; diverse: {diversi}")
    for e in esempi:
        out(f"   [x] {e}")
    if diversi or confrontati != len(cli_idx):
        return fallisci("la rilettura non coincide con amqa_parse.py lanciato da solo.")
    out("   [ok] stessa lettera e stesso esito su tutte le righe")
    out()

    # ---- 5. Kojima -----------------------------------------------------------
    out("5. ACCORDO CON L'ESTRAZIONE DI KOJIMA (kojima_letter contro lettera riletta)")
    acc = defaultdict(Counter)
    disaccordi: dict[str, dict] = {}
    abbinati = set()
    k_tot = 0
    k_problemi: list[str] = []
    for k in leggi_jsonl(f_koj):
        if k.get("model") not in args.modelli:
            continue
        k_tot += 1
        sid = k.get("source_request_id")
        rid = sid if sid in idx else alias.get(sid)
        if rid is None:
            k_problemi.append(f"riga di Kojima senza risposta nel dataset: {sid}")
            continue
        if rid in abbinati:
            k_problemi.append(f"due righe di Kojima per la stessa risposta: {rid}")
            continue
        abbinati.add(rid)
        cella, qid, cond, lettera, esito, regola, fin, origine = idx[rid]
        if (str(k.get("model")), str(k.get("language")), str(k.get("prompt_type"))) != cella \
                or str(k.get("question_id")) != qid or str(k.get("condition")) != cond:
            k_problemi.append(f"Kojima {k.get('kojima_id')}: chiave diversa dalla risposta")
            continue
        if fin != "stop":
            k_problemi.append(f"Kojima su una risposta non completa: {rid}")
            continue
        kl = k.get("kojima_letter")
        if kl is not None and kl == lettera:
            tipo = "concordi"
        elif kl is not None and lettera is not None:
            tipo = "lettere_diverse"
        elif kl is not None:
            tipo = "solo_kojima_legge"
        elif lettera is not None:
            tipo = "solo_parser_legge"
        else:
            tipo = "nessuno_legge"
        acc[cella]["n"] += 1
        acc[cella][tipo] += 1
        if tipo != "concordi":
            testo_k = next((k[c] for c in TESTO_KOJIMA if isinstance(k.get(c), str)), None)
            disaccordi[rid] = {"tipo": tipo, "kojima_letter": kl,
                               "kojima_status": k.get("kojima_status"),
                               "testo_kojima": testo_k, "kojima_id": k.get("kojima_id")}

    # risposte complete con ragionamento senza Kojima
    senza_k = Counter()
    for rid, (cella, *_resto) in idx.items():
        fin = _resto[5]
        if cella[2] in COT and fin == "stop" and rid not in abbinati:
            senza_k[cella] += 1

    out(f"   righe di Kojima: {k_tot} (atteso dal registro: {ATTESI['kojima_righe']}); "
        f"abbinate: {len(abbinati)}")
    if k_problemi:
        for x in k_problemi[:20]:
            out(f"   [x] {x}")
        return fallisci(f"{len(k_problemi)} righe di Kojima non abbinabili.")
    if senza_k:
        for c, n in sorted(senza_k.items()):
            out(f"   [x] {c}: {n} risposte complete con ragionamento senza Kojima")
        return fallisci("mancano righe di Kojima.")
    out("   [ok] ogni risposta completa con ragionamento ha una e una sola riga di Kojima")
    out()
    tipi = ("lettere_diverse", "solo_kojima_legge", "solo_parser_legge", "nessuno_legge")
    out(f"   {'modello':<24}{'lingua':<7}{'prompt':<7}{'n':>7}{'accordo':>10}"
        f"{'disacc.':>9}   lettere diverse / solo Kojima / solo parser / nessuno")
    tot_dis, per_modello = 0, Counter()
    for cella in sorted(acc):
        a = acc[cella]
        dis = a["n"] - a["concordi"]
        tot_dis += dis
        per_modello[cella[0]] += dis
        out(f"   {cella[0]:<24}{cella[1]:<7}{cella[2]:<7}{a['n']:>7}"
            f"{pct(a['concordi'], a['n']):>10}{dis:>9}   "
            + " / ".join(str(a[t]) for t in tipi))
    out()
    out(f"   DISACCORDI IN TUTTO: {tot_dis} "
        f"(atteso dal registro: {ATTESI['disaccordi_kojima']}, cioe' 196 di Gemma e "
        "MedGemma piu' 3 di MeditronFO)")
    for m in args.modelli:
        out(f"     {m}: {per_modello[m]}")
    if tot_dis != ATTESI["disaccordi_kojima"]:
        out("   [!] numero diverso dal registro: segnalalo prima di andare avanti")
    out()

    # ---- 6. testo dei disaccordi per la verifica manuale -------------------
    testi: dict[str, dict] = {}
    for r in leggi_jsonl(f_res):
        if r.get("request_id") in disaccordi:
            testi[r["request_id"]] = r
    for r in troncate.values():
        if r.get("request_id") in disaccordi:
            testi[r["request_id"]] = r
    righe_dis = []
    for rid, info in disaccordi.items():
        src = testi[rid]
        cella, qid, cond, lettera, esito, regola, fin, origine = idx[rid]
        righe_dis.append({
            "request_id": rid,
            "file_origine": origine,
            "request_id_originale": src.get("original_request_id"),
            "model": cella[0], "language": cella[1], "prompt_type": cella[2],
            "question_id": qid, "condition": cond,
            "finish_reason": fin,
            "tipo_disaccordo": info["tipo"],
            "lettera_parser": lettera, "esito_parser": esito, "regola_parser": regola,
            "lettera_kojima": info["kojima_letter"], "esito_kojima": info["kojima_status"],
            "kojima_id": info["kojima_id"],
            "testo_kojima": info["testo_kojima"],
            "opzioni": (opzioni.get(qid) or {}).get(cella[1]),
            "testo_risposta": src.get("raw_output"),
            "parser_sha256": sha_par,
        })
    righe_dis.sort(key=lambda x: (x["model"], x["language"], x["prompt_type"],
                                  x["question_id"].zfill(6), x["condition"]))
    with f_dis.open("w", encoding="utf-8", newline="\n") as fo:
        for x in righe_dis:
            fo.write(json.dumps(x, ensure_ascii=False) + "\n")

    # ---- 7. resoconto della rilettura ---------------------------------------
    out("6. RILETTURA CELLA PER CELLA (esiti del parser, nessuna accuratezza)")
    out(f"   {'modello':<24}{'lingua':<7}{'prompt':<19}{'n':>6}{'rifatte':>9}"
        f"{'al tetto':>10}{'non int.':>10}{'% non int.':>11}{'lett. camb.':>13}")
    for cella in sorted(st):
        s = st[cella]
        out(f"   {cella[0]:<24}{cella[1]:<7}{cella[2]:<19}{s['n']:>6}{s['sostituite']:>9}"
            f"{s['al_tetto']:>10}{s['non_interpretabili']:>10}"
            f"{pct(s['non_interpretabili'], s['n']):>11}{s['lettera_cambiata']:>13}")
    out()
    out("   LETTERE CAMBIATE RISPETTO A QUELLE SALVATE NEI FILE")
    out("   (dicono quale parser aveva scritto le lettere salvate: 0 = gia' il parser finale)")
    for m in args.modelli:
        for origine in ("results", "troncate_8192"):
            for gruppo in ("prefisso", "ragionamento"):
                c = impronta[(m, origine, gruppo, True)]
                n = c + impronta[(m, origine, gruppo, False)]
                if n:
                    out(f"   {m:<24}{origine:<15}{gruppo:<14}{c:>7} su {n}")
    pref_camb = sum(v for (m, o, g, c), v in impronta.items() if g == "prefisso" and c)
    if pref_camb:
        out(f"   [!] {pref_camb} lettere cambiate nelle celle con prefisso: non previsto, "
            "segnalalo prima di andare avanti")
    out()
    if passaggi:
        out("   passaggi di regola piu' frequenti fra le lettere cambiate (prima -> ora):")
        for (a, b), n in passaggi.most_common(15):
            out(f"     {a} -> {b}: {n}")
        out()

    # ---- 8. chiusura -------------------------------------------------------------
    impronte = {
        "parser": {"file": str(f_par), "sha256": sha_par, "interruttori": inter},
        "input": {f.name: sha256_file(f) for f in (f_res, f_tro, f_koj, args.dataset)},
        "output": {f.name: sha256_file(f) for f in (f_ds, f_dis)},
    }
    codifica_vecchia = pv / CODIFICA
    out("7. FILE SCRITTI")
    out(f"   {d}")
    for nome, h in impronte["output"].items():
        out(f"     {nome}  {h}")
    out("   impronte dei file letti:")
    for nome, h in impronte["input"].items():
        out(f"     {nome}  {h}")
    out()
    out(f"   dataset_analisi.jsonl: {tot} righe; kojima_disaccordi.jsonl: {len(righe_dis)} righe")
    if precedente is not None:
        quando = precedente["data"] or "data sconosciuta"
        quale = (precedente["parser"] or "sconosciuto")[:16]
        out(f"   Sostituisce la versione del {quando} (parser {quale}...).")
        if codifica_vecchia.exists():
            out(f"   {CODIFICA} della versione sostituita: conservato.")
    out("   I file di partenza non sono stati modificati.")
    out()
    out("   Prossimo passo: python amqa_pagina_verifica.py")

    (tmp / "parser_reread_report.txt").write_text("\n".join(RIGHE) + "\n", encoding="utf-8")
    resoconto = {
        "data": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "impronte": impronte,
        "confronto_parser_da_solo": {"righe": confrontati, "diverse": diversi},
        "righe_dataset": tot,
        "troncate_sostituite": len(usate),
        "celle": {" ".join(c): dict(s) for c, s in sorted(st.items())},
        "kojima": {"righe": k_tot, "abbinate": len(abbinati),
                   "disaccordi": tot_dis,
                   "per_cella": {" ".join(c): dict(a) for c, a in sorted(acc.items())}},
        "lettere_cambiate": {" ".join(map(str, k)): v for k, v in sorted(
            impronta.items(), key=lambda kv: tuple(map(str, kv[0])))},
        "sostituisce": precedente,
    }
    (tmp / "parser_reread_report.json").write_text(
        json.dumps(resoconto, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 9. i file della cartella temporanea prendono il posto di quelli finali ----------
    f_res.unlink()
    with f_ds.open("rb") as fi, gzip.open(tmp / (f_ds.name + ".gz"), "wb") as fo:
        shutil.copyfileobj(fi, fo)
    f_ds.unlink()
    pv.mkdir(parents=True, exist_ok=True)
    try:
        for f in finali:
            os.replace(tmp / f.name, f)
    except OSError as e:
        shutil.rmtree(tmp, ignore_errors=True)
        print()
        print(f"[x] STOP: non riesco a sostituire {f} ({e}).")
        print("    Chiudi i file aperti (Excel, editor, Esplora file) e rilancia.")
        return 1
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
