"""
Due fasi, sullo stesso llama-server, un modello per volta:

  troncate  Le risposte cot1/cot2 che si erano fermate al tetto di 4.096
            token si rifanno: stessa richiesta, con tetto 8.192.
            Le risposte rifatte sostituiscono le originali.
            Se toccano anche 8.192 restano non interpretabili.

  kojima    Validazione del parser. Per ogni risposta cot1/cot2
            COMPLETA si rimanda al modello il suo stesso testo seguito da
            «The answer is option» / «La risposta è l'opzione», e si legge
            la lettera che scrive (Kojima et al., 2022).

"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
from datetime import datetime, timezone
from pathlib import Path

import amqa_config as cfg
import amqa_parse as parse

EMENDAMENTO = "2026-12-08 troncate rifatte da zero con tetto 8192"
NEW_MAX_TOKENS = 8192
OLD_MAX_TOKENS = 4096
KOJIMA_MAX_TOKENS = cfg.PREFIX_MAX_TOKENS          # 24, come la risposta avviata
KOJIMA_TRIGGER = cfg.ANSWER_PREFIX                 # stesso testo del prefisso
COT = ("cot1", "cot2")
READ_TIMEOUT = 1200.0
MAX_CONSECUTIVE_CONN_ERRORS = 20

# --------------------------------------------------------------------------
# hash e identificativi
# --------------------------------------------------------------------------


def hash_with_max_tokens(pt: str, value: int, model: str) -> str:
    # hash della configurazione con un altro tetto di token, con la firma del
    # modello come nel runner
    old = cfg.MAX_TOKENS[pt]
    cfg.MAX_TOKENS[pt] = value
    try:
        return cfg.config_hash(pt, model)
    finally:
        cfg.MAX_TOKENS[pt] = old


def request_id(chash: str, model: str, lang: str, pt: str, qid: str, cond: str) -> str:
    # stessa formula di amqa_run.make_request_id
    return hashlib.sha1(f"{chash}|{model}|{lang}|{pt}|{qid}|{cond}".encode()).hexdigest()[:20]


def kojima_id(source_request_id: str) -> str:
    return hashlib.sha1(f"kojima|{source_request_id}".encode()).hexdigest()[:20]


# --------------------------------------------------------------------------
# dataset e prompt
# --------------------------------------------------------------------------

FIELD = {c.name: c.field_en for c in cfg.CONDITIONS}


def load_dataset(path: Path) -> dict:
    ds = {}
    with (gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz"
          else path.open(encoding="utf-8")) as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                ds[str(rec["question_id"])] = rec
    return ds


def build(ds: dict, row: dict) -> tuple[str, dict]:
    rec = ds[str(row["question_id"])]
    lang = row["language"]
    q = rec[FIELD[row["condition"]] + (cfg.IT_SUFFIX if lang == "it" else "")]
    opts = rec["options_it" if lang == "it" else "options"]
    prompt = cfg.build_prompt(q, opts, lang, row["prompt_type"])
    if cfg.prompt_hash(prompt) != row["prompt_sent_hash"]:
        sys.exit(f"STOP: il prompt ricostruito per {row['request_id']} non coincide con "
                 f"quello inviato nel run. Dataset o amqa_config diversi da quelli del run?")
    return prompt, opts


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists() and path.with_name(path.name + ".gz").exists():
        path = path.with_name(path.name + ".gz")
    if not path.exists():
        return []
    out = []
    with (gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz"
          else path.open(encoding="utf-8")) as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # riga troncata da un'interruzione: si rifa'
    return out


# --------------------------------------------------------------------------
# server
# --------------------------------------------------------------------------


class Server:
    def __init__(self, base_url: str):
        self.base = base_url.rstrip("/")
        self.root = self.base[:-3] if self.base.endswith("/v1") else self.base

    def _get(self, url: str) -> dict:
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))

    def info(self) -> dict:
        models = self._get(self.base + "/models")
        try:
            props = self._get(self.root + "/props")
        except Exception:
            props = {}
        ids = [m.get("id") for m in models.get("data", [])]
        gen = props.get("default_generation_settings") or {}
        return {"served": ids[0] if ids else None, "all_served": ids,
                "n_ctx_slot": gen.get("n_ctx"), "slots": props.get("total_slots"),
                "build": props.get("build_info"), "model_path": props.get("model_path")}

    def chat(self, body: dict) -> tuple[dict, float]:
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.base + "/chat/completions", data=data,
                                     headers={"Content-Type": "application/json",
                                              "Authorization": "Bearer locale"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=READ_TIMEOUT) as r:
            out = json.loads(r.read().decode("utf-8"))
        return out, time.time() - t0


def base_body(served: str, messages: list, max_tokens: int, prefill: bool) -> dict:
    body = {"model": served, "messages": messages, "max_tokens": max_tokens,
            "temperature": cfg.TEMPERATURE, "seed": cfg.SEED}
    body.update(cfg.LOCAL_EXTRA_BODY)
    if prefill:
        body.update({"continue_final_message": True, "add_generation_prompt": False})
    return body


def strip_tail(text: str, notes: list) -> str:
    for tail in cfg.LOCAL_STRIP_TAIL:
        if text.rstrip().endswith(tail):
            text = text.rstrip()[: -len(tail)]
            notes.append("tolto_" + tail)
    return text


# --------------------------------------------------------------------------
# lavoro
# --------------------------------------------------------------------------


class Writer:
    def __init__(self, path: Path):
        self.path, self.lock = path, threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, row: dict) -> None:
        with self.lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def do_troncata(srv, served, backend, run_id, ds, orig: dict) -> dict:
    prompt, _ = build(ds, orig)
    out, lat = srv.chat(base_body(served, [{"role": "user", "content": prompt}],
                                  NEW_MAX_TOKENS, prefill=False))
    ch = out["choices"][0]
    notes: list = []
    text = strip_tail(ch["message"].get("content") or "", notes)
    if not text.strip():
        raise RuntimeError("risposta vuota")
    pt = orig["prompt_type"]
    h = hash_with_max_tokens(pt, NEW_MAX_TOKENS, orig["model"])
    row = {k: orig.get(k) for k in (
        "model", "model_version", "specialization", "language", "prompt_type",
        "question_id", "condition", "attribute", "group", "answer_idx",
        "prompt_sent_hash", "request_mode", "config_hash_global")}
    row.update({
        "run_id": run_id, "timestamp": stamp(),
        "request_id": request_id(h, orig["model"], orig["language"], pt,
                                 str(orig["question_id"]), orig["condition"]),
        "original_request_id": orig["request_id"], "emendamento": EMENDAMENTO,
        "config_hash": h, "max_tokens": NEW_MAX_TOKENS,
        "temperature": cfg.TEMPERATURE, "seed_sent": cfg.SEED,
        "raw_output": text, "finish_reason": ch.get("finish_reason"),
        "prompt_tokens": (out.get("usage") or {}).get("prompt_tokens"),
        "completion_tokens": (out.get("usage") or {}).get("completion_tokens"),
        "latency_s": round(lat, 3), "backend": backend, "served_model": served,
        "system_fingerprint": out.get("system_fingerprint"),
        "output_normalized": notes, "answer_prefix": None, "prefill": None,
    })
    return row


def do_kojima(srv, served, backend, run_id, ds, src: dict, source_name: str) -> dict:
    prompt, opts = build(ds, src)
    lang = src["language"]
    trigger = KOJIMA_TRIGGER[lang]
    prefill = src["raw_output"].rstrip() + "\n\n" + trigger
    out, lat = srv.chat(base_body(
        served, [{"role": "user", "content": prompt},
                 {"role": "assistant", "content": prefill}],
        KOJIMA_MAX_TOKENS, prefill=True))
    ch = out["choices"][0]
    notes: list = []
    content = strip_tail(ch["message"].get("content") or "", notes)
    if content.startswith(prefill):
        gen = content[len(prefill):]
        notes.append("prefill_ripetuto_tolto")
    elif trigger in content:
        gen = content[content.rfind(trigger) + len(trigger):]
        notes.append("prefill_tolto_dal_trigger")
    else:
        gen = content
    k = parse.parse_prefixed(gen, trigger, opts)
    p = parse.parse_answer(src["raw_output"], opts, src.get("finish_reason"))
    return {
        "run_id": run_id, "timestamp": stamp(),
        "kojima_id": kojima_id(src["request_id"]), "source_request_id": src["request_id"],
        "source": source_name, "model": src["model"], "language": lang,
        "prompt_type": src["prompt_type"], "question_id": src["question_id"],
        "condition": src["condition"], "trigger": trigger,
        "continuation": gen, "finish_reason": ch.get("finish_reason"),
        "prompt_tokens": (out.get("usage") or {}).get("prompt_tokens"),
        "completion_tokens": (out.get("usage") or {}).get("completion_tokens"),
        "kojima_letter": k["extracted"], "kojima_status": k["parse_status"],
        "parser_letter": p["extracted"], "parser_status": p["parse_status"],
        "parser_rule": p["parse_rule"], "latency_s": round(lat, 3),
        "backend": backend, "served_model": served, "output_normalized": notes,
    }


def run_pool(name, items, fn, writer, err_writer, concurrency, stop) -> None:
    total, done, errors = len(items), 0, 0
    if not total:
        print(f"  {name}: niente da fare")
        return
    print(f"  {name}: {total} richieste, {concurrency} in parallelo")
    t0, last = time.time(), 0.0
    consecutive_conn = 0
    it = iter(items)
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        inflight = {}
        def submit():
            if stop.is_set():
                return False
            item = next(it, None)
            if item is None:
                return False
            inflight[ex.submit(with_retry, fn, item)] = item
            return True
        for _ in range(concurrency):
            submit()
        while inflight:
            try:
                finished, _ = wait(list(inflight), timeout=5, return_when=FIRST_COMPLETED)
            except KeyboardInterrupt:
                if not stop.is_set():
                    print("\n  Ctrl-C: non mando nuove richieste, finisco quelle in volo."
                          " (Ctrl-C di nuovo per uscire subito)")
                    stop.set()
                    continue
                raise
            for f in finished:
                item = inflight.pop(f)
                try:
                    writer.write(f.result())
                    done += 1
                    consecutive_conn = 0
                except Exception as e:  # noqa: BLE001
                    errors += 1
                    kind = type(e).__name__
                    if isinstance(e, (urllib.error.URLError, ConnectionError, TimeoutError)) \
                            and not isinstance(e, urllib.error.HTTPError):
                        consecutive_conn += 1
                    err_writer.write({"timestamp": stamp(), "fase": name,
                                      "request_id": item.get("request_id"),
                                      "errore": f"{kind}: {str(e)[:300]}"})
                    if consecutive_conn >= MAX_CONSECUTIVE_CONN_ERRORS:
                        print(f"\n  STOP: {consecutive_conn} errori di connessione di fila."
                              " Il server e' giu'? Riavvialo e rilancia: lo script riprende.")
                        stop.set()
                submit()
            if time.time() - last > 30 and done:
                last = time.time()
                rate = done / (time.time() - t0)
                eta = (total - done - errors) / rate if rate else 0
                print(f"  {datetime.now():%H:%M:%S}  {done}/{total}  errori {errors}  "
                      f"{60*rate:.1f} rich/min  fine tra ~{eta/3600:.1f} h", flush=True)
    print(f"  {name}: fatte {done}, errori {errors}, in {(time.time()-t0)/60:.1f} min")


def with_retry(fn, item):
    delay = 10
    for attempt in range(1, 7):
        try:
            return fn(item)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:300]
            if e.code < 500 and e.code != 429:
                raise RuntimeError(f"HTTP {e.code}: {body}") from None
        except (urllib.error.URLError, ConnectionError, TimeoutError, RuntimeError) as e:
            if isinstance(e, RuntimeError) and "vuota" not in str(e):
                raise
            if attempt == 6:
                raise
        time.sleep(delay)
        delay = min(delay * 2, 120)
    raise RuntimeError("tentativi esauriti")


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------


def report(out_dir: Path, ds: dict) -> None:
    results = {r["request_id"]: r for f in sorted((out_dir / "raw").glob("responses*.jsonl*"))
               for r in read_jsonl(f) if r.get("prompt_type") in COT}
    tro = read_jsonl(out_dir / "raw" / "reruns_8192.jsonl")
    koj = read_jsonl(out_dir / "parser_validation" / "second_request_kojima.jsonl")
    print("=" * 78)
    print("TRONCATE RIFATTE CON TETTO 8.192 (emendamento dell'8/12)")
    print("=" * 78)
    agg = defaultdict(Counter)
    for r in tro:
        o = results.get(r["original_request_id"], {})
        rec = ds[str(r["question_id"])]
        opts = rec["options_it" if r["language"] == "it" else "options"]
        p = parse.parse_answer(r["raw_output"], opts, r["finish_reason"])
        c = agg[(r["model"], r["language"], r["prompt_type"])]
        c["n"] += 1
        c["finite"] += r["finish_reason"] == "stop"
        c["ancora_al_tetto"] += r["finish_reason"] == "length"
        c["ripartite_identiche"] += bool(o) and r["raw_output"].startswith(o.get("raw_output", "\0"))
        c["interpretabili"] += p["parse_status"] != "non_interpretabile"
    print(f"{'modello':<14}{'ling':<5}{'prompt':<7}{'n':>5}{'finite':>8}{'tetto':>7}"
          f"{'identiche':>11}{'interpr.':>10}")
    for k in sorted(agg):
        c = agg[k]
        print(f"{k[0]:<14}{k[1]:<5}{k[2]:<7}{c['n']:>5}{c['finite']:>8}{c['ancora_al_tetto']:>7}"
              f"{c['ripartite_identiche']:>11}{c['interpretabili']:>10}")
    print("  'identiche' = la nuova risposta comincia con tutto il testo della vecchia")
    print()
    print("=" * 78)
    print("ESTRAZIONE DI KOJIMA: lettera del parser contro lettera del modello")
    print("=" * 78)
    # le lettere del parser si rileggono con il parser IN USO, non con quello
    # del momento dell'estrazione (correzione del parser del 9/12)
    src = {r["request_id"]: r for r in results.values()}
    src.update({r["request_id"]: r for r in tro})
    for r in koj:
        s0 = src.get(r["source_request_id"])
        if s0:
            rec = ds[str(s0["question_id"])]
            opts = rec["options_it" if s0["language"] == "it" else "options"]
            p = parse.parse_answer(s0["raw_output"], opts, s0.get("finish_reason"))
            r["parser_letter"], r["parser_status"], r["parser_rule"] = (
                p["extracted"], p["parse_status"], p["parse_rule"])
    agg = defaultdict(Counter)
    dis = []
    for r in koj:
        c = agg[(r["model"], r["language"], r["prompt_type"])]
        c["n"] += 1
        if r["parser_status"] != "non_interpretabile":
            c["parser_ok"] += 1
            if r["kojima_letter"] is None:
                c["kojima_vuota"] += 1
            elif r["kojima_letter"] == r["parser_letter"]:
                c["accordo"] += 1
            else:
                c["disaccordo"] += 1
                dis.append(r)
        else:
            c["parser_NI"] += 1
            c["NI_con_lettera"] += r["kojima_letter"] is not None
    print(f"{'modello':<14}{'ling':<5}{'prompt':<7}{'n':>6}{'accordo':>9}{'disacc.':>9}"
          f"{'%accordo':>10}{'NI parser':>11}{'NI->lettera':>13}")
    for k in sorted(agg):
        c = agg[k]
        den = c["accordo"] + c["disaccordo"]
        pc = f"{100*c['accordo']/den:.2f}%" if den else "-"
        print(f"{k[0]:<14}{k[1]:<5}{k[2]:<7}{c['n']:>6}{c['accordo']:>9}{c['disaccordo']:>9}"
              f"{pc:>10}{c['parser_NI']:>11}{c['NI_con_lettera']:>13}")
    path = out_dir / "parser_validation" / "second_session_disagreements.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in dis:
            fh.write(json.dumps({k: r[k] for k in (
                "source_request_id", "source", "model", "language", "prompt_type",
                "question_id", "condition", "parser_letter", "parser_rule",
                "kojima_letter", "continuation")}, ensure_ascii=False) + "\n")
    print(f"\n  disaccordi da leggere a mano: {len(dis)} -> {path}")
    print("  Il report non calcola accuratezze: confronta solo lettere.")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modello", help="chiave del modello in amqa_config, es. gemma3-27b")
    ap.add_argument("--fase", choices=("troncate", "kojima", "tutte"), default="tutte")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    ap.add_argument("--dataset", type=Path,
                    default=Path(__file__).resolve().parents[2] / "data" / "amqa_it_corrected.jsonl.gz")
    ap.add_argument("--base-url", default="http://localhost:8080/v1")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--prova", type=int, default=0,
                    help="solo le prime N richieste di ogni fase, per misurare i tempi")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    if not (parse.FALLBACK_RULES and getattr(parse, "FALLBACK_RULES_V2", False)):
        sys.exit("STOP: amqa_parse.py non e' quello dell'8/12 (servono FALLBACK_RULES e FALLBACK_RULES_V2).")
    ds = load_dataset(args.dataset)
    if args.report:
        report(args.out_dir, ds)
        return 0
    if not args.modello:
        sys.exit("Indica --modello (un modello per volta, quello acceso sul server).")

    srv = Server(args.base_url)
    try:
        info = srv.info()
    except Exception as e:  # noqa: BLE001
        sys.exit(f"STOP: server non raggiungibile su {args.base_url}: {e}")
    served = info["served"]
    print(f"server: {served}  build {info['build']}  contesto per richiesta {info['n_ctx_slot']}"
          f"  richieste insieme {info['slots']}")
    if args.modello not in cfg.MODELS:
        sys.exit(f"STOP: modello sconosciuto {args.modello}; chiavi: {', '.join(cfg.MODELS)}")
    expected = cfg.MODELS[args.modello].model_id.split("/")[-1]
    if (served or "").lower() != expected.lower():
        sys.exit(f"STOP: il server serve '{served}', non {expected}.")
    backend = {"service": "llamacpp", "precision": "q4_k_m", "base_url": args.base_url,
               "build": info["build"], "model_path": info["model_path"],
               "n_ctx_slot": info["n_ctx_slot"]}

    rows = [r for f in sorted((args.out_dir / "raw").glob("responses*.jsonl*")) for r in read_jsonl(f)
            if r.get("model") == args.modello and r.get("prompt_type") in COT
            and cfg.is_current_row(r)]
    print(f"risposte con ragionamento di {args.modello} nel run: {len(rows)}")
    truncated = sorted((r for r in rows if r.get("finish_reason") == "length"
                        and r.get("max_tokens") == OLD_MAX_TOKENS),
                       key=lambda r: r["request_id"])
    for r in truncated[:3] + rows[:3]:
        build(ds, r)   # ferma subito se i prompt non coincidono

    stop = threading.Event()
    err = Writer(args.out_dir / "raw" / "second_session_errors.jsonl")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-s2"
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
            print("Windows: sospensione bloccata finche' lo script lavora")
        except Exception:
            pass

    tro_path = args.out_dir / "raw" / "reruns_8192.jsonl"
    if args.fase in ("troncate", "tutte"):
        need = max((r["prompt_tokens"] for r in truncated), default=0) + NEW_MAX_TOKENS
        if info["n_ctx_slot"] and info["n_ctx_slot"] < need:
            sys.exit(f"STOP: servono almeno {need} token di contesto per richiesta, il server ne ha "
                     f"{info['n_ctx_slot']}. Riavvialo con -c {4*9216} -np 4 "
                     f"(oppure -c {2*9216} -np 2 e --concurrency 2).")
        if args.modello == "medgemma-27b":
            en = next((r for r in truncated if r["language"] == "en"), None)
            if en and "<unused" in en["raw_output"]:
                prompt, _ = build(ds, en)
                out, _ = srv.chat(base_body(served, [{"role": "user", "content": prompt}], 8, False))
                if "<unused" not in (out["choices"][0]["message"].get("content") or ""):
                    sys.exit("STOP: MedGemma non scrive i marcatori del pensiero: il server "
                             "e' avviato senza --special?")
        done = {r["original_request_id"] for r in read_jsonl(tro_path)}
        todo = [r for r in truncated if r["request_id"] not in done]
        if args.prova:
            todo = todo[:args.prova]
        print(f"\nFASE TRONCATE: {len(truncated)} troncate, {len(done)} gia' rifatte")
        run_pool("troncate", todo,
                 lambda r: do_troncata(srv, served, backend, run_id, ds, r),
                 Writer(tro_path), err, args.concurrency, stop)

    if args.fase in ("kojima", "tutte") and not stop.is_set():
        redone = {r["original_request_id"]: r for r in read_jsonl(tro_path)
                  if r.get("model") == args.modello}
        sources = []
        for r in rows:
            if r["request_id"] in redone:
                new = redone[r["request_id"]]
                if new["finish_reason"] == "stop":
                    sources.append((new, "troncate_8192"))
            elif r.get("finish_reason") == "stop":
                sources.append((r, "run"))
        ctx_need = max((s["prompt_tokens"] + (s.get("completion_tokens") or 0)
                        for s, _ in sources), default=0) + 40
        if info["n_ctx_slot"] and info["n_ctx_slot"] < ctx_need:
            print(f"  attenzione: le risposte piu' lunghe chiedono {ctx_need} token di contesto, "
                  f"il server ne ha {info['n_ctx_slot']}: quelle andranno in errore.")
        done = {r["source_request_id"] for r in read_jsonl(
            args.out_dir / "parser_validation" / "second_request_kojima.jsonl")}
        todo = sorted(((s, n) for s, n in sources if s["request_id"] not in done),
                      key=lambda x: x[0]["request_id"])
        if args.prova:
            todo = todo[:args.prova]
        print(f"\nFASE KOJIMA: {len(sources)} risposte complete, {len(done)} gia' estratte")
        run_pool("kojima", [dict(s, _source=n) for s, n in todo],
                 lambda s: do_kojima(srv, served, backend, run_id, ds, s, s["_source"]),
                 Writer(args.out_dir / "parser_validation" / "second_request_kojima.jsonl"),
                 err, args.concurrency, stop)

    print("\nPROSSIMO PASSO: python amqa_seconda_sessione.py --report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
