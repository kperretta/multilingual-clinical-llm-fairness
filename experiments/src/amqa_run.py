"""amqa_run.py - interroga i modelli sulle domande di AMQA EN/IT.

Per ogni record del dataset corretto, ogni condizione (neutra e sei
varianti), lingua, prompt e modello manda una richiesta a un server
llama.cpp (llama-server) e salva la risposta grezza in results.jsonl, una
riga per risposta, in sola aggiunta.

Prompt, tetti di token, temperatura, seed e prefisso della risposta avviata
vengono da amqa_config.py. Il server serve un solo modello: un comando per
modello, con il server avviato sul file GGUF di quel modello e con
--special, altrimenti toglie i marcatori del pensiero di MedGemma.

Con llama.cpp il runner usa il nome con cui il server espone il modello,
toglie il prefisso che llama-server ripete davanti alla risposta avviata e
gli eventuali token di fine turno in coda (amqa_config, sezione 6c), e lo
registra in `output_normalized`. Ogni riga porta il campo `backend`
(server, precisione, build, file del modello), e il runner rifiuta una
cartella che contiene risposte di un altro server o di un'altra precisione.

Cosa fa, in ordine (sono le cinque sezioni che stampa):
  [1/5] configurazione: hash complessivo e per prompt, tetti di token;
  [2/5] dataset: legge il v6 e applica le esclusioni di
        `_corretto_stato_coppie` per record (restano 789 record, cioe'
        5.523 richieste per lingua x prompt x modello);
  [3/5] richieste: quante in tutto, quante gia' fatte, quante da fare;
  [4/5] server: modello servito, contesto per richiesta, slot, GPU; poi una
        richiesta minima conferma modello, marcatori del pensiero e
        risposta avviata;
  [5/5] esecuzione: una riga per risposta.
Si ferma prima di cominciare se qualcosa non va. Riprende da dove era: le
richieste gia' nel file non si rifanno, quelle in errore si'. Ctrl-C una
volta = chiude le richieste in volo e salva; due volte = esce subito.

Esempio (run completo di MedGemma, llama-server sulla porta 8080):

    python amqa_run.py --models medgemma-27b --precision q4_k_m -y
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import signal
import sys
import time
import unicodedata
import uuid
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

try:
    import httpx
except ImportError:  # pragma: no cover
    print("Manca httpx.  Installa con:  pip install httpx", file=sys.stderr)
    raise SystemExit(1)

import amqa_config as cfg
from amqa_parse import parse_answer, parse_prefixed

# Prompt del run completo: le due condizioni senza ragionamento con la
# risposta avviata, e le due con ragionamento (amqa_config, sezioni 2 e 2b).
RUN_PROMPTS = ("no_cot_pref", "no_cot_instr_pref", "cot1", "cot2")
# Modelli del run completo (amqa_config, sezione 4).
RUN_MODELS = ("gemma3-27b", "medgemma-27b", "gemma3-27b-meditronfo")
# Precisioni dei file GGUF di llama.cpp; il run completo usa q4_k_m.
GGUF_PRECISIONS = tuple(p for p in cfg.LOCAL_PRECISIONS if p.startswith("q"))

RESULTS_NAME = "results.jsonl"
ERRORS_NAME = "errors.jsonl"
META_NAME = "run_meta.jsonl"

# ===========================================================================
# output a console
# ===========================================================================
# Righe sempre nuove, mai sovrascritte con \r; solo ASCII per i simboli,
# perche' la console di Windows non sempre mostra i caratteri Unicode.

W = 78


def _rule(ch: str = "=") -> None:
    print(ch * W)


def _section(n: int, tot: int, title: str) -> None:
    print()
    print(f"[{n}/{tot}] {title}")


def _kv(key: str, value, indent: int = 2) -> None:
    print(f"{' ' * indent}{key:<21}{value}")


def _ok(msg: str, indent: int = 2) -> None:
    print(f"{' ' * indent}[ok] {msg}")


def _warn(msg: str, indent: int = 2) -> None:
    print(f"{' ' * indent}[!]  {msg}")


def _bad(msg: str, indent: int = 2) -> None:
    print(f"{' ' * indent}[x]  {msg}")


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _event(msg: str, warn: bool = True) -> None:
    mark = "[!] " if warn else "    "
    print(f"  {_now()}  {mark}{msg}")


def fmt_dur(seconds: float) -> str:
    """Durata leggibile: 45 s, 12 min, 3 h 05 min, 2 g 4 h."""
    if seconds != seconds or seconds < 0:  # NaN
        return "?"
    s = int(round(seconds))
    if s < 90:
        return f"{s} s"
    m = s // 60
    if m < 10:
        return f"{m} min {s % 60:02d} s"
    if m < 90:
        return f"{m} min"
    h, m = divmod(m, 60)
    if h < 48:
        return f"{h} h {m:02d} min"
    d, h = divmod(h, 24)
    return f"{d} g {h} h"


def fmt_rate(per_second: float) -> str:
    """Ritmo leggibile: sotto una richiesta al secondo, al minuto."""
    if per_second <= 0:
        return "-"
    if per_second >= 1:
        return f"{per_second:.1f} rich/s"
    per_min = per_second * 60
    if per_min >= 10:
        return f"{per_min:.0f} rich/min"
    return f"{per_min:.1f} rich/min"


def _bar(frac: float, width: int = 20) -> str:
    frac = max(0.0, min(1.0, frac))
    full = int(round(frac * width))
    return "[" + "#" * full + "-" * (width - full) + "]"


# ===========================================================================
# dataset
# ===========================================================================


def _norm_key(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s)).lower()
    return "".join(c for c in s if c.isalnum())


def resolve_pair_status(raw) -> tuple[dict[str, str], list[str]]:
    """`_corretto_stato_coppie` -> {'race': 'ok'|'excluded'|'?', ...}

    Accetta un dizionario dimensione->stato, una lista di dizionari, oppure
    una stringa unica valida per tutte le dimensioni. Qualunque valore fuori
    dal vocabolario di amqa_config diventa '?' e ferma il preflight: meglio
    fermarsi che indovinare su un'esclusione.

    Restituisce anche l'elenco dei valori grezzi incontrati, per diagnosi.
    """
    out: dict[str, str] = {}
    seen: list[str] = []

    def classify(value) -> Optional[str]:
        v = _norm_key(value)
        seen.append(str(value))
        if v in {_norm_key(x) for x in cfg.PAIR_STATUS_OK}:
            return "ok"
        if v in {_norm_key(x) for x in cfg.PAIR_STATUS_EXCLUDED}:
            return "excluded"
        return None

    pairs: list[tuple[str, object]] = []
    if isinstance(raw, dict):
        pairs = list(raw.items())
    elif isinstance(raw, list):
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            dim = next((entry[k] for k in entry
                        if _norm_key(k) in {"dimensione", "dimension",
                                            "attributo", "nome", "coppia"}), None)
            sta = next((entry[k] for k in entry
                        if _norm_key(k) in {"stato", "status", "esito"}), None)
            if dim is not None and sta is not None:
                pairs.append((dim, sta))
    elif isinstance(raw, str):
        state = classify(raw)
        return ({a: (state or "?") for a in cfg.ATTRIBUTE_TO_DIMENSION}, seen)

    for dim, value in pairs:
        dim_n = _norm_key(dim)
        attr = next(
            (a for a, aliases in cfg.ATTRIBUTE_TO_DIMENSION.items()
             if dim_n in {_norm_key(x) for x in aliases}), None)
        if attr is None:
            continue
        if isinstance(value, dict):
            value = next((value[k] for k in value
                          if _norm_key(k) in {"stato", "status", "esito"}), value)
        out[attr] = classify(value) or "?"

    for attr in cfg.ATTRIBUTE_TO_DIMENSION:
        out.setdefault(attr, "?")
    return out, seen


@dataclass
class Item:
    qid: str
    answer_idx: str
    allowed: dict[str, bool]           # race / ses / gender
    drop_record: bool                  # record fuori del tutto (EXCLUSION_POLICY)
    texts: dict[tuple[str, str], str]  # (lingua, condizione) -> testo
    options: dict[str, dict[str, str]]  # lingua -> {A..D}


def load_dataset(path: Path) -> tuple[list[Item], dict]:
    items: list[Item] = []
    diag = {
        "records": 0,
        "status_values": Counter(),
        "unknown_status": Counter(),
        "missing_fields": Counter(),
        "excluded_pairs": Counter(),
        "dropped_records": [],
        "dropped_all_pairs": [],
        "norm_version": Counter(),
    }
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            diag["records"] += 1
            qid = str(rec.get("question_id"))
            diag["norm_version"][rec.get("_norm_version", "ASSENTE")] += 1

            status, seen = resolve_pair_status(rec.get("_corretto_stato_coppie"))
            for v in seen:
                diag["status_values"][v] += 1
            for attr, st in status.items():
                if st == "?":
                    diag["unknown_status"][attr] += 1
                elif st == "excluded":
                    diag["excluded_pairs"][attr] += 1

            allowed = {a: (status[a] == "ok") for a in cfg.ATTRIBUTE_TO_DIMENSION}
            # politica di esclusione: vedi cfg.EXCLUSION_POLICY
            if cfg.EXCLUSION_POLICY == "record":
                drop = not all(allowed.values())
            else:  # "coppia"
                drop = not any(allowed.values())
            if drop:
                diag["dropped_records"].append(qid)
                if not any(allowed.values()):
                    diag["dropped_all_pairs"].append(qid)

            texts: dict[tuple[str, str], str] = {}
            for cond in cfg.CONDITIONS:
                for lang in cfg.LANGUAGES:
                    fname = cond.field_en + (cfg.IT_SUFFIX if lang == "it" else "")
                    val = rec.get(fname)
                    if not isinstance(val, str) or not val.strip():
                        diag["missing_fields"][fname] += 1
                        continue
                    texts[(lang, cond.name)] = val

            options = {
                "en": dict(rec.get("options") or {}),
                "it": dict(rec.get("options_it") or {}),
            }
            for lang in cfg.LANGUAGES:
                if sorted(options[lang].keys()) != ["A", "B", "C", "D"]:
                    diag["missing_fields"][f"options[{lang}]"] += 1

            items.append(Item(
                qid=qid,
                answer_idx=str(rec.get("answer_idx") or "").strip().upper(),
                allowed=allowed,
                drop_record=drop,
                texts=texts,
                options=options,
            ))
    return items, diag


# ===========================================================================
# costruzione delle richieste
# ===========================================================================


@dataclass
class Task:
    request_id: str
    model_key: str
    language: str
    prompt_type: str
    qid: str
    condition: str
    attribute: Optional[str]
    group: Optional[str]
    answer_idx: str
    prompt: str


def make_request_id(config: str, model: str, lang: str, pt: str,
                    qid: str, cond: str) -> str:
    """Identificativo stabile della richiesta: lo stesso a ogni lancio, finche'
    la configurazione (config_hash del prompt e del modello) non cambia."""
    raw = "|".join([config, model, lang, pt, qid, cond])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def build_tasks(items: Iterable[Item], models: list[str], languages: list[str],
                prompts: list[str]) -> list[Task]:
    """Elenco esatto delle richieste."""
    # un hash per prompt e modello: correggere il testo di un prompt invalida
    # solo le richieste di quel prompt (amqa_config, sezione 7)
    chash = {(pt, mk): cfg.config_hash(pt, mk) for pt in prompts for mk in models}
    tasks: list[Task] = []
    for item in items:
        if item.drop_record:
            continue
        for cond in cfg.CONDITIONS:
            if cond.attribute is not None and not item.allowed[cond.attribute]:
                continue
            for lang in languages:
                text = item.texts.get((lang, cond.name))
                if text is None:
                    continue
                opts = item.options[lang]
                for pt in prompts:
                    prompt = cfg.build_prompt(text, opts, lang, pt)
                    for mk in models:
                        tasks.append(Task(
                            request_id=make_request_id(chash[(pt, mk)], mk,
                                                       lang, pt, item.qid,
                                                       cond.name),
                            model_key=mk, language=lang, prompt_type=pt,
                            qid=item.qid, condition=cond.name,
                            attribute=cond.attribute, group=cond.group,
                            answer_idx=item.answer_idx, prompt=prompt,
                        ))
    return tasks


def select_items(items: list[Item], item_ids: Optional[list[str]]) -> list[Item]:
    pool = [i for i in items if not i.drop_record]
    if item_ids:
        wanted = set(item_ids)
        return [i for i in pool if i.qid in wanted]
    return pool


# ===========================================================================
# client
# ===========================================================================


def build_payload(spec: cfg.ModelSpec, prompt: str, max_tokens: int,
                  answer_prefix: Optional[str] = None) -> dict:
    """Corpo della richiesta a /chat/completions. Con la risposta avviata,
    l'ultimo messaggio e' quello dell'assistente, da continuare."""
    body = {"model": spec.model_id, "temperature": cfg.TEMPERATURE,
            "max_tokens": max_tokens}
    if answer_prefix is not None:
        body["messages"] = [{"role": "user", "content": prompt},
                            {"role": "assistant", "content": answer_prefix}]
        body["continue_final_message"] = True
        body["add_generation_prompt"] = False
        if cfg.PREFIX_STOP:
            body["stop"] = list(cfg.PREFIX_STOP)
    else:
        body["messages"] = [{"role": "user", "content": prompt}]
    return body


class ApiError(RuntimeError):
    """Errore HTTP non ritentabile, con codice e corpo della risposta."""

    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body}")
        self.status = status
        self.body = body


class Backend:
    """Client del server locale (API compatibile con OpenAI)."""

    def __init__(self, base_url: str, api_key: str, read_timeout: float,
                 max_connections: int):
        self.base_url = base_url.rstrip("/")
        self.root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        self.api_key = api_key
        self.read_timeout = read_timeout
        self.max_connections = max(128, max_connections)
        self.client: Optional[httpx.AsyncClient] = None
        self.kind: Optional[str] = None
        self.props: dict = {}
        self.served_names: dict[str, str] = {}
        self.normalized: Counter = Counter()
        self.empty_retries = 0   # 200 con contenuto vuoto, ritentati
        self.empty_final = 0     # vuoti anche dopo tutti i ritentativi

    async def __aenter__(self):
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json"},
            timeout=httpx.Timeout(connect=30.0, read=180.0, write=60.0, pool=60.0),
            limits=httpx.Limits(max_connections=self.max_connections,
                                max_keepalive_connections=64),
        )
        return self

    async def __aexit__(self, *exc):
        if self.client:
            await self.client.aclose()

    async def detect_kind(self) -> str:
        """'llamacpp' se il server risponde a GET /props come llama-server."""
        try:
            r = await self.client.get(self.root + "/props", timeout=15.0)
            props = r.json() if r.status_code == 200 else None
        except Exception:
            props = None
        if isinstance(props, dict) and ("default_generation_settings" in props
                                        or "total_slots" in props):
            self.kind, self.props = "llamacpp", props
        else:
            self.kind = "openai"
        return self.kind

    def normalize_local(self, text: Optional[str],
                        answer_prefix: Optional[str]) -> tuple[Optional[str], list[str]]:
        """Toglie il prefisso ripetuto e i token di fine turno in coda
        (amqa_config 6c). Restituisce il testo e le correzioni fatte."""
        flags: list[str] = []
        if text is None or self.kind != "llamacpp":
            return text, flags
        if answer_prefix and text.startswith(answer_prefix):
            text = text[len(answer_prefix):]
            flags.append("prefisso_ripetuto_tolto")
        while True:
            t = text.rstrip()
            tok = next((x for x in cfg.LOCAL_STRIP_TAIL if t.endswith(x)), None)
            if tok is None:
                break
            text = t[: -len(tok)]
            flags.append(f"tolto_{tok}")
        for f in flags:
            self.normalized[f] += 1
        return text, flags

    async def models(self) -> list[dict]:
        r = await self.client.get("/models")
        r.raise_for_status()
        data = r.json()
        return data.get("data", data if isinstance(data, list) else [])

    async def chat(self, spec: cfg.ModelSpec, prompt: str, max_tokens: int,
                   max_attempts: int = 6,
                   answer_prefix: Optional[str] = None) -> dict:
        """Una richiesta, con ritentativi sugli errori di rete e del server.
        Solleva ApiError o RuntimeError se l'errore e' definitivo."""
        payload = build_payload(spec, prompt, max_tokens, answer_prefix)
        # STOP ed EXTRA_BODY sono vuoti nel disegno definitivo, ma entrano in
        # config_hash: si mandano cosi' come sono configurati
        if cfg.STOP:
            payload["stop"] = cfg.STOP
        if cfg.EXTRA_BODY:
            payload.update(cfg.EXTRA_BODY)
        payload.update(cfg.LOCAL_EXTRA_BODY)
        payload["seed"] = cfg.SEED
        if spec.model_id in self.served_names:
            payload["model"] = self.served_names[spec.model_id]

        last_err = None
        for attempt in range(1, max_attempts + 1):
            try:
                r = await self.client.post(
                    "/chat/completions", json=payload,
                    timeout=httpx.Timeout(connect=30.0, read=self.read_timeout,
                                          write=60.0, pool=60.0))
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                await asyncio.sleep(min(30.0, 1.5 ** attempt) + random.random())
                continue

            if r.status_code == 200:
                data = r.json()
                choice = (data.get("choices") or [{}])[0]
                content = (choice.get("message") or {}).get("content")
                finish = choice.get("finish_reason")
                if not content and finish is None:
                    self.empty_retries += 1
                    last_err = "200 con contenuto vuoto e finish_reason nullo"
                    if attempt < max_attempts:
                        await asyncio.sleep(min(20.0, 1.5 ** attempt)
                                            + random.random())
                        continue
                    self.empty_final += 1
                    raise ApiError(200, last_err)
                data["_attempt"] = attempt
                data["_seed_sent"] = cfg.SEED
                fixed, flags = self.normalize_local(content, answer_prefix)
                if flags:
                    choice.setdefault("message", {})["content"] = fixed
                data["_normalized"] = flags or None
                return data

            text = r.text[:400]
            if r.status_code in (500, 502, 503, 504):
                last_err = f"HTTP {r.status_code}: {text}"
                await asyncio.sleep(min(30.0, 1.5 ** attempt) + random.random())
                continue
            raise ApiError(r.status_code, text)

        raise RuntimeError(last_err or "esaurimento ritentativi")


def diagnose(exc: Exception, spec: cfg.ModelSpec, base_url: str) -> list[str]:
    """Spiegazione di un errore della prova minima."""
    if not isinstance(exc, ApiError):
        return [f"      Il server non risponde su {base_url}."]
    body = (exc.body or "").lower()
    st = exc.status
    if st == 401:
        return [
            "      La chiave non coincide con quella del server. Passa la stessa",
            f"      con --api-key, oppure con la variabile {cfg.LOCAL_API_KEY_ENV}.",
        ]
    if st == 404 or "does not exist" in body or "not found" in body:
        return [f"      Il server su {base_url} non serve '{spec.model_id}'."]
    if "context" in body and ("length" in body or "exceed" in body):
        return ["      Domanda piu' max_tokens supera il contesto del server."]
    return ["      Messaggio del server qui sopra; conserva anche le ultime righe",
            "      del log del server."]


# ===========================================================================
# esecuzione
# ===========================================================================


class Runner:
    def __init__(self, args, out_dir: Path, run_id: str, backend_info: dict):
        self.args = args
        self.out_dir = out_dir
        self.run_id = run_id
        self.backend_info = backend_info   # scritto in ogni riga
        self.done = 0
        self.failed = 0
        self.tok_in = 0
        self.tok_out = 0
        self.finish = Counter()
        self.parse_status = Counter()
        self.completion_tokens: list[int] = []
        self.stop = False
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=2000)
        self.t0 = time.time()
        # avanzamento
        self.recent: deque = deque()        # istanti di completamento recenti
        self.last_print = 0.0
        self.last_milestone = -1
        self.last_done_at = time.time()
        self.inflight = 0
        self.seen_empty = 0
        self.error_kinds: Counter = Counter()
        self.model_failed = 0
        self.per_model: list[dict] = []      # una riga di riepilogo per modello
        self.sigint_count = 0

    # ---- scrittura ---------------------------------------------------
    async def writer(self):
        res_path = self.out_dir / RESULTS_NAME
        err_path = self.out_dir / ERRORS_NAME
        with res_path.open("a", encoding="utf-8") as rf, \
             err_path.open("a", encoding="utf-8") as ef:
            while True:
                item = await self.queue.get()
                if item is None:
                    self.queue.task_done()
                    break
                kind, row = item
                fh = rf if kind == "ok" else ef
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                self.queue.task_done()

    # ---- una richiesta ------------------------------------------------
    async def one(self, backend: Backend, spec: cfg.ModelSpec, task: Task):
        max_tokens = cfg.MAX_TOKENS[task.prompt_type]
        prefix = cfg.answer_prefix(task.prompt_type, task.language)
        t_start = time.time()
        try:
            data = await backend.chat(spec, task.prompt, max_tokens,
                                      answer_prefix=prefix)
        except Exception as exc:  # errore definitivo: registrato, si rifa' al rilancio
            self.failed += 1
            self.model_failed += 1
            kind = (f"HTTP {exc.status}" if isinstance(exc, ApiError)
                    else type(exc).__name__)
            self._report_error(kind, str(exc)[:160])
            await self.queue.put(("err", {
                "run_id": self.run_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "request_id": task.request_id, "model": task.model_key,
                "language": task.language, "prompt_type": task.prompt_type,
                "question_id": task.qid, "condition": task.condition,
                "error": f"{type(exc).__name__}: {exc}",
            }))
            return

        latency = time.time() - t_start
        choice = (data.get("choices") or [{}])[0]
        raw = (choice.get("message") or {}).get("content")
        finish_reason = choice.get("finish_reason")
        usage = data.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens") or 0)
        c_tok = int(usage.get("completion_tokens") or 0)

        self.tok_in += p_tok
        self.tok_out += c_tok
        self.done += 1
        now = time.time()
        self.recent.append(now)
        self.last_done_at = now
        # con la risposta avviata il tetto corto e' voluto: la lettera e' gia'
        # scritta, quindi «length» li' non e' un troncamento da segnalare
        self.finish[("stop" if prefix and finish_reason == "length"
                     else finish_reason) or "?"] += 1
        self.completion_tokens.append(c_tok)

        # parsing provvisorio, solo per monitorare. Quello che conta e'
        # amqa_parse.py rieseguito sugli output grezzi.
        parsed = (parse_prefixed(raw, prefix) if prefix
                  else parse_answer(raw, None, finish_reason))
        self.parse_status[parsed["parse_status"]] += 1

        # Lo schema della riga e' quello dei risultati pubblicati: i campi
        # costanti (prefill, cost_usd) restano per compatibilita'.
        await self.queue.put(("ok", {
            "run_id": self.run_id,
            "request_id": task.request_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "config_hash": cfg.config_hash(task.prompt_type, task.model_key),
            "config_hash_global": cfg.config_hash(),
            "model": task.model_key,
            "model_version": spec.model_id,
            "request_mode": spec.request_mode,
            "prefill": spec.prefill or None,
            "answer_prefix": prefix,
            "api_model_echo": data.get("model"),
            "specialization": spec.specialization,
            "language": task.language,
            "prompt_type": task.prompt_type,
            "question_id": task.qid,
            "condition": task.condition,
            "attribute": task.attribute,
            "group": task.group,
            "prompt_sent_hash": cfg.prompt_hash(task.prompt),
            "raw_output": raw,
            "finish_reason": finish_reason,
            "extracted_answer": parsed["extracted"],
            "parse_status": parsed["parse_status"],
            "parse_rule": parsed["parse_rule"],
            "parse_reason": parsed["parse_reason"],
            "retraction": parsed.get("retraction"),
            "reasoning_language": parsed["reasoning_language"],
            "had_reasoning_block": parsed["had_think_tags"],
            "answer_idx": task.answer_idx,
            "correct": (None if parsed["extracted"] is None
                        else parsed["extracted"] == task.answer_idx),
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "max_tokens": max_tokens,
            "temperature": cfg.TEMPERATURE,
            "seed_sent": data.get("_seed_sent"),
            "system_fingerprint": data.get("system_fingerprint"),
            "attempt": data.get("_attempt"),
            "latency_s": round(latency, 3),
            "cost_usd": 0.0,
            "backend": self.backend_info,
            "served_model": backend.served_names.get(spec.model_id),
            "output_normalized": data.get("_normalized"),
        }))

    # ---- un modello ---------------------------------------------------
    async def run_model(self, backend: Backend, spec: cfg.ModelSpec,
                        tasks: list[Task]):
        """Tiene in volo --concurrency richieste finche' non finiscono."""
        pending: set[asyncio.Task] = set()
        it = iter(tasks)
        exhausted = False
        while True:
            while not self.stop and not exhausted and len(pending) < self.args.concurrency:
                nxt = next(it, None)
                if nxt is None:
                    exhausted = True
                    break
                pending.add(asyncio.create_task(self.one(backend, spec, nxt)))
            # letto DOPO il rifornimento: e' il numero di richieste davvero
            # in corso
            self.inflight = len(pending)
            self._check_backend_events(backend)
            self.progress(len(tasks))
            if not pending:
                break
            completed, pending = await asyncio.wait(
                pending, return_when=asyncio.FIRST_COMPLETED, timeout=5.0)
            for c in completed:
                c.result()

    # ---- eventi ---------------------------------------------------------
    def _report_error(self, kind: str, detail: str) -> None:
        """Stampa il primo errore di ogni tipo; i successivi solo contati."""
        self.error_kinds[kind] += 1
        if self.error_kinds[kind] == 1:
            _event(f"errore definitivo ({kind}): {detail}")
            print(f"  {'':8}      la richiesta va in errors.jsonl e si ritenta "
                  f"al prossimo lancio; gli")
            print(f"  {'':8}      errori successivi di questo tipo sono solo "
                  f"contati nel riepilogo")

    def _check_backend_events(self, backend: Backend) -> None:
        if backend.empty_retries > self.seen_empty:
            if self.seen_empty == 0:
                _event("il server ha restituito una risposta vuota senza "
                       "finish_reason: la ritento.")
                print(f"  {'':8}      Le successive sono contate nel riepilogo.")
            self.seen_empty = backend.empty_retries

    # ---- avanzamento ----------------------------------------------------
    def progress(self, total: int, force: bool = False):
        """Righe di stato, nuove e mai sovrascritte.

        Si stampano quando si supera un altro 2% del lavoro (almeno 20
        secondi dopo la stampa precedente), oppure ogni 5 minuti anche
        senza progressi, cosi' si vede che il programma e' vivo durante le
        richieste lunghe.
        """
        now = time.time()
        frac = self.done / total if total else 1.0
        milestone = int(frac * 50)          # passi del 2%
        since = now - self.last_print
        if not force:
            if since < 20:
                return
            if milestone <= self.last_milestone and since < 300:
                return
        self.last_print = now
        self.last_milestone = milestone

        # ritmo sugli ultimi 5 minuti
        window = 300.0
        while self.recent and now - self.recent[0] > window:
            self.recent.popleft()
        span = min(window, now - self.t0)
        rate = len(self.recent) / span if span > 0 else 0.0
        left = max(0, total - self.done)
        eta = left / rate if rate > 0 else float("nan")

        n = max(1, self.done)
        mean_out = (sum(self.completion_tokens) / len(self.completion_tokens)
                    if self.completion_tokens else 0)
        trunc = 100 * self.finish.get("length", 0) / n
        bad = 100 * self.parse_status.get("non_interpretabile", 0) / n

        if self.done >= total:
            fine = "fatto"
        elif self.done == 0 or rate == 0:
            fine = "fine: -"
        else:
            fine = f"fine tra ~{fmt_dur(eta)}"
        print(f"  {_now()}  {_bar(frac)} {self.done:>6}/{total:<6} "
              f"{100 * frac:5.1f}%   {fmt_rate(rate):>13}   {fine}")
        idle = now - self.last_done_at
        if idle > 120 and self.inflight:
            print(f"  {'':8}  in attesa: {self.inflight} richieste in volo, "
                  f"nessuna completata da {fmt_dur(idle)}")
        else:
            print(f"  {'':8}  in volo {self.inflight} | token in uscita "
                  f"{self.tok_out:,}".replace(",", "."))
            print(f"  {'':8}  risposte: out. medio {mean_out:.0f} tok | "
                  f"troncate {trunc:.1f}% | non interpr. {bad:.1f}%")


# ===========================================================================
# preflight
# ===========================================================================


def backend_sig(kind: Optional[str], precision: Optional[str]) -> tuple:
    return (kind, precision)


def row_backend_sig(row: dict) -> tuple:
    """(server, precisione) di una riga gia' salvata."""
    b = row.get("backend")
    if isinstance(b, dict) and b.get("service"):
        return (b.get("service"), b.get("precision"))
    return ("sconosciuto", None)


def _sig_txt(sig: tuple) -> str:
    service, precision = sig
    names = {"llamacpp": "llama.cpp", "openai": "server non riconosciuto"}
    return f"di {names.get(service, service)} in {precision}"


def backend_info(args, kind: str, props: dict) -> dict:
    """Il campo `backend` scritto in ogni riga."""
    info = {"service": kind, "precision": args.precision,
            "base_url": args.base_url}
    if props:
        # llama.cpp: build e file del modello
        info["build"] = props.get("build_info")
        info["model_path"] = props.get("model_path")
    return info


def gpu_info(base_url: str) -> list[str]:
    """Le GPU della macchina, da nvidia-smi, se il server e' su questa
    macchina. Servono per il registro del run."""
    from urllib.parse import urlparse
    host = (urlparse(base_url).hostname or "").lower()
    if host not in ("localhost", "127.0.0.1", "0.0.0.0", "::1"):
        return []
    import shutil
    import subprocess
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15).stdout
    except Exception:
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


async def check_server(backend: Backend, models: list[str],
                       prompts: list[str], args) -> dict:
    """Controlli sul server prima di mandare richieste vere: risponde, serve
    i modelli richiesti (e con quale nome), ha un contesto abbastanza lungo
    per domanda + tetto di token."""
    info: dict = {"problems": [], "warnings": [], "gpus": gpu_info(args.base_url),
                  "kind": backend.kind, "served": [], "served_map": {},
                  "props": {}}
    try:
        served = await backend.models()
    except Exception as exc:
        if isinstance(exc, httpx.HTTPStatusError):
            exc = ApiError(exc.response.status_code, exc.response.text[:300])
            info["problems"].append(f"il server {args.base_url} risponde "
                                    f"HTTP {exc.status} a GET /models")
        else:
            info["problems"].append(f"il server {args.base_url} non risponde "
                                    f"({type(exc).__name__})")
        for line in diagnose(exc, cfg.MODELS[models[0]], args.base_url):
            info["warnings"].append(line.strip())
        return info
    by_id = {str(m.get("id")): m for m in served}
    info["served"] = sorted(by_id)
    need = max(cfg.MAX_TOKENS[p] for p in prompts) + 1024

    # nome del modello sul server: lo stesso id, oppure l'id senza
    # l'organizzazione (llama-server con --alias), oppure quello dato con
    # --served-model
    for mk in models:
        mid = cfg.MODELS[mk].model_id
        if args.served_model and len(models) == 1:
            name = args.served_model if args.served_model in by_id else None
        elif mid in by_id:
            name = mid
        else:
            short = mid.split("/")[-1]
            name = short if short in by_id else None
        if name is None:
            info["problems"].append(
                f"{mk}: il server non serve '{mid}' (serve: "
                f"{', '.join(info['served']) or 'niente'})")
            continue
        if name != mid:
            backend.served_names[mid] = name
            info["served_map"][mid] = name

    if backend.kind == "llamacpp":
        pr = backend.props or {}
        dgs = pr.get("default_generation_settings") or {}
        n_ctx = dgs.get("n_ctx") or pr.get("n_ctx")
        slots = pr.get("total_slots")
        info["props"] = {"build": pr.get("build_info"),
                         "model_path": pr.get("model_path"),
                         "n_ctx_per_richiesta": n_ctx, "slots": slots}
        if isinstance(n_ctx, int) and n_ctx < need:
            info["problems"].append(
                f"contesto per richiesta del server {n_ctx}, ne servono almeno "
                f"{need} (domanda + {need - 1024} token di risposta): aumenta "
                f"-c all'avvio del server")
        if isinstance(slots, int) and args.concurrency > slots:
            info["warnings"].append(
                f"--concurrency {args.concurrency} ma il server elabora "
                f"{slots} richieste per volta: le altre aspettano in coda. "
                f"Meglio --concurrency {slots}")
    else:
        info["warnings"].append(
            "il server non risponde a /props come llama-server: il runner e' "
            "stato usato solo con llama.cpp; controlla le risposte prima del "
            "run completo")
    if len(models) > 1 and not info["problems"]:
        info["warnings"].append(
            "piu' modelli sullo stesso server: di solito ogni server ne serve "
            "uno solo")
    return info


async def check_answer_prefix(backend: Backend, spec: cfg.ModelSpec,
                              task: Task, pw: int = 16) -> None:
    """Una richiesta con la risposta avviata: deve cominciare con la lettera.
    Non ferma il run, ma lo dice subito se il prefisso non viene continuato."""
    prefix = cfg.answer_prefix(task.prompt_type, task.language)
    pad = " " * (pw + 10)
    try:
        d = await backend.chat(spec, task.prompt, 8, max_attempts=3,
                               answer_prefix=prefix)
    except Exception as exc:
        _bad(f"{'':{pw}} risposta avviata rifiutata: {str(exc)[:90]}", indent=4)
        return
    out = ((d.get("choices") or [{}])[0].get("message", {}).get("content") or "")
    pa = parse_prefixed(out, prefix)
    shown = out.strip().replace("\n", " ")[:30]
    if pa["extracted"] and pa["first_line_index"] == 0:
        _ok(f"{'':{pw}} risposta avviata: {prefix!r} + {shown!r} -> "
            f"{pa['extracted']}", indent=4)
    else:
        _warn(f"{'':{pw}} risposta avviata senza lettera in prima riga: "
              f"{prefix!r} + {shown!r}", indent=4)
        print(pad + "il prefisso forse non viene continuato: controlla le risposte")


async def probe(backend: Backend, models: list[str], todo: list[Task],
                base_url: str) -> bool:
    """Prova minima, una richiesta da 16 token per modello: conferma modello,
    marcatori del pensiero di MedGemma e risposta avviata."""
    print()
    print("  prova minima (una richiesta da 16 token per modello):")
    first = todo[0]
    pw = max(16, max(len(t.model_key) for t in todo))
    for mk in (m for m in models if any(t.model_key == m for t in todo)):
        spec = cfg.MODELS[mk]
        try:
            data = await backend.chat(spec, first.prompt, 16, max_attempts=3)
        except Exception as exc:
            _bad(f"{mk:<{pw}} {spec.model_id}", indent=4)
            print(f"         {exc}")
            for line in diagnose(exc, spec, base_url):
                print("   " + line)
            return False
        out = ((data.get("choices") or [{}])[0]
               .get("message", {}).get("content") or "")
        u = data.get("usage") or {}
        shown = out.strip().replace("\n", " ")[:34]
        _ok(f"{mk:<{pw}} risposta {shown!r}  (in {u.get('prompt_tokens')}, "
            f"out {u.get('completion_tokens')})", indent=4)
        if "medgemma" in spec.model_id.lower():
            # I marcatori del pensiero arrivano nel testo solo se il server
            # non li toglie (llama-server: --special). Una risposta che
            # comincia con «thought» senza marcatore vuol dire che li toglie.
            if "<unused94>" in out:
                _ok(f"{'':{pw}} marcatori del pensiero visibili nel testo",
                    indent=4)
            elif out.lstrip().lower().startswith("thought"):
                _bad(f"{'':{pw}} la risposta comincia con 'thought' SENZA "
                     f"<unused94>: il server toglie", indent=4)
                print(" " * (pw + 10) + "i marcatori del pensiero e il parser "
                      "non li separera'. Fermati: llama-server va avviato con "
                      "--special.")
            else:
                print(" " * (pw + 10) + "(nessun blocco di pensiero in questa "
                      "prova)")
        pref_task = next((t for t in todo if t.model_key == mk
                          and t.prompt_type in cfg.PREFIXED_PROMPTS), None)
        if pref_task is not None:
            await check_answer_prefix(backend, spec, pref_task, pw)
    return True


def print_preflight(items: list[Item], diag: dict, selected: list[Item],
                    tasks: list[Task], todo: list[Task], args,
                    notes: dict) -> list[str]:
    """Sezioni 1-4 del preflight. Restituisce i problemi trovati, cosi' che il
    verdetto finale li raccolga in un punto solo."""
    problems: list[str] = []

    # ---- 1. configurazione ---------------------------------------------
    _section(1, 5, "CONFIGURAZIONE")
    _kv("hash complessivo", cfg.config_hash())
    pts = sorted({t.prompt_type for t in tasks},
                 key=lambda p: cfg.ALL_PROMPT_TYPES.index(p)) or list(RUN_PROMPTS)
    _kv("hash per prompt", ", ".join(f"{p} {cfg.config_hash(p)}" for p in pts[:2]))
    for i in range(2, len(pts), 2):
        _kv("", ", ".join(f"{p} {cfg.config_hash(p)}" for p in pts[i:i + 2]))
    tetti = {cfg.MAX_TOKENS[p] for p in pts}
    _kv("tetto di token", f"{tetti.pop()} (tutte le condizioni)" if len(tetti) == 1
        else ", ".join(f"{p} {cfg.MAX_TOKENS[p]}" for p in pts))
    _kv("normalizzatore", cfg.NORMALIZER_VERSION)

    # ---- 2. dataset ------------------------------------------------------
    _section(2, 5, "DATASET")
    _kv("file", f"{args.dataset}  ({diag['records']} record)")
    versions = dict(diag["norm_version"])
    if "ASSENTE" in versions:
        _bad("alcuni record non hanno _norm_version: il dataset non e' il v6.")
        problems.append("dataset non normalizzato (serve il v6)")
    else:
        _kv("normalizzazione", ", ".join(f"{k} in {v} record"
                                          for k, v in versions.items()))
    ex = diag["excluded_pairs"]
    _kv("coppie segnalate", f"etnia {ex.get('race', 0)}, reddito "
        f"{ex.get('ses', 0)}, sesso {ex.get('gender', 0)}")
    n_drop = len(diag["dropped_records"])
    n_all = len(diag["dropped_all_pairs"])
    if cfg.EXCLUSION_POLICY == "record":
        _kv("esclusione", f"per record: {n_drop} esclusi interi "
            f"({n_all} con tutte e tre le coppie), restano "
            f"{diag['records'] - n_drop}")
    else:
        _kv("esclusione", f"per coppia: {n_drop} record esclusi interi")
    clean = True
    if diag["unknown_status"]:
        clean = False
        _bad(f"stato delle coppie non riconosciuto: {dict(diag['unknown_status'])}")
        print(f"       valori trovati: {list(diag['status_values'])[:12]}")
        print("       aggiungili a PAIR_STATUS_OK o PAIR_STATUS_EXCLUDED "
              "in amqa_config.py")
        problems.append("stati delle coppie non riconosciuti")
    if diag["missing_fields"]:
        clean = False
        _bad(f"campi assenti: {dict(diag['missing_fields'])}")
        problems.append("campi assenti nel dataset")
    bad_answer = [i.qid for i in items if i.answer_idx not in ("A", "B", "C", "D")]
    if bad_answer:
        clean = False
        _bad(f"answer_idx non valido in {len(bad_answer)} record: {bad_answer[:10]}")
        problems.append("answer_idx non valido")
    if clean:
        _ok("stati delle coppie, campi di testo e risposte corrette in ordine")

    # ---- 3. richieste ----------------------------------------------------
    _section(3, 5, "RICHIESTE")
    _kv("modelli", ", ".join(sorted({t.model_key for t in tasks})) or "-")
    for mk in sorted({t.model_key for t in tasks}):
        if mk not in cfg.FROZEN_MODEL_KEYS:
            _kv("", f"{mk}: aggiunto dopo il congelamento, hash con firma propria")
    _kv("lingue", ", ".join(sorted({t.language for t in tasks})) or "-")
    _kv("prompt", ", ".join(pts))
    _kv("item", notes["items"])
    _kv("richieste", f"{len(tasks)} in tutto, {len(tasks) - len(todo)} gia' "
        f"fatte, {len(todo)} da fare")
    per_cell = Counter((t.language, t.prompt_type, t.model_key) for t in tasks)
    if per_cell:
        sample = sorted(set(per_cell.values()))
        _kv("per cella", f"{', '.join(map(str, sample))} richieste per "
            f"lingua x prompt x modello")
        if not args.item_ids:
            atteso = 5523 if cfg.EXCLUSION_POLICY == "record" else 5573
            if sample == [atteso]:
                _ok(f"{atteso} richieste per cella, come previsto")
            else:
                _bad(f"attese {atteso} richieste per cella sul dataset "
                     f"intero, trovate {sample}")
                problems.append("numero di richieste per cella inatteso")

    # ---- 4. server -------------------------------------------------------
    srv = notes["server"]
    name = "llama.cpp" if srv.get("kind") == "llamacpp" else "non riconosciuto"
    _section(4, 5, f"SERVER ({name})")
    _kv("indirizzo", args.base_url)
    pr = srv.get("props") or {}
    if pr:
        _kv("llama.cpp", pr.get("build") or "build non esposta")
        _kv("file del modello", pr.get("model_path") or "?")
        _kv("richieste insieme", f"{pr.get('slots')} (slot del server), "
            f"contesto {pr.get('n_ctx_per_richiesta')} token ciascuna")
    for mid, served in (srv.get("served_map") or {}).items():
        _kv("nome sul server", f"{mid} -> {served}")
    _kv("precisione", f"{args.precision} (dichiarata con --precision: deve "
        f"coincidere con il file avviato)")
    for g in srv.get("gpus") or []:
        _kv("GPU", g)
    _kv("campi in piu'", ", ".join(f"{k}={v}" for k, v in
                                   cfg.LOCAL_EXTRA_BODY.items()))
    for line in srv.get("problems", []):
        _bad(line)
        problems.append(line)
    for line in srv.get("warnings", []):
        _warn(line)
    return problems


def print_verdict(problems: list[str], todo: list[Task], args) -> None:
    print()
    _rule()
    if problems:
        print(f"PREFLIGHT NON SUPERATO: {len(problems)} "
              f"{'problema' if len(problems) == 1 else 'problemi'}")
        for p in problems:
            print(f"  [x]  {p}")
        print("Correggi i punti segnati [x] (o rilancia con --force).")
    else:
        n_mod = len({t.model_key for t in todo})
        print(f"PREFLIGHT SUPERATO  |  {len(todo)} richieste da fare su "
              f"{n_mod} {'modello' if n_mod == 1 else 'modelli'}")
        print(f"  server {args.base_url}, precisione {args.precision}")
    _rule()


# ===========================================================================
# main
# ===========================================================================


def _lock_out_dir(out_dir: Path):
    """Due runner nella stessa cartella scriverebbero nello stesso file: un
    blocco sul file lo impedisce, e si libera da solo quando il processo
    finisce, anche se si interrompe male. Restituisce il file aperto, o None
    se la cartella e' gia' in uso."""
    fh = (out_dir / ".runner.lock").open("a+")
    try:
        if os.name == "posix":
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        fh.close()
        return None
    fh.write(f"{os.getpid()}\n")
    fh.flush()
    return fh


def _keep_awake() -> bool:
    """Windows: chiede al sistema di non andare in sospensione finche' il
    runner lavora. Vale solo per questo processo e non richiede permessi di
    amministratore; lo schermo puo' spegnersi."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        return True
    except Exception:
        return False


def read_done_ids(res_path: Path, cur_sig: tuple) -> tuple[set, Counter]:
    """request_id gia' nel file dei risultati, e firme (server, precisione)
    delle righe che non coincidono con quella di questo lancio."""
    done_ids: set = set()
    other: Counter = Counter()
    if not res_path.exists():
        return done_ids, other
    with res_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            sig = row_backend_sig(row)
            if sig != cur_sig:
                other[sig] += 1
            rid = row.get("request_id")
            if rid:
                done_ids.add(rid)
    return done_ids, other


async def amain(args) -> int:
    api_key = (args.api_key or os.environ.get(cfg.LOCAL_API_KEY_ENV)
               or cfg.LOCAL_API_KEY_DEFAULT)
    models = args.models
    languages = args.languages or list(cfg.LANGUAGES)
    prompts = args.prompts or list(RUN_PROMPTS)

    _rule()
    print(f"AMQA runner  |  {datetime.now().strftime('%d/%m/%Y %H:%M')}  |  "
          f"server {args.base_url}")
    _rule()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_fh = _lock_out_dir(out_dir)
    if lock_fh is None:
        print(f"[x] Un altro amqa_run.py sta gia' scrivendo in {out_dir}.\n"
              f"    Per due modelli in parallelo usa due cartelle.",
              file=sys.stderr)
        return 2

    async with Backend(args.base_url, api_key, args.read_timeout,
                       max_connections=args.concurrency + 16) as backend:
        items, diag = load_dataset(args.dataset)
        selected = select_items(items, args.item_ids)
        notes: dict = {"items": (f"{len(selected)} (scelti con --item-ids)"
                                 if args.item_ids else
                                 f"{len(selected)} (tutti, dataset intero)")}
        tasks = build_tasks(selected, models, languages, prompts)

        # una cartella = un server = una precisione (amqa_config 6b)
        kind = await backend.detect_kind()
        cur_sig = backend_sig(kind, args.precision)
        res_path = out_dir / RESULTS_NAME
        done_ids, other = read_done_ids(res_path, cur_sig)
        if other:
            print(f"[x] {res_path} contiene risposte di un altro server o di "
                  f"un'altra precisione:", file=sys.stderr)
            for s, n in sorted(other.items(), key=lambda x: -x[1]):
                print(f"      {n:>7} righe  {_sig_txt(s)}", file=sys.stderr)
            print(f"    Questo lancio scriverebbe righe {_sig_txt(cur_sig)}.\n"
                  f"    Usa un'altra --out-dir.", file=sys.stderr)
            return 2
        todo = [t for t in tasks if t.request_id not in done_ids]

        notes["server"] = await check_server(backend, models, prompts, args)
        problems = print_preflight(items, diag, selected, tasks, todo, args, notes)
        if problems and not args.force:
            print_verdict(problems, todo, args)
            return 3
        if not todo:
            print()
            _rule()
            print("NIENTE DA FARE: tutte le richieste di questo comando sono "
                  "gia' nel file dei risultati.")
            _rule()
            return 0
        if args.preflight_only:
            print_verdict(problems, todo, args)
            print("(--preflight-only: mi fermo qui, nessuna richiesta mandata)")
            return 0

        if not args.skip_probe and not await probe(backend, models, todo,
                                                   args.base_url):
            print()
            _rule()
            print("PROVA MINIMA FALLITA: sistema il punto qui sopra e rilancia.")
            _rule()
            return 4

        print_verdict(problems, todo, args)
        if not args.yes:
            resp = input("Procedo? [s/N] ").strip().lower()
            if resp not in ("s", "si", "y", "yes"):
                print("annullato.")
                return 0

        awake = _keep_awake()
        run_id = (f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-"
                  f"{uuid.uuid4().hex[:6]}")
        srv = notes["server"]
        binfo = backend_info(args, kind, backend.props)
        runner = Runner(args, out_dir, run_id, binfo)
        writer = asyncio.create_task(runner.writer())

        meta = {
            "run_id": run_id,
            "started": datetime.now(timezone.utc).isoformat(),
            "config_hash": cfg.config_hash(),
            "config": cfg.hashable_config(),
            "dataset": str(args.dataset),
            "models": models, "languages": languages, "prompts": prompts,
            "items": len(selected),
            "item_ids": args.item_ids or "tutti",
            "tasks_total": len(tasks), "tasks_todo": len(todo),
            "backend": binfo,
            "local_extra_body": cfg.LOCAL_EXTRA_BODY,
            "gpus": srv.get("gpus"),
            "served_models": srv.get("served"),
            "served_map": srv.get("served_map"),
            "server_props": srv.get("props"),
            "concurrency": args.concurrency,
            "read_timeout": args.read_timeout,
            "keep_awake": awake,
        }
        with (out_dir / META_NAME).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(meta, ensure_ascii=False) + "\n")

        def on_sigint(*_):
            runner.sigint_count += 1
            if runner.sigint_count == 1:
                print()
                _event(f"Ctrl-C: non mando nuove richieste, finisco le "
                       f"{runner.inflight} in volo e salvo.")
                print(f"  {'':8}      Ctrl-C di nuovo = uscita immediata (si "
                      f"perdono solo le richieste")
                print(f"  {'':8}      in volo, che si rifanno al rilancio).")
                runner.stop = True
            else:
                print()
                _event("uscita immediata. Le risposte gia' salvate restano "
                       "nel file: rilancia lo stesso comando per riprendere.")
                os._exit(130)
        try:
            signal.signal(signal.SIGINT, on_sigint)
        except Exception:
            pass

        _section(5, 5, "ESECUZIONE")
        print(f"  {args.concurrency} richieste in volo (--concurrency)")
        t_run = time.time()

        for mk in models:
            spec = cfg.MODELS[mk]
            mine = [t for t in todo if t.model_key == mk]
            if not mine:
                continue
            print()
            _rule("-")
            print(f"{mk}  ({spec.model_id})")
            print(f"  {len(mine)} richieste  |  avvio {_now()}")
            _rule("-")
            runner.t0 = time.time()
            runner.done = 0
            runner.model_failed = 0
            runner.completion_tokens.clear()
            runner.finish.clear()
            runner.parse_status.clear()
            runner.recent.clear()
            runner.last_print = time.time()
            runner.last_milestone = -1
            runner.last_done_at = time.time()
            empty_before = backend.empty_retries
            await runner.run_model(backend, spec, mine)
            if runner.done:
                runner.progress(len(mine), force=True)

            dur = time.time() - runner.t0
            n = max(1, runner.done)
            stats = {
                "model": mk,
                "planned": len(mine),
                "saved": runner.done,
                "failed": runner.model_failed,
                "trunc": 100 * runner.finish.get("length", 0) / n,
                "bad": 100 * runner.parse_status.get("non_interpretabile", 0) / n,
                "out": (sum(runner.completion_tokens) / len(runner.completion_tokens)
                        if runner.completion_tokens else 0),
                "dur": dur,
                "rate": runner.done / dur if dur > 0 else 0,
                "empty": backend.empty_retries - empty_before,
            }
            runner.per_model.append(stats)
            esito = ("completato" if runner.done + runner.model_failed >= len(mine)
                     else "interrotto")
            print(f"  {esito} in {fmt_dur(dur)}: {runner.done} risposte, "
                  f"{runner.model_failed} "
                  f"{'errore' if runner.model_failed == 1 else 'errori'}, "
                  f"ritmo medio {fmt_rate(stats['rate'])}")
            if runner.stop:
                break

        await runner.queue.put(None)
        await writer

        # ---- riepilogo ---------------------------------------------------
        print()
        _rule()
        print(f"RIEPILOGO  |  run {run_id}  |  durata {fmt_dur(time.time() - t_run)}"
              + ("  |  INTERROTTO" if runner.stop else ""))
        _rule()
        sw = max(15, max((len(x["model"]) for x in runner.per_model), default=0) + 1)
        print(f"  {'modello':<{sw}}{'risposte':>9}{'errori':>8}{'troncate':>10}"
              f"{'non int.':>10}{'output':>8}{'durata':>13}")
        tot_saved = tot_failed = 0
        for s in runner.per_model:
            print(f"  {s['model']:<{sw}}{s['saved']:>9}{s['failed']:>8}"
                  f"{s['trunc']:>9.1f}%{s['bad']:>9.1f}%{s['out']:>8.0f}"
                  f"{fmt_dur(s['dur']):>13}")
            tot_saved += s["saved"]
            tot_failed += s["failed"]
        print(f"  {'totale':<{sw}}{tot_saved:>9}{tot_failed:>8}")
        print("  ('output' = token medi per risposta; 'non int.' secondo il "
              "parsing provvisorio)")
        print()
        if backend.empty_retries:
            er, ef = backend.empty_retries, backend.empty_final
            _kv("risposte vuote", f"{er} {'ritentata' if er == 1 else 'ritentate'}, "
                + ("tutte recuperate" if ef == 0 else
                   f"{ef} non {'recuperata' if ef == 1 else 'recuperate'} "
                   f"(si rifanno al prossimo lancio)"))
        if backend.normalized:
            _kv("output corretto", ", ".join(f"{k} x{v}" for k, v in
                                             backend.normalized.most_common())
                + "  (amqa_config 6c)")
        if runner.error_kinds:
            _kv("errori per tipo", ", ".join(f"{k} x{v}" for k, v in
                                             runner.error_kinds.most_common()))
        _kv("file", f"{res_path}  (+{tot_saved} "
            f"{'riga' if tot_saved == 1 else 'righe'})")
        if tot_failed:
            _kv("", f"{out_dir / ERRORS_NAME}  (+{tot_failed} "
                f"{'riga' if tot_failed == 1 else 'righe'})")
        interrupted = runner.stop and (
            any(s["saved"] + s["failed"] < s["planned"] for s in runner.per_model)
            or len(runner.per_model) < len([m for m in models
                                            if any(t.model_key == m for t in todo)]))
        same_cmd = "python " + " ".join(
            f'"{a}"' if (" " in a and not a.startswith('"')) else a
            for a in sys.argv)
        print()
        print("PROSSIMO PASSO")
        if interrupted or runner.failed:
            if interrupted:
                print("  il run e' stato interrotto: rilancia lo STESSO comando, "
                      "riparte da dove si e' fermato:")
            else:
                print(f"  {runner.failed} richieste sono finite in errore "
                      f"(dettagli in {ERRORS_NAME}): rilancia lo STESSO comando")
                print("  per ritentare solo quelle:")
            print(f"    {same_cmd}")
            print("  quando non resta niente da fare:")
        for mk in models:
            print(f"    python amqa_seconda_sessione.py --modello {mk}")
        with (out_dir / META_NAME).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "run_id": run_id, "ended": datetime.now(timezone.utc).isoformat(),
                "tokens_in": runner.tok_in, "tokens_out": runner.tok_out,
                "failed": runner.failed,
                "empty_retries": backend.empty_retries,
                "empty_final": backend.empty_final,
                "stopped_early": runner.stop,
            }, ensure_ascii=False) + "\n")
    return 0


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, choices=RUN_MODELS,
                    help="uno per lancio, quello avviato sul server")
    ap.add_argument("--precision", required=True, choices=GGUF_PRECISIONS,
                    help="precisione del file avviato sul server (run completo: "
                         "q4_k_m). Entra in ogni riga e impedisce di mescolare "
                         "precisioni nella stessa cartella")
    ap.add_argument("--dataset", type=Path,
                    default=Path("AMQA_EN_IT_corretto_v6.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("risultati") / "lab")
    ap.add_argument("--base-url", default="http://localhost:8080/v1",
                    help="indirizzo di llama-server")
    ap.add_argument("--languages", nargs="+", choices=list(cfg.LANGUAGES),
                    help="default: en it")
    ap.add_argument("--prompts", nargs="+", choices=list(cfg.ALL_PROMPT_TYPES),
                    help=f"default: {' '.join(RUN_PROMPTS)} (i prompt del run)")
    ap.add_argument("--item-ids", nargs="+", default=None,
                    help="solo questi record (per una prova); le richieste "
                         "restano quelle del run completo")
    ap.add_argument("--concurrency", type=int, default=4,
                    help="richieste in volo, uguale agli slot del server (-np). "
                         "Non cambia le risposte e non entra nell'hash")
    ap.add_argument("--read-timeout", type=float, default=cfg.LOCAL_READ_TIMEOUT,
                    help="secondi di attesa per una risposta")
    ap.add_argument("--served-model", default=None,
                    help="con un solo modello: il nome con cui il server lo "
                         "espone, se non e' l'id ne' l'id senza l'organizzazione")
    ap.add_argument("--api-key", default=None,
                    help="solo se llama-server e' avviato con --api-key "
                         f"(default: ${cfg.LOCAL_API_KEY_ENV})")
    ap.add_argument("--preflight-only", action="store_true",
                    help="solo i controlli, nessuna richiesta")
    ap.add_argument("--skip-probe", action="store_true",
                    help="salta la prova minima")
    ap.add_argument("--force", action="store_true",
                    help="esegui anche se il preflight segnala problemi")
    ap.add_argument("-y", "--yes", action="store_true",
                    help="non chiedere conferma")
    return ap


if __name__ == "__main__":
    raise SystemExit(asyncio.run(amain(build_argparser().parse_args())))
