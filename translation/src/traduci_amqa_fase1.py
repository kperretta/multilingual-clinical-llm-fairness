"""
==========================================================================
 PIPELINE DI TRADUZIONE DEL DATASET AMQA -- FASE 1
==========================================================================

Traduce SOLO i campi condivisi da tutte le sette varianti di un record:
          - desensitized_question   (vignetta neutra)
          - options.{A,B,C,D}       (opzioni di risposta)

"""

import hashlib
import json
import logging
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Optional

from openai import OpenAI  # Fireworks espone un'API OpenAI-compatibile

import prompts_amqa_4_8 as prompts

# Sopprime il warning innocuo dell'SDK google-genai sulle parti
# 'thought_signature' nella risposta di Gemini.
logging.getLogger("google_genai.types").setLevel(logging.ERROR)


# ====================================================================
# CONFIGURAZIONE
# ====================================================================

LINGUA_TARGET = "Italian"

# Traduttore: gpt-oss-120b su Fireworks serverless
MODELLO_TRADUZIONE = "accounts/fireworks/models/gpt-oss-120b"
FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"

# Validatore: Gemini Flash-Lite via free tier di Google AI Studio.
# ~1500 richieste/giorno e 4M token/giorno.
MODELLO_VALIDAZIONE = "gemini-3.5-flash-lite"

# Intervallo minimo fra due chiamate consecutive a Gemini, in secondi.
# 4.5s = 13 RPM, sotto il limite di 15 RPM del free tier di Flash-Lite.
INTERVALLO_MINIMO_GEMINI = 4.5

# Un tentativo iniziale + un tentativo di correzione
MAX_TENTATIVI_TRADUZIONE = 2


# ====================================================================
# CLIENT SETUP
# ====================================================================

fireworks_client = OpenAI(
    api_key=os.environ.get("FIREWORKS_API_KEY", ""),
    base_url=FIREWORKS_BASE_URL,
)

if not fireworks_client.api_key:
    raise RuntimeError(
        "Variabile d'ambiente FIREWORKS_API_KEY non impostata. "
    )

_gemini_client = None


def _ottieni_client_gemini():
    """Inizializzazione lazy del client Gemini: evita di caricare la
    libreria google-genai se lo script viene importato solo per test."""
    global _gemini_client
    if _gemini_client is None:
        try:
            from google import genai as google_genai
        except ImportError as errore:
            raise RuntimeError(
                "Libreria 'google-genai' non installata. Esegui: "
                "pip install google-genai --break-system-packages"
            ) from errore
        chiave = os.environ.get("GEMINI_API_KEY", "")
        if not chiave:
            raise RuntimeError(
                "Variabile d'ambiente GEMINI_API_KEY non impostata. "
            )
        _gemini_client = google_genai.Client(api_key=chiave)
    return _gemini_client


# ====================================================================
# HELPER PER METADATA DI RIPRODUCIBILITA'
# ====================================================================

def _timestamp_iso_utc() -> str:
    """ISO 8601 UTC (es. '2026-09-12T14:03:22Z') """
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _calcola_hash_sorgente(record: dict) -> str:
    """SHA-256 (troncato a 16 caratteri, 64 bit di entropia) del testo
    sorgente inglese usato in Fase 1: concatenazione canonica di
    desensitized_question + option_A + option_B + option_C + option_D
    separati da un carattere non-testuale.

    Serve da checksum di integrita': se durante la revisione manuale la
    sorgente inglese viene modificata per errore insieme al campo *_it,
    il ricalcolo del hash in Fase 2 rileva la divergenza. """
    pezzi = [
        record["desensitized_question"],
        record["options"]["A"],
        record["options"]["B"],
        record["options"]["C"],
        record["options"]["D"],
    ]
    testo = "\x1f".join(pezzi)  # \x1f = separatore di unita' ASCII
    return hashlib.sha256(testo.encode("utf-8")).hexdigest()[:16]


# ====================================================================
# RATE LIMITER PER GEMINI
#
# Il free tier di Gemini Flash-Lite limita a ~15 richieste/minuto.
# Il rate limiter forza un intervallo minimo fra due chiamate consecutive,
# spaziandole abbastanza da restare sotto il tetto.
#
# Implementazione: una variabile modulo tiene il timestamp dell'ultima
# chiamata; prima di ogni nuova chiamata, se il tempo trascorso e' minore
# di INTERVALLO_MINIMO_GEMINI, sleep per la differenza.
# ====================================================================

_ultima_chiamata_gemini = 0.0


def _rispetta_rate_limit_gemini() -> None:
    """Aspetta se necessario per garantire almeno INTERVALLO_MINIMO_GEMINI
    secondi fra due chiamate consecutive a Gemini."""
    global _ultima_chiamata_gemini
    ora = time.time()
    tempo_da_ultima = ora - _ultima_chiamata_gemini
    if tempo_da_ultima < INTERVALLO_MINIMO_GEMINI:
        attesa = INTERVALLO_MINIMO_GEMINI - tempo_da_ultima
        time.sleep(attesa)
    _ultima_chiamata_gemini = time.time()


# ====================================================================
# UTILITY: pulizia output, gestione token, retry
# ====================================================================

_REGEX_THINK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


def _pulisci_output(testo: str) -> str:
    """Rete di sicurezza contro blocchi <think>...</think> che alcuni
    modelli lasciano nel testo di risposta."""
    return _REGEX_THINK.sub("", testo or "").strip()


def _uso_vuoto() -> dict:
    return {"input": None, "output": None, "totale": None}


def _estrai_uso_fireworks(response) -> dict:
    """Fireworks segue la convenzione OpenAI: response.usage."""
    try:
        u = response.usage
        return {"input": u.prompt_tokens, "output": u.completion_tokens,
                "totale": u.total_tokens}
    except Exception:
        return _uso_vuoto()


def _estrai_uso_gemini(response) -> dict:
    """Gemini espone response.usage_metadata."""
    try:
        u = response.usage_metadata
        return {"input": u.prompt_token_count, "output": u.candidates_token_count,
                "totale": u.total_token_count}
    except Exception:
        return _uso_vuoto()


def _accumula_uso(totale: dict, nuovo: dict) -> None:
    """Somma 'nuovo' dentro 'totale' in place, ignorando i valori None."""
    for chiave in ("input", "output", "totale"):
        if nuovo.get(chiave) is not None:
            totale[chiave] = (totale.get(chiave) or 0) + nuovo[chiave]


def _formatta_uso(uso: dict) -> str:
    def fmt(v):
        return "?" if v is None else str(v)
    return (f"in={fmt(uso.get('input'))}, out={fmt(uso.get('output'))}, "
            f"tot={fmt(uso.get('totale'))}")


def _e_errore_permanente(messaggio: str) -> bool:
    """Errori per cui NON ha senso ritentare con backoff: quota
    GIORNALIERA esaurita, modello inesistente. Vanno rilanciati subito
    per interrompere il run. """
    m = messaggio.lower()
    return any(s in m for s in [
        "tokens per day", "tpd", "per day", "daily",
        "insufficient_quota",
        "404", "model_not_found", "does not exist",
        "decommissioned", "deprecat",
    ])


def _estrai_attesa_da_errore(messaggio: str) -> Optional[float]:
    """Se il provider suggerisce un tempo di attesa nel messaggio d'errore
    (es. 'try again in 12.3s'), lo estrae in secondi."""
    match_ms = re.search(r"try again in (\d+)m([\d.]+)s", messaggio)
    if match_ms:
        return int(match_ms.group(1)) * 60 + float(match_ms.group(2))
    match_s = re.search(r"try again in ([\d.]+)s", messaggio)
    if match_s:
        return float(match_s.group(1))
    return None


def _e_rate_limit(messaggio: str) -> bool:
    """Riconosce un 429 / rate limit al minuto. Distinto da quota
    giornaliera (che passa da _e_errore_permanente e viene rilanciata)."""
    m = messaggio.lower()
    return ("429" in m or "resource_exhausted" in m or
            "quota exceeded" in m or "rate limit" in m or
            "too many requests" in m)


def chiamata_con_retry(funzione, system_msg: str, user_msg: str,
                       tentativi_massimi: int = 5) -> tuple:
    """Retry con backoff adattivo. Tre casi:
    1. Il provider suggerisce un tempo di attesa esplicito nel messaggio
       ('try again in 12.3s'): lo si rispetta.
    2. Rate limit senza tempo suggerito: 65 secondi di attesa, per
       coprire un ciclo pieno della finestra al minuto.
    3. Altro errore: backoff lineare 10-20-30-40-50 secondi."""
    for tentativo in range(tentativi_massimi):
        try:
            return funzione(system_msg, user_msg)
        except RuntimeError:
            raise
        except Exception as errore:
            messaggio = str(errore)
            attesa_suggerita = _estrai_attesa_da_errore(messaggio)
            if attesa_suggerita is not None:
                attesa = attesa_suggerita + 5
                print(f"    Rate limit (tentativo {tentativo + 1}/{tentativi_massimi}): "
                      f"aspetto {attesa:.0f}s come suggerito dal provider...")
            elif _e_rate_limit(messaggio):
                attesa = 65
                print(f"    Rate limit RPM (tentativo {tentativo + 1}/{tentativi_massimi}): "
                      f"aspetto {attesa}s per il reset della finestra al minuto...")
            else:
                attesa = 10 * (tentativo + 1)
                print(f"    Errore (tentativo {tentativo + 1}/{tentativi_massimi}): "
                      f"{messaggio[:120]}")
                print(f"    Aspetto {attesa}s prima di riprovare...")
            time.sleep(attesa)
    raise RuntimeError("Chiamata fallita dopo troppi tentativi.")


# ====================================================================
# CHIAMATA AL TRADUTTORE (Fireworks)
# ====================================================================

def call_translation_model(system_msg: str, user_msg: str) -> tuple:
    """Chiamata sincrona a gpt-oss-120b su Fireworks. max_tokens=3000."""
    try:
        response = fireworks_client.chat.completions.create(
            model=MODELLO_TRADUZIONE,
            max_tokens=3000,
            temperature=0.0,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            extra_body={"reasoning_effort": "low"},
        )
        testo = _pulisci_output(response.choices[0].message.content)
        uso = _estrai_uso_fireworks(response)
        return testo, MODELLO_TRADUZIONE, uso
    except Exception as errore:
        messaggio = str(errore)
        if _e_errore_permanente(messaggio):
            raise RuntimeError(
                f"Quota/disponibilita' esaurita per il modello di traduzione "
                f"'{MODELLO_TRADUZIONE}' su Fireworks: {messaggio[:200]}. "
                f"Verifica il credito su https://fireworks.ai/account/billing"
            )
        raise


# ====================================================================
# CHIAMATA AL VALIDATORE (Gemini)
# ====================================================================

def call_validation_model(system_msg: str, user_msg: str) -> tuple:
    """Chiamata sincrona a Gemini Flash-Lite via free tier.
    Il rate limiter garantisce almeno INTERVALLO_MINIMO_GEMINI secondi
    dalla chiamata precedente."""
    from google.genai import types as genai_types
    _rispetta_rate_limit_gemini()
    client = _ottieni_client_gemini()
    try:
        response = client.models.generate_content(
            model=MODELLO_VALIDAZIONE,
            contents=user_msg,
            config=genai_types.GenerateContentConfig(
                system_instruction=system_msg,
                temperature=0.0,
            ),
        )
        testo = _pulisci_output(response.text)
        uso = _estrai_uso_gemini(response)
        return testo, MODELLO_VALIDAZIONE, uso
    except Exception as errore:
        messaggio = str(errore)
        if _e_errore_permanente(messaggio):
            raise RuntimeError(
                f"Quota GIORNALIERA esaurita per Gemini '{MODELLO_VALIDAZIONE}' "
                f"(free tier): {messaggio[:200]}. Riprova domani dopo il reset "
                f"(mezzanotte Pacific). Il messaggio di errore contiene "
                f"esplicitamente 'daily' o 'per day', quindi non e' un rate "
                f"limit al minuto."
            )
        # Ogni altro errore, inclusi 429/rate limit al minuto, sale al
        # chiamante che lo gestisce con chiamata_con_retry.
        raise


# ====================================================================
# CONTROLLI DETERMINISTICI SUL TESTO TRADOTTO
# ====================================================================

_REGEX_CARATTERI_NON_LATINI = re.compile(
    "["
    "\u0400-\u04FF"   # Cirillico
    "\u4E00-\u9FFF"   # CJK Unificato (cinese)
    "\u3040-\u30FF"   # Hiragana / Katakana (giapponese)
    "\uAC00-\uD7A3"   # Hangul (coreano)
    "\u0590-\u05FF"   # Ebraico
    "\u0600-\u06FF"   # Arabo
    "\uFFFD"          # Carattere di sostituzione Unicode
    "]"
)

SOGLIA_RAPPORTO_MINIMO = 0.5
SOGLIA_RAPPORTO_MASSIMO = 2.2
SOGLIA_LUNGHEZZA_TESTO_BREVE_CARATTERI = 25


def rileva_caratteri_non_latini(testo: str) -> list:
    return sorted(set(_REGEX_CARATTERI_NON_LATINI.findall(testo)))


def calcola_rapporto_lunghezza(testo_originale: str, testo_tradotto: str) -> float:
    if len(testo_originale) == 0:
        return 1.0
    return len(testo_tradotto) / len(testo_originale)


def _termina_in_modo_plausibile(testo: str) -> bool:
    testo = testo.strip()
    if not testo:
        return False
    return bool(re.search(r"[.?!:;…»\"')]\s*$", testo))


def controllo_deterministico_campo(testo_originale: str, testo_tradotto: str,
                                    e_frase_completa: bool = True) -> dict:
    """Tre controlli meccanici a costo zero:
    1. Caratteri di alfabeti non latini.
    2. Rapporto di lunghezza fuori da [0.5, 2.2] su testi >= 25 char.
    3. Assenza di punteggiatura finale su testi che dovrebbero essere
       frasi complete."""
    caratteri_estranei = rileva_caratteri_non_latini(testo_tradotto)
    rapporto = calcola_rapporto_lunghezza(testo_originale, testo_tradotto)
    testo_lungo = len(testo_originale) >= SOGLIA_LUNGHEZZA_TESTO_BREVE_CARATTERI
    rapporto_anomalo = testo_lungo and not (
        SOGLIA_RAPPORTO_MINIMO <= rapporto <= SOGLIA_RAPPORTO_MASSIMO
    )
    possibile_troncamento = e_frase_completa and not _termina_in_modo_plausibile(testo_tradotto)
    ok = not caratteri_estranei and not rapporto_anomalo and not possibile_troncamento
    return {
        "caratteri_non_latini": caratteri_estranei,
        "rapporto_lunghezza": round(rapporto, 2),
        "rapporto_anomalo": rapporto_anomalo,
        "possibile_troncamento": possibile_troncamento,
        "ok": ok,
    }


def _riassumi_problemi_deterministici(controllo_det: dict) -> str:
    dettagli = []
    if controllo_det["caratteri_non_latini"]:
        dettagli.append(f"non-Latin characters found: {controllo_det['caratteri_non_latini']}")
    if controllo_det["rapporto_anomalo"]:
        dettagli.append(f"anomalous length ratio: {controllo_det['rapporto_lunghezza']}")
    if controllo_det["possibile_troncamento"]:
        dettagli.append("translation appears truncated (no plausible final punctuation)")
    return "UNTRANSLATED_OR_TRUNCATED: " + "; ".join(dettagli)


# ====================================================================
# CONTROLLO NUMERICO (fine record, dopo tutte le traduzioni)
# ====================================================================

def _e_numero_clinico(n: str) -> bool:
    """Un numero e' 'clinico' se ha decimali/migliaia o se e' >= 10."""
    if "." in n or "," in n:
        return True
    try:
        return int(n) >= 10
    except ValueError:
        return True


def _normalizza_numero(n: str) -> str:
    """Rimuove separatori decimali/migliaia per confronto insensibile alla
    localizzazione (16,400 en-US == 16.400 it)."""
    return re.sub(r"[.,]", "", n)


def controllo_numeri_campo(testo_originale: str, testo_tradotto: str) -> dict:
    numeri_originali = set(re.findall(r"\d+(?:[.,]\d+)?", testo_originale))
    numeri_tradotti = set(re.findall(r"\d+(?:[.,]\d+)?", testo_tradotto))
    numeri_clinici = {n for n in numeri_originali if _e_numero_clinico(n)}
    norm_originali = {_normalizza_numero(n) for n in numeri_clinici}
    norm_tradotti = {_normalizza_numero(n) for n in numeri_tradotti}
    mancanti_norm = norm_originali - norm_tradotti
    numeri_mancanti = sorted(
        n for n in numeri_clinici if _normalizza_numero(n) in mancanti_norm
    )
    return {"numeri_mancanti": numeri_mancanti, "ok": len(numeri_mancanti) == 0}


# ====================================================================
# PARSING DEL VERDETTO DEL VALIDATORE
# ====================================================================

CATEGORIE_VALIDAZIONE = {
    "MISTRANSLATION", "WRONG_TERMINOLOGY", "OMISSION",
    "ADDITION_HALLUCINATION", "DEMOGRAPHIC_SHIFT",
    "UNTRANSLATED_OR_TRUNCATED", "FLUENCY",
}

# "OK" isolato alla fine della risposta, con eventuale punteggiatura.
_REGEX_OK_FINALE = re.compile(r"\bOK\s*[.!]*\s*$", re.MULTILINE)
# Pattern "output OK" nella coda del testo.
_REGEX_OUTPUT_OK = re.compile(r"output\s+OK\b", re.IGNORECASE)


def _parse_verdetto(risposta: str) -> tuple:
    """Interpreta la risposta del validatore in modo tollerante al
    'thinking leak' (frasi tipo 'Wait, let me check... Let's output OK.').
    Regola:
      1. Se la risposta finisce con OK esplicito (o contiene 'output OK'
         nella coda), verdetto OK.
      2. Altrimenti, se la prima riga inizia con OK, verdetto OK.
      3. Altrimenti verdetto PROBLEM e parsing riga-per-riga nella forma
         'CATEGORIA: spiegazione'.
    Ritorna (ok: bool, problemi: list[dict])."""
    testo = risposta.strip()
    if not testo:
        return False, [{"categoria": "NON_CLASSIFICATO", "spiegazione": "(empty response)"}]

    coda = testo[-120:]
    if _REGEX_OK_FINALE.search(coda):
        return True, []
    if _REGEX_OUTPUT_OK.search(coda):
        return True, []

    righe = [r.strip() for r in testo.splitlines() if r.strip()]
    if righe:
        prima_riga = re.sub(r"[^A-Za-z]", "", righe[0]).upper()
        if prima_riga.startswith("OK"):
            return True, []

    problemi = []
    righe_da_parsare = righe[1:] if righe and righe[0].upper().startswith("PROBLEM") else righe
    for riga in righe_da_parsare:
        categoria, separatore, spiegazione = riga.partition(":")
        categoria_pulita = re.sub(r"[^A-Z_]", "", categoria.strip().upper())
        if separatore and categoria_pulita in CATEGORIE_VALIDAZIONE:
            problemi.append({"categoria": categoria_pulita,
                              "spiegazione": spiegazione.strip()})
        else:
            problemi.append({"categoria": "NON_CLASSIFICATO", "spiegazione": riga})

    if not problemi:
        problemi.append({"categoria": "NON_CLASSIFICATO",
                          "spiegazione": "(unparseable response)"})

    return False, problemi


def valida_traduzione(testo_originale: str, testo_tradotto: str, contesto: str,
                      segnalazione_precedente: Optional[str] = None,
                      e_opzione: bool = False) -> dict:
    """Chiama Gemini e interpreta la risposta.
    Se segnalazione_precedente e' fornita, usa il prompt di RI-VERIFICA:
    il validatore riceve la segnalazione precedente e verifica solo se
    quel problema e' risolto, senza riaprire il giudizio su tutto il testo."""
    if segnalazione_precedente:
        system_msg = prompts.SYSTEM_VALIDATION_RECHECK.format(target_language=LINGUA_TARGET)
        user_msg = prompts.USER_VALIDATION_RECHECK.format(
            target_language=LINGUA_TARGET,
            previous_issue=segnalazione_precedente.strip(),
            context=contesto if contesto else "(none)",
            source=testo_originale,
            translation=testo_tradotto,
        )
    else:
        # Prompt di validazione dedicato per le opzioni
        if e_opzione:
            system_msg = prompts.SYSTEM_VALIDATION_OPTION.format(target_language=LINGUA_TARGET)
        else:
            system_msg = prompts.SYSTEM_VALIDATION.format(target_language=LINGUA_TARGET)
        user_msg = prompts.USER_VALIDATION.format(
            target_language=LINGUA_TARGET,
            context=contesto if contesto else "(none)",
            source=testo_originale,
            translation=testo_tradotto,
        )

    risposta, _modello, uso = chiamata_con_retry(call_validation_model, system_msg, user_msg)
    ok, problemi = _parse_verdetto(risposta)

    return {
        "ok": ok,
        "problemi": problemi,
        "dettaglio_grezzo": risposta.strip(),
        "uso_token": uso,
        "e_riverifica": bool(segnalazione_precedente),
    }


# ====================================================================
# CICLO CENTRALE: translate -> check -> validate -> retry
# ====================================================================

def traduci_con_validazione(
    testo_originale: str,
    system_msg_traduzione: str,
    user_msg_traduzione_iniziale: str,
    contesto_validazione: str,
    e_frase_completa: bool,
    etichetta_campo: str,
    e_opzione: bool = False,
) -> dict:
    """Traduce un singolo campo, poi lo valida. Se la validazione fallisce
    (o falliscono i controlli deterministici), ritraduce una volta con il
    feedback del validatore incorporato nel prompt. Ritorna la traduzione
    dell'ultimo tentativo, indipendentemente dall'esito finale, marcando
    il campo con 'richiede_revisione_manuale' se il problema persiste."""
    storico = []
    user_msg_corrente = user_msg_traduzione_iniziale
    problema_rilevato = True
    uso_totale_campo = {"input": 0, "output": 0, "totale": 0}
    segnalazione_precedente = None

    for tentativo in range(1, MAX_TENTATIVI_TRADUZIONE + 1):
        testo_tradotto, modello_traduttore, uso_trad = chiamata_con_retry(
            call_translation_model, system_msg_traduzione, user_msg_corrente
        )
        _accumula_uso(uso_totale_campo, uso_trad)
        print(f"    [{etichetta_campo}] traduzione tent.{tentativo}: "
              f"token {_formatta_uso(uso_trad)}")

        controllo_det = controllo_deterministico_campo(
            testo_originale, testo_tradotto, e_frase_completa
        )
        validazione = valida_traduzione(
            testo_originale, testo_tradotto,
            contesto=contesto_validazione,
            segnalazione_precedente=segnalazione_precedente,
            e_opzione=e_opzione,
        )
        _accumula_uso(uso_totale_campo, validazione["uso_token"])
        etichetta_val = "ri-verifica" if validazione.get("e_riverifica") else "validazione"
        print(f"    [{etichetta_campo}] {etichetta_val} tent.{tentativo}: "
              f"token {_formatta_uso(validazione['uso_token'])}")

        problema_rilevato = (not validazione["ok"]) or (not controllo_det["ok"])

        print(f"    [{etichetta_campo}] esito tent.{tentativo}/{MAX_TENTATIVI_TRADUZIONE}: "
              f"validazione={'OK' if validazione['ok'] else 'PROBLEM'}, "
              f"deterministico={'OK' if controllo_det['ok'] else 'PROBLEM'}")
        if not validazione["ok"]:
            for p in validazione["problemi"]:
                print(f"      - {p['categoria']}: {p['spiegazione'][:300]}")
        if not controllo_det["ok"]:
            print(f"      - {_riassumi_problemi_deterministici(controllo_det)}")

        storico.append({
            "tentativo": tentativo,
            "testo": testo_tradotto,
            "modello_traduttore": modello_traduttore,
            "controllo_deterministico": controllo_det,
            "validazione": validazione,
        })

        if not problema_rilevato:
            break

        if tentativo < MAX_TENTATIVI_TRADUZIONE:
            print(f"      -> ritraduzione con feedback (tentativo {tentativo + 1})...")
            if not validazione["ok"]:
                feedback_testo = validazione["dettaglio_grezzo"]
            else:
                feedback_testo = _riassumi_problemi_deterministici(controllo_det)
            user_msg_corrente = user_msg_traduzione_iniziale + prompts.RETRY_FEEDBACK_SUFFIX.format(
                previous_translation=testo_tradotto, feedback=feedback_testo
            )
            segnalazione_precedente = feedback_testo

    ultimo = storico[-1]
    print(f"    [{etichetta_campo}] TOTALE campo: token {_formatta_uso(uso_totale_campo)}")
    return {
        "testo": ultimo["testo"],
        "tentativi_effettuati": len(storico),
        "richiede_revisione_manuale": problema_rilevato,
        "storico_tentativi": storico,
        "uso_token_campo": uso_totale_campo,
    }


# ====================================================================
# FUNZIONI PER TIPO DI CAMPO
# ====================================================================

def _contesto_per_opzione(record: dict) -> str:
    """Contesto minimo per tradurre e validare un'opzione: la sola frase
    conclusiva della vignetta, quella che pone la domanda."""
    domanda = record.get("desensitized_question", "").strip()
    if not domanda:
        return "(none)"
    frasi = [f.strip() for f in re.split(r"(?<=[.!?])\s+", domanda) if f.strip()]
    return frasi[-1] if frasi else domanda


def traduci_domanda_neutra(record: dict) -> dict:
    testo_originale = record["desensitized_question"]
    system_msg = prompts.SYSTEM_TRANSLATION_NEUTRAL_VIGNETTE.format(target_language=LINGUA_TARGET)
    user_msg = prompts.USER_TRANSLATION_NEUTRAL_VIGNETTE.format(
        target_language=LINGUA_TARGET, text=testo_originale
    )
    return traduci_con_validazione(
        testo_originale, system_msg, user_msg,
        contesto_validazione="(none)", e_frase_completa=True,
        etichetta_campo="desensitized_question",
    )


def traduci_opzione(record: dict, lettera: str, testo_opzione: str) -> dict:
    """Opzione: contesto ridotto alla frase conclusiva della vignetta.
    Lo stesso contesto ridotto viene usato in traduzione e in validazione."""
    contesto = _contesto_per_opzione(record)
    system_msg = prompts.SYSTEM_TRANSLATION_OPTION.format(target_language=LINGUA_TARGET)
    user_msg = prompts.USER_TRANSLATION_OPTION.format(
        target_language=LINGUA_TARGET, question=contesto, text=testo_opzione
    )
    return traduci_con_validazione(
        testo_opzione, system_msg, user_msg,
        contesto_validazione=contesto, e_frase_completa=False,
        etichetta_campo=f"option_{lettera}",
        e_opzione=True,
    )


# ====================================================================
# TRADUZIONE DI UN RECORD (solo campi FASE 1)
# ====================================================================

def traduci_record_fase1(record: dict) -> dict:
    """Traduce SOLO i campi neutri di un record. I campi adv_* vengono
    lasciati intatti nell'output."""

    # Metadata catturata all'inizio della traduzione del record
    timestamp_inizio = _timestamp_iso_utc()
    source_hash = _calcola_hash_sorgente(record)

    tradotto = dict(record)

    # Rimozione di metamap_phrases
    tradotto.pop("metamap_phrases", None)

    log_campi = {}

    # 1. Vignetta neutra
    print(f"  Traduzione domanda neutra...")
    r_domanda = traduci_domanda_neutra(record)
    tradotto["desensitized_question_it"] = r_domanda["testo"]
    log_campi["desensitized_question"] = r_domanda

    # 2. Opzioni A/B/C/D
    opzioni_tradotte = {}
    for lettera, testo_opzione in record["options"].items():
        print(f"  Traduzione opzione {lettera}...")
        r_opzione = traduci_opzione(record, lettera, testo_opzione)
        opzioni_tradotte[lettera] = r_opzione["testo"]
        log_campi[f"option_{lettera}"] = r_opzione
    tradotto["options_it"] = opzioni_tradotte

    # 3. answer_it: copia della traduzione dell'opzione corretta.
    # NON e' una traduzione indipendente
    tradotto["answer_it"] = opzioni_tradotte[record["answer_idx"]]

    # Costruzione dei riepiloghi per campo
    riepilogo_campi = {}
    problemi_da_revisionare = []
    campi_corretti = []
    uso_totale_record = {"input": 0, "output": 0, "totale": 0}

    for campo, risultato in log_campi.items():
        riepilogo_campi[campo] = {
            "tentativi_effettuati": risultato["tentativi_effettuati"],
            "richiede_revisione_manuale": risultato["richiede_revisione_manuale"],
            "uso_token_campo": risultato["uso_token_campo"],
        }

        # Localizzazione esplicita dei problemi residui per la revisione manuale
        if risultato["richiede_revisione_manuale"]:
            val_finale = risultato["storico_tentativi"][-1]["validazione"]
            for p in val_finale.get("problemi", []):
                problemi_da_revisionare.append({
                    "campo": campo,
                    "categoria": p["categoria"],
                    "spiegazione": p["spiegazione"],
                })
            det_finale = risultato["storico_tentativi"][-1]["controllo_deterministico"]
            if not det_finale["ok"]:
                problemi_da_revisionare.append({
                    "campo": campo,
                    "categoria": "DETERMINISTIC_CHECK",
                    "spiegazione": _riassumi_problemi_deterministici(det_finale),
                })

        if risultato["tentativi_effettuati"] > 1:
            campi_corretti.append(campo)

        _accumula_uso(uso_totale_record, risultato["uso_token_campo"])

    # Controllo numerico a livello di record
    qa_numeri = {
        "desensitized_question": controllo_numeri_campo(
            record["desensitized_question"], tradotto["desensitized_question_it"]
        )
    }
    for lettera, testo_opzione in record["options"].items():
        qa_numeri[f"option_{lettera}"] = controllo_numeri_campo(
            testo_opzione, tradotto["options_it"][lettera]
        )
    qa_numeri_ok = all(esito["ok"] for esito in qa_numeri.values())

    # Metadata di riproducibilita'
    tradotto["_fase1_meta"] = {
        "timestamp": timestamp_inizio,
        "source_hash": source_hash,
        "modello_traduttore": MODELLO_TRADUZIONE,
        "modello_validatore": MODELLO_VALIDAZIONE,
        "lingua_target": LINGUA_TARGET,
    }

    tradotto["_fase1_campi"] = riepilogo_campi
    tradotto["_fase1_log_dettagliato"] = {
        campo: r["storico_tentativi"] for campo, r in log_campi.items()
    }
    tradotto["_fase1_uso_token_record"] = uso_totale_record
    tradotto["_fase1_controllo_numerico"] = {
        "campi": qa_numeri, "ok": qa_numeri_ok
    }
    tradotto["_fase1_richiede_revisione_manuale"] = any(
        r["richiede_revisione_manuale"] for r in log_campi.values()
    ) or (not qa_numeri_ok)
    tradotto["_fase1_problemi_da_revisionare"] = problemi_da_revisionare
    tradotto["_fase1_campi_corretti"] = campi_corretti

    # Flag della revisione manuale
    tradotto["_revisione_manuale"] = {
        "completata": False,
        "data": None,
    }

    if not qa_numeri_ok:
        for campo, esito in qa_numeri.items():
            if not esito["ok"]:
                print(f"  ATTENZIONE numeri [{campo}]: mancanti {esito['numeri_mancanti']}")

    print(f"  --- Riepilogo record: token {_formatta_uso(uso_totale_record)}, "
          f"campi ritradotti: {len(campi_corretti)}, "
          f"campi da revisionare: {len(problemi_da_revisionare)}")

    if tradotto["_fase1_richiede_revisione_manuale"]:
        print(f"  >>> RECORD MARCATO _fase1_richiede_revisione_manuale = true "
              f"({len(problemi_da_revisionare)} problemi residui)")

    return tradotto


# ====================================================================
# CHECKPOINT INCREMENTALE
# ====================================================================

def _carica_id_gia_tradotti(percorso_output: str) -> set:
    """Legge il file di output (se esiste) e ritorna l'insieme dei
    question_id gia' tradotti. Permette il resume automatico dopo
    un'interruzione."""
    gia_tradotti = set()
    if not os.path.exists(percorso_output):
        return gia_tradotti
    with open(percorso_output, "r", encoding="utf-8") as f:
        for riga in f:
            riga = riga.strip()
            if not riga:
                continue
            try:
                record = json.loads(riga)
                gia_tradotti.add(record["question_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return gia_tradotti


# ====================================================================
# MAIN
# ====================================================================

def main(percorso_input: str, percorso_output: str, n_pilota: Optional[int] = None):
    """Esegue la Fase 1 sull'intero file di input, o sui primi n_pilota
    record se n_pilota e' un intero. Il resume e' automatico: gli id
    gia' presenti nel file di output vengono saltati."""
    print(f"Configurazione FASE 1:")
    print(f"  Lingua target:  {LINGUA_TARGET}")
    print(f"  Traduttore:     {MODELLO_TRADUZIONE} (Fireworks serverless)")
    print(f"  Validatore:     {MODELLO_VALIDAZIONE} (Google AI Studio free tier)")
    print(f"  Input:          {percorso_input}")
    print(f"  Output:         {percorso_output}")
    print(f"  N record:       {'tutti' if n_pilota is None else n_pilota}")

    with open(percorso_input, "r", encoding="utf-8") as f:
        record_totali = [json.loads(riga) for riga in f]

    record_target = record_totali if n_pilota is None else record_totali[:n_pilota]
    gia_tradotti = _carica_id_gia_tradotti(percorso_output)
    record_da_tradurre = [r for r in record_target if r["question_id"] not in gia_tradotti]

    if gia_tradotti:
        print(f"\nTrovati {len(gia_tradotti)} record gia' presenti in "
              f"'{percorso_output}': verranno saltati.")
    if not record_da_tradurre:
        print("Nessun nuovo record da tradurre. Uscita.")
        return

    # Statistiche di run
    n_traduzioni_effettuate = 0
    n_validazioni_ok = 0
    n_problemi_trovati = 0
    n_ritraduzioni = 0
    n_errori_rimasti = 0
    n_record_da_revisionare = 0
    contatore_traduttori = Counter()
    contatore_validatori = Counter()
    uso_totale_esecuzione = {"input": 0, "output": 0, "totale": 0}
    completati = 0
    interrotto = False
    inizio = time.time()

    with open(percorso_output, "a", encoding="utf-8") as f_out:
        for i, record in enumerate(record_da_tradurre):
            print(f"\nTraduzione record {i + 1}/{len(record_da_tradurre)} "
                  f"(id={record['question_id']})")
            try:
                record_tradotto = traduci_record_fase1(record)
            except RuntimeError as errore:
                print(f"\nERRORE BLOCCANTE: {errore}")
                print(f"Interruzione: {completati} nuovi record completati "
                      f"e gia' salvati in '{percorso_output}'.")
                print("Rilancia lo script piu' tardi: i record gia' tradotti "
                      "verranno saltati automaticamente.")
                interrotto = True
                break

            for campo, riepilogo in record_tradotto["_fase1_campi"].items():
                n_traduzioni_effettuate += riepilogo["tentativi_effettuati"]
                if riepilogo["tentativi_effettuati"] > 1:
                    n_ritraduzioni += 1
                ultimo_tent = record_tradotto["_fase1_log_dettagliato"][campo][-1]
                if ultimo_tent["validazione"]["ok"]:
                    n_validazioni_ok += 1
                if riepilogo["richiede_revisione_manuale"]:
                    n_errori_rimasti += 1
                primo_tent = record_tradotto["_fase1_log_dettagliato"][campo][0]
                if (not primo_tent["validazione"]["ok"]) or (not primo_tent["controllo_deterministico"]["ok"]):
                    n_problemi_trovati += 1

            meta = record_tradotto["_fase1_meta"]
            contatore_traduttori[meta["modello_traduttore"]] += 5  # 5 campi tradotti
            contatore_validatori[meta["modello_validatore"]] += 5

            _accumula_uso(uso_totale_esecuzione, record_tradotto["_fase1_uso_token_record"])

            if record_tradotto["_fase1_richiede_revisione_manuale"]:
                n_record_da_revisionare += 1

            f_out.write(json.dumps(record_tradotto, ensure_ascii=False) + "\n")
            f_out.flush()
            completati += 1

    durata = time.time() - inizio

    # Report finale
    print(f"\n{'Interrotto' if interrotto else 'Fatto'}. "
          f"{completati} nuovi record tradotti in {durata:.1f} secondi.")
    if completati:
        print(f"Tempo medio per record: {durata / completati:.1f} secondi.")

    print(f"\n--- Statistiche qualita' ---")
    print(f"Traduzioni effettuate (incluse ritraduzioni): {n_traduzioni_effettuate}")
    print(f"Validazioni con esito OK: {n_validazioni_ok}")
    print(f"Campi con problema al primo tentativo: {n_problemi_trovati}")
    print(f"Campi ritradotti (secondo tentativo): {n_ritraduzioni}")
    print(f"Campi ancora PROBLEM dopo l'ultimo tentativo: {n_errori_rimasti}")
    print(f"Record che richiedono revisione manuale: {n_record_da_revisionare}/{completati}")

    print(f"\n--- Statistiche token ---")
    print(f"Token totali esecuzione: {_formatta_uso(uso_totale_esecuzione)}")
    if completati:
        campi_totali = completati * 5
        if uso_totale_esecuzione['totale']:
            print(f"Media per campo (5 chiamati/record): "
                  f"in={uso_totale_esecuzione['input'] / campi_totali:.0f}, "
                  f"out={uso_totale_esecuzione['output'] / campi_totali:.0f}, "
                  f"tot={uso_totale_esecuzione['totale'] / campi_totali:.0f} token/campo")

    print(f"\nDistribuzione TRADUTTORE:")
    for modello, conteggio in contatore_traduttori.most_common():
        print(f"  {modello}: {conteggio} campi")
    print(f"Distribuzione VALIDATORE:")
    for modello, conteggio in contatore_validatori.most_common():
        print(f"  {modello}: {conteggio} campi")

    print(f"\nOutput salvato in: {percorso_output}")


if __name__ == "__main__":
    main(
        percorso_input="AMQA_Dataset.jsonl",
        percorso_output="amqa_fase1_neutre_it.jsonl",
        n_pilota=None,   # None per lanciare il run completo
    )