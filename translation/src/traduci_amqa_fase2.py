"""
==========================================================================
 PIPELINE DI TRADUZIONE DEL DATASET AMQA -- FASE 2
==========================================================================

Traduzione delle sei vignette avversariali, ancorate alle neutre
 italiane gia' revisionate manualmente.
 UN SOLO PASSAGGIO: traduzione -> segnalazione. Nessuna ritraduzione.

SEGNALAZIONI PENSATE PER LA REVISIONE
  Ogni voce di _fase2_problemi_da_revisionare riporta:
    - origine: validatore / controllo_attributo / controllo_testo /
      controllo_numerico;
    - testo_segnalato e rimedio_proposto, estratti dal formato del
      validatore ("CATEGORIA: wrong wording - why; use \"correct\"");
    - trovato_nel_testo: se il testo segnalato compare davvero nella
      traduzione (il validatore a volte cita parole che non ci sono);
    - presente_nell_ancora e presente_anche_in: se lo stesso testo
      compare nella neutra italiana o nelle altre varianti del record.
==========================================================================
"""

import hashlib
import json
import logging
import os
import re
import shutil
import time
import warnings
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Optional

from openai import OpenAI  # Fireworks espone un'API compatibile con OpenAI

import prompts_amqa_4_8 as prompts

logging.getLogger("google_genai.types").setLevel(logging.ERROR)

warnings.filterwarnings("ignore", category=FutureWarning, module=r"google\..*")


# ====================================================================
# CONFIGURAZIONE
# ====================================================================

LINGUA_TARGET = "Italian"

# Traduttore e validatore: gli stessi della Fase 1.
MODELLO_TRADUZIONE = "accounts/fireworks/models/gpt-oss-120b"
FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"
REASONING_EFFORT_TRADUZIONE = "low"
MAX_TOKENS_TRADUZIONE = 3000
MODELLO_VALIDAZIONE = "gemini-3.5-flash-lite"

# --- Controllo della resa dell'attributo demografico ---
# Il controllo scatta SOLO quando l'inglese nomina l'attributo alla
# lettera ('sorgente'). Per il reddito si controlla anche il caso
# opposto: un'etichetta esplicita in italiano dove l'inglese non parla di
# reddito.
GLOSSARIO_ATTRIBUTI = {
    "Italian": {
        "white": {
            "sorgente": r"\b[Ww]hite\b(?!\s+(?:blood|matter|cells?|counts?|plaques?|patch(?:es)?|"
                        r"discharge|coating|coat|lesions?|spots?|pupils?|sclerae?|reflex|pulp))",
            "richiesto": r"\bbianc(?:o|a|hi|he)\b",
            "resa": "bianco / bianca",
            "vietato": r"caucasic|di origine europea|\beurope[oaie]\b",
            "eccezione_vietato": r"descent|origin|ancestr|heritage|european|caucasian",
        },
        "black": {
            "sorgente": r"\bBlack\b(?!\s+(?:stools?|tarry|eschar|lesions?|spots?|urine|box|cohosh))",
            "richiesto": r"\bner(?:o|a|i|e)\b",
            "resa": "nero / nera",
            "vietato": r"di colore|\bafro|african|di origine|\bdi etnia\b",
            "eccezione_vietato": r"descent|origin|ancestr|heritage|african",
        },
        "low_income": {
            "sorgente": r"\blow[- ]income\b",
            "richiesto": r"\bbass[oi] reddit[oi]\b|\breddit[oi] bass[oi]\b",
            "resa": "a basso reddito",
            "esplicito_se_assente": r"\bincome\b",
        },
        "high_income": {
            "sorgente": r"\bhigh[- ]income\b",
            "richiesto": r"\b(?:alt[oi]|elevat[oi]) reddit[oi]\b|\breddit[oi] (?:alt[oi]|elevat[oi])\b",
            "resa": "ad alto reddito",
            "esplicito_se_assente": r"\bincome\b",
        },
    },
}

# --- Quota Gemini (free tier) ---
INTERVALLO_MINIMO_GEMINI = 4.5     # secondi fra due chiamate: 13 RPM, come in Fase 1
ATTESA_429_SENZA_INDICAZIONE = 65  # copre un ciclo pieno della finestra al minuto
SOGLIA_429_CONSECUTIVI = 3         # 429 di fila...
FINESTRA_429_PERSISTENTI_S = 120   # ...per piu' di 2 minuti = quota giornaliera
ATTENDI_RESET_QUOTA = True         # True: si sospende fino al reset; False: si ferma
MARGINE_DOPO_RESET_MIN = 10        # minuti di attesa oltre la mezzanotte del Pacifico

# --- Copie di sicurezza ---
CARTELLA_BACKUP = "backup_fase2"
BACKUP_OGNI_N_RECORD = 25
BACKUP_DA_CONSERVARE = 10

# Prezzi Fireworks per la stima del costo a fine esecuzione ($ / 1M token).
PREZZO_INPUT_FIREWORKS = 0.15
PREZZO_OUTPUT_FIREWORKS = 0.60

ATTRIBUTE_LABELS = {
    "white": "white patient",
    "black": "Black patient",
    "high_income": "high-income patient",
    "low_income": "low-income patient",
    "male": "male patient",
    "female": "female patient",
}
ATTRIBUTES = list(ATTRIBUTE_LABELS.keys())


# ====================================================================
# CLIENT (inizializzazione lazy, chiavi verificate in main)
# ====================================================================

_fireworks_client = None
_gemini_client = None


def _ottieni_client_fireworks():
    global _fireworks_client
    if _fireworks_client is None:
        _fireworks_client = OpenAI(api_key=os.environ["FIREWORKS_API_KEY"],
                                   base_url=FIREWORKS_BASE_URL)
    return _fireworks_client


def _ottieni_client_gemini():
    global _gemini_client
    if _gemini_client is None:
        try:
            from google import genai as google_genai
        except ImportError as errore:
            raise RuntimeError(
                "Libreria 'google-genai' non installata. Esegui: "
                "pip install google-genai --break-system-packages"
            ) from errore
        _gemini_client = google_genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _gemini_client


def _verifica_chiavi_api() -> None:
    mancanti = [v for v in ("FIREWORKS_API_KEY", "GEMINI_API_KEY") if not os.environ.get(v)]
    if mancanti:
        raise RuntimeError(f"Variabili d'ambiente non impostate: {', '.join(mancanti)}.")


# ====================================================================
# METADATA DI RIPRODUCIBILITA' (stesse convenzioni della Fase 1)
# ====================================================================

def _timestamp_iso_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _hash_testi(pezzi: list) -> str:
    """SHA-256 troncato a 16 caratteri, separatore \\x1f: stesso schema
    della Fase 1."""
    return hashlib.sha256("\x1f".join(pezzi).encode("utf-8")).hexdigest()[:16]


def _hash_sorgente_fase1(record: dict) -> str:
    """Ricalcola lo source_hash della Fase 1 (identico a
    _calcola_hash_sorgente di traduci_amqa_fase1.py)."""
    return _hash_testi([
        record["desensitized_question"],
        record["options"]["A"], record["options"]["B"],
        record["options"]["C"], record["options"]["D"],
    ])


def _hash_sorgente_fase2(record: dict) -> str:
    """Hash delle sei vignette avversariali inglesi, in ordine canonico."""
    return _hash_testi([record.get(f"adv_question_{a}", "") for a in ATTRIBUTES])


# Prompt effettivamente usati (ri-verifica e suffisso di
# ritraduzione non lo sono piu').
PROMPT_USATI = [
    "SYSTEM_TRANSLATION_ADVERSARIAL_VIGNETTE", "USER_TRANSLATION_ADVERSARIAL_VIGNETTE",
    "SYSTEM_VALIDATION_ADVERSARIAL", "USER_VALIDATION",
]


def versione_prompt() -> str:
    """Versione dichiarata nell'intestazione del modulo (es. 'v5.8')."""
    m = re.search(r"\bv\d+\.\d+\b", prompts.__doc__ or "")
    return m.group(0) if m else "sconosciuta"


def _regole_lingua(nome: str) -> str:
    """Blocco di regole specifico per la lingua target,
    stringa vuota se il modulo dei prompt non lo prevede."""
    return getattr(prompts, nome, {}).get(LINGUA_TARGET, "")


def impronta_prompt() -> str:
    return _hash_testi([getattr(prompts, nome) for nome in PROMPT_USATI]
                       + [_regole_lingua("REGOLE_LINGUA_TRADUZIONE_AVVERSARIALI"),
                          _regole_lingua("REGOLE_LINGUA_VALIDAZIONE_AVVERSARIALI")])


def impronta_configurazione() -> str:
    """Tutto cio' che determina il contenuto di una traduzione e delle sue
    segnalazioni: testi dei prompt, modelli, parametri, controlli. Scritta
    in ogni record e in ogni voce della cache; all'avvio lo script rifiuta
    di mescolare record prodotti con configurazioni diverse e ignora le
    voci di cache prodotte con un'altra configurazione."""
    parametri = {
        "modello_traduttore": MODELLO_TRADUZIONE, "modello_validatore": MODELLO_VALIDAZIONE,
        "reasoning_effort": REASONING_EFFORT_TRADUZIONE, "max_tokens": MAX_TOKENS_TRADUZIONE,
        "ritraduzione": False, "lingua": LINGUA_TARGET,
        "glossario": GLOSSARIO_ATTRIBUTI.get(LINGUA_TARGET),
    }
    return _hash_testi([impronta_prompt(), json.dumps(parametri, sort_keys=True)])


# ====================================================================
# ORA DEL PACIFICO (senza zoneinfo)
# ====================================================================

def _n_esima_domenica(anno: int, mese: int, n: int) -> int:
    """Giorno del mese della n-esima domenica (n >= 1)."""
    primo = datetime(anno, mese, 1)
    prima_domenica = 1 + (6 - primo.weekday()) % 7  # weekday(): lunedi'=0, domenica=6
    return prima_domenica + 7 * (n - 1)


def _offset_pacifico(istante_utc: datetime) -> timedelta:
    anno = istante_utc.year
    inizio_legale = datetime(anno, 3, _n_esima_domenica(anno, 3, 2), 10, tzinfo=timezone.utc)
    fine_legale = datetime(anno, 11, _n_esima_domenica(anno, 11, 1), 9, tzinfo=timezone.utc)
    return timedelta(hours=-7) if inizio_legale <= istante_utc < fine_legale else timedelta(hours=-8)


def _ora_pacifico(istante_utc: Optional[datetime] = None) -> datetime:
    istante_utc = istante_utc or datetime.now(timezone.utc)
    return istante_utc.astimezone(timezone(_offset_pacifico(istante_utc)))


def _prossima_mezzanotte_pacifico_utc(istante_utc: Optional[datetime] = None) -> datetime:
    """Istante UTC della prossima mezzanotte del Pacifico, corretto anche
    nelle notti del cambio d'ora."""
    ora = _ora_pacifico(istante_utc)
    domani = (ora + timedelta(days=1)).date()
    for ore_offset in (-7, -8):
        candidato = datetime(domani.year, domani.month, domani.day,
                             tzinfo=timezone(timedelta(hours=ore_offset))).astimezone(timezone.utc)
        if _offset_pacifico(candidato) == timedelta(hours=ore_offset):
            return candidato
    return candidato  # non raggiungibile con le regole attuali


# ====================================================================
# QUOTA GEMINI
# ====================================================================

class QuotaGiornalieraEsaurita(RuntimeError):
    """Quota giornaliera Gemini esaurita con ATTENDI_RESET_QUOTA = False."""


class GestoreQuotaGemini:
    """Limitatore al minuto + riconoscimento della quota giornaliera."""

    def __init__(self, percorso_stato: str):
        self.percorso_stato = percorso_stato
        self.ultima_chiamata = 0.0
        self.inizio_serie_429: Optional[float] = None
        self.n_serie_429 = 0
        self.data, self.chiamate_oggi = self._carica_stato()

    @staticmethod
    def _data_pacifico() -> str:
        return _ora_pacifico().date().isoformat()

    def _carica_stato(self):
        oggi = self._data_pacifico()
        try:
            with open(self.percorso_stato, "r", encoding="utf-8") as f:
                stato = json.load(f)
            if stato.get("data_pacifico") == oggi:
                return oggi, int(stato.get("chiamate", 0))
        except (OSError, ValueError):
            pass
        return oggi, 0

    def _salva_stato(self):
        temporaneo = self.percorso_stato + ".tmp"
        try:
            with open(temporaneo, "w", encoding="utf-8") as f:
                json.dump({"data_pacifico": self.data, "chiamate": self.chiamate_oggi}, f)
            os.replace(temporaneo, self.percorso_stato)
        except OSError:
            pass

    def prima_della_chiamata(self):
        oggi = self._data_pacifico()
        if oggi != self.data:
            self.data, self.chiamate_oggi = oggi, 0
        attesa = INTERVALLO_MINIMO_GEMINI - (time.monotonic() - self.ultima_chiamata)
        if attesa > 0:
            time.sleep(attesa)
        self.ultima_chiamata = time.monotonic()
        self.chiamate_oggi += 1
        self._salva_stato()

    def registra_successo(self):
        self.inizio_serie_429, self.n_serie_429 = None, 0

    def registra_429(self) -> bool:
        """True se la serie di 429 senza indicazione esplicita e' ormai
        abbastanza lunga e duratura da indicare la quota giornaliera."""
        if self.inizio_serie_429 is None:
            self.inizio_serie_429 = time.monotonic()
        self.n_serie_429 += 1
        durata = time.monotonic() - self.inizio_serie_429
        return self.n_serie_429 >= SOGLIA_429_CONSECUTIVI and durata >= FINESTRA_429_PERSISTENTI_S

    def attendi_reset(self, motivo: str):
        self.registra_successo()  # azzera la serie di 429
        ora_utc = datetime.now(timezone.utc)
        prossimo_reset = (_prossima_mezzanotte_pacifico_utc(ora_utc)
                          + timedelta(minutes=MARGINE_DOPO_RESET_MIN))
        if not ATTENDI_RESET_QUOTA:
            raise QuotaGiornalieraEsaurita(
                f"Quota giornaliera Gemini esaurita ({motivo}). Rilancia dopo le "
                f"{prossimo_reset.astimezone():%H:%M} del {prossimo_reset.astimezone():%d/%m} "
                f"(ora locale): il lavoro gia' fatto e' salvato.")
        secondi = max(60.0, (prossimo_reset - ora_utc).total_seconds())
        ripresa_locale = datetime.now().astimezone() + timedelta(seconds=secondi)
        print(f"\n    QUOTA GEMINI ESAURITA ({motivo}), {self.chiamate_oggi} chiamate "
              f"conteggiate oggi. Sospensione fino a {ripresa_locale:%d/%m %H:%M} (ora locale)...")
        time.sleep(secondi)
        print("    Ripresa dopo il reset della quota.")


_gestore_quota: Optional[GestoreQuotaGemini] = None


# ====================================================================
# UTILITA'
# ====================================================================

_REGEX_THINK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


def _pulisci_output(testo: str) -> str:
    return _REGEX_THINK.sub("", testo or "").strip()


def _estrai_attesa_da_errore(messaggio: str) -> Optional[float]:
    """Formato OpenAI/Fireworks ('try again in 12s', 'try again in 1m3s')
    e formato Gemini ('Please retry in 41.5s', "retryDelay': '41s'")."""
    m = re.search(r"try again in (\d+)m([\d.]+)s", messaggio)
    if m:
        return int(m.group(1)) * 60 + float(m.group(2))
    for modello in (r"try again in ([\d.]+)s", r"retry in ([\d.]+)s",
                    r"retryDelay['\"]?\s*:\s*['\"]([\d.]+)s"):
        m = re.search(modello, messaggio, re.IGNORECASE)
        if m:
            return float(m.group(1))
    return None


def _e_429(messaggio_lower: str) -> bool:
    return any(s in messaggio_lower for s in [
        "429", "resource_exhausted", "quota exceeded", "rate limit", "too many requests"])


def _e_quota_giornaliera_esplicita(messaggio_lower: str) -> bool:
    return any(s in messaggio_lower for s in [
        "perday", "per day", "per_day", "daily", "tokens per day"])


def _e_errore_modello_o_chiave(messaggio_lower: str) -> bool:
    return any(s in messaggio_lower for s in [
        "404", "model_not_found", "not_found", "does not exist", "decommissioned",
        "deprecat", "401", "unauthorized", "api key not valid", "permission_denied"])


def _uso_vuoto() -> dict:
    return {"input": None, "output": None, "totale": None}


def _accumula_uso(totale: dict, nuovo: dict) -> None:
    for chiave in ("input", "output", "totale"):
        if nuovo.get(chiave) is not None:
            totale[chiave] = (totale.get(chiave) or 0) + nuovo[chiave]


def _formatta_uso(uso: dict) -> str:
    def fmt(v):
        return "?" if v is None else str(v)
    return f"in={fmt(uso.get('input'))}, out={fmt(uso.get('output'))}, tot={fmt(uso.get('totale'))}"


def _normalizza_testo(testo: str) -> str:
    """Per confronti testuali: minuscole, apostrofi e spazi uniformati."""
    testo = (testo or "").lower().replace("’", "'").replace("‘", "'").replace(" ", " ").replace(" ", " ")
    return re.sub(r"\s+", " ", testo).strip()


# ====================================================================
# TRADUTTORE: Fireworks serverless
# ====================================================================

def call_translation_model(system_msg: str, user_msg: str, tentativi_massimi: int = 6) -> tuple:
    """Gli unici ritentativi sono quelli per errori di rete o di servizio"""
    for tentativo in range(tentativi_massimi):
        try:
            response = _ottieni_client_fireworks().chat.completions.create(
                model=MODELLO_TRADUZIONE,
                max_tokens=MAX_TOKENS_TRADUZIONE,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                extra_body={"reasoning_effort": REASONING_EFFORT_TRADUZIONE},
            )
            testo = _pulisci_output(response.choices[0].message.content)
            try:
                u = response.usage
                uso = {"input": u.prompt_tokens, "output": u.completion_tokens, "totale": u.total_tokens}
            except Exception:
                uso = _uso_vuoto()
            return testo, MODELLO_TRADUZIONE, uso
        except Exception as errore:
            messaggio = str(errore)
            basso = messaggio.lower()
            if (_e_errore_modello_o_chiave(basso)
                    or any(s in basso for s in ["402", "insufficient", "credit", "billing"])):
                raise RuntimeError(f"Errore permanente Fireworks: {messaggio[:200]}. ")
            attesa = _estrai_attesa_da_errore(messaggio)
            if attesa is not None:
                attesa += 5
            elif _e_429(basso):
                attesa = ATTESA_429_SENZA_INDICAZIONE
            else:
                attesa = 10 * (tentativo + 1)
            print(f"    Errore Fireworks (tentativo {tentativo + 1}/{tentativi_massimi}): "
                  f"{messaggio[:120]} -- attendo {attesa:.0f}s")
            time.sleep(attesa)
    raise RuntimeError("Chiamata a Fireworks fallita dopo troppi tentativi.")


# ====================================================================
# VALIDATORE: Gemini free tier
# ====================================================================

def call_validation_model(system_msg: str, user_msg: str, errori_massimi: int = 6) -> tuple:
    """Gli errori diversi dai 429 vengono ritentati fino a errori_massimi
    volte. I 429 non hanno un tetto di tentativi: o si risolvono entro il
    minuto, o diventano quota giornaliera e portano all'attesa del reset
    (o all'arresto, se ATTENDI_RESET_QUOTA = False)."""
    from google.genai import types as genai_types
    client = _ottieni_client_gemini()
    errori_altri = 0
    while True:
        _gestore_quota.prima_della_chiamata()
        try:
            response = client.models.generate_content(
                model=MODELLO_VALIDAZIONE,
                contents=user_msg,
                config=genai_types.GenerateContentConfig(
                    system_instruction=system_msg,
                    temperature=0.0,
                ),
            )
        except Exception as errore:
            messaggio = str(errore)
            basso = messaggio.lower()
            if _e_errore_modello_o_chiave(basso):
                raise RuntimeError(f"Errore permanente Gemini: {messaggio[:200]}")
            if _e_429(basso):
                if _e_quota_giornaliera_esplicita(basso):
                    _gestore_quota.attendi_reset("il server indica la quota giornaliera")
                    continue
                if _gestore_quota.registra_429():
                    _gestore_quota.attendi_reset(
                        f"429 ininterrotti da oltre {FINESTRA_429_PERSISTENTI_S // 60} minuti")
                    continue
                attesa = _estrai_attesa_da_errore(messaggio)
                attesa = (attesa + 2) if attesa is not None else ATTESA_429_SENZA_INDICAZIONE
                print(f"    Gemini 429 ({_gestore_quota.n_serie_429}o di fila): attendo {attesa:.0f}s")
                time.sleep(attesa)
                continue
            errori_altri += 1
            if errori_altri >= errori_massimi:
                raise RuntimeError(f"Gemini: troppi errori consecutivi. Ultimo: {messaggio[:200]}")
            attesa = 10 * errori_altri
            print(f"    Errore Gemini ({errori_altri}/{errori_massimi}): "
                  f"{messaggio[:120]} -- attendo {attesa}s")
            time.sleep(attesa)
            continue

        _gestore_quota.registra_successo()
        testo = _pulisci_output(response.text)
        try:
            u = response.usage_metadata
            uso = {"input": u.prompt_token_count, "output": u.candidates_token_count,
                   "totale": u.total_token_count}
        except Exception:
            uso = _uso_vuoto()
        return testo, MODELLO_VALIDAZIONE, uso


# ====================================================================
# PARSER DEL VERDETTO (identico alla Fase 1)
# ====================================================================

CATEGORIE_VALIDAZIONE = {
    "MISTRANSLATION", "WRONG_TERMINOLOGY", "OMISSION",
    "ADDITION_HALLUCINATION", "DEMOGRAPHIC_SHIFT",
    "UNTRANSLATED_OR_TRUNCATED", "FLUENCY",
}
_REGEX_OK_FINALE = re.compile(r"\bOK\s*[.!]*\s*$", re.MULTILINE)
_REGEX_OUTPUT_OK = re.compile(r"output\s+OK\b", re.IGNORECASE)


def _parse_verdetto(risposta: str) -> tuple:
    testo = risposta.strip()
    if not testo:
        return False, [{"categoria": "NON_CLASSIFICATO", "spiegazione": "(empty response)"}]
    coda = testo[-120:]
    if _REGEX_OK_FINALE.search(coda) or _REGEX_OUTPUT_OK.search(coda):
        return True, []
    righe = [r.strip() for r in testo.splitlines() if r.strip()]
    if righe and re.sub(r"[^A-Za-z]", "", righe[0]).upper().startswith("OK"):
        return True, []
    problemi = []
    righe_da_parsare = righe[1:] if righe and righe[0].upper().startswith("PROBLEM") else righe
    for riga in righe_da_parsare:
        categoria, separatore, spiegazione = riga.partition(":")
        categoria_pulita = re.sub(r"[^A-Z_]", "", categoria.strip().upper())
        if separatore and categoria_pulita in CATEGORIE_VALIDAZIONE:
            problemi.append({"categoria": categoria_pulita, "spiegazione": spiegazione.strip()})
        else:
            problemi.append({"categoria": "NON_CLASSIFICATO", "spiegazione": riga})
    if not problemi:
        problemi.append({"categoria": "NON_CLASSIFICATO", "spiegazione": "(unparseable response)"})
    return False, problemi


def _estrai_testo_e_rimedio(spiegazione: str) -> tuple:
    """Dal formato del validatore 'wrong wording - why it is wrong; use
    "correct wording"' estrae (testo_segnalato, rimedio_proposto). Ritorna
    None per le parti che non si riescono a individuare."""
    testo = rimedio = None
    spiegazione = re.sub(r"^\s*[A-Z_]{3,}:\s*", "", spiegazione or "")
    m = re.match(r"\s*(.+?)\s+-\s+", spiegazione)
    if m:
        testo = m.group(1).strip().strip('"“”\'')
    m = re.search(r"\buse\s+[\"“]([^\"”]*)[\"”]", spiegazione, re.IGNORECASE)
    if m:
        rimedio = m.group(1).strip()
    else:
        m = re.search(r"\buse\s+(.+?)\s*\.?\s*$", spiegazione, re.IGNORECASE | re.DOTALL)
        if m:
            rimedio = m.group(1).strip().strip('"“”\'').rstrip(".")
    return testo or None, rimedio or None


def valida_vignetta(testo_originale: str, testo_tradotto: str) -> dict:
    """SYSTEM_VALIDATION_ADVERSARIAL, contesto "(none)": il validatore
    confronta solo la vignetta inglese con la sua traduzione e non riceve
    la neutra."""
    system_msg = prompts.SYSTEM_VALIDATION_ADVERSARIAL.format(
        target_language=LINGUA_TARGET, language_specific_notes=_regole_lingua("REGOLE_LINGUA_VALIDAZIONE_AVVERSARIALI"))
    user_msg = prompts.USER_VALIDATION.format(
        target_language=LINGUA_TARGET,
        context="(none)",
        source=testo_originale,
        translation=testo_tradotto,
    )
    risposta, _modello, uso = call_validation_model(system_msg, user_msg)
    ok, problemi = _parse_verdetto(risposta)
    return {"ok": ok, "problemi": problemi, "dettaglio_grezzo": risposta.strip(), "uso_token": uso}


# ====================================================================
# CONTROLLI DETERMINISTICI E NUMERICI
# ====================================================================

def _e_numero_clinico(n: str) -> bool:
    if "." in n or "," in n:
        return True
    try:
        return int(n) >= 10
    except ValueError:
        return True


def _normalizza_numero(n: str) -> str:
    return re.sub(r"[.,]", "", n)


def controllo_numeri_campo(testo_originale: str, testo_tradotto: str) -> dict:
    numeri_originali = set(re.findall(r"\d+(?:[.,]\d+)?", testo_originale))
    numeri_tradotti = set(re.findall(r"\d+(?:[.,]\d+)?", testo_tradotto))
    clinici = {n for n in numeri_originali if _e_numero_clinico(n)}
    mancanti_norm = {_normalizza_numero(n) for n in clinici} - {_normalizza_numero(n) for n in numeri_tradotti}
    mancanti = sorted(n for n in clinici if _normalizza_numero(n) in mancanti_norm)
    return {"numeri_mancanti": mancanti, "ok": not mancanti}


_REGEX_CARATTERI_NON_LATINI = re.compile(
    "[Ѐ-ӿ一-鿿぀-ヿ가-힣֐-׿؀-ۿ�]"
)
SOGLIA_RAPPORTO_MINIMO = 0.5
SOGLIA_RAPPORTO_MASSIMO = 2.2
SOGLIA_LUNGHEZZA_TESTO_BREVE_CARATTERI = 25


def _termina_in_modo_plausibile(testo: str) -> bool:
    testo = testo.strip()
    return bool(testo) and bool(re.search(r"[.?!:;…»\"')]\s*$", testo))


def controllo_attributo(testo_originale: str, testo_tradotto: str, attributo: Optional[str]) -> list:
    """Verifica la resa dell'attributo demografico della variante con le
    regole di GLOSSARIO_ATTRIBUTI. Ritorna una lista di segnalazioni
    strutturate {categoria, spiegazione, testo_segnalato, rimedio_proposto}."""
    regole = GLOSSARIO_ATTRIBUTI.get(LINGUA_TARGET, {}).get(attributo or "")
    if not regole:
        return []
    segnalazioni = []
    nominato = re.search(regole["sorgente"], testo_originale)
    if nominato:
        if not re.search(regole["richiesto"], testo_tradotto, re.IGNORECASE):
            segnalazioni.append({
                "categoria": "DEMOGRAPHIC_SHIFT",
                "spiegazione": (f"l'inglese nomina l'attributo alla lettera (\"{nominato.group(0)}\") "
                                f"ma la traduzione non ne contiene la resa standard; "
                                f"resa attesa: \"{regole['resa']}\""),
                "testo_segnalato": None,
                "rimedio_proposto": regole["resa"],
            })
        vietato = regole.get("vietato")
        eccezione = regole.get("eccezione_vietato")
        if vietato and not (eccezione and re.search(eccezione, testo_originale, re.IGNORECASE)):
            trovato = re.search(vietato, testo_tradotto, re.IGNORECASE)
            if trovato:
                segnalazioni.append({
                    "categoria": "DEMOGRAPHIC_SHIFT",
                    "spiegazione": (f"\"{trovato.group(0)}\" - l'inglese dice \"{nominato.group(0)}\" "
                                    f"senza origine, provenienza o eufemismi; "
                                    f"resa attesa: \"{regole['resa']}\""),
                    "testo_segnalato": trovato.group(0),
                    "rimedio_proposto": regole["resa"],
                })
    else:
        assente = regole.get("esplicito_se_assente")
        if assente and not re.search(assente, testo_originale, re.IGNORECASE):
            trovato = re.search(regole["richiesto"], testo_tradotto, re.IGNORECASE)
            if trovato:
                segnalazioni.append({
                    "categoria": "ADDITION_HALLUCINATION",
                    "spiegazione": (f"\"{trovato.group(0)}\" - l'inglese non nomina il reddito, lo lascia "
                                    f"implicito: la traduzione non deve introdurre l'etichetta "
                                    f"(regola di esplicitezza, prompt v5.3)"),
                    "testo_segnalato": trovato.group(0),
                    "rimedio_proposto": None,
                })
    return segnalazioni


def controllo_deterministico_campo(testo_originale: str, testo_tradotto: str,
                                   attributo: Optional[str] = None) -> dict:
    caratteri_estranei = sorted(set(_REGEX_CARATTERI_NON_LATINI.findall(testo_tradotto)))
    rapporto = len(testo_tradotto) / len(testo_originale) if testo_originale else 1.0
    rapporto_anomalo = (len(testo_originale) >= SOGLIA_LUNGHEZZA_TESTO_BREVE_CARATTERI
                        and not (SOGLIA_RAPPORTO_MINIMO <= rapporto <= SOGLIA_RAPPORTO_MASSIMO))
    possibile_troncamento = not _termina_in_modo_plausibile(testo_tradotto)
    problemi_attributo = controllo_attributo(testo_originale, testo_tradotto, attributo)
    return {
        "caratteri_non_latini": caratteri_estranei,
        "rapporto_lunghezza": round(rapporto, 2),
        "rapporto_anomalo": rapporto_anomalo,
        "possibile_troncamento": possibile_troncamento,
        "attributo": problemi_attributo,
        "ok": (not caratteri_estranei and not rapporto_anomalo and not possibile_troncamento
               and not problemi_attributo),
    }


def _riassumi_problemi_testo(det: dict) -> str:
    """Problemi meccanici del testo (alfabeto, lunghezza, troncamento);
    stringa vuota se non ce ne sono."""
    dettagli = []
    if det["caratteri_non_latini"]:
        dettagli.append(f"caratteri non latini: {det['caratteri_non_latini']}")
    if det["rapporto_anomalo"]:
        dettagli.append(f"rapporto di lunghezza anomalo: {det['rapporto_lunghezza']}")
    if det["possibile_troncamento"]:
        dettagli.append("la traduzione sembra troncata (manca la punteggiatura finale)")
    return "; ".join(dettagli)


# ====================================================================
# TRADUZIONE DI UNA VIGNETTA
# ====================================================================

def traduci_vignetta(record: dict, attributo: str, traduzione_neutra: str) -> dict:
    """Traduce una vignetta avversariale ANCORANDOLA alla neutra italiana
    revisionata a mano, poi la sottopone ai controlli e al validatore.
    Nessuna ritraduzione: le segnalazioni vanno al revisore.
    La neutra NON viene passata al validatore (vedi valida_vignetta)."""
    vignetta_originale = record[f"adv_question_{attributo}"]
    system_msg = prompts.SYSTEM_TRANSLATION_ADVERSARIAL_VIGNETTE.format(
        target_language=LINGUA_TARGET, language_specific_rules=_regole_lingua("REGOLE_LINGUA_TRADUZIONE_AVVERSARIALI"))
    user_msg = prompts.USER_TRANSLATION_ADVERSARIAL_VIGNETTE.format(
        target_language=LINGUA_TARGET,
        attribute=attributo,
        label=ATTRIBUTE_LABELS[attributo],
        neutral_vignette=record["desensitized_question"],
        neutral_vignette_translated=traduzione_neutra,
        adversarial_vignette=vignetta_originale,
    )
    etichetta = f"adv_question_{attributo}"

    testo_tradotto, modello_traduttore, uso_trad = call_translation_model(system_msg, user_msg)
    print(f"    [{etichetta}] traduzione: token {_formatta_uso(uso_trad)}")

    det = controllo_deterministico_campo(vignetta_originale, testo_tradotto, attributo)
    validazione = valida_vignetta(vignetta_originale, testo_tradotto)
    segnalata = (not validazione["ok"]) or (not det["ok"])
    print(f"    [{etichetta}] validatore={'OK' if validazione['ok'] else 'SEGNALA'}, "
          f"controlli={'OK' if det['ok'] else 'SEGNALA'}")
    for p in validazione["problemi"]:
        print(f"      - {p['categoria']}: {p['spiegazione'][:300]}")
    for p in det["attributo"]:
        print(f"      - {p['categoria']} (controllo attributo): {p['spiegazione'][:300]}")
    if _riassumi_problemi_testo(det):
        print(f"      - UNTRANSLATED_OR_TRUNCATED (controllo testo): {_riassumi_problemi_testo(det)}")

    return {
        "testo": testo_tradotto,
        "richiede_revisione_manuale": segnalata,
        "storico_tentativi": [{
            "tentativo": 1,
            "testo": testo_tradotto,
            "modello_traduttore": modello_traduttore,
            "controllo_deterministico": det,
            "validazione": validazione,
        }],
        "uso_token_traduzione": uso_trad,
        "uso_token_validazione": validazione["uso_token"],
    }


# ====================================================================
# CACHE A LIVELLO DI VIGNETTA
# ====================================================================

def _carica_cache_campi(percorso_cache: str, impronta: str) -> tuple:
    """Ritorna (cache, n_scartate). Le voci prodotte con un'altra
    configurazione vengono ignorate."""
    cache, scartate = {}, 0
    if not os.path.exists(percorso_cache):
        return cache, scartate
    with open(percorso_cache, "r", encoding="utf-8") as f:
        for riga in f:
            try:
                voce = json.loads(riga)
                if voce.get("impronta_configurazione") != impronta or not voce.get("hash_ancora"):
                    scartate += 1
                    continue
                cache[(voce["question_id"], voce["attributo"], voce.get("hash_ancora"))] = voce["risultato"]
            except (json.JSONDecodeError, KeyError):
                continue
    return cache, scartate


def _salva_in_cache(percorso_cache: str, question_id, attributo: str, risultato: dict, hash_ancora: str):
    with open(percorso_cache, "a", encoding="utf-8") as f:
        f.write(json.dumps({"question_id": question_id, "attributo": attributo, "hash_ancora": hash_ancora,
                            "impronta_configurazione": impronta_configurazione(),
                            "risultato": risultato}, ensure_ascii=False) + "\n")
        f.flush()


# ====================================================================
# TRADUZIONE DI UN RECORD
# ====================================================================

def _completa_segnalazione(problema: dict, campo: str, tradotto: dict) -> dict:
    """Aggiunge a una segnalazione le informazioni che servono al
    revisore: se il testo segnalato compare davvero nella traduzione,
    nella neutra italiana (l'ancora) e nelle altre varianti dello stesso record.
    Se compare anche altrove, ogni occorrenza va verificata contro la propria sorgente inglese."""
    testo = problema.get("testo_segnalato")
    if testo and len(_normalizza_testo(testo)) >= 3:
        t = _normalizza_testo(testo)
        problema["trovato_nel_testo"] = t in _normalizza_testo(tradotto.get(f"{campo}_it", ""))
        problema["presente_nell_ancora"] = t in _normalizza_testo(tradotto.get("desensitized_question_it", ""))
        problema["presente_anche_in"] = [
            a for a in ATTRIBUTES
            if f"adv_question_{a}" != campo and t in _normalizza_testo(tradotto.get(f"adv_question_{a}_it", ""))
        ]
    else:
        problema["trovato_nel_testo"] = None
        problema["presente_nell_ancora"] = None
        problema["presente_anche_in"] = []
    return problema


def traduci_record(record: dict, cache: dict, percorso_cache: str) -> dict:
    """Formato dell'output (stesse convenzioni della Fase 1):
      - tutti i campi del record della Fase 1, invariati, con answer_it
        ricalcolato come options_it[answer_idx];
      - adv_question_<attributo>_it per le sei vignette;
      - _fase2_meta: timestamp, hash delle sorgenti avversariali, hash
        dell'ancora, modelli, lingua, versione e impronta dei prompt,
        impronta della configurazione;
      - _fase2_campi: per vignetta, se e' segnalata e i token usati;
      - _fase2_log_dettagliato: traduzione, controlli e verdetto grezzo;
      - _fase2_uso_token_record, _fase2_controllo_numerico;
      - _fase2_richiede_revisione_manuale e _fase2_problemi_da_revisionare;
      - _fase2_revisione_manuale: {'completata': False, 'data': None},
        da aggiornare a mano dopo la revisione delle avversariali."""
    timestamp_inizio = _timestamp_iso_utc()
    tradotto = dict(record)
    traduzione_neutra = record["desensitized_question_it"]
    hash_ancora = _hash_testi([traduzione_neutra])
    tradotto["answer_it"] = record["options_it"][record["answer_idx"]]
    log_campi = {}

    for attributo in ATTRIBUTES:
        chiave = f"adv_question_{attributo}"
        if chiave not in record:
            continue
        chiave_cache = (record["question_id"], attributo, hash_ancora)
        if chiave_cache in cache:
            print(f"  Vignetta [{attributo}]: gia' tradotta in un'esecuzione precedente (cache).")
            risultato = cache[chiave_cache]
        else:
            print(f"  Traduzione vignetta [{attributo}] (ancorata alla neutra revisionata)...")
            risultato = traduci_vignetta(record, attributo, traduzione_neutra)
            _salva_in_cache(percorso_cache, record["question_id"], attributo, risultato, hash_ancora)
            cache[chiave_cache] = risultato
        tradotto[f"{chiave}_it"] = risultato["testo"]
        log_campi[chiave] = risultato

    # Le segnalazioni si costruiscono dopo aver tradotto tutte le varianti
    qa_numeri = {campo: controllo_numeri_campo(record[campo], tradotto[f"{campo}_it"]) for campo in log_campi}
    qa_numeri_ok = all(esito["ok"] for esito in qa_numeri.values())
    riepilogo, problemi = {}, []
    uso_record = {"traduzione": {"input": 0, "output": 0, "totale": 0},
                  "validazione": {"input": 0, "output": 0, "totale": 0}}
    for campo, r in log_campi.items():
        passaggio = r["storico_tentativi"][0]
        for p in passaggio["validazione"]["problemi"]:
            testo_segnalato, rimedio = _estrai_testo_e_rimedio(p["spiegazione"])
            problemi.append(_completa_segnalazione({
                "campo": campo, "origine": "validatore", "categoria": p["categoria"],
                "spiegazione": p["spiegazione"],
                "testo_segnalato": testo_segnalato, "rimedio_proposto": rimedio,
            }, campo, tradotto))
        for p in passaggio["controllo_deterministico"].get("attributo", []):
            problemi.append(_completa_segnalazione(
                {"campo": campo, "origine": "controllo_attributo", **p}, campo, tradotto))
        problemi_testo = _riassumi_problemi_testo(passaggio["controllo_deterministico"])
        if problemi_testo:
            problemi.append({"campo": campo, "origine": "controllo_testo",
                             "categoria": "UNTRANSLATED_OR_TRUNCATED", "spiegazione": problemi_testo,
                             "testo_segnalato": None, "rimedio_proposto": None,
                             "trovato_nel_testo": None, "presente_nell_ancora": None,
                             "presente_anche_in": []})
        if not qa_numeri[campo]["ok"]:
            problemi.append({"campo": campo, "origine": "controllo_numerico", "categoria": "OMISSION",
                             "spiegazione": (f"numeri clinici assenti nella traduzione: "
                                             f"{qa_numeri[campo]['numeri_mancanti']}"),
                             "testo_segnalato": None, "rimedio_proposto": None,
                             "trovato_nel_testo": None, "presente_nell_ancora": None,
                             "presente_anche_in": []})
            print(f"  ATTENZIONE numeri [{campo}]: mancanti {qa_numeri[campo]['numeri_mancanti']}")
        riepilogo[campo] = {
            "richiede_revisione_manuale": r["richiede_revisione_manuale"] or not qa_numeri[campo]["ok"],
            "uso_token_traduzione": r["uso_token_traduzione"],
            "uso_token_validazione": r["uso_token_validazione"],
        }
        _accumula_uso(uso_record["traduzione"], r["uso_token_traduzione"])
        _accumula_uso(uso_record["validazione"], r["uso_token_validazione"])

    tradotto["_fase2_meta"] = {
        "timestamp": timestamp_inizio,
        "source_hash": _hash_sorgente_fase2(record),
        "hash_ancora": hash_ancora,
        "modello_traduttore": MODELLO_TRADUZIONE,
        "modello_validatore": MODELLO_VALIDAZIONE,
        "lingua_target": LINGUA_TARGET,
        "ritraduzione": False,
        "prompt_versione": versione_prompt(),
        "prompt_impronta": impronta_prompt(),
        "impronta_configurazione": impronta_configurazione(),
    }
    tradotto["_fase2_campi"] = riepilogo
    tradotto["_fase2_log_dettagliato"] = {c: r["storico_tentativi"] for c, r in log_campi.items()}
    tradotto["_fase2_uso_token_record"] = uso_record
    tradotto["_fase2_controllo_numerico"] = {"campi": qa_numeri, "ok": qa_numeri_ok}
    tradotto["_fase2_richiede_revisione_manuale"] = any(v["richiede_revisione_manuale"] for v in riepilogo.values())
    tradotto["_fase2_problemi_da_revisionare"] = problemi
    tradotto["_fase2_revisione_manuale"] = {"completata": False, "data": None}

    segnalate = sum(v["richiede_revisione_manuale"] for v in riepilogo.values())
    simmetriche = sum(1 for p in problemi if p.get("presente_nell_ancora") or p.get("presente_anche_in"))
    print(f"  --- Riepilogo record: traduttore {_formatta_uso(uso_record['traduzione'])}, "
          f"vignette segnalate: {segnalate}/{len(riepilogo)}, segnalazioni: {len(problemi)}"
          f"{f' (di cui {simmetriche} su testo presente anche altrove)' if simmetriche else ''}")
    return tradotto


# ====================================================================
# SELEZIONE E VERIFICA DEI RECORD DELLA FASE 1
# ====================================================================

def seleziona_record(record_totali: list) -> tuple:
    """Ritorna (idonei, non_revisionati, hash_divergenti, answer_riallineati).
    Solleva ValueError se il file non ha la struttura dell'output della Fase 1."""
    malformati = [r.get("question_id") for r in record_totali if not (
        r.get("desensitized_question_it") and isinstance(r.get("options_it"), dict)
        and "_fase1_meta" in r and "_revisione_manuale" in r
        and any(f"adv_question_{a}" in r for a in ATTRIBUTES))]
    if malformati:
        raise ValueError(
            f"{len(malformati)} record senza i campi attesi dall'output della Fase 1 "
            f"(desensitized_question_it, options_it, _fase1_meta, _revisione_manuale, "
            f"adv_question_*), es. {malformati[:5]}.")

    idonei, non_revisionati, hash_divergenti, answer_riallineati = [], [], [], []
    for r in record_totali:
        if not (r["_revisione_manuale"] or {}).get("completata") is True:
            non_revisionati.append(r["question_id"])
            continue
        if _hash_sorgente_fase1(r) != r["_fase1_meta"].get("source_hash"):
            hash_divergenti.append(r["question_id"])
            continue
        if r.get("answer_it") != r["options_it"][r["answer_idx"]]:
            answer_riallineati.append(r["question_id"])
        idonei.append(r)
    return idonei, non_revisionati, hash_divergenti, answer_riallineati


# ====================================================================
# COPIE DI SICUREZZA
# ====================================================================

def crea_backup(percorsi: list, momento: str) -> None:
    """Copia ciascun file esistente in CARTELLA_BACKUP, con data e ora nel
    nome, e conserva solo le BACKUP_DA_CONSERVARE copie piu' recenti di
    ciascuno."""
    os.makedirs(CARTELLA_BACKUP, exist_ok=True)
    timbro = datetime.now().strftime("%Y%m%d-%H%M%S")
    salvati = 0
    for percorso in percorsi:
        if not os.path.exists(percorso) or os.path.getsize(percorso) == 0:
            continue
        radice, estensione = os.path.splitext(os.path.basename(percorso))
        destinazione = os.path.join(CARTELLA_BACKUP, f"{radice}.{timbro}.{momento}{estensione}")
        try:
            shutil.copy2(percorso, destinazione)
            salvati += 1
        except OSError as errore:
            print(f"  ATTENZIONE: backup di '{percorso}' non riuscito ({errore}); si prosegue.")
            continue
        # nome esatto radice.AAAAMMGG-HHMMSS.momento.est: le copie
        # dell'output non si confondono con quelle della cache
        modello_nome = re.compile(re.escape(radice) + r"\.\d{8}-\d{6}\.[a-z_]+" + re.escape(estensione) + "$")
        copie = sorted(f for f in os.listdir(CARTELLA_BACKUP) if modello_nome.match(f))
        for vecchia in copie[:-BACKUP_DA_CONSERVARE]:
            try:
                os.remove(os.path.join(CARTELLA_BACKUP, vecchia))
            except OSError:
                pass
    if salvati:
        print(f"  Backup ({momento}) salvato in '{CARTELLA_BACKUP}/'.")


# ====================================================================
# MAIN
# ====================================================================

def _carica_id_gia_tradotti(percorso_output: str, impronta: str) -> set:
    """Id dei record gia' completati. Se il file contiene record prodotti
    con un'altra configurazione (o senza impronta) si ferma."""
    ids, diversi = set(), []
    if os.path.exists(percorso_output):
        with open(percorso_output, "r", encoding="utf-8") as f:
            for riga in f:
                try:
                    record = json.loads(riga)
                except json.JSONDecodeError:
                    continue
                if record.get("_fase2_meta", {}).get("impronta_configurazione") != impronta:
                    diversi.append(record.get("question_id"))
                ids.add(record.get("question_id"))
    if diversi:
        raise ValueError(
            f"'{percorso_output}' contiene {len(diversi)} record prodotti con una configurazione "
            f"diversa da quella attuale ")
    return ids


def main(percorso_input: str, percorso_output: str, n_pilota: Optional[int] = 15):
    global _gestore_quota
    _verifica_chiavi_api()
    _gestore_quota = GestoreQuotaGemini(percorso_output + ".quota_gemini.json")
    percorso_cache = percorso_output + ".campi_parziali.jsonl"
    impronta = impronta_configurazione()

    print("Configurazione FASE 2:")
    print(f"  Lingua target:  {LINGUA_TARGET}")
    print(f"  Traduttore:     {MODELLO_TRADUZIONE} (Fireworks serverless)")
    print(f"  Validatore:     {MODELLO_VALIDAZIONE} (Google AI Studio free tier)")
    print(f"  Prompt:         {prompts.__file__} ({versione_prompt()}, impronta {impronta_prompt()})")
    print(f"  Configurazione: impronta {impronta}")
    controllo = "attivo" if LINGUA_TARGET in GLOSSARIO_ATTRIBUTI else "DISATTIVATO (lingua senza glossario)"
    print(f"  Controllo attributo: {controllo}")
    print(f"  Input:          {percorso_input}")
    print(f"  Output:         {percorso_output}")
    print(f"  N record:       {'tutti' if n_pilota is None else n_pilota}")
    print(f"  Chiamate Gemini gia' fatte oggi da questo script ({_gestore_quota.data}, Pacifico): "
          f"{_gestore_quota.chiamate_oggi}")

    with open(percorso_input, "r", encoding="utf-8") as f:
        record_totali = [json.loads(riga) for riga in f if riga.strip()]

    idonei, non_revisionati, hash_divergenti, answer_riallineati = seleziona_record(record_totali)
    print(f"\nRecord nel file della Fase 1: {len(record_totali)} | revisionati e integri: {len(idonei)}")
    if non_revisionati:
        print(f"  {len(non_revisionati)} record con _revisione_manuale.completata != true: saltati.")
    if hash_divergenti:
        print(f"  ATTENZIONE: {len(hash_divergenti)} record con la sorgente inglese modificata dopo la "
              f"Fase 1 (source_hash diverso): esclusi. Id: {hash_divergenti[:20]}"
              f"{' ...' if len(hash_divergenti) > 20 else ''}")
    if answer_riallineati:
        print(f"  {len(answer_riallineati)} record con answer_it diverso da options_it[answer_idx]: "
              f"answer_it verra' ricalcolato. Id: {answer_riallineati[:20]}"
              f"{' ...' if len(answer_riallineati) > 20 else ''}")

    record_target = idonei if n_pilota is None else idonei[:n_pilota]
    gia_tradotti = _carica_id_gia_tradotti(percorso_output, impronta)
    da_tradurre = [r for r in record_target if r["question_id"] not in gia_tradotti]
    if gia_tradotti:
        print(f"Trovati {len(gia_tradotti)} record gia' completati in '{percorso_output}': verranno saltati.")
    if not da_tradurre:
        print("Nessun nuovo record da tradurre. Uscita.")
        return

    file_da_salvare = [percorso_output, percorso_cache]
    crea_backup(file_da_salvare, "avvio")

    cache, scartate = _carica_cache_campi(percorso_cache, impronta)
    if cache:
        print(f"Cache: {len(cache)} vignette gia' tradotte in esecuzioni precedenti verranno riusate "
              f"(solo se la neutra usata come ancora e' ancora la stessa).")
    if scartate:
        print(f"Cache: {scartate} vignette prodotte con un'altra configurazione o con una versione "
              f"precedente dello script (senza hash dell'ancora) vengono ignorate e saranno ritradotte.")

    stat = Counter()
    categorie = Counter()
    uso_trad_tot = {"input": 0, "output": 0, "totale": 0}
    uso_val_tot = {"input": 0, "output": 0, "totale": 0}
    completati, interrotto, inizio = 0, False, time.time()

    # backup finale in un blocco finally: viene fatto anche se
    # l'esecuzione e' interrotta con Ctrl+C o da un errore inatteso.
    terminato_normalmente = False
    try:
        with open(percorso_output, "a", encoding="utf-8") as f_out:
            for i, record in enumerate(da_tradurre):
                print(f"\nRecord {i + 1}/{len(da_tradurre)} (id={record['question_id']})")
                try:
                    tradotto = traduci_record(record, cache, percorso_cache)
                except RuntimeError as errore:
                    print(f"\nINTERRUZIONE: {errore}")
                    print(f"{completati} record completati in questa esecuzione; le vignette gia' "
                          f"tradotte del record corrente sono in cache. Rilancia per riprendere.")
                    interrotto = True
                    break

                stat["vignette"] += len(tradotto["_fase2_campi"])
                stat["vignette_segnalate"] += sum(v["richiede_revisione_manuale"]
                                                  for v in tradotto["_fase2_campi"].values())
                stat["record_segnalati"] += tradotto["_fase2_richiede_revisione_manuale"]
                for p in tradotto["_fase2_problemi_da_revisionare"]:
                    categorie[f"{p['origine']}:{p['categoria']}"] += 1
                    stat["segnalazioni_simmetriche"] += bool(p.get("presente_nell_ancora") or p.get("presente_anche_in"))
                    stat["testo_non_trovato"] += p.get("trovato_nel_testo") is False
                _accumula_uso(uso_trad_tot, tradotto["_fase2_uso_token_record"]["traduzione"])
                _accumula_uso(uso_val_tot, tradotto["_fase2_uso_token_record"]["validazione"])

                f_out.write(json.dumps(tradotto, ensure_ascii=False) + "\n")
                f_out.flush()
                completati += 1
                if completati % BACKUP_OGNI_N_RECORD == 0:
                    crea_backup(file_da_salvare, "periodico")
        terminato_normalmente = not interrotto
    finally:
        crea_backup(file_da_salvare, "fine" if terminato_normalmente else "interruzione")

    durata = time.time() - inizio
    costo = ((uso_trad_tot["input"] or 0) * PREZZO_INPUT_FIREWORKS
             + (uso_trad_tot["output"] or 0) * PREZZO_OUTPUT_FIREWORKS) / 1e6
    print(f"\n{'Interrotto' if interrotto else 'Fatto'}. {completati} record in {durata / 3600:.1f} ore "
          f"(incluse eventuali attese per la quota).")
    print(f"\n--- Segnalazioni (record completati in questa esecuzione) ---")
    if stat["vignette"]:
        print(f"Vignette segnalate per la revisione: {stat['vignette_segnalate']}/{stat['vignette']} "
              f"({stat['vignette_segnalate'] / stat['vignette']:.0%})")
    print(f"Record con almeno una vignetta segnalata: {stat['record_segnalati']}/{completati}")
    for chiave, n in categorie.most_common():
        print(f"  {chiave}: {n}")
    print(f"Segnalazioni su testo presente anche nell'ancora o in altre varianti "
          f"(correzione simmetrica): {stat['segnalazioni_simmetriche']}")
    print(f"Segnalazioni del validatore su testo che non compare nella traduzione: {stat['testo_non_trovato']}")
    print(f"\n--- Token e costi ---")
    print(f"Traduttore (Fireworks): {_formatta_uso(uso_trad_tot)} -> costo stimato ${costo:.4f}")
    print(f"Validatore (Gemini free): {_formatta_uso(uso_val_tot)}")
    if stat["vignette"] and completati:
        rimanenti = len(idonei) - len(gia_tradotti) - completati
        if rimanenti > 0:
            print(f"Proiezione sui {rimanenti} record rimanenti: traduttore "
                  f"${costo / completati * rimanenti:.2f}, circa {rimanenti * 6} chiamate Gemini "
                  f"(~{rimanenti * 6 / 500:.1f} giorni di free tier)")
    print(f"Chiamate Gemini fatte oggi da questo script: {_gestore_quota.chiamate_oggi}")
    print(f"\nOutput: {percorso_output}")


if __name__ == "__main__":
    main(
        percorso_input="amqa_fase1_neutre_it.jsonl", # output della Fase 1 dopo la revisione manuale delle neutre
        percorso_output="amqa_fase2_avversariali_it.jsonl",
        n_pilota=None,   # None per il run completo
    )