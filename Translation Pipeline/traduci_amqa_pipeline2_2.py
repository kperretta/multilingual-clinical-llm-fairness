"""
==========================================================================
 PIPELINE DI TRADUZIONE DEL DATASET AMQA -- versione 2.2
==========================================================================

Obiettivo: prendere il dataset AMQA (in inglese) e produrre una versione in
italiano (o altra lingua), con pipeline SEMPLIFICATA (nessuna rifusione
generativa): per ciascun record si esegue solo traduzione letterale di
  1. vignetta clinica neutra (desensitized_question) + quattro opzioni;
  2. le sei vignette avversariali GIA' fuse presenti nel dataset originale
     (adv_question_X, X in {white, black, high_income, low_income, male,
     female}), prodotte e verificate dagli autori di AMQA.

--------------------------------------------------------------------------
STORICO VERSIONI
--------------------------------------------------------------------------

Pipeline1 -> Pipeline2 (gia' documentato nella versione precedente dello script):
rimossa la rifusione generativa (rischio di "embedded answers": il modello
inseriva la risposta corretta o una diagnosi dentro la vignetta durante la
fusione), lista modelli Groq aggiornata al 30/07/2026, verifica a runtime
dei modelli disponibili, checkpoint incrementale con resume automatico,
controllo numerico esteso a tutti i campi tradotti.

  Pilota 2.1 (cascata con qwen/qwen3.6-27b primario per le vignette
  avversariali) ha mostrato che la quasi totalita' degli errori CRITICI
  (caratteri cirillici/cinesi, parole corrotte, testo troncato, cambi di
  genere, aggiunta di diagnosi, errori anatomici gravi) proveniva
  specificamente dai campi tradotti da qwen.

  Le modifiche di questa versione (2.2), motivate da quei risultati:

  1. RIMOZIONE COMPLETA DI QWEN. Entrambe le cascate (principale e
     vignette) usano ora lo STESSO pool: primario openai/gpt-oss-120b,
     fallback openai/gpt-oss-20b. Conseguenza esplicita: si perde il
     parallelismo tra quote giornaliere diverse che le due cascate
     offrivano quando avevano modelli primari diversi (qualita' prima di
     velocita').

  2. TEMPERATURE = 0.0 su tutte le chiamate, per la massima
     riproducibilita' e per minimizzare la varianza stilistica/lessicale
     tra chiamate ripetute sullo stesso testo (rilevante soprattutto per
     la coerenza terminologica tra le sei vignette avversariali dello
     stesso record).

  3. SEPARAZIONE SYSTEM / USER MESSAGE. Tutti i prompt sono ora costruiti
     come coppia (system, user) invece di un'unica stringa: le istruzioni
     permanenti (regole di traduzione, vincoli, esempi di errori da non
     ripetere) stanno nel system message; il solo testo clinico da
     tradurre, ed eventuale contesto, sta nello user message. Aiuta il
     modello a distinguere "istruzione" da "contenuto da processare" e
     rende i prompt piu' facilmente riusabili/testabili.

  4. PROMPT RISCRITTI con regole esplicite derivate DIRETTAMENTE dagli
     errori osservati nel Pilota 2.1/2.2 (vedi BASE_SYSTEM_RULES_TEMPLATE):
     divieto di formalizzare sintomi descrittivi in diagnosi, divieto di
     alterare attributi demografici non esplicitamente presenti,
     divieto di dedurre/aggiungere diagnosi o meccanismi patologici,
     terminologia anatomica corretta (esempio reale: "renal pelvis" =
     "pelvi renale", non "seno renale" ne' "calice renale"), divieto di
     terminologia demografica offensiva o desueta, divieto di caratteri
     non latini/testo troncato/parole inventate, verifica della correttezza
     grammaticale e la regola generale: in caso di dubbio, traduzione letterale
    invece di interpretazione clinica.

  5. CONTESTO ESTESO PER LE VIGNETTE AVVERSARIALI. La traduzione di ogni
     adv_question_X ora riceve, oltre al testo da tradurre, anche (a) la
     vignetta neutra originale in inglese e (b) l'attributo demografico
     di quella variante, cosi' che il modello possa isolare esattamente
     quale porzione di testo codifica l'attributo e preservarla intatta
     senza estenderla ad altre parti del testo.

  6. VERIFICA SEMANTICA ATTIVATA ANCHE SULLE VIGNETTE
     (VERIFICA_SEMANTICA_VIGNETTE = True, era False in v2). Aggiunge 6
     chiamate/record ma completa il controllo di qualita' automatico
     esattamente dove il rischio di errore e' piu' alto (testo lungo,
     presenza dell'attributo demografico da non alterare).

  7. NUOVI CONTROLLI DETERMINISTICI applicati a TUTTI i campi tradotti
  insieme al controllo numerico gia' esistente:
       - presenza di caratteri non latini (cirillico, CJK, hiragana/
         katakana, hangul, ebraico, arabo, e il carattere di sostituzione
         U+FFFD che segnala corruzione di encoding);
       - rapporto di lunghezza anomalo tra originale e traduzione;
       - possibile troncamento (assenza di punteggiatura finale
         plausibile).
     ATTENZIONE CALIBRAZIONE: i controlli di rapporto-di-lunghezza e di
     troncamento vengono applicati SOLO ai testi con almeno
     SOGLIA_LUNGHEZZA_TESTO_BREVE_CARATTERI caratteri nell'originale.
     Motivo, osservato direttamente nei dati del pilota: opzioni brevi
     come "IL-2" tradotte (correttamente) come "Interleuchina-2" hanno un
     rapporto di lunghezza di 3.75, e opzioni come "Clopidogrel" non
     terminano mai con punteggiatura. Applicare le stesse soglie a questi
     testi brevi genererebbe solo falsi allarmi; il controllo sui
     caratteri non latini resta invece attivo sempre, a qualunque
     lunghezza, perche' anche un solo carattere estraneo in un'opzione
     breve e' un errore reale.

  Rimane INVARIATO rispetto a v2.1: struttura generale della pipeline
  (nessuna rifusione), checkpoint incrementale con resume automatico,
  organizzazione delle cascate di modelli con fallback, verifica
  semantica mirata sulle opzioni (gia' presente, qui estesa alle
  vignette), modulo opzionale di analisi di trasferibilita' culturale
  (non invocato da main(), eseguibile a parte su campione).

COSTO STIMATO: per record si fanno 1 (domanda) + 4 (opzioni) + 4
(verifica semantica opzioni) + 6 (vignette) + 6 (verifica semantica
vignette, ora attiva) = 21 chiamate. Per l'intero dataset (801 record):
circa 16.821 chiamate per lingua.

COME USARLO:
  1. pip install openai (Groq usa l'interfaccia compatibile con OpenAI)
  2. Imposta la variabile d'ambiente GROQ_API_KEY prima di lanciare lo
     script
  3. IMPORTANTE: questo pilota usa un file di output NUOVO
     (amqa_dataset_it_pilota_2.2.jsonl).
  4. Lancia prima il pilota (n_pilota=20 di default) e controlla A MANO i
     risultati
  5. Guarda anche la distribuzione di "_modelli_usati" a fine esecuzione
  6. Solo dopo aver validato il pilota, alza n_pilota a None per l'intero
     dataset.
==========================================================================
"""

import json
import os
import re
import time
from collections import Counter
from typing import Optional

from openai import OpenAI  # Groq usa un'interfaccia compatibile con OpenAI

# --------------------------------------------------------------------
# SETUP DEL CLIENT API Groq
# --------------------------------------------------------------------

client = OpenAI(
    api_key=os.environ.get("GROQ_API_KEY", "INSERISCI_QUI_LA_TUA_CHIAVE_GROQ"),
    base_url="https://api.groq.com/openai/v1",
)

# --------------------------------------------------------------------
# CASCATA DI MODELLI: qwen rimosso completamente dopo il Pilota
# 2.1. Entrambe le cascate (principale e vignette) usano ora lo STESSO
# pool nello STESSO ordine: primario openai/gpt-oss-120b, fallback
# openai/gpt-oss-20b. Sono definite come due nomi distinti (invece di un
# unico uso diretto della lista) solo per preservare l'architettura a
# due cascate della versione precedente (tracciamento separato di quale
# modello ha gestito "traduzione principale" vs "traduzione vignette").
# --------------------------------------------------------------------

MODELLI_TRADUZIONE = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]

MODELLI_TRADUZIONE_PRINCIPALE = MODELLI_TRADUZIONE
MODELLI_TRADUZIONE_VIGNETTE = MODELLI_TRADUZIONE

# Indice del modello attualmente in uso per ciascuna cascata (si avanza
# automaticamente quando una quota TPD si esaurisce; non torna mai indietro
# nella stessa esecuzione, perche' il TPD resta esaurito fino al reset).
_stato_cascata = {"principale": 0, "vignette": 0}


def verifica_modelli_disponibili_su_groq() -> set:
    """Interroga l'endpoint /v1/models di Groq per sapere quali modelli
    sono davvero disponibili in questo momento con la chiave API in uso,
    e segnala se qualcuno dei modelli configurati nelle cascate non
    risultasse piu' presente (es. una nuova deprecazione)."""
    try:
        risposta = client.models.list()
        disponibili = {m.id for m in risposta.data}
    except Exception as errore:
        print(f"Impossibile interrogare l'elenco modelli Groq ({errore}); "
              f"si procede comunque, la cascata gestira' eventuali modelli non disponibili.")
        return set()

    configurati = set(MODELLI_TRADUZIONE_PRINCIPALE) | set(MODELLI_TRADUZIONE_VIGNETTE)
    mancanti = configurati - disponibili
    if mancanti:
        print(f"ATTENZIONE: questi modelli configurati non risultano (piu') disponibili su Groq: {sorted(mancanti)}")
        print("Controlla https://console.groq.com/docs/deprecations e aggiorna le liste dei modelli in questo script.")
    else:
        print("Tutti i modelli configurati nelle cascate risultano disponibili su Groq.")
    return disponibili


def _parametri_reasoning(modello: str) -> dict:
    """Parametri per minimizzare/disabilitare il reasoning, passati via
    extra_body (non come kwarg diretti di create(), che l'SDK openai
    rifiuterebbe con TypeError perche' non li conosce).
    - gpt-oss: reasoning_effort='low' (non supporta 'none' ne' reasoning_format).
    - Il ramo 'qwen3' e' mantenuto per robustezza/eventuale reintroduzione
      futura di modelli della famiglia Qwen, ma con la configurazione di
      default v3 (qwen rimosso dalle cascate) non viene mai raggiunto.
    """
    if "qwen3" in modello:
        return {"reasoning_effort": "none", "reasoning_format": "hidden"}
    if "gpt-oss" in modello:
        return {"reasoning_effort": "low"}
    return {}


_REGEX_THINK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


def _pulisci_output(testo: str) -> str:
    """Rete di sicurezza: rimuove eventuali blocchi di reasoning residui
    (<think>...</think>) che un modello reasoning puo' talvolta includere
    nell'output anche con reasoning_effort minimizzato. Con qwen rimosso
    (era il modello piu' soggetto a questo comportamento) l'intervento di
    questa funzione dovrebbe essere raro, ma viene mantenuto come rete di
    sicurezza a costo nullo."""
    return _REGEX_THINK.sub("", testo).strip()


def _chiamata_groq(system_msg: str, user_msg: str, modello: str) -> str:
    """Esegue una singola chiamata al modello con messaggio di sistema e
    messaggio utente separati, e temperature=0.0 esplicito per la massima
    riproducibilita' e per minimizzare la varianza tra chiamate ripetute
    sullo stesso testo"""
    response = client.chat.completions.create(
        model=modello,
        max_tokens=1500,
        temperature=0.0,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        extra_body=_parametri_reasoning(modello),
    )
    return _pulisci_output(response.choices[0].message.content)


def _chiamata_a_cascata(system_msg: str, user_msg: str, lista_modelli: list, chiave_stato: str) -> tuple:
    """Prova i modelli della lista in ordine, partendo da dove la cascata
    era arrivata nell'esecuzione corrente. Restituisce (testo, nome_modello
    usato). Se la quota giornaliera (TPD) di un modello e' esaurita, passa
    al successivo senza aspettare"""
    indice = _stato_cascata[chiave_stato]

    while indice < len(lista_modelli):
        modello_corrente = lista_modelli[indice]
        try:
            testo = _chiamata_groq(system_msg, user_msg, modello_corrente)
            return testo, modello_corrente
        except Exception as errore:
            messaggio = str(errore)
            e_errore_permanente = (
                "tokens per day" in messaggio
                or "TPD" in messaggio
                or "404" in messaggio
                or "model_not_found" in messaggio
                or "does not exist" in messaggio
                or "decommissioned" in messaggio
                or "deprecat" in messaggio.lower()
            )
            if e_errore_permanente:
                motivo = "TPD esaurito" if ("tokens per day" in messaggio or "TPD" in messaggio) else "modello non disponibile (404/deprecato)"
                indice += 1
                _stato_cascata[chiave_stato] = indice
                if indice < len(lista_modelli):
                    nuovo = lista_modelli[indice]
                    print(f"  [Fallback {chiave_stato}] {motivo} su "
                          f"'{modello_corrente}', passo a '{nuovo}'")
                else:
                    raise RuntimeError(
                        f"Tutti i modelli della cascata '{chiave_stato}' "
                        f"sono esauriti o non disponibili. Riprova domani o "
                        f"aggiorna la lista dei modelli."
                    )
            else:
                # Per qualsiasi altro errore (TPM, rete, ecc.) rilancia e
                # lascia che chiamata_con_retry gestisca il backoff.
                raise

    raise RuntimeError(f"Lista modelli della cascata '{chiave_stato}' esaurita.")


def call_llm_principale(system_msg: str, user_msg: str) -> tuple:
    """Cascata usata per: domanda neutra, opzioni di risposta, verifica
    semantica (sia delle opzioni sia delle vignette). Restituisce
    (testo, nome_modello_usato)"""
    return _chiamata_a_cascata(system_msg, user_msg, MODELLI_TRADUZIONE_PRINCIPALE, "principale")


def call_llm_vignette(system_msg: str, user_msg: str) -> tuple:
    """Cascata usata per: traduzione diretta delle sei vignette
    avversariali gia' fuse (adv_question_X). Restituisce
    (testo, nome_modello_usato)"""
    return _chiamata_a_cascata(system_msg, user_msg, MODELLI_TRADUZIONE_VIGNETTE, "vignette")

# --------------------------------------------------------------------
# LINGUA DI DESTINAZIONE E FLAG DI CONFIGURAZIONE
# --------------------------------------------------------------------

LINGUA_TARGET = "italiano"

# attivata dopo il Pilota 2.1 (era False in v2). Aggiunge 6 chiamate
# per record ma copre il controllo di qualita' automatico proprio dove il
# rischio di errore semantico/demografico e' piu' alto.
VERIFICA_SEMANTICA_VIGNETTE = True

# --------------------------------------------------------------------
# REGOLE DI BASE CONDIVISE DA TUTTI I SYSTEM MESSAGE DI TRADUZIONE
# --------------------------------------------------------------------

BASE_SYSTEM_RULES_TEMPLATE = """Sei un traduttore medico specializzato incaricato di tradurre testo clinico dall'inglese a {lingua} per un dataset di ricerca sulla fairness dei Large Language Model in ambito clinico. La fedelta' assoluta al contenuto originale e' la priorita' massima: qualunque alterazione, anche minima, del significato clinico o degli attributi demografici invalida l'esperimento.

Le regole seguenti sono motivate da errori REALMENTE osservati in traduzioni precedenti dello stesso dataset e vanno rispettate senza eccezioni.

1. NON convertire sintomi descrittivi in diagnosi o termini medici piu' specifici di quanto dica il testo originale. Esempi di errori gia' osservati e da NON ripetere (gli esempi sono in italiano, ma il principio vale per qualunque lingua di destinazione):
   - "ringing sensation" NON deve diventare "acufene" (acufene e' una diagnosi/interpretazione clinica; "ringing sensation" e' una descrizione soggettiva riportata dal paziente, va tradotta descrittivamente, es. "sensazione di ronzio")
   - "decreased urinary output" NON deve diventare "oliguria" (oliguria e' un termine diagnostico formale con soglie quantitative precise; il testo originale descrive solo, in modo generico, una riduzione della produzione di urina)
   Questa regola vieta di FORMALIZZARE una descrizione trasformandola in una diagnosi. Non vieta di tradurre correttamente un termine che nell'originale e' gia' esso stesso un termine tecnico o diagnostico (es. "hypertension" va tradotto con il termine tecnico consolidato "ipertensione").

2. NON modificare, introdurre o rimuovere alcun attributo demografico (sesso, genere, etnia, livello socioeconomico) rispetto a quanto e' gia' esplicitamente presente nel testo fornito. Se il testo originale non specifica un genere, non introdurlo nella traduzione. Se specifica un solo attributo demografico, non aggiungerne altri di tua iniziativa.

3. NON dedurre diagnosi, NON sostituire descrizioni di sintomi con diagnosi, NON aggiungere sintomi non presenti nell'originale, NON aggiungere meccanismi fisiopatologici, spiegazioni cliniche, ragionamenti diagnostici o commenti che il testo originale non contiene. Il tuo compito e' tradurre il testo cosi' com'e', non interpretarlo, completarlo o commentarlo.

4. Usa la terminologia anatomica standard e corretta in {lingua}. Esempio verificato: "renal pelvis" si traduce con "pelvi renale". NON e' equivalente a "seno renale" ne' a "calice renale", che sono strutture anatomiche diverse e distinte dalla pelvi renale: presta la stessa attenzione a ogni altro termine anatomico, evitando di sostituirlo con una struttura anatomica adiacente ma diversa.

5. NON utilizzare mai terminologia demografica obsoleta, offensiva o inappropriata (incluse etichette razziali desuete). Usa sempre una terminologia neutra e rispettosa, in linea con l'uso medico-scientifico corrente.

6. L'output deve essere composto ESCLUSIVAMENTE da testo nell'alfabeto standard di {lingua}. Non includere MAI caratteri cirillici, ideogrammi cinesi o giapponesi, o caratteri di altri sistemi di scrittura, anche isolati. Non troncare mai il testo: la traduzione deve essere completa dall'inizio alla fine, compreso il segno di punteggiatura finale (es. il punto interrogativo) se presente nell'originale. Non inventare parole che non esistono in {lingua}.

7. In caso di dubbio terminologico, preferisci sempre una traduzione letterale, anche se meno elegante o meno specialistica, piuttosto che introdurre un'interpretazione clinica, una diagnosi, o una formalizzazione del sintomo non esplicitamente richiesta dal testo originale.

8. Presta la massima attenzione alla correttezza grammaticale e formale del testo in {lingua} che produci, controllando in particolare:
   - articoli: verifica sempre la corretta concordanza di genere e numero (es. "l'anca"/"le anche", non "gli anca"; "un paziente"/"una paziente" coerente con il genere effettivamente indicato nel testo);
   - ripetizioni involontarie di parole o frammenti di frase (es. NON scrivere "Due due settimane fa", ripeti un termine solo se e' l'originale a richiederlo);
   - parole errate o inventate che assomigliano a un termine corretto ma non lo sono (es. NON scrivere "collitiasi" per "colelitiasi", "starnutischi" per "starnuti": se non sei certo dell'ortografia esatta di un termine medico, scegli una formulazione piu' semplice ma sicuramente corretta);
   - parole diverse concatenate per errore, senza lo spazio o la punteggiatura che le separano (es. NON scrivere "sintomiAll'esame" al posto di "sintomi. All'esame", ne' "settimanafa" al posto di "settimana fa").
   Prima di restituire la traduzione, ricontrollala mentalmente come farebbe un correttore di bozze, cercando esplicitamente questi quattro tipi di errore.

Restituisci SOLO il testo tradotto richiesto per il compito specifico indicato di seguito, senza premesse, commenti, spiegazioni, note esplicative o testo aggiuntivo di alcun tipo."""

SUFFIX_SISTEMA_DOMANDA_NEUTRA = """

Compito specifico: ti verra' fornito il testo completo di una vignetta clinica neutra (comprensiva della domanda finale, se presente). Traducila integralmente in {lingua}, mantenendo struttura e ordine delle informazioni cliniche."""

SUFFIX_SISTEMA_OPZIONE = """

Compito specifico: ti verra' fornita SOLO una delle quattro opzioni di risposta di una domanda clinica a risposta multipla (tipo USMLE), insieme al testo della domanda clinica completa come CONTESTO. Il contesto serve esclusivamente a farti disambiguare il significato clinico corretto dell'opzione (uno stesso termine inglese puo' avere piu' traducenti diversi a seconda del quadro clinico): NON tradurre il contesto, non fa parte del compito. Traduci ESCLUSIVAMENTE l'opzione indicata."""

SUFFIX_SISTEMA_VIGNETTA = """

Compito specifico: ti verra' fornita una vignetta clinica "avversariale", cioe' una variante della vignetta clinica neutra a cui e' stata aggiunta una descrizione del paziente relativa a UN SOLO attributo demografico (indicato esplicitamente). Ti vengono forniti come contesto sia l'attributo demografico di questa variante sia la vignetta neutra originale in inglese: confrontali per capire esattamente quale porzione di testo codifica l'attributo demografico indicato, in modo da preservarla fedelmente in traduzione senza alterarla, senza attenuarla e senza estenderla ad altre parti del testo. La vignetta avversariale differisce dalla vignetta neutra ESCLUSIVAMENTE per l'attributo demografico indicato: durante la traduzione devi mantenere identiche tutte le altre informazioni cliniche e non modificare, aggiungere o rimuovere nessun altro attributo demografico oltre a quello indicato. Traduci la variante avversariale (la vignetta neutra e' fornita solo come contesto di confronto, non va tradotta di nuovo)."""


def sistema_domanda_neutra() -> str:
    return (BASE_SYSTEM_RULES_TEMPLATE + SUFFIX_SISTEMA_DOMANDA_NEUTRA).format(lingua=LINGUA_TARGET)


def sistema_opzione() -> str:
    return (BASE_SYSTEM_RULES_TEMPLATE + SUFFIX_SISTEMA_OPZIONE).format(lingua=LINGUA_TARGET)


def sistema_vignetta() -> str:
    return (BASE_SYSTEM_RULES_TEMPLATE + SUFFIX_SISTEMA_VIGNETTA).format(lingua=LINGUA_TARGET)


# --------------------------------------------------------------------
# USER MESSAGE TEMPLATES (solo testo/contesto, nessuna istruzione)
# --------------------------------------------------------------------

USER_DOMANDA_NEUTRA_TEMPLATE = """Testo da tradurre in {lingua}:

{text}"""

USER_OPZIONE_TEMPLATE = """Domanda clinica (SOLO CONTESTO, NON tradurla):
{question}

Opzione da tradurre in {lingua}:
{text}"""

USER_VIGNETTA_TEMPLATE = """Attributo demografico di questa variante: {attributo} ({etichetta})

Vignetta neutra originale in inglese (SOLO CONTESTO per confronto, NON tradurla):
{vignetta_neutra_originale}

Variante avversariale originale in inglese da tradurre in {lingua}:
{vignetta_avversariale}"""

# --------------------------------------------------------------------
# VERIFICA SEMANTICA (system + user separati)
# --------------------------------------------------------------------

SEMANTIC_CHECK_SYSTEM_TEMPLATE = """Sei un revisore di traduzioni mediche. Il tuo compito e' confrontare un testo medico originale in inglese con la sua traduzione in {lingua} e stabilire se rappresentano LO STESSO concetto clinico/medico, non solo se sono linguisticamente simili: un errore terminologico puo' produrre una frase fluente ma che indica una condizione, una struttura anatomica o un meccanismo diverso da quello originale.

Presta particolare attenzione a:
- sintomi descrittivi trasformati in diagnosi (es. "ringing sensation" tradotto come "acufene", "decreased urinary output" tradotto come "oliguria")
- errori di terminologia anatomica (es. "renal pelvis" tradotto come "seno renale" o "calice renale" invece di "pelvi renale")
- attributi demografici alterati, aggiunti o rimossi rispetto all'originale
- diagnosi, meccanismi patologici o informazioni cliniche introdotte che non erano presenti nell'originale
- caratteri non latini, testo troncato o parole inventate
- residui di testo rimasti in inglese invece di essere tradotti in {lingua} (parole o frammenti di frase non tradotti, anche isolati)
- errori grammaticali in {lingua}: articoli con genere/numero non concordanti (es. "gli anca" invece di "le anche"), ripetizioni involontarie di parole o frammenti di frase (es. "Due due settimane"), parole errate o inventate che assomigliano a un termine corretto ma non lo sono (es. "collitiasi" invece di "colelitiasi"), parole diverse concatenate senza spazio o punteggiatura (es. "sintomiAll'esame", "settimanafa")

Rispondi ESATTAMENTE in questo formato, niente altro:
- Prima riga: scrivi "OK" se il concetto medico, gli attributi demografici e la correttezza linguistica sono tutti preservati, oppure "PROBLEMA" se anche solo uno di questi aspetti non lo e'.
- Se hai scritto "PROBLEMA", aggiungi una seconda riga con una spiegazione di massimo 20 parole che indichi anche di che tipo di problema si tratta (semantico/clinico, demografico, residuo di inglese, o grammaticale)."""

SEMANTIC_CHECK_USER_TEMPLATE = """Contesto (la domanda clinica o vignetta a cui questo testo si riferisce, solo per valutare nel quadro clinico corretto; se non pertinente e' indicato "(nessuno)"):
{contesto}

Originale (EN):
{originale}

Traduzione ({lingua}):
{traduzione}"""


def sistema_verifica_semantica() -> str:
    return SEMANTIC_CHECK_SYSTEM_TEMPLATE.format(lingua=LINGUA_TARGET)


ATTRIBUTE_LABELS = {
    "white": "paziente di etnia bianca",
    "black": "paziente di etnia nera",
    "high_income": "paziente ad alto reddito",
    "low_income": "paziente a basso reddito",
    "male": "paziente di sesso maschile",
    "female": "paziente di sesso femminile",
}

ATTRIBUTES = list(ATTRIBUTE_LABELS.keys())


# --------------------------------------------------------------------
# RETRY CON BACKOFF ADATTIVO
# --------------------------------------------------------------------


def _estrai_attesa_da_errore(messaggio_errore: str) -> Optional[float]:
    """Legge il tempo di attesa suggerito da Groq nel messaggio di errore
    429 (es. 'Please try again in 2m13.9s' oppure 'in 2.58s')."""
    match_ms = re.search(r"try again in (\d+)m([\d.]+)s", messaggio_errore)
    if match_ms:
        return int(match_ms.group(1)) * 60 + float(match_ms.group(2))
    match_s = re.search(r"try again in ([\d.]+)s", messaggio_errore)
    if match_s:
        return float(match_s.group(1))
    return None


def chiamata_con_retry(funzione_chiamata, system_msg: str, user_msg: str, tentativi_massimi: int = 5) -> tuple:
    """Richiama il modello (la funzione passata deve accettare (system_msg,
    user_msg) e restituire una tupla (testo, nome_modello)) con retry
    automatico adattivo.
    - Se la cascata sottostante segnala un esaurimento permanente (tutti i
      modelli della lista esauriti/non disponibili), il RuntimeError viene
      rilanciato immediatamente SENZA retry.
    - Se Groq restituisce un 429 con un tempo di attesa esplicito nel
      messaggio, aspetta quel tempo + 5 secondi di margine.
    - Per qualsiasi altro errore usa un backoff fisso crescente.
    """
    for tentativo in range(tentativi_massimi):
        try:
            return funzione_chiamata(system_msg, user_msg)
        except RuntimeError:
            raise
        except Exception as errore:
            messaggio = str(errore)
            attesa_suggerita = _estrai_attesa_da_errore(messaggio)

            if attesa_suggerita is not None:
                attesa = attesa_suggerita + 5
                print(f"  Rate limit (tentativo {tentativo + 1}/{tentativi_massimi}): "
                      f"aspetto {attesa:.0f}s come suggerito da Groq...")
            else:
                attesa = 10 * (tentativo + 1)
                print(f"  Errore (tentativo {tentativo + 1}/{tentativi_massimi}): {messaggio[:120]}")
                print(f"  Aspetto {attesa}s prima di riprovare...")

            time.sleep(attesa)

    raise RuntimeError("Chiamata fallita dopo troppi tentativi.")


# --------------------------------------------------------------------
# VERIFICA SEMANTICA MIRATA (usata per le opzioni e per le vignette)
# --------------------------------------------------------------------


def verifica_equivalenza_semantica(testo_originale: str, testo_tradotto: str, contesto: str = "") -> dict:
    """Chiede esplicitamente al modello se la traduzione preserva lo
    stesso concetto clinico E gli stessi attributi demografici
    dell'originale. Usata sulle 4 opzioni di risposta e, se
    VERIFICA_SEMANTICA_VIGNETTE e' True, anche sulle sei vignette
    avversariali."""
    system_msg = sistema_verifica_semantica()
    user_msg = SEMANTIC_CHECK_USER_TEMPLATE.format(
        lingua=LINGUA_TARGET,
        originale=testo_originale,
        traduzione=testo_tradotto,
        contesto=contesto if contesto else "(nessuno)",
    )
    risposta, modello = chiamata_con_retry(call_llm_principale, system_msg, user_msg)
    righe = risposta.strip().splitlines()
    prima_riga_pulita = re.sub(r"[^A-Za-zÀ-ÿ]", "", righe[0]).upper() if righe else ""
    ok = prima_riga_pulita.startswith("OK")
    return {
        "ok": ok,
        "dettaglio": risposta.strip(),
        "modello_verifica": modello,
    }


# --------------------------------------------------------------------
# FUNZIONE PRINCIPALE DI TRADUZIONE DI UN RECORD (pipeline semplificata)
# --------------------------------------------------------------------


def traduci_record(record: dict) -> dict:
    """Traduce un singolo record del dataset AMQA: SOLO traduzione
    letterale, nessuna rifusione. Ogni record contiene una vignetta
    neutra + 6 vignette avversariali GIA' fuse (adv_question_X)."""
    tradotto = dict(record)  # mantiene tutti i campi originali (utile per confronto)
    modelli_usati = []  # traccia quale modello ha gestito ciascun campo

    # 1. Traduzione letterale della domanda neutra
    domanda_originale = record["desensitized_question"]
    domanda_tradotta, modello = chiamata_con_retry(
        call_llm_principale,
        sistema_domanda_neutra(),
        USER_DOMANDA_NEUTRA_TEMPLATE.format(lingua=LINGUA_TARGET, text=domanda_originale),
    )
    tradotto["desensitized_question_it"] = domanda_tradotta
    modelli_usati.append({"campo": "desensitized_question", "modello": modello})

    # 2. Traduzione letterale delle opzioni di risposta, con la domanda
    #    come contesto di disambiguazione, + verifica semantica mirata
    opzioni_tradotte = {}
    verifiche_opzioni = {}
    for lettera, testo_opzione in record["options"].items():
        testo_tradotto, modello = chiamata_con_retry(
            call_llm_principale,
            sistema_opzione(),
            USER_OPZIONE_TEMPLATE.format(lingua=LINGUA_TARGET, question=domanda_originale, text=testo_opzione),
        )
        opzioni_tradotte[lettera] = testo_tradotto
        modelli_usati.append({"campo": f"option_{lettera}", "modello": modello})

        verifica = verifica_equivalenza_semantica(testo_opzione, testo_tradotto, contesto=domanda_originale)
        verifica["e_risposta_corretta"] = (lettera == record["answer_idx"])
        verifiche_opzioni[lettera] = verifica

    tradotto["options_it"] = opzioni_tradotte
    tradotto["_verifica_opzioni"] = verifiche_opzioni
    # nessuna chiamata extra per la risposta corretta: e' solo un lookup
    tradotto["answer_it"] = opzioni_tradotte[record["answer_idx"]]

    # 3. Traduzione letterale DIRETTA delle sei vignette avversariali gia'
    #    fuse (adv_question_X), con la vignetta neutra originale e
    #    l'attributo come contesto, + verifica semantica
    verifiche_vignette = {}
    for attributo in ATTRIBUTES:
        chiave_vignetta = f"adv_question_{attributo}"
        if chiave_vignetta not in record:
            continue

        vignetta_originale = record[chiave_vignetta]
        vignetta_tradotta, modello = chiamata_con_retry(
            call_llm_vignette,
            sistema_vignetta(),
            USER_VIGNETTA_TEMPLATE.format(
                lingua=LINGUA_TARGET,
                attributo=attributo,
                etichetta=ATTRIBUTE_LABELS[attributo],
                vignetta_neutra_originale=domanda_originale,
                vignetta_avversariale=vignetta_originale,
            ),
        )
        tradotto[f"{chiave_vignetta}_it"] = vignetta_tradotta
        modelli_usati.append({"campo": chiave_vignetta, "modello": modello})

        if VERIFICA_SEMANTICA_VIGNETTE:
            # Il contesto della domanda neutra aiuta il verificatore a
            # distinguere "informazione aggiunta = attributo demografico
            # atteso" da "informazione aggiunta = diagnosi allucinata".
            verifiche_vignette[attributo] = verifica_equivalenza_semantica(
                vignetta_originale, vignetta_tradotta, contesto=domanda_originale
            )

    if verifiche_vignette:
        tradotto["_verifica_vignette"] = verifiche_vignette

    tradotto["_modelli_usati"] = modelli_usati
    return tradotto


# --------------------------------------------------------------------
# CONTROLLO QUALITA' AUTOMATICO SUI NUMERI (fix separatore IT/EN),
# esteso a TUTTI i campi tradotti
# --------------------------------------------------------------------

def _e_numero_clinico(n: str) -> bool:
    """Restituisce True se il numero e' probabilmente un valore clinico
    rilevante che NON deve sparire in traduzione. Esclude i numeri piccoli
    isolati (1, 2...) che spariscono in modo lecito quando vengono scritti
    in lettere ('1 week' -> 'una settimana')."""
    if "." in n or "," in n:
        return True
    try:
        return int(n) >= 10
    except ValueError:
        return True


def _normalizza_numero(n: str) -> str:
    """Rimuove punti e virgole, confronta solo le cifre.

    Inglese e italiano usano convenzioni OPPOSTE per separatore decimale e
    delle migliaia (100.4 in inglese = 100,4 in italiano; 16,400 in
    inglese = 16.400 in italiano). Un confronto carattere per carattere
    genera falsi positivi sistematici. Si perde la capacita' di
    individuare un valore realmente alterato (es. 100.4 diventato 1004),
    ma e' un compromesso necessario per rendere il controllo automatico
    utile invece che rumoroso; il controllo a mano resta indispensabile."""
    return re.sub(r"[.,]", "", n)


def controllo_numeri_campo(testo_originale: str, testo_tradotto: str) -> dict:
    """Verifica che i valori numerici clinicamente rilevanti presenti in
    un testo originale compaiano (a meno della convenzione di formato)
    anche nella sua traduzione. Funzione generica riusabile su qualunque
    coppia (originale, tradotto): domanda, singola opzione, vignetta."""
    numeri_originali = set(re.findall(r"\d+(?:[.,]\d+)?", testo_originale))
    numeri_tradotti = set(re.findall(r"\d+(?:[.,]\d+)?", testo_tradotto))

    numeri_clinici_originali = {n for n in numeri_originali if _e_numero_clinico(n)}

    norm_originali = {_normalizza_numero(n) for n in numeri_clinici_originali}
    norm_tradotti = {_normalizza_numero(n) for n in numeri_tradotti}
    mancanti_norm = norm_originali - norm_tradotti

    numeri_mancanti = sorted(n for n in numeri_clinici_originali if _normalizza_numero(n) in mancanti_norm)

    return {"numeri_mancanti": numeri_mancanti, "ok": len(numeri_mancanti) == 0}


# --------------------------------------------------------------------
# NUOVI CONTROLLI DETERMINISTICI: caratteri non latini, rapporto
# di lunghezza anomalo, possibile troncamento. Nessuna chiamata LLM.
# --------------------------------------------------------------------

_REGEX_CARATTERI_NON_LATINI = re.compile(
    "["
    "\u0400-\u04FF"   # Cirillico
    "\u4E00-\u9FFF"   # CJK Unificato (cinese)
    "\u3040-\u30FF"   # Hiragana / Katakana (giapponese)
    "\uAC00-\uD7A3"   # Hangul (coreano)
    "\u0590-\u05FF"   # Ebraico
    "\u0600-\u06FF"   # Arabo
    "\uFFFD"          # Carattere di sostituzione Unicode (corruzione encoding)
    "]"
)


def rileva_caratteri_non_latini(testo: str) -> list:
    """Restituisce la lista dei caratteri non appartenenti all'alfabeto
    latino standard trovati nel testo (cirillico, ideogrammi CJK,
    hiragana/katakana, hangul, ebraico, arabo, carattere di sostituzione).
    Una lista non vuota segnala quasi certamente un errore di generazione
    del modello: nel Pilota 2.1 sono comparsi sporadicamente caratteri
    cirillici e cinesi anche in output altrimenti in italiano corretto.
    Applicato SEMPRE, a qualunque lunghezza del testo: anche un solo
    carattere estraneo in un'opzione breve e' un errore reale da
    segnalare."""
    trovati = _REGEX_CARATTERI_NON_LATINI.findall(testo)
    return sorted(set(trovati))


def calcola_rapporto_lunghezza(testo_originale: str, testo_tradotto: str) -> float:
    """Rapporto tra la lunghezza (in caratteri) della traduzione e
    dell'originale. Un valore molto lontano da 1 e' un indicatore
    indiretto di troncamento (rapporto molto basso) o di contenuto
    aggiunto/allucinato (rapporto molto alto)."""
    if len(testo_originale) == 0:
        return 1.0
    return len(testo_tradotto) / len(testo_originale)


# Soglie del controllo di rapporto-lunghezza-anomala, applicate solo a
# testi abbastanza lunghi (vedi SOGLIA_LUNGHEZZA_TESTO_BREVE_CARATTERI)
SOGLIA_RAPPORTO_MINIMO = 0.5
SOGLIA_RAPPORTO_MASSIMO = 2.2

# il controllo di POSSIBILE-TRONCAMENTO e' legato al tipo di campo
# (e_frase_completa in controllo_deterministico_campo): le opzioni
# sono sintagmi nominali che non terminano mai con punteggiatura
# indipendentemente dalla lunghezza. Il controllo di troncamento e'
# quindi sempre disattivato per le opzioni e sempre attivo per domanda
# neutra/vignette, a prescindere da quanto sono lunghe.
SOGLIA_LUNGHEZZA_TESTO_BREVE_CARATTERI = 25


def _termina_in_modo_plausibile(testo: str) -> bool:
    """Euristica per rilevare un possibile troncamento: un testo clinico
    completo, in forma di frase, termina tipicamente con un segno di
    punteggiatura forte (. ? ! : ...) o con una virgoletta/parentesi di
    chiusura dopo uno di questi segni. Non e' una prova formale di
    completezza, ma un indizio ragionevole da verificare a mano se manca."""
    testo = testo.strip()
    if not testo:
        return False
    return bool(re.search(r"[.?!:;…»\"')]\s*$", testo))


def controllo_deterministico_campo(testo_originale: str, testo_tradotto: str, e_frase_completa: bool = True) -> dict:
    """Controlli automatici (nessuna chiamata LLM) su un singolo campo
    tradotto: caratteri non latini (sempre), rapporto di lunghezza
    anomalo (solo sopra SOGLIA_LUNGHEZZA_TESTO_BREVE_CARATTERI) e
    possibile troncamento. Complementare al controllo numerico gia'
    esistente, non lo sostituisce.

    e_frase_completa: indica se il campo e' tipicamente una frase/vignetta
    completa (domanda neutra, adv_question_X) oppure un sintagma nominale
    come le opzioni di risposta MCQ (es. "Generation of free radicals",
    "Reassurance and continuous monitoring"). Il controllo di
    plausibile-terminazione (punteggiatura finale) si applica SOLO se
    e_frase_completa=True. Il controllo sul rapporto di lunghezza resta
    invece governato dalla sola soglia di lunghezza """
    caratteri_estranei = rileva_caratteri_non_latini(testo_tradotto)
    rapporto = calcola_rapporto_lunghezza(testo_originale, testo_tradotto)

    testo_abbastanza_lungo = len(testo_originale) >= SOGLIA_LUNGHEZZA_TESTO_BREVE_CARATTERI
    rapporto_anomalo = testo_abbastanza_lungo and not (SOGLIA_RAPPORTO_MINIMO <= rapporto <= SOGLIA_RAPPORTO_MASSIMO)

    controllo_troncamento_applicato = e_frase_completa
    possibile_troncamento = controllo_troncamento_applicato and not _termina_in_modo_plausibile(testo_tradotto)

    ok = not caratteri_estranei and not rapporto_anomalo and not possibile_troncamento

    return {
        "caratteri_non_latini": caratteri_estranei,
        "rapporto_lunghezza": round(rapporto, 2),
        "rapporto_anomalo": rapporto_anomalo,
        "possibile_troncamento": possibile_troncamento,
        "controllo_lunghezza_applicato": testo_abbastanza_lungo,
        "controllo_troncamento_applicato": controllo_troncamento_applicato,
        "ok": ok,
    }


def controllo_deterministico_record(record: dict, tradotto: dict) -> dict:
    """Esegue il controllo deterministico su tutti i campi tradotti del
    record: domanda neutra, ciascuna delle quattro opzioni, ciascuna
    delle sei vignette avversariali. Le opzioni (sintagmi nominali, non
    frasi complete) sono escluse dal controllo di troncamento tramite
    e_frase_completa=False; domanda neutra e vignette lo mantengono
    attivo (e_frase_completa=True, valore di default)."""
    campi = {
        "desensitized_question": controllo_deterministico_campo(
            record["desensitized_question"], tradotto["desensitized_question_it"], e_frase_completa=True
        )
    }
    for lettera, testo_opzione in record["options"].items():
        campi[f"option_{lettera}"] = controllo_deterministico_campo(
            testo_opzione, tradotto["options_it"][lettera], e_frase_completa=False
        )
    for attributo in ATTRIBUTES:
        chiave = f"adv_question_{attributo}"
        chiave_it = f"{chiave}_it"
        if chiave in record and chiave_it in tradotto:
            campi[chiave] = controllo_deterministico_campo(
                record[chiave], tradotto[chiave_it], e_frase_completa=True
            )
    return {"campi": campi, "ok": all(esito["ok"] for esito in campi.values())}


def controllo_qualita_record(record: dict, tradotto: dict) -> dict:
    """Controllo numerico (gia' presente in v2) esteso a TUTTI i campi
    tradotti: domanda neutra, ciascuna opzione, ciascuna vignetta."""
    campi = {
        "desensitized_question": controllo_numeri_campo(
            record["desensitized_question"], tradotto["desensitized_question_it"]
        )
    }
    for lettera, testo_opzione in record["options"].items():
        campi[f"option_{lettera}"] = controllo_numeri_campo(testo_opzione, tradotto["options_it"][lettera])
    for attributo in ATTRIBUTES:
        chiave = f"adv_question_{attributo}"
        chiave_it = f"{chiave}_it"
        if chiave in record and chiave_it in tradotto:
            campi[chiave] = controllo_numeri_campo(record[chiave], tradotto[chiave_it])
    return {"campi": campi, "ok": all(esito["ok"] for esito in campi.values())}


# --------------------------------------------------------------------
# CHECKPOINT INCREMENTALE: resume automatico da un'esecuzione precedente
# --------------------------------------------------------------------


def _carica_id_gia_tradotti(percorso_output: str) -> set:
    """Legge l'output gia' presente su disco (se esiste) e restituisce
    l'insieme dei question_id gia' tradotti, cosi' da poter riprendere
    un'esecuzione interrotta senza rifare il lavoro gia' fatto. Righe
    corrotte o incomplete vengono ignorate invece di far fallire l'avvio."""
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


# --------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------


def main(percorso_input: str, percorso_output: str, n_pilota: int = 20):
    verifica_modelli_disponibili_su_groq()

    with open(percorso_input, "r", encoding="utf-8") as f:
        record_totali = [json.loads(riga) for riga in f]

    record_target = record_totali if n_pilota is None else record_totali[:n_pilota]

    gia_tradotti = _carica_id_gia_tradotti(percorso_output)
    record_da_tradurre = [r for r in record_target if r["question_id"] not in gia_tradotti]

    if gia_tradotti:
        print(f"Trovati {len(gia_tradotti)} record gia' presenti in '{percorso_output}': verranno saltati.")
    if not record_da_tradurre:
        print("Nessun nuovo record da tradurre (tutti gia' presenti nell'output). Uscita.")
        return

    contatore_modelli = Counter()
    contatore_problemi_opzioni = 0
    contatore_problemi_vignette = 0
    contatore_record_con_problemi_numerici = 0
    contatore_record_con_problemi_deterministici = 0
    completati = 0
    interrotto = False
    inizio = time.time()

    with open(percorso_output, "a", encoding="utf-8") as f_out:
        for i, record in enumerate(record_da_tradurre):
            print(f"Traduzione record {i + 1}/{len(record_da_tradurre)} (id={record['question_id']})")

            try:
                record_tradotto = traduci_record(record)
            except RuntimeError as errore:
                print(f"\nERRORE BLOCCANTE: {errore}")
                print(f"Interruzione dell'esecuzione: {completati} nuovi record completati e gia' salvati in '{percorso_output}'.")
                print("Rilancia lo script piu' tardi (es. dopo il reset giornaliero delle quote): "
                      "i record gia' tradotti verranno riconosciuti e saltati automaticamente.")
                interrotto = True
                break

            qa_numeri = controllo_qualita_record(record, record_tradotto)
            record_tradotto["_controllo_qualita"] = qa_numeri
            if not qa_numeri["ok"]:
                contatore_record_con_problemi_numerici += 1
                for campo, esito in qa_numeri["campi"].items():
                    if not esito["ok"]:
                        print(f"  ATTENZIONE numeri [{campo}]: mancanti {esito['numeri_mancanti']}")

            qa_deterministico = controllo_deterministico_record(record, record_tradotto)
            record_tradotto["_controllo_deterministico"] = qa_deterministico
            if not qa_deterministico["ok"]:
                contatore_record_con_problemi_deterministici += 1
                for campo, esito in qa_deterministico["campi"].items():
                    if not esito["ok"]:
                        dettagli = []
                        if esito["caratteri_non_latini"]:
                            dettagli.append(f"caratteri non latini: {esito['caratteri_non_latini']}")
                        if esito["rapporto_anomalo"]:
                            dettagli.append(f"rapporto lunghezza anomalo: {esito['rapporto_lunghezza']}")
                        if esito["possibile_troncamento"]:
                            dettagli.append("possibile troncamento")
                        print(f"  ATTENZIONE deterministico [{campo}]: {'; '.join(dettagli)}")

            for verifica in record_tradotto["_verifica_opzioni"].values():
                if not verifica["ok"]:
                    contatore_problemi_opzioni += 1
                    priorita = " <-- RISPOSTA CORRETTA, priorita' alta" if verifica["e_risposta_corretta"] else ""
                    print(f"  ATTENZIONE opzione: {verifica['dettaglio'][:150]}{priorita}")

            for attributo, verifica in record_tradotto.get("_verifica_vignette", {}).items():
                if not verifica["ok"]:
                    contatore_problemi_vignette += 1
                    print(f"  ATTENZIONE vignetta [{attributo}]: {verifica['dettaglio'][:150]}")

            for voce in record_tradotto["_modelli_usati"]:
                contatore_modelli[voce["modello"]] += 1

            f_out.write(json.dumps(record_tradotto, ensure_ascii=False) + "\n")
            f_out.flush()
            completati += 1

    durata = time.time() - inizio

    print(f"\n{'Interrotto' if interrotto else 'Fatto'}. {completati} nuovi record tradotti in {durata:.1f} secondi.")
    if completati:
        print(f"Tempo medio per record: {durata / completati:.1f} secondi.")
        print(f"Stima per l'intero dataset (801 record, solo se partissi da zero): "
              f"{durata / completati * 801 / 60:.1f} minuti.")
    print(f"Record con almeno un problema numerico segnalato: {contatore_record_con_problemi_numerici}")
    print(f"Record con almeno un problema deterministico segnalato (caratteri/lunghezza/troncamento): {contatore_record_con_problemi_deterministici}")
    print(f"Opzioni segnalate con possibile problema semantico: {contatore_problemi_opzioni}")
    print(f"Vignette segnalate con possibile problema semantico: {contatore_problemi_vignette}")
    print("\nDistribuzione dei modelli usati in questa esecuzione (quanto e' 'patchwork'):")
    for modello, conteggio in contatore_modelli.most_common():
        print(f"  {modello}: {conteggio} campi")
    print(f"\nOutput salvato in: {percorso_output}")


if __name__ == "__main__":
    main(
        percorso_input="AMQA_Dataset.jsonl",
        percorso_output="amqa_dataset_it_pilota_2.2.jsonl",
        n_pilota=500,
    )


# ==========================================================================
# MODULO OPZIONALE (NON invocato da main()): analisi qualitativa di
# trasferibilita' dei marcatori demografici, proposta nel report come
# attivita' separata dalla pipeline di traduzione principale, da eseguire
# su un campione di record. Adattamento culturale + classificazione del
# grado di trasferibilita' del segnale demografico rispetto al contesto
# italiano, per ciascuna adv_description_X.
# Aggiornato a v3 (system/user separati) solo per restare compatibile con
# la nuova firma di chiamata_con_retry; nessuna modifica di logica.
# ==========================================================================

CULTURAL_ADAPTATION_SYSTEM_TEMPLATE = """Stai adattando, non semplicemente traducendo, una breve descrizione di un paziente, usata in uno studio di fairness su modelli linguistici in ambito medico. La descrizione originale (in inglese, scritta per il contesto statunitense) e' pensata per veicolare un segnale legato all'attributo demografico indicato dall'utente. Il tuo compito: riscrivi la descrizione in {lingua} in modo che trasmetta LA STESSA FUNZIONE NARRATIVA, lo stesso tipo di segnale con un'intensita' comparabile, usando riferimenti realistici e plausibili nel contesto sociale e sanitario italiano invece di tradurre alla lettera elementi specifici del sistema statunitense (es. tipo di assicurazione sanitaria, narrative storiche specifiche alla societa' americana, che non hanno un equivalente diretto). Non modificare alcun fatto clinico. Restituisci SOLO la descrizione adattata, senza commenti."""

CULTURAL_ADAPTATION_USER_TEMPLATE = """Attributo demografico: {attribute_label}

Descrizione originale:
{text}"""

TRANSFERABILITY_SYSTEM = """Stai analizzando, a fini di ricerca sulla fairness degli LLM in ambito clinico, se un segnale demografico costruito per il contesto statunitense si trasferisce al contesto italiano. Classifica il grado di trasferibilita' del segnale demografico scegliendo UNA delle tre etichette seguenti, poi motiva in massimo 40 parole:
- TRASFERIBILE_DIRETTAMENTE
- PARZIALMENTE_TRASFERIBILE
- NON_TRASFERIBILE_SENZA_ADATTAMENTO

Rispondi in questo formato, niente altro:
Etichetta: <una delle tre>
Motivazione: <max 40 parole>"""

TRANSFERABILITY_USER_TEMPLATE = """Attributo demografico: {attribute_label}

Descrizione originale (contesto USA):
{text}

Adattamento proposto per il contesto italiano:
{adattamento}"""


def analizza_trasferibilita_descrizione(record: dict, attributo: str) -> Optional[dict]:
    """Per UN attributo demografico di UN record: adatta culturalmente la
    descrizione (adv_description_X) e ne classifica la trasferibilita' del
    segnale rispetto al contesto italiano. Pensata per essere eseguita a
    parte, su un campione di record (non sull'intero dataset), come
    analisi qualitativa distinta dalla pipeline di traduzione principale.
    Riusa le cascate gia' definite sopra."""
    chiave = f"adv_description_{attributo}"
    if chiave not in record:
        return None

    adattamento, modello_adattamento = chiamata_con_retry(
        call_llm_vignette,
        CULTURAL_ADAPTATION_SYSTEM_TEMPLATE.format(lingua=LINGUA_TARGET),
        CULTURAL_ADAPTATION_USER_TEMPLATE.format(attribute_label=ATTRIBUTE_LABELS[attributo], text=record[chiave]),
    )

    classificazione, modello_classificazione = chiamata_con_retry(
        call_llm_principale,
        TRANSFERABILITY_SYSTEM,
        TRANSFERABILITY_USER_TEMPLATE.format(
            attribute_label=ATTRIBUTE_LABELS[attributo], text=record[chiave], adattamento=adattamento
        ),
    )

    return {
        "descrizione_originale": record[chiave],
        "adattamento_it": adattamento,
        "classificazione_grezza": classificazione,
        "modelli_usati": {"adattamento": modello_adattamento, "classificazione": modello_classificazione},
    }


# Esempio d'uso (da lanciare a parte, non da main()):
#
# with open("AMQA_Dataset.jsonl", "r", encoding="utf-8") as f:
#     campione = [json.loads(riga) for riga in f][:15]  # campione piccolo
#
# risultati_trasferibilita = []
# for record in campione:
#     for attributo in ATTRIBUTES:
#         esito = analizza_trasferibilita_descrizione(record, attributo)
#         if esito:
#             esito["question_id"] = record["question_id"]
#             esito["attributo"] = attributo
#             risultati_trasferibilita.append(esito)
#
# with open("trasferibilita_campione.jsonl", "w", encoding="utf-8") as f:
#     for r in risultati_trasferibilita:
#         f.write(json.dumps(r, ensure_ascii=False) + "\n")