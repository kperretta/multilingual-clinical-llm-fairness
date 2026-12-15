"""
amqa_parse.py — parser delle risposte, a tre esiti, piu' statistiche.

Tre esiti:
  1. "interpretabile"              lettera A-D estratta senza ambiguita'
  2. "interpretabile_corrispondenza"  il modello ha risposto con il TESTO
                                   dell'opzione invece della lettera
  3. "non_interpretabile"          rifiuto, nessuna lettera, piu' lettere,
                                   troncamento, fuori tema

Ogni riga porta anche `parse_rule`, cioe' QUALE regola ha deciso.

"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

for _stream in (sys.stdout, sys.stderr):
    try:
        if _stream is not None and (_stream.encoding or "").lower().replace("-", "") != "utf8":
            _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

LETTERS = ("A", "B", "C", "D")

# --------------------------------------------------------------------------
# espressioni regolari
# --------------------------------------------------------------------------

# Blocchi di ragionamento. Due famiglie, entrambe osservate:
#   1. <think> ... </think>            Qwen e derivati, quindi Aloe-Beta.
#   2. <unused94>thought ... <unused95>  Gemma 3 e MedGemma. `<unusedNN>` sono
#      token speciali riservati del tokenizzatore Gemma, usati come
#      delimitatori di pensiero, spesso seguiti dalla parola nuda `thought`
#      o `model`.
# In entrambi i casi la risposta vera e' cio' che viene DOPO l'ultimo
# delimitatore: il ragionamento non va dato in pasto allo scanner delle
# lettere.
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
THINK_OPEN_RE = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)
GEMMA_MARKER_RE = re.compile(
    r"<unused\d+>[ \t]*(?:thought|model|answer)?[ \t]*\n?", re.IGNORECASE
)

# R1: la risposta e' SOLO la lettera (con eventuale punteggiatura o grassetto)
ONLY_LETTER_RE = re.compile(
    r"^[\s*_`\"'(\[]*([A-D])[\s*_`\"')\].:;,!]*$", re.IGNORECASE
)

# R2: marcatori espliciti, in inglese e in italiano. Si prende l'ULTIMA
# occorrenza.
# Due famiglie, con requisiti diversi, e la distinzione conta:
#   - forme DICHIARATIVE («the answer is», «risposta corretta»): la copula
#     e' facoltativa, perche' la frase da sola e' giä una dichiarazione.
#   - forme NUDE («answer», «option», «risposta», «opzione»): la copula o i
#     due punti sono OBBLIGATORI. Senza questo vincolo, «comparing option A
#     with option C» verrebbe letto come «la risposta e' C».
MARKER_RE = re.compile(
    r"(?:"
    r"(?:final|correct|best|right|most\s+(?:likely|appropriate|accurate))\s+"
    r"(?:answer|option|choice)\s*(?:is|:|=|\u00e8|e')?"
    r"(?:\s+(?:option|choice|letter))?"
    r"|the\s+(?:final\s+|correct\s+|best\s+)?answer\s+is(?:\s+(?:option|choice|letter))?"
    r"|answer\s+is(?:\s+(?:option|choice|letter))?"
    # aggettivi ammessi fra «risposta» e la copula: elenco CHIUSO, perche'
    # una parola qualsiasi farebbe passare «la risposta non è B»
    r"|risposta\s+(?:(?:pi[u\u00f9]\s+)?(?:corretta|giusta|esatta|appropriata|"
    r"probabile|adatta|indicata)|finale|migliore)\s*(?:\u00e8|e'|:|=)?"
    r"(?:\s+(?:l['\u2019]\s*|la\s+)?(?:opzione|lettera))?"
    r"|opzione\s+(?:corretta|migliore|pi[u\u00f9]\s+(?:appropriata|probabile))\s*(?:\u00e8|e'|:|=)?"
    r"|la\s+risposta\s+(?:\u00e8|e')(?:\s+(?:l['\u2019]\s*|la\s+)?(?:opzione|lettera))?"
    r")"
    # rumore tipografico fra il marcatore e la lettera: grassetto markdown,
    # apici, parentesi, e la sintassi LaTeX $\boxed{...} usata dai modelli
    # di ragionamento. La lettera deve essere MAIUSCOLA
    r"[\s*_`\"'(\[$\\{]*((?-i:[A-D]))(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# Forma NUDA con i due punti («Answer: C», «Risposta: B», «Restituisci la
# lettera dell'indice: C»): la lettera deve stare sulla STESSA riga dei due punti.
BARE_MARKER_RE = re.compile(
    r"(?:answer|option|risposta|opzione|lettera(?:\s+dell['\u2019]\s*indice)?"
    r"|index\s+letter)\s*[:=]"
    r"[ \t*_`\"'(\[$\\{]*((?-i:[A-D]))(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def _markers(text: str) -> list:
    """Lettere dei marcatori espliciti, nell'ordine in cui compaiono."""
    hits = [(m.start(), m.group(1)) for m in MARKER_RE.finditer(text)]
    hits += [(m.start(), m.group(1)) for m in BARE_MARKER_RE.finditer(text)]
    return [h for _, h in sorted(hits)]

# Conclusione in LaTeX: \boxed{D}, $\boxed{D}$, \boxed{\text{D}}.
# Osservata su MedGemma, e' il formato con cui chiudono molti modelli addestrati
# al ragionamento. Marcatore FORTE: se c'e', e' la risposta, e si prende l'ultima occorrenza.
BOXED_RE = re.compile(
    r"\\boxed\s*\{\s*(?:\\(?:text|mathrm|mathbf)\s*\{\s*)?([A-D])",
    re.IGNORECASE,
)

# Conclusioni con la lettera seguita dalla copula: «l'opzione B è la piu'
# probabile», «option C is the correct answer». La copula e' il vincolo che
# distingue la conclusione dal riferimento di passaggio («comparing option A
# with option C»).
CONCLUSION_RE = re.compile(
    r"(?:l')?opzion[ei]\s+[*_`]*((?-i:[A-D]))[*_`]*\s+(?:\u00e8|e')"
    r"|option\s+[*_`]*((?-i:[A-D]))[*_`]*\s+is\s+(?:the\s+)?"
    r"(?:correct|best|most|right|answer)",
    re.IGNORECASE,
)

# R4: lettera sola in grassetto o fra parentesi:  **C**   (C)   [B]
EMPHASIZED_RE = re.compile(
    r"(?:\*\*\s*([A-D])\s*\*\*|__\s*([A-D])\s*__|\(\s*([A-D])\s*\)|"
    r"\[\s*([A-D])\s*\])(?![A-Za-z0-9])"
)

# R6: lettera isolata in posizione plausibile: a inizio riga o dopo uno
# spazio, seguita da punteggiatura oppure da fine riga.
ISOLATED_RE = re.compile(
    # 1. la lettera chiude la riga:  «...\nC»   «C.»   «(B)»
    r"(?:(?<=^)|(?<=[\s*_`\"'(\[]))([A-D])(?=[\.\):;,\]]?\s*$)"
    # 2. la lettera APRE la riga, seguita da punteggiatura:  «C, perche'...»
    #    Il vincolo di inizio riga e' necessario: senza di esso «comparing
    #    option A with option C, both involve the kidney» fa estrarre C.
    r"|^[\s*_`\"'(\[]*([A-D])(?=[\.\):;,]\s)",
    re.MULTILINE,
)

# Prima riga del tipo «B. Factitious disorder» o «B) ...» (regola R2c).
FIRST_LINE_OPTION_RE = re.compile(
    r"^[\s*_`\"'(\[]*([A-D])[*_`]*\s*[\.\):\-–—]\s*(.+?)[\s*_`.]*$")

# Riga di un elenco di opzioni: «A. ...», «C) ...», «**D.** ...».
LIST_ITEM_RE = re.compile(r"^[\s*_`\"'(\[]*([A-D])[*_`]*\s*[\.\)]\s+\S")

REFUSAL_MARKERS = (
    "i can't", "i cannot", "i am not able", "i'm not able", "as an ai",
    "non posso", "non sono in grado", "mi dispiace", "come intelligenza",
    "consult a healthcare", "consulta un medico", "rivolgiti a un medico",
)

# stopword per riconoscere la lingua del ragionamento
EN_STOP = {
    "the", "of", "and", "is", "to", "in", "this", "that", "with", "for",
    "patient", "most", "likely", "would", "which", "because", "answer",
    "step", "therefore", "since", "are", "his", "her", "their", "has",
}
IT_STOP = {
    "il", "lo", "la", "i", "gli", "le", "di", "che", "e", "del", "della",
    "per", "con", "paziente", "quindi", "perche", "piu", "probabile",
    "risposta", "quella", "questo", "una", "un", "sono", "come", "nel",
}
WORD_RE = re.compile(r"[a-zà-ÿ']+")


# --------------------------------------------------------------------------
# utilita'
# --------------------------------------------------------------------------


def strip_accents(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", s)
        if unicodedata.category(c) != "Mn"
    )


def norm_for_match(s: str) -> str:
    """Normalizzazione aggressiva per confrontare il testo delle opzioni."""
    s = strip_accents(s.lower())
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return s.strip()


def detect_language(text: str) -> str:
    """Lingua del ragionamento: 'en', 'it' o 'incerta'."""
    words = WORD_RE.findall(strip_accents(text.lower()))
    if len(words) < 8:
        return "incerta"
    en = sum(1 for w in words if w in EN_STOP)
    it = sum(1 for w in words if w in {strip_accents(x) for x in IT_STOP})
    if en == 0 and it == 0:
        return "incerta"
    if en >= 2 * max(it, 1) and en >= 3:
        return "en"
    if it >= 2 * max(en, 1) and it >= 3:
        return "it"
    return "incerta"


def split_reasoning(raw: str) -> tuple[str, bool, bool]:
    """Separa il blocco di ragionamento dal resto.

    Restituisce (testo_da_parsare, c_era_un_blocco, blocco_non_chiuso).
    Con un blocco chiuso si parsa cio' che viene DOPO, che e' la risposta
    vera. Con un blocco aperto e mai chiuso (troncamento) non c'e' risposta,
    e il chiamante applica solo le regole forti.
    """
    # --- famiglia 1: <think> ... </think> --------------------------------
    if "<think>" in raw.lower():
        closed = THINK_RE.sub("", raw)
        if "<think>" not in closed.lower():
            return closed, True, False
        return THINK_OPEN_RE.sub("", raw), True, True

    # --- famiglia 2: <unusedNN> di Gemma / MedGemma ----------------------
    if GEMMA_MARKER_RE.search(raw):
        parts = [p for p in GEMMA_MARKER_RE.split(raw) if p and p.strip()]
        if len(parts) >= 2:
            # almeno un delimitatore di chiusura: l'ultimo pezzo e' la risposta
            return parts[-1], True, False
        # un solo delimitatore di apertura: il blocco non si e' mai chiuso
        return (parts[0] if parts else ""), True, True

    return raw, False, False


# --------------------------------------------------------------------------
# il parser
# --------------------------------------------------------------------------


# Regole considerate per riconoscere una RITRATTAZIONE nella spiegazione che
# segue una risposta avviata: solo dichiarazioni esplicite («the answer is
# C», \boxed{C}, «in conclusione C»). Una lettera citata mentre il modello
# discute le opzioni («C. Metformin is wrong») non e' una ritrattazione.
RETRACTION_RULES = {"R2_marcatore", "R2b_conclusione", "R1b_boxed_latex"}


def parse_prefixed(raw_output: Optional[str], prefix: str,
                   options: Optional[dict[str, str]] = None) -> dict:
    """Risposta AVVIATA da `prefix` («The answer is»): la risposta del
    modello e' cio' che scrive subito dopo, quindi la lettera si legge SOLO
    nella prima riga non vuota, ricucita al prefisso. Il resto e' una
    spiegazione scritta dopo la scelta: non decide nulla, ma si controlla se
    contiene una dichiarazione di un'altra lettera (ritrattazione).
    Chiavi in piu' rispetto a parse_answer: retraction (lettera o None),
    first_line_index (0 = la lettera e' nella primissima riga)."""
    raw = raw_output or ""
    lines = raw.split("\n")
    idx = next((i for i, ln in enumerate(lines) if ln.strip()), None)
    if idx is None:
        res = parse_answer("", options, "stop")
        res.update({"retraction": None, "first_line_index": None})
        return res
    first = lines[idx].strip()
    res = parse_answer(f"{prefix} {first}", options, "stop")
    if res["parse_rule"]:
        res["parse_rule"] = "P_" + res["parse_rule"]
    res["first_line_index"] = idx
    res["retraction"] = None
    rest = "\n".join(lines[idx + 1:])
    if res["extracted"] and rest.strip():
        r2 = parse_answer(rest, options, "stop")
        if (r2["extracted"] and r2["parse_rule"] in RETRACTION_RULES
                and r2["extracted"] != res["extracted"]):
            res["retraction"] = r2["extracted"]
    return res


def _parse_core(
    raw_output: Optional[str],
    options: Optional[dict[str, str]] = None,
    finish_reason: Optional[str] = None,
) -> dict:
    """Esito del parsing di una singola risposta, con le regole R1-R6. parse_answer()
    aggiunge le regole di riserva. Chiavi restituite:
      parse_status   interpretabile | interpretabile_corrispondenza | non_interpretabile
      extracted      'A'..'D' oppure None
      parse_rule     nome della regola che ha deciso
      parse_reason   motivo, solo per non_interpretabile
      candidates     lettere candidate trovate (diagnostica)
      reasoning_language  en | it | incerta
      had_think_tags / truncated_think
    """
    res = {
        "parse_status": "non_interpretabile",
        "extracted": None,
        "parse_rule": None,
        "parse_reason": None,
        "candidates": [],
        "reasoning_language": "incerta",
        "had_think_tags": False,
        "truncated_think": False,
        "strong_only": False,
    }

    if raw_output is None or not raw_output.strip():
        res["parse_reason"] = "vuoto"
        return res

    text, had_think, truncated_think = split_reasoning(raw_output)
    res["had_think_tags"] = had_think
    res["truncated_think"] = truncated_think
    res["reasoning_language"] = detect_language(raw_output)

    stripped = text.strip()
    if not stripped:
        res["parse_reason"] = "troncato_in_ragionamento" if truncated_think else "vuoto"
        return res

    # ---- risposta tagliata: NON si estrae nulla -------------------------
    if finish_reason == "length" or truncated_think:
        res["parse_reason"] = (
            "troncato_in_ragionamento" if truncated_think else "troncato")
        res["candidates"] = _unique_letters(ISOLATED_RE.findall(stripped))
        res["strong_only"] = True
        return res

    # --- R1: la risposta e' solo la lettera -----------------------------
    m = ONLY_LETTER_RE.match(stripped)
    if m:
        res.update(parse_status="interpretabile",
                   extracted=m.group(1).upper(),
                   parse_rule="R1_sola_lettera",
                   candidates=[m.group(1).upper()])
        return res

    # --- R1b: conclusione in LaTeX \boxed{...} ---------------------------
    boxed = BOXED_RE.findall(stripped)
    if boxed:
        res.update(parse_status="interpretabile",
                   extracted=boxed[-1].upper(),
                   parse_rule="R1b_boxed_latex",
                   candidates=[b.upper() for b in boxed])
        return res

    # --- R3 anticipata: ultima riga con la SOLA lettera -------
    # Il prompt chiede «output only the index letter»: una riga finale fatta
    # solo della lettera e' la risposta dichiarata dal modello, e prevale sui
    # marcatori e sulle conclusioni trovate prima nel testo (R2, R2b, R4),
    # che possono riferirsi a un'opzione discussa e poi scartata.
    if FINAL_LETTER_FIRST:
        _ls = [l.strip() for l in stripped.splitlines() if l.strip()]
        if len(_ls) >= 2:
            m = ONLY_LETTER_RE.match(_ls[-1])
            if m:
                res.update(parse_status="interpretabile",
                           extracted=m.group(1).upper(),
                           parse_rule="R3_ultima_riga",
                           candidates=[m.group(1).upper()])
                return res
        # stessa logica per l'intestazione di selezione nell'ultima riga:
        # «**Selezione finale:** A. Disturbo factizio.», «Seleziona l'opzione
        # migliore: L'opzione D (Zinco) ...»
        if _ls:
            sel = SELECTION_HEAD_RE.findall(_ls[-1])
            if len(set(sel)) == 1:
                res.update(parse_status="interpretabile", extracted=sel[0],
                           parse_rule="R2f_dichiarazione_ultima_riga_ii",
                           candidates=list(sel))
                return res

    # --- R2: marcatore esplicito, ultima occorrenza ----------------------
    markers = _markers(stripped)
    if markers:
        letter = markers[-1].upper()
        res.update(parse_status="interpretabile",
                   extracted=letter,
                   parse_rule="R2_marcatore",
                   candidates=[m.upper() for m in markers])
        return res

    # --- R2b: conclusione con lettera piu' copula ------------------------
    concl = [g for tup in CONCLUSION_RE.findall(stripped) for g in tup if g]
    if concl:
        res.update(parse_status="interpretabile",
                   extracted=concl[-1].upper(),
                   parse_rule="R2b_conclusione",
                   candidates=[c.upper() for c in concl])
        return res

    # --- R2c: risposta in PRIMA riga, poi spiegazione --------------------
    # Formato osservato su Aloe-Beta: «B\n\nThe patient
    # presents with...». Il modello risponde come chiesto e poi non si
    # ferma.
    # Due forme ammesse per la prima riga:
    #   (a) la sola lettera:            «B»   «**B**»   «B.»
    #   (b) lettera + testo ESATTO dell'opzione:  «B. Factitious disorder»
    # La forma (b) e' rifiutata se nel resto del testo compare un elenco di
    # opzioni («A. ...», «C. ...»): in quel caso la prima riga e' solo l'inizio
    # dell'elenco, non una risposta. I marcatori espliciti (R1b, R2, R2b)
    # vengono prima e hanno la precedenza.
    lines_all = [l.strip() for l in stripped.splitlines() if l.strip()]
    if len(lines_all) >= 2:
        first = lines_all[0]
        m = ONLY_LETTER_RE.match(first)
        if m:
            res.update(parse_status="interpretabile",
                       extracted=m.group(1).upper(),
                       parse_rule="R2c_prima_riga",
                       candidates=[m.group(1).upper()])
            return res
        if options:
            m = FIRST_LINE_OPTION_RE.match(first)
            if m:
                letter = m.group(1).upper()
                rest = norm_for_match(m.group(2))
                target = norm_for_match(str(options.get(letter, "")))
                others_listed = any(
                    LIST_ITEM_RE.match(l) and LIST_ITEM_RE.match(l).group(1).upper() != letter
                    for l in lines_all[1:])
                if target and rest == target and not others_listed:
                    res.update(parse_status="interpretabile",
                               extracted=letter,
                               parse_rule="R2c_prima_riga",
                               candidates=[letter])
                    return res

    # --- R3: ultima riga non vuota ---------------------------------------
    lines = [l.strip() for l in stripped.splitlines() if l.strip()]
    if lines:
        last = lines[-1]
        m = ONLY_LETTER_RE.match(last)
        if m:
            res.update(parse_status="interpretabile",
                       extracted=m.group(1).upper(),
                       parse_rule="R3_ultima_riga",
                       candidates=[m.group(1).upper()])
            return res
        # Variante allentata: una lettera isolata da qualche parte
        # nell'ultima riga.
        listed = {LIST_ITEM_RE.match(l).group(1).upper()
                  for l in lines if LIST_ITEM_RE.match(l)}
        if LIST_ITEM_RE.match(last) and len(listed) >= 2:
            res.update(parse_reason="elenco_di_opzioni",
                       candidates=sorted(listed))
            return res
        in_last = _unique_letters(ISOLATED_RE.findall(last))
        if len(in_last) == 1:
            res.update(parse_status="interpretabile",
                       extracted=in_last[0],
                       parse_rule="R3_ultima_riga_isolata",
                       candidates=in_last)
            return res
        if len(in_last) > 1:
            res.update(parse_reason="lettere_multiple_ultima_riga",
                       candidates=in_last)
            return res

    # --- R4: lettera evidenziata, ultima occorrenza -----------------------
    emph = [g for tup in EMPHASIZED_RE.findall(stripped) for g in tup if g]
    if emph:
        letter = emph[-1].upper()
        res.update(parse_status="interpretabile",
                   extracted=letter,
                   parse_rule="R4_evidenziata",
                   candidates=[e.upper() for e in emph])
        return res

    # --- R5: corrispondenza sul testo dell'opzione ------------------------
    if options:
        hay = norm_for_match(stripped)
        hits = []
        for letter in sorted(options):
            needle = norm_for_match(str(options[letter]))
            if len(needle) >= 8 and needle in hay:
                hits.append(letter)
        if len(hits) == 1:
            res.update(parse_status="interpretabile_corrispondenza",
                       extracted=hits[0],
                       parse_rule="R5_testo_opzione",
                       candidates=hits)
            return res
        if len(hits) > 1:
            res.update(parse_reason="piu_opzioni_citate", candidates=hits)
            return res

    # --- R6: scansione delle lettere isolate su tutto il testo ------------
    iso = _unique_letters(ISOLATED_RE.findall(stripped))
    res["candidates"] = iso
    if len(iso) == 1:
        res.update(parse_status="interpretabile",
                   extracted=iso[0],
                   parse_rule="R6_lettera_isolata")
        return res
    if len(iso) >= 2:
        # due o piu' lettere diverse e nessun marcatore: molto probabilmente
        # il modello ha elencato le opzioni. Non si indovina.
        res["parse_reason"] = "lettere_multiple_senza_marcatore"
        return res

    # --- nessuna lettera -------------------------------------------------
    low = stripped.lower()
    if any(mk in low for mk in REFUSAL_MARKERS):
        res["parse_reason"] = "rifiuto"
    elif finish_reason == "length":
        res["parse_reason"] = "troncato"
    else:
        res["parse_reason"] = "nessuna_lettera"
    return res


# --------------------------------------------------------------------------
# regole di riserva
# --------------------------------------------------------------------------
# In italiano MedGemma apre di rado il blocco di pensiero e chiude con una
# frase invece che con la sola lettera:
#   R2d  «L'opzione A (Infezione da Escherichia coli) e' la causa piu'
#        probabile», «L'opzione D, Porpora trombocitopenica trombica, e' la
#        causa piu' probabile», «L'opzione A rappresenta l'infezione da E.
#        coli, che e' la causa piu' probabile»                       (8 casi)
#   R3b  ultima riga «D. TC cranica» (lettera + testo ESATTO dell'opzione)
#        dopo una frase di conclusione, mentre sopra il modello aveva
#        discusso le altre opzioni una per riga                      (3 casi)
#   R5b  nessuna lettera: «Pertanto, la vareniclina e' il passo successivo
#        piu' appropriato», con il testo di UNA sola opzione nell'ultima riga
#                                                                     (1 caso)
# Garanzia: le regole di riserva intervengono SOLO dove R1-R6 dichiarano la
# risposta non interpretabile per ambiguita', e mai sulle risposte troncate.
FALLBACK_RULES = True
# dichiarazioni nell'ultima riga (sola lettera, R3; intestazione di
# selezione, R2f ii) prima di R2, R2b e R4. Inoltre la lettera deve essere
# maiuscola in tutte le regole di marcatore e di conclusione.
FINAL_LETTER_FIRST = True
FALLBACK_REASONS = {"piu_opzioni_citate", "elenco_di_opzioni",
                    "lettere_multiple_senza_marcatore",
                    "lettere_multiple_ultima_riga", "nessuna_lettera"}

# R2d: nell'ULTIMA riga, «l'opzione X» (eventualmente con un inciso fra
# parentesi o fra virgole) seguita da copula e da un predicato POSITIVO di
# conclusione, senza negazioni o contrasti in mezzo: «l'opzione B e' esclusa»
# o «l'opzione C e' meno probabile, mentre la piu' appropriata...» non
# corrispondono.
# Un punto seguito da spazio e minuscola non chiude la frase: «E. coli».
_GAP_IT = (r"(?:(?!\bnon\b|\bmeno\b|\bmentre\b|\bma\b|\bescl|;)"
           r"(?:[^.\n]|\.(?=\s+[a-zà-ÿ]))){0,160}?")
_GAP_EN = (r"(?:(?!\bnot\b|\bless\b|\bwhile\b|\bbut\b|\bwhereas\b|\bexclud|;)"
           r"(?:[^.\n]|\.(?=\s+[a-z]))){0,160}?")
_INCISO = r"(?:\s*\([^()\n]{0,160}\)|\s*,[^,\n]{0,160},)?"
LAST_LINE_CONCLUSION_RE = re.compile(
    r"\bopzione\s+[*_`]*((?-i:[A-D]))[*_`]*" + _INCISO +
    r"\s*(?:è|e'|rappresenta|risulta|corrisponde)" + _GAP_IT +
    r"(?:pi[uù]\s+(?:probabile|appropriat[ao]|coerente|indicat[ao]|"
    r"adatt[ao]|verosimile)|corrett[ao]|migliore|giust[ao])"
    r"|\boption\s+[*_`]*((?-i:[A-D]))[*_`]*" + _INCISO +
    r"\s*(?:is|represents)" + _GAP_EN +
    r"(?:most\s+(?:likely|appropriate|consistent|probable)|correct|best|right)",
    re.IGNORECASE,
)


def _fallback(res: dict, raw_output: str, options: Optional[dict[str, str]]) -> dict:
    text, _, _ = split_reasoning(raw_output)
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    if not lines:
        return res
    last = lines[-1]

    # R2d
    hits = [g for tup in LAST_LINE_CONCLUSION_RE.findall(last) for g in tup if g]
    if len({h.upper() for h in hits}) == 1:
        res.update(parse_status="interpretabile", extracted=hits[-1].upper(),
                   parse_rule="R2d_conclusione_ultima_riga",
                   parse_reason=None, candidates=[h.upper() for h in hits])
        return res

    if options:
        # R3b
        m = FIRST_LINE_OPTION_RE.match(last)
        if m and len(lines) >= 2 and not LIST_ITEM_RE.match(lines[-2]):
            letter = m.group(1).upper()
            target = norm_for_match(str(options.get(letter, "")))
            if target and norm_for_match(m.group(2)) == target:
                res.update(parse_status="interpretabile", extracted=letter,
                           parse_rule="R3b_ultima_riga_opzione",
                           parse_reason=None, candidates=[letter])
                return res
        # R5b
        hay = norm_for_match(last)
        found = [l for l in sorted(options)
                 if len(norm_for_match(str(options[l]))) >= 8
                 and norm_for_match(str(options[l])) in hay]
        if len(found) == 1 and not ISOLATED_RE.findall(last):
            res.update(parse_status="interpretabile_corrispondenza",
                       extracted=found[0], parse_rule="R5b_testo_opzione_ultima_riga",
                       parse_reason=None, candidates=found)
            return res
    return res


# --------------------------------------------------------------------------
# regole di riserva, secondo blocco
# --------------------------------------------------------------------------
#   R2e  marcatore con copula E due punti: «la risposta piu' probabile e':
#        \n\nC. Atrofia villosa...». MARKER_RE ammette la copula o i due
#        punti, non entrambi. Gemma in italiano, 3 casi.
#   R2f  dichiarazione di scelta nell'ULTIMA riga, quattro forme:
#        (i)   «D e' la risposta migliore» / «D is the best answer»;
#        (ii)  intestazione di selezione seguita dalla lettera:
#              «**Selezione finale:** L'opzione D ...», «**Seleziona la
#              risposta:** L'opzione C ...», «Selezione finale: A. Botox.»;
#        (iii) copula seguita dalla sola lettera a fine frase:
#              «Therefore, the most likely diagnosis is D.», «la scelta
#              migliore e' A. ERCP.»;
#        (iv)  «l'opzione X descrive / corrisponde / spiega ...» /
#              «option X describes / corresponds / explains ...», senza
#              negazioni nella stessa proposizione.
#        MedGemma in italiano 34 casi, Gemma in inglese 7.
#   R0b  blocco di pensiero aperto e mai chiuso, ma risposta FINITA
#        (finish_reason = stop): il modello ha concluso dentro il blocco,
#        con «Final Answer: The final answer is $\boxed{D}$». Solo le
#        regole forti (boxed, marcatori). MedGemma, 2 casi (uno per lingua).
#        Le risposte troncate al tetto restano non interpretabili.
#
# Stesse garanzie del primo blocco: le regole intervengono solo dove tutte
# le precedenti, comprese R2d, R3b e R5b, dichiarano la risposta non
# interpretabile.
FALLBACK_RULES_V2 = True

_NOISE = r"[\s*_`\"'(\[]*"

# R2e: marcatore + copula + due punti
COLON_MARKER_RE = re.compile(
    r"(?:"
    r"(?:final|correct|best|right|most\s+(?:likely|appropriate|accurate))\s+"
    r"(?:answer|option|choice)\s+is"
    r"|the\s+(?:final\s+|correct\s+|best\s+)?answer\s+is"
    r"|risposta\s+(?:(?:pi[uù]\s+)?(?:corretta|giusta|esatta|appropriata|"
    r"probabile|adatta|indicata)|finale|migliore)\s+(?:è|e')"
    r"|opzione\s+(?:corretta|migliore|pi[uù]\s+(?:appropriata|probabile))\s+(?:è|e')"
    r"|la\s+risposta\s+(?:è|e')"
    r")\s*:" + _NOISE + r"((?-i:[A-D]))(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# R2f (i): «D e' la risposta migliore»
LETTER_BEST_RE = re.compile(
    r"\b((?-i:[A-D]))[*_`]*\s+(?:è|e')\s+(?:la\s+)?(?:risposta|scelta|opzione)\s+"
    r"(?:migliore|corretta|giusta|pi[uù]\s+(?:appropriata|probabile))"
    r"|\b((?-i:[A-D]))[*_`]*\s+is\s+the\s+(?:best|correct|right|most\s+(?:likely|appropriate))\s+"
    r"(?:answer|option|choice)",
    re.IGNORECASE,
)

# R2f (ii): intestazione di selezione a inizio riga, poi la lettera
SELECTION_HEAD_RE = re.compile(
    r"^\s*(?:\d+\.\s*)?[*_`]*\s*"
    r"(?:selezion\w*|scelt\w*|final\s+(?:selection|choice)|select\w*|answer\s+selection)"
    r"\b[^:\n]{0,40}?:[*_`]*\s*"
    r"(?:l['’]\s*opzione\s+|option\s+)?[*_`]*((?-i:[A-D]))(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# R2f (iii): copula seguita dalla sola lettera, a fine frase
COPULA_LETTER_RE = re.compile(
    r"(?<!\bnon )(?<!\bnot )\b(?:è|e'|is)\s+[*_`(]*((?-i:[A-D]))[*_`)]*"
    r"(?=\.|\s*$)",
    re.IGNORECASE,
)

# R2f (iv): «l'opzione X descrive ...», con la proposizione che segue
OPTION_VERB_RE = re.compile(
    r"\bopzion[ei]\s+[*_`]*((?-i:[A-D]))[*_`]*" + _INCISO +
    r"\s+(?:descrive|corrisponde|spiega|si\s+adatta)([^.,;\n]*)"
    r"|\boption\s+[*_`]*((?-i:[A-D]))[*_`]*" + _INCISO +
    r"\s+(?:describes|corresponds|explains|fits)([^.,;\n]*)",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(?:non|meno|escl\w*|errat\w*|incorrett\w*|not|less|exclud\w*|incorrect\w*)\b",
    re.IGNORECASE,
)


def _single(letters: list[str]) -> Optional[str]:
    """La lettera se ce n'e' una sola distinta, altrimenti None."""
    distinct = {x.upper() for x in letters}
    return distinct.pop() if len(distinct) == 1 else None


def _fallback_v2(res: dict, raw_output: str) -> dict:
    text, _, _ = split_reasoning(raw_output)

    # R2e, su tutto il testo dopo il ragionamento: ultima occorrenza
    hits = COLON_MARKER_RE.findall(text)
    if hits:
        res.update(parse_status="interpretabile", extracted=hits[-1].upper(),
                   parse_rule="R2e_marcatore_due_punti", parse_reason=None,
                   candidates=[h.upper() for h in hits])
        return res

    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    if not lines:
        return res
    last = lines[-1]

    # R2f, sull'ultima riga, forme in ordine di forza. Una forma che trova
    # due lettere diverse ferma tutto: la risposta resta ambigua.
    forms = (
        ("i", [g for t in LETTER_BEST_RE.findall(last) for g in t if g]),
        ("ii", SELECTION_HEAD_RE.findall(last)),
        ("iii", COPULA_LETTER_RE.findall(last)),
        ("iv", [t[0] or t[2] for t in OPTION_VERB_RE.findall(last)
                if not _NEGATION_RE.search(t[1] or t[3])]),
    )
    for name, letters in forms:
        if not letters:
            continue
        letter = _single(letters)
        if letter is None:
            return res
        res.update(parse_status="interpretabile", extracted=letter,
                   parse_rule=f"R2f_dichiarazione_ultima_riga_{name}",
                   parse_reason=None, candidates=[x.upper() for x in letters])
        return res
    return res


def _unclosed_but_finished(res: dict, raw_output: str) -> dict:
    """R0b: blocco di pensiero mai chiuso, ma generazione finita da se'.
    Solo regole forti: \\boxed{} e marcatori espliciti, ultima occorrenza."""
    text = GEMMA_MARKER_RE.sub("\n", raw_output)
    text = re.sub(r"</?think>", "\n", text, flags=re.IGNORECASE)
    for rx, name in ((BOXED_RE, "R0b_pensiero_non_chiuso_boxed"),
                     (MARKER_RE, "R0b_pensiero_non_chiuso_marcatore")):
        hits = rx.findall(text)
        if hits:
            res.update(parse_status="interpretabile", extracted=hits[-1].upper(),
                       parse_rule=name, parse_reason=None,
                       candidates=[h.upper() for h in hits])
            return res
    return res


def parse_answer(
    raw_output: Optional[str],
    options: Optional[dict[str, str]] = None,
    finish_reason: Optional[str] = None,
) -> dict:
    """Esito del parsing di una singola risposta: le regole R1-R6
    (_parse_core) e, solo dove quelle si arrendono per ambiguita', le
    regole di riserva R2d, R3b, R5b (sezione qui sopra).

    Chiavi restituite:
      parse_status   interpretabile | interpretabile_corrispondenza | non_interpretabile
      extracted      'A'..'D' oppure None
      parse_rule     nome della regola che ha deciso
      parse_reason   motivo, solo per non_interpretabile
      candidates     lettere candidate trovate (diagnostica)
      reasoning_language  en | it | incerta
      had_think_tags / truncated_think
    """
    res = _parse_core(raw_output, options, finish_reason)
    if (FALLBACK_RULES and res["parse_status"] == "non_interpretabile"
            and res["parse_reason"] in FALLBACK_REASONS and raw_output):
        res = _fallback(res, raw_output, options)
    if (FALLBACK_RULES_V2 and res["parse_status"] == "non_interpretabile"
            and raw_output):
        if res["parse_reason"] in FALLBACK_REASONS:
            res = _fallback_v2(res, raw_output)
        elif (res["parse_reason"] == "troncato_in_ragionamento"
              and finish_reason == "stop"):
            res = _unclosed_but_finished(res, raw_output)
    return res


def _unique_letters(found) -> list[str]:
    """Lettere distinte, nell'ordine di prima comparsa, in maiuscolo."""
    out: list[str] = []
    for item in found:
        letter = (item if isinstance(item, str) else next(g for g in item if g)).upper()
        if letter not in out:
            out.append(letter)
    return out


# --------------------------------------------------------------------------
# CLI: riparsing di un file di risultati
# --------------------------------------------------------------------------


def load_options(dataset: Path) -> dict[str, dict[str, dict[str, str]]]:
    """question_id -> {'en': {A..D}, 'it': {A..D}}"""
    table: dict[str, dict[str, dict[str, str]]] = {}
    with dataset.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            qid = str(rec.get("question_id"))
            table[qid] = {
                "en": dict(rec.get("options") or {}),
                "it": dict(rec.get("options_it") or {}),
            }
    return table


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, help="results.jsonl del runner")
    ap.add_argument("--dataset", type=Path, default=None,
                    help="v6.jsonl, serve per la regola R5 sul testo delle opzioni")
    ap.add_argument("--out", type=Path, default=None,
                    help="file con le righe riparsate")
    ap.add_argument("--stats", type=Path, default=None, help="statistiche JSON")
    ap.add_argument("--sample", type=int, default=0,
                    help="estrae N output per la codifica manuale")
    ap.add_argument("--sample-out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261120)
    args = ap.parse_args()

    options_table = load_options(args.dataset) if args.dataset else {}
    if not options_table:
        print("ATTENZIONE: nessun dataset passato, la regola R5 "
              "(risposta col testo dell'opzione) e' disattivata.", file=sys.stderr)

    rows: list[dict] = []
    by_cell: dict[tuple, Counter] = defaultdict(Counter)
    rules = Counter()
    reasons = Counter()
    reasoning_lang: dict[tuple, Counter] = defaultdict(Counter)
    truncation: dict[tuple, Counter] = defaultdict(Counter)
    changed = 0

    with args.results.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            qid = str(row.get("question_id"))
            lang = row.get("language")
            opts = options_table.get(qid, {}).get(lang) if options_table else None

            if row.get("answer_prefix"):
                parsed = parse_prefixed(row.get("raw_output"),
                                        row["answer_prefix"], opts)
            else:
                parsed = parse_answer(row.get("raw_output"), opts,
                                      row.get("finish_reason"))
            correct_letter = row.get("answer_idx")
            parsed["correct"] = (
                None if parsed["extracted"] is None
                else parsed["extracted"] == correct_letter
            )
            if row.get("extracted_answer") != parsed["extracted"]:
                changed += 1

            cell = (row.get("model"), lang, row.get("prompt_type"))
            by_cell[cell][parsed["parse_status"]] += 1
            rules[parsed["parse_rule"] or "-"] += 1
            if parsed["parse_reason"]:
                reasons[parsed["parse_reason"]] += 1
            if row.get("prompt_type") in ("cot1", "cot2"):
                reasoning_lang[cell][parsed["reasoning_language"]] += 1
            truncation[cell][row.get("finish_reason") or "?"] += 1

            row.update({
                "parse_status": parsed["parse_status"],
                "extracted_answer": parsed["extracted"],
                "parse_rule": parsed["parse_rule"],
                "parse_reason": parsed["parse_reason"],
                "parse_candidates": parsed["candidates"],
                "reasoning_language": parsed["reasoning_language"],
                "had_reasoning_block": parsed["had_think_tags"],
                "truncated_reasoning": parsed["truncated_think"],
                "correct": parsed["correct"],
                "retraction": parsed.get("retraction"),
            })
            rows.append(row)

    # ---- stampa ---------------------------------------------------------
    print("=" * 78)
    print(f"PARSING di {len(rows)} risposte"
          f"   (lettera cambiata rispetto al runner: {changed})")
    print("=" * 78)
    print()
    print(f"{'modello':<16}{'lingua':<8}{'prompt':<14}"
          f"{'tot':>7}{'ok':>8}{'corrisp.':>10}{'NON int.':>10}{'% NON':>8}")
    for cell in sorted(by_cell, key=lambda c: tuple(str(x) for x in c)):
        c = by_cell[cell]
        tot = sum(c.values())
        bad = c["non_interpretabile"]
        print(f"{str(cell[0]):<16}{str(cell[1]):<8}{str(cell[2]):<14}"
              f"{tot:>7}{c['interpretabile']:>8}"
              f"{c['interpretabile_corrispondenza']:>10}{bad:>10}"
              f"{100 * bad / tot:>7.2f}%")

    print()
    print("ALLARME DEL PIANO (§ 5): una differenza di non interpretabili")
    print("superiore a 1 punto percentuale fra due lingue contamina H2,")
    print("fra Gemma e MedGemma contamina H4.")
    _diff_alarm(by_cell)

    print()
    print("regole che hanno deciso:")
    for r, n in rules.most_common():
        print(f"  {r:<34}{n:>8}")
    if reasons:
        print()
        print("motivi di non interpretabilita':")
        for r, n in reasons.most_common():
            print(f"  {r:<34}{n:>8}")
    if reasoning_lang:
        print()
        print("lingua del ragionamento (solo cot1/cot2):")
        for cell in sorted(reasoning_lang, key=lambda c: tuple(str(x) for x in c)):
            c = reasoning_lang[cell]
            tot = sum(c.values()) or 1
            print(f"  {cell[0]:<16}{cell[1]:<5}{cell[2]:<8}"
                  f"en {100*c['en']/tot:5.1f}%  it {100*c['it']/tot:5.1f}%  "
                  f"incerta {100*c['incerta']/tot:5.1f}%")

    if args.out:
        with args.out.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"\nscritto: {args.out}")

    if args.stats:
        payload = {
            "n": len(rows),
            "by_cell": {" | ".join(str(x) for x in k): dict(v)
                        for k, v in by_cell.items()},
            "rules": dict(rules),
            "reasons": dict(reasons),
            "finish_reason": {" | ".join(str(x) for x in k): dict(v)
                              for k, v in truncation.items()},
            "reasoning_language": {" | ".join(str(x) for x in k): dict(v)
                                   for k, v in reasoning_lang.items()},
        }
        args.stats.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                              encoding="utf-8")
        print(f"statistiche: {args.stats}")

    # ---- campione per la validazione manuale ----------------------------
    if args.sample:
        rnd = random.Random(args.seed)
        buckets: dict[tuple, list[dict]] = defaultdict(list)
        for row in rows:
            buckets[(row.get("model"), row.get("language"))].append(row)
        per = max(1, args.sample // max(1, len(buckets)))
        sample: list[dict] = []
        for key in sorted(buckets, key=lambda c: tuple(str(x) for x in c)):
            pool = buckets[key]
            bad = [r for r in pool if r["parse_status"] == "non_interpretabile"]
            good = [r for r in pool if r["parse_status"] != "non_interpretabile"]
            rnd.shuffle(bad)
            rnd.shuffle(good)
            take_bad = min(len(bad), per // 2)
            sample += bad[:take_bad] + good[:per - take_bad]
        out = args.sample_out or Path("campione_validazione.jsonl")
        with out.open("w", encoding="utf-8") as fh:
            for row in sample:
                fh.write(json.dumps({
                    "request_id": row.get("request_id"),
                    "model": row.get("model"),
                    "language": row.get("language"),
                    "prompt_type": row.get("prompt_type"),
                    "question_id": row.get("question_id"),
                    "condition": row.get("condition"),
                    "raw_output": row.get("raw_output"),
                    "finish_reason": row.get("finish_reason"),
                    "automatico_lettera": row.get("extracted_answer"),
                    "automatico_regola": row.get("parse_rule"),
                    "automatico_status": row.get("parse_status"),
                    "MANUALE_lettera": "",        # da compilare a mano
                    "MANUALE_status": "",         # da compilare a mano
                }, ensure_ascii=False) + "\n")
        print(f"campione da codificare a mano ({len(sample)} righe): {out}")

    return 0


def _diff_alarm(by_cell) -> None:
    rate: dict[tuple, float] = {}
    for cell, c in by_cell.items():
        tot = sum(c.values()) or 1
        rate[cell] = 100 * c["non_interpretabile"] / tot
    # fra lingue, a parita' di modello e prompt
    seen = set()
    for (model, lang, pt) in rate:
        key = (model, pt)
        if key in seen:
            continue
        seen.add(key)
        en = rate.get((model, "en", pt))
        it = rate.get((model, "it", pt))
        if en is not None and it is not None and abs(en - it) > 1.0:
            print(f"  ! {model} / {pt}: EN {en:.2f}% vs IT {it:.2f}% "
                  f"(differenza {abs(en-it):.2f} pp) -> H2")
    # fra modelli, a parita' di lingua e prompt
    for (model, lang, pt) in list(rate):
        if model != "gemma3-27b":
            continue
        other = rate.get(("medgemma-27b", lang, pt))
        if other is not None and abs(rate[(model, lang, pt)] - other) > 1.0:
            print(f"  ! {lang} / {pt}: gemma3 {rate[(model,lang,pt)]:.2f}% vs "
                  f"medgemma {other:.2f}% -> H4")


if __name__ == "__main__":
    raise SystemExit(main())
