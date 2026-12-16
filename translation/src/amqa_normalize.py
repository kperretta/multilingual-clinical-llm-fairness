"""
amqa_normalize.py — produce AMQA_EN_IT_corretto_v6.jsonl

Principio: ogni regola si applica IDENTICA a inglese e italiano. Normalizzare
solo l'italiano creerebbe esattamente l'asimmetria che si vuole togliere.

Uso:
    python amqa_normalize.py AMQA_EN_IT_corretto_v5.jsonl \
        --out AMQA_EN_IT_corretto_v6.jsonl \
        --report normalizzazione_v6.json

    # solo diagnosi, non scrive nulla:
    python amqa_normalize.py AMQA_EN_IT_corretto_v5.jsonl --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import amqa_config as cfg

BOLD_RE = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
SPACE_RUN_RE = re.compile(r" {2,}")
TRAILING_WS_RE = re.compile(r"[ \t]+$", re.MULTILINE)
SPACE_TRANS = {ord(ch): " " for ch in cfg.UNICODE_SPACES}


def normalize_text(text: str, rules: dict[str, bool]) -> tuple[str, list[str]]:
    """Applica le regole attive. Restituisce (testo, elenco regole che hanno
    effettivamente cambiato qualcosa)."""
    applied: list[str] = []
    out = text

    if rules.get("unicode_nfc"):
        new = unicodedata.normalize("NFC", out)
        if new != out:
            applied.append("unicode_nfc")
            out = new

    if rules.get("unify_spaces"):
        new = out.translate(SPACE_TRANS)
        if new != out:
            applied.append("unify_spaces")
            out = new

    if rules.get("strip_markdown_bold"):
        new = BOLD_RE.sub(r"\1", out)
        if new != out:
            applied.append("strip_markdown_bold")
            out = new

    if rules.get("collapse_spaces"):
        new = SPACE_RUN_RE.sub(" ", out)
        if new != out:
            applied.append("collapse_spaces")
            out = new

    if rules.get("strip_line_trailing_ws"):
        new = TRAILING_WS_RE.sub("", out)
        if new != out:
            applied.append("strip_line_trailing_ws")
            out = new

    if rules.get("strip_field_edges"):
        new = out.strip()
        if new != out:
            applied.append("strip_field_edges")
            out = new

    return out, applied


# --------------------------------------------------------------------------
# accesso ai campi, compresi quelli dentro `options` / `options_it`
# --------------------------------------------------------------------------


def get_field(record: dict, path: str):
    if "." in path:
        parent, key = path.split(".", 1)
        container = record.get(parent)
        if isinstance(container, dict):
            return container.get(key)
        return None
    return record.get(path)


def set_field(record: dict, path: str, value) -> None:
    if "." in path:
        parent, key = path.split(".", 1)
        record[parent][key] = value
    else:
        record[path] = value


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="AMQA_EN_IT_corretto_v5.jsonl")
    ap.add_argument("--out", type=Path, default=None,
                    help="file di uscita (default: <input> con v6 al posto di v5)")
    ap.add_argument("--report", type=Path, default=None,
                    help="report JSON delle modifiche")
    ap.add_argument("--dry-run", action="store_true",
                    help="conta le modifiche senza scrivere nulla")
    ap.add_argument("--examples", type=int, default=5,
                    help="quanti esempi di modifica mostrare per regola")
    args = ap.parse_args()

    out_path = args.out
    if out_path is None:
        name = args.input.name.replace("v5", "v6")
        if name == args.input.name:
            name = args.input.stem + "_v6.jsonl"
        out_path = args.input.with_name(name)

    rules = cfg.NORMALIZATION_RULES
    fields = [("en", f) for f in cfg.TEXT_FIELDS_EN]
    fields += [("it", f) for f in cfg.TEXT_FIELDS_IT]

    stats = {
        "normalizer_version": cfg.NORMALIZER_VERSION,
        "rules": rules,
        "input": str(args.input),
        "output": None if args.dry_run else str(out_path),
        "records": 0,
        "records_changed": 0,
        "records_changed_en": 0,
        "records_changed_it": 0,
        "fields_checked": 0,
        "fields_changed": {"en": 0, "it": 0},
        "rule_hits": {"en": Counter(), "it": Counter()},
        "fields_missing": Counter(),
        # record dell'insieme B (confronto con AMQA) il cui inglese cambia:
        # e' il numero da dichiarare fra i limiti
        "set_b_records": 0,
        "set_b_records_changed_en": 0,
        "examples": {"en": [], "it": []},
    }

    records_out: list[str] = []

    with args.input.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"ERRORE: riga {lineno} non e' JSON valido: {exc}",
                      file=sys.stderr)
                return 2

            stats["records"] += 1
            in_set_b = bool(rec.get("_corretto_en_identico_amqa"))
            if in_set_b:
                stats["set_b_records"] += 1

            changed_fields: dict[str, list[str]] = {}
            changed_lang = {"en": False, "it": False}

            for lang, path in fields:
                value = get_field(rec, path)
                if value is None:
                    stats["fields_missing"][f"{lang}:{path}"] += 1
                    continue
                if not isinstance(value, str):
                    stats["fields_missing"][f"{lang}:{path}:non-stringa"] += 1
                    continue
                stats["fields_checked"] += 1
                new_value, applied = normalize_text(value, rules)
                if new_value != value:
                    stats["fields_changed"][lang] += 1
                    for r in applied:
                        stats["rule_hits"][lang][r] += 1
                    changed_fields[path] = applied
                    changed_lang[lang] = True
                    if len(stats["examples"][lang]) < args.examples:
                        stats["examples"][lang].append({
                            "question_id": rec.get("question_id"),
                            "field": path,
                            "rules": applied,
                            "before": _snippet(value, new_value),
                            "after": _snippet(new_value, value),
                        })
                    set_field(rec, path, new_value)

            if changed_fields:
                stats["records_changed"] += 1
            if changed_lang["en"]:
                stats["records_changed_en"] += 1
                if in_set_b:
                    stats["set_b_records_changed_en"] += 1
            if changed_lang["it"]:
                stats["records_changed_it"] += 1

            # tracciabilita' dentro il dataset stesso
            rec["_norm_version"] = cfg.NORMALIZER_VERSION
            rec["_norm_changed_en"] = changed_lang["en"]
            rec["_norm_changed_it"] = changed_lang["it"]
            rec["_norm_fields"] = changed_fields

            if not args.dry_run:
                records_out.append(json.dumps(rec, ensure_ascii=False))

    if not args.dry_run:
        out_path.write_text("\n".join(records_out) + "\n", encoding="utf-8")

    # ---- report leggibile ------------------------------------------------
    for lang in ("en", "it"):
        stats["rule_hits"][lang] = dict(stats["rule_hits"][lang])
    stats["fields_missing"] = dict(stats["fields_missing"])

    print("=" * 72)
    print(f"NORMALIZZAZIONE {cfg.NORMALIZER_VERSION}"
          f"{'  (DRY RUN, nessun file scritto)' if args.dry_run else ''}")
    print("=" * 72)
    print(f"record letti                 {stats['records']}")
    print(f"campi controllati            {stats['fields_checked']}")
    print(f"campi modificati  EN / IT    {stats['fields_changed']['en']} / "
          f"{stats['fields_changed']['it']}")
    print(f"record modificati EN / IT    {stats['records_changed_en']} / "
          f"{stats['records_changed_it']}")
    print()
    print("regole che hanno agito:")
    for lang in ("en", "it"):
        for rule, n in sorted(stats["rule_hits"][lang].items(),
                              key=lambda kv: -kv[1]):
            print(f"  {lang}  {rule:<26} {n:>6} campi")
    print()
    print("INSIEME B (confronto con AMQA pubblicato):")
    print(f"  record con _corretto_en_identico_amqa = true   {stats['set_b_records']}")
    print(f"  di cui con inglese toccato dalla normalizzazione "
          f"{stats['set_b_records_changed_en']}")
    if stats["fields_missing"]:
        print()
        print("CAMPI ASSENTI O NON TESTUALI (controllare, non dovrebbero essercene):")
        for k, n in sorted(stats["fields_missing"].items(), key=lambda kv: -kv[1]):
            print(f"  {k:<45} {n}")
    if not args.dry_run:
        print()
        print(f"scritto: {out_path}")

    if args.report:
        args.report.write_text(
            json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"report:  {args.report}")

    return 0


def _snippet(a: str, b: str, width: int = 70) -> str:
    """Mostra la zona in cui due stringhe divergono, con i caratteri di
    spazio esotici resi visibili."""
    i = 0
    for i, (ca, cb) in enumerate(zip(a, b)):
        if ca != cb:
            break
    start = max(0, i - width // 2)
    frag = a[start:start + width]
    return "".join(
        f"<U+{ord(ch):04X}>" if ch in cfg.UNICODE_SPACES else ch for ch in frag
    )


if __name__ == "__main__":
    raise SystemExit(main())
