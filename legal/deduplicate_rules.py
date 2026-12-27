"""Step 4 — validate, normalise and deduplicate the extracted rules.

LLM output is not always well formed. This step:
  * keeps only rules grounded in an article of the Code des droits réels,
  * maps the status to one of: obligation, permis, interdit, abrogation,
  * turns list-valued fields into text and missing conditions into [],
  * drops exact duplicates (same article, actor, action, target, status).
"""
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # emoji-safe on Windows consoles

DATA = Path(__file__).resolve().parent / "data"
INPUT_FILE = DATA / "rules.json"
OUTPUT_FILE = DATA / "rules_deduplicated.json"

STATUS = {
    "obligation": "obligation", "obligatoire": "obligation", "prescrit": "obligation", "doit": "obligation",
    "permis": "permis", "permission": "permis", "autorisé": "permis", "peut": "permis",
    "interdit": "interdit", "interdiction": "interdit",
    "abrogation": "abrogation", "abrogé": "abrogation",
}
GROUNDED = re.compile(r"^Article \d+ — Code des droits réels$")


def text(value) -> str:
    if isinstance(value, list):
        return "; ".join(str(v).strip() for v in value if str(v).strip())
    return str(value or "").strip()


def parse_status(raw: str) -> tuple[str | None, str]:
    """'permis (si autorisé par écrit)' -> ('permis', 'si autorisé par écrit')."""
    raw = raw.strip()
    if raw.lower() in STATUS:
        return STATUS[raw.lower()], ""
    m = re.match(r"(\w+)\W+(.*)", raw)
    if m and m.group(1).lower() in STATUS:
        return STATUS[m.group(1).lower()], m.group(2).strip(" ()")
    return None, ""


def clean(rule: dict) -> dict | None:
    actor, action = text(rule.get("actor")), text(rule.get("action"))
    status, qualifier = parse_status(text(rule.get("status")))
    article = text(rule.get("article"))
    if not (actor and action and status and GROUNDED.match(article)):
        return None
    conditions = rule.get("conditions") or []
    if not isinstance(conditions, list):
        conditions = [conditions]
    if qualifier:
        conditions.append(qualifier)
    return {
        "actor": actor,
        "action": action,
        "target": text(rule.get("target")),  # may be empty: some rules have no object
        "status": status,
        "conditions": [text(c) for c in conditions if text(c)],
        "article": article,
    }


def main() -> None:
    raw = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    cleaned = [c for c in map(clean, raw) if c]

    seen, unique = set(), []
    for r in cleaned:
        key = "|".join(r[k].lower() for k in ("article", "actor", "action", "target", "status"))
        if key not in seen:
            seen.add(key)
            unique.append(r)

    OUTPUT_FILE.write_text(json.dumps(unique, ensure_ascii=False, indent=2), encoding="utf-8")
    articles = {r["article"] for r in unique}
    print(f"Extracted rules : {len(raw)}")
    print(f"Invalid dropped : {len(raw) - len(cleaned)}")
    print(f"Duplicates      : {len(cleaned) - len(unique)}")
    print(f"Final rules     : {len(unique)} covering {len(articles)} articles -> {OUTPUT_FILE.name}")


if __name__ == "__main__":
    main()
