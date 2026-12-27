"""Checks on the committed legal knowledge-graph data."""
import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "legal" / "data"
RULES = json.loads((DATA / "rules_deduplicated.json").read_text(encoding="utf-8"))
ARTICLES = {a["article"] for a in json.loads((DATA / "articles.json").read_text(encoding="utf-8"))}


def test_every_rule_is_grounded_in_a_real_article():
    for r in RULES:
        m = re.fullmatch(r"Article (\d+) — Code des droits réels", r["article"])
        assert m, r["article"]
        assert m.group(1) in ARTICLES, r["article"]


def test_no_foreign_law_is_cited():
    foreign = re.compile(r"\bL\.?\s?\d{3}|Code (rural|de la santé|général des impôts)|loi n°\s?78-17", re.I)
    assert not [r for r in RULES if foreign.search(json.dumps(r, ensure_ascii=False))]


def test_rules_are_well_formed_and_unique():
    keys = set()
    for r in RULES:
        assert r["actor"] and r["action"]
        assert r["status"] in {"obligation", "permis", "interdit", "abrogation"}
        assert isinstance(r["conditions"], list)
        key = (r["article"], r["actor"].lower(), r["action"].lower(), r["target"].lower(), r["status"])
        assert key not in keys
        keys.add(key)
    assert len(RULES) > 900
