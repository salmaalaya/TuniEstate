"""Step 5 — load the rules into Neo4j as a legal knowledge graph.

One (:Rule) node per rule keeps actor, action, target and article together, so
two rules that share an action word are never merged into each other:

    (:Actor)<-[:CONCERNE]-(:Rule {status, action, conditions})-[:FONDE_SUR]->(:Article)
                                   └-[:CIBLE]->(:Target)

Credentials come from NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD / NEO4J_DATABASE.
"""
import json
import os
import re
import sys
from pathlib import Path

from neo4j import GraphDatabase

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # emoji-safe on Windows consoles

DATA = Path(__file__).resolve().parent / "data"
URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
USER = os.getenv("NEO4J_USER", "neo4j")
PASSWORD = os.environ["NEO4J_PASSWORD"]
DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

SCHEMA = [
    "CREATE CONSTRAINT rule_id IF NOT EXISTS FOR (r:Rule) REQUIRE r.id IS UNIQUE",
    "CREATE CONSTRAINT actor_name IF NOT EXISTS FOR (a:Actor) REQUIRE a.name IS UNIQUE",
    "CREATE CONSTRAINT target_name IF NOT EXISTS FOR (t:Target) REQUIRE t.name IS UNIQUE",
    "CREATE CONSTRAINT article_ref IF NOT EXISTS FOR (a:Article) REQUIRE a.ref IS UNIQUE",
]

LOAD = """
UNWIND $rules AS r
MERGE (rule:Rule {id: r.id})
  SET rule.status = r.status, rule.action = r.action, rule.conditions = r.conditions
MERGE (actor:Actor {name: r.actor})
MERGE (art:Article {ref: r.article}) SET art.numero = r.numero
MERGE (rule)-[:CONCERNE]->(actor)
MERGE (rule)-[:FONDE_SUR]->(art)
FOREACH (_ IN CASE WHEN r.target <> '' THEN [1] ELSE [] END |
  MERGE (t:Target {name: r.target})
  MERGE (rule)-[:CIBLE]->(t))
"""


def main() -> None:
    rules = json.loads((DATA / "rules_deduplicated.json").read_text(encoding="utf-8"))
    for i, r in enumerate(rules):
        r["id"] = i
        r["numero"] = int(re.search(r"\d+", r["article"]).group())

    with GraphDatabase.driver(URI, auth=(USER, PASSWORD)) as driver:
        with driver.session(database=DATABASE) as session:
            for stmt in SCHEMA:
                session.run(stmt)
            for start in range(0, len(rules), 500):
                session.run(LOAD, rules=rules[start:start + 500]).consume()
            counts = session.run(
                "MATCH (r:Rule) WITH count(r) AS rules "
                "MATCH (a:Article) RETURN rules, count(a) AS articles").single()
    print(f"Loaded {counts['rules']} rules across {counts['articles']} articles into '{DATABASE}'.")


if __name__ == "__main__":
    main()
