# Legal knowledge graph

This pipeline turns the Tunisian **Code des droits réels** (Real Rights Code, 2024
edition, Imprimerie Officielle de la République Tunisienne) into a Neo4j graph. The
graph is the knowledge base for legal compliance checks.

| Stage | Output |
|---|---|
| Articles parsed from the code | 476 |
| Rules extracted by the LLM | 988 |
| Rules kept after validation and deduplication | **967**, covering 335 articles |
| Status breakdown | 731 obligations · 152 permissions · 76 prohibitions · 8 repeals |

## Pipeline

```
code.pdf ─► extract_text.py ─► code.txt ─► chunk_articles.py ─► articles.json
        ─► extract_rules.py  (Mistral, run locally with Ollama) ─► rules.json
        ─► deduplicate_rules.py  (validate · normalise · dedupe) ─► rules_deduplicated.json
        ─► load_graph_neo4j.py ─► Neo4j
```

## How the model is kept on Tunisian law

1. **One article per prompt.** The model sees the text of a single article of the
   code. It is told to extract only what that text says and to cite no other law.
2. **Grounding set by code, not by the model.** The `article` field of every rule
   is written by `extract_rules.py` from the article that was sent. The model's own
   citation is never used.
3. **Validation.** `deduplicate_rules.py` drops any rule that is not tied to an
   article of the code, maps statuses to a fixed vocabulary and removes duplicates.

An earlier version read the wrong JSON key (`content` instead of `text`). The model
got an empty prompt and made up rules citing French law: only 19 of 1,280 rules
pointed to a real article. After the fix, 100 % of the rules are tied to an article
of the code.

## Graph schema

There is one `:Rule` node per rule. Actor, action, target and article therefore stay
together, and two rules that share a verb are never merged.

```
(:Actor)<-[:CONCERNE]-(:Rule {status, action, conditions})-[:FONDE_SUR]->(:Article {ref, numero})
                              └──[:CIBLE]──►(:Target)
```

## Run

```bash
pip install -r requirements-extra.txt
ollama pull mistral                      # only needed for extract_rules.py
python legal/extract_text.py
python legal/chunk_articles.py
python legal/extract_rules.py            # about 1 hour on CPU for 476 articles
python legal/deduplicate_rules.py

export NEO4J_PASSWORD=...                # see .env.example
python legal/load_graph_neo4j.py
```

`data/articles.json` and `data/rules_deduplicated.json` are committed, so you can go
straight to the last step.

## Example queries

What is forbidden, and on which article is it based?

```cypher
MATCH (a:Actor)<-[:CONCERNE]-(r:Rule {status: 'interdit'})-[:FONDE_SUR]->(art:Article)
RETURN a.name AS actor, r.action AS forbidden, art.ref AS article
ORDER BY art.numero LIMIT 25
```

Everything that applies to co-owners:

```cypher
MATCH (a:Actor)<-[:CONCERNE]-(r:Rule)-[:FONDE_SUR]->(art:Article)
WHERE toLower(a.name) CONTAINS 'copropriétaire'
OPTIONAL MATCH (r)-[:CIBLE]->(t:Target)
RETURN r.status, r.action, t.name, art.ref ORDER BY art.numero
```
