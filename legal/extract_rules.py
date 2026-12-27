"""Step 3 — turn each article into structured rules (actor, action, target, status) with a local LLM served by Ollama."""
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # emoji-safe on Windows consoles
from pathlib import Path
DATA = Path(__file__).resolve().parent / "data"
import json
import re
import time
import requests

INPUT_FILE = DATA / "articles.json"
OUTPUT_FILE = DATA / "rules.json"

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "mistral"   # ou llama3 si installé


# =====================================
# Nettoyage JSON robuste
# =====================================
def clean_json_response(text):

    # Supprime markdown éventuel
    text = re.sub(r"```json", "", text)
    text = re.sub(r"```", "", text)
    text = text.strip()

    # Cherche un tableau JSON
    match_array = re.search(r"\[.*\]", text, re.DOTALL)
    if match_array:
        return match_array.group(0)

    # Sinon cherche un objet seul
    match_object = re.search(r"\{.*\}", text, re.DOTALL)
    if match_object:
        return "[" + match_object.group(0) + "]"

    return ""


# =====================================
# Appel Ollama
# =====================================
def extract_rules(article):
    """Extract rules from ONE article. The article reference is set by us, never by the LLM."""
    text = article.get("text", "").strip()
    if not text:
        return []

    prompt = f"""Tu es juriste spécialisé en droit tunisien.
Voici l'article {article["article"]} du Code des droits réels tunisien.
Extrais UNIQUEMENT les règles explicitement énoncées dans ce texte.
N'invente rien et ne cite aucune autre loi ni aucun autre pays.
S'il n'y a aucune règle, retourne [].

Retourne STRICTEMENT un tableau JSON, sans texte autour :
[{{"actor": "", "action": "", "target": "", "status": "obligation | permis | interdit | abrogation", "conditions": []}}]

Texte de l'article {article["article"]} :
{text}
"""

    response = requests.post(
        OLLAMA_URL,
        json={"model": MODEL, "prompt": prompt, "stream": False,
              "options": {"temperature": 0}},
        timeout=300,
    )
    response.raise_for_status()
    cleaned = clean_json_response(response.json().get("response", ""))

    try:
        parsed = json.loads(cleaned)
    except Exception:
        print("JSON non valide, article ignoré")
        return []
    if isinstance(parsed, dict):
        parsed = [parsed]

    rules = []
    for rule in parsed:
        if isinstance(rule, dict) and rule.get("actor") and rule.get("action"):
            # Ground every rule in its source article: this is what prevents
            # the model from citing foreign law.
            rule["article"] = f"Article {article['article']} — Code des droits réels"
            rules.append(rule)
    return rules


# =====================================
# Programme principal
# =====================================
def main():

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        articles = json.load(f)

    print(f"📚 {len(articles)} articles chargés")

    all_rules = []

    for art in articles:

        print(f"📄 Article {art.get('article')}...")

        try:
            all_rules.extend(extract_rules(art))

        except Exception as e:
            print("❌ Erreur :", e)

        time.sleep(0.5)  # évite surcharge CPU

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_rules, f, indent=2, ensure_ascii=False)

    print(f"\n🎉 {len(all_rules)} règles valides extraites → {OUTPUT_FILE}")


if __name__ == "__main__":
    main()