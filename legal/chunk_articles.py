"""Step 2 — split the code into one JSON record per article."""
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # emoji-safe on Windows consoles
from pathlib import Path
DATA = Path(__file__).resolve().parent / "data"
import re
import json

# 1) lire le texte extrait
with open(DATA / "code.txt", "r", encoding="utf-8") as f:
    text = f.read()

# 2) normaliser un peu (optionnel mais utile)
text = text.replace("\r\n", "\n").replace("\r", "\n")

# 3) découper par "Article X.-"
#    (on capture le numéro et le contenu jusqu'au prochain Article)
pattern = r"(?:^|\n)\s*Article\s+(\d+)\s*[\.\-–]\s*(.*?)(?=(?:\n\s*Article\s+\d+\s*[\.\-–])|\Z)"
matches = re.findall(pattern, text, flags=re.DOTALL)

articles = []
for num, body in matches:
    body = body.strip()
    # on ignore les bouts trop courts (bruit)
    if len(body) < 40:
        continue
    articles.append({
        "article": num,
        "text": body
    })

# 4) sauver en JSON (pratique pour l’étape LLM)
with open(DATA / "articles.json", "w", encoding="utf-8") as f:
    json.dump(articles, f, ensure_ascii=False, indent=2)

print(f"✅ {len(articles)} articles extraits → articles.json")