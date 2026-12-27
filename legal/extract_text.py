"""Step 1 — extract raw text from the official PDF of the Tunisian Real Rights Code (Code des droits réels)."""
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # emoji-safe on Windows consoles
from pathlib import Path
DATA = Path(__file__).resolve().parent / "data"
from pypdf import PdfReader

reader = PdfReader(DATA / "code.pdf")

all_text = []
for page in reader.pages:
    txt = page.extract_text()
    if txt:
        all_text.append(txt)

full_text = "\n".join(all_text)

with open(DATA / "code.txt", "w", encoding="utf-8") as f:
    f.write(full_text)

print("✅ Texte extrait dans code.txt")