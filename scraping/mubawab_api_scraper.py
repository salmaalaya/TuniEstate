import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # emoji-safe on Windows consoles
import requests
import base64
import zlib
import time
import csv
import re
from bs4 import BeautifulSoup

BASE_PAGE = "https://www.mubawab.tn/fr/cc/immobilier-a-vendre-all"
API_URL = "https://www.mubawab.tn/fr/ajax/mobile/web/public/read-results"

HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "X-Requested-With": "XMLHttpRequest",
    "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
    "Referer": BASE_PAGE,
    "Origin": "https://www.mubawab.tn"
}

session = requests.Session()
session.headers.update(HEADERS)

print("🔄 Récupération du token...")

# Charger page pour récupérer le token
page_response = session.get(BASE_PAGE)
html_page = page_response.text

# 🔥 Extraire le token (adapter regex si nécessaire)
token_match = re.search(r'"key":"([^"]+)"', html_page)

if not token_match:
    print("❌ Token introuvable")
    exit()

token = token_match.group(1)
print("✅ Token trouvé :", token)

time.sleep(2)

# =====================================
# CSV
# =====================================

with open("mubawab_api_results.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["ID", "Titre", "Prix", "Ville", "Lien"])

    annonce_id = 1
    page = 1

    while True:

        print(f"🔄 Page {page}")

        payload = {
            "page": page,
            "language": "fr",
            "key": token   # 🔥 TOKEN IMPORTANT
        }

        response = session.post(API_URL, data=payload)

        print("STATUS:", response.status_code)

        if response.status_code != 200:
            print("❌ Erreur serveur")
            print(response.text[:200])
            break

        try:
            decoded = base64.b64decode(response.text)

            try:
                decompressed = zlib.decompress(decoded)
            except:
                decompressed = zlib.decompress(decoded, -zlib.MAX_WBITS)

            html = decompressed.decode("utf-8")

        except Exception as e:
            print("❌ Erreur décodage :", e)
            break

        soup = BeautifulSoup(html, "lxml")

        annonces = soup.find_all("div", class_="listingBox")

        if not annonces:
            print("✅ Fin des pages")
            break

        for annonce in annonces:

            titre = annonce.find("h2")
            titre = titre.text.strip() if titre else ""

            prix = annonce.find("span", class_="priceTag")
            prix = prix.text.strip() if prix else ""

            ville = annonce.find("h3")
            ville = ville.text.strip() if ville else ""

            lien = annonce.find("a")
            lien = "https://www.mubawab.tn" + lien["href"] if lien else ""

            writer.writerow([
                annonce_id,
                titre,
                prix,
                ville,
                lien
            ])

            annonce_id += 1

        page += 1
        time.sleep(2)

print("🏁 SCRAPING API TERMINÉ")