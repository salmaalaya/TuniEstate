import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # emoji-safe on Windows consoles
from playwright.sync_api import sync_playwright
from loguru import logger
import time
import random
import csv


def scrape_mubawab_page(page, writer, contrat, type_bien_url, region_url):

    # =========================
    # Construction URL
    # =========================
    if contrat == "Neuf":
        url = "https://www.mubawab.tn/fr/listing-promotion"
    else:
        operation = "vendre" if contrat == "Vente" else "louer" if contrat == "Location" else "vacational"
        url = f"https://www.mubawab.tn/fr/sc/{type_bien_url}-a-{operation}"
        if region_url:
            url += f"-{region_url}"

    logger.info(f"Ouverture → {url}")

    try:
        page.goto(url, timeout=60000, wait_until="domcontentloaded")
        page.wait_for_timeout(3000)
    except Exception as e:
        logger.warning(f"Navigation échouée : {e}")
        return

    # =========================
    # Vérification page invalide
    # =========================
    if page.locator("text=Cette page n'est plus disponible").count() > 0:
        logger.warning(f"Page invalide → {url}")
        return

    # =========================
    # Scroll sécurisé
    # =========================
    last_height = 0
    max_scrolls = 10

    for _ in range(max_scrolls):
        try:
            page.mouse.wheel(0, 3500)
            page.wait_for_timeout(random.randint(2000, 4000))

            new_height = page.evaluate("document.body.scrollHeight")
            if new_height == last_height:
                break
            last_height = new_height

        except Exception as e:
            logger.warning(f"Scroll interrompu : {e}")
            break

    # =========================
    # Extraction annonces
    # =========================
    cards = page.query_selector_all("div.listingBox")
    logger.info(f"Annonces trouvées : {len(cards)}")

    if not cards:
        return

    for card in cards:
        try:
            raw_link = card.get_attribute("linkref") or ""
            lien = f"https://www.mubawab.tn{raw_link}" if raw_link else ""

            titre_elem = card.query_selector("h2.listingTit a")
            titre = titre_elem.inner_text().strip() if titre_elem else ""

            type_bien = type_bien_url.replace("-", " ").title() if type_bien_url else "Neuf"

            prix_elem = card.query_selector(".priceTag")
            prix = prix_elem.inner_text().strip().replace("\xa0", " ") if prix_elem else ""

            localisation_elem = card.query_selector(".listingH3")
            localisation = localisation_elem.inner_text().strip() if localisation_elem else region_url or "Tunisie"

            surface = ""
            pieces = ""

            details = card.query_selector_all(".adDetailFeature span")
            if len(details) >= 1:
                surface = details[0].inner_text().strip()
            if len(details) >= 2:
                pieces = details[1].inner_text().strip()

            writer.writerow([
                contrat,
                localisation,
                titre,
                type_bien,
                prix,
                surface,
                pieces,
                lien
            ])

        except Exception as e:
            logger.debug(f"Erreur annonce : {e}")


def scrape_mubawab():
    logger.info("=== DÉMARRAGE SCRAPING MUBAWAB.TN ===")

    types_bien = [
        "appartements",
        "maisons",
        "villas",
        "locaux-commerciaux",
        "bureaux",
        "terrains",
        "fermes",
        "immobilier-divers"
    ]

    regions = [
        "",
        "la-marsa",
        "la-soukra",
        "le-kram",
        "ariana-ville",
        "hammamet",
        "nabeul",
        "hammam-sousse",
        "raoued",
        "sahloul",
        "akouda"
    ]

    contrats = ["Vente", "Location", "Vacances", "Neuf"]

    with open("mubawab_complete.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Contrat",
            "Région",
            "Titre",
            "Type",
            "Prix",
            "Surface",
            "Pièces",
            "Lien"
        ])

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=False, slow_mo=200)
            context = browser.new_context(
                viewport={"width": 1366, "height": 768},
                locale="fr-TN"
            )

            page = context.new_page()

            for contrat in contrats:
                logger.info(f"===== {contrat} =====")

                if contrat == "Neuf":
                    scrape_mubawab_page(page, writer, contrat, "", "")
                else:
                    for type_bien in types_bien:
                        for region in regions:
                            scrape_mubawab_page(page, writer, contrat, type_bien, region)

            browser.close()

    logger.success("✅ SCRAPING TERMINÉ → mubawab_complete.csv")


if __name__ == "__main__":
    scrape_mubawab()