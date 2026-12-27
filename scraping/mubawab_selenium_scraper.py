import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # emoji-safe on Windows consoles
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
import time, csv, re

options = webdriver.ChromeOptions()
options.add_argument("--start-maximized")
options.add_argument("--disable-blink-features=AutomationControlled")

driver = webdriver.Chrome(
    service=Service(ChromeDriverManager().install()),
    options=options
)

with open("annonces_mubawab_FINAL2_AVEC_PRIX.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "ID","Titre","Prix_TND","Ville","Surface","Pieces","Lien"
    ])

    annonce_id = 1

    for page in range(501, 701):
        url = f"https://www.mubawab.tn/fr/cc/immobilier-a-vendre-all?page={page}"
        print(f"🔄 Page {page}")
        driver.get(url)

        try:
            WebDriverWait(driver, 15).until(
                EC.presence_of_element_located((By.CLASS_NAME, "listingBox"))
            )
        except:
            print("🚫 Fin des pages / blocage")
            break

        annonces = driver.find_elements(By.CLASS_NAME, "listingBox")
        if not annonces:
            break

        for a in annonces:
            try:
                titre = a.find_element(By.CLASS_NAME, "listingTit").text
            except:
                titre = ""

            # 🔥 PRIX ROBUSTE
            prix = ""
            spans = a.find_elements(By.TAG_NAME, "span")
            for s in spans:
                if "DT" in s.text or "TND" in s.text:
                    prix = re.sub(r"[^\d]", "", s.text)
                    break

            try:
                ville = a.find_element(By.CLASS_NAME, "listingH3").text
            except:
                ville = ""

            try:
                surface = a.find_element(By.CLASS_NAME, "iconSurface").text
                surface = re.sub(r"[^\d]", "", surface)
            except:
                surface = ""

            try:
                pieces = a.find_element(By.CLASS_NAME, "iconRooms").text
                pieces = re.sub(r"[^\d]", "", pieces)
            except:
                pieces = ""

            try:
                lien = a.find_element(By.TAG_NAME, "a").get_attribute("href")
            except:
                lien = ""

            writer.writerow([
                annonce_id, titre, prix, ville, surface, pieces, lien
            ])
            annonce_id += 1

        time.sleep(4)

driver.quit()
print("✅ Scraping terminé AVEC prix")
