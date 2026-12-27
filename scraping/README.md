# Scrapers

These scripts collected the listings used in this project, in February 2026.

| Script | Approach | Output columns |
|---|---|---|
| `mubawab_api_scraper.py` | Reads the site's paginated JSON endpoint with `requests` and parses it with BeautifulSoup | ID, title, price, city, link |
| `mubawab_selenium_scraper.py` | Walks the result pages in Chrome with Selenium | ID, title, price, city, surface, rooms, link |
| `verdar_scraper.py` | Infinite-scroll pages with Playwright, by contract type, property type and region | contract, region, title, type, price, surface, rooms, link |

```bash
pip install -r requirements-extra.txt
pip install playwright loguru && playwright install chromium   # verdar_scraper.py only
```

## Responsible use

- The scripts pause between pages (2–4 s). Keep these delays, or make them longer.
- Check each site's terms of use and `robots.txt` before running a scraper.
- Raw outputs can contain personal data such as seller names and phone numbers. Keep them
  out of version control: `data/raw/` is git-ignored. Publish only anonymised extracts,
  like `data/listings_clean.csv` (built by `scripts/prepare_listings.py`).
- The data was collected for academic research only.
