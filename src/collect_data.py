"""Collect ML-for-agriculture papers with African-affiliated authors from OpenAlex."""
import os
import sys
import json
import time
import datetime
import requests
from dotenv import load_dotenv

load_dotenv()
KEY = (os.getenv("OPENALEX_API_KEY") or "").strip().strip('"').strip("'")
if not KEY:
    sys.exit("OPENALEX_API_KEY not found. Check your .env file in the project root.")

BASE = "https://api.openalex.org/works"

QUERY = (
    '("machine learning" OR "deep learning" OR "neural network") AND '
    '("crop yield" OR "yield prediction" OR "plant disease" OR '
    '"crop disease" OR "precision agriculture")'
)

# ISO codes of the 54 African countries
AFRICA = (
    "DZ|AO|BJ|BW|BF|BI|CV|CM|CF|TD|KM|CG|CD|CI|DJ|EG|GQ|ER|SZ|ET|GA|GM|GH|GN|GW|KE|"
    "LS|LR|LY|MG|MW|ML|MR|MU|MA|MZ|NA|NE|NG|RW|ST|SN|SC|SL|SO|ZA|SS|SD|TZ|TG|TN|UG|ZM|ZW"
)

FILTER = ",".join([
    f"title_and_abstract.search:{QUERY}",
    f"authorships.countries:{AFRICA}",
    "from_publication_date:2015-01-01",
    "to_publication_date:2026-12-31",
    "type:article|review|preprint",
])

FIELDS = (
    "id,doi,title,publication_year,publication_date,type,language,cited_by_count,"
    "authorships,abstract_inverted_index,primary_topic,topics,keywords,open_access,"
    "primary_location,referenced_works_count,countries_distinct_count"
)

OUT_FILE = "data/raw/works_raw.jsonl"
LOG_FILE = "outputs/pull_log.json"
PER_PAGE = 100
MAX_RECORDS = 10000


def get(params, tries=8):
    """GET with retries on rate-limit and server errors."""
    params = {**params, "api_key": KEY}
    for i in range(tries):
        r = requests.get(BASE, params=params, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            wait = 3 * (i + 1)
            ra = r.headers.get("Retry-After", "")
            if ra.isdigit():
                wait = max(wait, int(ra))
            print(f"  HTTP {r.status_code}, waiting {wait}s (retry {i + 1}/{tries})...")
            time.sleep(wait)
            continue
        sys.exit(f"HTTP {r.status_code}: {r.text[:300].replace(KEY, '<KEY>')}")
    sys.exit("Too many retries. Wait a few minutes and run again.")


def rebuild_abstract(inv):
    """OpenAlex stores abstracts as an inverted index; rebuild plain text."""
    if not inv:
        return None
    pos = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


def main():
    first = get({"filter": FILTER, "per-page": 1})
    total = first["meta"]["count"]
    print(f"Records matching the query: {total}")
    if "--count" in sys.argv:
        return

    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    n, page = 0, 1
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        while n < min(total, MAX_RECORDS):
            data = get({"filter": FILTER, "per-page": PER_PAGE,
                        "page": page, "select": FIELDS})
            results = data.get("results", [])
            if not results:
                break
            for w in results:
                w["abstract"] = rebuild_abstract(w.pop("abstract_inverted_index", None))
                f.write(json.dumps(w, ensure_ascii=False) + "\n")
                n += 1
            f.flush()
            print(f"  saved {n} records...")
            page += 1
            time.sleep(1)

    log = {
        "query": QUERY,
        "africa_country_filter": AFRICA,
        "date_range": "2015-01-01 to 2026-12-31",
        "types": "article|review|preprint",
        "records_matching": total,
        "records_saved": n,
        "date_pulled": datetime.date.today().isoformat(),
        "source": "OpenAlex",
    }
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(f"Done. {n} records saved to {OUT_FILE}")


if __name__ == "__main__":
    main()