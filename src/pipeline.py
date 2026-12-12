"""Clean and reshape raw OpenAlex records into tidy analysis tables.

Input : data/raw/works_raw.jsonl   (from src/collect_data.py)
Output: data/clean/works, authorships, topics, keywords (.parquet)
        outputs/quality_report.json

Run from the project root:  python src/pipeline.py
"""
import json
import os
import re
import datetime
import pandas as pd

RAW = "data/raw/works_raw.jsonl"
CLEAN_DIR = "data/clean"
REPORT = "outputs/quality_report.json"

AFRICA = set(
    "DZ AO BJ BW BF BI CV CM CF TD KM CG CD CI DJ EG GQ ER SZ ET GA GM GH GN GW KE "
    "LS LR LY MG MW ML MR MU MA MZ NA NE NG RW ST SN SC SL SO ZA SS SD TZ TG TN UG ZM ZW".split()
)
TYPE_RANK = {"article": 0, "review": 1, "preprint": 2}


def short_id(x):
    return x.rsplit("/", 1)[-1] if isinstance(x, str) else None


def clean_doi(x):
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", x) if isinstance(x, str) else None


def clean_text(x):
    if not isinstance(x, str):
        return None
    x = re.sub(r"\s+", " ", x).strip()
    return x or None


def norm_title(t):
    return re.sub(r"[^a-z0-9]+", "", t.lower()) if isinstance(t, str) else None


def load_raw():
    with open(RAW, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_tables(records):
    works, auth, topics, kws = [], [], [], []
    for r in records:
        wid = short_id(r.get("id"))
        oa = r.get("open_access") or {}
        src = (r.get("primary_location") or {}).get("source") or {}
        pt = r.get("primary_topic") or {}
        authorships = r.get("authorships") or []

        works.append({
            "work_id": wid,
            "doi": clean_doi(r.get("doi")),
            "title": clean_text(r.get("title")),
            "abstract": clean_text(r.get("abstract")),
            "publication_year": r.get("publication_year"),
            "publication_date": r.get("publication_date"),
            "type": r.get("type"),
            "language": r.get("language"),
            "cited_by_count": r.get("cited_by_count"),
            "referenced_works_count": r.get("referenced_works_count"),
            "is_oa": oa.get("is_oa"),
            "oa_status": oa.get("oa_status"),
            "journal": src.get("display_name"),
            "primary_topic": pt.get("display_name"),
            "primary_subfield": (pt.get("subfield") or {}).get("display_name"),
            "primary_field": (pt.get("field") or {}).get("display_name"),
            "n_authors": len(authorships),
        })

        for a in authorships:
            author = a.get("author") or {}
            base = {
                "work_id": wid,
                "author_id": short_id(author.get("id")),
                "author_name": author.get("display_name"),
                "author_position": a.get("author_position"),
            }
            insts = a.get("institutions") or []
            covered = set()
            for inst in insts:
                covered.add(inst.get("country_code"))
                auth.append({**base,
                             "institution_id": short_id(inst.get("id")),
                             "institution": inst.get("display_name"),
                             "institution_type": inst.get("type"),
                             "country_code": inst.get("country_code")})
            # Countries OpenAlex assigns to the authorship (e.g. from the raw
            # affiliation text) that no listed institution covers. The Africa
            # filter used in collect_data.py relies on these.
            extra = [c for c in (a.get("countries") or []) if c not in covered]
            for cc in extra:
                auth.append({**base, "institution_id": None, "institution": None,
                             "institution_type": None, "country_code": cc})
            if not insts and not extra:
                auth.append({**base, "institution_id": None, "institution": None,
                             "institution_type": None, "country_code": None})

        for t in r.get("topics") or []:
            topics.append({
                "work_id": wid,
                "topic": t.get("display_name"),
                "subfield": (t.get("subfield") or {}).get("display_name"),
                "field": (t.get("field") or {}).get("display_name"),
                "domain": (t.get("domain") or {}).get("display_name"),
                "score": t.get("score"),
            })

        for k in r.get("keywords") or []:
            kws.append({"work_id": wid,
                        "keyword": (k.get("display_name") or "").strip().lower(),
                        "score": k.get("score")})

    return (pd.DataFrame(works), pd.DataFrame(auth),
            pd.DataFrame(topics), pd.DataFrame(kws))


def clean(works, auth, topics, kws):
    stats = {"records_raw": len(works)}

    # 1. exact duplicates by OpenAlex ID
    works = works.drop_duplicates("work_id").copy()
    stats["dropped_duplicate_id"] = stats["records_raw"] - len(works)

    # 2. records without a usable title or year
    before = len(works)
    works = works.dropna(subset=["title", "publication_year"]).copy()
    works["publication_year"] = works["publication_year"].astype(int)
    stats["dropped_missing_title_or_year"] = before - len(works)

    # 3. near-duplicates: same title as preprint + published version (keep published)
    works["title_key"] = works["title"].map(norm_title)
    works["_rank"] = works["type"].map(TYPE_RANK).fillna(9)
    works = works.sort_values(["_rank", "cited_by_count"], ascending=[True, False])
    before = len(works)
    works = works.drop_duplicates("title_key").copy()
    stats["dropped_duplicate_title"] = before - len(works)
    works = works.drop(columns=["_rank", "title_key"])

    # 4. abstract quality: very short abstracts are treated as missing
    works.loc[works["abstract"].str.len().fillna(0) < 50, "abstract"] = None
    works["has_abstract"] = works["abstract"].notna()
    works["text"] = (works["title"] + ". " + works["abstract"].fillna("")).str.strip()

    # 5. keep child tables consistent with the cleaned works
    ids = set(works["work_id"])
    auth = auth[auth["work_id"].isin(ids)].copy()
    topics = topics[topics["work_id"].isin(ids)].copy()
    kws = kws[kws["work_id"].isin(ids)].copy()
    kws = kws[kws["keyword"] != ""].drop_duplicates(["work_id", "keyword"])

    # 6. derived collaboration features
    auth["is_african"] = auth["country_code"].isin(AFRICA)
    pairs = auth.dropna(subset=["country_code"]).drop_duplicates(["work_id", "country_code"])
    g = pairs.groupby("work_id").agg(
        n_countries=("country_code", "nunique"),
        n_african_countries=("is_african", "sum"),
    )
    works = works.merge(g, how="left", left_on="work_id", right_index=True)
    works[["n_countries", "n_african_countries"]] = (
        works[["n_countries", "n_african_countries"]].fillna(0).astype(int)
    )
    works["international_collab"] = works["n_countries"] >= 2

    works = works.reset_index(drop=True)
    return works, auth, topics, kws, stats


def main():
    os.makedirs(CLEAN_DIR, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    works, auth, topics, kws = build_tables(load_raw())
    works, auth, topics, kws, stats = clean(works, auth, topics, kws)

    works.to_parquet(f"{CLEAN_DIR}/works.parquet", index=False)
    works.to_csv(f"{CLEAN_DIR}/works.csv", index=False, encoding="utf-8-sig")
    auth.to_parquet(f"{CLEAN_DIR}/authorships.parquet", index=False)
    topics.to_parquet(f"{CLEAN_DIR}/topics.parquet", index=False)
    kws.to_parquet(f"{CLEAN_DIR}/keywords.parquet", index=False)

    stats.update({
        "records_final": len(works),
        "year_min": int(works["publication_year"].min()),
        "year_max": int(works["publication_year"].max()),
        "pct_missing_abstract": round(100 * (~works["has_abstract"]).mean(), 1),
        "pct_missing_doi": round(100 * works["doi"].isna().mean(), 1),
        "pct_international_collab": round(100 * works["international_collab"].mean(), 1),
        "works_without_african_affiliation": int((works["n_african_countries"] == 0).sum()),
        "authorship_rows": len(auth),
        "unique_authors": int(auth["author_id"].nunique()),
        "unique_institutions": int(auth["institution_id"].nunique()),
        "unique_countries": int(auth["country_code"].nunique()),
        "topic_rows": len(topics),
        "unique_topics": int(topics["topic"].nunique()),
        "keyword_rows": len(kws),
        "date_run": datetime.date.today().isoformat(),
    })
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print("\n=== Data quality report ===")
    for k, v in stats.items():
        print(f"{k:38s} {v}")
    print(f"\nTables saved to {CLEAN_DIR}/")


if __name__ == "__main__":
    main()
