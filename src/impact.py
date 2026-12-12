"""Day 7: field-normalised impact, SDG alignment and funders (open proxy for policy/societal reach).

Stage 1 fetches extra fields for the papers already in your dataset (cached after the first run):
    fwci, citation_normalized_percentile, sustainable_development_goals, funders
Stage 2 analyses them.

Input : data/clean/works.parquet, authorships.parquet (and works_topics.parquet if present)
Cache : data/raw/enrichment.jsonl
Output: outputs/tables/impact_*.csv, sdg_alignment.csv, top_funders.csv, top_fwci_papers.csv
        outputs/figures/14..18_*.html
        outputs/impact_findings.json

Run from the project root:  python src/impact.py
Use --refetch to download the extra fields again.
"""
import datetime
import json
import os
import sys
import time

import pandas as pd
import plotly.express as px
import requests
from dotenv import load_dotenv

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
load_dotenv()

KEY = (os.getenv("OPENALEX_API_KEY") or "").strip().strip('"').strip("'")
BASE = "https://api.openalex.org/works"
FIELDS = "id,fwci,citation_normalized_percentile,sustainable_development_goals,funders"
BATCH = 50
CLEAN, ENR = "data/clean", "data/raw/enrichment.jsonl"
FIG, TAB = "outputs/figures", "outputs/tables"
MIN_PAPERS_COUNTRY = 15
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)
GREEN, GREY, CORAL = "#1D9E75", "#888780", "#D85A30"

NAMES = {
    "DZ": "Algeria", "AO": "Angola", "BJ": "Benin", "BW": "Botswana", "BF": "Burkina Faso",
    "BI": "Burundi", "CV": "Cabo Verde", "CM": "Cameroon", "CF": "Central African Republic",
    "TD": "Chad", "KM": "Comoros", "CG": "Congo", "CD": "DR Congo", "CI": "Cote d'Ivoire",
    "DJ": "Djibouti", "EG": "Egypt", "GQ": "Equatorial Guinea", "ER": "Eritrea",
    "SZ": "Eswatini", "ET": "Ethiopia", "GA": "Gabon", "GM": "Gambia", "GH": "Ghana",
    "GN": "Guinea", "GW": "Guinea-Bissau", "KE": "Kenya", "LS": "Lesotho", "LR": "Liberia",
    "LY": "Libya", "MG": "Madagascar", "MW": "Malawi", "ML": "Mali", "MR": "Mauritania",
    "MU": "Mauritius", "MA": "Morocco", "MZ": "Mozambique", "NA": "Namibia", "NE": "Niger",
    "NG": "Nigeria", "RW": "Rwanda", "ST": "Sao Tome and Principe", "SN": "Senegal",
    "SC": "Seychelles", "SL": "Sierra Leone", "SO": "Somalia", "ZA": "South Africa",
    "SS": "South Sudan", "SD": "Sudan", "TZ": "Tanzania", "TG": "Togo", "TN": "Tunisia",
    "UG": "Uganda", "ZM": "Zambia", "ZW": "Zimbabwe",
    "US": "United States", "GB": "United Kingdom", "CN": "China", "IN": "India",
    "DE": "Germany", "FR": "France", "CA": "Canada", "AU": "Australia", "SA": "Saudi Arabia",
    "PK": "Pakistan", "BD": "Bangladesh", "IT": "Italy", "ES": "Spain", "NL": "Netherlands",
    "BE": "Belgium", "CH": "Switzerland", "JP": "Japan", "KR": "South Korea",
    "MY": "Malaysia", "TR": "Turkiye", "BR": "Brazil", "AE": "United Arab Emirates",
    "SE": "Sweden", "NO": "Norway", "DK": "Denmark", "FI": "Finland", "AT": "Austria",
    "PT": "Portugal", "IE": "Ireland", "NZ": "New Zealand", "ID": "Indonesia",
    "TH": "Thailand", "VN": "Vietnam", "IR": "Iran", "IQ": "Iraq", "JO": "Jordan",
    "QA": "Qatar", "OM": "Oman", "SG": "Singapore", "HK": "Hong Kong", "PL": "Poland",
    "GR": "Greece", "MX": "Mexico", "CO": "Colombia",
}


def short_id(x):
    return x.rsplit("/", 1)[-1] if isinstance(x, str) else None


def save_fig(fig, name):
    fig.update_layout(template="plotly_white", title_x=0.02)
    fig.write_html(f"{FIG}/{name}.html", include_plotlyjs="cdn")


def save_tab(df, name):
    df.to_csv(f"{TAB}/{name}.csv", index=False, encoding="utf-8-sig")


def get(params, tries=8):
    params = {**params, "api_key": KEY}
    for i in range(tries):
        r = requests.get(BASE, params=params, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            wait = 3 * (i + 1)
            print(f"  HTTP {r.status_code}, waiting {wait}s (retry {i + 1}/{tries})...")
            time.sleep(wait)
            continue
        sys.exit(f"HTTP {r.status_code}: {r.text[:300].replace(KEY, '<KEY>')}")
    sys.exit("Too many retries. Wait a few minutes and run again.")


# ================================================================ stage 1: fetch
works = pd.read_parquet(f"{CLEAN}/works.parquet")
ids = works["work_id"].tolist()

if "--refetch" in sys.argv or not os.path.exists(ENR):
    if not KEY:
        sys.exit("OPENALEX_API_KEY not found. Check your .env file in the project root.")
    print(f"Fetching impact, SDG and funder data for {len(ids)} papers...")
    n = 0
    with open(ENR, "w", encoding="utf-8") as f:
        for i in range(0, len(ids), BATCH):
            chunk = ids[i:i + BATCH]
            data = get({"filter": "openalex:" + "|".join(chunk),
                        "per-page": 100, "select": FIELDS})
            for w in data.get("results", []):
                f.write(json.dumps(w, ensure_ascii=False) + "\n")
                n += 1
            print(f"  fetched {n} records...")
            time.sleep(1)
    print(f"Saved to {ENR}")
else:
    print(f"Using cached {ENR} (run with --refetch to download again)")

# ================================================================ stage 2: parse
rows, sdg_rows, fund_rows = [], [], []
with open(ENR, encoding="utf-8") as f:
    for line in f:
        w = json.loads(line)
        wid = short_id(w.get("id"))
        cnp = w.get("citation_normalized_percentile") or {}
        funders = w.get("funders") or []
        rows.append({
            "work_id": wid,
            "fwci": w.get("fwci"),
            "top10": cnp.get("is_in_top_10_percent"),
            "top1": cnp.get("is_in_top_1_percent"),
            "has_funder": len(funders) > 0,
        })
        for s in w.get("sustainable_development_goals") or []:
            try:
                num = int(str(s.get("id", "")).rsplit("/", 1)[-1])
            except ValueError:
                continue
            sdg_rows.append({"work_id": wid, "sdg": num, "name": s.get("display_name"),
                             "score": s.get("score")})
        for fu in funders:
            fund_rows.append({"work_id": wid, "funder": fu.get("display_name")})

enr = pd.DataFrame(rows)
df = works.merge(enr, on="work_id", how="left")
n_papers = len(df)
n_enr = int(enr["work_id"].nunique())
print(f"Papers: {n_papers}; with extra data: {n_enr}")

df["fwci"] = pd.to_numeric(df["fwci"], errors="coerce")
df["top10"] = df["top10"].astype("boolean")
fw = df.dropna(subset=["fwci"])


def pct_top10(s):
    s = s.dropna()
    return round(100 * s.astype(bool).mean(), 1) if len(s) else None


# ------------------------------------------------------- collaboration type
def collab_type(r):
    if r["n_countries"] <= 1:
        return "Single country"
    if r["n_countries"] == r["n_african_countries"]:
        return "Several African countries only"
    return "African + non-African partners"


df["collab_type"] = df.apply(collab_type, axis=1)
by_collab = df.groupby("collab_type").agg(
    papers=("work_id", "count"),
    median_fwci=("fwci", "median"),
    mean_fwci=("fwci", "mean"),
    pct_in_global_top10=("top10", pct_top10),
).round(2).reset_index().sort_values("papers", ascending=False)
save_tab(by_collab, "impact_by_collaboration_type")

fig = px.bar(by_collab, x="collab_type", y="pct_in_global_top10", text="pct_in_global_top10",
             title="Share of papers in the global top 10% most cited (field, year and type normalised)")
fig.update_traces(marker_color=GREEN)
fig.add_hline(y=10, line_dash="dash", line_color=CORAL, annotation_text="10% = world average")
fig.update_layout(xaxis_title="", yaxis_title="% of papers in global top 10%")
save_fig(fig, "14_impact_by_collaboration")

# ------------------------------------------------------------ country impact
auth = pd.read_parquet(f"{CLEAN}/authorships.parquet")
pairs = (auth.dropna(subset=["country_code"])
         .drop_duplicates(["work_id", "country_code"])[["work_id", "country_code", "is_african"]])
pc = pairs.merge(df[["work_id", "fwci", "top10"]], on="work_id", how="left")
ctry = pc.groupby("country_code").agg(
    papers=("work_id", "nunique"),
    median_fwci=("fwci", "median"),
    pct_in_global_top10=("top10", pct_top10),
    is_african=("is_african", "first"),
).reset_index()
ctry["country"] = ctry["country_code"].map(lambda c: NAMES.get(c, c))
ctry["region"] = ctry["is_african"].map({True: "African", False: "Non-African"})
ctry = ctry[ctry["papers"] >= MIN_PAPERS_COUNTRY].round(2).sort_values("median_fwci", ascending=False)
save_tab(ctry.drop(columns="is_african"), "impact_by_country")

fig = px.scatter(ctry, x="papers", y="median_fwci", text="country", color="region",
                 color_discrete_map={"African": GREEN, "Non-African": GREY}, log_x=True,
                 title=f"Output vs field-normalised impact (countries with {MIN_PAPERS_COUNTRY}+ papers)")
fig.add_hline(y=1, line_dash="dash", line_color=CORAL, annotation_text="FWCI 1 = world average")
fig.update_traces(textposition="top center", marker=dict(size=11))
fig.update_layout(xaxis_title="Papers (log scale)", yaxis_title="Median FWCI", legend_title="", height=650)
save_fig(fig, "15_country_output_vs_impact")

# ----------------------------------------------------------------- topics
topic_pct = None
tp = f"{CLEAN}/works_topics.parquet"
if os.path.exists(tp):
    tt = pd.read_parquet(tp)[["work_id", "topic_label"]].merge(
        df[["work_id", "fwci", "top10"]], on="work_id", how="left")
    topic_imp = tt.groupby("topic_label").agg(
        papers=("work_id", "count"), median_fwci=("fwci", "median"),
        pct_in_global_top10=("top10", pct_top10)).round(2).reset_index()
    topic_imp = topic_imp.sort_values("median_fwci")
    save_tab(topic_imp.sort_values("median_fwci", ascending=False), "impact_by_topic")
    t = topic_imp.copy()
    t["label"] = t["topic_label"].str.slice(0, 60)
    fig = px.bar(t, x="median_fwci", y="label", orientation="h", text="median_fwci",
                 title="Median field-weighted citation impact by topic")
    fig.update_traces(marker_color=GREEN)
    fig.add_vline(x=1, line_dash="dash", line_color=CORAL)
    fig.update_layout(yaxis_title="", xaxis_title="Median FWCI", height=550)
    save_fig(fig, "16_impact_by_topic")
    topic_pct = topic_imp.iloc[::-1].head(3)[["topic_label", "median_fwci"]]

# -------------------------------------------------------------------- SDGs
sdg = pd.DataFrame(sdg_rows)
if len(sdg):
    sd = (sdg.groupby("sdg").agg(name=("name", "first"), papers=("work_id", "nunique"))
          .reset_index().sort_values("papers", ascending=False))
    sd["share_pct"] = (100 * sd["papers"] / n_papers).round(1)
    sd["label"] = "SDG " + sd["sdg"].astype(str) + ": " + sd["name"].astype(str)
    save_tab(sd, "sdg_alignment")
    s = sd.head(10).sort_values("papers")
    fig = px.bar(s, x="papers", y="label", orientation="h", text="papers",
                 title="UN Sustainable Development Goals tagged on these papers (OpenAlex classifier, score > 0.4)")
    fig.update_traces(marker_color=GREEN)
    fig.update_layout(yaxis_title="", xaxis_title="Papers", height=500)
    save_fig(fig, "17_sdg_alignment")
    pct_any_sdg = round(100 * sdg["work_id"].nunique() / n_papers, 1)
    sdg2 = sd.loc[sd["sdg"] == 2, "papers"]
    pct_sdg2 = round(100 * int(sdg2.iloc[0]) / n_papers, 1) if len(sdg2) else 0.0
else:
    sd, pct_any_sdg, pct_sdg2 = pd.DataFrame(), 0.0, 0.0

# ----------------------------------------------------------------- funders
fund = pd.DataFrame(fund_rows)
pct_funded = round(100 * df["has_funder"].fillna(False).astype(bool).mean(), 1)
if len(fund):
    fd = (fund.dropna(subset=["funder"]).groupby("funder")["work_id"].nunique()
          .sort_values(ascending=False).head(25).rename_axis("funder")
          .reset_index(name="papers"))
    save_tab(fd, "top_funders")
    f15 = fd.head(15).sort_values("papers").copy()
    f15["funder"] = f15["funder"].str.slice(0, 60)
    fig = px.bar(f15, x="papers", y="funder", orientation="h", text="papers",
                 title=f"Top funders acknowledged ({pct_funded}% of papers list a funder)")
    fig.update_traces(marker_color=GREY)
    fig.update_layout(yaxis_title="", xaxis_title="Papers", height=550)
    save_fig(fig, "18_top_funders")
else:
    fd = pd.DataFrame(columns=["funder", "papers"])

# ------------------------------------------------------- most influential
top = (fw.sort_values("fwci", ascending=False).head(15)
       [["title", "publication_year", "journal", "fwci", "cited_by_count", "doi"]].round(1))
save_tab(top, "top_fwci_papers")

# ---------------------------------------------------------------- findings
findings = {
    "papers": n_papers,
    "papers_with_fwci": int(len(fw)),
    "median_fwci": round(float(fw["fwci"].median()), 2),
    "mean_fwci": round(float(fw["fwci"].mean()), 2),
    "pct_in_global_top10": pct_top10(df["top10"]),
    "pct_in_global_top1": pct_top10(df["top1"].astype("boolean")),
    "impact_by_collaboration_type": {
        r.collab_type: {"papers": int(r.papers), "median_fwci": r.median_fwci,
                        "pct_top10": r.pct_in_global_top10}
        for r in by_collab.itertuples()},
    "highest_median_fwci_countries": {r.country: r.median_fwci for r in ctry.head(5).itertuples()},
    "most_productive_countries_fwci": {
        r.country: r.median_fwci for r in ctry.sort_values("papers", ascending=False).head(5).itertuples()},
    "pct_papers_with_sdg_tag": pct_any_sdg,
    "pct_papers_tagged_sdg2_zero_hunger": pct_sdg2,
    "top_sdgs": {r.label: int(r.papers) for r in sd.head(5).itertuples()} if len(sd) else {},
    "pct_papers_with_funder": pct_funded,
    "top_funders": {r.funder: int(r.papers) for r in fd.head(5).itertuples()},
    "highest_impact_topics": ({r.topic_label: r.median_fwci for r in topic_pct.itertuples()}
                              if topic_pct is not None else {}),
    "date_run": datetime.date.today().isoformat(),
}
with open("outputs/impact_findings.json", "w", encoding="utf-8") as f:
    json.dump(findings, f, indent=2, ensure_ascii=False)

print("\n=== Impact, SDG and funder findings ===")
for k, v in findings.items():
    print(f"{k}: {v}")
print(f"\nCharts saved to {FIG}/ (14 to 18). Tables saved to {TAB}/")
