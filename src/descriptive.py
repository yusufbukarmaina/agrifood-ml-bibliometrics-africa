"""Day 4: descriptive bibliometrics on the cleaned OpenAlex tables.

Input : data/clean/works.parquet, data/clean/authorships.parquet
Output: outputs/tables/*.csv      (summary tables)
        outputs/figures/*.html    (interactive Plotly charts)
        outputs/key_findings.json (headline numbers for README and report)

Run from the project root:  python src/descriptive.py
"""
import datetime
import json
import os
import sys

import pandas as pd
import plotly.express as px

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CLEAN = "data/clean"
FIG = "outputs/figures"
TAB = "outputs/tables"
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

CURRENT_YEAR = datetime.date.today().year
GREEN, GREY = "#1D9E75", "#888780"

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


def country_name(code):
    return NAMES.get(code, code)


def save_fig(fig, name):
    fig.update_layout(template="plotly_white", title_x=0.02)
    fig.write_html(f"{FIG}/{name}.html", include_plotlyjs="cdn")


def save_tab(df, name):
    df.to_csv(f"{TAB}/{name}.csv", index=False, encoding="utf-8-sig")


works = pd.read_parquet(f"{CLEAN}/works.parquet")
auth = pd.read_parquet(f"{CLEAN}/authorships.parquet")
works["cited_by_count"] = works["cited_by_count"].fillna(0)
n_papers = len(works)

# ---------------------------------------------------------------- 1. per year
yearly = works.groupby("publication_year").agg(
    papers=("work_id", "count"),
    median_citations=("cited_by_count", "median"),
    pct_international=("international_collab", lambda s: round(100 * s.mean(), 1)),
).reset_index()
save_tab(yearly, "papers_per_year")

plot = yearly[yearly["publication_year"] >= 2017].copy()
plot["year"] = plot["publication_year"].astype(str)
plot.loc[plot["publication_year"] == CURRENT_YEAR, "year"] += " (partial)"
fig = px.bar(plot, x="year", y="papers", text="papers",
             title="Papers per year: ML for crop yield and plant disease, "
                   "African-affiliated authors (OpenAlex)")
fig.update_traces(marker_color=GREEN)
fig.update_layout(xaxis_title="", yaxis_title="Papers")
save_fig(fig, "01_papers_per_year")

# ------------------------------------------------------------- 2. countries
pairs = (auth.dropna(subset=["country_code"])
         .drop_duplicates(["work_id", "country_code"]).copy())
pairs["country"] = pairs["country_code"].map(country_name)
pairs["region"] = pairs["is_african"].map({True: "African", False: "Non-African"})
countries = (pairs.groupby(["country_code", "country", "region"])["work_id"]
             .nunique().reset_index(name="papers")
             .sort_values("papers", ascending=False))
countries["share_of_papers_pct"] = (100 * countries["papers"] / n_papers).round(1)
save_tab(countries, "papers_by_country")

top_c = countries.head(20).sort_values("papers")
fig = px.bar(top_c, x="papers", y="country", orientation="h", color="region",
             color_discrete_map={"African": GREEN, "Non-African": GREY},
             title="Top 20 countries by number of papers (papers with authors from the country)")
fig.update_layout(yaxis_title="", xaxis_title="Papers", legend_title="")
save_fig(fig, "02_top_countries")

african = countries[countries["region"] == "African"]
partners = countries[countries["region"] == "Non-African"]
save_tab(partners.head(30), "top_non_african_partners")

top_p = partners.head(15).sort_values("papers")
fig = px.bar(top_p, x="papers", y="country", orientation="h",
             title="Top non-African partner countries on these papers")
fig.update_traces(marker_color=GREY)
fig.update_layout(yaxis_title="", xaxis_title="Papers")
save_fig(fig, "03_top_partner_countries")

# ----------------------------------------------------------- 3. institutions
inst = (auth.dropna(subset=["institution_id"])
        .drop_duplicates(["work_id", "institution_id"]))
inst_tbl = (inst.groupby("institution_id")
            .agg(institution=("institution", "first"),
                 country_code=("country_code", "first"),
                 papers=("work_id", "nunique"))
            .sort_values("papers", ascending=False).reset_index())
inst_tbl["country"] = inst_tbl["country_code"].map(country_name)
save_tab(inst_tbl.head(50), "top_institutions")

top_i = inst_tbl.head(15).sort_values("papers").copy()
top_i["label"] = top_i["institution"].str.slice(0, 55) + " (" + top_i["country_code"].fillna("?") + ")"
fig = px.bar(top_i, x="papers", y="label", orientation="h",
             title="Top 15 institutions by number of papers")
fig.update_traces(marker_color=GREEN)
fig.update_layout(yaxis_title="", xaxis_title="Papers")
save_fig(fig, "04_top_institutions")

# ---------------------------------------------------------------- 4. journals
journals = (works["journal"].dropna().value_counts().head(15)
            .rename_axis("journal").reset_index(name="papers"))
save_tab(journals, "top_journals")
top_j = journals.sort_values("papers").copy()
top_j["journal"] = top_j["journal"].str.slice(0, 60)
fig = px.bar(top_j, x="papers", y="journal", orientation="h",
             title="Top 15 journals and venues")
fig.update_traces(marker_color=GREY)
fig.update_layout(yaxis_title="", xaxis_title="Papers")
save_fig(fig, "05_top_journals")

# ---------------------------------------------------------------- 5. citations
cit = works["cited_by_count"]
p90 = float(cit.quantile(0.90))
top_cited = works.nlargest(10, "cited_by_count")[
    ["title", "publication_year", "journal", "cited_by_count", "doi"]]
save_tab(top_cited, "top_cited_papers")

fig = px.histogram(works, x="cited_by_count", nbins=60, log_y=True,
                   title="Citation distribution (log scale): a few papers get most citations")
fig.update_traces(marker_color=GREEN)
fig.update_layout(xaxis_title="Citations", yaxis_title="Papers (log scale)")
save_fig(fig, "06_citation_distribution")

top10_share = 100 * cit[cit >= p90].sum() / cit.sum() if cit.sum() else 0

# ------------------------------------------------------------ 6. open access
oa_col = works["oa_status"].fillna("unknown")
oa = oa_col.value_counts().rename_axis("oa_status").reset_index(name="papers")
oa["share_pct"] = (100 * oa["papers"] / n_papers).round(1)
save_tab(oa, "open_access")
fig = px.pie(oa, names="oa_status", values="papers", hole=0.45,
             title="Open access status of papers")
save_fig(fig, "07_open_access")
pct_oa = 100 * works["is_oa"].fillna(False).astype(bool).mean()

# ------------------------------------------------------------ 7. collaboration
collab_plot = yearly[yearly["publication_year"] >= 2019]
fig = px.line(collab_plot, x="publication_year", y="pct_international", markers=True,
              title="Share of papers with authors from 2+ countries, by year (%)")
fig.update_traces(line_color=GREEN)
fig.update_layout(xaxis_title="", yaxis_title="% international", yaxis_range=[0, 100])
save_fig(fig, "08_international_collaboration")

by_collab = works.groupby("international_collab")["cited_by_count"].agg(
    ["count", "median", "mean"]).round(1).reset_index()
by_collab["international_collab"] = by_collab["international_collab"].map(
    {True: "International (2+ countries)", False: "Single country"})
save_tab(by_collab, "citations_by_collaboration")

# ------------------------------------------------------------- key findings
def pct(x):
    return round(float(x), 1)


def count_year(y):
    row = yearly.loc[yearly["publication_year"] == y, "papers"]
    return int(row.iloc[0]) if len(row) else 0


p22, p25 = count_year(2022), count_year(2025)
top5 = countries.head(5)
med_intl = by_collab.loc[by_collab["international_collab"].str.startswith("Inter"), "median"]
med_single = by_collab.loc[by_collab["international_collab"].str.startswith("Single"), "median"]

findings = {
    "papers": n_papers,
    "years_covered": f"{int(works['publication_year'].min())}-{int(works['publication_year'].max())}",
    "papers_2022": p22,
    "papers_2025": p25,
    "growth_2022_to_2025_x": round(p25 / p22, 1) if p22 else None,
    "top_5_countries": {r.country: int(r.papers) for r in top5.itertuples()},
    "african_countries_represented": int(african["country_code"].nunique()),
    "top_african_country": african.iloc[0]["country"] if len(african) else None,
    "top_non_african_partner": partners.iloc[0]["country"] if len(partners) else None,
    "top_institution": inst_tbl.iloc[0]["institution"],
    "top_journal": journals.iloc[0]["journal"] if len(journals) else None,
    "pct_international_collab": pct(100 * works["international_collab"].mean()),
    "median_citations": float(cit.median()),
    "mean_citations": pct(cit.mean()),
    "pct_papers_zero_citations": pct(100 * (cit == 0).mean()),
    "top10pct_papers_share_of_citations": pct(top10_share),
    "pct_open_access": pct(pct_oa),
    "median_citations_international": float(med_intl.iloc[0]) if len(med_intl) else None,
    "median_citations_single_country": float(med_single.iloc[0]) if len(med_single) else None,
    "date_run": datetime.date.today().isoformat(),
}
with open("outputs/key_findings.json", "w", encoding="utf-8") as f:
    json.dump(findings, f, indent=2, ensure_ascii=False)

print("\n=== Key findings ===")
for k, v in findings.items():
    print(f"{k:38s} {v}")
print(f"\nCharts saved to {FIG}/   Tables saved to {TAB}/")
