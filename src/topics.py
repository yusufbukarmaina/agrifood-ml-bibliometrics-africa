"""Day 6: topic modelling of titles and abstracts (TF-IDF + NMF, scikit-learn).

Input : data/clean/works.parquet
Output: outputs/tables/topics_summary.csv, topic_representative_papers.csv, topic_trends.csv
        outputs/figures/11_topic_sizes.html, 12_topics_over_time.html, 13_topic_growth.html
        outputs/topic_findings.json
        data/clean/works_topics.parquet   (paper-level topic assignment, not uploaded)

Run from the project root:  python src/topics.py
Workflow: run once, read the top terms it prints, write your own topic names in
TOPIC_LABELS below, then run again so the charts use your names.
"""
import datetime
import json
import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---- settings you can change -------------------------------------------------
N_TOPICS = 10          # try 8 to 12
MIN_DF = 5             # a term must appear in at least this many papers
MAX_DF = 0.5           # ignore terms that appear in more than 50% of papers
N_TERMS = 10           # top terms shown per topic
SPLIT_YEAR = 2022      # compare share of topics up to this year vs after it
# After the first run, fill in your own names, e.g.
# TOPIC_LABELS = {1: "Plant disease detection with CNNs", 2: "Crop yield forecasting", ...}
TOPIC_LABELS = {
    1: "Plant disease detection: deep learning overview",
    2: "Crop yield prediction and regression models",
    3: "AI, climate and food-systems adoption",
    4: "Hybrid and lightweight deep learning frameworks",
    5: "Remote sensing and vegetation indices",
    6: "IoT, smart farming and irrigation",
    7: "Leaf image disease detection (tomato)",
    8: "CNN-based image classification",
    9: "Soil nutrients and fertilizer recommendation",
    10: "Weed detection and UAV imagery",
}
# ------------------------------------------------------------------------------

CUSTOM_STOP = {
    "paper", "study", "studies", "results", "result", "proposed", "propose", "approach",
    "approaches", "method", "methods", "based", "using", "used", "use", "show", "shows",
    "shown", "also", "however", "present", "presented", "article", "research", "work",
    "analysis", "elsevier", "copyright", "rights", "reserved", "springer", "ieee",
    "published", "paper", "novel", "different", "various", "high", "highly", "new",
    "performance", "accuracy", "obtained", "achieved", "compared", "demonstrated",
    "review", "literature", "abstract", "et", "al", "applied", "application",
    "applications", "developed", "development", "improve", "improved", "provide",
    "provides", "importance", "significant", "need", "needs", "potential",
}
STOP = list(ENGLISH_STOP_WORDS | CUSTOM_STOP)

CLEAN = "data/clean"
FIG = "outputs/figures"
TAB = "outputs/tables"
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)
CURRENT_YEAR = datetime.date.today().year
PALETTE = ["#1D9E75", "#D85A30", "#378ADD", "#7F77DD", "#BA7517", "#D4537E",
           "#639922", "#E24B4A", "#0F6E56", "#888780", "#5DCAA5", "#F0997B"]


def save_fig(fig, name):
    fig.update_layout(template="plotly_white", title_x=0.02)
    fig.write_html(f"{FIG}/{name}.html", include_plotlyjs="cdn")


# =============================================================== data
works = pd.read_parquet(f"{CLEAN}/works.parquet")
docs = works[works["has_abstract"]].copy().reset_index(drop=True)
print(f"Papers with abstracts used for topic modelling: {len(docs)} of {len(works)}")

# =============================================================== TF-IDF + NMF
vec = TfidfVectorizer(
    stop_words=STOP, ngram_range=(1, 2), min_df=MIN_DF, max_df=MAX_DF,
    token_pattern=r"(?u)\b[a-z][a-z\-]{2,}\b", sublinear_tf=True,
)
X = vec.fit_transform(docs["text"].str.lower())
terms = np.array(vec.get_feature_names_out())
print(f"Vocabulary size: {len(terms)} terms")

nmf = NMF(n_components=N_TOPICS, init="nndsvd", random_state=42, max_iter=600)
W = nmf.fit_transform(X)      # paper x topic weights
H = nmf.components_           # topic x term weights

top_terms = {}
for t in range(N_TOPICS):
    idx = np.argsort(H[t])[::-1][:N_TERMS]
    top_terms[t + 1] = terms[idx].tolist()


def label_of(t):
    if t in TOPIC_LABELS:
        return TOPIC_LABELS[t]
    return f"T{t}: " + ", ".join(top_terms[t][:3])


labels = {t: label_of(t) for t in range(1, N_TOPICS + 1)}

row_sum = W.sum(axis=1)
docs["topic"] = W.argmax(axis=1) + 1
docs["topic_weight_share"] = np.where(row_sum > 0, W.max(axis=1) / np.where(row_sum == 0, 1, row_sum), 0)
docs["topic_label"] = docs["topic"].map(labels)
docs[["work_id", "publication_year", "title", "cited_by_count", "topic", "topic_label",
      "topic_weight_share"]].to_parquet(f"{CLEAN}/works_topics.parquet", index=False)

# =============================================================== summary tables
summary = (docs.groupby("topic").agg(
    papers=("work_id", "count"),
    median_citations=("cited_by_count", "median"),
).reset_index())
summary["share_pct"] = (100 * summary["papers"] / len(docs)).round(1)
summary["label"] = summary["topic"].map(labels)
summary["top_terms"] = summary["topic"].map(lambda t: ", ".join(top_terms[t]))
summary = summary.sort_values("papers", ascending=False)
summary.to_csv(f"{TAB}/topics_summary.csv", index=False, encoding="utf-8-sig")

rep_rows = []
for t in range(1, N_TOPICS + 1):
    order = np.argsort(W[:, t - 1])[::-1][:3]
    for rank, i in enumerate(order, 1):
        r = docs.iloc[i]
        rep_rows.append({"topic": t, "label": labels[t], "rank": rank, "title": r["title"],
                         "year": r["publication_year"], "citations": r["cited_by_count"],
                         "doi": r["doi"]})
pd.DataFrame(rep_rows).to_csv(f"{TAB}/topic_representative_papers.csv",
                              index=False, encoding="utf-8-sig")

# =============================================================== charts
s = summary.sort_values("papers").copy()
s["short"] = s["label"].str.slice(0, 70)
fig = px.bar(s, x="papers", y="short", orientation="h", text="papers",
             title=f"Research topics found by NMF topic modelling ({len(docs)} papers with abstracts)")
fig.update_traces(marker_color="#1D9E75")
fig.update_layout(yaxis_title="", xaxis_title="Papers", height=550)
save_fig(fig, "11_topic_sizes")

by_year = docs[docs["publication_year"] >= 2019]
ct = pd.crosstab(by_year["publication_year"], by_year["topic"])
trend = (100 * ct.div(ct.sum(axis=1), axis=0)).round(1)
trend.columns = [labels[c] for c in trend.columns]
trend.reset_index().to_csv(f"{TAB}/topic_trends.csv", index=False, encoding="utf-8-sig")

long = trend.reset_index().melt(id_vars="publication_year", var_name="topic", value_name="share_pct")
long["year"] = long["publication_year"].astype(str)
long.loc[long["publication_year"] == CURRENT_YEAR, "year"] += " (partial)"
long["topic"] = long["topic"].str.slice(0, 60)
fig = px.bar(long, x="year", y="share_pct", color="topic", color_discrete_sequence=PALETTE,
             title="Share of papers by topic and year (%)")
fig.update_layout(xaxis_title="", yaxis_title="Share of papers (%)", legend_title="Topic", height=600)
save_fig(fig, "12_topics_over_time")

early = docs[docs["publication_year"] <= SPLIT_YEAR]
late = docs[docs["publication_year"] > SPLIT_YEAR]
share_early = (100 * early["topic"].value_counts(normalize=True)).reindex(range(1, N_TOPICS + 1)).fillna(0)
share_late = (100 * late["topic"].value_counts(normalize=True)).reindex(range(1, N_TOPICS + 1)).fillna(0)
growth = pd.DataFrame({
    "topic": range(1, N_TOPICS + 1),
    "label": [labels[t] for t in range(1, N_TOPICS + 1)],
    f"share_to_{SPLIT_YEAR}_pct": share_early.round(1).values,
    f"share_after_{SPLIT_YEAR}_pct": share_late.round(1).values,
})
growth["change_pp"] = (growth[f"share_after_{SPLIT_YEAR}_pct"] - growth[f"share_to_{SPLIT_YEAR}_pct"]).round(1)
growth = growth.sort_values("change_pp")
g = growth.copy()
g["short"] = g["label"].str.slice(0, 60)
g["direction"] = np.where(g["change_pp"] >= 0, "Growing share", "Shrinking share")
fig = px.bar(g, x="change_pp", y="short", orientation="h", color="direction",
             color_discrete_map={"Growing share": "#1D9E75", "Shrinking share": "#D85A30"},
             title=f"Change in topic share: papers up to {SPLIT_YEAR} vs after {SPLIT_YEAR} (percentage points)")
fig.update_layout(yaxis_title="", xaxis_title="Change in share (pp)", legend_title="", height=550)
save_fig(fig, "13_topic_growth")

# =============================================================== findings
findings = {
    "method": "TF-IDF (unigrams and bigrams) + Non-negative Matrix Factorisation (scikit-learn)",
    "n_topics": N_TOPICS,
    "papers_modelled": len(docs),
    "papers_total": len(works),
    "vocabulary_size": int(len(terms)),
    "largest_topics": {r.label: int(r.papers) for r in summary.head(3).itertuples()},
    "fastest_growing_topics": {r.label: float(r.change_pp) for r in growth.tail(3).iloc[::-1].itertuples()},
    "fastest_shrinking_topics": {r.label: float(r.change_pp) for r in growth.head(3).itertuples()},
    "split_year": SPLIT_YEAR,
    "papers_up_to_split": len(early),
    "papers_after_split": len(late),
    "date_run": datetime.date.today().isoformat(),
}
with open("outputs/topic_findings.json", "w", encoding="utf-8") as f:
    json.dump(findings, f, indent=2, ensure_ascii=False)

print("\n=== Topics (read these, then name them in TOPIC_LABELS) ===")
for r in summary.sort_values("topic").itertuples():
    print(f"\nTopic {r.topic}  |  {r.papers} papers ({r.share_pct}%)")
    print("  terms:", r.top_terms)
print("\n=== Share change (percentage points) ===")
for r in growth.sort_values("change_pp", ascending=False).itertuples():
    print(f"  {r.change_pp:+5.1f}  Topic {r.topic}: {r.label[:70]}")
print(f"\nCharts saved to {FIG}/ (11, 12, 13). Tables saved to {TAB}/")
