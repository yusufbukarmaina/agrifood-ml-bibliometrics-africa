"""Day 5: network analysis of the cleaned OpenAlex tables.

Builds two networks with networkx:
  1. Country collaboration network (countries linked when they co-author a paper)
  2. Keyword co-occurrence network (keywords linked when they appear on the same paper)

Input : data/clean/works.parquet, authorships.parquet, keywords.parquet
Output: outputs/tables/country_network_metrics.csv, country_collaboration_pairs.csv,
        keyword_network_metrics.csv
        outputs/figures/09_country_network.html, 10_keyword_network.html
        outputs/network_findings.json

Run from the project root:  python src/network.py
"""
import datetime
import json
import os
import sys
from collections import Counter
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CLEAN = "data/clean"
FIG = "outputs/figures"
TAB = "outputs/tables"
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

# ---- settings you can change -------------------------------------------------
MIN_PAPERS_C = 8      # countries need at least this many papers to be drawn
MIN_EDGE_C = 2        # country pairs need at least this many joint papers to be drawn
TOP_KW = 45           # number of keywords drawn
MIN_KW_FREQ = 5       # keywords must appear in at least this many papers
MIN_EDGE_KW = 3       # keyword pairs need at least this many shared papers to be drawn
# Generic words that are just the search terms; they would link everything together.
STOP_KW = {
    "machine learning", "deep learning", "neural network", "artificial neural network",
    "artificial intelligence", "agriculture", "crop yield", "yield prediction",
    "plant disease", "crop disease", "precision agriculture", "crop", "yield",
}
# ------------------------------------------------------------------------------

PALETTE = ["#1D9E75", "#D85A30", "#378ADD", "#7F77DD", "#BA7517",
           "#D4537E", "#639922", "#E24B4A", "#0F6E56", "#888780"]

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
AFRICA = {c for c in NAMES if c in (
    "DZ AO BJ BW BF BI CV CM CF TD KM CG CD CI DJ EG GQ ER SZ ET GA GM GH GN GW KE "
    "LS LR LY MG MW ML MR MU MA MZ NA NE NG RW ST SN SC SL SO ZA SS SD TZ TG TN UG ZM ZW"
).split()}


def cname(code):
    return NAMES.get(code, code)


def find_communities(G):
    """Louvain communities (greedy modularity as a fallback). Returns {node: id}."""
    try:
        comms = nx.community.louvain_communities(G, weight="weight", seed=42)
    except AttributeError:
        comms = nx.community.greedy_modularity_communities(G, weight="weight")
    comms = sorted(comms, key=len, reverse=True)
    return {n: i + 1 for i, c in enumerate(comms) for n in c}


def network_metrics(G):
    """Degree, weighted degree, betweenness (distance = 1/weight) for every node."""
    for u, v, d in G.edges(data=True):
        d["distance"] = 1.0 / d["weight"]
    deg = dict(G.degree())
    strength = dict(G.degree(weight="weight"))
    btw = nx.betweenness_centrality(G, weight="distance")
    return deg, strength, btw


def plot_network(G, comm, size, label, hover, symbol, title, fname, scale=2.2):
    """Draw a network with Plotly: nodes sized by `size`, coloured by community."""
    for u, v, d in G.edges(data=True):
        d["lw"] = float(np.log1p(d["weight"]))
    n = max(G.number_of_nodes(), 2)
    pos = nx.spring_layout(G, k=1.4 / np.sqrt(n), seed=42, weight="lw", iterations=300)

    weights = np.array([d["weight"] for _, _, d in G.edges(data=True)])
    q1, q2 = (np.quantile(weights, 0.5), np.quantile(weights, 0.85)) if len(weights) else (1, 2)
    buckets = {0.6: ([], []), 1.8: ([], []), 3.5: ([], [])}
    for u, v, d in G.edges(data=True):
        w = 0.6 if d["weight"] <= q1 else (1.8 if d["weight"] <= q2 else 3.5)
        xs, ys = buckets[w]
        xs += [pos[u][0], pos[v][0], None]
        ys += [pos[u][1], pos[v][1], None]

    fig = go.Figure()
    for width, (xs, ys) in buckets.items():
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="none",
                                 line=dict(width=width, color="rgba(136,135,128,0.35)"),
                                 showlegend=False))

    for cid in sorted(set(comm[n] for n in G.nodes())):
        nodes = [n for n in G.nodes() if comm[n] == cid]
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes],
            mode="markers+text", name=f"Cluster {cid}",
            text=[label(n) for n in nodes], textposition="top center",
            textfont=dict(size=10),
            hovertext=[hover(n) for n in nodes], hoverinfo="text",
            marker=dict(size=[10 + scale * np.sqrt(size[n]) for n in nodes],
                        color=PALETTE[(cid - 1) % len(PALETTE)],
                        symbol=[symbol(n) for n in nodes],
                        line=dict(width=1, color="white"), opacity=0.9),
        ))
    fig.update_layout(title=title, title_x=0.02, template="plotly_white",
                      width=1000, height=750, margin=dict(l=10, r=10, t=60, b=10),
                      xaxis=dict(visible=False), yaxis=dict(visible=False),
                      legend_title="Cluster")
    fig.write_html(f"{FIG}/{fname}.html", include_plotlyjs="cdn")


# =============================================================== load
works = pd.read_parquet(f"{CLEAN}/works.parquet")
auth = pd.read_parquet(f"{CLEAN}/authorships.parquet")
kws = pd.read_parquet(f"{CLEAN}/keywords.parquet")
n_papers = len(works)

# ====================================================== 1. COUNTRY NETWORK
pairs = (auth.dropna(subset=["country_code"])
         .drop_duplicates(["work_id", "country_code"]))
papers_per_country = pairs.groupby("country_code")["work_id"].nunique().to_dict()

edge_counts = Counter()
for _, codes in pairs.groupby("work_id")["country_code"]:
    for a, b in combinations(sorted(set(codes)), 2):
        edge_counts[(a, b)] += 1

GC = nx.Graph()
for code, p in papers_per_country.items():
    GC.add_node(code, papers=p)
for (a, b), w in edge_counts.items():
    GC.add_edge(a, b, weight=w)

comm_c = find_communities(GC)
deg_c, str_c, btw_c = network_metrics(GC)

country_tbl = pd.DataFrame({
    "country_code": list(GC.nodes()),
    "country": [cname(c) for c in GC.nodes()],
    "region": ["African" if c in AFRICA else "Non-African" for c in GC.nodes()],
    "papers": [papers_per_country[c] for c in GC.nodes()],
    "n_partner_countries": [deg_c[c] for c in GC.nodes()],
    "collaboration_strength": [str_c[c] for c in GC.nodes()],
    "betweenness": [round(btw_c[c], 4) for c in GC.nodes()],
    "cluster": [comm_c[c] for c in GC.nodes()],
}).sort_values("collaboration_strength", ascending=False)
country_tbl.to_csv(f"{TAB}/country_network_metrics.csv", index=False, encoding="utf-8-sig")

pair_tbl = pd.DataFrame(
    [{"country_a": cname(a), "country_b": cname(b), "joint_papers": w,
      "type": ("African-African" if a in AFRICA and b in AFRICA
               else "African-Non-African" if (a in AFRICA) != (b in AFRICA)
               else "Non-African-Non-African")}
     for (a, b), w in edge_counts.items()]
).sort_values("joint_papers", ascending=False)
pair_tbl.to_csv(f"{TAB}/country_collaboration_pairs.csv", index=False, encoding="utf-8-sig")

keep = [(u, v) for u, v, d in GC.edges(data=True)
        if d["weight"] >= MIN_EDGE_C
        and papers_per_country[u] >= MIN_PAPERS_C and papers_per_country[v] >= MIN_PAPERS_C]
GV = GC.edge_subgraph(keep).copy()
plot_network(
    GV, comm_c,
    size={c: papers_per_country[c] for c in GV.nodes()},
    label=cname,
    hover=lambda c: (f"{cname(c)}<br>Papers: {papers_per_country[c]}<br>"
                     f"Partner countries: {deg_c[c]}<br>"
                     f"{'African' if c in AFRICA else 'Non-African'}"),
    symbol=lambda c: "circle" if c in AFRICA else "diamond",
    title=("Country collaboration network (circles = African, diamonds = non-African; "
           "size = papers; colour = cluster)"),
    fname="09_country_network",
)

# Collaboration type shares (paper level)
has_afr = works["n_african_countries"] >= 1
pct_intra_african = 100 * (works["n_african_countries"] >= 2).mean()
pct_with_outside = 100 * (has_afr & (works["n_countries"] > works["n_african_countries"])).mean()
pct_single = 100 * (works["n_countries"] <= 1).mean()

# ====================================================== 2. KEYWORD NETWORK
k = kws.dropna(subset=["keyword"]).copy()
k["keyword"] = k["keyword"].str.strip().str.lower()
k = k[(k["keyword"] != "") & (~k["keyword"].isin(STOP_KW))]
k = k.drop_duplicates(["work_id", "keyword"])
freq = k.groupby("keyword")["work_id"].nunique().sort_values(ascending=False)
freq = freq[freq >= MIN_KW_FREQ].head(TOP_KW)
kept = set(freq.index)

kw_edges = Counter()
for _, words in k[k["keyword"].isin(kept)].groupby("work_id")["keyword"]:
    for a, b in combinations(sorted(set(words)), 2):
        kw_edges[(a, b)] += 1

GK = nx.Graph()
for w, f in freq.items():
    GK.add_node(w, papers=int(f))
for (a, b), w in kw_edges.items():
    GK.add_edge(a, b, weight=w)

comm_k = find_communities(GK)
deg_k, str_k, btw_k = network_metrics(GK)
kw_tbl = pd.DataFrame({
    "keyword": list(GK.nodes()),
    "papers": [int(freq[w]) for w in GK.nodes()],
    "n_linked_keywords": [deg_k[w] for w in GK.nodes()],
    "cooccurrence_strength": [str_k[w] for w in GK.nodes()],
    "betweenness": [round(btw_k[w], 4) for w in GK.nodes()],
    "cluster": [comm_k[w] for w in GK.nodes()],
}).sort_values(["cluster", "papers"], ascending=[True, False])
kw_tbl.to_csv(f"{TAB}/keyword_network_metrics.csv", index=False, encoding="utf-8-sig")

keep_k = [(u, v) for u, v, d in GK.edges(data=True) if d["weight"] >= MIN_EDGE_KW]
GKV = GK.edge_subgraph(keep_k).copy()
plot_network(
    GKV, comm_k,
    size={w: int(freq[w]) for w in GKV.nodes()},
    label=lambda w: w,
    hover=lambda w: f"{w}<br>Papers: {int(freq[w])}<br>Linked keywords: {deg_k[w]}",
    symbol=lambda w: "circle",
    title="Keyword co-occurrence network (size = papers; colour = cluster)",
    fname="10_keyword_network",
    scale=1.6,
)

clusters = {}
for cid in sorted(set(comm_k.values())):
    members = kw_tbl[kw_tbl["cluster"] == cid].sort_values("papers", ascending=False)
    clusters[f"cluster_{cid}"] = members["keyword"].head(8).tolist()

# ====================================================== key findings
top_strength = country_tbl.head(5)[["country", "collaboration_strength"]]
top_btw = country_tbl.sort_values("betweenness", ascending=False).head(5)[["country", "betweenness"]]
top_afr_pairs = pair_tbl[pair_tbl["type"] == "African-African"].head(5)
top_out_pairs = pair_tbl[pair_tbl["type"] == "African-Non-African"].head(5)

findings = {
    "country_network_nodes": GC.number_of_nodes(),
    "country_network_edges": GC.number_of_edges(),
    "country_network_density": round(nx.density(GC), 3),
    "country_clusters": len(set(comm_c.values())),
    "top_countries_by_collaboration_strength": dict(zip(top_strength["country"], top_strength["collaboration_strength"])),
    "top_countries_by_betweenness": dict(zip(top_btw["country"], top_btw["betweenness"])),
    "pct_papers_single_country": round(pct_single, 1),
    "pct_papers_with_2plus_african_countries": round(pct_intra_african, 1),
    "pct_papers_african_with_non_african_partner": round(pct_with_outside, 1),
    "top_african_african_pairs": {f"{r.country_a} - {r.country_b}": int(r.joint_papers) for r in top_afr_pairs.itertuples()},
    "top_african_non_african_pairs": {f"{r.country_a} - {r.country_b}": int(r.joint_papers) for r in top_out_pairs.itertuples()},
    "keyword_network_nodes": GK.number_of_nodes(),
    "keyword_network_edges": GK.number_of_edges(),
    "keyword_clusters": clusters,
    "excluded_generic_keywords": sorted(STOP_KW),
    "date_run": datetime.date.today().isoformat(),
}
with open("outputs/network_findings.json", "w", encoding="utf-8") as f:
    json.dump(findings, f, indent=2, ensure_ascii=False)

print("\n=== Network findings ===")
for key, val in findings.items():
    if key == "excluded_generic_keywords":
        continue
    print(f"{key}: {val}")
print(f"\nCharts saved to {FIG}/ (09_country_network.html, 10_keyword_network.html)")
print(f"Tables saved to {TAB}/")
