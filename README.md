# Mapping Machine Learning Research for Crop Yield and Plant Disease in Africa

## Research question

Which countries, institutions and topics drive machine learning research for
crop yield prediction and plant disease detection in Africa, and how connected
is this research to global networks?

## Objectives

1. Build a reproducible pipeline to collect and clean bibliometric data from OpenAlex.
2. Describe publication trends, collaboration and citation impact (2015–2026).
3. Map research topics using NLP and topic modelling.
4. Present findings in an interactive dashboard and a short technical report.

## Data source

OpenAlex (open scholarly index, CC0 licence), accessed through the REST API.

- Query (title and abstract): ("machine learning" OR "deep learning" OR "neural network") AND ("crop yield" OR "yield prediction" OR "plant disease" OR "crop disease" OR "precision agriculture")
- Filter: at least one author affiliated with an institution in an African country (54 countries, ISO codes in `src/collect\_data.py`)
- Publication dates: 2015-01-01 to 2026-12-31
- Document types: article, review, preprint
- Date of extraction: YOUR\_DATE
- Number of records: YOUR\_NUMBER
- Reproduce: `python src/collect\_data.py` (requires a free OpenAlex API key in `.env`)

## Known limitations

- OpenAlex coverage varies by region and language, and may under-represent African and non-English publications.
- Keyword queries can miss relevant papers and include irrelevant ones.
- Records are a snapshot taken on the extraction date, and citation counts change over time.

OpenAlex (open scholarly index, CC0 licence), accessed through the REST API.
- Query (title and abstract): ("machine learning" OR "deep learning" OR "neural network") AND ("crop yield" OR "yield prediction" OR "plant disease" OR "crop disease" OR "precision agriculture")
- Filter: at least one author affiliated with an institution in an African country (54 countries, ISO codes in `src/collect_data.py`)
- Publication dates: 2015-01-01 to 2026-12-31
- Document types: article, review, preprint
- Date of extraction: YOUR_DATE
- Number of records: YOUR_NUMBER
- Reproduce: `python src/collect_data.py` (requires a free OpenAlex API key in `.env`)

## Known limitations
- OpenAlex coverage varies by region and language, and may under-represent African and non-English publications.
- Keyword queries can miss relevant papers and include irrelevant ones.
- Records are a snapshot taken on the extraction date, and citation counts change over time.
>>>>>>> af495f80d2a1570a54e3592abdbf13aa20f9c40f

## Methods

Bibliometric analysis, network analysis (networkx), topic modelling (BERTopic).

## Key findings (descriptive analysis)
Based on 1,346 papers (2015-2026, data to 12 December 2026) with at least one
African-affiliated author.

- **Rapid growth:** output rose from 106 papers in 2022 to 354 in 2025 (3.3x).
- **Concentrated leadership:** Nigeria (315 papers), Egypt (252) and Morocco (161)
  lead; 41 of 54 African countries are represented.
- **Asia-Africa links:** India and Saudi Arabia are the top non-African partners.
- **International collaboration:** 47.1% of papers involve authors from two or more countries.
- **Unequal impact:** the top 10% of papers receive 66.9% of citations; 27.3% are uncited.
- **Open access:** 86.6% of papers are open access.
- **Top venue and institution:** Scientific Reports; Université Mohammed VI Polytechnique.

*Notes: country counts overlap because papers with authors from several countries
count once per country. Median citations are higher for internationally co-authored
papers (12 vs 1.5), but this is an association and partly reflects paper age.*

Full tables are in `outputs/tables/` and interactive charts in `outputs/figures/`.

### Network analysis
- **Connectivity differs from volume:** Nigeria leads in output (315 papers) but ranks 5th in
  collaboration strength; India, Egypt and Saudi Arabia are the best-connected countries.
- **Bridges:** Egypt and India have the highest betweenness centrality (0.36, 0.35).
- **Collaboration pattern:** 52.9% of papers are single-country; 43.4% pair African authors
  with non-African partners; only 9.0% involve two or more African countries.
- **Strongest links:** Egypt-Saudi Arabia (75 joint papers), Ethiopia-India (43), China-Egypt (41);
  strongest intra-African link is Nigeria-South Africa (17).
- **Research themes (keyword clusters):** (1) deep learning for plant disease detection,
  (2) machine learning for crop yield prediction, (3) smart agriculture and food-security applications.

### Topic modelling (TF-IDF + NMF, 1,170 papers with abstracts)
- Ten topics identified; largest are crop yield prediction (15.1%), AI/climate/food-systems
  adoption (14.1%) and hybrid and lightweight deep learning frameworks (13.2%).
- The share of papers on hybrid/lightweight frameworks (+15.5 pp) and AI-for-food-systems
  themes (+8.9 pp) rose after 2022, while basic CNN classification (-8.4 pp) and general plant
  disease detection (-7.4 pp) fell.
- Note: shares are percentages of each period's papers; each paper is assigned to its dominant topic.

### Impact, SDGs and funders (open proxy using OpenAlex)
Overton and Altmetric require institutional access; as an open proxy, this project uses
OpenAlex field-weighted citation impact (FWCI), SDG classification and funder data.

- **Field-normalised impact:** median FWCI 1.52 (1,256 papers with FWCI). 35.0% of papers are in the
  global top 10% by OpenAlex's subfield/year/type baseline; baselines may understate citation norms
  in this fast-growing niche.
- **Collaboration and impact:** papers with African and non-African co-authors have median FWCI 2.78
  (50.7% in top 10%) vs 0.61 (21.4%) for single-country papers. This is an association, not proof of causation.
- **SDG alignment:** 93.1% of papers are tagged SDG 2 (Zero Hunger) by OpenAlex's classifier, followed by
  SDG 9 (274 papers), SDG 13 (173) and SDG 15 (113).
- **Funding:** 32.8% of papers list a funder in OpenAlex; coverage is incomplete.
- **Scope note:** country-level FWCI covers only papers with an African co-author.

## Status

Day 1: environment set up. Work in progress.

Day 2: data collected (YOUR\_NUMBER records). Next: cleaning pipeline.

Day 4: descriptive analysis complete. Next: network analysis.

## Author

Yusuf Bukar Maina | MSc Data Science and Analytics | ORCiD: 0009-0003-7018-7640

