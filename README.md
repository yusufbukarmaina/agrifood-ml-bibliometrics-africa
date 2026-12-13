# Mapping Machine Learning Research for Crop Yield and Plant Disease in Africa

A bibliometric analysis of 1,346 papers (2015 to 2026) built on open data from OpenAlex.

**Live dashboard:** https://yusufbukarmaina.github.io/agrifood-ml-bibliometrics-africa/

**Technical report (PDF):** https://yusufbukarmaina.github.io/agrifood-ml-bibliometrics-africa/Yusuf_Bukar_Maina_Technical_Report_2026.pdf

## Overview

This project examines where machine learning research on crop yield prediction and plant disease detection comes from in Africa, who it is co-authored with, and how widely it is cited. It covers papers with at least one author affiliated with an institution in an African country. Data were extracted from OpenAlex on 12 December 2026.

**Research question:** Which countries, institutions and topics drive machine learning research for crop yield prediction and plant disease detection in Africa, and how connected is this research to global networks?

## Key findings

- **Growth:** output rose from 106 papers in 2022 to 354 in 2025 (3.3 times). 2026 is incomplete.
- **Geography:** Nigeria (315 papers), Egypt (252) and Morocco (161) lead on output. 41 of the 54 African countries appear.
- **Collaboration:** 52.9% of papers involve a single country, 43.4% pair African authors with partners outside Africa, and 3.7% involve several African countries only. Overall, 47.1% have authors from two or more countries.
- **Network:** India, Egypt and Saudi Arabia are the best-connected countries. Nigeria has the most papers but ranks fifth. The strongest link is Egypt and Saudi Arabia (75 joint papers); the strongest link between two African countries is Nigeria and South Africa (17).
- **Topics (TF-IDF + NMF, 10 topics):** hybrid and lightweight deep learning frameworks gained 15.5 percentage points of share after 2022 and AI and food-systems adoption gained 8.9. CNN image classification lost 8.4 and general plant disease detection lost 7.4.
- **Impact (field-weighted citation impact, FWCI):** the median is 1.52. Papers with African and non-African authors have a median FWCI of 2.78, against 0.61 for single-country papers. This is an association, and its drivers were not tested.
- **SDGs, funders, access:** 93.1% of papers are tagged SDG 2 (Zero Hunger) by OpenAlex's classifier, 32.8% list a funder, and 86.6% are open access.

Full results, tables and limitations are in the technical report.

## Data

| Item | Detail |
|---|---|
| Source | OpenAlex (open scholarly index, CC0), accessed through the REST API |
| Query (title and abstract) | ("machine learning" OR "deep learning" OR "neural network") AND ("crop yield" OR "yield prediction" OR "plant disease" OR "crop disease" OR "precision agriculture") |
| Filter | At least one author affiliated with an institution in one of the 54 African countries |
| Dates and types | 2015-01-01 to 2026-12-31; articles, reviews and preprints |
| Records returned | 1,354 |
| After cleaning | 1,346 papers (8 duplicate titles removed) |

## Pipeline

Run the scripts in this order from the project root.

| Step | Script | What it does |
|---|---|---|
| 1 | `src/collect_data.py` | Downloads records from the OpenAlex API and writes a pull log |
| 2 | `src/pipeline.py` | Cleans and reshapes the data into tidy tables and writes a quality report |
| 3 | `src/descriptive.py` | Descriptive bibliometrics: years, countries, institutions, journals, citations |
| 4 | `src/network.py` | Country collaboration network and keyword co-occurrence network (networkx) |
| 5 | `src/topics.py` | Topic modelling with TF-IDF and NMF (scikit-learn) |
| 6 | `src/impact.py` | Field-weighted impact, SDG tags and funders from OpenAlex |
| 7 | `src/build_dashboard.py` | Builds the interactive dashboard in `docs/` |

## Repository structure

```
src/         pipeline scripts (see table above)
notebooks/   data checks
outputs/     tables, interactive charts and findings files
docs/        dashboard (index.html), technical report and copied charts
data/        raw and cleaned data (created locally, not uploaded)
```

## How to reproduce

1. Clone the repository and open the project folder.
2. Create and activate a virtual environment, then install the requirements:

```
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS and Linux
pip install -r requirements.txt
```

3. Get a free API key from openalex.org/settings/api and save it in a file named `.env` in the project root:

```
OPENALEX_API_KEY=your_key_here
```

4. Run the scripts in order:

```
python src/collect_data.py
python src/pipeline.py
python src/descriptive.py
python src/network.py
python src/topics.py
python src/impact.py
python src/build_dashboard.py
```

OpenAlex is updated continuously, so a new extraction will return somewhat different numbers from those reported here. The raw and cleaned data files are not uploaded, but the scripts regenerate them. The `.env` file is excluded from the repository and must never be committed.

## Limitations

- OpenAlex coverage varies by region and language, and it was not compared with Scopus or Web of Science.
- A keyword query misses some relevant papers and includes some that are off topic. No sample was checked manually for relevance.
- Every paper has at least one African author by design, so country-level results describe collaborative papers only.
- Early years contain very few papers, 2026 is incomplete, and citation counts change over time.
- Topics, SDG tags and FWCI baselines are machine-generated. Collaboration and impact are associated, not shown to be causally linked.

## Tools not used

SciVal, Scopus, Web of Science, Dimensions, Overton and Altmetric were not used because access was not available. OpenAlex data serve as an open proxy for citation impact, SDG alignment and funding. Links between papers and policy documents were not measured.

## Author

Yusuf Bukar Maina, Yobe State University, Damaturu, Nigeria
MSc Data Science and Analytics, American University of Nigeria
ORCiD: https://orcid.org/0009-0003-7018-7640

## Licence

MIT
