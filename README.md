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

## Status

Day 1: environment set up. Work in progress.
Day 2: data collected (YOUR_NUMBER records). Next: cleaning pipeline. 

Day 2: data collected (YOUR\_NUMBER records). Next: cleaning pipeline.

## Author

Yusuf Bukar Maina | MSc Data Science and Analytics | ORCiD: 0009-0003-7018-7640

