"""Day 8: build an interactive dashboard as one self-contained HTML page.

Reads the cleaned tables and the findings files produced on Days 3-7, embeds the
paper-level data in the page, and writes docs/index.html (served by GitHub Pages).

Input : data/clean/works.parquet, authorships.parquet
        data/clean/works_topics.parquet      (optional, Day 6)
        data/raw/enrichment.jsonl            (optional, Day 7)
        outputs/*_findings.json              (optional)
        outputs/figures/*.html               (selected charts are copied)
Output: docs/index.html, docs/figures/*.html

Run from the project root:  python src/build_dashboard.py
"""
import datetime
import html
import json
import os
import shutil
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CLEAN = "data/clean"
ENR = "data/raw/enrichment.jsonl"
OUT_DIR = "docs"
REPO = "https://github.com/yusufbukarmaina/agrifood-ml-bibliometrics-africa"
PARTIAL_YEAR = datetime.date.today().year
COLLAB = ["Single country", "Several African countries only", "African + non-African partners"]
FIGURES = [
    ("09_country_network", "Country collaboration network"),
    ("10_keyword_network", "Keyword co-occurrence network"),
    ("12_topics_over_time", "Topic shares over time"),
    ("13_topic_growth", "Which topics are gaining or losing share"),
    ("15_country_output_vs_impact", "Output vs field-normalised impact by country"),
    ("17_sdg_alignment", "Sustainable Development Goal tags"),
]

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


def load_json(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def clean_num(x):
    return None if x is None or pd.isna(x) else float(x)


# ================================================================ load data
works = pd.read_parquet(f"{CLEAN}/works.parquet")
auth = pd.read_parquet(f"{CLEAN}/authorships.parquet")

# Day 7 enrichment (field-weighted citation impact)
enr_rows = []
if os.path.exists(ENR):
    with open(ENR, encoding="utf-8") as f:
        for line in f:
            w = json.loads(line)
            cnp = w.get("citation_normalized_percentile") or {}
            enr_rows.append({"work_id": str(w.get("id", "")).rsplit("/", 1)[-1],
                             "fwci": w.get("fwci"),
                             "top10": cnp.get("is_in_top_10_percent")})
    print(f"Loaded impact data for {len(enr_rows)} papers")
else:
    print("No data/raw/enrichment.jsonl found: dashboard will have no FWCI (run Day 7 first).")
enr = pd.DataFrame(enr_rows, columns=["work_id", "fwci", "top10"])
df = works.merge(enr, on="work_id", how="left")

# Day 6 topics
topic_labels = []
if os.path.exists(f"{CLEAN}/works_topics.parquet"):
    tt = pd.read_parquet(f"{CLEAN}/works_topics.parquet")[["work_id", "topic_label"]]
    df = df.merge(tt, on="work_id", how="left")
    topic_labels = df["topic_label"].dropna().value_counts().index.tolist()
else:
    df["topic_label"] = None
topic_idx = {t: i for i, t in enumerate(topic_labels)}

# countries per paper
pairs = (auth.dropna(subset=["country_code"])
         .drop_duplicates(["work_id", "country_code"]))
codes = sorted(pairs["country_code"].unique(), key=lambda c: NAMES.get(c, c))
code_idx = {c: i for i, c in enumerate(codes)}
afr_flag = pairs.groupby("country_code")["is_african"].first().to_dict()
countries_by_work = pairs.groupby("work_id")["country_code"].apply(list).to_dict()


def collab_index(r):
    if r["n_countries"] <= 1:
        return 0
    if r["n_countries"] == r["n_african_countries"]:
        return 1
    return 2


papers = []
for r in df.itertuples(index=False):
    rd = r._asdict()
    top10 = rd.get("top10")
    papers.append({
        "t": rd["title"],
        "y": int(rd["publication_year"]),
        "c": int(rd["cited_by_count"]) if pd.notna(rd["cited_by_count"]) else 0,
        "f": clean_num(rd.get("fwci")),
        "x": None if top10 is None or pd.isna(top10) else int(bool(top10)),
        "k": collab_index(rd),
        "p": topic_idx.get(rd.get("topic_label"), -1),
        "o": 1 if (rd.get("is_oa") is not None and not pd.isna(rd.get("is_oa")) and bool(rd.get("is_oa"))) else 0,
        "r": [code_idx[c] for c in countries_by_work.get(rd["work_id"], []) if c in code_idx],
        "d": rd["doi"] if isinstance(rd["doi"], str) else "",
        "j": rd["journal"] if isinstance(rd["journal"], str) else "",
    })

data = {
    "papers": papers,
    "countries": [NAMES.get(c, c) for c in codes],
    "afr": [bool(afr_flag.get(c, False)) for c in codes],
    "topics": topic_labels,
    "collab": COLLAB,
    "meta": {"partial_year": PARTIAL_YEAR},
}

# ================================================================ findings text
kf = load_json("outputs/key_findings.json")
nf = load_json("outputs/network_findings.json")
imf = load_json("outputs/impact_findings.json")
tf = load_json("outputs/topic_findings.json")


def top_items(d, n=3):
    return ", ".join(f"{k} ({v})" for k, v in list(d.items())[:n]) if d else "n/a"


bullets = []
if kf:
    bullets.append(f"Output grew from {kf.get('papers_2022')} papers in 2022 to "
                   f"{kf.get('papers_2025')} in 2025 ({kf.get('growth_2022_to_2025_x')}x).")
    bullets.append("Research is concentrated in a few countries: "
                   f"{top_items(kf.get('top_5_countries', {}), 5)}; "
                   f"{kf.get('african_countries_represented')} of 54 African countries appear.")
if nf:
    bullets.append(f"{nf.get('pct_papers_single_country')}% of papers are single-country; "
                   f"{nf.get('pct_papers_african_with_non_african_partner')}% pair African authors with "
                   f"non-African partners and only {nf.get('pct_papers_with_2plus_african_countries')}% "
                   "involve two or more African countries.")
if imf:
    ct = imf.get("impact_by_collaboration_type", {})
    s, a = ct.get("Single country", {}), ct.get("African + non-African partners", {})
    if s and a:
        bullets.append(f"Field-normalised impact is higher for papers with non-African partners "
                       f"(median FWCI {a.get('median_fwci')}, {a.get('pct_top10')}% in the global top 10%) "
                       f"than for single-country papers ({s.get('median_fwci')}, {s.get('pct_top10')}%). "
                       "This is an association, not proof of cause.")
    bullets.append(f"{imf.get('pct_papers_tagged_sdg2_zero_hunger')}% of papers are tagged SDG 2 (Zero Hunger) "
                   f"by OpenAlex's classifier; {imf.get('pct_papers_with_funder')}% list a funder.")
if tf:
    grow = tf.get("fastest_growing_topics", {})
    if grow:
        bullets.append("Topics gaining share after "
                       f"{tf.get('split_year')}: " + "; ".join(list(grow.keys())[:2]) + ".")
findings_html = "\n".join(f"<li>{html.escape(b)}</li>" for b in bullets) or "<li>Run Days 4 to 7 to fill this section.</li>"

# ================================================================ figures
os.makedirs(f"{OUT_DIR}/figures", exist_ok=True)
links = []
for name, label in FIGURES:
    src = f"outputs/figures/{name}.html"
    if os.path.exists(src):
        shutil.copy(src, f"{OUT_DIR}/figures/{name}.html")
        links.append(f'<li><a href="figures/{name}.html">{html.escape(label)}</a></li>')
links_html = "\n".join(links) or "<li>No extra charts found.</li>"

years = [p["y"] for p in papers]
page = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Machine learning for crop yield and plant disease in Africa: research landscape</title>
<meta name="description" content="Interactive bibliometric dashboard of machine learning research for crop yield and plant disease with African-affiliated authors, built from OpenAlex data.">
<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.35.2/plotly.min.js"></script>
<style>
:root{--bg:#ffffff;--card:#f6f6f3;--text:#1f1f1c;--muted:#5f5e5a;--line:#dddcd5;--green:#1D9E75;--grey:#888780;--coral:#D85A30;--link:#0F6E56}
@media (prefers-color-scheme: dark){:root{--bg:#171716;--card:#232321;--text:#ecebe6;--muted:#a8a79f;--line:#3a3a37;--link:#5DCAA5}}
*{box-sizing:border-box}
[hidden]{display:none !important}
html,body{margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif;line-height:1.5;padding:0 16px 40px}
.wrap{max-width:1180px;margin:0 auto}
header{padding:28px 0 8px}
h1{font-size:26px;line-height:1.25;margin:0 0 6px;font-weight:600}
h2{font-size:16px;margin:0 0 10px;font-weight:600}
.sub{color:var(--muted);margin:0;max-width:820px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:20px 0}
.kpi{background:var(--card);border-radius:10px;padding:14px 16px}
.kpi .v{font-size:26px;font-weight:600}
.kpi .l{font-size:13px;color:var(--muted)}
.filters{display:flex;flex-wrap:wrap;gap:12px;align-items:flex-end;background:var(--card);border-radius:10px;padding:14px 16px;margin-bottom:16px}
.filters label{display:flex;flex-direction:column;font-size:12px;color:var(--muted);gap:4px}
select,button{font:inherit;font-size:14px;padding:6px 8px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--text);max-width:260px}
button{cursor:pointer}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:16px;margin-bottom:16px}
.card{background:var(--card);border-radius:10px;padding:16px;margin-bottom:16px}
.grid .card{margin-bottom:0}
.chart{width:100%;height:340px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-weight:600;color:var(--muted);font-size:12px}
a{color:var(--link)}
ul{margin:0;padding-left:20px}
li{margin-bottom:6px}
.note{font-size:13px;color:var(--muted)}
.empty{padding:40px 0;text-align:center;color:var(--muted)}
footer{font-size:13px;color:var(--muted);margin-top:24px}
</style>
</head>
<body>
<div class="wrap">
<header>
<h1>Machine learning for crop yield and plant disease in Africa</h1>
<p class="sub">Research landscape built from OpenAlex: __N__ papers with at least one African-affiliated author, __YEARS__. Use the filters to explore; every chart and figure updates.</p>
</header>

<section class="kpis" aria-label="Key figures">
<div class="kpi"><div class="v" id="k_n">-</div><div class="l">Papers</div></div>
<div class="kpi"><div class="v" id="k_c">-</div><div class="l">Countries involved</div></div>
<div class="kpi"><div class="v" id="k_i">-</div><div class="l">International co-authorship</div></div>
<div class="kpi"><div class="v" id="k_f">-</div><div class="l">Median FWCI</div></div>
<div class="kpi"><div class="v" id="k_o">-</div><div class="l">Open access</div></div>
</section>

<section class="filters" aria-label="Filters">
<label>From year<select id="yfrom"></select></label>
<label>To year<select id="yto"></select></label>
<label>Topic<select id="topic"></select></label>
<label>Collaboration type<select id="collab"></select></label>
<label>Country involved<select id="country"></select></label>
<button id="reset" type="button">Reset filters</button>
</section>

<div id="empty" class="card empty" hidden>No papers match these filters.</div>

<section class="grid" id="charts">
<div class="card"><h2>Papers per year</h2><div class="chart" id="ch_year"></div><div class="note" id="n_year"></div></div>
<div class="card"><h2>Top countries (papers with authors from the country)</h2><div class="chart" id="ch_country"></div><div class="note">Green = African, grey = non-African. A paper counts once for each country it involves.</div></div>
<div class="card"><h2>Research topics</h2><div class="chart" id="ch_topic"></div><div class="note">Topics from NMF topic modelling of titles and abstracts; papers without abstracts are not assigned.</div></div>
<div class="card"><h2>Impact by collaboration type</h2><div class="chart" id="ch_collab"></div><div class="note">Share of papers in the global top 10% most cited, normalised for field, year and type. Dashed line: 10% world average.</div></div>
</section>

<section class="card">
<h2>Most influential papers in the current selection (by FWCI)</h2>
<div class="scroll"><table id="tbl"><thead><tr><th>Title</th><th>Year</th><th>FWCI</th><th>Citations</th><th>Journal</th></tr></thead><tbody></tbody></table></div>
<p class="note">FWCI = field-weighted citation impact; 1.0 is the world average for similar papers.</p>
</section>

<section class="card">
<h2>Key findings</h2>
<ul>
__FINDINGS__
</ul>
</section>

<section class="card">
<h2>More analysis</h2>
<ul>
__LINKS__
</ul>
</section>

<section class="card">
<h2>About, method and limitations</h2>
<p><strong>Data.</strong> OpenAlex works (articles, reviews, preprints) from 2015 to __PARTIAL__ matching machine learning, deep learning or neural network terms together with crop yield, plant disease or precision agriculture terms, with at least one author affiliated with an institution in an African country. Extracted __DATE__.</p>
<p><strong>Method.</strong> Reproducible Python pipeline (collection, cleaning, descriptive bibliometrics, network analysis with networkx, TF-IDF and NMF topic modelling with scikit-learn, field-weighted impact from OpenAlex). Code and tables: <a href="__REPO__">GitHub repository</a>.</p>
<p><strong>Limitations.</strong> OpenAlex coverage varies by region and language; keyword searches can miss or include papers; early years (2015 to 2018) have very few papers and __PARTIAL__ is a partial year; the data contain only papers with an African co-author, so country-level impact describes collaborative papers; collaboration and impact are associated, not shown to be causally linked; SDG tags and topics are machine-generated. Overton and Altmetric were not used because they need institutional access; OpenAlex impact, SDG and funder data serve as an open proxy.</p>
</section>

<footer>Yusuf Bukar Maina &middot; MSc Data Science and Analytics &middot; <a href="https://orcid.org/0009-0003-7018-7640">ORCiD 0009-0003-7018-7640</a> &middot; <a href="__REPO__">Source code</a></footer>
</div>

<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const CFG = {displayModeBar:false, responsive:true};
const SHORT = ["Single country", "African countries only", "African + non-African"];

function css(v){return getComputedStyle(document.documentElement).getPropertyValue(v).trim();}
function median(a){
  if(!a.length) return null;
  const s=[...a].sort((x,y)=>x-y), m=Math.floor(s.length/2);
  return s.length%2 ? s[m] : (s[m-1]+s[m])/2;
}
function esc(s){
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}
function pct(n,d){return d ? Math.round(1000*n/d)/10 : null;}

const years = [...new Set(D.papers.map(p=>p.y))].sort((a,b)=>a-b);
const countryCount = {};
D.papers.forEach(p=>p.r.forEach(i=>{countryCount[i]=(countryCount[i]||0)+1;}));

function opt(sel, value, text){
  const o=document.createElement("option"); o.value=value; o.textContent=text; sel.appendChild(o);
}
function initFilters(){
  years.forEach(y=>{opt($("yfrom"),y,y); opt($("yto"),y,y);});
  $("yfrom").value=years[0]; $("yto").value=years[years.length-1];
  opt($("topic"),"all","All topics");
  D.topics.forEach((t,i)=>opt($("topic"),i,t));
  opt($("collab"),"all","All types");
  D.collab.forEach((t,i)=>opt($("collab"),i,t));
  opt($("country"),"all","All countries");
  Object.keys(countryCount).map(Number).filter(i=>countryCount[i]>=5)
    .sort((a,b)=>D.countries[a].localeCompare(D.countries[b]))
    .forEach(i=>opt($("country"),i,D.countries[i]+" ("+countryCount[i]+")"));
  ["yfrom","yto","topic","collab","country"].forEach(id=>$(id).addEventListener("change",update));
  $("reset").addEventListener("click",()=>{
    $("yfrom").value=years[0]; $("yto").value=years[years.length-1];
    ["topic","collab","country"].forEach(id=>{$(id).value="all";});
    update();
  });
}

function selected(){
  const yf=+$("yfrom").value, yt=+$("yto").value;
  const tp=$("topic").value, k=$("collab").value, c=$("country").value;
  return D.papers.filter(p =>
    p.y>=Math.min(yf,yt) && p.y<=Math.max(yf,yt) &&
    (tp==="all" || p.p===+tp) &&
    (k==="all" || p.k===+k) &&
    (c==="all" || p.r.includes(+c)));
}

function base(extra){
  const grid=css("--line"), txt=css("--text");
  return Object.assign({
    paper_bgcolor:"rgba(0,0,0,0)", plot_bgcolor:"rgba(0,0,0,0)",
    font:{color:txt,size:12}, margin:{l:10,r:12,t:8,b:36},
    xaxis:{gridcolor:grid,zeroline:false,automargin:true},
    yaxis:{gridcolor:grid,zeroline:false,automargin:true}
  }, extra||{});
}

function kpis(r){
  const n=r.length;
  const cset=new Set(); r.forEach(p=>p.r.forEach(i=>cset.add(i)));
  const intl=r.filter(p=>p.k!==0).length;
  const f=r.filter(p=>p.f!==null).map(p=>p.f);
  const oa=r.filter(p=>p.o===1).length;
  $("k_n").textContent=n.toLocaleString();
  $("k_c").textContent=cset.size;
  $("k_i").textContent=n? pct(intl,n)+"%" : "-";
  $("k_f").textContent=f.length? median(f).toFixed(2) : "-";
  $("k_o").textContent=n? pct(oa,n)+"%" : "-";
}

function yearChart(r){
  const cnt={}; r.forEach(p=>{cnt[p.y]=(cnt[p.y]||0)+1;});
  const ys=Object.keys(cnt).map(Number).sort((a,b)=>a-b);
  const labels=ys.map(y=>y===D.meta.partial_year? y+"*" : String(y));
  Plotly.react("ch_year",[{x:labels,y:ys.map(y=>cnt[y]),type:"bar",
    marker:{color:css("--green")},hovertemplate:"%{x}: %{y} papers<extra></extra>"}],
    base({yaxis:{gridcolor:css("--line"),zeroline:false,title:"Papers",automargin:true},xaxis:{type:"category",automargin:true}}),CFG);
  $("n_year").textContent="* "+D.meta.partial_year+" is a partial year.";
}

function countryChart(r){
  const cnt={}; r.forEach(p=>p.r.forEach(i=>{cnt[i]=(cnt[i]||0)+1;}));
  const top=Object.entries(cnt).sort((a,b)=>b[1]-a[1]).slice(0,15).reverse();
  Plotly.react("ch_country",[{type:"bar",orientation:"h",
    x:top.map(e=>e[1]), y:top.map(e=>D.countries[+e[0]]),
    marker:{color:top.map(e=>D.afr[+e[0]]? css("--green") : css("--grey"))},
    hovertemplate:"%{y}: %{x} papers<extra></extra>"}],
    base({margin:{l:10,r:12,t:8,b:36},xaxis:{gridcolor:css("--line"),zeroline:false,title:"Papers",automargin:true},
          yaxis:{automargin:true}}),CFG);
}

function topicChart(r){
  const cnt={}; r.forEach(p=>{ if(p.p>=0) cnt[p.p]=(cnt[p.p]||0)+1; });
  const top=Object.entries(cnt).sort((a,b)=>b[1]-a[1]).reverse();
  Plotly.react("ch_topic",[{type:"bar",orientation:"h",
    x:top.map(e=>e[1]), y:top.map(e=>{const t=D.topics[+e[0]]; return t.length>44? t.slice(0,43)+"…" : t;}),
    customdata:top.map(e=>D.topics[+e[0]]),
    marker:{color:css("--green")},
    hovertemplate:"%{customdata}: %{x} papers<extra></extra>"}],
    base({xaxis:{gridcolor:css("--line"),zeroline:false,title:"Papers",automargin:true},yaxis:{automargin:true}}),CFG);
}

function collabChart(r){
  const out=[0,1,2].map(k=>{
    const g=r.filter(p=>p.k===k), x=g.filter(p=>p.x!==null);
    const f=g.filter(p=>p.f!==null).map(p=>p.f);
    return {n:g.length, pct:x.length? pct(x.filter(p=>p.x===1).length,x.length):null,
            med:f.length? median(f):null};
  });
  Plotly.react("ch_collab",[{type:"bar",x:SHORT,y:out.map(o=>o.pct),
    text:out.map(o=>o.pct===null? "" : o.pct+"%"),textposition:"outside",cliponaxis:false,
    marker:{color:css("--green")},
    customdata:out.map(o=>[o.n,o.med===null? "n/a" : o.med.toFixed(2)]),
    hovertemplate:"%{x}<br>Papers: %{customdata[0]}<br>Median FWCI: %{customdata[1]}<br>In top 10%: %{y}%<extra></extra>"}],
    base({yaxis:{gridcolor:css("--line"),zeroline:false,title:"% in global top 10%",rangemode:"tozero",automargin:true},
          xaxis:{automargin:true},margin:{l:10,r:12,t:24,b:36},
          shapes:[{type:"line",xref:"paper",x0:0,x1:1,yref:"y",y0:10,y1:10,
                   line:{color:css("--coral"),dash:"dash",width:1.5}}]}),CFG);
}

function table(r){
  const top=r.filter(p=>p.f!==null).sort((a,b)=>b.f-a.f).slice(0,10);
  const tb=document.querySelector("#tbl tbody");
  tb.innerHTML=top.map(p=>{
    const title=p.d? '<a href="https://doi.org/'+encodeURI(p.d)+'" target="_blank" rel="noopener">'+esc(p.t)+'</a>' : esc(p.t);
    return "<tr><td>"+title+"</td><td>"+p.y+"</td><td>"+p.f.toFixed(1)+"</td><td>"+p.c+"</td><td>"+esc(p.j)+"</td></tr>";
  }).join("") || '<tr><td colspan="5">No papers with an FWCI value in this selection.</td></tr>';
}

function update(){
  const r=selected();
  kpis(r);
  const none=r.length===0;
  $("empty").hidden=!none;
  $("charts").hidden=none;
  if(none){document.querySelector("#tbl tbody").innerHTML=""; return;}
  yearChart(r); countryChart(r); topicChart(r); collabChart(r); table(r);
}

initFilters();
update();
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change",update);
</script>
</body>
</html>
"""

page = (page
        .replace("__FINDINGS__", findings_html)
        .replace("__LINKS__", links_html)
        .replace("__REPO__", REPO)
        .replace("__DATE__", datetime.date.today().strftime("%d %B %Y"))
        .replace("__N__", f"{len(papers):,}")
        .replace("__YEARS__", f"{min(years)} to {max(years)}")
        .replace("__PARTIAL__", str(PARTIAL_YEAR)))
page = page.replace("__DATA__", json.dumps(data, ensure_ascii=True, separators=(",", ":")).replace("</", "<\\/"))

os.makedirs(OUT_DIR, exist_ok=True)
with open(f"{OUT_DIR}/index.html", "w", encoding="utf-8") as f:
    f.write(page)
size_kb = os.path.getsize(f"{OUT_DIR}/index.html") / 1024
print(f"Dashboard written to {OUT_DIR}/index.html ({size_kb:.0f} KB)")
print(f"Papers: {len(papers)}  |  topics: {len(topic_labels)}  |  countries: {len(codes)}  |  extra charts copied: {len(links)}")
