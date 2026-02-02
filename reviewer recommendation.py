#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pc_pipeline_end2end_fixed.py

End-to-end pipeline (fixed launcher for CLI and notebooks):
  1) search papers by query (Semantic Scholar)
  2) extract unique authors and fetch author stats (hIndex, paperCount, citationCount, url)
  3) for top-N authors fetch titles of their papers and extract research-interest phrases using KeyBERT
  4) semantic dedupe, scoring by recency/citations, produce 'research_interests' and human-readable sentences
  5) save multiple CSV outputs:
      - authors_info.csv
      - authors_info_enriched_titles_keybert_fixed.csv
      - authors_info_with_sentences.csv

Requirements:
  pip install requests pandas keybert sentence-transformers scikit-learn torch tqdm
Set SEMANTIC_SCHOLAR_API_KEY env var optionally for higher rate limits.

Usage examples:
  python pc_pipeline_end2end_fixed.py --query "speech enhancement"
  # or in notebook: export PC_PIPELINE_QUERY='speech enhancement' and run the script
"""

import os
import time
import random
import re
import json
import argparse
from urllib.parse import quote_plus, urlparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import pandas as pd
from tqdm import tqdm

# KeyBERT + sentence-transformers
from keybert import KeyBERT
from sentence_transformers import SentenceTransformer, util
import torch
import numpy as np
from sklearn.cluster import AgglomerativeClustering

# ---------------- CONFIG ----------------
BASE_API = "https://api.semanticscholar.org/graph/v1"
SEMANTIC_SCHOLAR_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # small, fast and good
KW_EMBED_MODEL = EMBEDDING_MODEL
REQUEST_DELAY = 0.25   # seconds between requests to be polite
THREAD_WORKERS = 6
MAX_PAPERS_SEARCH = 30
MAX_PAPERS_PER_AUTHOR = 20
KEYBERT_TOP_K = 18
KEYPHRASE_NGRAM = (1, 3)
DIVERSITY = 0.6
MAX_TERMS = 8
DEDUP_SIM_THRESHOLD = 0.72
TOP_N_AUTHORS = 60     # default how many top authors to enrich (based on h-index sorting)
GENERIC_STOPWORDS = {
    "method","methods","approach","approaches","study","studies","result","results",
    "model","models","system","systems","analysis","analyses","using","based",
    "performance","dataset","datasets","evaluation","application","applications",
    "problem","problems","data"
}
OUTPUT_DIR = "pc_pipeline_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------- helpers: network with retries ----------------
def request_with_retries(url, params=None, headers=None, max_retries=4, timeout=15):
    headers = headers or {}
    if SEMANTIC_SCHOLAR_API_KEY:
        headers["x-api-key"] = SEMANTIC_SCHOLAR_API_KEY
    for attempt in range(1, max_retries + 1):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=timeout)
        except requests.RequestException:
            wait = min(10, 2 ** attempt + random.random())
            time.sleep(wait)
            continue
        if r.status_code == 200:
            return r
        if r.status_code == 429:
            ra = r.headers.get("Retry-After")
            wait = int(ra) if ra and ra.isdigit() else min(30, 2 ** attempt + random.random())
            time.sleep(wait)
            continue
        if 500 <= r.status_code < 600:
            time.sleep(min(30, 2 ** attempt + random.random()))
            continue
        # other codes -> return response for inspection
        return r
    return None

# ---------------- Semantic Scholar: search papers ----------------
def search_papers(query, limit=MAX_PAPERS_SEARCH):
    url = f"{BASE_API}/paper/search"
    params = {
        "query": query,
        "limit": limit,
        "fields": "title,authors,year,url,abstract"
    }
    r = request_with_retries(url, params=params)
    if not r:
        print("❌ Semantic Scholar: no response for paper search.")
        return []
    if r.status_code != 200:
        print("❌ Semantic Scholar search error:", r.status_code, r.text[:200])
        return []
    data = r.json().get("data", [])
    return data

# ---------------- get author info endpoint ----------------
def get_author_info(author_id):
    url = f"{BASE_API}/author/{author_id}"
    params = {"fields": "name,affiliations,paperCount,citationCount,hIndex,url"}
    r = request_with_retries(url, params=params)
    if not r or r.status_code != 200:
        return None
    try:
        data = r.json()
    except Exception:
        return None
    # coerce numeric
    def to_int_safe(x):
        try:
            return int(x or 0)
        except:
            return 0
    return {
        "authorId": str(author_id),
        "name": data.get("name") or "",
        "affiliations": data.get("affiliations") or "",
        "paperCount": to_int_safe(data.get("paperCount", 0)),
        "citationCount": to_int_safe(data.get("citationCount", 0)),
        "hIndex": to_int_safe(data.get("hIndex", 0)),
        "url": data.get("url") or f"https://www.semanticscholar.org/author/{author_id}"
    }

# ---------------- author papers titles ----------------
def get_author_paper_titles(author_id, limit=MAX_PAPERS_PER_AUTHOR):
    url = f"{BASE_API}/author/{author_id}/papers"
    params = {"limit": min(100, limit), "fields": "title,year,citationCount"}
    r = request_with_retries(url, params=params)
    if not r or r.status_code != 200:
        return []
    try:
        data = r.json().get("data", [])
    except Exception:
        return []
    titles_meta = []
    for item in data:
        titles_meta.append({
            "title": item.get("title","") or "",
            "year": item.get("year"),
            "citationCount": item.get("citationCount", 0)
        })
    return titles_meta

# ---------------- text processing & KeyBERT ----------------
KW_MODEL = None
SE_MODEL = None

def init_models():
    global KW_MODEL, SE_MODEL
    if KW_MODEL is None:
        KW_MODEL = KeyBERT(model=KW_EMBED_MODEL)
    if SE_MODEL is None:
        SE_MODEL = SentenceTransformer(EMBEDDING_MODEL)

def extract_phrases_keybert_from_titles(titles_list, top_k=KEYBERT_TOP_K):
    if not titles_list:
        return []
    text = " . ".join([t for t in titles_list if t])
    if len(text) < 10:
        return []
    try:
        kws = KW_MODEL.extract_keywords(
            text,
            keyphrase_ngram_range=KEYPHRASE_NGRAM,
            stop_words="english",
            use_mmr=True,
            diversity=DIVERSITY,
            top_n=top_k
        )
    except Exception:
        # fallback frequency
        words = re.findall(r"\b[a-zA-Z\-]{3,}\b", text.lower())
        freq = sorted(set(words), key=lambda w: -words.count(w))
        return freq[:min(top_k, len(freq))]
    phrases = []
    for p, score in kws:
        p_clean = p.strip()
        p_low = p_clean.lower()
        tokens = [tok for tok in p_low.split() if tok not in GENERIC_STOPWORDS]
        if not tokens:
            continue
        p_clean = re.sub(r'^[^\w]+|[^\w]+$', '', p_clean)
        if not p_clean:
            continue
        phrases.append(p_clean)
    return phrases

def deduplicate_semantic(phrases, threshold=DEDUP_SIM_THRESHOLD):
    if not phrases:
        return []
    try:
        embs = SE_MODEL.encode(phrases, convert_to_tensor=True, show_progress_bar=False)
    except Exception:
        # fallback textual dedup
        out, seen = [], set()
        for ph in phrases:
            kl = ph.lower()
            if kl not in seen:
                seen.add(kl)
                out.append(ph)
        return out
    kept = []
    kept_embs = []
    for i, ph in enumerate(phrases):
        if not kept:
            kept.append(ph)
            kept_embs.append(embs[i])
            continue
        if len(kept_embs) == 1:
            stacked = kept_embs[0].unsqueeze(0)
        else:
            stacked = torch.stack(kept_embs, dim=0)
        cur = embs[i].unsqueeze(0)
        sims = util.cos_sim(cur, stacked)
        max_sim = float(sims.max().item())
        if max_sim >= threshold:
            continue
        kept.append(ph)
        kept_embs.append(embs[i])
    return kept

def score_and_select(final_candidates, titles_meta, max_terms=MAX_TERMS):
    scores = defaultdict(float)
    for i, ph in enumerate(final_candidates):
        scores[ph] += max(0.5, (len(final_candidates) - i) / max(1, len(final_candidates)))
    for t in titles_meta:
        title = (t.get("title") or "").lower()
        weight = 1.0 + min(5.0, (t.get("citationCount",0) / 50.0))
        if isinstance(t.get("year"), int) and t.get("year") >= 2020:
            weight += 0.6
        for ph in final_candidates:
            if ph.lower() in title:
                scores[ph] += weight
    sorted_phs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    ordered = [p for p, s in sorted_phs]
    deduped = deduplicate_semantic(ordered, threshold=DEDUP_SIM_THRESHOLD)
    return deduped[:max_terms]

# ---------------- build human-readable sentences ----------------
def parse_interests_list_field(value):
    if not value or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, str):
        # try JSON
        try:
            j = json.loads(value)
            if isinstance(j, list):
                return [str(x).strip() for x in j if str(x).strip()]
        except Exception:
            pass
        parts = [p.strip() for p in re.split(r",|;|\|", value) if p.strip()]
        return parts
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    return []

def choose_representatives(phrases, n_clusters=3):
    if not phrases:
        return []
    if len(phrases) <= max(1, n_clusters):
        seen, out = set(), []
        for p in phrases:
            kl = p.lower()
            if kl not in seen:
                seen.add(kl)
                out.append(p)
        return out[:n_clusters]
    embs = SE_MODEL.encode(phrases, convert_to_tensor=True, show_progress_bar=False)
    n_clusters = min(n_clusters, len(phrases))
    cos_sim = util.cos_sim(embs, embs).cpu().numpy()
    dist = 1.0 - cos_sim
    try:
        clustering = AgglomerativeClustering(n_clusters=n_clusters, affinity="precomputed", linkage="average")
        labels = clustering.fit_predict(dist)
    except Exception:
        labels = np.arange(len(phrases)) % n_clusters
    reps = []
    for cid in range(n_clusters):
        idxs = [i for i, lab in enumerate(labels) if lab == cid]
        if not idxs:
            continue
        centroid = embs[idxs].mean(axis=0)
        sims = util.cos_sim(centroid, embs[idxs]).cpu().numpy()[0]
        best_local = idxs[int(np.argmax(sims))]
        reps.append(phrases[best_local])
    first_pos = {p.lower(): phrases.index(p) for p in phrases}
    reps_sorted = sorted(reps, key=lambda x: first_pos.get(x.lower(), 9999))
    out = []
    seen = set()
    for r in reps_sorted:
        kl = r.lower()
        if kl not in seen:
            seen.add(kl)
            out.append(r)
    return out[:n_clusters]

def format_list_natural(items):
    items = [i for i in items if i and i.strip()]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"

def pick_strengths(representatives, max_strengths=2):
    if not representatives:
        return []
    scored = []
    for p in representatives:
        tokens = p.split()
        score = len(tokens) + (len(p) / 50.0)
        scored.append((p, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    strengths = [p for p, s in scored[:max_strengths]]
    return strengths

def make_profile_sentence(name, affiliation, paper_count, citation_count, h_index, interests_list):
    name_part = name or "This researcher"
    aff_clause = f" affiliated with {affiliation}" if affiliation else ""
    stats_parts = []
    try:
        pc = int(paper_count) if paper_count != "" and paper_count is not None else None
    except:
        pc = None
    try:
        cc = int(citation_count) if citation_count != "" and citation_count is not None else None
    except:
        cc = None
    try:
        hi = int(h_index) if h_index != "" and h_index is not None else None
    except:
        hi = None
    if pc is not None:
        stats_parts.append(f"{pc} papers")
    if cc is not None:
        stats_parts.append(f"{cc} citations")
    if hi is not None:
        stats_parts.append(f"H-index {hi}")
    stats_clause = ""
    if stats_parts:
        if len(stats_parts) == 1:
            stats_clause = " They have published " + stats_parts[0] + "."
        else:
            stats_clause = " They have published " + ", ".join(stats_parts[:-1]) + " and " + stats_parts[-1] + "."

    reps = choose_representatives(interests_list, n_clusters=min(3, max(1, len(interests_list))))
    main_interests_text = format_list_natural(reps)
    interests_sentence = f"Their main research interests include {main_interests_text}." if main_interests_text else ""
    strengths = pick_strengths(reps, max_strengths=2)
    strengths_text = format_list_natural(strengths)
    strengths_sentence = f"They are especially known for their expertise in {strengths_text}." if strengths_text else ""
    profile = f"{name_part}{aff_clause}.{stats_clause} {interests_sentence} {strengths_sentence}".strip()
    profile = re.sub(r"\s+", " ", profile)
    return profile, interests_sentence, strengths_sentence

# ---------------- pipeline stages ----------------
def collect_authors_from_papers(papers):
    authors_dict = {}
    for p in papers:
        for a in p.get("authors", []):
            aid = a.get("authorId")
            name = a.get("name")
            key = None
            if aid:
                key = f"id:{aid}"
            elif name:
                key = f"name:{name}"
            if not key:
                continue
            if key in authors_dict:
                continue
            if aid:
                info = get_author_info(aid)
                if not info:
                    info = {
                        "authorId": aid,
                        "name": name or f"author:{aid}",
                        "affiliations": "",
                        "paperCount": 0,
                        "citationCount": 0,
                        "hIndex": 0,
                        "url": f"https://www.semanticscholar.org/author/{aid}"
                    }
            else:
                display_name = name or "Unknown"
                search_link = f"https://www.semanticscholar.org/search?q={quote_plus(display_name)}"
                info = {
                    "authorId": None,
                    "name": display_name,
                    "affiliations": "",
                    "paperCount": 0,
                    "citationCount": 0,
                    "hIndex": 0,
                    "url": search_link
                }
            authors_dict[key] = info
            time.sleep(REQUEST_DELAY)
    return list(authors_dict.values())

def enrich_authors_with_interests(authors_list, top_n=TOP_N_AUTHORS, workers=THREAD_WORKERS):
    init_models()
    df = pd.DataFrame(authors_list)
    for col in ["hIndex","paperCount","citationCount"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    df = df.sort_values(by=["hIndex", "citationCount"], ascending=False).reset_index(drop=True)
    limit = min(len(df), top_n)
    rows = [df.iloc[i].to_dict() for i in range(limit)]
    results = [None] * limit

    def process_row(row):
        aid = row.get("authorId")
        name = row.get("name") or ""
        profile_url = row.get("url") or ""
        if not aid:
            return {"name": name, "authorId": None, "research_interests_list": [], "research_interests": ""}
        titles_meta = get_author_paper_titles(str(aid), limit=MAX_PAPERS_PER_AUTHOR)
        time.sleep(REQUEST_DELAY)
        if not titles_meta:
            return {"name": name, "authorId": aid, "research_interests_list": [], "research_interests": ""}
        titles = [t["title"] for t in titles_meta if t.get("title")]
        cand_phrases = extract_phrases_keybert_from_titles(titles, top_k=KEYBERT_TOP_K)
        if not cand_phrases:
            return {"name": name, "authorId": aid, "research_interests_list": [], "research_interests": ""}
        selected = score_and_select(cand_phrases, titles_meta, max_terms=MAX_TERMS)
        selected_norm = [re.sub(r'\s+', ' ', s).strip() for s in selected]
        if not selected_norm:
            selected_norm = cand_phrases[:min(MAX_TERMS, len(cand_phrases))]
        return {"name": name, "authorId": aid,
                "research_interests_list": selected_norm,
                "research_interests": ", ".join(selected_norm)}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(process_row, row): idx for idx, row in enumerate(rows)}
        for fut in as_completed(futures):
            idx = futures[fut]
            try:
                results[idx] = fut.result()
            except Exception as e:
                print(f"[enrich error idx={idx}]: {e}")
                results[idx] = {"name": rows[idx].get("name",""), "authorId": rows[idx].get("authorId"), "research_interests_list": [], "research_interests": ""}

    df_out = df.head(limit).copy()
    research_list_col = []
    research_str_col = []
    for i in range(limit):
        r = results[i]
        research_list_col.append(json.dumps(r.get("research_interests_list", []), ensure_ascii=False))
        research_str_col.append(r.get("research_interests", ""))
    df_out["research_interests_list"] = research_list_col
    df_out["research_interests"] = research_str_col
    return df_out

def convert_interests_to_sentences(df_in):
    init_models()
    df = df_in.copy()
    df["research_interests_text"] = ""
    df["strengths_text"] = ""
    df["profile_sentence"] = ""
    total = len(df)
    for idx in range(total):
        row = df.iloc[idx]
        # parse interests (handles JSON-list or comma string)
        interests = parse_interests_list_field(row.get("research_interests_list") or row.get("research_interests"))
        name = row.get("name", "") or ""

        # robust handling of 'affiliations' which might be a string, list, dict, or NaN
        affiliation = ""
        raw_aff = row.get("affiliations", None)
        if raw_aff is not None:
            try:
                # handle pandas NaN
                if isinstance(raw_aff, float) and np.isnan(raw_aff):
                    affiliation = ""
                elif isinstance(raw_aff, (list, tuple)):
                    # join list items
                    affiliation = "; ".join([str(x).strip() for x in raw_aff if x and str(x).strip()])
                else:
                    affiliation = str(raw_aff).strip()
            except Exception:
                affiliation = str(raw_aff)

        paper_count = row.get("paperCount", "")
        citation_count = row.get("citationCount", "")
        h_index = row.get("hIndex", "")
        profile, interests_sent, strengths_sent = make_profile_sentence(
            name=name,
            affiliation=affiliation,
            paper_count=paper_count,
            citation_count=citation_count,
            h_index=h_index,
            interests_list=interests
        )
        df.at[idx, "research_interests_text"] = interests_sent
        df.at[idx, "strengths_text"] = strengths_sent
        df.at[idx, "profile_sentence"] = profile
    return df

# ---------------- main flow ----------------
def run_pipeline(query, max_search=MAX_PAPERS_SEARCH, top_n=TOP_N_AUTHORS, workers=THREAD_WORKERS, save_prefix="authors_info"):
    print(f"📚 Searching papers for query: {query} ...")
    papers = search_papers(query, limit=max_search)
    print(f"🔎 Found {len(papers)} papers. Extracting authors...")
    authors = collect_authors_from_papers(papers)
    if not authors:
        print("❌ No authors found.")
        return
    df_authors = pd.DataFrame(authors)
    path1 = os.path.join(OUTPUT_DIR, f"{save_prefix}.csv")
    df_authors.to_csv(path1, index=False, encoding="utf-8-sig")
    print(f"✅ Saved basic authors CSV -> {path1} (count={len(df_authors)})")

    print("⚙️ Enriching top authors with keyword extraction (KeyBERT + embeddings)...")
    df_enriched = enrich_authors_with_interests(authors, top_n=top_n, workers=workers)
    path2 = os.path.join(OUTPUT_DIR, f"{save_prefix}_enriched_titles_keybert_fixed.csv")
    df_enriched.to_csv(path2, index=False, encoding="utf-8-sig")
    print(f"✅ Saved enriched CSV -> {path2} (count={len(df_enriched)})")

    print("✍️ Converting interests to human-readable sentences...")
    df_sentences = convert_interests_to_sentences(df_enriched)
    path3 = os.path.join(OUTPUT_DIR, f"{save_prefix}_with_sentences.csv")
    df_sentences.to_csv(path3, index=False, encoding="utf-8-sig")
    print(f"✅ Saved final CSV -> {path3} (count={len(df_sentences)})")

    print("\n🎯 Pipeline complete. Files (in folder):")
    print(" -", path1)
    print(" -", path2)
    print(" -", path3)
    return path1, path2, path3

# ---------------- CLI / notebook friendly launcher ----------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="End-to-end PC candidate pipeline (Semantic Scholar -> KeyBERT -> sentences)."
    )
    parser.add_argument("--query", "-q", type=str, required=False,
                        help="Search query / topic (keyword or title). If omitted, tries env var PC_PIPELINE_QUERY or prompts in notebook.")
    parser.add_argument("--max_search", type=int, default=MAX_PAPERS_SEARCH, help="How many papers to fetch from search (default 30)")
    parser.add_argument("--top_n", type=int, default=TOP_N_AUTHORS, help="How many top authors to enrich (default 60)")
    parser.add_argument("--workers", type=int, default=THREAD_WORKERS, help="Parallel workers for network fetching")

    # use parse_known_args to avoid argparse exiting in interactive environments on unknown args
    args, unknown = parser.parse_known_args()

    # 1) try env var fallback
    if not args.query:
        args.query = os.getenv("PC_PIPELINE_QUERY", None)

    # 2) if still no query and we are in an interactive IPython/Jupyter environment, prompt the user
    if not args.query:
        try:
            from IPython import get_ipython
            if get_ipython() is not None:
                args.query = input("🔍 لطفاً کلمه کلیدی یا عنوان مقاله را وارد کنید (query): ").strip()
        except Exception:
            pass

    # 3) if still missing, show helpful message and exit cleanly
    if not args.query:
        print("\n❗ خطا: پارامتر --query لازم است (مثال: --query \"speech enhancement\").")
        print("راه‌های جایگزین:")
        print("  * اجرا در CLI: python pc_pipeline_end2end_fixed.py --query \"your topic\"")
        print("  * یا قبل اجرا یک متغیر محیطی ست کن: export PC_PIPELINE_QUERY='your topic'")
        raise SystemExit(2)

    run_pipeline(query=args.query, max_search=args.max_search, top_n=args.top_n, workers=args.workers)
