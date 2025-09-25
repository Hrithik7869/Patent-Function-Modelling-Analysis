# summarizer.py
"""
Priority summarizer: gives weight to Detailed Description > Figures Brief > Other.
Uses local TF-IDF + KMeans for speed and reproducibility.
"""

import re
from typing import List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

def split_sentences(text: str):
    sents = re.split(r'(?<=[\.\?\!])\s+', text)
    sents = [s.strip() for s in sents if len(s.strip().split()) > 4]
    return sents

def extract_sections(text: str):
    flat = re.sub(r'\s+', ' ', text)
    sections = {"figures_brief": "", "detailed": "", "others": ""}
    m_fig = re.search(r"Brief Description of the Figures(.*?)(Detailed Description|DETAILED DESCRIPTION|Detailed description|$)", flat, re.IGNORECASE)
    if m_fig:
        sections["figures_brief"] = m_fig.group(1).strip()
    m_det = re.search(r"(Detailed Description|DETAILED DESCRIPTION|Detailed description)(.*?)(?:Claims|CLAIMS|What is claimed|REFERENCES|References|REFERENCE|$)", flat, re.IGNORECASE)
    if m_det:
        sections["detailed"] = m_det.group(2).strip()
    if not sections["detailed"]:
        sections["others"] = flat
    else:
        before = flat.split(sections["detailed"])[0]
        sections["others"] = before.replace(sections["figures_brief"], "").strip()
    return sections

def get_representative_summary(text: str, num_clusters: int = 6) -> str:
    if not text or len(text.strip()) < 50:
        return text[:4000]
    sections = extract_sections(text)
    detailed = sections.get("detailed","")
    figures = sections.get("figures_brief","")
    others = sections.get("others","")

    sents = []
    sents += split_sentences(detailed) * 3
    sents += split_sentences(figures) * 2
    sents += split_sentences(others)

    # deduplicate while keeping order
    seen = set()
    uniq = []
    for s in sents:
        k = s[:200]
        if k not in seen:
            seen.add(k)
            uniq.append(s)
    sents = uniq

    if len(sents) <= num_clusters:
        return " ".join(sents)

    vectorizer = TfidfVectorizer(stop_words="english", max_features=20000)
    X = vectorizer.fit_transform(sents)
    k = min(num_clusters, len(sents))
    km = KMeans(n_clusters=k, random_state=0, n_init="auto")
    km.fit(X)
    chosen = []
    for cid in range(k):
        idxs = [i for i, lab in enumerate(km.labels_) if lab == cid]
        if not idxs:
            continue
        chosen.append(sents[idxs[0]])
    # sort by appearance
    chosen_sorted = sorted(chosen, key=lambda s: sents.index(s) if s in sents else 0)
    return "\n".join(chosen_sorted)
