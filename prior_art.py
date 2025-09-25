# prior_art.py
"""
Prior-art finder & prior-art TRIZ function model generator (figure-aware and conservative).

This module focuses on:
 - Conservative candidate extraction from the Brief Description of the Figures (robustly pairing FIG numbers with captions)
 - Using figure OCR text (if available) to enrich each figure candidate's summary
 - Also scanning Background/Technical Field and Summary sections for additional candidates
 - Producing per-candidate TRIZ models (via parse_triz) and saving JSON + PNG
 - Producing pairwise diffs (prior_art vs proposed) using model_diff.analyze_models
"""

import os
import re
import json
from pathlib import Path
from collections import Counter
from typing import Dict, List, Any

from triz_parser import parse_triz
from renderer import render
from model_diff import analyze_models

# conservative stopwords / tokens we ignore when making candidate titles
STOPWORDS = {
    "system","device","method","apparatus","invention","figure","fig","figs",
    "embodiment","embodiments","present","invention","object","objects","based",
    "using","use","provides","providing","configured","configured","the","a","an","of","and","for"
}

def _safe_name(s: str) -> str:
    s = str(s or "").strip()
    s = re.sub(r'[\r\n\t]+', ' ', s)
    s = re.sub(r'[<>:"/\\|?*]', '', s)
    s = re.sub(r'\s+', '_', s)
    s = s.strip('_')
    return s[:140]

def _short_read(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read()
    except Exception:
        return ""

def _extract_section(text: str, start_regex: str, end_regex: str = None) -> str:
    if not text:
        return ""
    try:
        if end_regex:
            m = re.search(start_regex + r"(.*?)" + end_regex, text, re.IGNORECASE | re.DOTALL)
            if m:
                return m.group(1).strip()
        else:
            m = re.search(start_regex + r"(.*)", text, re.IGNORECASE | re.DOTALL)
            if m:
                return m.group(1).strip()
        # fallback: attempt looser match
        m2 = re.search(start_regex + r"(.*?)(?:\n\n|$)", text, re.IGNORECASE | re.DOTALL)
        if m2:
            return m2.group(1).strip()
    except Exception:
        pass
    return ""

def _split_sentences(text: str) -> List[str]:
    if not text:
        return []
    sents = re.split(r'(?<=[\.\?\!;])\s+', text)
    return [s.strip() for s in sents if s and len(s.strip()) > 8]

def _parse_figures_brief(fig_brief: str) -> Dict[str, str]:
    """
    Parse the 'Brief Description of the Figures' conservatively.
    Returns mapping: fig_id (e.g., 'FIG.1' or 'Fig. 1') -> caption text.

    Approach:
     - Look for lines/sentences that start with 'FIG', 'Fig', 'Figure' optionally with punctuation.
     - Capture the figure id and a short caption sentence that follows common verbs (is, shows, illustrates, depicts, etc.)
     - Be conservative: only accept captures with at least 3 words in caption.
    """
    mapping = {}
    sents = _split_sentences(fig_brief)
    fig_re = re.compile(r'(fig(?:ure)?\.?\s*\d+[A-Za-z]?(?:\([^\)]*\))?)\s*(?:[:\-–—\)]\s*)?(.*)', re.IGNORECASE)
    # also accept patterns like "FIG. 1 is a perspective view of..."
    for s in sents:
        m = fig_re.match(s)
        if m:
            fid = m.group(1).strip()
            rest = m.group(2).strip()
            # attempt to extract a short caption phrase from rest
            # split by "is a", "is an", "is the", "shows", "illustrates", "depicts"
            cap = rest
            cap_m = re.search(r'(?:is\s+(?:a|an|the)\s+|shows\s+|illustrates\s+|depicts\s+|depicted\s+|schematically\s+shows\s+)(.*)', rest, re.IGNORECASE)
            if cap_m:
                cap = cap_m.group(1).strip()
            # fallback: first 10 words
            cap_words = cap.split()
            if len(cap_words) < 3:
                cap = " ".join(rest.split()[:10])
            # normalize
            if len(cap.strip()) >= 3:
                mapping[fid.upper()] = cap.strip().rstrip('.,;:')
    return mapping

def _read_figure_txts(figures_dir: str) -> Dict[str, str]:
    out = {}
    if not os.path.isdir(figures_dir):
        return out
    for fn in os.listdir(figures_dir):
        if not fn.lower().endswith(".txt"):
            continue
        stem = Path(fn).stem
        text = _short_read(os.path.join(figures_dir, fn))
        if text and len(text.strip()) > 8:
            out[stem] = text
    return out

def _extract_top_tokens(text: str, limit: int = 6) -> List[str]:
    if not text:
        return []
    tokens = re.findall(r'\b[a-zA-Z]{6,}\b', text)
    tokens = [t.lower() for t in tokens if t.lower() not in STOPWORDS]
    if not tokens:
        return []
    freq = Counter(tokens)
    top = [t for t,_ in freq.most_common(limit)]
    return [t.title() for t in top]

def generate_prior_art_models_and_diffs(out_dir: str, pdf_path: str, patent_text: str, proposed_model: Dict[str, Any]) -> Dict[str, Any]:
    """
    out_dir: outputs/<basename>
    pdf_path: path to original pdf (used for naming)
    patent_text: combined text extracted by extractor.extract_pdf_text
    proposed_model: the after_model computed earlier (kept in-memory, not rendered)
    """
    base = Path(pdf_path).stem
    pa_png_dir = os.path.join(out_dir, "Prior Art function models")
    pa_json_dir = os.path.join(out_dir, "Prior Art function model json files")
    diffs_dir = os.path.join(out_dir, "function model differences")
    os.makedirs(pa_png_dir, exist_ok=True)
    os.makedirs(pa_json_dir, exist_ok=True)
    os.makedirs(diffs_dir, exist_ok=True)

    # sections
    fig_brief = _extract_section(patent_text, r"Brief Description of the Figures", r"(Detailed Description|DETAILED DESCRIPTION|Detailed description|$)")
    background = _extract_section(patent_text, r"(Background|Background of the Invention|Technical Field|Field of the Invention)", r"(Summary|SUMMARY|Detailed Description|DETAILED DESCRIPTION|Claims|CLAIMS|$)")
    summary = _extract_section(patent_text, r"(Summary|SUMMARY|Summary of the Invention|Brief Summary)", r"(Detailed Description|DETAILED DESCRIPTION|Claims|CLAIMS|$)")

    figures_dir = os.path.join(out_dir, "figures")
    figure_texts = _read_figure_txts(figures_dir)

    # Conservative figure candidate extraction
    fig_map = _parse_figures_brief(fig_brief)  # e.g., {'FIG.1': 'a perspective view of ...', ...}

    candidates = []  # list of dicts {name, summary, source}

    # For each figure mapping, attempt to pair with extracted image/ocr by matching figure numbers in filenames
    # e.g., filenames like 'page0001_img1.png' -> try to find corresponding fig id mentions in OCR files or fig_brief mapping
    for fid, caption in fig_map.items():
        # create a human-friendly candidate name e.g., 'Figure_1_perspective_view'
        name_core = re.sub(r'[^A-Za-z0-9]+', '_', fid).strip('_')
        shortcap = re.sub(r'[^A-Za-z0-9 ]+', '', caption)
        shortcap = "_".join(shortcap.split()[:6])
        cand_name = f"Figure_{name_core}_{shortcap}"[:140]
        # assemble summary: caption + any sentences from fig_brief containing fid + nearby background/summary sentences + figure OCR snippets
        summary_parts = []
        # caption
        summary_parts.append(f"Caption: {caption}")
        # sentences from fig_brief mentioning this fid
        for s in _split_sentences(fig_brief):
            if re.search(re.escape(fid), s, re.IGNORECASE) or re.search(r'\b' + re.escape(fid.replace('.', '')) + r'\b', s, re.IGNORECASE):
                summary_parts.append(s)
        # add sentences from background/summary mentioning key words from caption
        for s in _split_sentences(background):
            if any(tok.lower() in s.lower() for tok in shortcap.split('_') if len(tok) > 3):
                summary_parts.append(s)
        for s in _split_sentences(summary):
            if any(tok.lower() in s.lower() for tok in shortcap.split('_') if len(tok) > 3):
                summary_parts.append(s)
        # append figure OCR text snippets that may mention the figure or caption keywords
        for stem, ftxt in figure_texts.items():
            if re.search(re.escape(fid), ftxt, re.IGNORECASE) or any(tok.lower() in ftxt.lower() for tok in shortcap.split('_') if len(tok) > 3):
                snippet = f"[FIG:{stem}] " + (ftxt[:4000] if len(ftxt) > 4000 else ftxt)
                summary_parts.append(snippet)
        # if still empty besides caption, add top sentences from summary/background
        if len(summary_parts) <= 1:
            top = _split_sentences(summary)[:3] or _split_sentences(background)[:3]
            summary_parts.extend(top)
        cand_summary = "\n\n".join(summary_parts)
        candidates.append({"name": cand_name, "summary": cand_summary, "source": "figure_brief", "fig_id": fid})

    # Next: candidates derived from Background/Summary top tokens (conservative)
    top_tokens = _extract_top_tokens((background or "") + " " + (summary or ""), limit=6)
    for tok in top_tokens:
        cand_name = f"Background_{tok}"
        # assemble summary: sentences from background/summary that mention the token
        parts = []
        for s in _split_sentences(background):
            if re.search(r'\b' + re.escape(tok) + r'\b', s, re.IGNORECASE):
                parts.append(s)
        for s in _split_sentences(summary):
            if re.search(r'\b' + re.escape(tok) + r'\b', s, re.IGNORECASE):
                parts.append(s)
        if not parts:
            parts = _split_sentences(summary)[:3] or _split_sentences(background)[:3]
        cand_summary = "\n\n".join(parts)
        candidates.append({"name": cand_name, "summary": cand_summary, "source": "background_summary"})

    # Deduplicate candidate names (preserve order) and limit count
    MAX_CANDIDATES = int(os.environ.get("PRIOR_ART_MAX_CANDIDATES", "8"))
    seen = set()
    final_candidates = []
    for c in candidates:
        key = c["name"].lower()
        if key in seen:
            continue
        seen.add(key)
        final_candidates.append(c)
        if len(final_candidates) >= MAX_CANDIDATES:
            break

    results = {"prior_arts": []}
    proposed_name = _safe_name(base)

    # For each candidate, produce TRIZ model (via parse_triz) and render + save JSON + compute diff
    for cand in final_candidates:
        display_name = cand["name"]
        safe = _safe_name(display_name)
        print(f"[PRIOR-ART] Processing candidate: {display_name}")
        summary_text = cand.get("summary", "") or (background or summary or "")
        # call parse_triz (mode='before') -- conservative single call
        try:
            pa_model = parse_triz(summary_text, mode="before")
            if not isinstance(pa_model, dict) or "components" not in pa_model:
                raise ValueError("parse_triz returned unexpected shape")
        except Exception as e:
            print(f"[PRIOR-ART] parse_triz failed for {display_name}: {e}. Using minimal fallback model.")
            pa_model = {
                "components": [display_name, "System"],
                "interactions": [{"source": display_name, "target": "System", "label": "related", "type": "useful"}]
            }

        # Save JSON
        json_name = f"{safe}_prior art_function model_json.json"
        json_path = os.path.join(pa_json_dir, json_name)
        try:
            with open(json_path, "w", encoding="utf-8") as jf:
                json.dump(pa_model, jf, indent=2, ensure_ascii=False)
        except Exception as ex:
            print(f"[PRIOR-ART] Could not save JSON for {display_name}: {ex}")

        # Render PNG using renderer; renderer creates 'triz_{tag}.png' inside pa_png_dir
        tag = f"{safe}_prior_art_function_model"
        try:
            png_generated = render(pa_model, tag, output_dir=pa_png_dir, dpi=300)
        except Exception as e:
            print(f"[PRIOR-ART] render failed for {display_name}: {e}")
            png_generated = None

        # Move/rename renderer output to required filename "<name>_prior art_function model.png"
        final_png_name = f"{safe}_prior art_function model.png"
        final_png_path = os.path.join(pa_png_dir, final_png_name)
        if png_generated and os.path.exists(png_generated):
            try:
                if os.path.abspath(png_generated) != os.path.abspath(final_png_path):
                    if os.path.exists(final_png_path):
                        os.remove(final_png_path)
                    os.replace(png_generated, final_png_path)
            except Exception:
                try:
                    import shutil
                    shutil.copyfile(png_generated, final_png_path)
                except Exception as ecp:
                    print(f"[PRIOR-ART] copy failed for png: {ecp}")
        else:
            # placeholder text if image not present
            try:
                with open(final_png_path + ".txt", "w", encoding="utf-8") as ph:
                    ph.write(f"Rendering failed for {display_name}\n")
            except Exception:
                pass

        # Now compare prior-art model with proposed_model using model_diff.analyze_models
        # Desired diff filename (exact as user requested): "<prior_art name>_<proposed_name>_functional_model_differences.txt"
        desired_prefix = f"{safe}_{proposed_name}_functional_model_differences"
        try:
            tmp_path = analyze_models(pa_model, proposed_model, diffs_dir, desired_prefix)
            # analyze_models writes <desired_prefix>.txt
            desired_path = os.path.join(diffs_dir, f"{desired_prefix}.txt")
            if not os.path.exists(desired_path) and tmp_path and os.path.exists(tmp_path):
                try:
                    import shutil
                    shutil.copyfile(tmp_path, desired_path)
                except Exception:
                    pass
        except Exception as e:
            print(f"[PRIOR-ART] model diff failed for {display_name}: {e}")

        results["prior_arts"].append({
            "display_name": display_name,
            "safe_name": safe,
            "json_path": json_path if os.path.exists(json_path) else None,
            "png_path": final_png_path if os.path.exists(final_png_path) else None,
            "diff_path": os.path.join(diffs_dir, f"{desired_prefix}.txt") if os.path.exists(os.path.join(diffs_dir, f"{desired_prefix}.txt")) else None
        })

    # save index
    idx_path = os.path.join(out_dir, f"{base}_prior_art_index.json")
    try:
        with open(idx_path, "w", encoding="utf-8") as idxf:
            json.dump(results, idxf, indent=2, ensure_ascii=False)
    except Exception:
        pass

    return results
