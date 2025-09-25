# main.py
import sys
import os
import json
from pathlib import Path

from extractor import extract_pdf_text
from summarizer import get_representative_summary
from triz_parser import parse_triz
from triz_trimmer import propose_new_idea
from renderer import render

# import the new difference-analyzer module
from model_diff import analyze_models

# import the prior-art module
from prior_art import generate_prior_art_models_and_diffs

def ensure_outdir(base: str, pdf_path: str):
    base_name = Path(pdf_path).stem
    out = os.path.join(base, base_name)
    os.makedirs(out, exist_ok=True)
    return out

def save_json(path: str, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def main(pdf_path: str):
    out_base = "outputs"
    out_dir = ensure_outdir(out_base, pdf_path)
    print("[1] Extracting text & prioritized figures...")
    patent_text = extract_pdf_text(pdf_path, out_base)
    if not patent_text.strip():
        print("ERROR: No text extracted. Aborting.")
        return
    # Save combined text
    with open(os.path.join(out_dir, f"{Path(pdf_path).stem}_for_processing.txt"), "w", encoding="utf-8") as f:
        f.write(patent_text)
    print("[2] Building representative summary")
    summary = get_representative_summary(patent_text, num_clusters=6)
    with open(os.path.join(out_dir, f"{Path(pdf_path).stem}_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary)
    print("[3] Generating RAW TRIZ model (LLM or fallback)")
    try:
        before_model = parse_triz(summary, mode="before")
    except Exception as e:
        print("[WARN] parse_triz failed:", e)
        before_model = {"components": ["System", "User"], "interactions": [{"source":"User","target":"System","label":"operates","type":"useful"}]}
    save_json(os.path.join(out_dir, f"{Path(pdf_path).stem}_before.json"), before_model)
    print("[4] Rendering BEFORE model as the requested PROPOSED filename")
    # According to the new requirement: render only the before model, but save it named as proposed.
    try:
        # this will create outputs/<basename>/triz_<basename>_proposed.png
        before_png = render(before_model, f"{Path(pdf_path).stem}_proposed", output_dir=out_dir, dpi=300)
        print("Saved BEFORE-model (renamed as proposed):", before_png)
    except Exception as e:
        print("Render before failed:", e)

    print("[5] Applying TRIZ trimming (deep heuristics) to compute proposed model (NOT rendered)")
    proposed = propose_new_idea(before_model, patent_text)
    after_model = proposed.get("after_model", {})
    removed_components = proposed.get("removed_components", [])
    comp_map = proposed.get("component_rule_map", {})
    # save proposed JSON (we keep the JSON for analysis/diffs)
    save_json(os.path.join(out_dir, f"{Path(pdf_path).stem}_proposed.json"), after_model)

    # ---------- NEW: Prior-art discovery, model generation and per-prior-art diffs ----------
    print("[6] Generating prior-art models and diffs (this may call parse_triz for each candidate)...")
    try:
        pa_results = generate_prior_art_models_and_diffs(out_dir, pdf_path, patent_text, after_model)
        print(f"Prior-art generation completed. {len(pa_results.get('prior_arts', []))} candidates processed.")
    except Exception as e:
        print("Prior-art generation failed:", e)
        pa_results = {}

    # Save analysis report (distinction & inventive step + removed components)
    report_path = os.path.join(out_dir, f"{Path(pdf_path).stem}_analysis_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Distinction Statement:\n\n")
        f.write(proposed.get("distinction_statement", "") + "\n\n")
        f.write("Inventive Step Statement:\n\n")
        f.write(proposed.get("inventive_step_statement", "") + "\n\n")
        f.write("Removed components:\n\n")
        if removed_components:
            for r in removed_components:
                f.write(json.dumps(r, indent=2) + "\n")
        else:
            f.write("None\n")
    print("Saved analysis report:", report_path)
    print("[DONE] All outputs: ", out_dir)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 main.py <patent.pdf>")
        sys.exit(1)
    main(sys.argv[1])
