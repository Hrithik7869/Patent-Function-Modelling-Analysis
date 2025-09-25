# extractor.py
"""
Robust & prioritized extractor for patent PDFs.
- Extracts native text with PyMuPDF (fast)
- Extracts embedded images (figures)
- OCRs only necessary pages/figures (EasyOCR) in parallel
- Prioritizes 'Brief Description of the Figures' and 'Detailed Description'
- Cuts off References section
Saves outputs into outputs/<pdf_basename>/
"""

import os
import re
import json
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import concurrent.futures

import fitz  # PyMuPDF
import numpy as np

# optional dependencies
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except Exception:
    EASYOCR_AVAILABLE = False

try:
    import cv2
    OPENCV_AVAILABLE = True
except Exception:
    OPENCV_AVAILABLE = False

try:
    from pdf2image import convert_from_path
    PDF2IMAGE_AVAILABLE = True
except Exception:
    PDF2IMAGE_AVAILABLE = False

# Environment-configurable parameters
DEFAULT_MAX_WORKERS = int(os.environ.get("OCR_MAX_WORKERS", "4"))
EASYOCR_GPU = os.environ.get("EASYOCR_GPU", "false").lower() in ("1", "true", "yes")

# lazy init reader
_EASY_READER = None
def get_easy_reader():
    global _EASY_READER
    if not EASYOCR_AVAILABLE:
        return None
    if _EASY_READER is None:
        _EASY_READER = easyocr.Reader(['en'], gpu=EASYOCR_GPU)
    return _EASY_READER

def safe_mkdir(path):
    os.makedirs(path, exist_ok=True)

def save_text_file(path: str, text: str):
    safe_mkdir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        f.write(text or "")

# -----------------------
# Basic PDF text & image extraction
# -----------------------
def extract_text_pymupdf(pdf_path: str) -> Tuple[List[str], List[dict]]:
    """Return per-page text and simple page meta (width,height)."""
    doc = fitz.open(pdf_path)
    texts = []
    metas = []
    for i, page in enumerate(doc):
        t = page.get_text("text") or ""
        texts.append(t)
        r = page.rect
        metas.append({"page_no": i, "width": r.width, "height": r.height})
    doc.close()
    return texts, metas

def extract_figures_from_pdf(pdf_path: str, out_dir: str) -> List[Tuple[str, int]]:
    """
    Extract embedded images via PyMuPDF.
    Returns list of (image_path, page_index).
    """
    out_figures = []
    safe_mkdir(out_dir)
    doc = fitz.open(pdf_path)
    fig_dir = os.path.join(out_dir, "figures")
    safe_mkdir(fig_dir)
    for pno in range(len(doc)):
        page = doc[pno]
        imglist = page.get_images(full=True)
        if not imglist:
            continue
        for idx, imginfo in enumerate(imglist, start=1):
            xref = imginfo[0]
            base = doc.extract_image(xref)
            img_bytes = base.get("image")
            ext = base.get("ext", "png")
            name = f"page{pno+1:04d}_img{idx}.{ext}"
            path = os.path.join(fig_dir, name)
            with open(path, "wb") as fh:
                fh.write(img_bytes)
            out_figures.append((path, pno))
    doc.close()
    return out_figures

# -----------------------
# OCR helpers
# -----------------------
def pil_to_cv2(pil_img):
    arr = np.array(pil_img)
    if arr.ndim == 2:
        return arr
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

def ocr_image_file(image_path: str) -> str:
    """OCR a saved image file (EasyOCR preferred)."""
    if not EASYOCR_AVAILABLE:
        return ""
    reader = get_easy_reader()
    if OPENCV_AVAILABLE:
        img = cv2.imread(image_path)
        if img is None:
            # fallback - let easyocr read path
            res = reader.readtext(image_path, detail=0, paragraph=True)
        else:
            res = reader.readtext(img, detail=0, paragraph=True)
    else:
        res = reader.readtext(image_path, detail=0, paragraph=True)
    return "\n".join(res) if res else ""

def ocr_pil_image(pil_img) -> str:
    """OCR a PIL image object."""
    if not EASYOCR_AVAILABLE:
        return ""
    reader = get_easy_reader()
    if OPENCV_AVAILABLE:
        arr = pil_to_cv2(pil_img)
        res = reader.readtext(arr, detail=0, paragraph=True)
    else:
        import io
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        buf.seek(0)
        res = reader.readtext(buf.getvalue(), detail=0, paragraph=True)
    return "\n".join(res) if res else ""

def render_page_to_pil(pdf_path: str, page_no: int, dpi: int = 200):
    """Render page to PIL image using PyMuPDF (no poppler needed)."""
    from PIL import Image
    doc = fitz.open(pdf_path)
    page = doc[page_no]
    mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    mode = "RGB" if pix.n < 4 else "RGBA"
    img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
    doc.close()
    return img

# -----------------------
# Section detection helpers
# -----------------------
def find_section_positions(page_texts: List[str]) -> Dict[str, Optional[int]]:
    figures_idx = None
    detailed_idx = None
    references_idx = None
    for i, text in enumerate(page_texts):
        t = (text or "").lower()
        if figures_idx is None and ("brief description of the figures" in t or "brief description of figures" in t):
            figures_idx = i
        if detailed_idx is None and ("detailed description" in t or "detailed description of the embodiments" in t):
            detailed_idx = i
        if references_idx is None and ("references" in t and len(t.strip()) < 2000):
            references_idx = i
    return {"figures_page_index": figures_idx, "detailed_page_index": detailed_idx, "references_page_index": references_idx}

# -----------------------
# Main high-level extractor
# -----------------------
def extract_pdf_text(pdf_path: str, out_base: str = "outputs") -> str:
    """
    Extract prioritized text and OCR only where required.
    Saves outputs to outputs/<basename>/.
    Returns combined text (with Figures brief + Detailed prioritized).
    """
    pdf_path = str(pdf_path)
    base = Path(pdf_path).stem
    out_dir = os.path.join(out_base, base)
    safe_mkdir(out_dir)
    pages_dir = os.path.join(out_dir, "pages")
    safe_mkdir(pages_dir)

    # 1. native extraction
    page_texts, pages_meta = extract_text_pymupdf(pdf_path)
    for i, txt in enumerate(page_texts):
        save_text_file(os.path.join(pages_dir, f"page_{i+1:04d}.txt"), txt)

    # 2. find sections & references cutoff
    positions = find_section_positions(page_texts)
    ref_page = positions.get("references_page_index")
    detailed_page = positions.get("detailed_page_index")
    figures_page = positions.get("figures_page_index")

    # 3. extract embedded images (figures)
    figures = extract_figures_from_pdf(pdf_path, os.path.join(out_dir, "figures"))

    # 4. choose pages to OCR
    pages_to_ocr = set()
    for i, txt in enumerate(page_texts):
        if ref_page is not None and i >= ref_page:
            continue
        if len((txt or "").split()) < 50:
            pages_to_ocr.add(i)
    # also OCR pages containing extracted images
    for img_path, pidx in figures:
        if ref_page is not None and pidx >= ref_page:
            continue
        pages_to_ocr.add(pidx)
    # prioritize around detailed/figures
    if detailed_page is not None:
        for p in range(max(0, detailed_page-2), min(len(page_texts), detailed_page+3)):
            pages_to_ocr.add(p)
    if figures_page is not None:
        for p in range(max(0, figures_page-2), min(len(page_texts), figures_page+3)):
            pages_to_ocr.add(p)

    # 5. OCR figures (parallel)
    figures_texts = {}
    if figures and EASYOCR_AVAILABLE:
        with concurrent.futures.ThreadPoolExecutor(max_workers=DEFAULT_MAX_WORKERS) as ex:
            futures = {ex.submit(ocr_image_file, imgp): (imgp, pidx) for imgp, pidx in figures}
            for fut in concurrent.futures.as_completed(futures):
                imgp, pidx = futures[fut]
                try:
                    text = fut.result()
                except Exception:
                    text = ""
                figures_texts[imgp] = {"page": pidx, "text": text}
                save_text_file(os.path.join(out_dir, "figures", Path(imgp).stem + ".txt"), text)

    # 6. OCR pages (render & OCR in parallel)
    pages_ocr_texts = {}
    if pages_to_ocr:
        pages_list = sorted(pages_to_ocr)
        def worker(pno):
            img = render_page_to_pil(pdf_path, pno, dpi=250)
            txt = ocr_pil_image(img) if EASYOCR_AVAILABLE else ""
            return pno, txt
        with concurrent.futures.ThreadPoolExecutor(max_workers=DEFAULT_MAX_WORKERS) as ex:
            futures = {ex.submit(worker, pno): pno for pno in pages_list}
            for fut in concurrent.futures.as_completed(futures):
                pno = futures[fut]
                try:
                    pno_res, txt = fut.result()
                except Exception:
                    pno_res, txt = pno, ""
                pages_ocr_texts[pno_res] = txt
                save_text_file(os.path.join(pages_dir, f"page_{pno_res+1:04d}_ocr.txt"), txt)

    # 7. Combine prioritized text
    combined_parts = []
    if detailed_page is not None:
        for i in range(max(0, detailed_page-2), min(len(page_texts), detailed_page+20)):
            if ref_page is not None and i >= ref_page:
                break
            seg = (page_texts[i] or "") + "\n" + (pages_ocr_texts.get(i, "") or "")
            if seg.strip():
                combined_parts.append(seg)
    if figures_page is not None:
        seg = (page_texts[figures_page] or "") + "\n" + (pages_ocr_texts.get(figures_page, "") or "")
        if seg.strip():
            combined_parts.append(seg)

    # append figure OCR snippets
    for img_path, meta in figures_texts.items():
        txt = meta.get("text", "")
        if txt.strip():
            combined_parts.append(f"[FIG:{Path(img_path).stem} PAGE:{meta.get('page')+1}]\n{txt}")

    # append remaining pages prior to references (avoid duplicates near detailed/figures)
    for i, t in enumerate(page_texts):
        if ref_page is not None and i >= ref_page:
            break
        if (detailed_page is not None and abs(i - detailed_page) <= 20) or (figures_page is not None and abs(i - figures_page) <= 20):
            continue
        seg = (t or "") + "\n" + (pages_ocr_texts.get(i, "") or "")
        if seg.strip():
            combined_parts.append(seg)

    combined_text = "\n\n".join([p.strip() for p in combined_parts if p and p.strip()])

    # fallback: OCR first 8 pages if still empty
    if not combined_text.strip():
        fallback_limit = min(8, len(page_texts))
        fb = []
        for i in range(fallback_limit):
            fbtxt = (page_texts[i] or "") + "\n" + (pages_ocr_texts.get(i, "") or "")
            fb.append(fbtxt)
        combined_text = "\n\n".join(fb)

    # cut off anything after 'References'
    combined_text = re.split(r"\bReferences\b|\bREFERENCES\b|\bREFERENCE\b", combined_text)[0]

    # save combined text & meta
    save_text_file(os.path.join(out_dir, f"{Path(pdf_path).stem}_extracted.txt"), combined_text)
    meta = {
        "pdf": pdf_path,
        "pages": len(page_texts),
        "figures_extracted": len(figures),
        "positions": positions if 'positions' in locals() else {}
    }
    save_text_file(os.path.join(out_dir, f"{Path(pdf_path).stem}_meta.json"), json.dumps(meta, indent=2))
    return combined_text
