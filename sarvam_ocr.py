"""
=======================================================
  OCR Pipeline  —  Sarvam OCR  +  Gemini AI
=======================================================
  Sarvam  →  OCR only (Document Intelligence)
  Gemini  →  Language detection + Text enhancement
             + Figure/diagram detection & SVG recreation

  Output: .html file with:
    - Extracted and cleaned text
    - SVG recreations of any figures/diagrams found

  Pipeline for images/PDFs:
    Step 1: OpenCV preprocessing    ->  upscale, denoise, sharpen
    Step 2: Sarvam OCR x2           ->  raw image + preprocessed image
    Step 3: Gemini Vision           ->  detect language from image
              fallback: Sarvam /text-lid (from OCR text)
    Step 4: Gemini Vision           ->  detect & describe figures
    Step 5: Gemini                  ->  merge + clean both OCR outputs
    Step 6: Gemini                  ->  generate SVG for each figure
    Step 7: Render HTML             ->  text + SVG figures in one file

  Supported file types:
    Images  : JPG, JPEG, PNG, WEBP, BMP, TIFF
    PDF     : Multi-page, scanned or digital
    Word    : DOCX
    Excel   : XLSX, XLS
    CSV     : CSV
    Text    : TXT
=======================================================
"""

import os
import re
import sys
import json
import time
import uuid
import base64
import zipfile
import tempfile
import threading
import concurrent.futures
from pathlib import Path
from contextlib import contextmanager

import cv2
import numpy as np
import requests
from sarvamai import SarvamAI
from google import genai

import fitz        # PyMuPDF — PDF to image
import docx        # python-docx — Word files
import openpyxl    # Excel .xlsx
import csv         # CSV (built-in)


# ─────────────────────────────────────────────────────────
#  🔑 API KEYS
# ─────────────────────────────────────────────────────────
SARVAM_API_KEY = os.environ.get("SARVAM_API_KEY", "sk_4opp2un7_Bpo59EKN552DbxZuUZ6P4ObK")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "AIzaSyAREDcFfx2WwDP-w4Ja2HJQY9Up3wXCdC0")

# ─────────────────────────────────────────────────────────
#  MODELS & ENDPOINTS
# ─────────────────────────────────────────────────────────
GEMINI_MODEL      = "gemini-2.5-flash"
SARVAM_BASE_URL   = "https://api.sarvam.ai"
SARVAM_DETECT_URL = f"{SARVAM_BASE_URL}/text-lid"

# ─────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────
MAX_RETRIES     = 3
RETRY_DELAY     = 2
PDF_MAX_WORKERS = 4
PDF_ZOOM        = 2.0
MAX_EXCEL_ROWS  = 1000

# ─────────────────────────────────────────────────────────
#  FILE TYPE GROUPS
# ─────────────────────────────────────────────────────────
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}
PDF_EXT    = {".pdf"}
DOCX_EXT   = {".docx", ".doc"}
TEXT_EXT   = {".txt"}
EXCEL_EXT  = {".xlsx", ".xls"}
CSV_EXT    = {".csv"}
ALL_EXTS   = IMAGE_EXTS | PDF_EXT | DOCX_EXT | TEXT_EXT | EXCEL_EXT | CSV_EXT

MIME_MAP = {
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".png": "image/png",  ".webp": "image/webp",
    ".bmp": "image/bmp",  ".tiff": "image/tiff", ".tif": "image/tiff",
}

# ─────────────────────────────────────────────────────────
#  LANGUAGE MAPS
# ─────────────────────────────────────────────────────────
LANG_NAME_MAP = {
    "en-IN": "English",  "hi-IN": "Hindi",    "mr-IN": "Marathi",
    "bn-IN": "Bengali",  "ta-IN": "Tamil",    "te-IN": "Telugu",
    "gu-IN": "Gujarati", "kn-IN": "Kannada",  "ml-IN": "Malayalam",
    "pa-IN": "Punjabi",  "od-IN": "Odia",     "ur-IN": "Urdu",
    "sa-IN": "Sanskrit", "as-IN": "Assamese",
}
LANG_CODE_MAP = {
    "english":   "en-IN", "hindi":     "hi-IN", "marathi":   "mr-IN",
    "bengali":   "bn-IN", "tamil":     "ta-IN", "telugu":    "te-IN",
    "gujarati":  "gu-IN", "kannada":   "kn-IN", "malayalam": "ml-IN",
    "punjabi":   "pa-IN", "odia":      "od-IN", "urdu":      "ur-IN",
    "sanskrit":  "sa-IN", "assamese":  "as-IN",
}
DEFAULT_LANG_CODE = "en-IN"
DEFAULT_LANG_NAME = "English"


# ─────────────────────────────────────────────────────────
#  PROMPTS
# ─────────────────────────────────────────────────────────

LANG_DETECT_PROMPT = """Look at this image and identify the PRIMARY language of the text.

Script hints:
  Devanagari (round letters + top bar) = hindi OR marathi
  Bengali script = bengali | Tamil script = tamil | Telugu script = telugu
  Kannada = kannada | Malayalam = malayalam | Gurmukhi = punjabi
  Gujarati script = gujarati | Odia script = odia | Nastaliq = urdu | Latin = english

Reply with ONE lowercase word only. No punctuation. No explanation.
Valid: english hindi marathi bengali tamil telugu gujarati kannada malayalam punjabi odia urdu sanskrit assamese

Your answer:"""

FIGURE_DETECT_PROMPT = """Look at this image carefully.

Identify ALL figures, diagrams, sketches, charts, or drawings present (ignore text).

For each figure found, respond in this EXACT JSON format:
[
  {
    "id": 1,
    "type": "bar_chart / pie_chart / circle_diagram / graph / flowchart / table / geometric_shape / other",
    "description": "detailed description of what the figure looks like and contains",
    "position": "top-left / top-right / bottom-left / bottom-right / center / full-page"
  }
]

If NO figures are found, respond with: []
Respond with ONLY the JSON array. No other text."""

SVG_PROMPT = """You are an expert SVG diagram creator.

Recreate this figure as a clean, accurate SVG:

Figure type        : {fig_type}
Figure description : {fig_desc}

Rules:
  - Output ONLY the raw SVG code, starting with <svg and ending with </svg>
  - Use viewBox="0 0 400 300"
  - Use stroke="navy" fill="none" stroke-width="2" as defaults
  - For text labels use: font-family="Arial" font-size="14" fill="navy"
  - Make it clean and accurate — match the description closely
  - Do NOT include any explanation, markdown, or backticks"""

MERGE_SYSTEM = """You are an expert OCR post-processor for Indian languages and scripts.
Merge two OCR versions of the same document into one clean final text.
Output ONLY the corrected text. No commentary."""

MERGE_USER = """You have TWO OCR versions of the SAME document.

Document type : {doc_type}
Language      : {language}

Instructions:
  - Where both agree → keep that text.
  - Where they differ → pick the more legible version using context.
  - Fix broken matras/diacritics, misread characters, joined/split words.
  - Restore sentences, paragraphs, headings, lists naturally.
  - For handwritten: mark truly unreadable words as [unreadable].
  - Output ONLY the final merged text.

---- OCR VERSION 1 (raw image) ----
{raw1}

---- OCR VERSION 2 (preprocessed image) ----
{raw2}
---- END ----"""

ENHANCE_SYSTEM = """You are an expert OCR post-processor for Indian languages and scripts.
Fix OCR errors and return clean, well-structured text.
Output ONLY the corrected text. No commentary."""

ENHANCE_USER = """Fix the OCR-extracted text below.

Document type : {doc_type}
Language      : {language}

Fix:
  - Misread characters (broken Indic matras, 'rn'→'m', '1'→'l', etc.)
  - Missing/extra spaces, broken words across lines
  - Lost paragraph and heading structure
  - For handwritten: mark truly unreadable words as [unreadable]

Output ONLY the corrected text.

---- RAW TEXT ----
{raw_text}
---- END ----"""

EXCEL_SYSTEM = "You are an expert data formatter. Output only formatted data, no commentary."
EXCEL_USER = """Format the spreadsheet data below into a clean plain-text report.
File: {filename}
  1. Label each sheet clearly.
  2. Present rows as a plain-text table.
  3. Add a one-line summary per sheet.
---- RAW DATA ----
{raw_text}
---- END ----"""


# ==========================================================
#  SINGLETON CLIENTS
# ==========================================================

_gemini_client = None
_sarvam_client = None
_lock          = threading.Lock()

def get_gemini() -> genai.Client:
    global _gemini_client
    if _gemini_client is None:
        with _lock:
            if _gemini_client is None:
                _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    return _gemini_client

def get_sarvam() -> SarvamAI:
    global _sarvam_client
    if _sarvam_client is None:
        with _lock:
            if _sarvam_client is None:
                _sarvam_client = SarvamAI(api_subscription_key=SARVAM_API_KEY)
    return _sarvam_client


# ==========================================================
#  UTILITIES
# ==========================================================

@contextmanager
def temp_file(suffix=".png"):
    path = os.path.join(tempfile.gettempdir(), f"ocr_{uuid.uuid4().hex}{suffix}")
    try:
        yield path
    finally:
        try:
            if os.path.exists(path):
                os.remove(path)
        except Exception:
            pass

def retry(func, *args, retries=MAX_RETRIES, delay=RETRY_DELAY, **kwargs):
    """Retry with exponential backoff. Respects Gemini's suggested retryDelay."""
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            last_err = e
            if attempt < retries:
                err_str   = str(e)
                suggested = re.search(r"retryDelay.*?(\d+)s", err_str)
                wait      = int(suggested.group(1)) if suggested else delay * (2 ** (attempt - 1))
                wait      = max(1, min(wait, 60))
                print(f"    [Retry {attempt}/{retries}] {type(e).__name__} — retrying in {wait}s...")
                time.sleep(wait)
    raise last_err

def log(tag, msg):
    print(f"    -> [{tag}] {msg}")

def img_to_b64_part(img_bytes, mime="image/png"):
    """Convert image bytes to Gemini inline_data part dict."""
    return {"inline_data": {"mime_type": mime, "data": base64.b64encode(img_bytes).decode()}}


# ==========================================================
#  OPENCV PREPROCESSING
# ==========================================================

def preprocess(img_bytes: bytes) -> bytes:
    """Upscale 2x, denoise, CLAHE contrast, adaptive threshold, sharpen."""
    try:
        arr    = np.frombuffer(img_bytes, np.uint8)
        img    = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return img_bytes
        img    = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        gray   = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray   = cv2.fastNlMeansDenoising(gray, None, 30, 7, 21)
        clahe  = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        gray   = clahe.apply(gray)
        thresh = cv2.adaptiveThreshold(gray, 255,
                     cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 2)
        kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
        thresh = cv2.filter2D(thresh, -1, kernel)
        _, buf = cv2.imencode(".png", thresh)
        return buf.tobytes()
    except Exception as e:
        log("Preprocess", f"OpenCV failed ({e}) — using original")
        return img_bytes


# ==========================================================
#  SARVAM OCR
# ==========================================================

def sarvam_ocr(img_bytes: bytes, lang_code=DEFAULT_LANG_CODE) -> str:
    """Extract text from image bytes using Sarvam Document Intelligence."""
    with temp_file(".png") as img_path, temp_file(".zip") as zip_path:
        arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        cv2.imwrite(img_path, img)

        def _run():
            job = get_sarvam().document_intelligence.create_job(
                language=lang_code, output_format="md"
            )
            job.upload_file(img_path)
            job.start()
            job.wait_until_complete()
            return job

        job = retry(_run)
        job.download_output(zip_path)

        with zipfile.ZipFile(zip_path, "r") as z:
            for name in z.namelist():
                if name.endswith((".md", ".html", ".txt")):
                    return z.read(name).decode("utf-8").strip()
    return ""


# ==========================================================
#  GEMINI — LANGUAGE DETECTION
# ==========================================================

def detect_lang_from_image(img_bytes: bytes) -> tuple:
    """Gemini Vision identifies the language by looking at the image."""
    try:
        resp = retry(
            get_gemini().models.generate_content,
            model=GEMINI_MODEL,
            contents=[{"parts": [img_to_b64_part(img_bytes), {"text": LANG_DETECT_PROMPT}]}]
        )
        detected  = re.sub(r"[^a-z]", "", resp.text.strip().lower().split()[0])
        lang_code = LANG_CODE_MAP.get(detected, DEFAULT_LANG_CODE)
        lang_name = LANG_NAME_MAP.get(lang_code, DEFAULT_LANG_NAME)
        log("Language", f"Gemini Vision → {lang_name} ({lang_code})")
        return lang_code, lang_name
    except Exception as e:
        log("Language", f"Gemini Vision failed ({e}) — trying Sarvam /text-lid")
        return None, None

def detect_lang_from_text(text: str) -> tuple:
    """Sarvam /text-lid fallback — detects language from raw OCR text."""
    try:
        resp = requests.post(
            SARVAM_DETECT_URL,
            headers={"api-subscription-key": SARVAM_API_KEY, "Content-Type": "application/json"},
            json={"input": text[:800]},
            timeout=15,
        )
        resp.raise_for_status()
        lang_code = resp.json().get("language_code", DEFAULT_LANG_CODE)
        lang_name = LANG_NAME_MAP.get(lang_code, lang_code)
        log("Language", f"Sarvam /text-lid → {lang_name} ({lang_code})")
        return lang_code, lang_name
    except Exception as e:
        log("Language", f"Sarvam /text-lid failed ({e}) — defaulting to English")
        return DEFAULT_LANG_CODE, DEFAULT_LANG_NAME

def detect_language(img_bytes=None, text=None) -> tuple:
    """Try Gemini Vision first, fall back to Sarvam /text-lid."""
    if img_bytes is not None:
        lang_code, lang_name = detect_lang_from_image(img_bytes)
        if lang_code:
            return lang_code, lang_name
    if text:
        return detect_lang_from_text(text)
    return DEFAULT_LANG_CODE, DEFAULT_LANG_NAME


# ==========================================================
#  GEMINI — FIGURE DETECTION & SVG GENERATION
# ==========================================================

def detect_figures(img_bytes: bytes) -> list:
    """
    Ask Gemini Vision to look at the image and identify any figures/diagrams.
    Returns a list of figure dicts: [{id, type, description, position}, ...]
    Returns [] if no figures found or detection fails.
    """
    log("Figures", "Detecting figures/diagrams...")
    try:
        resp = retry(
            get_gemini().models.generate_content,
            model=GEMINI_MODEL,
            contents=[{"parts": [img_to_b64_part(img_bytes), {"text": FIGURE_DETECT_PROMPT}]}]
        )
        raw = resp.text.strip()
        # Strip markdown code fences if present
        raw = re.sub(r"```json|```", "", raw).strip()
        figures = json.loads(raw)
        if not isinstance(figures, list):
            return []
        log("Figures", f"Found {len(figures)} figure(s): {[f['type'] for f in figures]}")
        return figures
    except Exception as e:
        log("Figures", f"Detection failed ({e}) — no figures")
        return []

def generate_svg(fig: dict) -> str:
    """
    Ask Gemini to generate SVG code for a described figure.
    Returns SVG string, or a placeholder SVG on failure.
    """
    log("Figures", f"Generating SVG for: {fig['type']}")
    try:
        prompt = SVG_PROMPT.format(
            fig_type=fig["type"],
            fig_desc=fig["description"]
        )
        resp = retry(
            get_gemini().models.generate_content,
            model=GEMINI_MODEL,
            contents=prompt
        )
        svg = resp.text.strip()
        # Strip markdown if present
        svg = re.sub(r"```svg|```xml|```", "", svg).strip()
        # Validate it starts with <svg
        if not svg.lower().startswith("<svg"):
            idx = svg.lower().find("<svg")
            if idx != -1:
                svg = svg[idx:]
            else:
                raise ValueError("No SVG tag found in response")
        return svg
    except Exception as e:
        log("Figures", f"SVG generation failed ({e}) — using placeholder")
        return f'''<svg viewBox="0 0 400 100" xmlns="http://www.w3.org/2000/svg">
  <rect width="400" height="100" fill="#f8f8f8" stroke="#ccc" stroke-width="1"/>
  <text x="200" y="45" text-anchor="middle" font-family="Arial" font-size="14" fill="#999">
    [{fig["type"]}]
  </text>
  <text x="200" y="70" text-anchor="middle" font-family="Arial" font-size="11" fill="#bbb">
    SVG generation failed
  </text>
</svg>'''


# ==========================================================
#  GEMINI — TEXT ENHANCEMENT
# ==========================================================

def gemini_call(system: str, user: str) -> str:
    resp = retry(
        get_gemini().models.generate_content,
        model=GEMINI_MODEL,
        contents=f"{system}\n\n{user}"
    )
    return resp.text.strip()

def enhance_dual(raw1: str, raw2: str, doc_type: str, lang_name: str) -> str:
    log("Gemini", f"Merging dual OCR | {doc_type} | {lang_name}")
    return gemini_call(
        MERGE_SYSTEM,
        MERGE_USER.format(doc_type=doc_type, language=lang_name, raw1=raw1, raw2=raw2)
    )

def enhance_single(raw_text: str, doc_type: str, lang_name: str) -> str:
    if not raw_text.strip():
        return "[No text extracted]"
    log("Gemini", f"Enhancing | {doc_type} | {lang_name}")
    return gemini_call(
        ENHANCE_SYSTEM,
        ENHANCE_USER.format(doc_type=doc_type, language=lang_name, raw_text=raw_text)
    )

def enhance_excel(raw_text: str, filename: str) -> str:
    if not raw_text.strip():
        return "[No data found]"
    log("Gemini", f"Formatting: {filename}")
    return gemini_call(EXCEL_SYSTEM, EXCEL_USER.format(filename=filename, raw_text=raw_text))


# ==========================================================
#  HTML OUTPUT BUILDER
# ==========================================================

def build_html(filename: str, text: str, figures: list, svgs: list) -> str:
    """
    Build a clean HTML file containing:
      - Extracted and cleaned text
      - SVG recreations of all detected figures
    """
    # Convert plain text to HTML paragraphs
    text_html = ""
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            text_html += "<br>\n"
        elif line.startswith("# "):
            text_html += f"<h2>{line[2:]}</h2>\n"
        elif line.startswith("## "):
            text_html += f"<h3>{line[3:]}</h3>\n"
        elif line.startswith("- ") or line.startswith("* "):
            text_html += f"<li>{line[2:]}</li>\n"
        else:
            text_html += f"<p>{line}</p>\n"

    # Build figures section
    figures_html = ""
    if svgs:
        figures_html = "<h2 style='margin-top:40px;'>📐 Figures & Diagrams</h2>\n"
        for fig, svg in zip(figures, svgs):
            figures_html += f"""
<div class="figure-box">
  <div class="figure-label">Figure {fig['id']} — {fig['type'].replace('_', ' ').title()}</div>
  <div class="figure-desc">{fig['description']}</div>
  <div class="figure-svg">{svg}</div>
</div>
"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>OCR Output — {filename}</title>
  <style>
    body {{
      font-family: 'Segoe UI', Arial, sans-serif;
      max-width: 900px;
      margin: 40px auto;
      padding: 0 24px;
      color: #222;
      background: #fafafa;
      line-height: 1.7;
    }}
    header {{
      background: #1a1a2e;
      color: white;
      padding: 20px 28px;
      border-radius: 8px;
      margin-bottom: 32px;
    }}
    header h1 {{ margin: 0; font-size: 1.4em; }}
    header p  {{ margin: 6px 0 0; font-size: 0.85em; opacity: 0.7; }}
    h2 {{ color: #1a1a2e; border-bottom: 2px solid #e0e0e0; padding-bottom: 6px; }}
    h3 {{ color: #333; }}
    p  {{ margin: 6px 0; }}
    li {{ margin: 4px 0; }}
    .text-box {{
      background: white;
      border: 1px solid #e0e0e0;
      border-radius: 8px;
      padding: 24px 28px;
      margin-bottom: 32px;
      box-shadow: 0 1px 4px rgba(0,0,0,0.05);
    }}
    .figure-box {{
      background: white;
      border: 1px solid #d0d8e8;
      border-radius: 8px;
      padding: 20px 24px;
      margin-bottom: 24px;
      box-shadow: 0 1px 4px rgba(0,0,0,0.05);
    }}
    .figure-label {{
      font-weight: bold;
      font-size: 1em;
      color: #1a1a2e;
      margin-bottom: 6px;
    }}
    .figure-desc {{
      font-size: 0.88em;
      color: #666;
      margin-bottom: 16px;
      font-style: italic;
    }}
    .figure-svg {{
      display: flex;
      justify-content: center;
      padding: 12px 0;
    }}
    .figure-svg svg {{
      max-width: 100%;
      height: auto;
      border: 1px solid #eee;
      border-radius: 4px;
      background: #fff;
    }}
    footer {{
      text-align: center;
      font-size: 0.8em;
      color: #aaa;
      margin-top: 48px;
      padding-top: 16px;
      border-top: 1px solid #eee;
    }}
  </style>
</head>
<body>

<header>
  <h1>📄 OCR Output</h1>
  <p>Source: {filename} &nbsp;|&nbsp; Engine: Sarvam OCR + Gemini {GEMINI_MODEL}</p>
</header>

<h2>📝 Extracted Text</h2>
<div class="text-box">
{text_html}
</div>

{figures_html}

<footer>Generated by Sarvam + Gemini OCR Pipeline</footer>

</body>
</html>"""


# ==========================================================
#  FULL IMAGE PIPELINE
# ==========================================================

def process_image_bytes(img_bytes: bytes, doc_type: str) -> tuple:
    """
    Full pipeline. Returns (text, figures, svgs).
      Pass 1: Sarvam OCR (en-IN)           — for language detection fallback
      Detect: Gemini Vision → language
      Pass 2: Sarvam OCR (correct language) — raw image
      Pass 3: OpenCV + Sarvam OCR           — preprocessed image
      Detect: Gemini Vision → figures/diagrams
      Merge : Gemini merges Pass 2 + Pass 3
      SVG   : Gemini generates SVG per figure
    """
    # Pass 1
    log("Pipeline", "Pass 1: Initial OCR...")
    raw_en = sarvam_ocr(img_bytes, "en-IN")

    # Language detection
    lang_code, lang_name = detect_language(img_bytes=img_bytes, text=raw_en)

    # Pass 2
    if lang_code != "en-IN":
        log("Pipeline", f"Pass 2: Re-OCR with {lang_name}...")
        raw1 = sarvam_ocr(img_bytes, lang_code)
    else:
        raw1 = raw_en
        log("Pipeline", "Pass 2: English — skipping re-OCR")

    # Pass 3
    log("Pipeline", "Pass 3: OpenCV preprocess + OCR...")
    raw2 = sarvam_ocr(preprocess(img_bytes), lang_code)

    # Figure detection (runs in parallel with text merge)
    log("Pipeline", "Detecting figures...")
    figures = detect_figures(img_bytes)

    # Text merge
    text = enhance_dual(raw1, raw2, doc_type, lang_name)

    # Generate SVG for each figure
    svgs = []
    for fig in figures:
        svgs.append(generate_svg(fig))

    return text, figures, svgs


# ==========================================================
#  FILE HANDLERS
# ==========================================================

def handle_image(file_path, doc_type):
    with open(file_path, "rb") as f:
        img_bytes = f.read()
    text, figures, svgs = process_image_bytes(img_bytes, doc_type)
    return text, figures, svgs


def _pdf_page_worker(args):
    idx, img_bytes, doc_type, total = args
    print(f"    -> [PDF] Page {idx+1}/{total}")
    text, figures, svgs = process_image_bytes(img_bytes, doc_type)
    return idx, text, figures, svgs


def handle_pdf(file_path, doc_type):
    doc   = fitz.open(file_path)
    total = len(doc)
    log("PDF", f"{total} page(s) | workers: {min(PDF_MAX_WORKERS, total)}")
    pages = [page.get_pixmap(matrix=fitz.Matrix(PDF_ZOOM, PDF_ZOOM)).tobytes("png") for page in doc]
    doc.close()

    all_text    = {}
    all_figures = {}
    all_svgs    = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=PDF_MAX_WORKERS) as ex:
        futures = {ex.submit(_pdf_page_worker, (i, b, doc_type, total)): i for i, b in enumerate(pages)}
        for fut in concurrent.futures.as_completed(futures):
            try:
                idx, text, figures, svgs = fut.result()
            except Exception as e:
                idx     = futures[fut]
                text    = f"PAGE {idx+1} ERROR: {e}"
                figures = []
                svgs    = []
            all_text[idx]    = text
            all_figures[idx] = figures
            all_svgs[idx]    = svgs

    combined_text    = "\n\n".join(f"## Page {i+1}\n{all_text[i]}"    for i in sorted(all_text))
    combined_figures = [f for i in sorted(all_figures) for f in all_figures[i]]
    combined_svgs    = [s for i in sorted(all_svgs)    for s in all_svgs[i]]
    return combined_text, combined_figures, combined_svgs


def handle_docx(file_path, doc_type):
    document = docx.Document(file_path)
    raw      = "\n".join(p.text for p in document.paragraphs if p.text.strip())
    if not raw.strip():
        return "[No readable text — DOCX may be image-based]", [], []
    _, lang_name = detect_language(text=raw)
    return enhance_single(raw, doc_type, lang_name), [], []


def handle_txt(file_path, doc_type):
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read()
    _, lang_name = detect_language(text=raw)
    return enhance_single(raw, doc_type, lang_name), [], []


def _read_xlsx(file_path):
    wb    = openpyxl.load_workbook(file_path, data_only=True, read_only=True)
    parts = []
    for name in wb.sheetnames:
        ws   = wb[name]
        rows = []
        for row in ws.iter_rows(values_only=True):
            vals = [str(v).strip() if v is not None else "" for v in row]
            if any(vals):
                rows.append(" | ".join(v or "[empty]" for v in vals))
            if len(rows) >= MAX_EXCEL_ROWS:
                rows.append(f"... [truncated at {MAX_EXCEL_ROWS} rows]")
                break
        parts.append(f"\n=== SHEET: {name} ===\n" + ("\n".join(rows) if rows else "[Empty]"))
    wb.close()
    return "\n\n".join(parts)


def _read_xls(file_path):
    try:
        import xlrd
    except ImportError:
        return "[ERROR] Run: pip install xlrd"
    wb    = xlrd.open_workbook(file_path)
    parts = []
    for name in wb.sheet_names():
        sheet = wb.sheet_by_name(name)
        rows  = []
        for ri in range(min(sheet.nrows, MAX_EXCEL_ROWS)):
            vals = [str(sheet.cell(ri, ci).value).strip() or "[empty]" for ci in range(sheet.ncols)]
            rows.append(" | ".join(vals))
        if sheet.nrows > MAX_EXCEL_ROWS:
            rows.append(f"... [truncated at {MAX_EXCEL_ROWS} rows]")
        parts.append(f"\n=== SHEET: {name} ===\n" + ("\n".join(rows) if rows else "[Empty]"))
    return "\n\n".join(parts)


def handle_excel(file_path, doc_type):
    log("Excel", f"Reading: {Path(file_path).name}")
    raw = _read_xlsx(file_path) if file_path.endswith(".xlsx") else _read_xls(file_path)
    return (enhance_excel(raw, Path(file_path).name) if raw.strip() else "[No data]"), [], []


def handle_csv(file_path, doc_type):
    log("CSV", f"Reading: {Path(file_path).name}")
    rows = []
    for enc in ["utf-8", "utf-8-sig", "latin-1", "cp1252"]:
        try:
            with open(file_path, "r", encoding=enc, newline="") as f:
                for row in csv.reader(f):
                    rows.append(" | ".join(c.strip() or "[empty]" for c in row))
                    if len(rows) >= MAX_EXCEL_ROWS:
                        break
            break
        except (UnicodeDecodeError, Exception):
            continue
    if not rows:
        return "[Could not read CSV]", [], []
    raw = f"=== CSV: {Path(file_path).name} ===\n" + "\n".join(rows)
    return enhance_excel(raw, Path(file_path).name), [], []


# ==========================================================
#  ROUTING
# ==========================================================

_HANDLERS = [
    (IMAGE_EXTS, handle_image),
    (PDF_EXT,    handle_pdf),
    (DOCX_EXT,   handle_docx),
    (TEXT_EXT,   handle_txt),
    (EXCEL_EXT,  handle_excel),
    (CSV_EXT,    handle_csv),
]

def _infer_doc_type(filename):
    name = Path(filename).stem.lower()
    if any(k in name for k in ["handwrit", "handnote", "hand", "note", "notes", "hw"]):
        return "handwritten"
    if any(k in name for k in ["scan", "scanned", "fax", "xerox"]):
        return "scanned"
    return "document"


# ==========================================================
#  MAIN FUNCTION
# ==========================================================

def process_file(file_path, doc_type="auto", output_path=None):
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext      = path.suffix.lower()
    doc_type = _infer_doc_type(file_path) if doc_type == "auto" else doc_type

    # Output is now .html
    if output_path is None:
        output_path = str(path.parent / f"{path.stem}_output.html")

    print(f"\n{'='*55}")
    print(f"  FILE   : {path.name}")
    print(f"  FORMAT : {ext.upper()}")
    print(f"  TYPE   : {doc_type.upper()}")
    print(f"  OUTPUT : {output_path}")
    print(f"  OCR    : Sarvam Document Intelligence (x2)")
    print(f"  AI     : Gemini {GEMINI_MODEL}")
    print(f"{'='*55}")

    start   = time.time()
    handler = next((h for exts, h in _HANDLERS if ext in exts), None)

    if handler is None:
        raise ValueError(f"Unsupported format '{ext}'. Supported: {sorted(ALL_EXTS)}")

    text, figures, svgs = handler(file_path, doc_type)

    # Build HTML output
    html = build_html(path.name, text, figures, svgs)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    elapsed = time.time() - start
    print(f"\n  Done in {elapsed:.1f}s")
    print(f"  Saved      : {output_path}")
    print(f"  Text chars : {len(text):,}")
    print(f"  Figures    : {len(figures)}")
    print(f"\n  Open {output_path} in your browser to view the result.")
    print(f"{'─'*55}\n")
    return text


# ==========================================================
#  BATCH PROCESSING
# ==========================================================

def process_folder(folder_path, doc_type="auto", output_folder=None, max_workers=2):
    folder = Path(folder_path)
    files  = sorted(f for f in folder.iterdir() if f.suffix.lower() in ALL_EXTS)
    if not files:
        print(f"No supported files in: {folder_path}")
        return {}

    out_dir = Path(output_folder) if output_folder else folder / "ocr_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nBatch: {len(files)} file(s) | output: {out_dir}")

    results    = {}
    start_time = time.time()
    lock       = threading.Lock()
    done       = [0]

    def _one(f):
        out = str(out_dir / f"{f.stem}_output.html")
        try:
            text   = process_file(str(f), doc_type=doc_type, output_path=out)
            result = {"status": "success", "output": out, "chars": len(text)}
        except Exception as e:
            print(f"  ERROR [{f.name}]: {e}")
            result = {"status": "failed", "error": str(e)}
        with lock:
            results[f.name] = result
            done[0] += 1
            elapsed = time.time() - start_time
            eta     = (len(files) - done[0]) * (elapsed / done[0])
            print(f"  [{done[0]}/{len(files)}] Elapsed: {elapsed:.0f}s | ETA: {eta:.0f}s")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        ex.map(_one, files)

    summary = str(out_dir / "batch_summary.json")
    with open(summary, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    ok = sum(1 for v in results.values() if v["status"] == "success")
    print(f"\n  Batch done! {ok}/{len(files)} OK | {time.time()-start_time:.1f}s total")
    return results


# ==========================================================
#  ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    """
    Usage:
      python sarvam_ocr.py photo.jpg
      python sarvam_ocr.py notes.jpg handwritten
      python sarvam_ocr.py report.pdf scanned
      python sarvam_ocr.py data.xlsx
      python sarvam_ocr.py my_folder/
    """
    if len(sys.argv) > 1:
        target   = sys.argv[1]
        dtype    = sys.argv[2] if len(sys.argv) > 2 else "auto"
        out_file = sys.argv[3] if len(sys.argv) > 3 else None
        if Path(target).is_dir():
            process_folder(target, doc_type=dtype, output_folder=out_file)
        else:
            process_file(target, doc_type=dtype, output_path=out_file)
    else:
        # ── Set your file path here ──────────────────────────
        input_file  = r"C:\Users\deshp\Downloads\1000270294.jpg"
        output_file = None   # auto: saves as {filename}_output.html
        doc_type    = "auto"

        process_file(input_file, doc_type=doc_type, output_path=output_file)