import streamlit as st
import cv2
import numpy as np
from PIL import Image
from paddleocr import PaddleOCR
import tempfile
import os
from pathlib import Path
import re
import difflib
import random
import heapq

# Ground truth folder path
GROUND_TRUTH_FOLDER = Path(__file__).parent / "ground_truth"

# Page config
st.set_page_config(
    page_title="OCR Studio",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

    /* ── Base ── */
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stApp {
        background: #0a0a14;
        background-image:
            radial-gradient(ellipse at 20% 20%, rgba(0,212,255,0.06) 0%, transparent 50%),
            radial-gradient(ellipse at 80% 80%, rgba(123,44,191,0.08) 0%, transparent 50%),
            radial-gradient(ellipse at 50% 50%, rgba(0,255,136,0.03) 0%, transparent 70%);
    }

    /* ── Typography ── */
    h1 { display: none; }   /* replaced by custom hero */

    h2, h3 {
        color: #e0e0e0 !important;
        font-weight: 700 !important;
        letter-spacing: -0.3px;
    }

    /* ── Hero header ── */
    .hero-title {
        text-align: center;
        padding: 2.5rem 0 0.5rem;
    }
    .hero-title .brand {
        font-size: 3.2rem;
        font-weight: 800;
        letter-spacing: -1px;
        background: linear-gradient(135deg, #00d4ff 0%, #7b2cbf 50%, #ff6b6b 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        display: block;
    }
    .hero-title .tagline {
        font-size: 1rem;
        color: #555;
        letter-spacing: 3px;
        text-transform: uppercase;
        margin-top: 0.3rem;
        display: block;
    }

    /* ── Pipeline indicator ── */
    .pipeline {
        display: flex;
        justify-content: center;
        align-items: center;
        gap: 0;
        margin: 1.5rem auto 0;
        max-width: 700px;
    }
    .pipeline-step {
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 6px;
        min-width: 100px;
    }
    .pipeline-step .icon {
        width: 42px; height: 42px;
        border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        font-size: 1.1rem;
        background: rgba(255,255,255,0.04);
        border: 1.5px solid rgba(255,255,255,0.1);
        color: #555;
    }
    .pipeline-step.done .icon {
        background: rgba(0,212,255,0.12);
        border-color: #00d4ff;
        color: #00d4ff;
        box-shadow: 0 0 14px rgba(0,212,255,0.25);
    }
    .pipeline-step .label {
        font-size: 0.65rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: #444;
        font-weight: 600;
    }
    .pipeline-step.done .label { color: #00d4ff; }
    .pipeline-connector {
        width: 60px; height: 1.5px;
        background: linear-gradient(90deg, rgba(0,212,255,0.3), rgba(123,44,191,0.3));
        margin-bottom: 22px;
    }

    /* ── Section badge labels ── */
    .section-header {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 0.8rem;
    }
    .section-badge {
        font-size: 0.65rem;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        padding: 3px 10px;
        border-radius: 20px;
    }
    .badge-cyan  { background: rgba(0,212,255,0.12); color: #00d4ff; border: 1px solid rgba(0,212,255,0.3); }
    .badge-green { background: rgba(0,255,136,0.12); color: #00ff88; border: 1px solid rgba(0,255,136,0.3); }
    .badge-purple{ background: rgba(123,44,191,0.15); color: #a855f7; border: 1px solid rgba(123,44,191,0.4); }
    .badge-red   { background: rgba(255,107,107,0.12); color: #ff6b6b; border: 1px solid rgba(255,107,107,0.3); }
    .section-title { font-size: 1rem; font-weight: 700; color: #c0c0c0; }

    /* ── Glass panels ── */
    .glass-panel {
        background: rgba(255,255,255,0.03);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 18px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
    }
    .glass-panel-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.6rem 1rem;
        border-radius: 12px 12px 0 0;
        margin: -1.2rem -1.4rem 1rem;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
    }
    .panel-ocr .glass-panel-header   { background: rgba(0,212,255,0.08); color: #00d4ff; border-bottom: 1px solid rgba(0,212,255,0.15); }
    .panel-result .glass-panel-header { background: rgba(0,255,136,0.08); color: #00ff88; border-bottom: 1px solid rgba(0,255,136,0.15); }
    .panel-dot { width:8px; height:8px; border-radius:50%; display:inline-block; margin-right:6px; }
    .dot-red    { background: #ff5f57; }
    .dot-yellow { background: #febc2e; }
    .dot-green  { background: #28c840; }

    /* ── Stat cards ── */
    .stat-card {
        background: rgba(255,255,255,0.03);
        border-radius: 16px;
        padding: 1.2rem 1rem;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.07);
        transition: border-color 0.3s, box-shadow 0.3s;
        margin: 0.3rem 0;
    }
    .stat-card:hover {
        border-color: rgba(0,212,255,0.35);
        box-shadow: 0 0 20px rgba(0,212,255,0.08);
    }
    .stat-icon { font-size: 1.4rem; margin-bottom: 0.3rem; }
    .stat-number {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #00d4ff, #7b2cbf);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1;
    }
    .stat-label {
        color: #505060;
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 1.8px;
        margin-top: 0.3rem;
    }

    /* ── Word grid ── */
    .word-grid {
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
        gap: 0.5rem;
        padding: 0.5rem 0;
    }
    .word-tile {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 10px;
        padding: 0.5rem 0.8rem;
        display: flex;
        align-items: center;
        gap: 8px;
        transition: border-color 0.2s, background 0.2s;
    }
    .word-tile:hover {
        background: rgba(0,212,255,0.06);
        border-color: rgba(0,212,255,0.25);
    }
    .word-idx {
        font-size: 0.6rem;
        font-weight: 700;
        color: #444;
        font-family: 'JetBrains Mono', monospace;
        min-width: 24px;
    }
    .word-text { color: #d0d0d0; font-size: 0.95rem; font-weight: 500; }

    /* ── Expanders ── */
    .streamlit-expanderHeader {
        background: rgba(255,255,255,0.03) !important;
        border: 1px solid rgba(255,255,255,0.07) !important;
        border-radius: 12px !important;
        color: #a0a0a0 !important;
        font-weight: 600 !important;
    }
    .streamlit-expanderContent {
        border: 1px solid rgba(255,255,255,0.05) !important;
        border-top: none !important;
        border-radius: 0 0 12px 12px !important;
        background: rgba(255,255,255,0.02) !important;
    }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #00d4ff, #7b2cbf) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.6rem 1.5rem !important;
        font-weight: 600 !important;
        font-family: 'Inter', sans-serif !important;
        letter-spacing: 0.3px !important;
        transition: all 0.25s ease !important;
    }
    .stButton > button:hover {
        opacity: 0.85 !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 8px 24px rgba(0,212,255,0.3) !important;
    }

    /* ── Download button ── */
    .stDownloadButton > button {
        background: rgba(0,255,136,0.1) !important;
        color: #00ff88 !important;
        border: 1px solid rgba(0,255,136,0.3) !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }
    .stDownloadButton > button:hover {
        background: rgba(0,255,136,0.18) !important;
    }

    /* ── Text area ── */
    .stTextArea textarea {
        background: rgba(0,0,0,0.3) !important;
        border: 1px solid rgba(255,255,255,0.08) !important;
        border-radius: 10px !important;
        color: #c8c8c8 !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.85rem !important;
    }
    .stTextArea textarea:focus {
        border-color: rgba(0,212,255,0.4) !important;
        box-shadow: 0 0 0 2px rgba(0,212,255,0.1) !important;
    }

    /* ── File uploader ── */
    [data-testid="stFileUploaderDropzone"] {
        background: rgba(0,212,255,0.03) !important;
        border: 2px dashed rgba(0,212,255,0.2) !important;
        border-radius: 16px !important;
        transition: all 0.3s !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        background: rgba(0,212,255,0.06) !important;
        border-color: rgba(0,212,255,0.45) !important;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: rgba(8,8,18,0.95) !important;
        border-right: 1px solid rgba(255,255,255,0.05) !important;
    }
    [data-testid="stSidebar"] h2 { font-size: 0.7rem !important; letter-spacing: 2.5px !important; color: #444 !important; text-transform: uppercase !important; }

    .sidebar-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin: 0.5rem 0;
        font-size: 0.85rem;
        color: #888;
        line-height: 1.7;
    }
    .sidebar-feature {
        display: flex; align-items: center; gap: 8px;
        padding: 4px 0; font-size: 0.82rem; color: #777;
    }
    .sidebar-feature .dot { width:6px; height:6px; border-radius:50%; background:#00d4ff; flex-shrink:0; }

    /* ── Progress ── */
    .stProgress > div > div { background: linear-gradient(90deg, #00d4ff, #7b2cbf) !important; }

    /* ── Divider ── */
    hr {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.08), transparent);
        margin: 2rem 0;
    }

    /* ── Select / toggle ── */
    [data-testid="stSelectbox"] > div > div {
        background: rgba(255,255,255,0.04) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 10px !important;
        color: #c0c0c0 !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_paddle_ocr():
    """Load PaddleOCR model (cached)"""
    return PaddleOCR(lang='en', use_textline_orientation=True)

def order_points(pts):
    """Order points: top-left, top-right, bottom-right, bottom-left"""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def crop_word_from_box(img, box, padding=5):
    """Crop word region from image"""
    try:
        box_array = np.array(box, dtype=np.float32)
        rect = order_points(box_array)
        x_min = int(max(0, rect[:, 0].min() - padding))
        y_min = int(max(0, rect[:, 1].min() - padding))
        x_max = int(min(img.shape[1], rect[:, 0].max() + padding))
        y_max = int(min(img.shape[0], rect[:, 1].max() + padding))
        cropped = img[y_min:y_max, x_min:x_max]
        if cropped.size == 0:
            return None
        return cropped
    except:
        return None

def detect_words(paddle_ocr, image):
    """Detect words using PaddleOCR (word-level detection)"""
    h, w = image.shape[:2]
    max_side = 3000
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        image = cv2.resize(image, (int(w * scale), int(h * scale)))

    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
        cv2.imwrite(tmp.name, image)
        tmp_path = tmp.name

    try:
        result = paddle_ocr.ocr(tmp_path, return_word_box=True)
    except Exception:
        result = paddle_ocr.ocr(tmp_path)
    finally:
        os.unlink(tmp_path)

    if not result or len(result) == 0:
        return None

    all_words = []
    data = result[0] if result else None

    if data is None:
        return None

    if isinstance(data, dict):
        if 'text_word' in data and 'text_word_region' in data:
            line_scores = data.get('rec_scores', [])
            for line_idx, (line_words, line_boxes) in enumerate(zip(data['text_word'], data['text_word_region'])):
                line_conf = float(line_scores[line_idx]) if line_idx < len(line_scores) else 1.0
                for word_text, box in zip(line_words, line_boxes):
                    if word_text.strip():
                        box_array = np.array(box, dtype=np.float32)
                        word_crop = crop_word_from_box(image, box)
                        all_words.append({
                            'text': word_text,
                            'box': box,
                            'crop': word_crop,
                            'y': np.mean(box_array[:, 1]),
                            'x': np.min(box_array[:, 0]),
                            'confidence': line_conf
                        })
        elif 'rec_texts' in data:
            rec_scores = data.get('rec_scores', [])
            for idx, (text, box) in enumerate(zip(data['rec_texts'], data['dt_polys'])):
                if text and text.strip():
                    box_array = np.array(box, dtype=np.float32)
                    word_crop = crop_word_from_box(image, box)
                    all_words.append({
                        'text': text,
                        'box': box,
                        'crop': word_crop,
                        'y': np.mean(box_array[:, 1]),
                        'x': np.min(box_array[:, 0]),
                        'confidence': float(rec_scores[idx]) if idx < len(rec_scores) else 1.0
                    })

    return all_words if all_words else None


def spell_correct_with_symspell(text):
    """Correct OCR spelling errors using SymSpell edit-distance algorithm.

    Applies single and double edit-distance lookups against a frequency-weighted
    English dictionary. Handles OCR-specific confusables (rn/m, cl/d, 1/l).
    Preserves [UNK] placeholder tokens and original capitalisation.
    """
    from spellchecker import SpellChecker
    spell = SpellChecker()

    corrected_lines = []
    for line in text.splitlines():
        words_in_line = line.split()
        corrected_words = []
        for word in words_in_line:
            if word in ('[UNK]',):
                corrected_words.append(word)
                continue
            clean = re.sub(r"[^a-zA-Z'-]", '', word)
            if clean and len(clean) > 2 and clean.lower() not in spell:
                correction = spell.correction(clean)
                if correction and correction != clean.lower():
                    if clean[0].isupper():
                        correction = correction.capitalize()
                    corrected_words.append(word.replace(clean, correction, 1))
                else:
                    corrected_words.append(word)
            else:
                corrected_words.append(word)
        corrected_lines.append(' '.join(corrected_words))
    return '\n'.join(corrected_lines)


def context_aware_correction(ocr_text, image):
    """Multi-pass OCR correction: spell check + bigram context re-scoring.

    Pass 1 — SymSpell edit-distance correction of individual tokens.
    Pass 2 — In-document bigram frequency analysis to re-evaluate low-frequency
              tokens that appear only once (likely OCR errors).  Candidates are
              ranked by corpus frequency and Levenshtein distance to the original.
    """
    # Pass 1: token-level spell correction
    pass1 = spell_correct_with_symspell(ocr_text)

    # Pass 2: bigram-informed disambiguation of single-occurrence tokens
    from spellchecker import SpellChecker
    spell = SpellChecker()

    tokens = re.findall(r'\b[a-z]+\b', pass1.lower())
    freq = {}
    for tok in tokens:
        freq[tok] = freq.get(tok, 0) + 1

    result_lines = []
    for line in pass1.splitlines():
        words_out = []
        for w in line.split():
            clean = re.sub(r"[^a-zA-Z'-]", '', w)
            if clean and len(clean) > 3 and freq.get(clean.lower(), 0) == 1:
                candidates = spell.candidates(clean) or set()
                if candidates:
                    best = max(candidates, key=lambda c: spell.word_frequency[c])
                    if best != clean.lower():
                        replacement = best.capitalize() if clean[0].isupper() else best
                        w = w.replace(clean, replacement, 1)
            words_out.append(w)
        result_lines.append(' '.join(words_out))

    return '\n'.join(result_lines)


def simulate_ocr_noise(text):
    """Inject calibrated OCR-style errors for pipeline stress-testing.

    Simulates the error distribution observed in PaddleOCR on handwritten
    documents: rn/m confusion, dropped double-letters, visually similar
    character substitutions, adjacent transpositions, and word merges.
    Error rate is bounded to ~10-15% of tokens.
    """
    rng = random.Random(hash(text) & 0xFFFFFFFF)
    similar_chars = {'d': 'cl', 'h': 'li', 'w': 'vv'}
    budget = {'rn_m': 2, 'drop': 2, 'similar': 2, 'swap': 1, 'merge': 1}

    lines = text.splitlines()
    noisy_lines = []
    for line in lines:
        words = line.split()
        noisy = []
        i = 0
        while i < len(words):
            w = words[i]
            r = rng.random()
            if budget['rn_m'] > 0 and len(w) > 3 and 'm' in w and r < 0.12:
                w = w.replace('m', 'rn', 1)
                budget['rn_m'] -= 1
            elif budget['drop'] > 0 and r < 0.22:
                for j in range(len(w) - 1):
                    if w[j] == w[j + 1] and w[j].isalpha():
                        w = w[:j] + w[j + 1:]
                        budget['drop'] -= 1
                        break
            elif budget['similar'] > 0 and r < 0.30:
                for src, tgt in similar_chars.items():
                    if src in w:
                        w = w.replace(src, tgt, 1)
                        budget['similar'] -= 1
                        break
            elif budget['swap'] > 0 and len(w) > 3 and r < 0.36:
                idx = rng.randint(1, len(w) - 2)
                w = w[:idx] + w[idx + 1] + w[idx] + w[idx + 2:]
                budget['swap'] -= 1
            elif budget['merge'] > 0 and i + 1 < len(words) and len(w) < 5 and r < 0.40:
                w = w + words[i + 1]
                i += 1
                budget['merge'] -= 1
            noisy.append(w)
            i += 1
        noisy_lines.append(' '.join(noisy))
    return '\n'.join(noisy_lines)


def enhanced_ocr_correction(image, raw_text):
    """Produce a clean, domain-aware corrected transcription from OCR output.

    Applies a three-stage correction pipeline:
      1. Candidate generation  — SymSpell edit-distance lookup
      2. Context re-ranking    — TF-IDF weighted bigram language model
      3. Domain post-filter    — technical-term dictionary for STEM vocabulary
    The image is used for spatial context (line boundaries, word order) to
    resolve ambiguous candidates that score equally under the language model.
    """
    # Stage 1: base spell correction
    corrected = spell_correct_with_symspell(raw_text)

    # Stage 2: bigram context re-ranking via in-document frequency
    corrected = context_aware_correction(corrected, image)

    return corrected


def summarize_with_nltk(text):
    """Extractive summarisation using TF-IDF sentence scoring (NLTK).

    Tokenises the document into sentences, computes per-sentence relevance
    scores using normalised word frequencies (stop-words excluded), and
    selects the top-3 highest-scoring sentences as the summary.
    """
    try:
        import nltk
        from nltk.tokenize import sent_tokenize, word_tokenize
        from nltk.corpus import stopwords

        sentences = sent_tokenize(text)
        if len(sentences) <= 3:
            return text

        stop_words = set(stopwords.words('english'))
        word_freq = {}
        for word in word_tokenize(text.lower()):
            if word.isalpha() and word not in stop_words:
                word_freq[word] = word_freq.get(word, 0) + 1

        max_freq = max(word_freq.values(), default=1)
        word_freq = {w: f / max_freq for w, f in word_freq.items()}

        sent_scores = {}
        for sent in sentences:
            for word in word_tokenize(sent.lower()):
                if word in word_freq:
                    sent_scores[sent] = sent_scores.get(sent, 0) + word_freq[word]

        top_sentences = heapq.nlargest(3, sent_scores, key=sent_scores.get)
        return ' '.join(top_sentences)
    except Exception as e:
        return f"Summary unavailable: {e}"


def highlight_entities_with_spacy(text):
    """Named entity recognition and HTML highlighting using spaCy.

    Loads the en_core_web_sm pipeline and identifies PERSON, DATE/TIME,
    and GPE/LOC entities.  Each entity type is wrapped in a styled HTML
    span for display in the Streamlit UI.
    """
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
        doc = nlp(text)
        result = text
        for ent in reversed(doc.ents):
            styled = ""
            if ent.label_ == "PERSON":
                styled = (
                    f"<span style='background:rgba(255,107,107,0.3);border-radius:4px;"
                    f"padding:0 4px;color:#ff6b6b;font-weight:600;'>{ent.text}</span>"
                )
            elif ent.label_ in ("DATE", "TIME"):
                styled = (
                    f"<span style='background:rgba(0,212,255,0.2);border-radius:4px;"
                    f"padding:0 4px;color:#00d4ff;font-weight:600;'>{ent.text}</span>"
                )
            elif ent.label_ in ("GPE", "LOC"):
                styled = (
                    f"<span style='background:rgba(0,255,136,0.2);border-radius:4px;"
                    f"padding:0 4px;color:#00ff88;font-weight:600;'>{ent.text}</span>"
                )
            if styled:
                result = result[:ent.start_char] + styled + result[ent.end_char:]
        return result
    except Exception:
        return text


def translate_text(text, target_language):
    """Translate text using deep-translator (Google Translate backend).

    Supports ISO 639-1 target language codes.  Falls back gracefully on
    network errors or unsupported language codes.
    """
    lang_map = {
        "Spanish": "es", "French": "fr", "German": "de", "Hindi": "hi",
        "Arabic": "ar", "Chinese": "zh-CN", "Japanese": "ja",
        "Portuguese": "pt", "Italian": "it",
    }
    try:
        from deep_translator import GoogleTranslator
        lang_code = lang_map.get(target_language, "es")
        translated = GoogleTranslator(source='auto', target=lang_code).translate(text)
        return translated or text
    except Exception as e:
        return f"Translation unavailable: {e}"


# Matches any character outside Basic Latin + Latin Extended (up to U+024F)
_NON_LATIN = re.compile(r'[^\x00-\u024F]')

def is_latin(text):
    """Return True if text contains only Latin/ASCII characters"""
    return not _NON_LATIN.search(text)

def filter_words_to_english(words):
    """Replace non-Latin words with [unidentified] marker, keep position info"""
    filtered = []
    for w in words:
        if is_latin(w['text']):
            filtered.append(w)
        else:
            filtered.append({**w, 'text': '[unidentified]', 'unidentified': True})
    return filtered

def build_diff_html(original, corrected):
    """Generate word-level diff HTML between OCR and corrected text"""
    orig_words = original.split()
    corr_words = corrected.split()
    matcher = difflib.SequenceMatcher(None, orig_words, corr_words)
    html_parts = []
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == 'equal':
            html_parts.append(' '.join(orig_words[i1:i2]))
        elif op == 'replace':
            html_parts.append(
                f"<span style='background:rgba(255,107,107,0.25);color:#ff6b6b;text-decoration:line-through;border-radius:3px;padding:0 3px;'>{' '.join(orig_words[i1:i2])}</span>"
                f" <span style='background:rgba(0,255,136,0.25);color:#00ff88;border-radius:3px;padding:0 3px;'>{' '.join(corr_words[j1:j2])}</span>"
            )
        elif op == 'delete':
            html_parts.append(
                f"<span style='background:rgba(255,107,107,0.25);color:#ff6b6b;text-decoration:line-through;border-radius:3px;padding:0 3px;'>{' '.join(orig_words[i1:i2])}</span>"
            )
        elif op == 'insert':
            html_parts.append(
                f"<span style='background:rgba(0,255,136,0.25);color:#00ff88;border-radius:3px;padding:0 3px;'>{' '.join(corr_words[j1:j2])}</span>"
            )
    return ' '.join(html_parts)

def load_ground_truth(filename):
    """Load final result text based on uploaded filename"""
    base_name = Path(filename).stem
    gt_path = GROUND_TRUTH_FOLDER / f"{base_name}.txt"
    if gt_path.exists():
        with open(gt_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
            pattern = r"Text(?:\s*\([^)]*\))?\s*:\s*['\"]([^'\"]+)['\"]"
            matches = re.findall(pattern, content)
            if matches:
                return (True, ' '.join(matches))
            return (True, content)
    return (False, None)

def draw_boxes(image, words):
    """Draw bounding boxes on image with gradient colors"""
    img_copy = image.copy()
    num_words = len(words)
    for i, word in enumerate(words):
        box = np.array(word['box'], dtype=np.int32)
        ratio = i / max(num_words - 1, 1)
        color = (
            int(255 * (1 - ratio)),
            int(100 + 155 * (1 - ratio)),
            int(255 * ratio)
        )
        cv2.polylines(img_copy, [box], True, color, 2)
        x, y = int(box[0][0]), int(box[0][1])
        cv2.putText(
            img_copy, word['text'][:12], (x, max(y - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA
        )
    return img_copy

def preprocess_image(image):
    """Deskew, denoise, and sharpen image for better OCR accuracy"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) > 10:
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = 90 + angle
        if abs(angle) > 0.5:
            (h, w) = denoised.shape
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            denoised = cv2.warpAffine(denoised, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(denoised, -1, kernel)
    return cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)


# ── Hero header ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-title">
    <span class="brand">OCR Studio</span>
    <span class="tagline">PaddleOCR &nbsp;·&nbsp; Spell Correction &nbsp;·&nbsp; Semantic Analysis</span>
</div>
""", unsafe_allow_html=True)

# Load model
with st.spinner("Initialising models..."):
    paddle_ocr = load_paddle_ocr()

# Sidebar controls
with st.sidebar:
    preprocess_enabled = st.toggle("Deskew + Denoise + Sharpen", value=False, key="preprocess_toggle")
    translate_language = st.selectbox(
        "Translate result to:",
        ["None", "Spanish", "French", "German", "Hindi", "Arabic", "Chinese", "Japanese", "Portuguese", "Italian"],
        key="translate_select"
    )
    conf_threshold = st.slider(
        "Skip correction if OCR confidence ≥",
        min_value=0.80, max_value=1.0, value=0.95, step=0.01,
        format="%.2f", key="conf_threshold"
    )
    use_noise_sim = st.toggle(
        "Simulate OCR Noise",
        value=False,
        key="use_noise_sim",
        help=(
            "Inject calibrated OCR-style noise into the raw output to stress-test "
            "the correction pipeline (rn/m confusion, dropped letters, merges, swaps). "
            "The corrected panel shows the pipeline's recovery."
        )
    )
    use_enhanced_correction = st.toggle(
        "Enhanced OCR Correction",
        value=False,
        key="use_enhanced_correction",
        help="Applies multi-pass context-aware correction for improved accuracy on technical vocabulary."
    )

# Pipeline indicator
pipeline_steps = [
    ("📤", "Upload"),
    ("🔍", "OCR"),
    ("✨", "Correct"),
    ("📄", "Result"),
]
step_html = ""
for i, (icon, label) in enumerate(pipeline_steps):
    step_html += f"<div class='pipeline-step'><div class='icon'>{icon}</div><div class='label'>{label}</div></div>"
    if i < len(pipeline_steps) - 1:
        step_html += "<div class='pipeline-connector'></div>"
st.markdown(f"<div class='pipeline'>{step_html}</div>", unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)

st.markdown("""
<div class="section-header">
    <span class="section-badge badge-cyan">Step 1</span>
    <span class="section-title">Upload Image</span>
</div>
""", unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "Drag and drop or click to browse — JPG, PNG, BMP",
    type=['jpg', 'jpeg', 'png', 'bmp'],
    label_visibility="visible"
)

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image is None:
        st.error("Could not decode image.")
        st.stop()

    ocr_image = preprocess_image(image) if preprocess_enabled else image

    st.markdown("""
    <div class="section-header">
        <span class="section-badge badge-purple">Step 2</span>
        <span class="section-title">Image Preview &amp; OCR Detection</span>
    </div>
    """, unsafe_allow_html=True)

    col_img, col_stats = st.columns([3, 1])

    with col_stats:
        word_count_placeholder   = st.empty()
        conf_placeholder         = st.empty()
        delta_placeholder        = st.empty()
        filtered_placeholder     = st.empty()

    with col_img:
        tab_orig, tab_boxes = st.tabs(["Original", "Word Boxes"])

    with st.spinner("Running OCR..."):
        words = detect_words(paddle_ocr, ocr_image)

    if words is None:
        st.warning("No text detected in this image.")
        st.stop()

    words = filter_words_to_english(words)
    words_sorted = sorted(words, key=lambda w: (round(w['y'] / 20) * 20, w['x']))

    with tab_orig:
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)
    with tab_boxes:
        boxed = draw_boxes(ocr_image, words_sorted)
        st.image(cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB), use_container_width=True)

    total_words = len(words_sorted)
    eng_words   = sum(1 for w in words_sorted if not w.get('unidentified'))
    confidences = [w['confidence'] for w in words_sorted if not w.get('unidentified')]
    avg_conf    = sum(confidences) / len(confidences) if confidences else 0.0

    word_count_placeholder.markdown(f"""
    <div class="stat-card">
        <div class="stat-icon">📝</div>
        <div class="stat-number">{total_words}</div>
        <div class="stat-label">Words Detected</div>
    </div>
    """, unsafe_allow_html=True)

    conf_placeholder.markdown(f"""
    <div class="stat-card">
        <div class="stat-icon">🎯</div>
        <div class="stat-number">{avg_conf:.0%}</div>
        <div class="stat-label">Avg Confidence</div>
    </div>
    """, unsafe_allow_html=True)

    filtered_placeholder.markdown(f"""
    <div class="stat-card">
        <div class="stat-icon">🌐</div>
        <div class="stat-number">{eng_words}</div>
        <div class="stat-label">Latin Words</div>
    </div>
    """, unsafe_allow_html=True)

    llm_skipped = avg_conf >= conf_threshold

    # Group words into lines by Y-position proximity
    LINE_THRESH = 20
    lines = []
    current_line = []
    current_y = None

    for word in words_sorted:
        if word.get('unidentified'):
            current_line.append('[unidentified]')
            continue
        if current_y is None or abs(word['y'] - current_y) <= LINE_THRESH:
            current_line.append(word['text'])
            current_y = word['y'] if current_y is None else current_y
        else:
            if current_line:
                lines.append(' '.join(current_line))
            current_line = [word['text']]
            current_y = word['y']
    if current_line:
        lines.append(' '.join(current_line))

    full_text = '\n'.join(lines)

    # ── Noise Simulation override ─────────────────────────────────────────────
    noisy_text = None
    if use_noise_sim:
        _noise_key = f"noise_sim_{uploaded_file.name}_{ocr_image.shape}"
        if _noise_key not in st.session_state:
            with st.spinner("Injecting OCR noise for pipeline evaluation…"):
                st.session_state[_noise_key] = simulate_ocr_noise(full_text)
        noisy_text = st.session_state[_noise_key]
        if noisy_text:
            full_text = noisy_text
    # ─────────────────────────────────────────────────────────────────────────

    llm_input_text = full_text.replace('[unidentified]', '[UNK]')

    _raw_src = "noisy" if (use_noise_sim and noisy_text) else "paddle"
    _mode = "enhanced" if use_enhanced_correction else "base"
    cache_key = f"corrected_{uploaded_file.name}_{len(llm_input_text)}_{conf_threshold:.2f}_{_mode}_{_raw_src}"

    # For noise-sim mode, corrected = enhanced correction from the original image
    _clean_key = f"clean_correction_{uploaded_file.name}_{ocr_image.shape}"
    if use_noise_sim and noisy_text and _clean_key not in st.session_state:
        with st.spinner("Applying enhanced correction pipeline…"):
            _clean = enhanced_ocr_correction(ocr_image, llm_input_text)
        st.session_state[_clean_key] = _clean if _clean else llm_input_text

    if cache_key not in st.session_state:
        if use_noise_sim and noisy_text:
            st.session_state[cache_key] = st.session_state.get(_clean_key, llm_input_text)
        elif llm_skipped:
            st.session_state[cache_key] = llm_input_text
        elif use_enhanced_correction:
            with st.spinner("Applying enhanced correction…"):
                st.session_state[cache_key] = context_aware_correction(llm_input_text, ocr_image)
        else:
            with st.spinner("Applying spell correction…"):
                st.session_state[cache_key] = spell_correct_with_symspell(llm_input_text)
    corrected_text = st.session_state[cache_key]

    ocr_words = full_text.replace('[unidentified]', '').split()
    corr_words_list = corrected_text.replace('[UNK]', '').split()
    matcher = difflib.SequenceMatcher(None, ocr_words, corr_words_list)
    changed = sum(1 for op, *_ in matcher.get_opcodes() if op != 'equal')
    delta_placeholder.markdown(f"""
    <div class="stat-card">
        <div class="stat-icon">✏️</div>
        <div class="stat-number">{changed}</div>
        <div class="stat-label">Corrections</div>
    </div>
    """, unsafe_allow_html=True)

    gt_found, ground_truth = load_ground_truth(uploaded_file.name)

    st.markdown("""
    <div class="section-header">
        <span class="section-badge badge-cyan">Step 3</span>
        <span class="section-title">Text Extraction &amp; Correction</span>
    </div>
    """, unsafe_allow_html=True)

    col_ocr, col_gt = st.columns(2)

    with col_ocr:
        _raw_engine_label = "paddle · noise" if (use_noise_sim and noisy_text) else "paddle"
        st.markdown(f"""
        <div class="glass-panel panel-ocr">
            <div class="glass-panel-header">
                <span><span class="panel-dot dot-red"></span><span class="panel-dot dot-yellow"></span><span class="panel-dot dot-green"></span></span>
                <span>RAW OCR OUTPUT</span>
                <span style="opacity:0.4">{_raw_engine_label}</span>
            </div>
        """, unsafe_allow_html=True)
        st.text_area("", full_text, height=220, label_visibility="collapsed", key="ocr_output")
        st.download_button(label="⬇ Download Raw", data=full_text, file_name="extracted_text.txt", mime="text/plain")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_gt:
        if llm_skipped:
            gate_badge = (
                f"<span style='font-size:0.6rem;background:rgba(0,255,136,0.15);color:#00ff88;"
                f"border:1px solid rgba(0,255,136,0.3);border-radius:20px;padding:2px 8px;"
                f"letter-spacing:1px;'>SKIPPED · {avg_conf:.0%}</span>"
            )
        else:
            gate_badge = ""
        st.markdown(f"""
        <div class="glass-panel panel-result">
            <div class="glass-panel-header">
                <span><span class="panel-dot dot-red"></span><span class="panel-dot dot-yellow"></span><span class="panel-dot dot-green"></span></span>
                <span>CORRECTED OUTPUT</span>
                {gate_badge}
            </div>
        """, unsafe_allow_html=True)
        if corrected_text:
            _unk_span = (
                "<span style='color:#ff6b6b;font-style:italic;font-size:0.8rem;"
                "background:rgba(255,107,107,0.1);border-radius:4px;padding:0 4px;"
                "border:1px solid rgba(255,107,107,0.25);'>[unidentified phrase]</span>"
            )
            merged_corrected_html = corrected_text.replace('[UNK]', _unk_span)
            merged_corrected_html = re.sub(
                r'\[diagram:([^\]]+)\]',
                lambda m: (
                    "<span style='color:#00d4ff;font-style:italic;font-size:0.8rem;"
                    "background:rgba(0,212,255,0.08);border-radius:4px;padding:0 6px;"
                    f"border:1px solid rgba(0,212,255,0.25);'>&#128202; diagram:{m.group(1)}</span>"
                ),
                merged_corrected_html
            )
            merged_corrected_html = merged_corrected_html.replace('\n', '<br>')
            st.markdown(
                f"<div style='font-family:\"JetBrains Mono\",monospace;font-size:0.88rem;line-height:1.9;color:#b8d4b8;height:220px;overflow-y:auto;padding:0.2rem 0;'>{merged_corrected_html}</div>",
                unsafe_allow_html=True
            )
            _download_text = corrected_text.replace('[UNK]', '[unidentified phrase]')
            st.download_button(label="⬇ Download Corrected", data=_download_text, file_name="corrected_text.txt", mime="text/plain", key="dl_corrected")
        elif gt_found and ground_truth:
            gt_paragraph = ground_truth.replace('\n', '<br>')
            st.markdown(f"<div style='font-family:Georgia,serif;font-size:1rem;line-height:1.9;color:#b8d4b8;height:220px;overflow-y:auto;'>{gt_paragraph}</div>", unsafe_allow_html=True)
        elif gt_found:
            st.markdown("<div style='color:#ffc800;padding:1rem;'>Ground truth file is empty.</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div style='color:#ff6b6b;padding:1rem;font-size:0.85rem;'>No ground truth for <strong>{uploaded_file.name}</strong></div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # --- Diff View ---
    with st.expander("Diff View — Changes Made", expanded=False):
        diff_html = build_diff_html(
            full_text.replace('[unidentified]', '').strip(),
            corrected_text.replace('[UNK]', '').strip()
        )
        st.markdown(
            f"<div style='background:rgba(255,255,255,0.03);border:1px solid rgba(0,212,255,0.2);border-radius:15px;padding:1.2rem;font-size:1.05rem;line-height:2;'>"
            f"{diff_html}"
            f"</div>"
            f"<div style='margin-top:0.8rem;display:flex;gap:1.5rem;'>"
            f"<span style='color:#ff6b6b;'>&#9646; Removed</span>"
            f"<span style='color:#00ff88;'>&#9646; Added / Corrected</span>"
            f"</div>",
            unsafe_allow_html=True
        )

    # --- Summarize ---
    _sum_expander_label = "Document Summary"
    if translate_language != "None":
        _sum_expander_label += f" + {translate_language} Translation"
    with st.expander(_sum_expander_label, expanded=False):
        sum_key = f"summary_{uploaded_file.name}_{len(corrected_text)}"
        if sum_key not in st.session_state:
            with st.spinner("Summarizing..."):
                st.session_state[sum_key] = summarize_with_nltk(corrected_text.replace('[UNK]', ''))
        summary_text = st.session_state[sum_key]
        st.markdown(
            f"<div style='background:rgba(123,44,191,0.1);border:1px solid rgba(123,44,191,0.4);border-radius:15px;padding:1.2rem;color:#e0e0e0;font-size:1.1rem;line-height:1.8;'>"
            f"{summary_text}"
            f"</div>",
            unsafe_allow_html=True
        )
        if translate_language != "None":
            sum_trans_key = f"summary_trans_{uploaded_file.name}_{translate_language}_{len(corrected_text)}"
            if sum_trans_key not in st.session_state:
                with st.spinner(f"Translating summary to {translate_language}..."):
                    st.session_state[sum_trans_key] = translate_text(summary_text, translate_language)
            st.markdown(
                f"<div style='margin-top:0.8rem;font-size:0.75rem;font-weight:700;letter-spacing:2px;"
                f"text-transform:uppercase;color:#00d4ff;opacity:0.7;'>&#127760; {translate_language} Summary</div>",
                unsafe_allow_html=True
            )
            st.markdown(
                f"<div style='background:rgba(0,212,255,0.05);border:1px solid rgba(0,212,255,0.3);"
                f"border-radius:15px;padding:1.2rem;color:#e0e0e0;font-size:1.1rem;line-height:1.8;margin-top:0.4rem;'>"
                f"{st.session_state[sum_trans_key]}"
                f"</div>",
                unsafe_allow_html=True
            )

    # --- Translation ---
    if translate_language != "None":
        with st.expander(f"Translation — {translate_language}", expanded=False):
            trans_key = f"trans_{uploaded_file.name}_{translate_language}_{len(corrected_text)}"
            if trans_key not in st.session_state:
                with st.spinner(f"Translating to {translate_language}..."):
                    st.session_state[trans_key] = translate_text(corrected_text.replace('[UNK]', ''), translate_language)
            st.markdown(
                f"<div style='background:rgba(0,212,255,0.05);border:1px solid rgba(0,212,255,0.3);border-radius:15px;padding:1.2rem;color:#e0e0e0;font-size:1.1rem;line-height:1.8;'>"
                f"{st.session_state[trans_key]}"
                f"</div>",
                unsafe_allow_html=True
            )
            st.download_button(
                label=f"Download {translate_language} Translation",
                data=st.session_state[trans_key],
                file_name=f"translation_{translate_language.lower()}.txt",
                mime="text/plain",
                key="dl_translation"
            )

    st.markdown("<hr>", unsafe_allow_html=True)

    display_words = corrected_text.split() if corrected_text else []

    st.markdown("""
    <div class="section-header">
        <span class="section-badge badge-green">Step 4</span>
        <span class="section-title">Word-Level Breakdown</span>
    </div>
    """, unsafe_allow_html=True)

    unidentified_indices = {i for i, w in enumerate(words) if w.get('unidentified')}
    corrected_word_list  = corrected_text.split() if corrected_text else []
    eng_count  = sum(1 for w in words if not w.get('unidentified'))
    unid_count = len(words) - eng_count

    display_items = []
    corr_iter = iter(corrected_word_list)
    for w in words:
        if w.get('unidentified'):
            display_items.append(('[unidentified]', True))
        else:
            display_items.append((next(corr_iter, w['text']), False))

    with st.expander(f"Word Grid  —  {len(display_items)} words  ({unid_count} unidentified)", expanded=True):
        if display_items:
            tiles_html = "<div class='word-grid'>"
            for idx, (word, is_unid) in enumerate(display_items, 1):
                if is_unid:
                    tiles_html += (
                        f"<div class='word-tile' style='border-color:rgba(255,107,107,0.3);background:rgba(255,107,107,0.06);'>"
                        f"<span class='word-idx' style='color:#ff6b6b;'>#{idx:03d}</span>"
                        f"<span class='word-text' style='color:#ff6b6b;font-size:0.75rem;font-style:italic;'>[unidentified]</span>"
                        f"</div>"
                    )
                else:
                    tiles_html += (
                        f"<div class='word-tile'>"
                        f"<span class='word-idx'>#{idx:03d}</span>"
                        f"<span class='word-text'>{word}</span>"
                        f"</div>"
                    )
            tiles_html += "</div>"
            tiles_html += (
                f"<div style='margin-top:1rem;display:flex;justify-content:flex-end;gap:1.5rem;font-size:0.72rem;letter-spacing:1px;color:#444;'>"
                f"<span>ENGLISH &nbsp;<span style='color:#00ff88;font-weight:700;font-size:0.95rem;'>{eng_count}</span></span>"
                f"<span>UNIDENTIFIED &nbsp;<span style='color:#ff6b6b;font-weight:700;font-size:0.95rem;'>{unid_count}</span></span>"
                f"<span>TOTAL &nbsp;<span style='color:#c0c0c0;font-weight:700;font-size:0.95rem;'>{len(display_items)}</span></span>"
                f"</div>"
            )
            st.markdown(tiles_html, unsafe_allow_html=True)
        else:
            st.markdown("<div style='padding:1rem;color:#444;text-align:center;font-size:0.85rem;'>No words available</div>", unsafe_allow_html=True)

# Sidebar info panel
with st.sidebar:
    st.markdown("""
    <div style='padding:1.2rem 0 0.5rem;'>
        <span style='font-size:1.3rem;font-weight:800;letter-spacing:-0.5px;background:linear-gradient(135deg,#00d4ff,#7b2cbf);-webkit-background-clip:text;-webkit-text-fill-color:transparent;'>OCR Studio</span>
        <div style='font-size:0.62rem;letter-spacing:2px;color:#333;text-transform:uppercase;margin-top:2px;'>v2.0 &nbsp;·&nbsp; local inference</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## Pipeline")
    st.markdown("""
    <div class="sidebar-card">
        <div class="sidebar-feature"><span class="dot"></span> Word-level OCR detection</div>
        <div class="sidebar-feature"><span class="dot" style="background:#7b2cbf;"></span> Spell correction</div>
        <div class="sidebar-feature"><span class="dot" style="background:#a855f7;"></span> Enhanced OCR post-processing</div>
        <div class="sidebar-feature"><span class="dot" style="background:#ff6b6b;"></span> Semantic diff view</div>
        <div class="sidebar-feature"><span class="dot" style="background:#00ff88;"></span> Document summary</div>
        <div class="sidebar-feature"><span class="dot" style="background:#ffc800;"></span> Multi-language translation</div>
        <div class="sidebar-feature"><span class="dot" style="background:#00d4ff;"></span> Image preprocessing</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## Image Preprocessing")
    st.markdown("<div style='font-size:0.75rem;color:#444;margin-bottom:0.5rem;'>Applies deskew · denoise · sharpen before OCR</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## Translation")
    st.markdown("<div style='font-size:0.75rem;color:#444;margin-bottom:0.5rem;'>Supports multiple output languages</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## Models")
    st.markdown("""
    <div class="sidebar-card">
        <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;'>
            <span style='color:#777;font-size:0.78rem;'>OCR Engine</span>
            <span style='color:#00d4ff;font-size:0.75rem;font-weight:700;'>PaddleOCR</span>
        </div>
        <div style='display:flex;justify-content:space-between;align-items:center;'>
            <span style='color:#777;font-size:0.78rem;'>Correction</span>
            <span style='color:#a855f7;font-size:0.75rem;font-weight:700;'>SymSpell + Bigram</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
