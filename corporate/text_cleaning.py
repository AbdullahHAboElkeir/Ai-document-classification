"""
text_cleaning.py -- SHARED text-cleaning module for the document-classification project.

All team members MUST use this same module (not separate copies of the regexes)
so that `text_clean`, `text_masked`, and `text_lemma` are 100% consistent across all families.

Note:
    Data splitting is intentionally excluded from this module for now.
    Once all team members finalize their cleaning checks, we will run a unified
    leakage-safe split grouped by `blueprint_id` across the merged dataset.

Usage:
    from text_cleaning import add_clean_columns, NOT_FOR_FEATURES, LEMMA_BACKEND
    df = add_clean_columns(df)   # needs column: text
"""
import re
import unicodedata

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Columns that identify the label (or are derived from it): never use them as model features
NOT_FOR_FEATURES = [
    "idx", "file", "title", "blueprint_id", "number", "_number_prefix",
    "signed", "signatures", "recipient_kind", "family",
]

# ---------- 1) Light cleaning (for Transformers & base text) ----------
_HTML_RE    = re.compile(r"</?[a-zA-Z]{1,10}>")  # strict HTML tags only (preserves '< 45ms', '< 4 Hours')
_DIVIDER_RE = re.compile(r"[-_=]{3,}|\|")        # title underlines ('---', '==='), signature lines ('___'), table pipes ('|')
_CTRL_RE    = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200c\u200d\ufeff]")
_SPACE_RE   = re.compile(r"[ \t\u00a0]+")

# Typographic punctuation + layout glyphs -> plain ASCII (keeps text_clean consistent for Transformers)
_PUNCT_MAP = {0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"', 0x2013: "-", 0x2014: "-", 0x2026: "..."}
_PUNCT_MAP.update({c: "-" for c in (0x2022, 0x2023, 0x25E6, 0x25AA, 0x25AB, 0x25A0, 0x25CB, 0x25CF, 0x2043, 0x2219, 0x00B7)})  # bullet glyphs
_PUNCT_MAP.update({c: "[x]" for c in (0x2611, 0x2713, 0x2714)})   # checked box / tick: keep the meaning
_PUNCT_MAP.update({0x2610: "[ ]"})                                 # empty box
_PUNCT_MAP.update({0x203A: ">", 0x00BB: ">", 0x2039: "<", 0x00AB: "<", 0x2139: ""})   # arrows / info icon


def light_clean(s) -> str:
    if pd.isna(s):
        return ""
    s = _HTML_RE.sub(" ", str(s))                  # remove real HTML tags (e.g. <b>) before punctuation map
    s = s.translate(_PUNCT_MAP)                    # before NFKC on purpose
    s = unicodedata.normalize("NFKC", s)
    s = _DIVIDER_RE.sub(" ", s)                    # remove '------', '______', '======', and '|' borders
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _CTRL_RE.sub("", s)
    s = _SPACE_RE.sub(" ", s)
    s = "\n".join(line.strip() for line in s.split("\n"))
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


# ---------- 2) Masking for classical models (TF-IDF + Linear/Tree) ----------
MONTHS   = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
URL_RE   = re.compile(r"(https?://\S+|www\.\S+)", re.I)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
DATE_RE  = re.compile(
    r"\b(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+" + MONTHS + r"\.?,?\s+\d{2,4}"
    r"|" + MONTHS + r"\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{2,4}"
    r"|" + MONTHS + r"\s+\d{4})\b", re.I)
MONEY_RE = re.compile(r"(?:[$€£¥]\s?\d[\d.,]*|\b(?:usd|eur|gbp|jpy|nzd|aud|cad|chf)\s?\d[\d.,]*|\b\d[\d.,]*\s?(?:usd|eur|gbp|jpy|nzd|aud|cad|chf)\b)", re.I)
# Letter-prefixed doc/ref codes with >=2 digits (e.g. SUB-22-0836, CTR-SIN/24/00531, DPA-2021/0747, KV-SIN00049)
# Avoids corrupting duration terms like '30-day' or '12-month'
REF_RE   = re.compile(r"\b(?=[a-z0-9/-]*\d[a-z0-9/-]*\d)[a-z]{1,6}(?:[-/][a-z]{1,6})?[-/][a-z0-9]*\d[a-z0-9/-]*\b", re.I)
# Horizontal spaces only so table numbers on separate lines are never merged into _phone_
PHONE_RE = re.compile(r"(?<![\w])\+?\d[\d ().-]{7,}\d(?![\w])")
NUM_RE   = re.compile(r"\b\d+(?:[.,]\d+)*\b")
_EDGE_APOS_RE        = re.compile(r"(?<![a-z])'|'(?![a-z])")
_STRAY_UNDERSCORE_RE = re.compile(r"(?<![a-z])_+(?![a-z])")


def strip_accents(s: str) -> str:
    # Müller -> Muller, José -> Jose (only for classical-model versions; text_clean keeps accents)
    return "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))


def mask_text(s) -> str:
    if pd.isna(s):
        return ""
    s = strip_accents(str(s)).lower().replace("[x]", " _checked_ ").replace("[ ]", " _unchecked_ ")
    s = URL_RE.sub(" _url_ ", s)
    s = EMAIL_RE.sub(" _email_ ", s)
    s = DATE_RE.sub(" _date_ ", s)
    s = MONEY_RE.sub(" _money_ ", s)
    s = REF_RE.sub(" _ref_ ", s)
    s = PHONE_RE.sub(" _phone_ ", s)
    s = NUM_RE.sub(" _num_ ", s)
    s = re.sub(r"[^a-z_\s']", " ", s)          # drop punctuation, keep underscores of mask tokens & internal apostrophes
    s = _EDGE_APOS_RE.sub(" ", s)              # strip quote apostrophes around words (e.g. 'agreement' -> agreement)
    s = _STRAY_UNDERSCORE_RE.sub(" ", s)       # remove standalone underscores without touching _date_, _ref_, etc.
    s = re.sub(r"\s+", " ", s)
    return s.strip()


# ---------- 3) Stop-words + Lightweight Normalization (Pure scikit-learn) ----------
# Team: add any domain-important words from your families that must NOT be removed as stopwords
KEEP = {
    # Negations (important for NDA, termination, complaints, security & corporate policies)
    "no", "not", "nor", "never", "against", "without",
    # High-signal legal, corporate & commercial terms verified via EDA
    "until", "third", "hereby", "amount", "per", "name",
}
STOP = set(ENGLISH_STOP_WORDS) - KEEP
LEMMA_BACKEND = "sklearn-light"


def lemma_fn(tok: str) -> str:
    """Safe lightweight plural-s normalization (preserves tokens and words ending in -ss, -is, -us)."""
    if tok.startswith("_"):
        return tok
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "is", "us")):
        return tok[:-1]
    return tok


def lemmatize_text(masked) -> str:
    if pd.isna(masked):
        return ""
    toks = [t for t in str(masked).split() if t not in STOP and len(t) > 1]
    return " ".join(lemma_fn(t) for t in toks)


# ---------- 4) Main Cleaning Helper ----------
def add_clean_columns(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Adds text_clean / text_masked / text_lemma from raw text only (stateless, zero leakage)."""
    out = df.copy()
    out["text_clean"] = out[text_col].map(light_clean)
    out["text_masked"] = out["text_clean"].map(mask_text)
    out["text_lemma"] = out["text_masked"].map(lemmatize_text)
    return out
