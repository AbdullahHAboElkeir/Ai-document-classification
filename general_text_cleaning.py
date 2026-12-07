"""
text_cleaning.py -- SHARED, leakage-free text-cleaning module for all document families.

All team members MUST use this exact module so that `text_clean`, `text_masked`,
and `text_lemma_pos` are 100% consistent across all families before unified splitting.

Usage:
    from text_cleaning import add_clean_columns, NOT_FOR_FEATURES, LEMMA_BACKEND
    df = add_clean_columns(df)   # needs column: text
"""
import re
import unicodedata
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# =========================================================
# 1. CONFIGURATION
# =========================================================

LEMMA_BACKEND = "nltk-wordnet-pos"

# Metadata/label-derived columns: NEVER pass these as model input features (X).
# Note: `theme` is the target label (y); `blueprint_id` is used ONLY for grouped splitting.
NOT_FOR_FEATURES = [
    "idx",
    "file",
    "title",
    "blueprint_id",
    "number",
    "_number_prefix",
    "signed",
    "signatures",
    "recipient_kind",
    "family",
    "theme",
]

# Stopwords preserved because they carry high discriminative signal across families
KEEP = {
    "no",
    "not",
    "nor",
    "never",
    "against",
    "without",
    "until",
    "third",
    "hereby",
    "amount",
    "per",
    "name",
    "inc",
    "ltd",
}

STOP = set(ENGLISH_STOP_WORDS) - KEEP

# Words that should remain unchanged during POS lemmatization
LEMMATIZATION_EXCEPTIONS = {
    "serves",
    "dining",
    "latest",
}

# Synthetic corpus-specific organization names (non-topical shortcuts).
# Replacing with " " avoids train-inference mismatch (production docs won't contain `_org_` without NER).
# If the team explicitly prefers a placeholder token, set ORG_REPLACEMENT = " _org_ ".
KNOWN_ORG_NAMES = {
    "sinabis",
}
ORG_REPLACEMENT = " "


# =========================================================
# 2. LIGHT CLEANING PATTERNS & CHARACTER MAP
# =========================================================

# Strict HTML tags ONLY: removes <b>, </b>, <br> while preserving SLA operators like '< 45ms', '< 4 Hours'
HTML_RE = re.compile(r"</?[a-zA-Z]{1,10}\s*/?>")

# Decorative underline/divider lines (standalone or inline) and table pipes
DIVIDER_RE = re.compile(r"^[\s\-_=*|]{3,}$|[-_=]{3,}|\|", re.MULTILINE)
CTRL_RE    = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200c\u200d\ufeff]")
SPACE_RE   = re.compile(r"[ \t\u00a0]+")

# Typographic punctuation + DOCX layout glyphs -> clean ASCII (applied before NFKC)
PUNCT_MAP = {
    0x2018: "'", 0x2019: "'",
    0x201C: '"', 0x201D: '"',
    0x2013: "-", 0x2014: "-",
    0x2026: "...",
}
PUNCT_MAP.update({
    c: "-" for c in (0x2022, 0x2023, 0x25E6, 0x25AA, 0x25AB, 0x25A0, 0x25CB, 0x25CF, 0x2043, 0x2219, 0x00B7)
})
PUNCT_MAP.update({c: "[x]" for c in (0x2611, 0x2713, 0x2714)})       # checked box / tick
PUNCT_MAP.update({0x2610: "[ ]"})                                     # empty checkbox
PUNCT_MAP.update({0x203A: ">", 0x00BB: ">", 0x2039: "<", 0x00AB: "<", 0x2139: ""})


# =========================================================
# 3. GENERAL MASKING REGULAR EXPRESSIONS
# =========================================================

MONTHS = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)

URL_RE = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)

EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)

ORG_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(name) for name in sorted(KNOWN_ORG_NAMES, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

# Keeps label-bearing keywords ('invoice', 'purchase order', 'case', 'ref') while masking ONLY the ID code
REF_RE = re.compile(
    r"\b("
    r"(?:reference|ref)\.?\s*[:#-]?\s*"
    r"|invoice\s+(?:(?:no|number)\.?\s*)?[:#-]?\s*"
    r"|(?:purchase\s*order|po|case)\s*(?:(?:no|number)\.?\s*)?[:#-]?\s*"
    r")"
    r"(?=[A-Z0-9/_-]*\d)[A-Z0-9][A-Z0-9/_-]{2,}\b",
    re.IGNORECASE,
)

CUSTOM_REF_RE = re.compile(
    r"\b(?:SPEC-\d+|HG-\d+|PRF-\d+(?:-\d+)*)\b",
    re.IGNORECASE,
)

# Standalone letter-prefixed doc/ref codes with >=2 digits (e.g. SUB-22-0836, CTR-SIN/24/00531, DPA-2021/0747, HR-00881)
# Avoids corrupting duration terms like '30-day' or '12-month'
STANDALONE_REF_RE = re.compile(
    r"\b(?=[a-z0-9/-]*\d[a-z0-9/-]*\d)[a-z]{1,6}(?:[-/][a-z]{1,6})?[-/][a-z0-9]*\d[a-z0-9/-]*\b",
    re.IGNORECASE,
)

# Supports '$1,500', 'USD 1,500', '1,500 USD', and '10,000 Sinabis Credits' (MUST run BEFORE ORG_RE)
MONEY_RE = re.compile(
    r"(?:"
    r"[$€£¥]\s?\d[\d,]*(?:\.\d{1,2})?"
    r"|\b(?:usd|eur|gbp|jpy|nzd|aud|cad|chf)\s?\d[\d,]*(?:\.\d{1,2})?"
    r"|\b\d[\d,]*(?:\.\d{1,2})?\s?(?:usd|eur|gbp|jpy|nzd|aud|cad|chf|sinabis\s+credits|credits)\b"
    r")",
    re.IGNORECASE,
)

DATE_RE = re.compile(
    r"\b(?:"
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+" + MONTHS + r"\.?,?\s+\d{2,4}"
    r"|" + MONTHS + r"\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{2,4}"
    r"|" + MONTHS + r"\s+\d{4}"
    r")\b",
    re.IGNORECASE,
)

# Horizontal spaces only ([ \t]) so table numbers on separate lines are never merged into _phone_
PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9-])\+?\d(?:[\d \t().-]{6,}\d)(?![A-Za-z0-9-])"
)

# Handles multi-comma numbers like 1,000,000 and percentages
NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)*%?\b")

EDGE_APOS_RE        = re.compile(r"(?<![a-z0-9])'|'(?![a-z0-9])")
STRAY_UNDERSCORE_RE = re.compile(r"(?<![a-z0-9])_+(?![a-z0-9])")


# =========================================================
# 4. TECHNICAL VALUES AND IDENTIFIERS (PROTECTED)
# =========================================================

TECHNICAL_VALUE_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"v\d+(?:\.\d+)+"
    r"|version\s+\d+(?:\.\d+)+"
    r"|iso\s+\d{3,}"
    r"|-?\d+(?:\.\d+)?\s*°[cf]"
    r"|\d+(?:\.\d+)?\s*(?:"
    r"%|ms|hz|khz|mhz|ghz|mah|ah|"
    r"bar|kpa|mpa|pa|"
    r"mm|cm|km|mg|kg|ml|"
    r"rpm|psi|kw|kv|mw|"
    r"v|w|a|ma|g|m|l|"
    r"megawatts?|micrometers?|"
    r"liters?|minutes?|hours?"
    r")"
    r")(?![a-z0-9])",
    re.IGNORECASE,
)

TECHNICAL_IDENTIFIER_RE = re.compile(
    r"\b(?:sssaw[-\s]\d{4}|q[\s-]?bit\s+core\s+series\s+\d+|helios[-\s]\d+)\b",
    re.IGNORECASE,
)

BATCH_IDENTIFIER_RE = re.compile(
    r"\bbatch\s+#?\s*[a-z0-9]+(?:-[a-z0-9]+)+\b",
    re.IGNORECASE,
)

ISO_IDENTIFIER_RE = re.compile(
    r"\bISO[-\s]?\d+(?:-[A-Z0-9]+)*\b",
    re.IGNORECASE,
)

Q_IDENTIFIER_RE = re.compile(
    r"\bQ-\d+(?:-[A-Z0-9]+)+\b",
    re.IGNORECASE,
)

SS_IDENTIFIER_RE = re.compile(
    r"\bSS-[A-Z0-9]+(?:-[A-Z0-9]+)+\b",
    re.IGNORECASE,
)

QUANTITY_RE = re.compile(
    r"\b(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r"(?=\s+(?:planned\s+)?(?:residential\s+|commercial\s+|industrial\s+)?"
    r"(?:units|homes|buildings|customers|employees|"
    r"projects|systems|facilities|households)\b)",
    re.IGNORECASE,
)

PRODUCT_MODEL_RE = re.compile(
    r"\b(?:frostguard\s+\d+\s+series|ecosort\s+\d+\s+series|"
    r"zephyr-\d+\s+blade\s+series|aeris-\d+)\b",
    re.IGNORECASE,
)

SECTION_ID_RE = re.compile(
    r"\b(?:section|part|chapter)\s+[A-Z]-\d+\b",
    re.IGNORECASE,
)

OPERATIONAL_HOURS_RE = re.compile(
    r"\b\d+(?:,\d{3})*(?:\.\d+)?\s+(?:operational\s+)?hours?\b",
    re.IGNORECASE,
)

DURATION_RE = re.compile(
    r"\b\d+(?:\.\d+)?-minutes?\b",
    re.IGNORECASE,
)

DUPLICATE_UNIT_RE = re.compile(
    r"\b(megawatts?)\s*\(\s*mw\s*\)",
    re.IGNORECASE,
)


# =========================================================
# 5. HELPER FUNCTIONS
# =========================================================

def strip_accents(s: str) -> str:
    """Remove diacritics/accents (e.g. Müller -> Muller)."""
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(char for char in s if not unicodedata.combining(char))


# =========================================================
# 6. LIGHT CLEANING (BASE / TRANSFORMERS)
# =========================================================

def light_clean(s) -> str:
    """
    Stateless light cleaning:
    - Removes strict HTML tags only (keeps '< 45ms', '< 4 Hours').
    - Maps typographic & DOCX bullet/checkbox glyphs to clean ASCII.
    - Normalizes Unicode (NFKC), removes divider lines and table pipes.
    - Cleans control characters and normalizes whitespace.
    """
    if pd.isna(s):
        return ""

    s = str(s)
    s = HTML_RE.sub(" ", s)
    s = s.translate(PUNCT_MAP)              # before NFKC so bullets & checkboxes map cleanly
    s = unicodedata.normalize("NFKC", s)
    s = DIVIDER_RE.sub(" ", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = CTRL_RE.sub("", s)
    s = SPACE_RE.sub(" ", s)
    s = "\n".join(line.strip() for line in s.split("\n"))
    s = re.sub(r"\n{3,}", "\n\n", s)

    return s.strip()


# =========================================================
# 7. TEXT MASKING (CLASSICAL MODELS)
# =========================================================

def mask_text(text) -> str:
    """
    Mask variable/leaky tokens (URLs, emails, money, orgs, doc refs, dates, phones, numbers)
    while preserving protected technical values, identifiers, and checkbox states.
    """
    if pd.isna(text):
        return ""

    # STEP 1: Normalize casing, accents, checkboxes, and duplicated units
    s = strip_accents(str(text)).lower()
    s = s.replace("[x]", " _checked_ ").replace("[ ]", " _unchecked_ ")
    s = DUPLICATE_UNIT_RE.sub(r"\1", s)

    # STEP 2: Protect technical values, models, and identifiers before masking
    protected_values = {}

    def protect_value(match):
        placeholder = f"protectedvalue{len(protected_values)}aaaa"
        protected_values[placeholder] = match.group(0)
        return placeholder

    for pattern in (
        PRODUCT_MODEL_RE,
        TECHNICAL_IDENTIFIER_RE,
        BATCH_IDENTIFIER_RE,
        ISO_IDENTIFIER_RE,
        Q_IDENTIFIER_RE,
        SS_IDENTIFIER_RE,
        SECTION_ID_RE,
        TECHNICAL_VALUE_RE,
        OPERATIONAL_HOURS_RE,
        DURATION_RE,
        QUANTITY_RE,
    ):
        s = pattern.sub(protect_value, s)

    # STEP 3: Mask variable/leaky entities in strict priority order
    s = URL_RE.sub(" _url_ ", s)
    s = EMAIL_RE.sub(" _email_ ", s)
    s = MONEY_RE.sub(" _money_ ", s)                 # MUST run before ORG_RE ('Sinabis Credits')
    s = ORG_RE.sub(ORG_REPLACEMENT, s)               # remove synthetic company name
    s = REF_RE.sub(r"\1 _ref_ ", s)                  # keep 'invoice'/'purchase order', mask code
    s = CUSTOM_REF_RE.sub(" _ref_ ", s)
    s = STANDALONE_REF_RE.sub(" _ref_ ", s)          # mask standalone codes (e.g. NDA-000489, CTR-SIN/24/00531)
    s = DATE_RE.sub(" _date_ ", s)
    s = PHONE_RE.sub(" _phone_ ", s)

    # STEP 4: Mask page numbers and remaining numeric values
    s = re.sub(r"\bpage\s+\d+\b", "page _num_", s, flags=re.IGNORECASE)
    s = NUM_RE.sub(" _num_ ", s)

    # STEP 5: Clean punctuation, edge apostrophes, and stray underscores
    s = re.sub(r"[^a-z0-9_']+", " ", s)
    s = EDGE_APOS_RE.sub(" ", s)
    s = STRAY_UNDERSCORE_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()

    # STEP 6: Restore protected technical values
    for placeholder, original_value in protected_values.items():
        s = s.replace(placeholder, original_value)

    return re.sub(r"\s+", " ", s).strip()


# =========================================================
# 8. POS-AWARE LEMMATIZATION (LAZY NLTK LOADING)
# =========================================================

_NLTK_READY = False
_POS_TAG = None
_WORDNET = None
_LEMMATIZER = None


def _ensure_nltk():
    """Load and verify required NLTK resources once when lemmatization is requested."""
    global _NLTK_READY, _POS_TAG, _WORDNET, _LEMMATIZER
    if _NLTK_READY:
        return

    import nltk
    from nltk import pos_tag
    from nltk.corpus import wordnet
    from nltk.stem import WordNetLemmatizer

    resources = (
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    )
    for path, pkg in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)

    _POS_TAG = pos_tag
    _WORDNET = wordnet
    _LEMMATIZER = WordNetLemmatizer()
    _NLTK_READY = True


def _get_wordnet_pos(tag: str):
    if tag.startswith("J"):
        return _WORDNET.ADJ
    if tag.startswith("V"):
        return _WORDNET.VERB
    if tag.startswith("N"):
        return _WORDNET.NOUN
    if tag.startswith("R"):
        return _WORDNET.ADV
    return _WORDNET.NOUN


def lemmatize_text_pos(text, already_masked: bool = False) -> str:
    """
    POS-aware lemmatization using NLTK WordNet.
    Pass `already_masked=True` when feeding `text_masked` to avoid running `mask_text` twice.
    """
    if pd.isna(text):
        return ""

    _ensure_nltk()

    s = str(text) if already_masked else mask_text(text)

    tokens = re.findall(r"_[a-z]+_|[a-z0-9]+(?:[-'.][a-z0-9]+)*%?", s)
    if not tokens:
        return ""

    tagged_tokens = _POS_TAG(tokens)
    result = []

    for token, tag in tagged_tokens:
        # Keep masking placeholders untouched
        if token.startswith("_") and token.endswith("_"):
            result.append(token)
            continue

        # Preserve technical tokens and numbers
        if any(char.isdigit() for char in token):
            result.append(token)
            continue

        # Remove stopwords and single characters
        if token in STOP or len(token) <= 1:
            continue

        # Preserve selected domain exceptions
        if token in LEMMATIZATION_EXCEPTIONS:
            result.append(token)
            continue

        lemma = _LEMMATIZER.lemmatize(token, pos=_get_wordnet_pos(tag))
        result.append(lemma)

    return " ".join(result)


# =========================================================
# 9. MAIN PIPELINE ENTRY POINT
# =========================================================

def add_clean_columns(
    df: pd.DataFrame,
    text_col: str = "text",
    add_lemma: bool = True,
) -> pd.DataFrame:
    """
    Add stateless preprocessing columns to a DataFrame without modifying the input.
    Output columns:
        - text_clean
        - text_masked
        - text_lemma_pos (if add_lemma=True)

    Note: No Train/Val/Test splitting is performed here. After running this across
    all families, split the merged dataset using StratifiedGroupKFold on `blueprint_id`.
    """
    if text_col not in df.columns:
        raise KeyError(f"Column '{text_col}' was not found in the dataframe.")

    out = df.copy()
    out["text_clean"] = out[text_col].map(light_clean)
    out["text_masked"] = out["text_clean"].map(mask_text)

    if add_lemma:
        # Feed `text_masked` directly to avoid duplicating regex work
        out["text_lemma_pos"] = out["text_masked"].map(
            lambda s: lemmatize_text_pos(s, already_masked=True)
        )

    return out