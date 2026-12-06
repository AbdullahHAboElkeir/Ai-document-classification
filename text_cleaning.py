
import re
import unicodedata
import pandas as pd

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from nltk import pos_tag
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer


# =========================================================
# 1. CONFIGURATION
# =========================================================

# Configuration metadata for the preprocessing pipeline.
# LEMMA_BACKEND identifies the lemmatization approach used.
LEMMA_BACKEND = "nltk-wordnet-pos"

# Columns that should be excluded from model features.
# This list is intended for use in the downstream modeling pipeline.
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

# Stopwords that should be preserved because they may carry
# important meaning in business and administrative documents.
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

# Words that should remain unchanged during lemmatization.
LEMMATIZATION_EXCEPTIONS = {
    "serves",
    "dining",
    "latest",
}


# =========================================================
# 2. GENERAL REGULAR EXPRESSIONS
# =========================================================

HTML_RE = re.compile(r"<[^>]+>")

DIVIDER_RE = re.compile(
    r"^[\s\-_=*|]{3,}$",
    re.MULTILINE
)

URL_RE = re.compile(
    r"\b(?:https?://|www\.)\S+",
    re.IGNORECASE
)

EMAIL_RE = re.compile(
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    re.IGNORECASE
)

# Organization/company names that are specific to this corpus rather than
# genuine topic content, and should be masked the same way emails, dates,
# and money amounts are. Add more names here as other teams find them —
# no need to touch the regex itself.
KNOWN_ORG_NAMES = {
    "sinabis",
}

ORG_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(name) for name in KNOWN_ORG_NAMES) + r")\b",
    re.IGNORECASE
)




REF_RE = re.compile(
    r"\b(?:"
    r"(?:reference|ref)\.?\s*[:#-]?\s*"
    r"(?=[A-Z0-9/_-]*\d)[A-Z0-9][A-Z0-9/_-]{2,}"
    r"|"
    r"invoice\s+(?:(?:no|number)\.?\s*)?"
    r"(?=[A-Z0-9/_-]*\d)[A-Z0-9][A-Z0-9/_-]{2,}"
    r"|"
    r"invoice\s*[:#]\s*"
    r"(?=[A-Z0-9/_-]*\d)[A-Z0-9][A-Z0-9/_-]{2,}"
    r"|"
    r"(?:purchase\s*order|po|case)"
    r"\s*(?:(?:no|number)\.?\s*)?[:#-]?\s*"
    r"(?=[A-Z0-9/_-]*\d)[A-Z0-9][A-Z0-9/_-]{2,}"
    r")\b",
    re.IGNORECASE
)

CUSTOM_REF_RE = re.compile(
    r"\b(?:"
    r"SPEC-\d+"
    r"|HG-\d+"
    r"|PRF-\d+(?:-\d+)*"
    r")\b",
    re.IGNORECASE
)

MONEY_RE = re.compile(
    r"(?:"
    r"[$€£]\s?\d[\d,]*(?:\.\d{1,2})?"
    r"|"
    r"\b\d[\d,]*(?:\.\d{1,2})?\s?"
    r"(?:USD|EUR|GBP|AUD|CAD|Sinabis\s+Credits|Credits)\b"
    r")",
    re.IGNORECASE
)

DATE_RE = re.compile(
    r"\b(?:"
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"|"
    r"\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    r"|"
    r"\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{2,4}"
    r"|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{2,4}"
    r")\b",
    re.IGNORECASE
)

PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9-])"
    r"\+?\d(?:[\d\s().-]{6,}\d)"
    r"(?![A-Za-z0-9-])"
)

NUM_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?%?\b"
)


# =========================================================
# 3. TECHNICAL VALUES AND IDENTIFIERS
# =========================================================

TECHNICAL_VALUE_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"v\d+(?:\.\d+)+"
    r"|version\s+\d+(?:\.\d+)+"
    r"|iso\s+\d{3,}"
    r"|-?\d+(?:\.\d+)?\s*°[cf]"
    r"|\d+(?:\.\d+)?\s*(?:"
    r"%|hz|khz|mhz|ghz|mah|ah|"
    r"bar|kpa|mpa|pa|"
    r"mm|cm|km|mg|kg|ml|"
    r"rpm|psi|kw|kv|mw|"
    r"v|w|a|ma|g|m|l|"
    r"megawatts?|micrometers?|"
    r"liters?|minutes?|hours?"
    r")"
    r")(?![a-z0-9])",
    re.IGNORECASE
)

TECHNICAL_IDENTIFIER_RE = re.compile(
    r"\b(?:"
    r"sssaw[-\s]\d{4}"
    r"|q[\s-]?bit\s+core\s+series\s+\d+"
    r"|helios[-\s]\d+"
    r")\b",
    re.IGNORECASE
)

BATCH_IDENTIFIER_RE = re.compile(
    r"\bbatch\s+#?\s*[a-z0-9]+(?:-[a-z0-9]+)+\b",
    re.IGNORECASE
)

ISO_IDENTIFIER_RE = re.compile(
    r"\bISO[-\s]?\d+(?:-[A-Z0-9]+)*\b",
    re.IGNORECASE
)

Q_IDENTIFIER_RE = re.compile(
    r"\bQ-\d+(?:-[A-Z0-9]+)+\b",
    re.IGNORECASE
)

SS_IDENTIFIER_RE = re.compile(
    r"\bSS-[A-Z0-9]+(?:-[A-Z0-9]+)+\b",
    re.IGNORECASE
)

QUANTITY_RE = re.compile(
    r"\b(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r"(?=\s+(?:planned\s+)?(?:residential\s+|commercial\s+|industrial\s+)?"
    r"(?:units|homes|buildings|customers|employees|"
    r"projects|systems|facilities|households)\b)",
    re.IGNORECASE
)

PRODUCT_MODEL_RE = re.compile(
    r"\b(?:"
    r"frostguard\s+\d+\s+series"
    r"|ecosort\s+\d+\s+series"
    r"|zephyr-\d+\s+blade\s+series"
    r"|aeris-\d+"
    r")\b",
    re.IGNORECASE
)

SECTION_ID_RE = re.compile(
    r"\b(?:section|part|chapter)\s+[A-Z]-\d+\b",
    re.IGNORECASE
)

OPERATIONAL_HOURS_RE = re.compile(
    r"\b\d+(?:,\d{3})*(?:\.\d+)?\s+(?:operational\s+)?hours?\b",
    re.IGNORECASE
)

DURATION_RE = re.compile(
    r"\b\d+(?:\.\d+)?-minutes?\b",
    re.IGNORECASE
)

DUPLICATE_UNIT_RE = re.compile(
    r"\b(megawatts?)\s*\(\s*mw\s*\)",
    re.IGNORECASE
)


# =========================================================
# 4. GENERAL HELPER FUNCTIONS
# =========================================================

def strip_accents(s):
    """Remove accents from text."""

    s = unicodedata.normalize("NFKD", str(s))

    return "".join(
        char for char in s
        if not unicodedata.combining(char)
    )


# =========================================================
# 5. LIGHT CLEANING
# =========================================================

def light_clean(s):
    """
    Basic text cleaning.

    - Removes HTML tags.
    - Removes divider lines.
    - Normalizes Unicode.
    - Cleans control characters and extra spaces.
    - Preserves capitalization and meaningful punctuation.
    """

    if pd.isna(s):
        return ""

    s = str(s)

    s = HTML_RE.sub(" ", s)

    s = unicodedata.normalize("NFKC", s)

    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2022": " ",
        "\u00a0": " ",
    }

    for old, new in replacements.items():
        s = s.replace(old, new)

    s = DIVIDER_RE.sub(" ", s)

    s = s.replace("|", " ")

    s = "".join(
        char for char in s
        if char.isprintable() or char in "\n\t"
    )

    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n", s)

    return s.strip()


# =========================================================
# 6. TEXT MASKING
# =========================================================

def mask_text(text):
    """
    Mask sensitive information while preserving
    useful technical values, product models and identifiers.
    """

    if pd.isna(text):
        return ""

    s = str(text)

    # STEP 1: NORMALIZATION

    s = s.lower()
    s = strip_accents(s)

    # Remove duplicated unit notation:
    # 15 Megawatts (MW) -> 15 megawatts

    s = DUPLICATE_UNIT_RE.sub(r"\1", s)

    # STEP 2: PLACEHOLDER STORAGE

    protected_values = {}

    def protect_value(match):
        placeholder = f"protectedvalue{len(protected_values)}aaaa"
        protected_values[placeholder] = match.group(0)
        return placeholder

    # STEP 3: PROTECT IMPORTANT VALUES

    # Product models
    s = PRODUCT_MODEL_RE.sub(protect_value, s)

    # Technical identifiers
    s = TECHNICAL_IDENTIFIER_RE.sub(protect_value, s)
    s = BATCH_IDENTIFIER_RE.sub(protect_value, s)
    s = ISO_IDENTIFIER_RE.sub(protect_value, s)
    s = Q_IDENTIFIER_RE.sub(protect_value, s)
    s = SS_IDENTIFIER_RE.sub(protect_value, s)

    # Section identifiers
    s = SECTION_ID_RE.sub(protect_value, s)

    # Technical values
    s = TECHNICAL_VALUE_RE.sub(protect_value, s)

    # Operational hours and durations
    s = OPERATIONAL_HOURS_RE.sub(protect_value, s)
    s = DURATION_RE.sub(protect_value, s)

    # Quantities
    s = QUANTITY_RE.sub(protect_value, s)

    # STEP 4: MASK SENSITIVE DATA

    s = URL_RE.sub(" _url_ ", s)
    s = EMAIL_RE.sub(" _email_ ", s)
    s = ORG_RE.sub(" _org_ ", s)          
    # References before phone numbers
    s = REF_RE.sub(" _ref_ ", s)
    s = CUSTOM_REF_RE.sub(" _ref_ ", s)

    s = DATE_RE.sub(" _date_ ", s)
    s = MONEY_RE.sub(" _money_ ", s)
    s = PHONE_RE.sub(" _phone_ ", s)

    # STEP 5: MASK PAGE NUMBERS

    s = re.sub(
        r"\bpage\s+\d+\b",
        "page _num_",
        s,
        flags=re.IGNORECASE
    )

    # STEP 6: MASK REMAINING NUMBERS

    s = NUM_RE.sub("_num_", s)

    # STEP 7: CLEAN PUNCTUATION

    s = re.sub(r"[^a-z0-9_']+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    # STEP 8: RESTORE PROTECTED VALUES

    for placeholder, original_value in protected_values.items():
        s = s.replace(
            placeholder,
            original_value.lower()
        )

    # STEP 9: FINAL CLEANUP

    s = re.sub(r"\s+", " ", s).strip()

    return s


# =========================================================
# 7. POS TAGGING HELPERS
# =========================================================

wordnet_lemmatizer = WordNetLemmatizer()


def get_wordnet_pos(tag):
    """Convert NLTK POS tags to WordNet POS tags."""

    if tag.startswith("J"):
        return wordnet.ADJ

    elif tag.startswith("V"):
        return wordnet.VERB

    elif tag.startswith("N"):
        return wordnet.NOUN

    elif tag.startswith("R"):
        return wordnet.ADV

    return wordnet.NOUN


# =========================================================
# 8. PREPARE TEXT FOR LEMMATIZATION
# =========================================================

def prepare_text_for_lemma(s):
    """
    Apply masking before POS tagging and lemmatization.
    """

    if pd.isna(s):
        return ""

    s = str(s)

    # Preserve checkbox meaning
    s = s.replace("[x]", " _checked_ ")
    s = s.replace("[ ]", " _unchecked_ ")

    # Apply the same masking rules
    s = mask_text(s)

    return s


# =========================================================
# 9. POS-AWARE LEMMATIZATION
# =========================================================

def lemmatize_text_pos(s):
    """
    POS-aware lemmatization using NLTK and WordNet.

    Note:
    Text is lowercased during masking. Therefore,
    capitalization-based proper noun detection is not used.
    """

    if pd.isna(s):
        return ""

    s = prepare_text_for_lemma(s)

    tokens = re.findall(
        r"_[a-z]+_|[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*",
        s
    )

    if not tokens:
        return ""

    tagged_tokens = pos_tag(tokens)

    result = []

    for token, tag in tagged_tokens:

        lower_token = token.lower()

        # Keep masking placeholders
        if lower_token.startswith("_") and lower_token.endswith("_"):
            result.append(lower_token)
            continue

        # Preserve technical tokens and numbers
        if any(char.isdigit() for char in lower_token):
            result.append(lower_token)
            continue

        # Remove stopwords
        if lower_token in STOP or len(lower_token) <= 1:
            continue

        # Preserve selected exceptions
        if lower_token in LEMMATIZATION_EXCEPTIONS:
            result.append(lower_token)
            continue

        pos = get_wordnet_pos(tag)

        lemma = wordnet_lemmatizer.lemmatize(
            lower_token,
            pos=pos
        )

        result.append(lemma)

    return " ".join(result)


# =========================================================
# 10. MAIN PREPROCESSING FUNCTION
# =========================================================

def add_clean_columns(df, text_col="text"):
    """
    Add preprocessing columns to a dataframe.

    Output columns:
    - text_clean
    - text_masked
    - text_lemma_pos

    The original dataframe is not modified.
    No dataset splitting is performed.
    """

    if text_col not in df.columns:
        raise KeyError(
            f"Column '{text_col}' was not found in the dataframe."
        )

    out = df.copy()

    # Basic cleaning
    out["text_clean"] = out[text_col].map(light_clean)

    # Sensitive information masking
    out["text_masked"] = out["text_clean"].map(mask_text)

    # Masking + POS-aware lemmatization
    out["text_lemma_pos"] = out["text_clean"].map(
        lemmatize_text_pos
    )

    return out
