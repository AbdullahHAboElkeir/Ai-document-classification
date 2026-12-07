"""
inference.py — Production-ready inference & department routing module.

Depends ONLY on:
  1. general_doc_router_svc_c05.joblib  (saved TF-IDF + Calibrated LinearSVC + ROUTING_MAP)
  2. general_text_cleaning.py           (light_clean & mask_text — zero NLTK required)

Production Edge-Case Guards (all route automatically to HUMAN_REVIEW):
  1. EMPTY_TEXT           : Empty, None, or whitespace-only text (e.g., OCR failure).
  2. UNRECOGNIZABLE_TEXT  : Zero meaningful in-vocabulary tokens (non-English / garbled OCR).
  3. TOO_SHORT            : Fewer than `min_known_words` (default=15) meaningful known words
                            (still returns Top-3 suggestions for fast 1-click human review).
  4. LOW_CONFIDENCE       : Calibrated probability below `threshold` (default=0.75 safety margin).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union
import joblib
import numpy as np


# Auto-locate `general_text_cleaning.py` in current file folder, parent folder, or CWD
_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE, _HERE.parent, Path.cwd(), Path.cwd().parent):
    if (_candidate / "general_text_cleaning.py").exists():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break

from general_text_cleaning import light_clean, mask_text


# ==============================================================================
# PRODUCTION SAFETY DEFAULTS
# ==============================================================================
DEFAULT_CONFIDENCE_THRESHOLD = 0.75   # Safety margin above Val-tuned 0.70
DEFAULT_MIN_KNOWN_WORDS = 15          # Minimum meaningful in-vocab words for auto-routing
DEFAULT_TOP_K = 3                     # Number of top candidate themes/departments returned
HUMAN_REVIEW_QUEUE = "Human Review Queue"

# Masking placeholders excluded from meaningful word count (prevents number/date-only pages passing)
MASK_PLACEHOLDERS = {
    "_url_",
    "_email_",
    "_money_",
    "_ref_",
    "_date_",
    "_phone_",
    "_num_",
    "_checked_",
    "_unchecked_",
}


def find_default_bundle_path() -> Path:
    """Auto-locate `general_doc_router_svc_c05.joblib` relative to this file or CWD."""
    filename = "general_doc_router_svc_c05.joblib"
    cwd = Path.cwd()
    candidates = [
        _HERE / "models" / filename,
        _HERE.parent / "models" / filename,
        _HERE / filename,
        cwd / "models" / filename,
        cwd.parent / "models" / filename,
        cwd / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not locate '{filename}'. Pass `bundle_path` explicitly to DocumentRouter(bundle_path=...)."
    )


class DocumentRouter:
    """
    Self-contained document classifier & department router for production deployment.

    Usage:
        router = DocumentRouter("models/general_doc_router_svc_c05.joblib")
        result = router.predict(raw_text)                  # uses default threshold=0.75
        result = router.predict(raw_text, threshold=0.80)  # dynamic override from UI/API
    """

    def __init__(
        self,
        bundle_path: Optional[Union[str, Path]] = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        min_known_words: int = DEFAULT_MIN_KNOWN_WORDS,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self.bundle_path = Path(bundle_path) if bundle_path is not None else find_default_bundle_path()
        if not self.bundle_path.exists():
            raise FileNotFoundError(f"Model bundle not found at: {self.bundle_path}")

        bundle = joblib.load(self.bundle_path)
        self._validate_bundle(bundle)

        self.tfidf = bundle["tfidf"]
        self.model = bundle["model"]
        self.routing_map: Dict[str, tuple] = bundle["routing_map"]
        self.bundle_threshold: float = float(bundle.get("confidence_threshold", 0.70))
        self.text_col: str = str(bundle.get("text_col", "text_masked"))
        self.svc_C = bundle.get("svc_C", None)
        self.metadata: Dict[str, Any] = bundle.get("metadata", {})

        # Production defaults (can be overridden per predict() call from Streamlit / FastAPI)
        self.confidence_threshold = float(confidence_threshold)
        self.min_known_words = int(min_known_words)
        self.top_k = int(top_k)

        # Cache vectorizer internals for fast inference
        self._tokenizer = self.tfidf.build_tokenizer()
        self._vocab = self.tfidf.vocabulary_
        self._classes = self.model.classes_

    @staticmethod
    def _validate_bundle(bundle: Any) -> None:
        if not isinstance(bundle, dict):
            raise TypeError(f"Expected a dict bundle in joblib file, got {type(bundle).__name__}.")
        required_keys = {"tfidf", "model", "routing_map"}
        missing = required_keys - set(bundle.keys())
        if missing:
            raise KeyError(f"Saved model bundle is missing required keys: {sorted(missing)}")
        if bundle.get("text_col", "text_masked") != "text_masked":
            raise ValueError(
                f"Inference pipeline expects text_col='text_masked', found '{bundle.get('text_col')}'."
            )

    def _preprocess(self, raw_text: str) -> str:
        """Exact training-time preprocessing for `text_masked` (stateless, zero NLTK)."""
        return mask_text(light_clean(raw_text))

    def _count_meaningful_known_words(self, cleaned_text: str) -> tuple[int, int]:
        """
        Return (total_tokens, meaningful_known_words).
        Excludes masking placeholders (_num_, _date_, etc.) so pure number/date pages
        cannot bypass the short-document guard.
        """
        tokens = self._tokenizer(cleaned_text)
        meaningful_known = sum(
            1 for tok in tokens
            if tok in self._vocab and tok not in MASK_PLACEHOLDERS
        )
        return len(tokens), meaningful_known

    def _build_top_candidates(self, probs: np.ndarray, top_k: int) -> List[Dict[str, Any]]:
        k = max(1, min(int(top_k), len(self._classes)))
        top_indices = np.argsort(probs)[::-1][:k]
        candidates: List[Dict[str, Any]] = []
        for idx in top_indices:
            theme = str(self._classes[int(idx)])
            dept, reason = self.routing_map[theme]
            candidates.append({
                "theme": theme,
                "department": dept,
                "confidence": round(float(probs[int(idx)]), 4),
                "routing_reason": reason,
            })
        return candidates

    def predict(
        self,
        raw_text: Optional[str],
        threshold: Optional[float] = None,
        min_known_words: Optional[int] = None,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Classify a single document and route it to a department or Human Review Queue.
        """
        th = self.confidence_threshold if threshold is None else float(threshold)
        min_words = self.min_known_words if min_known_words is None else int(min_known_words)
        k = self.top_k if top_k is None else int(top_k)

        # --- GUARD 1: Empty or non-string input (OCR failure / blank file) ---
        if raw_text is None or not isinstance(raw_text, str) or not raw_text.strip():
            return {
                "routing_status": "HUMAN_REVIEW",
                "reason_code": "EMPTY_TEXT",
                "assigned_department": HUMAN_REVIEW_QUEUE,
                "suggested_department": None,
                "predicted_theme": None,
                "confidence": 0.0,
                "threshold_used": round(th, 4),
                "routing_reason": "Empty or unreadable document text (possible OCR failure).",
                "top_candidates": [],
                "diagnostics": {
                    "raw_chars": 0,
                    "total_tokens": 0,
                    "meaningful_known_words": 0,
                    "tfidf_nnz": 0,
                },
            }

        cleaned = self._preprocess(raw_text)
        total_tokens, meaningful_known = self._count_meaningful_known_words(cleaned)
        X_vec = self.tfidf.transform([cleaned])
        nnz = int(X_vec.nnz)

        diagnostics = {
            "raw_chars": len(raw_text),
            "total_tokens": total_tokens,
            "meaningful_known_words": meaningful_known,
            "tfidf_nnz": nnz,
        }

        # --- GUARD 2: Zero recognizable vocabulary tokens (garbled OCR / non-English) ---
        if nnz == 0 or meaningful_known == 0:
            return {
                "routing_status": "HUMAN_REVIEW",
                "reason_code": "UNRECOGNIZABLE_TEXT",
                "assigned_department": HUMAN_REVIEW_QUEUE,
                "suggested_department": None,
                "predicted_theme": None,
                "confidence": 0.0,
                "threshold_used": round(th, 4),
                "routing_reason": (
                    "No recognizable English vocabulary tokens extracted "
                    "(check document language or OCR quality)."
                ),
                "top_candidates": [],
                "diagnostics": diagnostics,
            }

        # Run calibrated classifier
        probs = self.model.predict_proba(X_vec)[0]
        top_candidates = self._build_top_candidates(probs, k)
        best = top_candidates[0]
        pred_theme = best["theme"]
        suggested_dept = best["department"]
        dept_reason = best["routing_reason"]
        conf = float(probs[int(np.argmax(probs))])

        # --- GUARD 3: Too-short document (< min_known_words meaningful known words) ---
        # Still returns Top-3 suggestions so the reviewer can route in 1 click.
        if meaningful_known < min_words:
            return {
                "routing_status": "HUMAN_REVIEW",
                "reason_code": "TOO_SHORT",
                "assigned_department": HUMAN_REVIEW_QUEUE,
                "suggested_department": suggested_dept,
                "predicted_theme": pred_theme,
                "confidence": round(conf, 4),
                "threshold_used": round(th, 4),
                "routing_reason": (
                    f"Document too short ({meaningful_known} known words < {min_words} minimum). "
                    f"Suggested department: {suggested_dept}."
                ),
                "top_candidates": top_candidates,
                "diagnostics": diagnostics,
            }

        # --- GUARD 4: Low calibrated confidence (< threshold) ---
        if conf < th:
            return {
                "routing_status": "HUMAN_REVIEW",
                "reason_code": "LOW_CONFIDENCE",
                "assigned_department": HUMAN_REVIEW_QUEUE,
                "suggested_department": suggested_dept,
                "predicted_theme": pred_theme,
                "confidence": round(conf, 4),
                "threshold_used": round(th, 4),
                "routing_reason": (
                    f"Low confidence ({conf:.1%} < {th:.0%} threshold). "
                    f"Suggested department: {suggested_dept}."
                ),
                "top_candidates": top_candidates,
                "diagnostics": diagnostics,
            }

        # --- ALL GUARDS PASSED -> AUTO-ROUTED ---
        return {
            "routing_status": "AUTO_ROUTED",
            "reason_code": "HIGH_CONFIDENCE",
            "assigned_department": suggested_dept,
            "suggested_department": suggested_dept,
            "predicted_theme": pred_theme,
            "confidence": round(conf, 4),
            "threshold_used": round(th, 4),
            "routing_reason": dept_reason,
            "top_candidates": top_candidates,
            "diagnostics": diagnostics,
        }

    def predict_batch(
        self,
        raw_texts: Iterable[Optional[str]],
        threshold: Optional[float] = None,
        min_known_words: Optional[int] = None,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Classify and route multiple documents while preserving all edge-case guards."""
        return [
            self.predict(
                text,
                threshold=threshold,
                min_known_words=min_known_words,
                top_k=top_k,
            )
            for text in raw_texts
        ]

    def get_info(self) -> Dict[str, Any]:
        """Return router configuration summary for UI/health-check endpoints."""
        return {
            "bundle_path": str(self.bundle_path),
            "n_themes": len(self._classes),
            "n_departments": len({v[0] for v in self.routing_map.values()}),
            "default_threshold": self.confidence_threshold,
            "bundle_val_threshold": self.bundle_threshold,
            "min_known_words": self.min_known_words,
            "top_k": self.top_k,
            "vocab_size": len(self._vocab),
            "svc_C": self.svc_C,
        }


# ==============================================================================
# QUICK CLI SMOKE TEST (RUN IN POWERSHELL: `python inference.py`)
# ==============================================================================
if __name__ == "__main__":
    import json

    router = DocumentRouter()
    print("=== ROUTER LOADED ===")
    print(json.dumps(router.get_info(), indent=2))

    samples = {
        "1_EMPTY_OCR": "    ",
        "2_GARBAGE_NUMBERS": "### 12345 2024-05-01 $5,000 @@@ !!!",
        "3_TOO_SHORT": "Please find attached the signed NDA agreement.",
        "4_VALID_NDA": (
            "NON-DISCLOSURE AGREEMENT. This Confidentiality and Non-Disclosure Agreement is entered "
            "into by and between the Disclosing Party and the Receiving Party. The Receiving Party "
            "agrees to hold all Confidential Information in strict confidence and shall not disclose "
            "proprietary technical data, trade secrets, or business records to any third party without "
            "prior written consent from legal counsel."
        ),
    }

    print("\n=== EDGE-CASE & ROUTING SMOKE TESTS ===")
    for name, text in samples.items():
        out = router.predict(text)
        print(f"\n--- {name} ---")
        print(
            f"Status: {out['routing_status']} ({out['reason_code']}) | "
            f"Assigned: {out['assigned_department']} | "
            f"Theme: {out['predicted_theme']} ({out['confidence']:.2%})"
        )
        print(f"Reason: {out['routing_reason']}")
        print(f"Diagnostics: {out['diagnostics']}")
        if out["top_candidates"]:
            cands = ", ".join(
                f"{c['theme']}->{c['department']} ({c['confidence']:.1%})"
                for c in out["top_candidates"]
            )
            print(f"Top-3: {cands}")
