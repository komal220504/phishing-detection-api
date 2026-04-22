from dataclasses import dataclass
from urllib.parse import urlparse
import re
import joblib
from pathlib import Path

# -----------------------------
# CONFIG
# -----------------------------

MODEL_PATH = Path("models/url_model.pkl")

TRUSTED_DOMAINS = {
    "google.com",
    "youtube.com",
    "gmail.com",
    "microsoft.com",
    "apple.com",
    "amazon.com",
    "github.com",
    "wikipedia.org",
    "linkedin.com",
}

_model = None
_vectorizer = None


# -----------------------------
# DATA CLASS
# -----------------------------

@dataclass
class PredictionResult:
    prediction: str
    probability: float
    url_probability: float
    image_probability: float = None
    ocr_probability: float = None
    ocr_text: str = None


# -----------------------------
# MODEL LOADER
# -----------------------------

def load_ml_model():
    global _model, _vectorizer

    if _model is None or _vectorizer is None:
        if MODEL_PATH.exists():
            _model, _vectorizer = joblib.load(MODEL_PATH)
        else:
            _model, _vectorizer = None, None

    return _model, _vectorizer


# -----------------------------
# HELPER FUNCTIONS
# -----------------------------

def normalize_url(url: str) -> str:
    url = (url or "").strip()
    if url and "://" not in url:
        url = "https://" + url
    return url


def extract_hostname(url: str) -> str:
    parsed = urlparse(normalize_url(url))
    return (parsed.hostname or "").lower()


def is_trusted_domain(url: str) -> bool:
    hostname = extract_hostname(url)
    return any(
        hostname == domain or hostname.endswith("." + domain)
        for domain in TRUSTED_DOMAINS
    )


# -----------------------------
# HEURISTIC ENGINE
# -----------------------------

def heuristic_url_risk(url: str) -> float:
    normalized = normalize_url(url)
    parsed = urlparse(normalized)
    hostname = extract_hostname(normalized)

    if not hostname:
        return 0.95

    score = 0.0
    text = (hostname + parsed.path + parsed.query).lower()

    suspicious_keywords = [
        "login","verify","secure","update","account",
        "signin","confirm","password","bank","wallet",
        "alert","billing","invoice","suspend"
    ]

    brands = [
        "paypal","google","facebook","amazon",
        "microsoft","apple","netflix","bank"
    ]

    if re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", hostname):
        score += 0.6

    if hostname.count(".") >= 3:
        score += 0.2

    if "-" in hostname:
        score += 0.2

    if "@" in normalized:
        score += 0.6

    if len(normalized) > 75:
        score += 0.15

    if not normalized.startswith("https"):
        score += 0.15

    keyword_hits = sum(k in text for k in suspicious_keywords)
    score += min(keyword_hits * 0.15, 0.6)

    if any(b in text for b in brands) and not is_trusted_domain(normalized):
        score += 0.5

    if re.search(r"[0-9]{3,}", hostname):
        score += 0.2

    if any(x in hostname for x in ["bit.ly","tinyurl","t.co"]):
        score += 0.5

    if is_trusted_domain(normalized):
        score = min(score, 0.05)

    return max(0.0, min(score, 1.0))


# -----------------------------
# ML + HEURISTIC COMBINATION
# -----------------------------

def predict_url_probability(url: str) -> float:
    model, vectorizer = load_ml_model()

    heuristic_prob = heuristic_url_risk(url)

    # If ML model not available → fallback
    if model is None:
        return heuristic_prob

    try:
        X = vectorizer.transform([url])
        ml_prob = model.predict_proba(X)[0][1]

        # 🔥 Hybrid fusion (IMPORTANT)
        final_prob = (0.6 * ml_prob) + (0.4 * heuristic_prob)

        return float(final_prob)

    except Exception:
        return heuristic_prob


# -----------------------------
# MAIN PREDICTION
# -----------------------------

def predict_phishing(url: str = None, image_bytes: bytes = None) -> PredictionResult:
    url_prob = predict_url_probability(url) if url else 0.0

    # 🔥 Better threshold tuning
    if url_prob >= 0.5:
        prediction = "Phishing"
    else:
        prediction = "Legitimate"

    return PredictionResult(
        prediction=prediction,
        probability=url_prob,
        url_probability=url_prob,
        image_probability=None,
        ocr_probability=None,
        ocr_text=None,
    )


# -----------------------------
# API SAFE FUNCTIONS
# -----------------------------

def get_runtime_diagnostics():
    if MODEL_PATH.exists():
        return ["ML model loaded + heuristic mode"]
    else:
        return ["Heuristic mode only (ML model missing)"]


def get_warmup_status():
    return {"state": "ready", "message": "System ready"}


def start_background_warmup():
    pass