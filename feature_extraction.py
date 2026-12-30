"""
URL Feature Extraction for Phishing Detection.

Extracts features following the segmentation-based approach of:
  Aung and Yamana, "Segmentation-based Phishing URL Detection," WI-IAT 2021.
  Aung and Yamana, "PhiSN: Phishing URL Detection Using Segmentation and NLP Features," JIP 2024.
"""

import re
import math
from urllib.parse import urlparse


def extract_url_features(url: str) -> dict:
    """Extract a feature vector from a single URL."""
    try:
        parsed = urlparse(url if "://" in url else f"http://{url}")
    except Exception:
        parsed = urlparse(f"http://{url}")

    domain = parsed.netloc or ""
    path = parsed.path or ""
    query = parsed.query or ""
    full = url

    features = {}

    # --- Length-based features ---
    features["url_length"] = len(full)
    features["domain_length"] = len(domain)
    features["path_length"] = len(path)
    features["query_length"] = len(query)

    # --- Count-based features ---
    features["num_dots_domain"] = domain.count(".")
    features["num_hyphens_domain"] = domain.count("-")
    features["num_underscores_url"] = full.count("_")
    features["num_slashes_path"] = path.count("/")
    features["num_digits_domain"] = sum(c.isdigit() for c in domain)
    features["num_digits_url"] = sum(c.isdigit() for c in full)
    features["num_special_chars"] = sum(
        not c.isalnum() and c not in "./-_:?" for c in full
    )
    features["num_subdomains"] = max(0, domain.count(".") - 1)
    features["num_query_params"] = query.count("&") + (1 if query else 0)

    # --- Ratio features ---
    features["digit_ratio_url"] = (
        features["num_digits_url"] / len(full) if full else 0
    )
    features["special_char_ratio"] = (
        features["num_special_chars"] / len(full) if full else 0
    )

    # --- Entropy features ---
    features["url_entropy"] = _shannon_entropy(full)
    features["domain_entropy"] = _shannon_entropy(domain)
    features["path_entropy"] = _shannon_entropy(path)

    # --- Boolean features ---
    features["has_ip_address"] = int(bool(re.match(r"\d+\.\d+\.\d+\.\d+", domain)))
    features["has_at_symbol"] = int("@" in full)
    features["has_double_slash_redirect"] = int("//" in full[8:]) if len(full) > 8 else 0
    features["uses_https"] = int(parsed.scheme == "https")
    features["has_port"] = int(bool(re.search(r":\d+", domain)))

    # --- Segmentation-based features (inspired by Aung & Yamana) ---
    tokens = _segment_url(domain + path)
    features["num_tokens"] = len(tokens)
    features["avg_token_length"] = (
        sum(len(t) for t in tokens) / len(tokens) if tokens else 0
    )
    features["max_token_length"] = max((len(t) for t in tokens), default=0)
    features["token_entropy"] = _shannon_entropy("".join(tokens))

    # --- TLD features ---
    tld = domain.rsplit(".", 1)[-1] if "." in domain else ""
    features["tld_length"] = len(tld)
    features["tld_is_common"] = int(tld.lower() in {
        "com", "org", "net", "edu", "gov", "io", "co", "uk", "jp", "de"
    })

    return features


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    freq = {}
    for c in s:
        freq[c] = freq.get(c, 0) + 1
    n = len(s)
    return -sum((count / n) * math.log2(count / n) for count in freq.values())


def _segment_url(text: str) -> list:
    """Simple word segmentation: split on non-alphanumeric and by camelCase."""
    parts = re.split(r"[^a-zA-Z0-9]+", text)
    tokens = []
    for part in parts:
        if not part:
            continue
        sub = re.sub(r"([a-z])([A-Z])", r"\1 \2", part).split()
        tokens.extend(t.lower() for t in sub if len(t) > 1)
    return tokens


def get_feature_names() -> list:
    """Return ordered list of feature names."""
    sample = extract_url_features("http://example.com/path?q=1")
    return sorted(sample.keys())
