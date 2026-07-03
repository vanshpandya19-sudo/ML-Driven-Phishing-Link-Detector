"""
src/feature_extractor.py
------------------------
Extracts numerical features from raw URL strings.
These features are used by every ML model in the pipeline.
"""

import re
import numpy as np
import pandas as pd
from urllib.parse import urlparse


# ── Suspicious keyword list ───────────────────────────────────────────────────
SUSPICIOUS_KEYWORDS = ["login", "verify", "secure", "update", "bank",
                       "account", "signin", "password", "confirm", "wallet"]


# ── Individual feature functions ──────────────────────────────────────────────

def url_length(url: str) -> int:
    """Total character length of the URL (longer = more suspicious)."""
    return len(url)


def num_dots(url: str) -> int:
    """Count of '.' characters — many dots suggest subdomain abuse."""
    return url.count(".")


def num_hyphens(url: str) -> int:
    """Count of '-' characters — hyphens often appear in spoofed domains."""
    return url.count("-")


def has_https(url: str) -> int:
    """1 if HTTPS, 0 if HTTP — phishing sites often skip HTTPS."""
    return 1 if url.startswith("https://") else 0


def num_digits(url: str) -> int:
    """Count of numeric digits in the URL."""
    return sum(c.isdigit() for c in url)


def num_special_chars(url: str) -> int:
    """Count of special characters (@, ?, =, &, !, %, +, ~)."""
    return len(re.findall(r"[@?=&!%+~]", url))


def has_suspicious_keywords(url: str) -> int:
    """1 if any suspicious keyword is present in the URL, else 0."""
    url_lower = url.lower()
    return int(any(kw in url_lower for kw in SUSPICIOUS_KEYWORDS))


def domain_length(url: str) -> int:
    """Length of the domain/netloc part only."""
    try:
        parsed = urlparse(url)
        return len(parsed.netloc)
    except Exception:
        return 0


def path_length(url: str) -> int:
    """Length of the path portion of the URL."""
    try:
        parsed = urlparse(url)
        return len(parsed.path)
    except Exception:
        return 0


def num_subdomains(url: str) -> int:
    """
    Number of subdomains.
    e.g., 'secure.login.paypal.tk' → 2 subdomains before the registered domain.
    """
    try:
        netloc = urlparse(url).netloc
        # Remove port if present
        netloc = netloc.split(":")[0]
        parts  = netloc.split(".")
        return max(0, len(parts) - 2)
    except Exception:
        return 0


def has_ip_address(url: str) -> int:
    """1 if the URL uses an IP address instead of a domain name."""
    ip_pattern = re.compile(
        r"(http[s]?://)(\d{1,3}\.){3}\d{1,3}"
    )
    return 1 if ip_pattern.match(url) else 0


def num_at_symbols(url: str) -> int:
    """Count '@' — used in phishing to confuse browsers about the real host."""
    return url.count("@")


# ── Master extractor ──────────────────────────────────────────────────────────

FEATURE_NAMES = [
    "url_length",
    "num_dots",
    "num_hyphens",
    "has_https",
    "num_digits",
    "num_special_chars",
    "has_suspicious_keywords",
    "domain_length",
    "path_length",
    "num_subdomains",
    "has_ip_address",
    "num_at_symbols",
]


def extract_features(url: str) -> np.ndarray:
    """
    Extract all features from a single URL string.

    Returns
    -------
    np.ndarray of shape (12,)
    """
    features = [
        url_length(url),
        num_dots(url),
        num_hyphens(url),
        has_https(url),
        num_digits(url),
        num_special_chars(url),
        has_suspicious_keywords(url),
        domain_length(url),
        path_length(url),
        num_subdomains(url),
        has_ip_address(url),
        num_at_symbols(url),
    ]
    return np.array(features, dtype=float)


def extract_features_bulk(urls) -> pd.DataFrame:
    """
    Extract features for a list / Series of URLs.

    Parameters
    ----------
    urls : list or pd.Series

    Returns
    -------
    pd.DataFrame with one column per feature
    """
    rows = [extract_features(u) for u in urls]
    return pd.DataFrame(rows, columns=FEATURE_NAMES)
