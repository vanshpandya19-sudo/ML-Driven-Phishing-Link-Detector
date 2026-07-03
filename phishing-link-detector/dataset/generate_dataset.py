"""
generate_dataset.py
-------------------
Generates a synthetic dataset of phishing and legitimate URLs.
Run this script once to create 'urls_dataset.csv' in the dataset/ folder.
"""

import pandas as pd
import numpy as np
import random
import string

# ── Reproducibility ──────────────────────────────────────────────────────────
random.seed(42)
np.random.seed(42)

# ── Legitimate URL templates ──────────────────────────────────────────────────
LEGIT_DOMAINS = [
    "google.com", "facebook.com", "youtube.com", "amazon.com", "wikipedia.org",
    "twitter.com", "instagram.com", "linkedin.com", "microsoft.com", "apple.com",
    "github.com", "stackoverflow.com", "reddit.com", "netflix.com", "spotify.com",
    "dropbox.com", "slack.com", "zoom.us", "salesforce.com", "adobe.com",
]

LEGIT_PATHS = [
    "/", "/about", "/contact", "/products", "/services", "/blog",
    "/news", "/help", "/support", "/faq", "/pricing", "/docs",
    "/search?q=python", "/user/profile", "/home", "/careers",
]

# ── Phishing URL components ───────────────────────────────────────────────────
PHISHING_KEYWORDS = ["login", "verify", "secure", "update", "bank", "account",
                     "signin", "password", "confirm", "wallet", "paypal", "ebay"]

PHISHING_TLDS     = [".tk", ".ml", ".ga", ".cf", ".xyz", ".top", ".click", ".link"]

RANDOM_SUBDOMAINS = ["secure", "login", "verify", "account", "update",
                     "banking", "support", "service", "auth", "portal"]


def random_string(length=8):
    """Return a random lowercase alphanumeric string."""
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=length))


def generate_legitimate_url():
    """Construct a realistic-looking legitimate URL."""
    domain = random.choice(LEGIT_DOMAINS)
    path   = random.choice(LEGIT_PATHS)
    scheme = "https" if random.random() > 0.1 else "http"
    return f"{scheme}://{domain}{path}"


def generate_phishing_url():
    """Construct a realistic-looking phishing URL with suspicious traits."""
    style = random.choice(["subdomain", "hyphen", "keyword_path", "random_domain"])

    if style == "subdomain":
        subdomain = random.choice(RANDOM_SUBDOMAINS)
        legit     = random.choice(LEGIT_DOMAINS).replace(".com", "")
        tld       = random.choice(PHISHING_TLDS)
        url       = f"http://{subdomain}.{legit}{tld}/{random.choice(PHISHING_KEYWORDS)}"

    elif style == "hyphen":
        legit = random.choice(LEGIT_DOMAINS).replace(".com", "")
        extra = random.choice(PHISHING_KEYWORDS)
        tld   = random.choice(PHISHING_TLDS)
        url   = f"http://{legit}-{extra}{tld}/{random_string(6)}.php"

    elif style == "keyword_path":
        rand_domain = random_string(10)
        tld         = random.choice(PHISHING_TLDS)
        keyword     = random.choice(PHISHING_KEYWORDS)
        url         = f"http://{rand_domain}{tld}/{keyword}/{''.join(random.choices(string.digits, k=6))}"

    else:  # random_domain with IP-like pattern
        ip  = ".".join(str(random.randint(1, 255)) for _ in range(4))
        kw  = random.choice(PHISHING_KEYWORDS)
        url = f"http://{ip}/{kw}/{random_string(8)}.html"

    return url


# ── Build dataset ─────────────────────────────────────────────────────────────
N_SAMPLES = 2000   # 1000 legit + 1000 phishing

legit_urls    = [generate_legitimate_url() for _ in range(N_SAMPLES // 2)]
phishing_urls = [generate_phishing_url()   for _ in range(N_SAMPLES // 2)]

urls   = legit_urls + phishing_urls
labels = [0] * (N_SAMPLES // 2) + [1] * (N_SAMPLES // 2)   # 0 = legit, 1 = phishing

# Shuffle
combined = list(zip(urls, labels))
random.shuffle(combined)
urls, labels = zip(*combined)

df = pd.DataFrame({"url": list(urls), "label": list(labels)})
df.to_csv("dataset/urls_dataset.csv", index=False)

print(f"✅  Dataset saved → dataset/urls_dataset.csv")
print(f"    Total rows  : {len(df)}")
print(f"    Phishing    : {df['label'].sum()}")
print(f"    Legitimate  : {(df['label'] == 0).sum()}")
