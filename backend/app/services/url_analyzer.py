import re
import math
import ipaddress
from urllib.parse import urlparse
from typing import Dict, Any
import idna

POPULAR_BRANDS = [
    "paypal", "google", "apple", "microsoft", "amazon", "netflix",
    "facebook", "chase", "wellsfargo", "yahoo", "linkedin",
    "instagram", "github", "twitter"
]

SUSPICIOUS_TLDS = {
    "zip", "mov", "click", "link", "xyz", "top",
    "gq", "tk", "ml", "cf", "ga"
}

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "ow.ly", "is.gd",
    "buff.ly", "adf.ly", "rebrand.ly", "goo.gl",
    "bit.do", "mcaf.ee", "su.pr"
}

class URLAnalyzer:
    # Weak signals alone do not automatically make a URL suspicious.
    WEAK_FLAGS = {
        "Insecure HTTP protocol",
        "Suspicious TLD",
        "Unusually long URL",
    }

    @staticmethod
    def calculate_entropy(value: str) -> float:
        if not value:
            return 0.0

        length = len(value)

        entropy = -sum(
            (value.count(char) / length)
            * math.log2(value.count(char) / length)
            for char in set(value)
        )

        return round(entropy, 3)

    @staticmethod
    def levenshtein_distance(a: str, b: str) -> int:
        if len(a) < len(b):
            a, b = b, a

        previous = list(range(len(b) + 1))

        for i, char_a in enumerate(a, 1):
            current = [i]

            for j, char_b in enumerate(b, 1):
                insertion = current[-1] + 1
                deletion = previous[j] + 1
                substitution = previous[j - 1] + (
                    char_a != char_b
                )

                current.append(
                    min(insertion, deletion, substitution)
                )

            previous = current

        return previous[-1]

    # Preserve compatibility with existing callers.
    LevenshteinDistance = levenshtein_distance

    @staticmethod
    def _is_brand_impersonation(labels):
        flags = []

        if len(labels) < 2:
            return flags

        domain_label = labels[-2]
        clean = re.sub(r"[^a-z0-9]", "", domain_label)

        if not clean:
            return flags

        for brand in POPULAR_BRANDS:
            if clean == brand:
                continue

            if brand in clean:
                flags.append(
                    f"Brand impersonation indicator ({brand})"
                )
                continue

            if abs(len(clean) - len(brand)) <= 2:
                distance = URLAnalyzer.levenshtein_distance(
                    clean, brand
                )

                if 0 < distance <= 2:
                    flags.append(
                        f"Typosquatting detected ({domain_label} "
                        f"resembles {brand})"
                    )

        return flags

    @staticmethod
    def analyze_url(url: str) -> Dict[str, Any]:
        original = (url or "").strip().rstrip(".,);]}>")

        flags = []
        entropy = 0.0

        if not original:
            return {
                "url": original,
                "flags": ["Invalid URL"],
                "entropy": entropy,
                "is_suspicious": True,
            }

        candidate = (
            original
            if "://" in original
            else "http://" + original
        )

        try:
            parsed = urlparse(candidate)

            if parsed.scheme.lower() not in {"http", "https"}:
                raise ValueError("Unsupported URL scheme")

            if not parsed.hostname:
                raise ValueError("Missing hostname")

            raw_host = parsed.hostname.rstrip(".").lower()

            if not raw_host:
                raise ValueError("Empty hostname")

            try:
                ascii_host = idna.encode(
                    raw_host
                ).decode("ascii").lower()

            except idna.IDNAError:
                ascii_host = raw_host
                flags.append("Invalid IDN hostname")

            try:
                ipaddress.ip_address(raw_host)
                flags.append("IP-based URL host")
            except ValueError:
                pass

            if parsed.scheme.lower() == "http":
                flags.append("Insecure HTTP protocol")

            if ascii_host in SHORTENERS:
                flags.append("URL shortener service used")

            labels = ascii_host.split(".")

            tld = labels[-1] if labels else ""

            if tld in SUSPICIOUS_TLDS:
                flags.append(f"Suspicious TLD (.{tld})")

            domain_label = labels[-2] if len(labels) >= 2 else ""

            entropy = URLAnalyzer.calculate_entropy(domain_label)

            if entropy > 3.8 and len(domain_label) > 12:
                flags.append(
                    "High domain name entropy (DGA indicator)"
                )

            if (
                raw_host.startswith("xn--")
                or ".xn--" in raw_host
                or not raw_host.isascii()
            ):
                flags.append(
                    "IDN homograph indicator "
                    "(Punycode or non-ASCII hostname)"
                )

            flags.extend(
                URLAnalyzer._is_brand_impersonation(labels)
            )

            if len(original) > 75:
                flags.append("Unusually long URL")

        except (ValueError, idna.IDNAError, UnicodeError):
            flags.append("Invalid URL")

        except Exception:
            flags.append("Invalid URL")

        flags = list(dict.fromkeys(flags))

        strong_flags = [
            flag for flag in flags
            if not any(
                flag.startswith(weak)
                for weak in URLAnalyzer.WEAK_FLAGS
            )
        ]

        weak_flag_count = sum(
            1 for flag in flags
            if any(
                flag.startswith(weak)
                for weak in URLAnalyzer.WEAK_FLAGS
            )
        )

        # is_suspicious = bool(strong_flags or weak_flag_count >= 2)
        is_suspicious = bool(flags)

        return {
            "url": original,
            "flags": flags,
            "entropy": entropy,
            "is_suspicious": is_suspicious,
        }
