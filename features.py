import re
from urllib.parse import urlparse

def extract_features(url):
    url = str(url).strip()
    url = url.rstrip("/")
    parsed = urlparse(url if "://" in url else "http://" + url)
    domain = parsed.netloc.lower()
    length = len(url) if len(url) > 0 else 1

    letters = sum(c.isalpha() for c in url)
    digits = sum(c.isdigit() for c in url)
    special = sum(not c.isalnum() for c in url)

    return {
            "URLLength": len(url),
            "DomainLength": len(domain),
            "IsDomainIP": 1 if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}(:\d+)?", domain) else 0,
            "NoOfSubDomain": max(domain.count(".") - 1, 0),
            "TLDLength": len(domain.split(".")[-1]) if "." in domain else 0,
            "IsHTTPS": 1 if parsed.scheme == "https" else 0,
            "NoOfLetters": letters,
            "LetterRatio": letters / length,
            "NoOfDigits": digits,
            "DigitRatio": digits / length,
            "NoOfSpecialChars": special,
            "SpecialCharRatio": special / length,
            "NoOfEquals": url.count("="),
            "NoOfQMarks": url.count("?"),
            "NoOfAmpersands": url.count("&"),
            "NoOfHyphens": domain.count("-"),
            "NoOfDots": url.count("."),
            "HasAtSymbol": 1 if "@" in url else 0,
            "PathLength": len(parsed.path),
        }