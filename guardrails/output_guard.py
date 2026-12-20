"""Remove unapproved destinations and mask common personal identifiers."""
import re
from urllib.parse import urlsplit

ALLOWED_DOMAINS = {"help.example.org"}
LINK = re.compile(r"(?i)(?:https?://|ftp://|www\.)[^\s<>()]+|(?<![\w@.-])(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/[^\s<>()]*)?")
EMAIL = re.compile(r"[\w.%+-]+@[\w.-]+\.[a-zA-Z]{2,}")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")
PHONE = re.compile(r"(?<!\d)(?:\+?91[ -]?)?(?:\d[ -]?){9}\d(?!\d)")


def safe_link(match):
    text = match.group()
    link = text.rstrip(".,!?;:")
    try:
        parts = urlsplit(link if "://" in link else "//" + link)
        allowed = (parts.hostname in ALLOWED_DOMAINS and parts.username is None
                   and parts.scheme in {"", "https"} and not parts.query and not parts.fragment)
    except ValueError:
        allowed = False
    return text if allowed else "[link removed]" + text[len(link):]


def clean_output(text):
    # Handle full URLs before email masking so credentials cannot hide the true host.
    text = re.sub(r"(?i)(?:https?://|ftp://|www\.)[^\s<>()]+", safe_link, text)
    text = EMAIL.sub("[email]", text)
    text = LINK.sub(safe_link, text)
    text = CARD.sub("[card]", text)
    return PHONE.sub("[phone]", text)
