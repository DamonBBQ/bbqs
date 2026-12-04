"""Safe URL opener.

Validates an https URL from the typed config before handing it to the system
browser; it never downloads or executes anything.
"""

from __future__ import annotations

import logging
import webbrowser
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


class LinkError(ValueError):
    pass


def open_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise LinkError(f"refusing to open a non-https URL: {url!r}")
    logger.info("opening URL: %s", url)
    return webbrowser.open(url)
