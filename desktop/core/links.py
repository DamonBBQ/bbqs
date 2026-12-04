"""Official-page opener.

The reference ``Downloader`` opened ``config['target_game']['download_page']``
which did not exist in its YAML.  This version validates an https URL from the
typed config and never downloads or executes anything.
"""

from __future__ import annotations

import logging
import webbrowser
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


class LinkError(ValueError):
    pass


def open_official_page(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise LinkError(f"refusing to open a non-https URL: {url!r}")
    logger.info("opening official page: %s", url)
    return webbrowser.open(url)
