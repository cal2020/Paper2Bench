"""Turn a JSON document into one self-contained HTML page that works offline.

A page holds its own data, style and script. It loads nothing, sends nothing and
runs no text from the data: the data sits in an inert JSON block, and the
content policy allows only the exact style and script of the packaged template.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import re
from pathlib import Path

TEMPLATES = Path(__file__).with_name("templates")
MAX_PAGE_BYTES = 32 * 1024 * 1024
_BLOCK = re.compile(r"<(style|script)>(.*?)</\1>", re.S)


class PageError(ValueError):
    """The document cannot be shown as a page."""


def _inert(value) -> str:
    """JSON that no HTML or JavaScript parser can mistake for markup."""
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    for character in "<>&\u2028\u2029":
        text = text.replace(character, f"\\u{ord(character):04x}")
    return text


def render_page(template: str, document, *, title: str) -> str:
    """Fill ``templates/<template>`` with a document. The template supplies one style and one script block."""
    page = (TEMPLATES / template).read_text(encoding="utf-8")
    page = page.replace("/*PAGE_CSS*/", (TEMPLATES / "page.css").read_text(encoding="utf-8"))
    allowed = {"style": [], "script": []}
    for kind, body in _BLOCK.findall(page):
        digest = base64.b64encode(hashlib.sha256(body.encode("utf-8")).digest()).decode("ascii")
        allowed[kind].append(f"'sha256-{digest}'")
    policy = ("default-src 'none'; img-src data:; base-uri 'none'; form-action 'none'; "
              f"style-src {' '.join(allowed['style']) or chr(39) + 'none' + chr(39)}; "
              f"script-src {' '.join(allowed['script']) or chr(39) + 'none' + chr(39)}")
    values = {"PAGE_POLICY": html.escape(policy), "PAGE_TITLE": html.escape(" ".join(title.split())[:200]), "PAGE_DATA": _inert(document)}
    for name in values:
        if page.count("{{" + name + "}}") != 1:
            raise PageError(f"Template {template} needs exactly one {name} placeholder")
    # One pass, so a placeholder written inside a value is never filled in.
    page = re.sub(r"\{\{(" + "|".join(values) + r")\}\}", lambda match: values[match[1]], page)
    if len(page.encode("utf-8", "surrogatepass")) > MAX_PAGE_BYTES:
        raise PageError("This document is too large to show as one page")
    return page
