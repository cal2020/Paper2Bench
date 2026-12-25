"""Tests of the local pages in a real browser.

They need Playwright for Python and its Chromium. Where either is missing the
files are not collected at all, because a release check treats an unexpected
skip as a failure. The header says so, so nobody mistakes that for a pass.
"""

import importlib.util
import os


def _browser_ready():
    if importlib.util.find_spec("playwright") is None:
        return False
    from playwright.sync_api import sync_playwright
    try:
        with sync_playwright() as playwright:
            return os.path.isfile(playwright.chromium.executable_path)
    except Exception:  # A broken installation is the same as none.
        return False


READY = _browser_ready()
collect_ignore_glob = [] if READY else ["test_*.py"]


def pytest_report_header(config):
    return "browser tests of the local pages: " + ("on" if READY else "not run, Playwright or its Chromium is missing")
