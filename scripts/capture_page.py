#!/usr/bin/env python3
"""Capture a real local web application page with Chromium."""
from __future__ import annotations
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: capture_page.py URL OUTPUT_PNG")
    url, output = sys.argv[1:]
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1600, "height": 1100}, device_scale_factor=1)
        page.goto(url, wait_until="domcontentloaded", timeout=90000)
        page.wait_for_selector('[data-testid="stApp"]', timeout=60000)
        page.wait_for_timeout(10000)
        page.screenshot(path=str(target), full_page=True, animations="disabled")
        browser.close()

if __name__ == "__main__":
    main()
