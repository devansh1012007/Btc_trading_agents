#!/usr/bin/env python3
"""Capture the running Trade Map UI on its deterministic synthetic replay."""
from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def save(page, output: Path) -> None:
    page.wait_for_timeout(1400)
    page.screenshot(path=str(output), full_page=True, animations="disabled")
    if not output.exists() or output.stat().st_size < 40_000:
        raise RuntimeError(f"Screenshot was empty or unexpectedly small: {output}")
    print(f"Captured {output.name} ({output.stat().st_size:,} bytes)")


def open_tab(page, name: str) -> None:
    tab = page.get_by_role("tab", name=name)
    if tab.count():
        tab.click()
    else:
        page.get_by_text(name, exact=True).click()
    page.wait_for_timeout(1800)


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: capture_trade_map_gallery.py URL OUTPUT_DIR")
    url, output_dir_arg = sys.argv[1:]
    output_dir = Path(output_dir_arg)
    output_dir.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(
            viewport={"width": 1920, "height": 1400},
            device_scale_factor=1,
            color_scheme="dark",
        )
        page.goto(url, wait_until="domcontentloaded", timeout=120_000)
        page.locator('[data-testid="stApp"]').wait_for(state="visible", timeout=90_000)
        page.get_by_text("BTC/USDT", exact=False).wait_for(state="visible", timeout=90_000)
        page.get_by_text("Synthetic data.", exact=False).wait_for(state="visible", timeout=90_000)
        page.locator('[data-testid="stPlotlyChart"]').first.wait_for(
            state="visible", timeout=90_000
        )
        page.wait_for_timeout(4_000)

        save(page, output_dir / "trade-map-overview.png")

        open_tab(page, "Decisions")
        page.locator('[data-testid="stPlotlyChart"]').first.wait_for(
            state="visible", timeout=30_000
        )
        save(page, output_dir / "trade-map-decisions.png")

        open_tab(page, "Equity")
        page.locator('[data-testid="stPlotlyChart"]').first.wait_for(
            state="visible", timeout=30_000
        )
        save(page, output_dir / "trade-map-equity.png")

        open_tab(page, "Trades")
        save(page, output_dir / "trade-map-trades.png")
        browser.close()


if __name__ == "__main__":
    main()
