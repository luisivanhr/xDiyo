"""Exercise the installed builder's file import, fold summary and save endpoints."""

import json
from pathlib import Path

import pytest

from xdiyo_analytics.ui.server import launch_ui


def test_zoo_recipes_roundtrip_in_browser(tmp_path):
    api = pytest.importorskip("playwright.sync_api")
    recipes = Path(__file__).resolve().parents[2] / "examples/recipes/first-xgb-zoo"
    handle = launch_ui(tmp_path, open_browser=False)
    try:
        with api.sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page()
            page.goto(handle.url)
            page.locator('a[data-stage="features"]').wait_for()
            for file in sorted(recipes.glob("*.json")):
                original = json.loads(file.read_text("utf8"))
                contract = original["config"]["first_xgb_zoo"]
                with page.expect_response(
                    lambda r: r.url.endswith("/api/export") and r.ok
                ):
                    page.locator("#import-file").set_input_files(str(file))
                page.locator('a[data-stage="features"]').click()
                assert contract["columns"][-1] in page.locator("#content").inner_text()
                page.locator('a[data-stage="model"]').click()
                assert (
                    contract["folds"][-1]["fit_origin_utc"]
                    in page.locator("#content").inner_text()
                )
                with page.expect_response(
                    lambda r: r.url.endswith("/api/save")
                ) as saved:
                    page.locator("#save-recipe").click()
                path = Path(saved.value.json()["path"])
                assert json.loads(path.read_text("utf8")) == original
                page.locator("#open-recipe").click()
                saved_row = page.locator("#modal .saved-run").filter(has_text=original["name"])
                with page.expect_response(lambda r: r.url.endswith("/api/open")) as opened:
                    saved_row.get_by_role("button", name="Open").click()
                assert opened.value.json()["recipe"] == original
                assert page.get_by_text("Recipe opened.", exact=True).is_visible()
            browser.close()
    finally:
        handle.close()
