"""Exercise local UI import, native fields, persistence, execution and report."""

from pathlib import Path
import json
import pytest
from xdiyo_analytics.ui.server import launch_ui
from xdiyo_analytics.ui.staking_examples import examples

pw = pytest.importorskip("playwright.sync_api")


def test_staking_builder(tmp_path):
    (tmp_path / "data/xDiyo_data").mkdir(parents=True)
    ui = launch_ui(tmp_path, open_browser=False)
    try:
        with pw.sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(ui.url)
            page.get_by_role("link", name="Staking replay").click()
            for name, recipe in examples().items():
                page.locator("#examples").select_option(name)
                page.get_by_role("button", name="Save recipe", exact=True).click()
                page.wait_for_function(
                    "document.querySelector('#status').textContent.includes('Saved ') && document.querySelector('#status').textContent.endsWith('.json')"
                )
                page.get_by_role("button", name="Open saved recipe").click()
                page.locator("#saved-list").get_by_role("button", name=name, exact=True).click()
                assert page.locator("#name").input_value() == name
                with page.expect_download() as downloading:
                    page.get_by_role("button", name="Download JSON").click()
                assert json.loads(Path(downloading.value.path()).read_text()) == recipe
            # Changing a nested optional numeric field has to survive export and reopen.
            page.locator("#examples").select_option("64u sticky")
            cap = page.get_by_role("spinbutton", name="Cap", exact=True)
            cap.fill("")
            cap.press("Tab")
            with page.expect_download() as downloading:
                page.get_by_role("button", name="Download JSON").click()
            edited = json.loads(Path(downloading.value.path()).read_text())
            assert (
                edited["replay"]["params"]["variants"]["64u sticky"]["params"]["policy"]["params"]["cap"]
                is None
            )
            page.goto(ui.url)
            with page.expect_navigation():
                page.locator("#import-file").set_input_files(
                    dict(
                        name="edited.json", mimeType="application/json", buffer=json.dumps(edited).encode()
                    )
                )
            assert page.get_by_role("spinbutton", name="Cap", exact=True).input_value() == ""
            page.get_by_role("button", name="Run replay").click()
            page.wait_for_function(
                "document.querySelector('#status').textContent.includes('complete')", timeout=45000
            )
            assert page.frame_locator("iframe").get_by_text("Ticket Stakes", exact=True).first.is_visible()
            assert not errors
            browser.close()
    finally:
        ui.close()
