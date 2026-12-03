"""Open the native builder, navigate to the report and exercise real Chromium."""
import pytest
from xdiyo_analytics.ui.server import launch_ui

playwright = pytest.importorskip('playwright.sync_api')


def test_binned_report_controls(tmp_path):
    (tmp_path/'data/xDiyo_data').mkdir(parents=True)
    ui=launch_ui(tmp_path,open_browser=False)
    try:
        with playwright.sync_playwright() as p:
            browser=p.chromium.launch()
            page=browser.new_page(viewport={'width':1100,'height':850})
            errors=[]
            page.on('pageerror',lambda error:errors.append(str(error)))
            page.goto(ui.url)
            page.get_by_role('link',name='Binned aggregation explorer').click()
            select=page.get_by_role('combobox',name='Aggregation',exact=True)
            assert select.input_value()=='mean'
            cells=page.locator('.bin-values span')
            assert cells.all_text_contents()==['Missing']*4
            slider=page.get_by_role('slider')
            def scrub(frame):
                slider.press('End')
                for _ in range(24-frame):
                    slider.press('ArrowLeft')
            for frame,expected in [(20,{'mean':'3.25','median':'3','sum':'13','count':'4'}),
                                   (21,{'mean':'3.75','median':'4','sum':'15','count':'4'})]:
                scrub(frame)
                for method,value in expected.items():
                    select.select_option(method)
                    assert cells.nth(1).inner_text()==value
                    assert method.title() in page.locator('.bin-metric').inner_text()
                page.locator('.bin-cell').nth(1).focus()
                assert 'valid A ' + expected['count'] in page.locator('.bin-detail').inner_text()
            assert 'Left 1' in page.locator('.bin-window').inner_text()
            page.get_by_role('button',name='Previous').click()
            assert slider.input_value()=='20'
            page.get_by_role('button',name='Next',exact=True).click()
            assert slider.input_value()=='21'
            page.get_by_role('button',name='Reset').click()
            page.get_by_role('button',name='Play',exact=True).click()
            page.wait_for_function("document.querySelector('.bin-scrub input').value !== '0'")
            page.get_by_role('button',name='Pause',exact=True).click()
            assert 'Boundaries moved' in page.locator('.bin-boundaries').inner_text()
            assert not errors
            browser.close()
    finally:
        ui.close()
