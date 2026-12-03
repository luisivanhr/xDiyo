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
            bars=page.locator('.bin-bar')
            def bar_colors():
                return bars.evaluate_all('els => els.map(el => getComputedStyle(el).backgroundColor)')
            colors=bar_colors()
            assert len(set(colors))==4
            assert cells.all_text_contents()==['Missing']*4
            select.select_option('count')
            assert cells.all_text_contents()==['Missing']*4
            page.get_by_role('button',name='Next',exact=True).click()
            assert cells.all_text_contents()==['0','0','0','1']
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
                    assert bar_colors()==colors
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


def test_adjusted_mean_shows_arithmetic_and_weighted_values(tmp_path):
    from dataclasses import replace
    from test_binned_aggregate import PROFILE, sample
    from xdiyo_analytics.reporting import binned_explorer

    report = binned_explorer(sample(), replace(PROFILE, shrinkage=2), team_id=2, competition_id=17,
                             value_label='Shots on target', value_unit='shots', class_label='Total shots')
    path = tmp_path / 'report.html'
    report.to_html(path)
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(path.as_uri())
        slider = page.get_by_role('slider')
        slider.press('Home')
        for _ in range(5):
            slider.press('ArrowRight')
        # A = [1, missing, 8, 2, 4]; prior = 3.75.
        assert page.locator('.bin-raw-label').inner_text() == 'Arithmetic mean · Shots on target (shots)'
        assert page.locator('.bin-raw-values span').all_text_contents() == ['1','3','8','Missing']
        assert page.locator('.bin-metric').inner_text() == 'Shrinkage-adjusted mean (k = 2) · Shots on target (shots)'
        selected = page.locator('.bin-selected span').all_text_contents()
        assert float(selected[1]) == (6 + 2*3.75)/4 and selected[3] == 'Missing'
        page.locator('.bin-cell').nth(1).focus()
        detail = page.locator('.bin-detail').inner_text()
        assert 'Arithmetic mean 3 shots' in detail and 'Shrinkage-adjusted mean (k = 2) 3.375 shots' in detail
        reducer = page.get_by_role('combobox', name='Aggregation')
        reducer.select_option('sum')
        assert page.locator('.bin-raw').is_hidden()
        reducer.select_option('mean')
        assert page.locator('.bin-raw').is_visible()
        browser.close()
