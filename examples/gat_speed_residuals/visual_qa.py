"""Offline layout and rendered-image checks using the existing browser runtime."""
from pathlib import Path
import json
from . import core

def inspect(report,output,*,label='report'):
    from playwright.sync_api import sync_playwright
    report=Path(report).resolve();output=Path(output);output.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,timeout=20000,args=['--disable-gpu'])
        context=browser.new_context(viewport={'width':1440,'height':1000},offline=True);page=context.new_page();errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)));page.goto(report.as_uri(),wait_until='load')
        page.wait_for_function('Array.from(document.images).every(i=>i.complete&&i.naturalWidth>0)',timeout=7000)
        images=page.locator('img').count();assert images>0
        assert not page.evaluate('document.documentElement.scrollWidth>innerWidth+1')
        page.screenshot(path=str(output/f'{label}_desktop.png'))
        for i in range(min(images,4)):page.locator('img').nth(i).screenshot(path=str(output/f'{label}_figure_{i}.png'))
        page.set_viewport_size(dict(width=390,height=844));assert not page.evaluate('document.documentElement.scrollWidth>innerWidth+1')
        page.evaluate('window.scrollTo(0,0)');page.screenshot(path=str(output/f'{label}_mobile.png'));assert not errors
        browser.close()
    result=dict(status='passed',report=str(report),report_sha256=core.digest(report),offline=True,images_loaded=images,
        desktop_and_mobile_overflow=False,page_errors=errors,visual_content_review='Human-facing image content is checked separately; these are automated rendering and layout checks.')
    core.write_json(output/f'{label}_browser_checks.json',result);return result
