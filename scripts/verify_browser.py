"""Optional browser verification. Requires Playwright and a locally installed Chrome browser."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, sleep
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright
from aeroguard.data import ROOT

expect.set_options(timeout=45000)

PAGES = ["Fleet Overview", "Engine Diagnostics", "Predict / Batch", "Model Comparison",
         "Dataset & Methodology", "About / Project Guide"]
HEADINGS = ["Fleet overview", "Engine diagnostics", "Predict / batch", "Model comparison",
            "Dataset & methodology", "About / project guide"]


def check(page, evidence, width):
    page.goto(evidence["url"])
    page.set_default_timeout(45000)
    expect(page.locator("h1").filter(has_text=HEADINGS[0])).to_be_visible(timeout=45000)
    section = page.get_by_test_id("stSidebar")
    def navigate(name):
        if section.get_attribute("aria-expanded") == "false":
            page.get_by_test_id("stSidebarCollapsedControl").get_by_role("button").click()
        section.get_by_text(name, exact=True).click()
        if width < 700 and section.get_attribute("aria-expanded") == "true":
            close = page.get_by_test_id("stSidebarCollapseButton").get_by_role("button")
            if close.is_visible():
                close.click()
        expect(page.locator("h1").filter(has_text=HEADINGS[PAGES.index(name)])).to_be_visible(timeout=45000)
    for name in PAGES:
        navigate(name)
        expect(page.get_by_test_id("stException")).to_have_count(0)
        if name == "Fleet Overview":
            expect(page.get_by_text("Download snapshot CSV",exact=True)).to_be_visible()
            if width > 700:
                page.screenshot(path=str(evidence["out"] / "fleet-overview.png"))
        if name == "Predict / Batch":
            page.get_by_role("button",name="Calculate predictions").click()
            expect(page.get_by_text("Independent health",exact=True)).to_be_visible()
            page.get_by_text("Manual",exact=True).click()
            cycle = page.get_by_role("spinbutton",name="cycle",exact=True)
            cycle.fill("-1")
            cycle.press("Enter")
            page.get_by_role("button",name="Calculate predictions").click()
            expect(page.get_by_text("Data row 1, cycle requires a positive integer.",exact=True)).to_be_visible()
            cycle.fill("100")
            cycle.press("Enter")
            page.get_by_role("button",name="Calculate predictions").click()
            expect(page.get_by_text("Independent health",exact=True)).to_be_visible()
            page.get_by_text("CSV upload",exact=True).click()
            picker = page.locator('input[type="file"]')
            example = (ROOT / "artifacts/example.csv").read_bytes()
            header, row = example.splitlines()
            picker.set_input_files({"name":"valid.csv","mimeType":"text/csv","buffer":header+b"\n"+row+b"\n"+row+b"\n"})
            page.get_by_role("button",name="Calculate predictions").click()
            export = page.get_by_text("Download predictions CSV",exact=True)
            with page.expect_download() as downloaded:
                export.click()
            saved = evidence["out"] / f"browser-predictions-{width}.csv"
            downloaded.value.save_as(str(saved))
            import csv
            with saved.open(encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            assert len(rows) == 2 and rows[0]["predicted_health"] == rows[1]["predicted_health"]
            for payload, expected in [(header+b"\n1,2\n","wrong field count"),
                                      (b"cycle,s2\n1,4\n","Expected the 21 features")]:
                picker.set_input_files({"name":"invalid.csv","mimeType":"text/csv","buffer":payload})
                expect(page.get_by_text(expected,exact=False).last).to_be_visible()
        if name == "Model Comparison":
            page.get_by_role("tab",name="Binary Critical").click()
            expect(page.get_by_role("heading",name="Validation threshold trade-off")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 2"), (width, name)
        evidence["checks"].append([width, name])
    if width < 700:
        navigate("Fleet Overview")
        page.screenshot(path=str(evidence["out"] / "fleet-narrow.png"))


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    result = {"url":url, "out":out, "checks":[], "errors":[], "console":[]}
    with (out / "server.log").open("w",encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable,"-m","streamlit","run","app.py","--server.headless=true",
                                 "--server.fileWatcherType=none",f"--server.port={port}"], cwd=ROOT,stdout=log,stderr=log)
        try:
            deadline = monotonic()+60
            while monotonic() < deadline:
                try:
                    with urlopen(url+"/_stcore/health",timeout=2) as r:
                        if r.read()==b"ok":
                            break
                except OSError:
                    sleep(.5)
            else:
                raise RuntimeError("Server did not become healthy")
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(channel="chrome", headless=True)
                result["browser"] = browser.version
                for width,height in [(1366,768),(390,844)]:
                    page = browser.new_page(viewport={"width":width,"height":height}, accept_downloads=True)
                    page.on("pageerror",lambda exc: result["errors"].append(str(exc)))
                    page.on("console",lambda msg: result["console"].append(msg.text) if msg.type=="error" else None)
                    try:
                        check(page, result, width)
                    except Exception:
                        (out / "failure.txt").write_text(page.locator("body").aria_snapshot(), encoding="utf-8")
                        page.screenshot(path=str(out / "failure.png"), timeout=10000)
                        raise
                    page.close()
                browser.close()
            assert not result["errors"],result["errors"]
        finally:
            proc.terminate()
            proc.wait(timeout=15)
            (out/"browser.json").write_text(json.dumps(result,indent=2,default=str),encoding="utf-8")
    print("Browser checks completed", len(result["checks"]), result["browser"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)
