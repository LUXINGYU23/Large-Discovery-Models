"""Exercise comparison UI against isolated receipt fixtures or a public request snapshot.

uv run --no-project --with playwright python scripts/check_hub_comparison.py --output output/hub-comparison/ui
"""
import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ldm_tts.hub import comparison, monitor


def fixtures():
    rows = []
    for si, sid in enumerate(("GP · 示例", "Agent · 示例")):
        for r in range(1, 7):
            for n in range(32):
                eid = f"{si}-{r}-{n}"
                assay = "supernatant_binding" if r <= 3 else "purified_affinity"
                prov = dict(provider="mock.fixture", provider_version="1", config={}, is_mock=True,
                            measurement_id=eid)
                kd = dict(relation="eq", value=10**(-1+((n*7+si*11+r)%50)/10), unit="nM")
                if n < 2:
                    kd = dict(relation="lt" if n == 0 else "gt", value=3.16 if n == 0 else 3162, unit="nM")
                if n == 2:
                    kd = dict(relation="interval", lower=20, upper=80, unit="nM")
                measurement = {"binding_detected": n < r*3+si*2} if r <= 3 else {"kd":kd}
                rows.append(dict(session_id=sid, experiment_id=eid, kind="minibinder.assay",
                    state="RUNNING" if r == 6 and n >= 28 else "SUCCEEDED", provenance=prov,
                    spec=dict(target_construct_id="示例靶点 · UI 验收", conditions={}, assay=assay,
                              round=r, candidate_id=eid, sequence="ACDE"*15),
                    result=dict(receipt=dict(sample_id=eid, outcome="qc_failed" if n==31 else "valid",
                                             measurement=measurement, details=dict(hub=prov)))))
    return rows


def main():
    from playwright.sync_api import sync_playwright, expect
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--requests", type=Path, help="Public Hub /requests JSON, read-only snapshot")
    p.add_argument("--legacy", action="store_true", help="Exercise running older Hub compatibility")
    p.add_argument('--url', help='Inspect a running Hub read-only instead of starting fixture service')
    p.add_argument('--session',action='append',default=[],help='Session to select in live mode')
    args = p.parse_args()
    if args.url:
        args.output.mkdir(parents=True,exist_ok=True)
        errors=[]
        with sync_playwright() as pw:
            browser=pw.chromium.launch(channel='msedge',headless=True)
            page=browser.new_page(viewport=dict(width=1680,height=1000))
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto(args.url)
            page.get_by_role('button',name='对比分析',exact=True).click()
            for sid in args.session:
                page.get_by_role('checkbox',name=sid,exact=True).check()
            expect(page.locator('.comparison-svg').first).to_be_visible(timeout=30000)
            page.locator('#compare-best').check()
            expect(page.locator('#compare-selected-count')).to_have_text(f'已选择 {len(args.session)} 个 Session')
            page.screenshot(path=args.output/'comparison-wide.png',full_page=True)
            with page.expect_response(lambda r:'view=rounds' in r.url):
                page.locator('#compare-refresh').click()
            expect(page.locator('#compare-selected-count')).to_have_text(f'已选择 {len(args.session)} 个 Session')
            page.set_viewport_size(dict(width=1366,height=900))
            page.screenshot(path=args.output/'comparison-laptop.png',full_page=True)
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
            assert not errors,errors
            browser.close()
        record=dict(passed=True,source='live Hub public receipts',url=args.url,sessions=args.session,errors=errors)
        (args.output/'result.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(record));return
    rows = json.loads(args.requests.read_text(encoding="utf-8"))["items"] if args.requests else fixtures()
    hub = SimpleNamespace(requests=lambda:rows, adapter=SimpleNamespace(COMPUTE="minibinder.compute"))
    web = Path(__file__).resolve().parents[1]/"ldm_tts/hub/web"
    ids = sorted({r["session_id"] for r in rows})
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/favicon.ico":
                self.send_response(204);self.end_headers();return
            q = {k:v[0] for k,v in parse_qs(url.query).items()}
            content_type="application/json"
            if url.path in {"/", "/app.js", "/style.css"}:
                file = web/({"/":"index.html"}.get(url.path, url.path.lstrip("/")))
                data=file.read_bytes()
                content_type={".html":"text/html", ".js":"text/javascript", ".css":"text/css"}[file.suffix]
            else:
                if url.path.endswith("/health"):
                    value={"sessions":len(ids)}
                elif url.path.endswith("/overview"):
                    value=dict(sessions=[], states={}, batches=0, pending_selection=0, pending_send=0)
                elif url.path.endswith("/requests"):
                    value={"items":[r for r in rows if r["session_id"]==q.get("session_id")]}
                elif url.path.endswith("/comparisons"):
                    value=(comparison.rounds(hub,json.loads(q.get("sessions","[]")))
                           if q.get("view")=="rounds" and not args.legacy else monitor.comparisons(hub,summary=True))
                else:
                    self.send_error(404);return
                data=json.dumps(value,ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type",content_type+"; charset=utf-8")
            self.send_header("Content-Length",str(len(data)))
            self.send_header("Content-Security-Policy","default-src 'self'; script-src 'self'; style-src 'self'")
            self.end_headers();self.wfile.write(data)
    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    args.output.mkdir(parents=True,exist_ok=True)
    errors=[]
    try:
        with sync_playwright() as pw:
            browser=pw.chromium.launch(channel="msedge",headless=True)
            page=browser.new_page(viewport=dict(width=1680,height=1000))
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.on("console",lambda m:errors.append(m.text) if m.type=="error" else None)
            page.goto(f"http://127.0.0.1:{server.server_port}")
            page.get_by_role("button",name="对比分析",exact=True).click()
            expect(page.locator(".compare-empty")).to_contain_text("请勾选")
            page.locator("#compare-all").click()
            expect(page.locator(".comparison-svg").first).to_be_visible()
            expect(page.locator("#compare-selected-count")).to_have_text(f"已选择 {len(ids)} 个 Session")
            # Both backend and browser compatibility projection must have the same measurements.
            projected=page.evaluate("rows=>projectComparisonReceipts(rows)",rows)
            expected=comparison.rounds(hub,ids)
            normalize=lambda result:sorted(({k:v for k,v in g.items() if k!='facet_id'} for g in result['groups']),
                                          key=lambda g:(g['session_id'],g['evaluation']))
            def precision(value):
                if isinstance(value,float):return float(format(value,'.12g'))
                if isinstance(value,list):return [precision(v) for v in value]
                if isinstance(value,dict):return {k:precision(v) for k,v in value.items()}
                return value
            assert precision(normalize(projected))==precision(normalize(expected))
            before=page.locator("#compare-charts").inner_html()
            with page.expect_response(lambda r:"view=rounds" in r.url):
                page.locator("#compare-refresh").click()
            expect(page.locator("#compare-charts")).to_have_js_property("innerHTML",before)
            page.locator("#compare-best").check()
            expect(page.locator(".compare-best-line").first).to_have_attribute("stroke-width","2")
            page.screenshot(path=args.output/"comparison-wide.png",full_page=True)
            page.locator("#compare-search").fill(ids[0])
            first_details=page.locator(".compare-panel details").first
            first_details.locator("summary").click()
            with page.expect_response(lambda r:"view=rounds" in r.url,timeout=12000):
                pass
            expect(page.locator("#compare-search")).to_have_value(ids[0])
            expect(page.locator("#compare-best")).to_be_checked()
            expect(first_details).to_have_attribute("open","")
            page.locator("#compare-search").fill("")
            first_details.locator("summary").click()
            page.set_viewport_size(dict(width=1366,height=900))
            page.screenshot(path=args.output/"comparison-laptop.png",full_page=True)
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            page.locator("#compare-clear").click()
            expect(page.locator(".compare-empty")).to_contain_text("请勾选")
            assert not errors,errors
            browser.close()
        (args.output/"result.json").write_text(json.dumps(dict(passed=True,legacy=args.legacy,
            source="public receipt snapshot" if args.requests else "UI fixtures",sessions=ids,errors=errors),ensure_ascii=False,indent=2),encoding="utf-8")
        print(json.dumps(dict(passed=True, sessions=len(ids),legacy=args.legacy)))
    finally:
        server.shutdown();server.server_close()


if __name__=="__main__":
    main()
