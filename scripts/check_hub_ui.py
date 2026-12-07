"""Optional real-browser smoke test against a disposable Hub (requires Playwright)."""
import argparse
import json
from pathlib import Path
import time

from playwright.sync_api import sync_playwright, expect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:52400")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    errors = []
    sid = "ui-"+str(int(time.time()))
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, accept_downloads=True)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(args.url)
        def navigate(name):
            with page.expect_response(lambda r: r.url.endswith('/api/v1/health')):
                page.get_by_role("button", name=name, exact=True).click()
            expect(page.locator('body')).to_have_attribute('data-loading', 'false')
        expect(page.get_by_role("heading", name="总览", exact=True)).to_be_visible()
        navigate("路由与执行器")
        page.get_by_role("button", name="开启 Mock", exact=True).click()
        expect(page.locator("#notice")).to_have_text("Mock 已开启")
        page.locator("#route-preset").select_option("hybrid")
        page.get_by_role("button", name="填入预设").click()
        page.get_by_role("button", name="校验", exact=True).click()
        expect(page.locator("#notice")).to_contain_text("配置校验通过")
        page.get_by_role("button", name="应用新版本").click()
        expect(page.locator("#notice")).to_contain_text("新路由版本已生效")
        navigate("Sessions")
        page.locator("#new-id").fill(sid)
        page.locator("#new-preset").select_option("mock-pure")
        page.locator("#new-rounds").fill("1")
        page.locator("#new-quota").fill("2")
        page.get_by_role("button", name="创建", exact=True).click()
        expect(page.get_by_role("button", name=sid, exact=True)).to_be_visible()
        deadline = time.monotonic()+45
        while time.monotonic() < deadline:
            navigate("实验交接")
            if page.locator("[data-eid]").count() >= 2:
                break
            page.wait_for_timeout(300)
        assert page.locator("[data-eid]").count() >= 2
        page.locator("#batch-id").fill(sid+"-batch")
        for box in page.get_by_role("row").filter(has_text=sid).locator("[data-eid]").all():
            box.check()
        page.get_by_role("button", name="预览", exact=True).click()
        expect(page.locator("#export-preview")).to_contain_text('"sample_count": 2')
        page.get_by_role("button", name="确认导出", exact=True).click()
        row = page.get_by_role("row").filter(has_text=sid+"-batch")
        expect(row).to_be_visible()
        with page.expect_download() as download:
            row.get_by_role("button", name="下载清单").click()
        download.value.save_as(args.output/"samples.csv")
        row.get_by_role("button", name="标记已交接").click()
        expect(page.get_by_role("row").filter(has_text=sid+"-batch")).to_contain_text("已交接")
        with page.expect_download() as download:
            page.get_by_role("row").filter(has_text=sid+"-batch").get_by_role("button", name="Mock 回传文件").click()
        fixture = args.output/"MOCK-results.csv"
        download.value.save_as(fixture)
        navigate("结果导入")
        page.locator("#import-batch").select_option(sid+"-batch")
        page.locator("#csv").fill(fixture.read_text(encoding="utf-8"))
        page.get_by_role("button", name="校验预览").click()
        expect(page.get_by_role("button", name="确认导入")).to_be_enabled()
        page.get_by_role("button", name="确认导入").click()
        expect(page.locator("#import-result")).to_contain_text('"committed": true')
        navigate("对比分析")
        expect(page.locator("#content")).to_contain_text(sid)
        if page.locator('#compare-evaluation').get_by_role('option', name='purified_affinity', exact=True).count():
            page.locator("#compare-evaluation").select_option("purified_affinity")
            page.get_by_role("button", name="筛选", exact=True).click()
            expect(page.locator('svg[aria-label="精确 Kd 分布"]').first).to_be_visible()
        page.screenshot(path=args.output/"comparison.png", full_page=True)
        navigate("总览")
        page.screenshot(path=args.output/"overview.png", full_page=True)
        navigate("Sessions")
        page.get_by_role("button", name=sid, exact=True).click()
        page.get_by_role("button", name="按需浏览对话、分支及产物").click()
        expect(page.locator("#artifacts")).to_contain_text("mock-agent.jsonl")
        page.locator('[data-artifact="mock-agent.jsonl"]').click()
        expect(page.locator("#artifact-text")).to_contain_text("round_context")
        expect(page.get_by_role("button", name="上一页", exact=True)).to_be_disabled()
        assert not errors, errors
        browser.close()
    result = {"passed": True, "session_id": sid, "browser_errors": errors,
              "checks": ["routes", "mock", "create", "export_preview", "download", "mark_sent", "import", "charts", "artifacts"]}
    (args.output/"result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
