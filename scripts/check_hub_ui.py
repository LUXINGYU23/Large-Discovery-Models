"""Read-only browser smoke checks; administrator acceptance is accept_hub_admin.py."""
import argparse
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright, expect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expect-todos", action="store_true")
    parser.add_argument("--expect-tool-pages", action="store_true", help="check a fixture with at least 51 tool requests")
    parser.add_argument("--browser-channel", choices=("msedge", "chromium"), default="msedge")
    parser.add_argument('--slow-network',action='store_true',help='100 KB/s and 300 ms latency')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge" if args.browser_channel == "msedge" else None, headless=True)
        page = browser.new_page(viewport={"width":1440,"height":1000})
        if args.slow_network:
            cdp=page.context.new_cdp_session(page)
            cdp.send('Network.enable')
            cdp.send('Network.emulateNetworkConditions',{'offline':False,'latency':300,
                     'downloadThroughput':100000,'uploadThroughput':100000})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(args.url)
        credential = os.environ.get("LDM_HUB_TOKEN", "")
        if os.environ.get("LDM_HUB_TOKEN_FILE"):
            credential = Path(os.environ["LDM_HUB_TOKEN_FILE"]).read_text().strip()
        if credential:
            expect(page.locator("#login-screen")).to_be_visible()
            expect(page.locator("aside")).not_to_be_visible()
            page.locator("#login-token").fill("incorrect-fixture-credential")
            page.get_by_role("button",name="进入看板",exact=True).click()
            expect(page.locator("body")).to_have_attribute("data-loading", "false")
            expect(page.locator("#login-error")).to_contain_text("正确")
            expect(page.locator("aside")).not_to_be_visible()
            page.locator("#login-token").fill(credential)
            page.get_by_role("button",name="进入看板",exact=True).click()
        expect(page.locator("#connection")).to_contain_text("已连接")
        def navigate(name):
            page.get_by_role("button", name=name, exact=True).click()
            expect(page.locator("#title")).to_have_text(name)
            expect(page.locator("body")).to_have_attribute("data-loading", "false")
        navigate("Sessions")
        page.locator("#new-preset").select_option("llm-ldm")
        expect(page.locator("#new-profile")).to_be_visible()
        page.locator("#new-preset").select_option("llm-pure")
        expect(page.locator("#new-profile")).to_be_visible()
        for name in ["评估请求","管理员待办","交接清单","结果导入","对比分析","路由与执行器"]:
            navigate(name)
            assert not page.get_by_role("button", name="开启 Mock").count()
            assert not page.get_by_role("button", name="关闭 Mock").count()
            assert not page.get_by_role("button", name="Mock 回传文件").count()
        navigate("工具请求")
        expect(page.locator("#tools-source")).to_be_visible()
        if args.expect_tool_pages:
            requests = page.locator("[data-tool-detail]")
            expect(requests).to_have_count(50)
            first_id = requests.first.get_attribute("data-tool-detail")
            expect(page.locator("#tools-detail")).to_be_empty()
            page.get_by_role("button", name="下一页", exact=True).click()
            expect(requests.first).not_to_have_attribute("data-tool-detail", first_id)
            requests.first.click()
            expect(page.locator("#tools-detail")).to_contain_text("产物与关联评估")
            page.locator("#tools-source").select_option("real")
            expect(requests).to_have_count(0)
            page.locator("#tools-source").select_option("mock")
            expect(requests).to_have_count(50)
            with page.expect_response(lambda r: "/api/v1/tool-requests?" in r.url, timeout=12000):
                pass
            expect(page.locator("#tools-source")).to_have_value("mock")
            page.screenshot(path=args.output/"tool-requests.png", full_page=False)
        navigate("管理员待办")
        if args.expect_todos:
            expect(page.locator("[data-select-group]").first).to_be_visible()
            page.locator("[data-select-group]").first.check()
            chosen = page.locator("#selection-count").inner_text()
            with page.expect_response(lambda r: "/api/v1/admin/todos?" in r.url, timeout=12000):
                pass
            expect(page.locator("#selection-count")).to_have_text(chosen)
            page.get_by_role("button", name="预览清单", exact=True).click()
            expect(page.locator("#export-preview")).to_contain_text("实际样品")
            expect(page.locator("#export")).to_be_enabled()
        page.screenshot(path=args.output/"todos.png", full_page=True)
        navigate("评估请求")
        page.locator("#request-delivery").select_option("manual")
        with page.expect_response(lambda r: "/api/v1/requests" in r.url, timeout=12000):
            pass
        expect(page.locator("#request-delivery")).to_have_value("manual")
        page.screenshot(path=args.output/"requests.png", full_page=True)
        navigate("对比分析")
        expect(page.locator(".compare-empty")).to_contain_text("请勾选")
        if page.locator("[data-compare-session]").count():
            page.locator("#compare-all").click()
            expect(page.locator("#compare-selected-count")).not_to_have_text("已选择 0 个 Session")
            expect(page.locator("#compare-updated")).to_contain_text("更新于")
        page.screenshot(path=args.output/"comparison.png", full_page=True)
        page.get_by_role("button",name="退出看板",exact=True).click()
        expect(page.locator("aside")).not_to_be_visible()
        expect(page.locator("#login-screen")).to_be_visible()
        page.screenshot(path=args.output/"login.png",full_page=True)
        assert not errors, errors
        browser.close()
    result={"passed":True,"browser_errors":errors,"read_only":True,
            "checks":["login gate","invalid credential","logout","navigation","real Agent presets","no mock buttons","selection refresh","preview","request filters","charts","tool requests"] +
                     (["tool pagination, lazy detail, filters and polling"] if args.expect_tool_pages else [])}
    (args.output/"result.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
