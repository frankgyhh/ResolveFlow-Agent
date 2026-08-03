"""Capture the ResolveFlow light UI for project documentation.

The local Docker stack must be running before this script is executed. The
script uses the same Playwright installation as ``e2e_ui_tests.py`` and never
sends a chat message, so it does not call an LLM API.
"""

from pathlib import Path

from e2e_ui_tests import DEFAULT_URL, launch_browser
from playwright.sync_api import sync_playwright

ROOT_DIR = Path(__file__).resolve().parents[1]
MEDIA_DIR = ROOT_DIR / "media"


def main() -> None:
    MEDIA_DIR.mkdir(exist_ok=True)
    with sync_playwright() as playwright:
        browser = launch_browser(playwright)
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        page.goto(
            f"{DEFAULT_URL}/?agent=resolveflow-agent&user_id=ui-preview",
            wait_until="domcontentloaded",
            timeout=180_000,
        )
        page.locator('[data-testid="stChatInput"]').wait_for(state="visible", timeout=180_000)
        page.screenshot(path=MEDIA_DIR / "resolveflow-light-home.png", full_page=True)

        mobile = browser.new_page(viewport={"width": 390, "height": 844})
        mobile.goto(
            f"{DEFAULT_URL}/?agent=resolveflow-agent&user_id=ui-preview&role=customer",
            wait_until="domcontentloaded",
            timeout=180_000,
        )
        mobile.locator('[data-testid="stChatInput"]').wait_for(
            state="visible", timeout=180_000
        )
        mobile.screenshot(
            path=MEDIA_DIR / "resolveflow-light-mobile.png", full_page=True
        )
        mobile.close()

        page.goto(
            f"{DEFAULT_URL}/?agent=resolveflow-agent&user_id=demo-reviewer&role=reviewer",
            wait_until="domcontentloaded",
            timeout=180_000,
        )
        page.get_by_text("未完成工单", exact=True).wait_for(state="visible", timeout=60_000)
        page.screenshot(path=MEDIA_DIR / "resolveflow-light-operations.png", full_page=True)
        browser.close()


if __name__ == "__main__":
    main()
