"""
Automated full-flow screenshot capture script using Playwright + Microsoft Edge.

Starts the FastAPI server locally, loads the curated News & Media Verification dataset,
executes representative queries across all self-correction branches, and captures high-resolution
screenshots into data/screenshots/ for Task A Report.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import httpx
from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCREENSHOTS_DIR = PROJECT_ROOT / "data" / "screenshots"
EDGE_PATH = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
BASE_URL = "http://127.0.0.1:8011"


def _wait_for_server(timeout_s: float = 40.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = httpx.get(f"{BASE_URL}/api/health", timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("Timed out waiting for FastAPI server to start.")


def main() -> None:
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8011",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    try:
        _wait_for_server()
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=EDGE_PATH, headless=True)
            context = browser.new_context(viewport={"width": 1440, "height": 1080}, device_scale_factor=1.5)
            page = context.new_page()

            # 1. Open UI and ensure curated dataset is loaded
            page.goto(BASE_URL, wait_until="networkidle")
            stats = httpx.get(f"{BASE_URL}/api/corpus", timeout=10.0).json()
            if stats.get("total_chunks", 0) == 0:
                page.click("#loadCuratedBtn")
                page.wait_for_function(
                    "() => Number(document.getElementById('statChunks').textContent) > 0",
                    timeout=180000,
                )
            else:
                page.wait_for_function(
                    "() => Number(document.getElementById('statChunks').textContent) > 0",
                    timeout=10000,
                )

            page.click(".corpus-list-details summary")
            page.wait_for_timeout(400)
            page.screenshot(path=str(SCREENSHOTS_DIR / "01_corpus_overview.png"), full_page=False)
            page.click(".corpus-list-details summary")

            # Helper to run a query through the real UI and wait for completion
            def run_ui_query(query_text: str, max_retries: int = 2) -> None:
                page.fill("#queryInput", query_text)
                page.eval_on_selector(
                    "#maxRetriesInput",
                    f"(el) => {{ el.value = '{max_retries}'; el.dispatchEvent(new Event('input')); }}",
                )
                page.click("#runQueryBtn")
                page.wait_for_function(
                    "() => document.getElementById('runQueryBtn').disabled === false "
                    "&& document.getElementById('liveStatusText').textContent.includes('Completed')",
                    timeout=120000,
                )
                page.wait_for_timeout(400)

            # 2. Grounded Multi-Source Query
            run_ui_query(
                "What percentage of UK adults encountered misinformation according to Ofcom, "
                "and what percentage felt confident identifying AI-generated media?",
                max_retries=2,
            )
            page.evaluate("window.scrollTo(0, 310)")
            page.wait_for_timeout(300)
            page.screenshot(path=str(SCREENSHOTS_DIR / "02_grounded_verified_answer.png"), full_page=True)

            # 3. Query Rewrite / Self-Correction Loop Query
            run_ui_query(
                "Explain DNR selective news avoidance and deepfake security risks.",
                max_retries=2,
            )
            page.evaluate("window.scrollTo(0, 310)")
            page.wait_for_timeout(300)
            page.screenshot(path=str(SCREENSHOTS_DIR / "03_query_rewrite_loop.png"), full_page=True)

            # 4. Out-of-Domain Query -> Safe Abstention Fallback
            run_ui_query(
                "What was NASA's exact liquid methane consumption for the Artemis III lunar lander engine in 2026?",
                max_retries=2,
            )
            page.evaluate("window.scrollTo(0, 310)")
            page.wait_for_timeout(300)
            page.screenshot(path=str(SCREENSHOTS_DIR / "04_safe_abstention_fallback.png"), full_page=True)

            # 5. Exportable HTML Audit Report Preview
            audit_html = httpx.get(f"{BASE_URL}/api/audit/export?format=html", timeout=15.0).text
            page.set_content(audit_html, wait_until="load")
            page.evaluate("window.scrollTo(0, 0)")
            page.wait_for_timeout(300)
            page.screenshot(path=str(SCREENSHOTS_DIR / "05_exported_audit_report.png"), full_page=False)

            browser.close()
        print(f"Screenshots saved cleanly to {SCREENSHOTS_DIR}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
