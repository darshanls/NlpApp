"""
Generates all three publication-ready PDF reports into deliverables/:
  1. Task_A_Report.pdf
  2. Task_B_Enhancement_Plan.pdf
  3. Part_B_Literature_Review.pdf

Uses Playwright + Microsoft Edge headless PDF rendering with real dataset manifest,
real empirical benchmark numbers, Matplotlib evaluation charts, SVG architecture diagrams,
and full-flow UI screenshots.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from playwright.sync_api import sync_playwright

from scripts.report_templates import (
    render_part_b_literature_html,
    render_task_a_html,
    render_task_b_html,
)

EDGE_PATH = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
DELIVERABLES_DIR = PROJECT_ROOT / "deliverables"
MANIFEST_PATH = PROJECT_ROOT / "data" / "curated" / "manifest.json"
EVAL_PATH = PROJECT_ROOT / "data" / "eval_results.json"


def _render_html_to_pdf(page, html_content: str, out_pdf: Path) -> None:
    tmp_html = out_pdf.with_suffix(".tmp.html")
    tmp_html.write_text(html_content, encoding="utf-8")
    try:
        page.goto(tmp_html.resolve().as_uri(), wait_until="load")
        page.wait_for_timeout(300)
        page.pdf(
            path=str(out_pdf),
            format="A4",
            print_background=True,
            display_header_footer=False,
            margin={"top": "14mm", "bottom": "14mm", "left": "12mm", "right": "12mm"},
        )
    finally:
        if tmp_html.exists():
            tmp_html.unlink()


def main() -> None:
    DELIVERABLES_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {}
    eval_data = json.loads(EVAL_PATH.read_text(encoding="utf-8")) if EVAL_PATH.exists() else {}

    task_a_html = render_task_a_html(manifest, eval_data, PROJECT_ROOT)
    task_b_html = render_task_b_html(eval_data, PROJECT_ROOT)
    part_b_html = render_part_b_literature_html()

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=EDGE_PATH, headless=True)
        context = browser.new_context()
        page = context.new_page()

        _render_html_to_pdf(page, task_a_html, DELIVERABLES_DIR / "Task_A_Report.pdf")
        print(f"Generated: {DELIVERABLES_DIR / 'Task_A_Report.pdf'}")

        _render_html_to_pdf(page, task_b_html, DELIVERABLES_DIR / "Task_B_Enhancement_Plan.pdf")
        print(f"Generated: {DELIVERABLES_DIR / 'Task_B_Enhancement_Plan.pdf'}")

        _render_html_to_pdf(page, part_b_html, DELIVERABLES_DIR / "Part_B_Literature_Review.pdf")
        print(f"Generated: {DELIVERABLES_DIR / 'Part_B_Literature_Review.pdf'}")

        browser.close()


if __name__ == "__main__":
    main()
