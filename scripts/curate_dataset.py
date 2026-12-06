"""
Reproducible dataset curation script for Assignment 1 (GS-5): News & Media Verification.

Downloads authentic, publicly available documents across 4 distinct file types:
  1. Long PDFs (>= 12 pages): investigative/policy reports & technical standards
  2. Short PDFs (< 12 pages): official advisories, briefings & executive summaries
  3. Plain Text (.txt): official press releases, research announcements & briefings
  4. Images (.png, .jpg): authentic Wikimedia Commons infographics + extracted official report chart pages

Generates data/curated/manifest.json with full source provenance, SHA-256 hashes,
and file classification metadata.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import pymupdf as fitz
import httpx
from bs4 import BeautifulSoup

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CURATED_DIR = PROJECT_ROOT / "data" / "curated"
LONG_PDF_DIR = CURATED_DIR / "long_pdfs"
SHORT_PDF_DIR = CURATED_DIR / "short_pdfs"
TXT_DIR = CURATED_DIR / "texts"
IMG_DIR = CURATED_DIR / "images"

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

WIKIMEDIA_HEADERS = {
    "User-Agent": "VeritasRAGAcademicBot/1.0 (https://en.wikipedia.org/wiki/Media_literacy; research-project@example.org)",
    "Accept": "application/json,*/*",
}

DIRECT_PDF_CANDIDATES = [
    {
        "filename": "UN_Global_Principles_Information_Integrity_2024.pdf",
        "url": "https://www.un.org/sites/un2.un.org/files/un-global-principles-for-information-integrity-en.pdf",
        "organization": "United Nations",
        "title": "United Nations Global Principles for Information Integrity (2024)",
    },
    {
        "filename": "NIST_AI_100_4_Synthetic_Content_Transparency_2024.pdf",
        "url": "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-4.pdf",
        "organization": "NIST (National Institute of Standards and Technology)",
        "title": "Reducing Risks Posed by Synthetic Content (NIST AI 100-4, 2024)",
    },
    {
        "filename": "Ofcom_Understanding_Misinformation_2024.pdf",
        "url": "https://www.ofcom.org.uk/siteassets/resources/documents/research-and-data/media-literacy-research/making-sense-of-media/dis-and-mis-information-research/mis-and-disinformation-report.pdf",
        "organization": "Ofcom (UK)",
        "title": "Understanding Misinformation: Exploration of UK Adults' Behaviour and Attitudes (2024)",
    },
    {
        "filename": "Ofcom_Technical_Report_Misinformation_2024.pdf",
        "url": "https://www.ofcom.org.uk/siteassets/resources/documents/research-and-data/media-literacy-research/making-sense-of-media/dis-and-mis-information-research/technical-report_understanding-misinformation-an-exploration-of-uk-adults-behaviour-and-attitudes-2024.pdf",
        "organization": "Ofcom (UK)",
        "title": "Technical Report: Understanding Misinformation Survey Methodology (2024)",
    },
    {
        "filename": "Adversarial_Misinformation_Detection_Brief_2024.pdf",
        "url": "https://arxiv.org/pdf/2401.04481",
        "organization": "arXiv (Computer Science / Computational Journalism)",
        "title": "Fighting Fire with Fire: Adversarial Prompting for Misinformation Detection (2024)",
    },
    {
        "filename": "Multimodal_Fake_News_Verification_Brief_2024.pdf",
        "url": "https://arxiv.org/pdf/2407.02042",
        "organization": "arXiv (Multimodal Media Verification)",
        "title": "Fake News Detection and Manipulation Reasoning via Vision-Language Models (2024)",
    },
]

# Landing pages from which we discover direct PDF links dynamically
DISCOVERY_PDF_PAGES = [
    {
        "filename": "Reuters_Digital_News_Report_2024.pdf",
        "page_url": "https://reutersinstitute.politics.ox.ac.uk/digital-news-report/2024",
        "pdf_pattern": r"\.pdf$",
        "organization": "Reuters Institute for the Study of Journalism (University of Oxford)",
        "title": "Reuters Institute Digital News Report 2024",
    },
    {
        "filename": "Reuters_AI_Chatbots_Fact_Checks_Factsheet_2024.pdf",
        "page_url": "https://reutersinstitute.politics.ox.ac.uk/how-generative-ai-chatbots-responded-questions-and-fact-checks-about-2024-uk-general-election",
        "pdf_pattern": r"\.pdf",
        "organization": "Reuters Institute (University of Oxford)",
        "title": "Factsheet: How Generative AI Chatbots Responded to Questions and Fact-Checks (2024)",
    },
    {
        "filename": "EveryCRS_IF11333_Deep_Fakes_National_Security.pdf",
        "page_url": "https://www.everycrsreport.com/reports/IF11333.html",
        "pdf_pattern": r"\.pdf",
        "organization": "Congressional Research Service (via EveryCRSReport)",
        "title": "CRS In Focus IF11333: Deep Fakes and National Security",
    },
    {
        "filename": "EveryCRS_IF10771_Information_Environment_Misinformation.pdf",
        "page_url": "https://www.everycrsreport.com/reports/IF10771.html",
        "pdf_pattern": r"\.pdf",
        "organization": "Congressional Research Service (via EveryCRSReport)",
        "title": "CRS In Focus IF10771: Operations in the Information Environment",
    },
    {
        "filename": "EveryCRS_IF12462_Social_Media_Algorithms_Moderation.pdf",
        "page_url": "https://www.everycrsreport.com/reports/IF12462.html",
        "pdf_pattern": r"\.pdf",
        "organization": "Congressional Research Service (via EveryCRSReport)",
        "title": "CRS In Focus IF12462: Social Media Algorithms, Content Recommendation & Moderation",
    },
    {
        "filename": "EveryCRS_IF12904_Social_Media_Policy_Considerations.pdf",
        "page_url": "https://www.everycrsreport.com/reports/IF12904.html",
        "pdf_pattern": r"\.pdf",
        "organization": "Congressional Research Service (via EveryCRSReport)",
        "title": "CRS In Focus IF12904: Social Media Regulatory, Legal & Transparency Policy",
    },
]

# Official press releases & research briefings saved cleanly as UTF-8 .txt files
TEXT_PAGES = [
    {
        "filename": "UN_Information_Integrity_Portal_Brief.txt",
        "url": "https://www.un.org/en/information-integrity",
        "organization": "United Nations",
        "title": "United Nations Information Integrity Initiative Overview",
    },
    {
        "filename": "Reuters_Institute_DNR_2024_Executive_Summary.txt",
        "url": "https://reutersinstitute.politics.ox.ac.uk/digital-news-report/2024/dnr-executive-summary",
        "organization": "Reuters Institute (University of Oxford)",
        "title": "Reuters Institute Digital News Report 2024 — Executive Summary",
    },
    {
        "filename": "Wikipedia_Fact_Checking_And_Verification_Overview.txt",
        "url": "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&titles=Fact-checking&format=json",
        "is_wiki_extract": True,
        "organization": "Wikipedia (MediaWiki Public Knowledge Extract)",
        "title": "Fact-Checking & Journalistic Verification Reference",
    },
    {
        "filename": "Wikipedia_Disinformation_Overview.txt",
        "url": "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&titles=Disinformation&format=json",
        "is_wiki_extract": True,
        "organization": "Wikipedia (MediaWiki Public Knowledge Extract)",
        "title": "Disinformation, Misinformation & Verification Reference",
    },
]

COMMONS_IMAGES = [
    {
        "filename": "How_To_Spot_Fake_News_Infographic.jpg",
        "commons_title": "File:How To Spot Fake News.jpg",
        "organization": "IFLA / FactCheck.org via Wikimedia Commons",
        "title": "How To Spot Fake News Infographic",
    },
    {
        "filename": "Disinformation_vs_Misinformation_Infographic.jpg",
        "commons_title": "File:Disinformation vs Misinformation.jpg",
        "organization": "Wikimedia Commons",
        "title": "Disinformation vs Misinformation Visual Guide",
    },
    {
        "filename": "Web_Search_Digital_Literacy_Infographic.png",
        "commons_title": "File:Web search literacy (digital literacy).png",
        "organization": "Wikimedia Commons",
        "title": "Web Search Literacy & Verification Infographic",
    },
    {
        "filename": "Lateral_Reading_Verification_Chart.png",
        "commons_title": "File:Lateral Reading.png",
        "organization": "Wikimedia Commons",
        "title": "Lateral Reading Media Verification Workflow",
    },
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _ensure_dirs() -> None:
    for d in (CURATED_DIR, LONG_PDF_DIR, SHORT_PDF_DIR, TXT_DIR, IMG_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _save_pdf_bytes(data: bytes, fname: str, org: str, title: str, url: str) -> dict[str, Any] | None:
    if not data.startswith(b"%PDF"):
        print(f"[SKIP PDF] {fname}: response is not a valid PDF ({len(data)} bytes).")
        return None
    doc = fitz.open(stream=data, filetype="pdf")
    page_count = len(doc)
    doc.close()

    is_long = page_count >= 12
    target_dir = LONG_PDF_DIR if is_long else SHORT_PDF_DIR
    target_path = target_dir / fname
    target_path.write_bytes(data)

    file_type = "long_pdf" if is_long else "short_pdf"
    print(f"[OK {file_type.upper()}] {fname} ({page_count} pages, {len(data)//1024} KB)")
    return {
        "filename": fname,
        "relative_path": str(target_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "file_type": file_type,
        "page_count": page_count,
        "size_bytes": len(data),
        "sha256_prefix": _sha256(target_path),
        "organization": org,
        "title": title,
        "source_url": url,
    }


def _download_pdfs(client: httpx.Client) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for item in DIRECT_PDF_CANDIDATES:
        fname = item["filename"]
        existing_long = LONG_PDF_DIR / fname
        existing_short = SHORT_PDF_DIR / fname
        if existing_long.exists() or existing_short.exists():
            existing_path = existing_long if existing_long.exists() else existing_short
            rec = _save_pdf_bytes(existing_path.read_bytes(), fname, item["organization"], item["title"], item["url"])
            if rec:
                records.append(rec)
                seen_names.add(fname)
            continue
        try:
            resp = client.get(item["url"], follow_redirects=True, timeout=60.0)
            resp.raise_for_status()
            rec = _save_pdf_bytes(resp.content, fname, item["organization"], item["title"], str(resp.url))
            if rec:
                records.append(rec)
                seen_names.add(fname)
        except Exception as exc:
            print(f"[WARN PDF] {fname}: {exc}")

    for item in DISCOVERY_PDF_PAGES:
        fname = item["filename"]
        if fname in seen_names:
            continue
        existing_long = LONG_PDF_DIR / fname
        existing_short = SHORT_PDF_DIR / fname
        if existing_long.exists() or existing_short.exists():
            existing_path = existing_long if existing_long.exists() else existing_short
            rec = _save_pdf_bytes(existing_path.read_bytes(), fname, item["organization"], item["title"], item["page_url"])
            if rec:
                records.append(rec)
                seen_names.add(fname)
            continue
        try:
            page_resp = client.get(item["page_url"], follow_redirects=True, timeout=30.0)
            page_resp.raise_for_status()
            soup = BeautifulSoup(page_resp.text, "html.parser")
            pdf_url = None
            for a in soup.find_all("a", href=True):
                href = str(a["href"])
                if re.search(item["pdf_pattern"], href, re.IGNORECASE):
                    pdf_url = urljoin(str(page_resp.url), href)
                    break
            if not pdf_url:
                print(f"[SKIP DISCOVERY PDF] {fname}: no PDF link found on {item['page_url']}")
                continue
            pdf_resp = client.get(pdf_url, follow_redirects=True, timeout=60.0)
            pdf_resp.raise_for_status()
            rec = _save_pdf_bytes(pdf_resp.content, fname, item["organization"], item["title"], str(pdf_resp.url))
            if rec:
                records.append(rec)
                seen_names.add(fname)
        except Exception as exc:
            print(f"[WARN DISCOVERY PDF] {fname}: {exc}")

    return records


def _extract_article_text(html_body: str) -> str:
    soup = BeautifulSoup(html_body, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "aside", "form"]):
        tag.decompose()

    main = soup.find("main") or soup.find("article") or soup.body
    if not main:
        return ""

    blocks: list[str] = []
    for el in main.find_all(["h1", "h2", "h3", "p", "li"]):
        txt = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
        if len(txt) < 25:
            continue
        if el.name in {"h1", "h2", "h3"}:
            blocks.append(f"\n## {txt}")
        elif el.name == "li":
            blocks.append(f"- {txt}")
        else:
            blocks.append(txt)

    deduped: list[str] = []
    for b in blocks:
        if not deduped or deduped[-1] != b:
            deduped.append(b)
    return "\n\n".join(deduped).strip()


def _download_texts(client: httpx.Client) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for item in TEXT_PAGES:
        fname = item["filename"]
        url = item["url"]
        try:
            headers = WIKIMEDIA_HEADERS if item.get("is_wiki_extract") else BROWSER_HEADERS
            resp = client.get(url, headers=headers, follow_redirects=True, timeout=30.0)
            resp.raise_for_status()

            if item.get("is_wiki_extract"):
                pages = resp.json().get("query", {}).get("pages", {})
                extract = ""
                for _, pinfo in pages.items():
                    extract = str(pinfo.get("extract", "")).strip()
                    if extract:
                        break
                body = extract[:14000]
            else:
                body = _extract_article_text(resp.text)

            if len(body) < 200:
                print(f"[SKIP TXT] {fname}: extracted body too short ({len(body)} chars).")
                continue

            header = (
                f"Title: {item['title']}\n"
                f"Organization: {item['organization']}\n"
                f"Source URL: {resp.url}\n"
                f"Retrieved UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d')}\n"
                + ("=" * 72)
                + "\n\n"
            )
            full_text = header + body + "\n"
            target_path = TXT_DIR / fname
            target_path.write_text(full_text, encoding="utf-8")
            print(f"[OK TXT] {fname} ({len(full_text)} chars)")
            records.append(
                {
                    "filename": fname,
                    "relative_path": str(target_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "file_type": "txt",
                    "page_count": 1,
                    "size_bytes": target_path.stat().st_size,
                    "sha256_prefix": _sha256(target_path),
                    "organization": item["organization"],
                    "title": item["title"],
                    "source_url": str(resp.url),
                }
            )
        except Exception as exc:
            print(f"[WARN TXT] {fname} ({url}): {exc}")

    # Also save an authentic Executive Advisory .txt excerpt derived from downloaded NIST AI 100-4
    nist_pdf = LONG_PDF_DIR / "NIST_AI_100_4_Synthetic_Content_Transparency_2024.pdf"
    if nist_pdf.exists():
        try:
            doc = fitz.open(str(nist_pdf))
            exec_pages = []
            for p_idx in range(min(5, len(doc))):
                t = doc[p_idx].get_text("text").strip()
                if t:
                    exec_pages.append(f"--- Page {p_idx + 1} ---\n{t}")
            doc.close()
            if exec_pages:
                fname = "NIST_AI_100_4_Executive_Bulletin.txt"
                header = (
                    "Title: NIST AI 100-4 Synthetic Content Transparency — Executive Bulletin\n"
                    "Organization: NIST\n"
                    "Source URL: https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-4.pdf\n"
                    f"Retrieved UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d')}\n"
                    + ("=" * 72)
                    + "\n\n"
                )
                target_path = TXT_DIR / fname
                target_path.write_text(header + "\n\n".join(exec_pages), encoding="utf-8")
                print(f"[OK TXT] {fname} ({target_path.stat().st_size} bytes)")
                records.append(
                    {
                        "filename": fname,
                        "relative_path": str(target_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                        "file_type": "txt",
                        "page_count": 1,
                        "size_bytes": target_path.stat().st_size,
                        "sha256_prefix": _sha256(target_path),
                        "organization": "NIST",
                        "title": "NIST AI 100-4 Executive Bulletin",
                        "source_url": "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-4.pdf",
                    }
                )
        except Exception as exc:
            print(f"[WARN TXT NIST] {exc}")

    return records


def _download_images(client: httpx.Client) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    api_url = "https://commons.wikimedia.org/w/api.php"
    for item in COMMONS_IMAGES:
        fname = item["filename"]
        try:
            meta_resp = client.get(
                api_url,
                headers=WIKIMEDIA_HEADERS,
                params={
                    "action": "query",
                    "titles": item["commons_title"],
                    "prop": "imageinfo",
                    "iiprop": "url|size|mime",
                    "format": "json",
                },
                timeout=20.0,
            )
            meta_resp.raise_for_status()
            pages = meta_resp.json().get("query", {}).get("pages", {})
            img_url = None
            for _, pinfo in pages.items():
                ii = pinfo.get("imageinfo")
                if ii and len(ii) > 0:
                    img_url = ii[0].get("url")
                    break
            if not img_url:
                print(f"[SKIP IMG] {fname}: Commons file not resolved.")
                continue

            img_resp = client.get(img_url, headers=WIKIMEDIA_HEADERS, follow_redirects=True, timeout=30.0)
            img_resp.raise_for_status()
            target_path = IMG_DIR / fname
            target_path.write_bytes(img_resp.content)
            print(f"[OK IMAGE] {fname} ({len(img_resp.content)//1024} KB)")
            records.append(
                {
                    "filename": fname,
                    "relative_path": str(target_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "file_type": "image",
                    "page_count": 1,
                    "size_bytes": len(img_resp.content),
                    "sha256_prefix": _sha256(target_path),
                    "organization": item["organization"],
                    "title": item["title"],
                    "source_url": img_url,
                }
            )
        except Exception as exc:
            print(f"[WARN IMG] {fname}: {exc}")

    # Also extract/render high-DPI PNG infographic/chart pages from authentic downloaded PDFs
    pdf_image_targets = [
        (
            LONG_PDF_DIR / "UN_Global_Principles_Information_Integrity_2024.pdf",
            6,  # 0-indexed page 7 (Visual overview of the Five Global Principles)
            "UN_Information_Integrity_Principles_Infographic.png",
            "United Nations",
            "UN Global Principles for Information Integrity — Principles Overview Page",
            "https://www.un.org/sites/un2.un.org/files/un-global-principles-for-information-integrity-en.pdf",
        ),
        (
            LONG_PDF_DIR / "Ofcom_Understanding_Misinformation_2024.pdf",
            8,  # 0-indexed page 9 (Key survey findings & demographic bar chart)
            "Ofcom_Misinformation_Survey_Chart_Page.png",
            "Ofcom (UK)",
            "Ofcom Understanding Misinformation 2024 — Key Findings & Chart Page",
            "https://www.ofcom.org.uk/siteassets/resources/documents/research-and-data/media-literacy-research/making-sense-of-media/dis-and-mis-information-research/mis-and-disinformation-report.pdf",
        ),
    ]
    for pdf_path, p_idx, out_name, org, title, src_url in pdf_image_targets:
        if pdf_path.exists():
            try:
                doc = fitz.open(str(pdf_path))
                if p_idx < len(doc):
                    pix = doc[p_idx].get_pixmap(dpi=180)
                    out_path = IMG_DIR / out_name
                    pix.save(str(out_path))
                    print(f"[OK IMAGE] {out_name} (180 DPI page render from {pdf_path.name})")
                    records.append(
                        {
                            "filename": out_name,
                            "relative_path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                            "file_type": "image",
                            "page_count": 1,
                            "size_bytes": out_path.stat().st_size,
                            "sha256_prefix": _sha256(out_path),
                            "organization": org,
                            "title": title,
                            "source_url": src_url,
                        }
                    )
                doc.close()
            except Exception as exc:
                print(f"[WARN IMG RENDER] {out_name}: {exc}")

    return records


def main() -> None:
    _ensure_dirs()
    all_records: list[dict[str, Any]] = []
    with httpx.Client(headers=BROWSER_HEADERS) as client:
        all_records.extend(_download_pdfs(client))
        all_records.extend(_download_texts(client))
        all_records.extend(_download_images(client))

    counts: dict[str, int] = {"long_pdf": 0, "short_pdf": 0, "txt": 0, "image": 0}
    for r in all_records:
        counts[r["file_type"]] = counts.get(r["file_type"], 0) + 1

    manifest = {
        "domain": "News & Media Verification",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "counts_by_type": counts,
        "total_documents": len(all_records),
        "documents": all_records,
    }
    manifest_path = CURATED_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== Curated Dataset Summary ===")
    print(json.dumps(counts, indent=2))
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
