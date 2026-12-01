"""Download the three papers at the exact versions and extract text page by page.

Run this on YOUR machine (needs internet access to arxiv.org):
    pip install pypdf requests
    python fetch_papers.py

Output: papers/<id>.pdf and papers/text/<id>.json  ({"paper_id", "title", "pages": [str, ...]})
"""
import json
import pathlib
import sys

PAPERS = {
    "1706.03762v7": "Attention Is All You Need",
    "2410.00037v1": "Moshi: a speech-text foundation model for real-time dialogue",
    "2507.07955v2": "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling",
}
ROOT = pathlib.Path(__file__).parent / "papers"


def download():
    import requests
    ROOT.mkdir(exist_ok=True)
    for pid in PAPERS:
        out = ROOT / f"{pid}.pdf"
        if out.exists() and out.stat().st_size > 10_000:
            print("have", out)
            continue
        r = requests.get(f"https://arxiv.org/pdf/{pid}", timeout=60)
        r.raise_for_status()
        out.write_bytes(r.content)
        print("downloaded", out, len(r.content), "bytes")


def extract():
    from pypdf import PdfReader
    (ROOT / "text").mkdir(parents=True, exist_ok=True)
    for pid, title in PAPERS.items():
        pdf = ROOT / f"{pid}.pdf"
        if not pdf.exists():
            sys.exit(f"missing {pdf}; download it first")
        pages = [(p.extract_text() or "") for p in PdfReader(str(pdf)).pages]
        (ROOT / "text" / f"{pid}.json").write_text(
            json.dumps({"paper_id": pid, "title": title, "pages": pages}, ensure_ascii=False),
            encoding="utf-8",
        )
        print(pid, len(pages), "pages,", sum(len(p) for p in pages), "chars")


if __name__ == "__main__":
    download()
    extract()
