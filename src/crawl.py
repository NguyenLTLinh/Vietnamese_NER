"""Collect Vietnamese news articles (RSS + full article content) into data/raw/raw_documents.csv.

Matches the 9-column schema used by the preprocessing pipeline:
    id, title, url, source, category, published_date, description, content, word_count

Supported sources (6 outlets):
    - VnExpress   (vnexpress.net)
    - Tuoi Tre    (tuoitre.vn)
    - Thanh Nien  (thanhnien.vn)
    - Dan Tri     (dantri.com.vn)
    - VietnamNet  (vietnamnet.vn)
    - VietnamPlus (vietnamplus.vn)

Examples:
    python src/crawl.py --source all --max-per-source 32
    python src/crawl.py --source vnexpress --max-per-source 10 --output data/raw/sample.csv

Requires: pip install requests
"""

import argparse
import csv
import os
import re
import sys
import tempfile
import time
import unicodedata
import xml.etree.ElementTree as ET
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit

import requests


ROOT = Path(__file__).resolve().parents[1]
COLUMNS = [
    "id",
    "title",
    "url",
    "source",
    "category",
    "published_date",
    "description",
    "content",
    "word_count",
]

SOURCE_CONFIG = {
    "vnexpress": {
        "display_name": "VnExpress",
        "domain": "vnexpress.net",
        "content_classes": ("fck_detail",),
        "feeds": {
            "thoi-su": "https://vnexpress.net/rss/thoi-su.rss",
            "the-gioi": "https://vnexpress.net/rss/the-gioi.rss",
            "kinh-doanh": "https://vnexpress.net/rss/kinh-doanh.rss",
            "phap-luat": "https://vnexpress.net/rss/phap-luat.rss",
            "suc-khoe": "https://vnexpress.net/rss/suc-khoe.rss",
            "doi-song": "https://vnexpress.net/rss/gia-dinh.rss",
            "du-lich": "https://vnexpress.net/rss/du-lich.rss",
            "khoa-hoc": "https://vnexpress.net/rss/khoa-hoc.rss",
            "giai-tri": "https://vnexpress.net/rss/giai-tri.rss",
            "the-thao": "https://vnexpress.net/rss/the-thao.rss",
            "giao-duc": "https://vnexpress.net/rss/giao-duc.rss",
        },
    },
    "tuoitre": {
        "display_name": "Tuoi Tre",
        "domain": "tuoitre.vn",
        "content_classes": ("detail-content", "afcbc-body"),
        "feeds": {
            "thoi-su": "https://tuoitre.vn/rss/thoi-su.rss",
            "phap-luat": "https://tuoitre.vn/rss/phap-luat.rss",
            "kinh-doanh": "https://tuoitre.vn/rss/kinh-doanh.rss",
            "the-gioi": "https://tuoitre.vn/rss/the-gioi.rss",
            "giao-duc": "https://tuoitre.vn/rss/giao-duc.rss",
            "suc-khoe": "https://tuoitre.vn/rss/suc-khoe.rss",
            "giai-tri": "https://tuoitre.vn/rss/giai-tri.rss",
            "the-thao": "https://tuoitre.vn/rss/the-thao.rss",
        },
    },
    "thanhnien": {
        "display_name": "Thanh Nien",
        "domain": "thanhnien.vn",
        "content_classes": ("detail-content", "detail-cmain"),
        "feeds": {
            "thoi-su": "https://thanhnien.vn/rss/thoi-su.rss",
            "the-gioi": "https://thanhnien.vn/rss/the-gioi.rss",
            "kinh-te": "https://thanhnien.vn/rss/kinh-te.rss",
            "giao-duc": "https://thanhnien.vn/rss/giao-duc.rss",
            "suc-khoe": "https://thanhnien.vn/rss/suc-khoe.rss",
            "giai-tri": "https://thanhnien.vn/rss/giai-tri.rss",
            "the-thao": "https://thanhnien.vn/rss/the-thao.rss",
        },
    },
    "dantri": {
        "display_name": "Dan Tri",
        "domain": "dantri.com.vn",
        "content_classes": ("singular-content", "e-magazine__body"),
        "feeds": {
            "tin-moi-nhat": "https://dantri.com.vn/rss/home.rss",
            "kinh-doanh": "https://dantri.com.vn/rss/kinh-doanh.rss",
            "the-gioi": "https://dantri.com.vn/rss/the-gioi.rss",
            "phap-luat": "https://dantri.com.vn/rss/phap-luat.rss",
            "giao-duc": "https://dantri.com.vn/rss/giao-duc.rss",
            "suc-khoe": "https://dantri.com.vn/rss/suc-khoe.rss",
            "giai-tri": "https://dantri.com.vn/rss/giai-tri.rss",
            "the-thao": "https://dantri.com.vn/rss/the-thao.rss",
        },
    },
    "vietnamnet": {
        "display_name": "VietnamNet",
        "domain": "vietnamnet.vn",
        "content_classes": ("maincontent", "main-content"),
        "feeds": {
            "thoi-su": "https://vietnamnet.vn/rss/thoi-su.rss",
        },
    },
    "vietnamplus": {
        "display_name": "VietnamPlus",
        "domain": "vietnamplus.vn",
        "content_classes": ("article__body", "cms-body"),
        "feeds": {
            "thoi-su": "https://www.vietnamplus.vn/rss/thoi-su.rss",
            "the-gioi": "https://www.vietnamplus.vn/rss/the-gioi.rss",
            "kinh-te": "https://www.vietnamplus.vn/rss/kinh-te.rss",
            "van-hoa": "https://www.vietnamplus.vn/rss/van-hoa.rss",
            "the-thao": "https://www.vietnamplus.vn/rss/the-thao.rss",
            "suc-khoe": "https://www.vietnamplus.vn/rss/suc-khoe.rss",
            "phap-luat": "https://www.vietnamplus.vn/rss/phap-luat.rss",
            "doi-song": "https://www.vietnamplus.vn/rss/doi-song.rss",
            "giao-duc": "https://www.vietnamplus.vn/rss/giao-duc.rss",
        },
    },
}

USER_AGENT = "VietnameseNERCrawler/1.0 (+https://github.com/NguyenLTLinh/Vietnamese_NER)"
TAG_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"[ \t\r\f\v]+")
SKIP_TAGS = {"script", "style", "noscript", "figure", "figcaption", "table", "aside", "nav", "footer", "header"}


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def clean_inline(text: str) -> str:
    text = unescape(TAG_RE.sub(" ", text or ""))
    text = unicodedata.normalize("NFC", text)
    return SPACE_RE.sub(" ", text).strip()


def normalize_url(url: str) -> str:
    parsed = urlsplit((url or "").strip())
    return urlunsplit((parsed.scheme, parsed.netloc.lower(), parsed.path.rstrip("/"), "", ""))


def xml_field(node: ET.Element, name: str) -> str:
    for child in node:
        if child.tag.split("}")[-1] == name:
            return "".join(child.itertext()).strip()
    return ""


def parse_rss(xml_bytes: bytes) -> Iterable[Tuple[str, str, str, str]]:
    """Yield (title, url, published_date, description) from an RSS/Atom feed."""
    for item in ET.fromstring(xml_bytes).iter():
        if item.tag.split("}")[-1] != "item":
            continue
        title = clean_inline(xml_field(item, "title"))
        url = normalize_url(xml_field(item, "link"))
        published_date = (
            xml_field(item, "pubDate")
            or xml_field(item, "date")
            or xml_field(item, "published")
        ).strip()
        description = clean_inline(xml_field(item, "description"))
        if title and url:
            yield title, url, published_date, description


class ArticleBodyExtractor(HTMLParser):
    """Extract paragraph text from site-specific article body containers (stdlib only)."""

    def __init__(self, target_classes: Tuple[str, ...]):
        super().__init__(convert_charrefs=True)
        self.target_classes = set(target_classes)
        self.target_depth = 0
        self.article_depth = 0
        self.skip_depth = 0
        self.in_p = False
        self.buf: List[str] = []
        self.target_paragraphs: List[str] = []
        self.fallback_paragraphs: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tag = tag.lower()
        attr_map = dict(attrs)
        classes = set((attr_map.get("class") or "").split())

        if self.skip_depth > 0 or tag in SKIP_TAGS:
            self.skip_depth += 1
            return

        if self.target_depth > 0:
            self.target_depth += 1
        elif classes & self.target_classes:
            self.target_depth = 1

        if self.article_depth > 0:
            self.article_depth += 1
        elif tag == "article":
            self.article_depth = 1

        if tag == "p" and (self.target_depth > 0 or self.article_depth > 0):
            self.in_p = True
            self.buf = []

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self.skip_depth > 0:
            self.skip_depth -= 1
            return

        if tag == "p" and self.in_p:
            para = clean_inline(" ".join(self.buf))
            if para:
                if self.target_depth > 0:
                    self.target_paragraphs.append(para)
                elif self.article_depth > 0:
                    self.fallback_paragraphs.append(para)
            self.in_p = False
            self.buf = []

        if self.target_depth > 0:
            self.target_depth -= 1
        if self.article_depth > 0:
            self.article_depth -= 1

    def handle_data(self, data: str) -> None:
        if self.skip_depth == 0 and self.in_p:
            self.buf.append(data)


def extract_article_content(html_text: str, content_classes: Tuple[str, ...]) -> str:
    """Extract clean multi-paragraph article content from an HTML document."""
    parser = ArticleBodyExtractor(content_classes)
    parser.feed(html_text)
    parser.close()
    paragraphs = parser.target_paragraphs or parser.fallback_paragraphs
    return "\n".join(paragraphs)


def fetch_article_content(
    session: requests.Session,
    url: str,
    content_classes: Tuple[str, ...],
    timeout: int = 15,
) -> str:
    response = session.get(url, timeout=timeout)
    response.raise_for_status()
    response.encoding = response.encoding or "utf-8"
    return extract_article_content(response.text, content_classes)


def read_existing_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader)


def write_csv_atomic(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False
        ) as target:
            temp_path = Path(target.name)
            writer = csv.DictWriter(target, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def crawl_sources(
    sources: List[str],
    output_path: Path,
    max_per_source: int = 32,
    min_words: int = 80,
    delay: float = 0.5,
    overwrite: bool = False,
) -> List[Dict[str, object]]:
    existing = [] if overwrite else read_existing_csv(output_path)
    seen_urls = {normalize_url(row.get("url", "")) for row in existing if row.get("url")}
    next_id = max((int(r["id"]) for r in existing if str(r.get("id", "")).isdigit()), default=0) + 1
    all_rows: List[Dict[str, object]] = list(existing)

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    for src_key in sources:
        cfg = SOURCE_CONFIG[src_key]
        display_name = cfg["display_name"]
        domain = cfg["domain"]
        feeds = cfg["feeds"]
        per_feed_quota = max(1, (max_per_source + len(feeds) - 1) // len(feeds))
        collected_for_source = sum(1 for r in all_rows if r.get("source") == display_name)
        print(f"\n[{display_name}] existing={collected_for_source}/{max_per_source}", flush=True)

        for category, rss_url in feeds.items():
            if collected_for_source >= max_per_source:
                break
            try:
                rss_resp = session.get(rss_url, timeout=15)
                rss_resp.raise_for_status()
                items = list(parse_rss(rss_resp.content))
            except (requests.RequestException, ET.ParseError) as exc:
                print(f"  {category}: RSS error ({exc})", flush=True)
                continue

            added_in_cat = 0
            for title, url, published_date, description in items:
                if collected_for_source >= max_per_source or added_in_cat >= per_feed_quota:
                    break
                host = urlsplit(url).hostname or ""
                if url in seen_urls or (host != domain and not host.endswith("." + domain)):
                    continue
                try:
                    content = fetch_article_content(session, url, cfg["content_classes"])
                except requests.RequestException:
                    continue

                if description and content and not content.startswith(description[:30]):
                    full_content = f"{description}\n{content}" if src_key == "vnexpress" else content
                else:
                    full_content = content
                word_count = len(full_content.split())
                if word_count < min_words:
                    continue

                all_rows.append({
                    "id": str(next_id),
                    "title": title,
                    "url": url,
                    "source": display_name,
                    "category": category,
                    "published_date": published_date,
                    "description": description,
                    "content": full_content,
                    "word_count": str(word_count),
                })
                seen_urls.add(url)
                next_id += 1
                collected_for_source += 1
                added_in_cat += 1
                if delay > 0:
                    time.sleep(delay)

            print(f"  {category}: +{added_in_cat} (source total: {collected_for_source}/{max_per_source})", flush=True)

    write_csv_atomic(output_path, all_rows)
    print(f"\nSaved {len(all_rows)} documents to {output_path}", flush=True)
    return all_rows


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["all", *SOURCE_CONFIG], default="all")
    parser.add_argument("--max-per-source", type=int, default=32,
                        help="Target number of articles per news outlet (default: 32, total 160 across 5 outlets).")
    parser.add_argument("--min-words", type=int, default=80,
                        help="Skip articles shorter than this word count.")
    parser.add_argument("--delay", type=float, default=0.5,
                        help="Delay in seconds between article requests.")
    parser.add_argument("--output", type=Path, default=Path("data/raw/raw_documents.csv"))
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite output CSV instead of appending new URLs.")
    args = parser.parse_args()

    if args.max_per_source < 1:
        parser.error("--max-per-source must be positive.")
    sources = list(SOURCE_CONFIG) if args.source == "all" else [args.source]
    crawl_sources(
        sources=sources,
        output_path=resolve(args.output),
        max_per_source=args.max_per_source,
        min_words=args.min_words,
        delay=args.delay,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
