"""Collect Vietnamese news articles (RSS + full article content) into CSV.

Matches the 9-column schema used by the preprocessing pipeline:
    id, title, url, source, category, published_date, description, content, word_count

Supported sources (5 outlets):
    - VnExpress   (vnexpress.net)
    - Tuoi Tre    (tuoitre.vn)
    - Thanh Nien  (thanhnien.vn)
    - Dan Tri     (dantri.com.vn)
    - VietnamNet  (vietnamnet.vn)

Examples:
    python src/preprocessing/crawl.py --source all --max-per-source 32
    python src/preprocessing/crawl.py --existing data/raw/raw_documents.csv --output data/raw/new_34.csv --target-new 34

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


ROOT = Path(__file__).resolve().parents[2]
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
            "the-gioi": "https://vietnamnet.vn/rss/the-gioi.rss",
            "kinh-doanh": "https://vietnamnet.vn/rss/kinh-doanh.rss",
            "phap-luat": "https://vietnamnet.vn/rss/phap-luat.rss",
            "giao-duc": "https://vietnamnet.vn/rss/giao-duc.rss",
            "suc-khoe": "https://vietnamnet.vn/rss/suc-khoe.rss",
            "giai-tri": "https://vietnamnet.vn/rss/giai-tri.rss",
            "the-thao": "https://vietnamnet.vn/rss/the-thao.rss",
        },
    },
}

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
TAG_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"[ \t\r\f\v]+")
SKIP_TAGS = {"script", "style", "noscript", "figure", "figcaption", "table", "aside", "nav", "footer", "header"}
VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
SKIP_CLASS_TOKENS = ("box-star", "give-star", "modal", "popup", "box-comment", "box-relate")
BOILERPLATE_RE = re.compile(
    r"(?:Tặng sao|Chuyển sao|Bạn đang có:\s*\d+\s*sao|Số sao không đủ|Nạp thêm|Đăng nhập để|Bình luận của bạn)",
    re.I,
)


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def clean_inline(text: str) -> str:
    text = unescape(TAG_RE.sub(" ", text or ""))
    text = unicodedata.normalize("NFC", text)
    return SPACE_RE.sub(" ", text).strip()


def normalize_url(url: str) -> str:
    parsed = urlsplit((url or "").strip())
    return urlunsplit((parsed.scheme, parsed.netloc.lower(), parsed.path.rstrip("/"), "", ""))


def normalize_title(title: str) -> str:
    return clean_inline(title).lower()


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
        if tag in VOID_TAGS:
            return
        attr_map = dict(attrs)
        raw_class = (attr_map.get("class") or "").lower()
        classes = set(raw_class.split())

        if self.skip_depth > 0 or tag in SKIP_TAGS or any(tok in raw_class for tok in SKIP_CLASS_TOKENS):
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
        if tag in VOID_TAGS:
            return
        if self.skip_depth > 0:
            self.skip_depth -= 1
            return

        if tag == "p" and self.in_p:
            para = clean_inline(" ".join(self.buf))
            if para and not BOILERPLATE_RE.search(para):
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
    timeout: int = 8,
) -> str:
    response = session.get(url, timeout=timeout)
    response.raise_for_status()
    response.encoding = response.encoding or "utf-8"
    return extract_article_content(response.text, content_classes)


def read_existing_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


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
    existing_path: Optional[Path] = None,
    max_per_source: int = 32,
    target_new: Optional[int] = None,
    min_words: int = 100,
    delay: float = 0.4,
    overwrite: bool = False,
) -> List[Dict[str, object]]:
    ref_rows = read_existing_csv(existing_path) if existing_path else ([] if overwrite else read_existing_csv(output_path))
    out_existing = [] if (overwrite or (existing_path and existing_path.resolve() != output_path.resolve())) else list(ref_rows)
    seen_urls = {normalize_url(row.get("url", "")) for row in ref_rows + out_existing if row.get("url")}
    seen_titles = {normalize_title(row.get("title", "")) for row in ref_rows + out_existing if row.get("title")}
    next_id = max((int(r["id"]) for r in ref_rows + out_existing if str(r.get("id", "")).isdigit()), default=0) + 1
    all_rows: List[Dict[str, object]] = list(out_existing)

    # Distribute target_new evenly across sources when requested
    per_source_new_targets: Dict[str, int] = {}
    if target_new is not None:
        base, rem = divmod(target_new, len(sources))
        for idx, s in enumerate(sources):
            per_source_new_targets[s] = base + (1 if idx < rem else 0)

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    total_new_added = 0

    for src_key in sources:
        if target_new is not None and total_new_added >= target_new:
            break
        cfg = SOURCE_CONFIG[src_key]
        display_name = cfg["display_name"]
        domain = cfg["domain"]
        feeds = cfg["feeds"]

        if target_new is not None:
            want_new = min(per_source_new_targets[src_key], target_new - total_new_added)
            source_new = 0
            per_feed_quota = max(1, (want_new + len(feeds) - 1) // len(feeds))
            print(f"\n[{display_name}] target_new={want_new}", flush=True)
        else:
            collected_for_source = sum(1 for r in all_rows if r.get("source") == display_name)
            want_new = max(0, max_per_source - collected_for_source)
            source_new = 0
            per_feed_quota = max(1, (max_per_source + len(feeds) - 1) // len(feeds))
            print(f"\n[{display_name}] existing={collected_for_source}/{max_per_source}", flush=True)

        consecutive_rss_errors = 0
        for category, rss_url in feeds.items():
            if source_new >= want_new:
                break
            try:
                rss_resp = session.get(rss_url, timeout=8)
                rss_resp.raise_for_status()
                items = list(parse_rss(rss_resp.content))
                consecutive_rss_errors = 0
            except (requests.RequestException, ET.ParseError) as exc:
                print(f"  {category}: RSS error ({exc})", flush=True)
                consecutive_rss_errors += 1
                if consecutive_rss_errors >= 2:
                    print(f"  Skipping remaining feeds for {display_name} after repeated RSS errors.", flush=True)
                    break
                continue

            added_in_cat = 0
            attempts = 0
            for title, url, published_date, description in items:
                if source_new >= want_new or added_in_cat >= per_feed_quota or attempts >= 10:
                    break
                host = urlsplit(url).hostname or ""
                norm_t = normalize_title(title)
                if (
                    url in seen_urls
                    or norm_t in seen_titles
                    or (host != domain and not host.endswith("." + domain))
                ):
                    continue
                attempts += 1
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
                seen_titles.add(norm_t)
                next_id += 1
                source_new += 1
                total_new_added += 1
                added_in_cat += 1
                if delay > 0:
                    time.sleep(delay)

            print(f"  {category}: +{added_in_cat} (added for {display_name}: {source_new}/{want_new})", flush=True)

    # Top-up pass if any source fell short of its share when target_new is set
    if target_new is not None and total_new_added < target_new:
        print(f"\n[Top-up] Need {target_new - total_new_added} more articles...", flush=True)
        for src_key in sources:
            if total_new_added >= target_new:
                break
            cfg = SOURCE_CONFIG[src_key]
            display_name, domain = cfg["display_name"], cfg["domain"]
            consec_err = 0
            for category, rss_url in cfg["feeds"].items():
                if total_new_added >= target_new:
                    break
                try:
                    rss_resp = session.get(rss_url, timeout=8)
                    rss_resp.raise_for_status()
                    items = list(parse_rss(rss_resp.content))
                    consec_err = 0
                except (requests.RequestException, ET.ParseError):
                    consec_err += 1
                    if consec_err >= 2:
                        break
                    continue
                attempts = 0
                for title, url, published_date, description in items:
                    if total_new_added >= target_new or attempts >= 15:
                        break
                    host = urlsplit(url).hostname or ""
                    norm_t = normalize_title(title)
                    if url in seen_urls or norm_t in seen_titles or (host != domain and not host.endswith("." + domain)):
                        continue
                    attempts += 1
                    try:
                        content = fetch_article_content(session, url, cfg["content_classes"])
                    except requests.RequestException:
                        continue
                    full_content = f"{description}\n{content}" if (src_key == "vnexpress" and description and content and not content.startswith(description[:30])) else content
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
                    seen_titles.add(norm_t)
                    next_id += 1
                    total_new_added += 1
                    if delay > 0:
                        time.sleep(delay)

    write_csv_atomic(output_path, all_rows)
    print(f"\nAdded {total_new_added} new articles. Saved {len(all_rows)} rows to {output_path}", flush=True)
    return all_rows


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["all", *SOURCE_CONFIG], default="all")
    parser.add_argument("--max-per-source", type=int, default=32,
                        help="Target total articles per outlet when --target-new is not set (default: 32).")
    parser.add_argument("--target-new", type=int, default=None,
                        help="Collect exactly N new articles balanced across selected sources.")
    parser.add_argument("--existing", type=Path, default=None,
                        help="Existing raw CSV used to deduplicate URLs/titles and continue IDs.")
    parser.add_argument("--min-words", type=int, default=100,
                        help="Skip articles shorter than this word count.")
    parser.add_argument("--delay", type=float, default=0.4,
                        help="Delay in seconds between article requests.")
    parser.add_argument("--output", type=Path, default=Path("data/raw/raw_documents.csv"))
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite output CSV instead of appending new URLs.")
    args = parser.parse_args()

    if args.max_per_source < 1:
        parser.error("--max-per-source must be positive.")
    if args.target_new is not None and args.target_new < 1:
        parser.error("--target-new must be positive.")
    sources = list(SOURCE_CONFIG) if args.source == "all" else [args.source]
    crawl_sources(
        sources=sources,
        output_path=resolve(args.output),
        existing_path=resolve(args.existing) if args.existing else None,
        max_per_source=args.max_per_source,
        target_new=args.target_new,
        min_words=args.min_words,
        delay=args.delay,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
