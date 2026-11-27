"""Clean HTML-to-Markdown section parser and intra-snapshot link graph builder for WixQA."""

from __future__ import annotations

import html
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Final

_WIX_ARTICLE_URL_RE: Final = re.compile(
    r"https?://support\.wix\.com/(?:[a-z]{2}/)?article/([^\"'#?\s>]+)",
    re.IGNORECASE,
)
_WS_RE: Final = re.compile(r"[ \t]+")
_MULTI_NL_RE: Final = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class OutLink:
    target_doc_id: str
    target_title: str


@dataclass(frozen=True)
class ParsedWixArticle:
    doc_id: str
    title: str
    url: str
    article_type: str
    markdown: str
    out_links: list[OutLink]
    all_corpus_out_links_count: int


@dataclass
class SmartDocMetadata:
    doc_id: str
    canonical_entities: list[str] = field(default_factory=list)
    fault_or_intent_archetypes: list[str] = field(default_factory=list)
    key_mechanisms: list[str] = field(default_factory=list)
    out_links: list[OutLink] = field(default_factory=list)
    backlinks: list[OutLink] = field(default_factory=list)


def normalize_wix_article_slug(url: str) -> str | None:
    m = _WIX_ARTICLE_URL_RE.search(url.strip())
    if not m:
        return None
    return m.group(1).strip("/").lower()


def build_slug_index(
    raw_corpus_path: Path, selected_ids: set[str] | None = None
) -> tuple[dict[str, tuple[str, str]], dict[str, dict[str, Any]]]:
    """Stream ``wix_kb_corpus.jsonl`` once to index all article slugs and load selected rows."""
    slug_to_doc: dict[str, tuple[str, str]] = {}
    selected_rows: dict[str, dict[str, Any]] = {}
    with raw_corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            did = str(row["id"]).strip()
            title = str(row.get("title") or "").strip() or did
            url = str(row.get("url") or "").strip()
            slug = normalize_wix_article_slug(url)
            if slug:
                slug_to_doc[slug] = (did, title)
            if selected_ids is None or did in selected_ids:
                selected_rows[did] = row
    return slug_to_doc, selected_rows


class _WixMarkdownParser(HTMLParser):
    """Converts Wix KB HTML fragments into structured Markdown without gluing words."""

    def __init__(
        self,
        *,
        doc_id: str,
        has_h2_or_h3: bool,
        slug_to_doc: Mapping[str, tuple[str, str]],
    ) -> None:
        super().__init__(convert_charrefs=True)
        self.doc_id = doc_id
        self.has_h2_or_h3 = has_h2_or_h3
        self.slug_to_doc = slug_to_doc
        self._buf: list[str] = []
        self._list_stack: list[tuple[str, int]] = []
        self._in_heading: str | None = None
        self._heading_buf: list[str] = []
        self._in_table = False
        self._table_rows: list[list[str]] = []
        self._cur_row: list[str] | None = None
        self._in_cell = False
        self._cell_buf: list[str] = []
        self._in_info_title = False
        self._info_title_buf: list[str] = []
        self._ignore_depth = 0
        self.raw_out_links: list[OutLink] = []
        self._seen_targets: set[str] = set()

    def _emit(self, text: str) -> None:
        if self._ignore_depth > 0:
            return
        if self._in_heading is not None:
            self._heading_buf.append(text)
        elif self._in_info_title:
            self._info_title_buf.append(text)
        elif self._in_cell:
            self._cell_buf.append(text)
        else:
            self._buf.append(text)

    def _ensure_newline(self, min_newlines: int = 1) -> None:
        if self._in_heading is not None or self._in_info_title:
            return
        if self._in_cell:
            if self._cell_buf and not self._cell_buf[-1].endswith((" ", "\n")):
                self._cell_buf.append(" ")
            return
        joined_tail = "".join(self._buf[-4:])
        trailing = len(joined_tail) - len(joined_tail.rstrip("\n"))
        if self._buf and trailing < min_newlines:
            self._buf.append("\n" * (min_newlines - trailing))

    def _heading_prefix(self, tag: str) -> str:
        if tag in ("h1", "h2"):
            return "##"
        if tag == "h3":
            return "###"
        if tag == "h4":
            return "###" if self.has_h2_or_h3 else "##"
        return "####"

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if t in ("script", "style", "svg", "iframe"):
            self._ignore_depth += 1
            return
        if self._ignore_depth > 0:
            return

        if t == "a":
            href = attr_map.get("href", "")
            slug = normalize_wix_article_slug(href)
            if slug and slug in self.slug_to_doc:
                tid, ttitle = self.slug_to_doc[slug]
                if tid != self.doc_id and tid not in self._seen_targets:
                    self._seen_targets.add(tid)
                    self.raw_out_links.append(OutLink(target_doc_id=tid, target_title=ttitle))
            return

        if t in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._ensure_newline(2)
            self._in_heading = self._heading_prefix(t)
            self._heading_buf = []
        elif t == "br":
            self._emit(" " if self._in_cell else "\n")
        elif t == "hr":
            self._ensure_newline(2)
            self._emit("---\n\n")
        elif t in ("ul", "ol"):
            if not self._in_cell:
                self._ensure_newline(1 if self._list_stack else 2)
            self._list_stack.append((t, 0))
        elif t == "li":
            if self._in_cell:
                if self._cell_buf and not self._cell_buf[-1].endswith((" ", "; ")):
                    self._cell_buf.append("; ")
            else:
                self._ensure_newline(1)
                indent = "  " * max(0, len(self._list_stack) - 1)
                if self._list_stack:
                    kind, idx = self._list_stack[-1]
                    idx += 1
                    self._list_stack[-1] = (kind, idx)
                    marker = f"{idx}. " if kind == "ol" else "- "
                else:
                    marker = "- "
                self._emit(f"{indent}{marker}")
        elif t == "table":
            self._ensure_newline(2)
            self._in_table = True
            self._table_rows = []
        elif t == "tr" and self._in_table:
            self._cur_row = []
        elif t in ("th", "td") and self._in_table:
            self._in_cell = True
            self._cell_buf = []
        elif t == "div":
            cls = attr_map.get("class", "")
            if "info-title" in cls.split():
                self._ensure_newline(2)
                self._in_info_title = True
                self._info_title_buf = []
            elif not self._in_cell and not self._list_stack:
                if self._buf and not self._buf[-1].endswith(("\n", " ")):
                    self._buf.append("\n")
        elif t in ("p", "blockquote", "pre", "figure", "figcaption"):
            self._ensure_newline(2)
        elif t in ("strong", "b"):
            self._emit("**")
        elif t in ("em", "i"):
            self._emit("*")
        elif t == "code":
            self._emit("`")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "svg", "iframe"):
            self._ignore_depth = max(0, self._ignore_depth - 1)
            return
        if self._ignore_depth > 0:
            return

        if t in ("h1", "h2", "h3", "h4", "h5", "h6") and self._in_heading is not None:
            heading_text = _WS_RE.sub(" ", "".join(self._heading_buf).replace("\xa0", " ")).strip()
            prefix = self._in_heading
            self._in_heading = None
            self._heading_buf = []
            if heading_text:
                self._buf.append(f"{prefix} {heading_text}\n\n")
        elif t in ("ul", "ol"):
            if self._list_stack:
                self._list_stack.pop()
            if not self._in_cell:
                self._ensure_newline(2 if not self._list_stack else 1)
        elif t == "li":
            if not self._in_cell:
                self._ensure_newline(1)
        elif t in ("th", "td") and self._in_table and self._in_cell:
            cell_txt = _WS_RE.sub(" ", "".join(self._cell_buf).replace("\xa0", " ")).strip()
            cell_txt = cell_txt.lstrip("; ").replace("|", "\\|")
            self._in_cell = False
            self._cell_buf = []
            if self._cur_row is not None:
                self._cur_row.append(cell_txt)
        elif t == "tr" and self._in_table and self._cur_row is not None:
            if any(c for c in self._cur_row):
                self._table_rows.append(self._cur_row)
            self._cur_row = None
        elif t == "table" and self._in_table:
            self._in_table = False
            if self._table_rows:
                ncols = max(len(r) for r in self._table_rows)
                lines: list[str] = []
                for idx, row in enumerate(self._table_rows):
                    padded = row + [""] * (ncols - len(row))
                    lines.append("| " + " | ".join(padded) + " |")
                    if idx == 0:
                        lines.append("| " + " | ".join(["---"] * ncols) + " |")
                self._buf.append("\n".join(lines) + "\n\n")
            self._table_rows = []
        elif t == "div":
            if self._in_info_title:
                title_txt = _WS_RE.sub(
                    " ", "".join(self._info_title_buf).replace("\xa0", " ")
                ).strip()
                self._in_info_title = False
                self._info_title_buf = []
                if title_txt:
                    self._buf.append(f"**{title_txt}** ")
            elif not self._in_cell:
                self._ensure_newline(1)
        elif t in ("p", "blockquote", "pre", "figure", "figcaption"):
            self._ensure_newline(2)
        elif t in ("strong", "b"):
            self._emit("**")
        elif t in ("em", "i"):
            self._emit("*")
        elif t == "code":
            self._emit("`")

    def handle_data(self, data: str) -> None:
        self._emit(data.replace("\xa0", " "))

    def markdown(self) -> str:
        raw = "".join(self._buf)
        raw = re.sub(r"\*\*\s*\*\*", "", raw)
        lines = [_WS_RE.sub(" ", line).rstrip() for line in raw.splitlines()]
        cleaned = "\n".join(lines).strip()
        return _MULTI_NL_RE.sub("\n\n", cleaned)


def parse_wix_html(
    *,
    doc_id: str,
    title: str,
    url: str,
    article_type: str,
    html_content: str,
    fallback_contents: str,
    slug_to_doc: Mapping[str, tuple[str, str]],
) -> ParsedWixArticle:
    """Parse raw Wix KB HTML into clean Markdown headings/tables/lists + resolved out_links."""
    has_h2_or_h3 = bool(re.search(r"<h[23]\b", html_content, re.IGNORECASE))
    parser = _WixMarkdownParser(
        doc_id=doc_id,
        has_h2_or_h3=has_h2_or_h3,
        slug_to_doc=slug_to_doc,
    )
    parser.feed(html_content or "")
    parser.close()
    md = parser.markdown()
    if not md:
        md = html.unescape(fallback_contents).replace("\xa0", " ").strip()
    return ParsedWixArticle(
        doc_id=doc_id,
        title=title,
        url=url,
        article_type=article_type,
        markdown=md,
        out_links=parser.raw_out_links,
        all_corpus_out_links_count=len(parser.raw_out_links),
    )


def _build_metadata_header(meta: SmartDocMetadata, article_type: str) -> str:
    lines = [
        "[Document Metadata & Related Articles]",
        f"- Article Type: {article_type}",
    ]
    if meta.canonical_entities:
        lines.append(f"- Canonical Entities: {'; '.join(meta.canonical_entities[:12])}")
    if meta.fault_or_intent_archetypes:
        lines.append(
            f"- Fault / Intent Archetypes: {'; '.join(meta.fault_or_intent_archetypes[:6])}"
        )
    if meta.key_mechanisms:
        lines.append(f"- Key Mechanisms: {'; '.join(meta.key_mechanisms[:6])}")
    if meta.out_links:
        lines.append("- Related Articles (Out-Links):")
        for lk in meta.out_links[:10]:
            lines.append(f"  - [{lk.target_doc_id}] {lk.target_title}")
    if meta.backlinks:
        lines.append("- Referenced By (Backlinks):")
        for lk in meta.backlinks[:8]:
            lines.append(f"  - [{lk.target_doc_id}] {lk.target_title}")
    return "\n".join(lines)


def _resolve_in_snapshot_links(
    articles: Mapping[str, ParsedWixArticle],
) -> tuple[dict[str, list[OutLink]], dict[str, list[OutLink]]]:
    in_snapshot_ids = set(articles)
    backlinks_map: dict[str, list[OutLink]] = {did: [] for did in articles}
    outlinks_map: dict[str, list[OutLink]] = {}
    for did, art in articles.items():
        in_snap_out = [lk for lk in art.out_links if lk.target_doc_id in in_snapshot_ids]
        outlinks_map[did] = in_snap_out
        for lk in in_snap_out:
            if all(b.target_doc_id != did for b in backlinks_map[lk.target_doc_id]):
                backlinks_map[lk.target_doc_id].append(
                    OutLink(target_doc_id=did, target_title=art.title)
                )
    return outlinks_map, backlinks_map
