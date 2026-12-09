"""Free public web research & source-book lookup via Wikipedia, Wikiquote, Open Library, and Crossref."""

from __future__ import annotations

import re
from contextlib import nullcontext
from typing import Any
from urllib.parse import quote

import httpx

HEADERS = {
    "User-Agent": "PaperPhilosophyStudio/0.1 (https://localhost/paper-philosophy-studio; local-tool@example.com) httpx",
    "Accept": "application/json",
}

_STOPWORDS = {
    "about", "after", "against", "among", "another", "around", "because", "before",
    "between", "claim", "claims", "could", "during", "every", "first", "found",
    "from", "great", "have", "into", "more", "most", "much", "often", "other",
    "people", "popular", "quote", "quoted", "rather", "said", "says", "should",
    "since", "some", "someone", "something", "such", "than", "that", "their",
    "there", "these", "they", "thing", "think", "this", "those", "through",
    "very", "what", "when", "where", "which", "while", "with", "without", "would",
    "wrote", "written", "years",
}


def _client_ctx(client: httpx.Client | None):
    if client is not None:
        return nullcontext(client)
    return httpx.Client(timeout=10.0, headers=HEADERS, follow_redirects=True)


def _clean_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").strip()


def _wiki_url(domain: str, title: str) -> str:
    slug = quote(title.replace(" ", "_"), safe="/():")
    return f"https://{domain}/wiki/{slug}"


def _build_concise_query(claim_text: str, max_terms: int = 6) -> str:
    """Extract concise meaningful keywords, quoted titles, and proper nouns from a claim sentence."""
    text = claim_text or ""
    selected: list[str] = []
    seen: set[str] = set()

    # 1. Prioritize words inside explicit quotes (book/essay titles)
    for quoted in re.findall(r'["\u201c]([^"\u201d]{3,60})["\u201d]', text):
        for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", quoted):
            low = tok.lower()
            if low in _STOPWORDS or len(low) < 3 or low in seen:
                continue
            seen.add(low)
            selected.append(tok)

    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", text)
    # 2. Prioritize multi-word capitalized proper noun phrases and years
    for tok in tokens:
        if len(selected) >= max_terms:
            break
        low = tok.lower()
        if low in _STOPWORDS or len(low) < 3 or low in seen:
            continue
        if tok[0].isupper() or tok.isdigit():
            seen.add(low)
            selected.append(tok)
    for tok in tokens:
        if len(selected) >= max_terms:
            break
        low = tok.lower()
        if low in _STOPWORDS or len(low) < 3 or low in seen:
            continue
        seen.add(low)
        selected.append(tok)
    return " ".join(selected[:max_terms]).strip() or text.strip()[:60]


def search_wikipedia(
    query: str,
    limit: int = 3,
    client: httpx.Client | None = None,
) -> list[dict[str, str]]:
    """Search English Wikipedia and fetch concise REST summaries for top hits."""
    q = (query or "").strip()
    if not q:
        return []
    results: list[dict[str, str]] = []
    try:
        with _client_ctx(client) as c:
            resp = c.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": q,
                    "srlimit": max(1, limit),
                    "format": "json",
                },
            )
            resp.raise_for_status()
            hits = (resp.json().get("query") or {}).get("search") or []
            for idx, hit in enumerate(hits[:limit]):
                title = str(hit.get("title") or "").strip()
                if not title:
                    continue
                url = _wiki_url("en.wikipedia.org", title)
                snippet = _clean_html(str(hit.get("snippet") or ""))
                if idx < 2:
                    try:
                        sum_resp = c.get(
                            f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(title.replace(' ', '_'), safe='')}"
                        )
                        if sum_resp.status_code == 200:
                            sum_data = sum_resp.json()
                            extract = str(sum_data.get("extract") or "").strip()
                            if extract:
                                snippet = extract[:700]
                            canonical = ((sum_data.get("content_urls") or {}).get("desktop") or {}).get("page")
                            if canonical:
                                url = str(canonical)
                    except Exception:
                        pass
                results.append(
                    {
                        "source": "wikipedia",
                        "title": title,
                        "url": url,
                        "snippet": snippet,
                    }
                )
    except Exception:
        return []
    return results


def search_wikiquote(
    query: str,
    limit: int = 2,
    client: httpx.Client | None = None,
) -> list[dict[str, str]]:
    """Search Wikiquote and check whether the top page lists Misattributed/Disputed quotes."""
    q = (query or "").strip()
    if not q:
        return []
    results: list[dict[str, str]] = []
    try:
        with _client_ctx(client) as c:
            resp = c.get(
                "https://en.wikiquote.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": q,
                    "srlimit": max(1, limit),
                    "format": "json",
                },
            )
            resp.raise_for_status()
            hits = (resp.json().get("query") or {}).get("search") or []
            for idx, hit in enumerate(hits[:limit]):
                title = str(hit.get("title") or "").strip()
                if not title:
                    continue
                url = _wiki_url("en.wikiquote.org", title)
                snippet = _clean_html(str(hit.get("snippet") or ""))
                has_misattributed = False
                if idx == 0:
                    try:
                        sec_resp = c.get(
                            "https://en.wikiquote.org/w/api.php",
                            params={
                                "action": "parse",
                                "page": title,
                                "prop": "sections",
                                "format": "json",
                            },
                        )
                        if sec_resp.status_code == 200:
                            sections = ((sec_resp.json().get("parse") or {}).get("sections")) or []
                            sec_names = [str(s.get("line") or "") for s in sections]
                            has_misattributed = any(
                                any(flag in name.lower() for flag in ("misattributed", "disputed", "misquoted"))
                                for name in sec_names
                            )
                    except Exception:
                        pass
                    try:
                        ext_resp = c.get(
                            "https://en.wikiquote.org/w/api.php",
                            params={
                                "action": "query",
                                "prop": "extracts",
                                "explaintext": "1",
                                "exchars": "1800",
                                "titles": title,
                                "format": "json",
                            },
                        )
                        if ext_resp.status_code == 200:
                            pages = ((ext_resp.json().get("query") or {}).get("pages")) or {}
                            for page_obj in pages.values():
                                extract = str(page_obj.get("extract") or "").strip()
                                if extract:
                                    snippet = extract[:900]
                                    break
                    except Exception:
                        pass
                results.append(
                    {
                        "source": "wikiquote",
                        "title": title,
                        "url": url,
                        "snippet": snippet,
                        "has_misattributed_section": "true" if has_misattributed else "false",
                    }
                )
    except Exception:
        return []
    return results


def search_open_library(
    query: str,
    limit: int = 3,
    client: httpx.Client | None = None,
) -> list[dict[str, str]]:
    """Search Open Library for published source books, authors, and first publication years."""
    q = (query or "").strip()
    if not q:
        return []
    results: list[dict[str, str]] = []
    try:
        with _client_ctx(client) as c:
            resp = c.get(
                "https://openlibrary.org/search.json",
                params={
                    "q": q,
                    "limit": max(1, limit),
                    "fields": "title,author_name,first_publish_year,key",
                },
            )
            resp.raise_for_status()
            docs = resp.json().get("docs") or []
            for doc in docs[:limit]:
                title = str(doc.get("title") or "").strip()
                key = str(doc.get("key") or "").strip()
                if not title or not key:
                    continue
                authors_list = [str(a).strip() for a in (doc.get("author_name") or []) if str(a).strip()]
                authors = ", ".join(authors_list[:3]) if authors_list else "Unknown author"
                year = str(doc.get("first_publish_year") or "").strip()
                year_label = f" ({year})" if year else ""
                url = f"https://openlibrary.org{key}" if key.startswith("/") else f"https://openlibrary.org/{key}"
                results.append(
                    {
                        "source": "openlibrary",
                        "title": title,
                        "authors": authors,
                        "year": year,
                        "url": url,
                        "snippet": f"{title} by {authors}{year_label}",
                    }
                )
    except Exception:
        return []
    return results


def search_crossref(
    query: str,
    limit: int = 2,
    client: httpx.Client | None = None,
) -> list[dict[str, str]]:
    """Search Crossref for academic papers and psychological studies."""
    q = (query or "").strip()
    if not q:
        return []
    results: list[dict[str, str]] = []
    try:
        with _client_ctx(client) as c:
            resp = c.get(
                "https://api.crossref.org/works",
                params={"query": q, "rows": max(1, limit)},
            )
            resp.raise_for_status()
            items = ((resp.json().get("message") or {}).get("items")) or []
            for item in items[:limit]:
                titles = item.get("title") or []
                title = str(titles[0]).strip() if titles else ""
                if not title:
                    continue
                authors_raw = item.get("author") or []
                first_author = ""
                if authors_raw:
                    first = authors_raw[0]
                    first_author = str(first.get("family") or first.get("name") or "").strip()
                year = ""
                for date_key in ("published-print", "published-online", "created", "issued"):
                    parts = ((item.get(date_key) or {}).get("date-parts")) or []
                    if parts and parts[0]:
                        year = str(parts[0][0])
                        break
                doi = str(item.get("DOI") or "").strip()
                url = f"https://doi.org/{doi}" if doi else str(item.get("URL") or "").strip()
                if not url:
                    continue
                author_str = f" by {first_author}" if first_author else ""
                year_str = f" ({year})" if year else ""
                results.append(
                    {
                        "source": "crossref",
                        "title": title,
                        "url": url,
                        "snippet": f"{title}{author_str}{year_str}",
                    }
                )
    except Exception:
        return []
    return results


def _dedupe_records(records: list[dict[str, str]]) -> list[dict[str, str]]:
    deduped: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for rec in records:
        url = rec.get("url", "").strip()
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        deduped.append(rec)
    return deduped


def lookup_books_and_theories(terms: list[str], max_terms: int = 4) -> list[dict[str, str]]:
    """Query Open Library + Wikipedia for thinkers, concepts, and primary source books."""
    cleaned_terms: list[str] = []
    seen: set[str] = set()
    for term in terms:
        clean = str(term or "").strip()
        if not clean:
            continue
        low = clean.lower()
        if low in seen:
            continue
        seen.add(low)
        cleaned_terms.append(clean)
        if len(cleaned_terms) >= max_terms:
            break

    if not cleaned_terms:
        return []

    collected: list[dict[str, str]] = []
    with httpx.Client(timeout=10.0, headers=HEADERS, follow_redirects=True) as client:
        for term in cleaned_terms:
            collected.extend(search_open_library(term, limit=2, client=client))
            collected.extend(search_wikipedia(term, limit=1, client=client))
    return _dedupe_records(collected)


def gather_claim_evidence(claim_text: str, category: str) -> list[dict[str, str]]:
    """Gather public web evidence for a single fact-check claim without burning LLM search quota."""
    query = _build_concise_query(claim_text, max_terms=6)
    if not query:
        return []
    cat = (category or "").strip()
    low_claim = (claim_text or "").lower()
    has_quote_hint = any(ch in low_claim for ch in ('"', "'", "\u201c", "\u201d")) or bool(
        re.search(r"\b(wrote|said|called|quote|quoted)\b", low_claim)
    )
    evidence: list[dict[str, str]] = []
    with httpx.Client(timeout=10.0, headers=HEADERS, follow_redirects=True) as client:
        evidence.extend(search_wikipedia(query, limit=2, client=client))
        if cat == "quote_attribution" or has_quote_hint:
            evidence.extend(search_wikiquote(query, limit=2, client=client))
        if cat == "empirical_study":
            evidence.extend(search_crossref(query, limit=2, client=client))
        elif cat in {"philosophical_concept", "historical_fact"}:
            evidence.extend(search_open_library(query, limit=2, client=client))
    return _dedupe_records(evidence)
