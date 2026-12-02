"""Check every paper and documentation link in the knowledge base against the live web.

Run by hand (it needs the network):  python scripts/check_links.py

arXiv links are checked for more than existence: the title arXiv reports for the
identifier must match the title written in the entry, so a mistyped identifier
that happens to point at some other paper is caught.
"""

from __future__ import annotations

import re
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

from modeldive.core import default_registry

ATOM = "{http://www.w3.org/2005/Atom}"
AGENT = {"User-Agent": "modeldive-link-check/1.0"}


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2}


def arxiv_titles(identifiers: list[str]) -> dict[str, str]:
    url = f"https://export.arxiv.org/api/query?id_list={','.join(identifiers)}&max_results={len(identifiers)}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as response:
        feed = ET.fromstring(response.read())
    titles = {}
    for entry in feed.iter(f"{ATOM}entry"):
        identifier = entry.findtext(f"{ATOM}id", "").rsplit("/", 1)[-1].split("v")[0]
        titles[identifier] = " ".join(entry.findtext(f"{ATOM}title", "").split())
    return titles


def status(url: str) -> int:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=30) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code
    except OSError:
        return 0


def main() -> int:
    links = {(label, url) for entry in default_registry().knowledge.values() for label, url in entry.links}
    papers = {url.rsplit("/", 1)[-1]: label for label, url in links if "arxiv.org/abs/" in url}
    others = sorted({url for _, url in links if "arxiv.org/abs/" not in url})
    problems = 0

    titles = arxiv_titles(sorted(papers))
    for identifier, label in sorted(papers.items()):
        actual = titles.get(identifier)
        claimed = words(re.sub(r"\(\d{4}\)$", "", label))
        overlap = len(claimed & words(actual or "")) / max(len(claimed), 1)
        ok = actual is not None and overlap >= 0.6
        problems += not ok
        print(
            f"{'ok  ' if ok else 'FAIL'} arXiv:{identifier}  {label!r}"
            + ("" if ok else f"\n       arXiv says: {actual!r}")
        )

    for url in others:
        code = status(url)
        ok = code == 200
        problems += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {code} {url}")

    print(f"\n{len(papers)} papers and {len(others)} other links checked, {problems} problem(s).")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
