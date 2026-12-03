"""Fetch concise Crossref records for the DOI-bearing bibliography entries."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from urllib.parse import quote
from urllib.request import Request, urlopen

root = Path(__file__).resolve().parent
source = (root / "references.bib").read_text(encoding="utf-8")
dois = sorted(set(re.findall(r"doi\s*=\s*\{([^}]+)\}", source, flags=re.I)))


def fetch(doi):
    url = "https://api.crossref.org/works/" + quote(doi, safe="/")
    request = Request(url, headers={"User-Agent": "PAMF-manuscript-reference-check/1.0"})
    try:
        with urlopen(request, timeout=25) as response:
            work = json.load(response)["message"]
        return {"doi": doi, "source": url, "title": work.get("title", []),
                "authors": [f"{a.get('given', '')} {a.get('family', '')}".strip()
                            for a in work.get("author", [])],
                "venue": work.get("container-title", []), "volume": work.get("volume"),
                "issue": work.get("issue"), "pages": work.get("page"),
                "published": work.get("published"), "published_online": work.get("published-online")}
    except Exception as exc:
        return {"doi": doi, "source": url, "error": str(exc)}


evidence_file = root / "evidence/crossref_metadata.json"
previous = json.loads(evidence_file.read_text(encoding="utf-8")) if evidence_file.exists() else []
by_doi = {record["doi"]: record for record in previous}
pending = [doi for doi in dois if doi not in by_doi or "error" in by_doi[doi]]
with ThreadPoolExecutor(max_workers=1) as pool:
    for record in pool.map(fetch, pending):
        by_doi[record["doi"]] = record
records = [by_doi[doi] for doi in dois]
evidence_file.write_text(
    json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
for record in records:
    print(record["doi"], record.get("title", record.get("error")),
          record.get("volume"), record.get("issue"), record.get("pages"))
