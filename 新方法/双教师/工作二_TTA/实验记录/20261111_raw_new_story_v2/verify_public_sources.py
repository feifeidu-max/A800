import concurrent.futures
import json
import sys
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

SOURCES = {
    "r2d2": "https://arxiv.org/abs/1805.08136",
    "tip_adapter": "https://arxiv.org/abs/2207.09519",
    "crt": "https://arxiv.org/abs/1910.09217",
    "ranpac": "https://arxiv.org/abs/2307.02251",
    "stability_selection": "https://arxiv.org/abs/0809.2932",
    "deep_ensembles": "https://arxiv.org/abs/1612.01474",
    "lame": "https://arxiv.org/abs/2201.05718",
    "logit_adjustment": "https://arxiv.org/abs/2007.07314",
    "recent_3d_gfs": "https://arxiv.org/abs/2607.15331",
    "recent_3d_fusion": "https://arxiv.org/abs/2609.21522",
}


class Meta(HTMLParser):
    def __init__(self):
        super().__init__()
        self.values = {}

    def handle_starttag(self, tag, attrs):
        data = dict(attrs)
        name = data.get("name", "")
        if tag == "meta" and name.startswith("citation_"):
            self.values.setdefault(name, []).append(data.get("content", ""))


def fetch(item):
    key, url = item
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "ResearchReferenceCheck/1.0"})
        with urllib.request.urlopen(request, timeout=25) as response:
            text = response.read(4_000_000).decode("utf-8", errors="replace")
            parser = Meta()
            parser.feed(text)
            return key, {"url": url, "status": response.status, "metadata": parser.values,
                         "read_scope": "official HTML metadata and abstract only"}
    except Exception as exc:
        return key, {"url": url, "status": "unavailable", "error": str(exc)}


def main():
    destination = Path(sys.argv[1])
    if destination.exists():
        raise RuntimeError("Refuse existing output")
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        result = dict(pool.map(fetch, SOURCES.items()))
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for key, value in result.items():
        meta = value.get("metadata", {})
        print(key, value["status"])
        print("title:", meta.get("citation_title", []))
        print("date:", meta.get("citation_date", []))
        print("abstract:", meta.get("citation_abstract", []))


if __name__ == "__main__":
    main()
