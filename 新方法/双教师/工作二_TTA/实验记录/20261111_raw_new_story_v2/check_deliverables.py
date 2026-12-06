import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent
result = {"markdown": [], "sources": []}
for path in sorted(ROOT.glob("*.md")):
    text = path.read_text(encoding="utf-8")
    entry = {"file": path.name, "utf8_bytes": len(text.encode("utf-8")),
             "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
             "within_240000_bytes": len(text.encode("utf-8")) < 240000,
             "code_fences_balanced": text.count("```") % 2 == 0,
             "local_links": [], "nonempty": bool(text.strip())}
    for target in re.findall(r"\]\(([^)]+)\)", text):
        if target.startswith(("https://", "http://", "#")):
            continue
        target = unquote(target.split("#", 1)[0])
        resolved = path.parent / target
        entry["local_links"].append({"target": target, "exists": resolved.exists()})
    result["markdown"].append(entry)
metadata = json.loads((ROOT / "公开文献元数据核验.json").read_text(encoding="utf-8"))
for key, value in metadata.items():
    title = value.get("metadata", {}).get("citation_title", [])
    result["sources"].append({"key": key, "http_status": value["status"],
                              "has_title": bool(title), "title": title})
result["passed"] = all(
    item["within_240000_bytes"] and item["code_fences_balanced"] and item["nonempty"]
    and all(link["exists"] for link in item["local_links"])
    for item in result["markdown"]
) and all(item["http_status"] == 200 and item["has_title"] for item in result["sources"])
out = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "文档与引用检查.json")
if out.exists():
    raise RuntimeError("Refuse existing output")
out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
if not result["passed"]:
    raise SystemExit(1)
