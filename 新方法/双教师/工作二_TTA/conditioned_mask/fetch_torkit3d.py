#!/usr/bin/env python3
"""Fetch one fixed official torkit3d archive and extract bounded UTF-8 text only."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener
import zipfile

COMMIT = "235ecf60497271136f5552cb45bb7cf75ab1cb09"
URL = "https://github.com/Jiayuan-Gu/torkit3d/archive/" + COMMIT + ".zip"
ROOT = "torkit3d-" + COMMIT
MAX_ARCHIVE = 32 * 1024 * 1024
MAX_MEMBER = 4 * 1024 * 1024
MAX_EXPANDED = 64 * 1024 * 1024
TEXT_SUFFIXES = {".py", ".cpp", ".cc", ".c", ".cu", ".cuh", ".h", ".hpp", ".toml", ".cfg", ".ini", ".in", ".md", ".rst", ".txt", ".yml", ".yaml", ".json", ".sh", ".bat", ".cmake"}
TEXT_NAMES = {"LICENSE", "LICENSE.txt", "COPYING", "Makefile", "Dockerfile", ".gitignore", ".gitmodules", ".gitattributes", ".flake8", ".clang-format"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def allowed_url(url):
    parsed = urlparse(url)
    require(parsed.scheme == "https" and parsed.hostname in ("github.com", "codeload.github.com") and not parsed.username and not parsed.password, "Nonofficial or non-HTTPS redirect rejected")


class OfficialRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        allowed_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prior-receipt", type=Path, required=True)
    args = parser.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    receipt = dict(repository="Jiayuan-Gu/torkit3d", commit=COMMIT, requested_url=URL,
                   status="started", external_code_executed=False, installed=False, compiled=False,
                   extractor_sha256=sha(Path(__file__).read_bytes()), files={}, skipped_nontext=[])
    try:
        archive_path = out / ("torkit3d_" + COMMIT + ".zip")
        allowed_url(URL)
        request = Request(URL, headers={"User-Agent": "fixed-source-static-audit/1.0"})
        opener = build_opener(OfficialRedirect())
        digest, size = hashlib.sha256(), 0
        with opener.open(request, timeout=30) as response, archive_path.open("xb") as stream:
            allowed_url(response.geturl())
            receipt["final_url"] = response.geturl()
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                size += len(block)
                require(size <= MAX_ARCHIVE, "Archive size limit")
                digest.update(block)
                stream.write(block)
        receipt.update(archive_name=archive_path.name, archive_bytes=size, archive_sha256=digest.hexdigest())
        source = out / "source"
        source.mkdir()
        total, text_bytes, seen = 0, 0, set()
        with zipfile.ZipFile(archive_path) as archive:
            members = archive.infolist()
            require(len(members) <= 4000, "Member count limit")
            receipt["archive_entry_count"] = len(members)
            for item in members:
                name = item.filename
                require("\\" not in name and "\x00" not in name and ":" not in name, "Unsafe member characters")
                path = PurePosixPath(name)
                require(not path.is_absolute() and path.parts and path.parts[0] == ROOT and ".." not in path.parts, "Unsafe member path")
                require(name.rstrip("/") == str(path), "Nonnormal archive path")
                require(all(part.rstrip(" .") == part and not re.fullmatch(r"(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(\..*)?", part) for part in path.parts), "Unsafe Windows member component")
                lower = name.rstrip("/").casefold()
                require(lower not in seen, "Duplicate/case-colliding member")
                seen.add(lower)
                mode = item.external_attr >> 16
                require(stat.S_IFMT(mode) in (0, stat.S_IFREG, stat.S_IFDIR), "Symlink/special member rejected")
                require(not (item.flag_bits & 1), "Encrypted member rejected")
                if item.is_dir():
                    continue
                require(len(path.parts) > 1 and 0 <= item.file_size <= MAX_MEMBER, "Member size/path limit")
                total += item.file_size
                require(total <= MAX_EXPANDED, "Expanded archive size limit")
                relative = PurePosixPath(*path.parts[1:])
                metadata = dict(bytes=item.file_size, compressed_bytes=item.compress_size)
                if relative.suffix.lower() not in TEXT_SUFFIXES and relative.name not in TEXT_NAMES:
                    receipt["skipped_nontext"].append(dict(path=str(relative), **metadata))
                    continue
                content = archive.read(item)
                content.decode("utf-8")
                require(b"\x00" not in content, "NUL in claimed text member")
                require(len(content) == item.file_size, "Expanded member length mismatch")
                target = source.joinpath(*relative.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(content)
                text_bytes += len(content)
                receipt["files"][str(relative)] = dict(sha256=sha(content), **metadata)
        require("setup.py" in receipt["files"] and "torkit3d/version.py" in receipt["files"], "Required build entry files absent")
        prior = json.loads(args.prior_receipt.read_text(encoding="utf-8"))
        matches = {}
        for name, record in prior["files"].items():
            if record["repo"] != "Jiayuan-Gu/torkit3d":
                continue
            require(record["revision"] == COMMIT and name.startswith("torkit3d/"), "Prior revision mismatch")
            relative = name[len("torkit3d/"):]
            require(receipt["files"][relative]["sha256"] == record["sha256"] and receipt["files"][relative]["bytes"] == record["bytes"], "Archive differs from previous pinned raw file: " + relative)
            matches[relative] = record["sha256"]
        require(len(matches) == 7, "Expected seven previously reviewed torkit3d texts")
        receipt.update(status="completed", extracted_text_files=len(receipt["files"]), extracted_text_bytes=text_bytes,
                       archive_expanded_bytes=total, previous_raw_files_verified=matches,
                       pyproject_present="pyproject.toml" in receipt["files"], source_directory=str(source))
    except Exception as error:
        receipt.update(status="failed", error=type(error).__name__ + ": " + str(error))
        raise
    finally:
        with (out / "source_receipt.json").open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        print(json.dumps({key: value for key, value in receipt.items() if key not in ("files", "previous_raw_files_verified")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
