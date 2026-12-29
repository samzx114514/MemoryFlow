#!/usr/bin/env python3
"""Download TrajErrBench (THU-KEG/TrajDebug) and TheAgentCompany/experiments sources."""
import os
import sys
import json
import urllib.request
import urllib.error
import zipfile
from pathlib import Path

RAW_DIR = Path(r"f:\AntigravityProject\MemoryFlow\module_b_pipeline\raw_data")
RAW_DIR.mkdir(parents=True, exist_ok=True)


def test_url(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, dict(resp.headers), resp.read(256)
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read(256)
    except Exception as e:
        return -1, {}, str(e).encode()


def download_file(url: str, dest: Path) -> bool:
    print(f"Downloading {url} -> {dest} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            total = 0
            with dest.open("wb") as f:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    f.write(chunk)
                    total += len(chunk)
            print(f"  OK: {total / (1024*1024):.2f} MB")
            return True
    except Exception as e:
        print(f"  FAILED: {e}")
        if dest.exists():
            dest.unlink()
        return False


def main():
    # Check env proxy & git
    print("HTTP_PROXY:", os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy"))
    print("HTTPS_PROXY:", os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"))
    for p in [r"C:\Program Files\Git\bin\git.exe", r"C:\Program Files\Git\cmd\git.exe"]:
        if os.path.exists(p):
            print("Found git at:", p)

    # 1. Test and download THU-KEG/TrajDebug archive
    trajdebug_zip = RAW_DIR / "TrajDebug-main.zip"
    if not trajdebug_zip.exists():
        ok = download_file("https://github.com/THU-KEG/TrajDebug/archive/refs/heads/main.zip", trajdebug_zip)
        if not ok:
            ok = download_file("https://github.com/THU-KEG/TrajDebug/archive/refs/heads/master.zip", trajdebug_zip)
    else:
        print("TrajDebug-main.zip already exists:", trajdebug_zip.stat().st_size)

    if trajdebug_zip.exists():
        td_out = RAW_DIR / "TrajDebug"
        if not td_out.exists():
            print("Extracting TrajDebug en/ files...")
            with zipfile.ZipFile(trajdebug_zip) as zf:
                en_files = [n for n in zf.namelist() if "trajerrbench/en" in n.lower()]
                print(f"  Found {len(en_files)} trajerrbench/en entries in zip.")
                for n in zf.namelist():
                    if "trajerrbench/en" in n.lower() or n.endswith("README.md"):
                        zf.extract(n, td_out)
                print("  Extracted sample:", en_files[:10])

    # 2. Check TheAgentCompany/experiments page / archive or tree
    for url in [
        "https://github.com/TheAgentCompany/experiments/tree/main/evaluation/1.0.0",
        "https://raw.githubusercontent.com/TheAgentCompany/experiments/main/README.md",
    ]:
        st, hdrs, snippet = test_url(url)
        print(f"Probe {url} -> status={st}, len_snippet={len(snippet)}")
        if st == 200:
            print("  snippet:", snippet[:150])


if __name__ == "__main__":
    main()
