"""Download the WASI Python and Wasmtime that isolated.py runs fixture code in, into ./wasi.

Pinned to the files the 24 published runs used; the two archives are checked against their sha256.
"""
import hashlib
import io
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WASI = HERE / "wasi"
PYTHON_ZIP = ("https://github.com/brettcannon/cpython-wasi-build/releases/download/v3.13.17/python-3.13.17-wasi_sdk-24.zip",
              "ceec2512d4bf2d2377a4791603e9879329c9b6aa0e7514a19ef827cdefe3b274")
WASMTIME_WHEEL = ("https://files.pythonhosted.org/packages/8c/77/4ab35eab43a4c333c19b41c6150335444b95cb45069959e3ea73b3b6ad7b/wasmtime-51.0.0-py3-none-win_amd64.whl",
                  "ee0f1c5da515e1b8caaeb755102421a610704777830771d06290fb1e37a9cc49")
# pure-Python, loaded inside the guest from /pkg
GUEST_LIBS = ["pytest==8.4.2", "pluggy==1.7.0", "iniconfig==2.3.1", "packaging==26.4", "pygments==2.21.0"]


def fetch(url, sha256):
    data = urllib.request.urlopen(url, timeout=120).read()
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        sys.exit(f"{url}: sha256 {got}, expected {sha256}")
    return zipfile.ZipFile(io.BytesIO(data))


def main():
    if WASI.exists():
        sys.exit(f"{WASI} exists; delete it to fetch again")
    fetch(*PYTHON_ZIP).extractall(WASI / "python")
    fetch(*WASMTIME_WHEEL).extractall(WASI / "runtime")
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--only-binary", ":all:",
                    "--target", str(WASI / "libs"), *GUEST_LIBS], check=True)
    # the guest never reads package metadata; the published runs had none
    for extra in [*(WASI / "libs").glob("*.dist-info"), WASI / "libs/bin"]:
        shutil.rmtree(extra, ignore_errors=True)
    (WASI / "cache").mkdir()
    (WASI / "cache.toml").write_text(f'[cache]\ndirectory = "{(WASI / "cache").as_posix()}"\n', encoding="utf-8")
    print("ok:", WASI)


if __name__ == "__main__":
    main()
