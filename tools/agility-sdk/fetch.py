"""Fetches the D3D12 Agility SDK runtime the host loads (docs/design.md
§2.1, §2.5; step 67): Microsoft's D3D12Core.dll and d3d12SDKLayers.dll from
the pinned NuGet package, each checked against its SHA-256. The files are
Microsoft's, under the licence terms the package's LICENSE.txt gives
(written beside them), and never go in git.

    python3 -I tools/agility-sdk/fetch.py [--out <folder>]

The folder is --out, else agility-sdk in ANACONDA_WORK. The host looks for
it there (crates/d3d12/src/runtime.rs). Standard library only.
"""

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.request
import zipfile

# The pinned release. Its D3D12SDKVersion (the middle number) is
# crates/d3d12/src/runtime.rs SDK_VERSION; a test there keeps them equal.
VERSION = "1.620.2"
PACKAGE_URL = (
    "https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.d3d12/"
    f"{VERSION}/microsoft.direct3d.d3d12.{VERSION}.nupkg"
)
PACKAGE_SHA256 = "70489669c2bbeaf318b62d72b0ac3e753d521387bfc848c9763791c4e920bfcc"

# Package member: (file name written, its SHA-256). Fixed names, so no
# member name from the package is ever used as a path.
RUNTIME = {
    "build/native/bin/x64/D3D12Core.dll": (
        "D3D12Core.dll",
        "70a6d47d335b4a15180544c01a35b84474522a369dc582d85fe057313a3aeaa0",
    ),
    "build/native/bin/x64/d3d12SDKLayers.dll": (
        "d3d12SDKLayers.dll",
        "3140822f550003d322b0a0681e0c40af7364c561296a1d7eeb96b3258c9cd32d",
    ),
}

# Package member: file name written. The licence forbids removing
# Microsoft's notices, so they go with the files.
NOTICES = {
    "LICENSE.txt": "LICENSE.txt",
    "distributable files.txt": "distributable files.txt",
}

WORK_SWITCH = "ANACONDA_WORK"
WORK_SUBFOLDER = "agility-sdk"
READ_CHUNK_BYTES = 1 << 20
# Seconds a connect or a read may wait, so a stalled download fails a CI job
# instead of hanging it.
DOWNLOAD_TIMEOUT_SECONDS = 60


class FetchError(Exception):
    """The fetch refused or failed; nothing half-written is left."""


def out_folder(out, environ):
    """The folder to write to: `out`, else agility-sdk in ANACONDA_WORK.
    Never the checkout by default: the files must stay out of git."""
    if out:
        return os.path.abspath(out)
    work = environ.get(WORK_SWITCH)
    if work:
        return os.path.join(os.path.abspath(work), WORK_SUBFOLDER)
    raise FetchError(f"give --out <folder> or set {WORK_SWITCH}")


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(READ_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def already_fetched(folder):
    """Whether every runtime file is in `folder` with its pinned hash."""
    for name, sha256 in RUNTIME.values():
        path = os.path.join(folder, name)
        if not os.path.isfile(path) or sha256_of(path) != sha256:
            return False
    return True


def download(url, dest):
    """Writes the bytes at `url` to the open binary file `dest`."""
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        for chunk in iter(lambda: response.read(READ_CHUNK_BYTES), b""):
            dest.write(chunk)


def write_whole(folder, name, data):
    """Writes `data` as `name` in `folder` through a temporary name and a
    rename, so a half-written file is never left under `name`."""
    final = os.path.join(folder, name)
    with tempfile.NamedTemporaryFile(dir=folder, delete=False, suffix=".part") as f:
        f.write(data)
        part = f.name
    os.replace(part, final)


def extract(package, folder):
    """Checks and writes the runtime files and the notices from the
    checked `package` (a path). Every hash is checked before any file is
    written, so a refused package writes nothing."""
    with zipfile.ZipFile(package) as z:
        files = {}
        for member, (name, sha256) in RUNTIME.items():
            data = z.read(member)
            got = hashlib.sha256(data).hexdigest()
            if got != sha256:
                raise FetchError(f"{member}: SHA-256 {got}, expected {sha256}")
            files[name] = data
        for member, name in NOTICES.items():
            files[name] = z.read(member)
    for name, data in files.items():
        write_whole(folder, name, data)


def fetch(folder, get=download):
    """Makes `folder` hold the pinned runtime files and the notices;
    downloads only when they are not there already. `get(url, file)`
    downloads (a parameter for the tests). Returns whether it downloaded."""
    os.makedirs(folder, exist_ok=True)
    if already_fetched(folder):
        return False
    with tempfile.NamedTemporaryFile(dir=folder, delete=False, suffix=".nupkg") as f:
        package = f.name
    try:
        with open(package, "wb") as f:
            get(PACKAGE_URL, f)
        got = sha256_of(package)
        # Checked before the file is opened as a zip: a package that is
        # not the pinned one is never parsed.
        if got != PACKAGE_SHA256:
            raise FetchError(f"{PACKAGE_URL}: SHA-256 {got}, expected {PACKAGE_SHA256}")
        extract(package, folder)
    finally:
        os.remove(package)
    return True


def main(argv, environ):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", help="folder to write to (default: agility-sdk in ANACONDA_WORK)")
    args = parser.parse_args(argv)
    try:
        folder = out_folder(args.out, environ)
        downloaded = fetch(folder)
    except (FetchError, OSError, zipfile.BadZipFile, KeyError) as e:
        print(f"agility-sdk: {e}", file=sys.stderr)
        return 1
    state = "fetched" if downloaded else "already there"
    print(
        f"agility-sdk: Agility SDK {VERSION} {state} in {folder}. The files are Microsoft's, "
        "under the Microsoft DirectX licence terms in the LICENSE.txt beside them, "
        "for use on Windows only."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], os.environ))
