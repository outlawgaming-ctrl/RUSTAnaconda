"""Unit tests for fetch.py with a synthetic package; no network.

    python3 -I tools/agility-sdk/test_fetch.py
"""

import hashlib
import io
import os
import sys
import tempfile
import unittest
import zipfile
from unittest import mock

# `python -I` leaves the script folder off sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fetch  # noqa: E402

CORE = b"synthetic core"
LAYERS = b"synthetic layers"
CORE_MEMBER = "build/native/bin/x64/D3D12Core.dll"
LAYERS_MEMBER = "build/native/bin/x64/d3d12SDKLayers.dll"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def package(core=CORE):
    """A synthetic package with the members fetch.py reads, and one it
    must not write."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr(CORE_MEMBER, core)
        z.writestr(LAYERS_MEMBER, LAYERS)
        z.writestr("build/native/bin/x64/d3dconfig.exe", b"not fetched")
        z.writestr("../escape.dll", b"not fetched")
        z.writestr("LICENSE.txt", b"licence")
        z.writestr("distributable files.txt", b"list")
    return buffer.getvalue()


class Fetch(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.package = package()
        self.downloads = 0
        patches = [
            mock.patch.object(fetch, "PACKAGE_SHA256", sha(self.package)),
            mock.patch.object(
                fetch,
                "RUNTIME",
                {
                    CORE_MEMBER: ("D3D12Core.dll", sha(CORE)),
                    LAYERS_MEMBER: ("d3d12SDKLayers.dll", sha(LAYERS)),
                },
            ),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def get(self, _url, dest):
        self.downloads += 1
        dest.write(self.package)

    def test_writes_only_the_two_dlls_and_the_two_notices(self):
        self.assertTrue(fetch.fetch(self.folder, self.get))
        self.assertEqual(
            sorted(os.listdir(self.folder)),
            ["D3D12Core.dll", "LICENSE.txt", "d3d12SDKLayers.dll", "distributable files.txt"],
        )
        with open(os.path.join(self.folder, "D3D12Core.dll"), "rb") as f:
            self.assertEqual(f.read(), CORE)

    def test_files_already_right_mean_no_download(self):
        fetch.fetch(self.folder, self.get)
        self.assertFalse(fetch.fetch(self.folder, self.get))
        self.assertEqual(self.downloads, 1)

    def test_a_changed_dll_is_fetched_again(self):
        fetch.fetch(self.folder, self.get)
        with open(os.path.join(self.folder, "D3D12Core.dll"), "wb") as f:
            f.write(b"other")
        self.assertTrue(fetch.fetch(self.folder, self.get))
        self.assertEqual(self.downloads, 2)

    def test_a_wrong_package_hash_refuses_and_writes_nothing(self):
        self.package = package(core=b"another core")
        with self.assertRaisesRegex(fetch.FetchError, "nupkg: SHA-256"):
            fetch.fetch(self.folder, self.get)
        self.assertEqual(os.listdir(self.folder), [])

    def test_a_wrong_dll_hash_refuses_and_writes_nothing(self):
        self.package = package(core=b"another core")
        with mock.patch.object(fetch, "PACKAGE_SHA256", sha(self.package)):
            with self.assertRaisesRegex(fetch.FetchError, "D3D12Core.dll: SHA-256"):
                fetch.fetch(self.folder, self.get)
        self.assertEqual(os.listdir(self.folder), [])

    def test_the_folder_is_out_else_the_work_folder_else_an_error(self):
        self.assertEqual(fetch.out_folder("x", {}), os.path.abspath("x"))
        work = os.path.abspath("w")
        self.assertEqual(
            fetch.out_folder(None, {"ANACONDA_WORK": work}), os.path.join(work, "agility-sdk")
        )
        with self.assertRaisesRegex(fetch.FetchError, "--out"):
            fetch.out_folder(None, {})


class Pin(unittest.TestCase):
    def test_the_url_names_the_pinned_version(self):
        self.assertIn(f"/{fetch.VERSION}/", fetch.PACKAGE_URL)
        self.assertTrue(fetch.PACKAGE_URL.endswith(f".{fetch.VERSION}.nupkg"))


if __name__ == "__main__":
    unittest.main()
