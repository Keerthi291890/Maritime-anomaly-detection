"""SHA-256 manifest of everything you will upload.  Run BEFORE upload and again on
the downloaded copy AFTER upload; the two manifests must be identical.
Usage: python make_manifest.py <folder> > manifest.txt"""
import hashlib, os, sys
root = sys.argv[1]
for dp, _, fs in sorted(os.walk(root)):
    for f in sorted(fs):
        p = os.path.join(dp, f); h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""): h.update(chunk)
        print(h.hexdigest(), os.path.relpath(p, root).replace(os.sep, "/"))
