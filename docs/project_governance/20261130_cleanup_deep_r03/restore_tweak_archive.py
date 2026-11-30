import argparse
import hashlib
import json
import os
import pathlib
import sys

CHUNK = 4 * 1024 * 1024

def safe_existing(path, root):
    q = path
    while q != root:
        st = q.lstat()
        if getattr(st, "st_file_attributes", 0) & 1024:
            raise ValueError("reparse point on path: " + str(q))
        if q.parent == q:
            raise ValueError("path outside project")
        q = q.parent
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("resolved path outside project")

def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                return h.hexdigest()
            h.update(b)

parser = argparse.ArgumentParser(description="Verify or reconstruct the historical Tweak data TAR.")
mode = parser.add_mutually_exclusive_group(required=True)
mode.add_argument("--verify", action="store_true")
mode.add_argument("--restore", action="store_true")
parser.add_argument("--root", default="E:/type10-7")
args = parser.parse_args()
root = pathlib.Path(args.root).resolve()
folder = pathlib.Path(__file__).resolve().parent
manifest_file = folder / "tweak_archive_manifest.json"
structure_file = folder / "tweak_archive_structure.bin"
safe_existing(manifest_file, root)
safe_existing(structure_file, root)
data = json.loads(manifest_file.read_text(encoding="utf-8"))
if data["schema"] != "archive-reconstruction-v1":
    raise ValueError("unknown manifest schema")
if structure_file.stat().st_size != data["structure_bytes"] or sha_file(structure_file) != data["structure_sha256"]:
    raise ValueError("archive structure verification failed")
relative = pathlib.PurePosixPath(data["original_path"])
if relative.is_absolute() or ".." in relative.parts:
    raise ValueError("unsafe original path")
archive = root.joinpath(*relative.parts)
safe_existing(archive.parent, root)
partial = archive.with_name(archive.name + ".restore.partial")
if args.restore and (archive.exists() or partial.exists()):
    raise FileExistsError("original or partial path already exists")
whole = hashlib.sha256()
written = 0
owned_partial = False
out = None

def consume(b):
    global written
    whole.update(b)
    written += len(b)
    if out is not None:
        out.write(b)

try:
    if args.restore:
        out = partial.open("xb")
        owned_partial = True
    with structure_file.open("rb") as structural:
        for index, member in enumerate(data["members"], 1):
            structural.seek(member["structure_offset"])
            header = structural.read(member["structure_bytes"])
            if len(header) != member["structure_bytes"]:
                raise ValueError("incomplete structural data")
            consume(header)
            relative_source = pathlib.PurePosixPath(member["source_path"])
            if relative_source.is_absolute() or ".." in relative_source.parts:
                raise ValueError("unsafe source path")
            source = root.joinpath(*relative_source.parts)
            safe_existing(source, root)
            before = source.stat()
            if before.st_size != member["source_bytes"]:
                raise ValueError("source size changed: " + member["member"])
            digest = hashlib.sha256()
            with source.open("rb") as f:
                while True:
                    b = f.read(CHUNK)
                    if not b:
                        break
                    digest.update(b)
                    consume(b)
            after = source.stat()
            if digest.hexdigest() != member["source_sha256"] or before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
                raise ValueError("source verification failed: " + member["member"])
            if index % 20 == 0:
                print("VERIFIED", index, "/", len(data["members"]), flush=True)
        structural.seek(data["tail_structure_offset"])
        tail = structural.read(data["tail_structure_bytes"])
        if len(tail) != data["tail_structure_bytes"]:
            raise ValueError("incomplete structural tail")
        consume(tail)
    if written != data["original_bytes"] or whole.hexdigest() != data["original_sha256"]:
        raise ValueError("reconstructed archive digest differs")
    if out is not None:
        out.flush()
        os.fsync(out.fileno())
        out.close()
        out = None
        if archive.exists():
            raise FileExistsError("original path appeared during restore")
        os.rename(partial, archive)
        owned_partial = False
        os.utime(archive, ns=(data["original_mtime_ns"], data["original_mtime_ns"]))
    print("VERIFIED_ARCHIVE", written, whole.hexdigest(), "RESTORED" if args.restore else "VERIFY_ONLY")
except BaseException:
    if out is not None:
        out.close()
    if owned_partial and partial.is_file():
        partial.unlink()
    raise
