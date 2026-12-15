#!/usr/bin/env python3
"""Stage a Hugging Face safetensors checkpoint on a disk that cannot hold all of it.

dsw_convert, dsw_verify and engram_pack open every shard the index names, but each reads only some
tensors: the converter never reads the two Engram tables (189 of DeepSeek-V4.1-Flash-1214's 475 GiB),
engram_pack reads nothing else, and the vision sidecar wants 1 GiB spread over 34 shards. For one
stage at a time, this keeps in full only the shards that stage mostly reads, and makes a stand-in of
every other: a sparse file of the shard's real size with its real header, holding the bytes of just
the tensors the stage reads (fetched by HTTP range). The tools see a complete checkpoint; a tensor
outside the stage reads back as zeros, so a stand-in is for these tools and the stage it was made for.

    stage_ckpt.py prepare REPO REVISION DIR --stage weights|engram|vision
        Fetch the index, make or refresh the stand-ins, delete full shards the stage does not need,
        and print (one per line) the shards the stage needs in full, for `hf download`.
    stage_ckpt.py verify REPO REVISION DIR
        SHA-256 of every full shard against the repository's (stand-ins are skipped).

A stand-in has a `<shard>.standin` file beside it naming its stage. Python 3.9+, no dependencies.
HF_TOKEN, if set, is sent to huggingface.co.
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

INDEX = "model.safetensors.index.json"
STAGES = {
    # what the stage reads
    "weights": lambda k: ".engram.embed." not in k,   # dsw_convert, dsw_verify (plan.cpp: Rule::Skip)
    "engram": lambda k: ".engram.embed." in k,        # engram_pack
    "vision": lambda k: k.startswith(("vision.", "aligner.", "image_")),  # tools/vision/pack_vision.py
}
CHUNK = 8 << 20


class _SameHostAuth(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but send the token only to the host it was meant for: a file's bytes come
    from a storage host by a signed URL, which needs no token and must not be given one."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).hostname != urllib.parse.urlsplit(req.full_url).hostname:
            for store in (new.headers, new.unredirected_hdrs):
                for key in [k for k in store if k.lower() == "authorization"]:
                    del store[key]
        return new


_OPENER = urllib.request.build_opener(_SameHostAuth)


def _open(req):
    if os.environ.get("HF_TOKEN"):
        req.add_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
    return _OPENER.open(req, timeout=120)


def request(repo, rev, name, start=None, end=None):
    """An open response for a file of the repository, or for bytes [start, end) of it."""
    req = urllib.request.Request(f"https://huggingface.co/{repo}/resolve/{rev}/{name}")
    if start is not None:
        req.add_header("Range", f"bytes={start}-{end - 1}")
    return _open(req)


def fetch(repo, rev, name, start, end):
    for attempt in range(5):
        try:
            with request(repo, rev, name, start, end) as r:
                data = r.read()
                total = int(r.headers["Content-Range"].rsplit("/", 1)[1])
            if len(data) != end - start:
                raise OSError(f"{name}: short read")
            return data, total
        except OSError:
            if attempt == 4:
                raise


def header(repo, rev, name):
    """(header JSON, payload offset, file size) of a remote shard."""
    first, total = fetch(repo, rev, name, 0, 8)
    size, = struct.unpack("<Q", first)
    if not 1 <= size <= 100 << 20 or 8 + size > total:
        raise ValueError(f"{name}: bad safetensors header length")
    raw, _ = fetch(repo, rev, name, 8, 8 + size)
    return json.loads(raw), raw, 8 + size, total


def forget(root, name):
    """Drop `hf download --local-dir`'s record of a shard, so that it never takes a stand-in for it."""
    for ext in (".metadata", ".lock"):
        try:
            os.remove(os.path.join(root, ".cache", "huggingface", "download", name + ext))
        except FileNotFoundError:
            pass


def make_standin(repo, rev, root, name, keys, stage, head):
    """A sparse file of the shard's size: its header, and the bytes of `keys`."""
    tensors, raw, base, total = head
    spans = sorted((base + tensors[k]["data_offsets"][0], base + tensors[k]["data_offsets"][1]) for k in keys)
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        elif b > a:
            merged.append([a, b])
    path = os.path.join(root, name)
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        for a, b in merged:
            for at in range(a, b, CHUNK):
                data, _ = fetch(repo, rev, name, at, min(at + CHUNK, b))
                f.seek(at)
                f.write(data)
        f.truncate(total)
    with open(path + ".standin", "w") as f:
        f.write(stage + "\n")
    forget(root, name)
    os.replace(tmp, path)
    return sum(b - a for a, b in merged)


def prepare(repo, rev, root, stage):
    os.makedirs(root, exist_ok=True)
    with request(repo, rev, INDEX) as r:
        raw = r.read()
    with open(os.path.join(root, INDEX), "wb") as f:
        f.write(raw)
    index = json.loads(raw)["weight_map"]
    reads = STAGES[stage]
    shards = {}
    for key, name in index.items():
        if "/" in name or not name.endswith(".safetensors"):
            raise ValueError(f"unexpected shard name in the index: {name!r}")
        shards.setdefault(name, []).append(key)
    with ThreadPoolExecutor(8) as pool:
        heads = dict(zip(sorted(shards), pool.map(lambda n: header(repo, rev, n), sorted(shards))))
    # A shard is kept in full when the stage reads most of its bytes; the headers say.
    full, standins = [], []
    for name in sorted(shards):
        tensors, _, base, total = heads[name]
        if set(shards[name]) != set(tensors) - {"__metadata__"}:
            raise ValueError(f"{name}: the index and the shard's header name different tensors")
        wanted = [k for k in shards[name] if reads(k)]
        size = sum(tensors[k]["data_offsets"][1] - tensors[k]["data_offsets"][0] for k in wanted)
        (full if size * 2 > total - base else standins).append((name, wanted))

    def do(item):
        name, wanted = item
        path, mark = os.path.join(root, name), os.path.join(root, name + ".standin")
        made = open(mark).read().strip() if os.path.exists(mark) else None
        if os.path.exists(path) and made == stage:
            return 0
        if os.path.exists(path):
            os.remove(path)  # a full shard this stage does not read, or another stage's stand-in
        return make_standin(repo, rev, root, name, wanted, stage, heads[name])

    with ThreadPoolExecutor(8) as pool:
        fetched = sum(pool.map(do, standins))
    for name, _ in full:  # a stand-in where the stage needs the shard itself: make way for the download
        mark = os.path.join(root, name + ".standin")
        if os.path.exists(mark):
            os.remove(os.path.join(root, name))
            os.remove(mark)
            forget(root, name)
    print(f"stage {stage}: {len(full)} shards in full, {len(standins)} stand-ins ({fetched} bytes fetched)", file=sys.stderr)
    for name, _ in full:
        print(name)


def link(root, shards):
    """Make root (which holds the repository's index) read its shards from a complete copy elsewhere."""
    if os.path.realpath(root) == os.path.realpath(shards):
        sys.exit("the shards' directory is the staging directory itself")
    with open(os.path.join(root, INDEX)) as f:
        names = sorted(set(json.load(f)["weight_map"].values()))
    for name in names:
        if os.path.basename(name) != name or name.startswith("."):
            sys.exit(f"the index names a shard outside the checkpoint: {name}")
        path = os.path.join(root, name)
        for old in (path, path + ".standin"):  # an earlier staged run's file or stand-in
            if os.path.lexists(old):
                os.remove(old)
        forget(root, name)
        os.symlink(os.path.join(os.path.abspath(shards), name), path)
    print(f"{len(names)} shards linked from {shards}", file=sys.stderr)


def verify(repo, rev, root, sizes=False, complete=False):
    with request(repo, rev, INDEX) as r:
        index = r.read()
    names = sorted(set(json.loads(index)["weight_map"].values()))
    req = urllib.request.Request(f"https://huggingface.co/api/models/{repo}/tree/{rev}?limit=1000")
    with _open(req) as r:
        tree = [e for e in json.load(r) if e.get("lfs")]
    want = {e["path"]: e["lfs"]["oid"] for e in tree}

    if sizes:  # a complete copy kept elsewhere: the same index, every shard there at its size
        bad = 0
        with open(os.path.join(root, INDEX), "rb") as f:
            if f.read() != index:
                bad += 1
                print(f"MISMATCH {INDEX}: not the repository's", file=sys.stderr)
        size = {e["path"]: e["lfs"]["size"] for e in tree}
        for name in names:
            path = os.path.join(root, name)
            got = os.path.getsize(path) if os.path.isfile(path) and not os.path.exists(path + ".standin") else None
            if got != size.get(name):
                bad += 1
                print(f"MISMATCH {name}: {got} bytes here, {size.get(name)} in the repository", file=sys.stderr)
        print(f"{len(names)} shard sizes and the index checked against {repo}@{rev[:8]}: {bad} mismatches", file=sys.stderr)
        return 1 if bad else 0

    def sha(name):
        path = os.path.join(root, name)
        if os.path.exists(path + ".standin"):
            return name, "a stand-in" if complete else None
        if not os.path.isfile(path):
            return name, "missing"
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while data := f.read(CHUNK):
                h.update(data)
        return name, h.hexdigest()

    bad = checked = 0
    with ThreadPoolExecutor(4) as pool:
        for name, got in pool.map(sha, names):
            if got is None:
                continue
            checked += 1
            if got != want.get(name):
                bad += 1
                print(f"MISMATCH {name}: {got}, the repository has {want.get(name)}", file=sys.stderr)
    if complete and checked != len(names):
        bad += 1
    print(f"{checked} full shards checked against {repo}@{rev[:8]}: {bad} mismatches", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["prepare", "verify", "link"])
    p.add_argument("repo")
    p.add_argument("revision")
    p.add_argument("dir")
    p.add_argument("--stage", choices=sorted(STAGES))
    p.add_argument("--sizes", action="store_true", help="verify: a complete copy, by the index and shard sizes only")
    p.add_argument("--complete", action="store_true", help="verify: every shard must be here in full (no stand-ins)")
    p.add_argument("--shards", help="link: the directory holding a complete copy's shards")
    a = p.parse_args()
    if a.command == "verify":
        sys.exit(verify(a.repo, a.revision, a.dir, a.sizes, a.complete))
    if a.command == "link":
        if not a.shards:
            p.error("link needs --shards")
        sys.exit(link(a.dir, a.shards))
    if not a.stage:
        p.error("prepare needs --stage")
    prepare(a.repo, a.revision, a.dir, a.stage)
