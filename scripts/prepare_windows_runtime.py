"""Prepare or verify the pinned Windows x64 runtime. Network access is opt-in."""

import argparse
import hashlib
from http.client import HTTPException
import io
import json
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from medlens.inference.llama import MODEL_ID, REVISION, SERVER_SHA256
from medlens.inference.llama_server import BUILD, MODEL_NAME, MODEL_SHA256
from medlens.inference.profiles import get_profile, sha_file, strict_json, tokenizer_manifest, verify_tokenizer
from medlens.storage import is_link, publish_bytes, publish_new


PROJECT = Path(__file__).resolve().parents[1]
ARCHIVES = {
    "vulkan": (31011888, "be5eb82592b1a8c1829507ba806744fe24a13463ef2d8930b7f4280431a7b22d"),
    "cpu": (27690272, "abb2671a6475529131c87182872e660f61e8fa35ca5e2a70eeac3eeb9fe30523"),
}


def folder(root, relative):
    current = root
    path = Path(relative)
    if path.anchor or ".." in path.parts:
        raise ValueError("Invalid asset directory")
    for part in path.parts:
        current /= part
        if is_link(current):
            raise ValueError(f"Refusing a linked directory: {current}")
        current.mkdir(exist_ok=True)
    return current


def matches(path, size, digest):
    if is_link(path):
        raise ValueError(f"Refusing a linked asset: {path.name}")
    if not path.exists():
        return False
    if not path.is_file() or path.stat().st_size != size or sha_file(path) != digest:
        raise ValueError(f"Conflicting file: {path}. Move it aside and retry.")
    return True


def publish_stream(path, reader, size, digest):
    fd, temp = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".part", dir=path.parent)
    try:
        remaining = size
        checksum = hashlib.sha256()
        with os.fdopen(fd, "wb") as stream:
            while chunk := reader.read(min(1024 * 1024, remaining + 1)):
                remaining -= len(chunk)
                if remaining < 0:
                    raise ValueError(f"Oversized download: {path.name}")
                checksum.update(chunk)
                stream.write(chunk)
            if remaining or checksum.hexdigest() != digest:
                raise ValueError(f"Incomplete or incorrect download: {path.name}. Retry with --download.")
            stream.flush()
            os.fsync(stream.fileno())
        publish_new(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def obtain(path, size, digest, url, download):
    if matches(path, size, digest):
        return
    if not download:
        raise FileNotFoundError(f"Missing {path}. Retry with --download.")
    print("Downloading", path.name, flush=True)
    try:
        with urlopen(url, timeout=90) as response:
            publish_stream(path, response, size, digest)
    except (HTTPException, OSError) as exc:
        raise OSError(f"{path.name} transfer failed ({type(exc).__name__}). Retry with --download.") from None


def prepare_files(root, directory, source, files, manifest, download):
    destination = folder(root, directory)
    for name, pin in files.items():
        if Path(name).name != name or name in ("", ".", "..") or any(c in name for c in "/\\:"):
            raise ValueError("Invalid asset name")
        url = f"https://huggingface.co/{source['model_id']}/resolve/{source['revision']}/{name}?download=true"
        path = destination / name
        if source["model_id"] == "BAAI/bge-base-en-v1.5" and name == "tokenizer_config.json":
            if not matches(path, pin["bytes"], pin["sha256"]):
                # The shared pin describes Transformers' save_pretrained output.
                # Verify the original separately, then reproduce its normalized LF serialization.
                with tempfile.TemporaryDirectory(dir=destination) as stage:
                    raw = Path(stage) / name
                    obtain(raw, 366, "9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3",
                           url, download)
                    config = strict_json(raw.read_bytes())
                    config.update(backend="tokenizers", is_local=False, local_files_only=False)
                    body = (json.dumps(config, sort_keys=True, indent=2) + "\n").encode()
                    publish_stream(path, io.BytesIO(body), pin["bytes"], pin["sha256"])
        else:
            obtain(path, pin["bytes"], pin["sha256"], url, download)
    metadata = destination / manifest
    if is_link(metadata):
        raise ValueError(f"Refusing a linked manifest: {metadata}")
    if metadata.exists():
        if strict_json(metadata.read_bytes()) != source:
            raise ValueError(f"Conflicting manifest: {metadata}. Move it aside and retry.")
    else:
        publish_bytes(metadata, (json.dumps(source, indent=2) + "\n").encode())
    print(directory, "verified", flush=True)


def unpack(archive, directory):
    # The archive itself is pinned. Recheck installed DLLs on every offline run.
    with ZipFile(archive) as package:
        members = package.infolist()
        names = {entry.filename for entry in members}
        if (len({name.casefold() for name in names}) != len(members) or "llama-server.exe" not in names
                or any(name in ("", ".", "..") or any(c in name for c in "/\\:") for name in names)):
            raise ValueError("Unexpected llama.cpp archive layout")
        for path in directory.iterdir():
            if path.name not in names and path.suffix.lower() in (".dll", ".exe"):
                raise ValueError(f"Unexpected binary in {directory}. Use a separate directory per backend.")
        for entry in members:
            path = directory / entry.filename
            with package.open(entry) as reader:
                checksum = hashlib.file_digest(reader, "sha256").hexdigest()
            if entry.filename == "llama-server.exe" and checksum != SERVER_SHA256:
                raise ValueError("Wrong pinned server build")
            if not matches(path, entry.file_size, checksum):
                with package.open(entry) as reader:
                    publish_stream(path, reader, entry.file_size, checksum)


def prepare(root, backend, download):
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve()
    pins = strict_json((PROJECT / "configs/model-assets.json").read_bytes())["models"]
    for key, manifest in (("bge", "model-source.json"), ("bge_tokenizer", "tokenizer-source.json")):
        spec = pins[key]
        source = {"model_id": spec["repo_id"], "revision": spec["revision"],
                  "files": {name: pin["sha256"] for name, pin in spec["files"].items()}}
        prepare_files(root, spec["directory"], source, spec["files"], manifest, download)
    if backend == "search-only":
        return
    profile = get_profile("4b")
    source = tokenizer_manifest(profile)
    prepare_files(root, profile["tokenizer"]["directory"], source, source["files"],
                  "tokenizer-source.json", download)
    verify_tokenizer(root)
    directory = folder(root, ".cache/llama.cpp")
    name = f"llama-b{BUILD}-bin-win-{backend}-x64.zip"
    obtain(directory / name, *ARCHIVES[backend],
           f"https://github.com/ggml-org/llama.cpp/releases/download/b{BUILD}/{name}", download)
    unpack(directory / name, folder(directory, backend))
    print(backend, "server and libraries verified", flush=True)
    obtain(directory / MODEL_NAME, 3032091584, MODEL_SHA256,
           f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{MODEL_NAME}?download=true", download)
    print(MODEL_NAME, "verified", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT)
    parser.add_argument("--backend", choices=(*ARCHIVES, "search-only"), default="vulkan")
    parser.add_argument("--download", action="store_true", help="Download missing public assets")
    args = parser.parse_args(argv)
    try:
        prepare(args.root, args.backend, args.download)
    except (OSError, ValueError, BadZipFile) as exc:
        parser.exit(1, f"Setup failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
