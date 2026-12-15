"""Fetch fixed PIE-Bench inputs and only the required FLUX.1 Kontext output ZIP members."""

import concurrent.futures
import io
import json
import struct
import time
import zipfile
import zlib
from pathlib import Path

import httpx

from app.config import ROOT_DIR

DATA = ROOT_DIR / ".data/pie-recovery"
HANDOFF = "https://huggingface.co/datasets/yanlinli/image-editing-evaluation-handoff/resolve/be1c3bbc91ad5684ac58579828f9c4d3b1c971e9/"
CLIP = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/"
MAPPING = "evaluation/PIE-Bench_DirectInversion/data/PIE-Bench_v1/mapping_file.json"


def fetch(url, start=None, end=None):
    headers = {} if start is None else {"Range": f"bytes={start}-{end}"}
    if headers:
        url += f"?part={start}-{end}"
    for attempt in range(5):
        try:
            r = httpx.get(
                url, headers=headers, follow_redirects=True, timeout=90, trust_env=attempt % 2 == 0
            )
            r.raise_for_status()
            if headers and (
                r.status_code != 206
                or len(r.content) != end - start + 1
                or not r.headers.get("content-range", "").startswith(f"bytes {start}-{end}/")
            ):
                raise ValueError("Wrong remote ZIP range")
            return r.content
        except (httpx.HTTPError, ValueError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def download(url, name):
    path = DATA / name
    if not path.exists():
        tmp = path.with_suffix(".part")
        size = {
            "inputs.zip": 70968291,
            "vision_model.onnx": 351685709,
            "text_model.onnx": 254058553,
        }.get(name)
        if size:
            parts = DATA / "ranges" / name
            parts.mkdir(parents=True, exist_ok=True)
            block = 4 * 1024 * 1024

            def part(start):
                end = min(size, start + block) - 1
                p = parts / str(start)
                if not p.exists() or p.stat().st_size != end - start + 1:
                    p.write_bytes(fetch(url, start, end))
                return p

            with concurrent.futures.ThreadPoolExecutor(5) as pool, tmp.open("wb") as out:
                for p in pool.map(part, range(0, size, block)):
                    out.write(p.read_bytes())
        else:
            tmp.write_bytes(fetch(url))
        tmp.replace(path)


def candidates(ids):
    if all((DATA / "edited" / (i + ".png")).exists() for i in ids):
        return
    url = HANDOFF + "archives/image_editing_baselines_results.zip"
    size = 2411992847
    tail = fetch(url, size - 2000000, size - 1)
    # ZipFile compensates for the omitted prefix when locating the central directory.
    with zipfile.ZipFile(io.BytesIO(tail)) as archive:
        infos = [
            i
            for i in archive.infolist()
            if "kontext" in i.filename.lower()
            and "pie" in i.filename.lower()
            and Path(i.filename).stem in ids
        ]
    if len(infos) != len(ids):
        raise ValueError(f"Matched {len(infos)} output members for {len(ids)} cases")
    groups = []
    for i in sorted(infos, key=lambda x: x.header_offset):
        if (DATA / "edited" / (Path(i.filename).stem + ".png")).exists():
            continue
        offset = i.header_offset + size - len(tail)
        if not groups or offset - groups[-1][0][0] > 6_000_000:
            groups.append([])
        groups[-1].append((offset, i))

    def extract(group):
        base = group[0][0]
        last, info = group[-1]
        blob = fetch(url, base, min(size - 1, last + info.compress_size + 4096))
        for offset, info in group:
            pos = offset - base
            assert blob[pos : pos + 4] == b"PK\x03\x04"
            n, e = struct.unpack_from("<HH", blob, pos + 26)
            start = pos + 30 + n + e
            data = blob[start : start + info.compress_size]
            if info.compress_type == zipfile.ZIP_DEFLATED:
                data = zlib.decompress(data, -15)
            assert len(data) == info.file_size and zlib.crc32(data) == info.CRC
            (DATA / "edited" / (Path(info.filename).stem + ".png")).write_bytes(data)

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(extract, groups))


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "edited").mkdir(exist_ok=True)
    jobs = [
        (HANDOFF + MAPPING, "mapping.json"),
        (HANDOFF + "archives/image_editing_piebench_inputs.zip", "inputs.zip"),
    ]
    jobs += [
        (CLIP + s, Path(s).name)
        for s in ("onnx/vision_model.onnx", "onnx/text_model.onnx", "tokenizer.json")
    ]
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        futures = [pool.submit(download, *job) for job in jobs]
        futures[0].result()
        rows = json.loads((DATA / "mapping.json").read_text(encoding="utf8"))
        candidates({k for k, r in rows.items() if int(r["editing_type_id"]) in (1, 3)})
        for f in futures:
            f.result()


if __name__ == "__main__":
    main()
