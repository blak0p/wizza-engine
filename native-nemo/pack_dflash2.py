"""Build an mmap-ready mixed TensorFold GGUF or index an existing draft in place."""
import argparse
import ctypes as c
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import wizza_nemo as nemo


def write_index(path, identity):
    index = nemo.draft_map(path, identity)[0]
    index["sha256"] = nemo.sha256(path)
    with nemo.index_path(path).open("x", encoding="utf-8") as f:
        json.dump(index, f, indent=2, sort_keys=True)
    return index


def build(source, identity, out, selector=False):
    import numpy as np
    from nemo_checkpoint import checkpoint
    index, header, directory = nemo.draft_map(source, identity)
    base, tensors = checkpoint(source.parent / "model.safetensors")
    dll = ROOT / nemo.CUDA_FOLDER / "ggml-base.dll"
    if not dll.is_file():
        dll = ROOT / "bin/nemo-dflash2-sm89/ggml-base.dll"
    lib = c.CDLL(str(dll))
    pack = lib.ggml_quantize_chunk
    pack.argtypes = [c.c_int, c.c_void_p, c.c_void_p, c.c_int64, c.c_int64, c.c_int64, c.c_void_p]
    pack.restype = c.c_size_t
    lib.ggml_quantize_init(22)
    if selector:
        lib.ggml_quantize_init(2)
    header = bytearray(header)
    vt, pos, _ = directory["metadata"]["general.file_type"]
    if vt != 4 or index["file_type"] != 2:
        raise ValueError("Mixed conversion needs a Q4_0 TensorFold template")
    struct.pack_into("<I", header, pos, 28)  # mostly IQ2_S
    align = directory["alignment"]

    def quantize(batch):
        data, kind = batch
        x = (data.astype(np.uint32) << 16).view(np.float32)
        block, size = nemo.BLOCKS[kind]
        buf = np.empty(x.size // block * size, dtype=np.uint8)
        if pack(kind, x.ctypes.data, buf.ctypes.data, 0, *x.shape, None) != buf.size:
            raise ValueError("GGML quantization failed")
        return buf

    with source.open("rb") as src, out.open("xb") as dest, ThreadPoolExecutor(max_workers=6) as pool:
        dest.write(header)
        for name, ref in index["tensors"].items():
            dest.write(bytes(-dest.tell() % align))
            _, offset, _ = directory["records"][name]
            m = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)\.weight", name)
            key = None
            if m:
                key = f"layers.{m[1]}.mlp.{m[2]}_proj.weight"
                kind = 22
            elif selector and name in ("selector_predecessor.weight", "selector_successor.weight"):
                key = "candidate_selector." + name[9:-7] + "_codebook"
                kind = 2
            else:
                kind = ref["type"]
            struct.pack_into("<IQ", header, offset-4, kind, dest.tell()-len(header))
            if key:
                desc = tensors[key]
                a, b = desc["data_offsets"]
                if desc["shape"] != ref["shape"][::-1] or b-a != 2 * np.prod(desc["shape"]):
                    raise ValueError(f"Invalid TensorFold matrix {key}")
                raw = np.memmap(source.parent / "model.safetensors", dtype="<u2", mode="r",
                                offset=base+a, shape=tuple(desc["shape"]))
                rows = max(1, 524288 // raw.shape[1])
                for block in pool.map(quantize, ((raw[i:i+rows], kind) for i in range(0, len(raw), rows))):
                    dest.write(block)
            else:
                src.seek(ref["offset"])
                dest.write(src.read(ref["bytes"]))
        dest.seek(0)
        dest.write(header)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    p.add_argument("draft", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--index-only", action="store_true", help="Keep any compatible GGUF weights byte-for-byte")
    group.add_argument("--mixed", action="store_true", help="IQ2_S FFN from original BF16 with a Q4_0 template")
    p.add_argument("--q4-selector", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    identity = nemo.target_id(args.target)
    if args.index_only:
        if args.output or args.q4_selector:
            p.error("--index-only takes no conversion options")
        out = args.draft
        if not nemo.index_path(out).exists():
            write_index(out, identity)
    else:
        out = args.output or ROOT / (nemo.COMPACT if args.q4_selector else nemo.BUILTIN)
        if out.exists() or nemo.index_path(out).exists():
            p.error("Choose a fresh output path")
        out.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            stage = Path(tmp) / out.name
            build(args.draft, identity, stage, args.q4_selector)
            write_index(stage, identity)
            os.link(nemo.index_path(stage), nemo.index_path(out))
            try:
                os.link(stage, out)
            except OSError:
                nemo.index_path(out).unlink()
                raise
    result = nemo.verify(out, identity, indexed=True)
    print(out, result["size"], result["sha256"])


if __name__ == "__main__":
    main()
