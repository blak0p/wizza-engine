import hashlib
import json
import struct

REVISION = "58774b4a72a121a0ed1dfdb33de1504649b11a3f"
SOURCE_SHA256 = "7c0a4ac72bc969c3dcef2f78ad68e23997580f71423c361c5f7cb50af8c071e1"


def checkpoint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
        if digest.hexdigest() != SOURCE_SHA256:
            raise ValueError(f"Unexpected tensor file. Use TensorFold revision {REVISION}")
        stream.seek(0)
        size = struct.unpack("<Q", stream.read(8))[0]
        tensors = json.loads(stream.read(size))
    tensors.pop("__metadata__", None)
    if len(tensors) != 81 or any(t["dtype"] != "BF16" for t in tensors.values()):
        raise ValueError("Expected 81 BF16 tensors")
    return 8 + size, tensors
