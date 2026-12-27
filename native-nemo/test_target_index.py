"""NemoChonk file map tests. No GPU or downloaded model required."""
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import wizza_nemo as n


def fixture(layer, down, kind, offset):
    width, height = (4096, 768) if down else (768, 4096)
    block, size = n.BLOCKS[kind]
    t = dict(type=kind, shape=[width, height, 512, 1],
             bytes=(width // block) * size * height * 512, offset=offset)
    return f"blk.{layer}.ffn_{'down' if down else 'up'}_exps.weight", t


class IndexTests(unittest.TestCase):
    def test_all_ordered_pairs(self):
        for up, down in ((a, b) for a in n.BLOCKS for b in n.BLOCKS):
            for role, kind in enumerate((up, down)):
                _, t = fixture(38, role, kind, (1 << 36) + 32)
                raw = n._expert_row(38, role, 2, t)
                layer, proj, shard, dtype, offset, stride = struct.unpack("<IIIIQQ", raw)
                self.assertEqual((layer, proj, shard, dtype), (38, role, 2, kind))
                self.assertEqual(offset + 512 * stride, t["offset"] + t["bytes"])
                t["bytes"] -= 1
                with self.assertRaises(ValueError):
                    n._expert_row(38, role, 2, t)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.files = [self.root / f"model-{i:05d}-of-00002.gguf" for i in (1, 2)]
        for p in self.files:
            p.write_bytes(b"header")
        self.layers = list(range(3, 31))
        self.tensors = [dict(fixture(i, role, (16 if role == 0 else 10),
                                     (1 << 33) + i * (1 << 30)) for i in self.layers)
                        for role in (0, 1)]
        self.tensors[0].update({f"blk.{i}.attn_norm.weight": {} for i in range(40)})
        self.tensors[0].update({name: {"shape": [3072, 262144]}
                                for name in ("token_embd.weight", "output.weight")})
        self.scan = patch.object(n, "scan", side_effect=self.read)
        self.scan.start()
        self.addCleanup(self.scan.stop)

    def read(self, p, first):
        i = self.files.index(p)
        self.assertEqual(first, i == 0)
        meta = {"general.architecture": "nemochonk", "nemochonk.block_count": 40,
                "nemochonk.embedding_length": 3072, "nemochonk.context_length": 131072,
                "nemochonk.expert_count": 512, "nemochonk.expert_used_count": 10,
                "split.count": 2, "split.no": i, "tokenizer_sha256": "tok"}
        return meta, self.tensors[i], p.read_bytes(), {}

    def pack(self, mode=None):
        return n.ensure_target_index(self.files[0], self.root / "cache", mode)

    def test_cross_shard_and_stale(self):
        path, token, status = self.pack()
        self.assertEqual((token, status, path.stat().st_size), ("tok", "built", 1832))
        data = path.read_bytes()
        self.assertEqual(data[:8], b"WZNCIDX1")
        for i, row in enumerate(struct.iter_unpack("<IIIIQQ", data[40:])):
            self.assertEqual(row[:4], (3+i//2, i%2, i%2, (16, 10)[i%2]))
        self.assertEqual(self.pack()[2], "reused")
        self.files[1].write_bytes(b"change")
        with self.assertRaises(ValueError):
            self.pack("verify")
        self.assertEqual(path.read_bytes(), data)
        self.assertEqual(self.pack()[2], "built")
        path.write_bytes(b"broken")
        self.assertEqual(self.pack()[2], "built")
        self.assertEqual(len(list(path.parent.iterdir())), 1)
        self.assertEqual(self.files[0].read_bytes(), b"header")

    def test_invalid_shards(self):
        with self.assertRaises(ValueError):
            n.ensure_target_index(self.files[1], self.root)
        self.tensors[1].pop("blk.11.ffn_down_exps.weight")
        with self.assertRaises(ValueError):
            self.pack()
        self.assertFalse((self.root / "cache").exists())

    def test_auto_route_and_opt_out(self):
        import os
        import wizza_autotune as t
        from unittest.mock import patch
        p = self.files[0]
        exe = self.root / n.CUDA_EXE
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.touch()
        (exe.parent / ('llama.dll' if os.name == 'nt' else 'libllama.so')).touch()
        raw = dict(family="nemochonk", exe="bin/wizza-gguf.exe", engine_kind="llamacpp",
                   args=["-m", str(p), "-c", "131072", "--spec-type", "ngram-mod"])
        hw = t.HardwareProfile(gpus=[t.GpuDeviceInfo(0, "test", 8, 9, 12288, 10800)],
                               ram_total_gib=64, ram_avail_gib=40, physical_cores=8, logical_cores=16)
        spec = t.GgufModelSpec(path=p, arch="nemochonk", block_count=40, expert_count=512,
                               embedding_length=3072, total_gib=27, non_expert_gib=5, context_length=131072)
        def plan():
            return t.auto_tune_config(raw, self.root, hw=hw, model_spec=spec)[0]
        with patch.dict(os.environ, {"WIZZA_AUTOTUNE": "1"}, clear=True), patch.object(n, "qualify", return_value=True) as probe:
            cfg = plan()
            self.assertTrue(Path(cfg["env"]["WIZZA_NC_INDEX"]).is_file())
            self.assertEqual(cfg["exe"], n.CUDA_EXE.as_posix())
            self.assertEqual(t._get_arg(cfg["args"], "-c"), "131072")
            self.assertEqual(t._get_arg(cfg["args"], "--spec-type"), "ngram-mod")
            self.setup_pack()
            probe.return_value=2
            cfg = plan()
            self.assertEqual(cfg["env"]["WIZZA_NC_PREFETCH"], "0")
            self.assertTrue((Path(cfg["env"]["WIZZA_NC_PACK"])/"dense.bin").is_file())
            with patch.object(n, "ensure_pack", side_effect=OSError("read only")):
                cfg = plan()
                self.assertNotIn("WIZZA_NC_PACK",cfg["env"])
                self.assertTrue(Path(cfg["env"]["WIZZA_NC_INDEX"]).is_file())
            with patch.object(n, "resolve", return_value=(p, "synthetic", 2048, [])), patch.dict(os.environ, {"WIZZA_NEMO_DFLASH2":"1"}):
                for sm in (75, 86, 89, 120):
                    hw.gpus[0].cc_major, hw.gpus[0].cc_minor = divmod(sm,10)
                    cfg = plan()
                    self.assertEqual(cfg["env"]["WIZZA_NC_DEDICATED"], "1")
                    self.assertEqual(cfg["env"]["WIZZA_NC_PREFETCH"], "1")
                    self.assertEqual(cfg["env"]["WIZZA_NC_COPY_BLOCKS"], "12")
                    self.assertEqual(t._get_arg(cfg["args"], "-c"), "131072")
                    self.assertEqual(t._get_arg(cfg["args"], "--spec-draft-n-max"), "4")
                hw.gpus[0].pcie_width = 8
                self.assertNotIn("WIZZA_NC_COPY_BLOCKS",plan()["env"])
                with patch.dict(os.environ, {"WIZZA_NC_DEDICATED":"0", "WIZZA_NC_PREFETCH":"0"}):
                    cfg = plan()
                    self.assertEqual(cfg["env"]["WIZZA_NC_DEDICATED"],"0")
                    self.assertEqual(cfg["env"]["WIZZA_NC_PREFETCH"],"0")
            probe.reset_mock()
            os.environ["WIZZA_NEMO_AUTOPACK"] = "0"
            self.assertNotIn("WIZZA_NC_INDEX", plan()["env"])
            self.assertEqual(probe.call_count, 0)
            os.environ["WIZZA_NEMO_AUTOPACK"] = "1"
            probe.side_effect = ValueError("incompatible worker")
            self.assertEqual(plan()["exe"], raw["exe"])
            raw["nemo_autopack"] = False
            self.assertEqual(plan()["exe"], raw["exe"])
            self.assertEqual(probe.call_count, 1)

    def setup_pack(self):
        for layer in range(40):
            self.tensors[0][f"blk.{layer}.attn_norm.weight"] = dict(offset=1, bytes=4, type=0, shape=[1])
        for k in ("token_embd.weight", "output.weight"):
            self.tensors[0][k].update(offset=1<<34, type=8, bytes=1024)
        self.tensors[1]["hc_head_read.weight"] = dict(offset=0, bytes=4, type=0, shape=[1])
        self.folder = self.root / "pack"

    def test_pack_layout_integrity_and_repair(self):
        import json
        self.setup_pack()
        def pack(mode=None):
            return n.ensure_pack(self.files[0], self.folder, mode)
        idx, _, status = pack()
        self.assertEqual(status, "built")
        self.assertEqual(idx.read_bytes(), self.pack()[0].read_bytes())
        meta = json.loads((self.folder/"wizza_pack_meta.json").read_bytes())
        self.assertEqual((meta["dense_tensors"],meta["projection_views"],meta["n_converted"]), (41,2,0))
        pool = self.folder/"dense.bin"
        self.assertEqual(pool.read_bytes(), (b"eade"+bytes(60))*40 + b"head")
        self.assertEqual(pack("verify")[2], "reused")
        for name in ("index.txt","experts.ncidx","dense.bin","native_experts.txt","wizza_pack_meta.json"):
            p = self.folder/name
            old = p.read_bytes()
            if name == "wizza_pack_meta.json":
                p.write_bytes(old.replace(b'"n_converted": 0', b'"n_converted": 1'))
            else:
                p.write_bytes(bytes([old[0]^1])+old[1:])
            with self.assertRaises(ValueError):
                pack("verify")
            self.assertEqual(pack()[2], "built")
            self.assertEqual(p.read_bytes(), old)
        self.assertEqual(pack("force")[2],"built")
        self.files[1].write_bytes(b"changed")
        self.assertEqual(pack()[2], "built")
        self.assertEqual(pool.read_bytes()[-4:], b"chan")

    def test_pack_unrelated_folder(self):
        self.setup_pack()
        self.folder.mkdir()
        other = self.folder / "dense.bin"
        other.write_bytes(b"mine")
        with self.assertRaises(OSError):
            n.ensure_pack(self.files[0], self.folder)
        self.assertEqual(other.read_bytes(), b"mine")

    def test_pack_pairs(self):
        self.setup_pack()
        # Cross-shard mixed up/down, 64-bit offsets and independent quant strides.
        for i,kind in enumerate(n.BLOCKS):
            for j,other in enumerate(n.BLOCKS):
                for role,typ in enumerate((kind,other)):
                    name,t=fixture(3,role,typ, (1<<36) + 32)
                    self.tensors[role][name]=t
                self.tensors[0]["output.weight"]["type"]=other
                self.tensors[0]["token_embd.weight"]["type"]=kind
                records = {}
                import hashlib
                n.target_id(self.files[0],directory=(hashlib.sha256(),records))
                self.assertEqual([n._INDEX_ROW.unpack(records[3,r])[3] for r in (0,1)], [kind,other])
        index,_,_=n.ensure_pack(self.files[0], self.folder)
        self.assertEqual(index.stat().st_size,1832)
        self.assertIn("17179869184", (self.folder/"index.txt").read_text())



    def test_real_split_metadata(self):
        self.scan.stop()
        p = self.files[1]
        def pair(k, v):
            return struct.pack("<Q", len(k)) + k + struct.pack("<IH", 2, v)
        header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 2)
        header += pair(b"split.no", 1) + pair(b"split.count", 2)
        header += struct.pack("<Q1sIQIQ", 1, b"x", 1, 32, 2, 0)
        p.write_bytes(header + bytes(-len(header) % 32 + 18))
        kv, tensors, _, _ = n.scan(p, first=False)
        self.assertEqual((kv["split.no"], kv["split.count"], tensors["x"]["bytes"]), (1, 2, 18))


if __name__ == "__main__":
    unittest.main()
