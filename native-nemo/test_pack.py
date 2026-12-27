"""Check GGML directory geometry separately from CUDA inference."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import io
import json
import math
import os
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import wizza_autotune as tune
import wizza_launcher as launcher
import wizza_nemo as nemo


class Record:
    """A real single-entry GGUF header, no weight payload or CUDA allocations."""
    name = "test.gguf"

    def __init__(self, shape, kind, size):
        self.header = struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, 6) + b"weight"
        self.header += struct.pack("<I" + "Q"*len(shape) + "IQ", len(shape), *shape, kind, 0)
        self.header += bytes(-len(self.header) % 32)
        self.size = len(self.header) + size

    def stat(self):
        return SimpleNamespace(st_size=self.size)

    def open(self, mode):
        return io.BytesIO(self.header)


class Geometry(unittest.TestCase):
    def test_cuda_integrity_and_device(self):
        folder = ROOT / nemo.CUDA_FOLDER
        meta = dict(layout="wizza-nc-v2", targets=[75,86,89,120],
                    commit="414ec44fc9d2cb3577891a0d00d0991860e3f0bf",
                    sha256={name:"known" for name in nemo.CUDA_FILES})
        with patch.object(Path, "read_bytes", return_value=json.dumps(meta).encode()), \
                patch.object(nemo, "sha256", return_value="changed"), patch.object(nemo.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "mismatched"):
                nemo.qualify(ROOT, 89, {})
            run.assert_not_called()
        with patch.object(Path, "read_bytes", return_value=json.dumps(meta).encode()), \
                patch.object(nemo, "sha256", return_value="known"), patch.object(nemo.subprocess, "run") as run:
            run.return_value = SimpleNamespace(stdout="WIZZA_NC_OK sm=75 pairs=900 lookup=512", returncode=0, stderr="")
            with self.assertRaisesRegex(ValueError, "device check failed"):
                nemo.qualify(ROOT, 89, {})
            nemo.qualify(ROOT, 75, {"CUDA_VISIBLE_DEVICES":"2"})
            self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"],"2")
            self.assertEqual(run.call_args.kwargs["cwd"],folder.resolve())

    def test_hypercore_rejects_regular_worker(self):
        with patch.object(Path, "read_bytes", return_value=b'{"native_pack":2,"expert_index":1}'), \
                patch.object(nemo.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "HyperCore"):
                nemo.qualify(ROOT, 89, {}, hypercore=True)
            run.assert_not_called()

    def test_hypercore_cli(self):
        with patch.object(launcher, "_launch_mode", return_value=0) as launch:
            for rest, df in (([], None), (["pack"], "1")):
                launcher._main(["nemo", "hypercore", *rest, "--port", "8123"])
                args = launch.call_args.kwargs
                self.assertEqual(args["extra_args"], ["--port", "8123"])
                self.assertEqual(args["extra_env"]["WIZZA_NEMO_ENGINE"], "native")
                self.assertEqual(args["extra_env"].get("WIZZA_NEMO_DFLASH2"), df)
                if rest:
                    self.assertEqual(args["extra_env"]["WIZZA_NEMO_DRAFT"], "pack")

    def test_block_pairs(self):
        for a, (na, ba) in nemo.BLOCKS.items():
            for b, (nb, bb) in nemo.BLOCKS.items():
                with self.subTest(target=a, draft=b):
                    for kind, shape, block, width in [(a, (768, 4096, 512), na, ba), (b, (3072, 12288), nb, bb)]:
                        expected = math.prod(shape) // block * width
                        f = Record(shape, kind, expected)
                        row = nemo.scan(f, first=False)[1]["weight"]
                        self.assertEqual(row["bytes"], expected)
                        self.assertEqual(row["type"], kind)
                        f.size -= 1
                        with self.assertRaisesRegex(ValueError, "truncated"):
                            nemo.scan(f, first=False)

    @unittest.skipUnless(os.name == "nt" and (ROOT / "bin/nemo-dflash2-sm89/ggml-base.dll").is_file(),
                         "Needs installed CUDA worker")
    def test_block_table_matches_native_abi(self):
        import ctypes
        lib = ctypes.CDLL(str(ROOT / "bin/nemo-dflash2-sm89/ggml-base.dll"))
        for t, geometry in nemo.BLOCKS.items():
            self.assertEqual((lib.ggml_blck_size(t), lib.ggml_type_size(t)), geometry)

    def test_bad_block(self):
        for kind, width in [(22, 255), (999, 256), (9, 256)]:
            with self.assertRaises(ValueError):
                nemo.scan(Record((width, 10), kind, 99999), first=False)

    def test_sizing_fallback(self):
        spec = SimpleNamespace(non_expert_gib=5.073)
        root = Path("here")
        with patch.object(nemo, "target_id", return_value="abc"), patch.object(Path, "is_file", return_value=True):
            def inspect(path, *args):
                return dict(size=468992000 if path == root/nemo.BUILTIN else 606126080,
                            tensors={"selector_predecessor.weight": dict(type=8)}, file_type=2)
            with patch.object(nemo, "verify", side_effect=inspect):
                picked, _, budget, errors = nemo.resolve(root, Path("x/a.gguf"), spec, 9200)
                self.assertEqual(picked, root/nemo.BUILTIN)
                self.assertGreaterEqual(budget, 1024)
                self.assertIn("VRAM", errors[0])
                with self.assertRaisesRegex(ValueError, "VRAM"):
                    nemo.resolve(root, Path("x/a.gguf"), spec, 9000, "pack")

    def test_launcher(self):
        with patch.object(launcher, "_launch_mode", return_value=0) as launch:
            launcher._main(["nemo", "df2", "hybrid", "pack", "--port", "8101"])
            self.assertEqual(launch.call_args.kwargs["extra_args"], ["--port", "8101"])
            self.assertEqual(launch.call_args.kwargs["extra_env"],
                             {"WIZZA_NEMO_DFLASH2": "hybrid", "WIZZA_NEMO_DRAFT": "pack"})


class LocalPack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads((ROOT / "config/wizza-mistral5-nano.json").read_bytes())
        cls.target = ROOT / cls.raw["args"][1]
        cls.pack = ROOT / nemo.BUILTIN
        if not cls.target.is_file() or not cls.pack.is_file():
            raise unittest.SkipTest("Needs installed Nemo target and indexed draft")
        cls.identity = nemo.target_id(cls.target)

    def test_integrity(self):
        idx = nemo.verify(self.pack, self.identity, True)
        self.assertEqual(len(idx["tensors"]), 81)
        self.assertEqual(idx["post_blocks"], [0, 10, 19, 29, 39])
        self.assertEqual(sum(t["type"] == 22 for t in idx["tensors"].values()), 15)
        with patch.object(nemo, "sha256", return_value="00" * 32):
            with self.assertRaisesRegex(ValueError, "checksum"):
                nemo.verify(self.pack, self.identity, True)
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            nemo.verify(self.pack, "unrelated")

    def test_compact_weights(self):
        source = self.target.parent / "dflash2-tensorfold/dflash-NemoChonk-q4_0.gguf"
        compact = ROOT / nemo.COMPACT
        if not compact.is_file() or not source.is_file():
            self.skipTest("Needs compact and template")
        old = nemo.verify(source, self.identity)
        new = nemo.verify(compact, self.identity, True)
        self.assertLess(new["size"], old["size"])
        changed = set()
        with source.open("rb") as a, compact.open("rb") as b:
            for name, t in new["tensors"].items():
                prev = old["tensors"][name]
                if t["type"] != prev["type"]:
                    changed.add(name)
                    self.assertEqual(t["type"], 2 if name.startswith("selector_") else 22)
                else:
                    a.seek(prev["offset"])
                    b.seek(t["offset"])
                    self.assertTrue(a.read(prev["bytes"]) == b.read(t["bytes"]), name)
        expected = {f"blk.{i}.ffn_{op}.weight" for i in range(5) for op in ("gate", "up", "down")}
        self.assertEqual(changed, expected | {"selector_predecessor.weight", "selector_successor.weight"})

    def test_cuda_plans(self):
        # Only the planner is simulated. Device qualification is tested independently.
        spec = tune.inspect_gguf_spec(self.target)
        with patch.object(launcher, "_launch_mode", return_value=0) as launch:
            launcher._main(["nemo", "cuda", "pack", "--target", str(self.target), "--port", "8123"])
            opts = launch.call_args.kwargs["extra_env"]
            self.assertEqual(launch.call_args.kwargs["extra_args"], ["--port", "8123"])
            self.assertEqual(opts["WIZZA_NEMO_ENGINE"], "cuda")
            self.assertEqual(opts["WIZZA_NEMO_DRAFT"], "pack")
        for sm, free in ((75, 5640), (86, 15000), (89, 10600), (120, 32000)):
            hw = tune.HardwareProfile(gpus=[tune.GpuDeviceInfo(0, "test", sm//10, sm%10, free+1024, free)],
                                      ram_total_gib=64, ram_avail_gib=40, physical_cores=8, logical_cores=16)
            with self.subTest(sm=sm), patch.dict(os.environ, opts, WIZZA_AUTOTUNE="1"), patch.object(nemo, "qualify") as qualify:
                cfg, _ = tune.auto_tune_config(self.raw, ROOT, hw=hw, model_spec=spec)
                qualify.assert_called_once()
                self.assertEqual(cfg["exe"], nemo.CUDA_EXE.as_posix())
                self.assertEqual(cfg["env"]["WIZZA_NC_ENGINE"], "1")
                self.assertEqual(cfg["max_context"], 131072)
                self.assertEqual(tune._get_arg(cfg["args"], "-ctk"), "q8_0")
                self.assertIn("draft-dflash2", cfg["args"])
                self.assertEqual("--moe-cache-mib" in cfg["args"], sm in (86,89))
                if sm == 75:
                    self.assertEqual(tune._get_arg(cfg["args"], "-ngl"), "auto")
                os.environ["WIZZA_NEMO_DFLASH2"] = "0"
                cfg, _ = tune.auto_tune_config(self.raw, ROOT, hw=hw, model_spec=spec)
                self.assertEqual(cfg["exe"], nemo.CUDA_EXE.as_posix())
                self.assertEqual(cfg["max_context"], 131072)
                self.assertEqual(tune._get_arg(cfg["args"], "-ctk"), "q8_0")
                self.assertNotIn("-md", cfg["args"])

    @patch.object(tune, "_has_native_nemo", lambda root: True)
    def test_native_plans(self):
        spec = tune.inspect_gguf_spec(self.target)
        for sm, mib in ((75, 6144), (86, 8192), (89, 12288), (120, 32768)):
            hw = tune.HardwareProfile(gpus=[tune.GpuDeviceInfo(0, "test", sm//10, sm%10, mib, mib-500)],
                                      ram_total_gib=64, ram_avail_gib=40, physical_cores=8, logical_cores=16)
            with self.subTest(sm=sm), patch.dict(os.environ, WIZZA_AUTOTUNE="1", WIZZA_NEMO_ENGINE="auto",
                                                 WIZZA_NEMO_AUTOPACK="1", WIZZA_NEMO_DRAFT="pack"):
                for df in ("0", "1"):
                    os.environ["WIZZA_NEMO_DFLASH2"] = df
                    cfg, rep = tune.auto_tune_config(self.raw, ROOT, hw=hw, model_spec=spec)
                    self.assertEqual(cfg["engine_kind"], "nemo_native")
                    self.assertEqual(cfg["nemo_draft"], "pack" if df == "1" else None)
                    self.assertEqual(rep.max_context, 131072)
                    self.assertNotIn("ngram", str(cfg["args"]))
                    self.assertNotIn("wizza-gguf", cfg["exe"])

    @patch.object(tune, "_has_native_nemo", lambda root: False)
    def test_hypercore_plans(self):
        if not (ROOT / nemo.HYPERCORE_EXE).is_file():
            self.skipTest("Install the HyperCore worker to test planner paths")
        spec = tune.inspect_gguf_spec(self.target)
        opts = dict(WIZZA_NEMO_DFLASH2="1", WIZZA_NEMO_DRAFT="pack", WIZZA_AUTOTUNE="1",
                    WIZZA_NEMO_ENGINE="auto", WIZZA_NEMO_AUTOPACK="1")
        for sm, free in ((75, 5640), (86, 15000), (89, 10600), (120, 32000)):
            hw = tune.HardwareProfile(gpus=[tune.GpuDeviceInfo(0, "test", sm//10, sm%10, free+1024, free)],
                                      ram_total_gib=64, ram_avail_gib=40, physical_cores=8, logical_cores=16)
            with self.subTest(sm=sm), patch.dict(os.environ, opts), patch.object(nemo, "qualify", return_value=2):
                cfg, _ = tune.auto_tune_config(self.raw, ROOT, hw=hw, model_spec=spec)
                self.assertEqual(cfg["exe"], nemo.HYPERCORE_EXE.as_posix())
                self.assertEqual(cfg["env"]["WIZZA_NC_HYPERCORE"], "1")
                self.assertIn("WIZZA_NC_PACK", cfg["env"])
                self.assertEqual(cfg["max_context"], 131072)
                self.assertIn("draft-dflash2", cfg["args"])
                os.environ["WIZZA_NEMO_DFLASH2"] = "0"
                cfg, _ = tune.auto_tune_config(self.raw, ROOT, hw=hw, model_spec=spec)
                self.assertEqual(cfg["exe"], nemo.HYPERCORE_EXE.as_posix())
                self.assertNotIn("-md", cfg["args"])
        with patch.dict(os.environ, opts), patch.object(nemo, "qualify", side_effect=[ValueError("SM"),2]):
            cfg, _ = tune.auto_tune_config(self.raw, ROOT, hw=hw, model_spec=spec)
            self.assertEqual(cfg["exe"], nemo.CUDA_EXE.as_posix())
            self.assertNotIn("WIZZA_NC_HYPERCORE", cfg["env"])
        with patch.dict(os.environ, opts), patch.object(nemo, "qualify", side_effect=ValueError("SM")):
            os.environ["WIZZA_NEMO_ENGINE"] = "hypercore"
            with self.assertRaisesRegex(ValueError, "SM"):
                tune.auto_tune_config(self.raw, ROOT, hw=hw, model_spec=spec)

    def test_dgx_and_spark_plans(self):
        spec = tune.inspect_gguf_spec(self.target)
        opts = {"WIZZA_NEMO_ENGINE": "cuda", "WIZZA_NEMO_DFLASH2": "1", "WIZZA_NEMO_DRAFT": "pack"}
        cases = (
            (80, "NVIDIA A100-SXM4-80GB", 81920, 79000),
            (90, "NVIDIA H100 80GB HBM3", 81920, 79000),
            (100, "NVIDIA B200", 184320, 180000),
            (121, "NVIDIA GB10", 131072, -1),
        )
        for sm, name, total, free in cases:
            gpu = tune.GpuDeviceInfo(0, name, sm // 10, sm % 10, total, free)
            hw = tune.HardwareProfile(gpus=[gpu], ram_total_gib=128, ram_avail_gib=110, physical_cores=20, logical_cores=20)
            with self.subTest(sm=sm, name=name), patch.dict(os.environ, opts, WIZZA_AUTOTUNE="1"), patch.object(nemo, "qualify") as qualify:
                cfg, _ = tune.auto_tune_config(self.raw, ROOT, hw=hw, model_spec=spec)
                qualify.assert_called_once()
                self.assertEqual(cfg["exe"], nemo.CUDA_EXE.as_posix())
                self.assertEqual(cfg["env"]["WIZZA_NC_ENGINE"], "1")
                self.assertEqual(cfg["env"]["WIZZA_NC_GATE"], "0")
                self.assertNotIn("--moe-cache-mib", cfg["args"])
                self.assertEqual(tune._get_arg(cfg["args"], "-ub"), "512")
                self.assertEqual(cfg["max_context"], 131072)

    @patch.object(tune, "_has_native_nemo", lambda root: True)
    def test_native_custom_draft(self):
        with patch.object(launcher, "_launch_mode", return_value=0) as launch:
            launcher._main(["nemo", "native", "dflash2", "--target", str(self.target), "--draft", str(self.pack)])
            hw = tune.HardwareProfile(gpus=[tune.GpuDeviceInfo(0, "test", 8, 9, 12282, 10240)],
                                      ram_total_gib=64, ram_avail_gib=40, physical_cores=12, logical_cores=24)
            with patch.dict(os.environ, launch.call_args.kwargs["extra_env"], WIZZA_AUTOTUNE="1"):
                cfg, _ = tune.auto_tune_config(self.raw, ROOT, hw=hw)
            self.assertEqual(cfg["nemo_target"], str(self.target))
            self.assertEqual(cfg["nemo_draft"], str(self.pack))
            self.assertEqual(cfg["engine_kind"], "nemo_native")
            self.assertEqual(cfg["max_context"], 131072)

    @patch.object(tune, "_has_native_nemo", lambda root: False)
    def test_cli_to_tune(self):
        with patch.object(launcher, "_launch_mode", return_value=0) as launch:
            launcher._main(["nemo", "dflash2", "--target", str(self.target), "--draft", str(self.pack)])
            hw = tune.HardwareProfile(gpus=[tune.GpuDeviceInfo(0, "test", 8, 9, 12282, 10240)],
                                      ram_total_gib=64, ram_avail_gib=40, physical_cores=12, logical_cores=24)
            with patch.dict(os.environ, launch.call_args.kwargs["extra_env"], WIZZA_AUTOTUNE="1"):
                cfg, _ = tune.auto_tune_config(self.raw, ROOT, hw=hw)
            self.assertEqual(tune._get_arg(cfg["args"], "-m"), str(self.target))
            self.assertEqual(tune._get_arg(cfg["args"], "-md"), str(self.pack))
            self.assertIn("Mixed IQ2_S", cfg["drafter_label"])
            self.assertEqual(tune._get_arg(cfg["args"], "--moe-cache-mib"), "2112")
            self.assertEqual(cfg["max_context"], 131072)


if __name__ == "__main__":
    unittest.main()
