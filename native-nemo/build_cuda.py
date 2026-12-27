"""Build an isolated cross-platform NemoChonk CUDA runtime (Windows + Linux, all RTX + DGX SMs).

Windows: run from an x64 VS 2022 developer shell with CUDA 12.x + Ninja + CMake.
Linux (x86_64 or ARM64 Grace / DGX Spark): run with gcc/g++, nvcc, Ninja, and CMake.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess as sp
import sys

from prepare_cuda import prepare

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MUSE = ROOT / "native-muse"
sys.path[:0] = [str(MUSE), str(ROOT / "server")]
from build_dense import COMMIT, SHA, PATCHES, sha
from wizza_nemo import BLOCKS

# Default fat-binary architecture coverage:
#   x86_64: RTX 20 (75), DGX A100 (80), RTX 30 (86), RTX 40 (89),
#           DGX H100/H200 (90), DGX B100/B200 (100), RTX 50 (120), DGX Spark GB10 (121)
#   ARM64:  Orin (87), GH200 (90), GB200 (100), RTX 50/Blackwell (120), DGX Spark GB10 (121)
X86_ALL_SM = (75, 80, 86, 89, 90, 100, 120, 121)
ARM64_ALL_SM = (87, 90, 100, 120, 121)


def detect_supported_sms():
    out = sp.check_output(["nvcc", "--list-gpu-code"], text=True)
    return {int(m) for m in re.findall(r"\bsm_(\d+)\b", out)}


def detect_native_sm():
    cap = sp.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader", "-i", "0"],
        text=True,
    ).strip().splitlines()[0].strip()
    return int(cap.replace(".", ""))


def resolve_arches(spec: str, supported: set[int]) -> list[int]:
    mach = platform.machine().lower()
    is_arm = any(k in mach for k in ("arm", "aarch64"))
    if spec == "all":
        wanted = ARM64_ALL_SM if is_arm else X86_ALL_SM
        chosen = [sm for sm in wanted if sm in supported]
        if not chosen:
            raise RuntimeError(f"Installed nvcc supports none of {wanted}: {sorted(supported)}")
        return chosen
    if spec == "rtx":
        wanted = (75, 86, 89, 120)
        chosen = [sm for sm in wanted if sm in supported]
        if len(chosen) != len(wanted):
            raise RuntimeError(f"Installed nvcc missing RTX targets: {sorted(supported)}")
        return chosen
    if spec == "native":
        sm = detect_native_sm()
        if sm not in supported:
            raise RuntimeError(f"Local GPU SM{sm} not supported by installed nvcc ({sorted(supported)})")
        return [sm]
    chosen = [int(x.strip()) for x in spec.split(",") if x.strip()]
    missing = [sm for sm in chosen if sm not in supported]
    if missing:
        raise RuntimeError(f"Installed nvcc cannot compile SMs {missing}; available: {sorted(supported)}")
    return sorted(set(chosen))


def cpu_cmake_flags(cpu_isa: str) -> tuple[list[str], str]:
    mach = platform.machine().lower()
    is_arm = any(k in mach for k in ("arm", "aarch64"))
    if is_arm:
        return ["-DGGML_NATIVE=ON"], "arm64-native"
    if cpu_isa == "native":
        return ["-DGGML_NATIVE=ON"], "native"
    if cpu_isa == "baseline":
        return [
            "-DGGML_NATIVE=OFF", "-DGGML_AVX512=OFF", "-DGGML_AVX2=OFF", "-DGGML_AVX=OFF",
            "-DGGML_F16C=OFF", "-DGGML_FMA=OFF", "-DGGML_BMI2=OFF", "-DGGML_SSE42=OFF",
        ], "sse2"
    # Default ("auto" / "avx2"): AVX2+FMA+F16C+BMI2 works on every x86_64 host paired with RTX/DGX.
    return [
        "-DGGML_NATIVE=OFF", "-DGGML_AVX512=OFF", "-DGGML_AVX2=ON", "-DGGML_AVX=ON",
        "-DGGML_F16C=ON", "-DGGML_FMA=ON", "-DGGML_BMI2=ON", "-DGGML_SSE42=ON",
    ], "avx2"


def check_binary(src: Path, stage: Path, dest: Path, arches: list[int]):
    gpu = src / "ggml/src/ggml-cuda"
    text = (gpu / "internal-ops.cu").read_text(encoding="utf-8")
    reference = text[text.index("struct cache_state {"):text.index("// op: params layer")]
    reference += text[text.index("static __device__ void cache_move"):text.index("// ggml_internal_cache_assign: give")]
    reference += text[text.index("static __global__ void cache_fill("):text.index("// ggml_internal_cache_fill: copy")]
    pages = (HERE / "wizza-nc.cuh").read_text(encoding="utf-8").split("static bool wizza_nc_copy")[0]
    widths = [6144 // block * size for block, size in BLOCKS.values()]
    (stage / "nc-reference.cuh").write_text(
        reference + "\n" + pages + "\nconstexpr int nc_bytes[]={" + ",".join(map(str, widths)) + "};\n",
        encoding="utf-8",
    )
    out_exe = dest / ("wizza-nc-check.exe" if os.name == "nt" else "wizza-nc-check")
    gencodes = [f"--generate-code=arch=compute_{arch},code=sm_{arch}" for arch in arches]
    gencodes.append(f"--generate-code=arch=compute_{max(arches)},code=compute_{max(arches)}")
    sp.run(
        ["nvcc", "-std=c++17", "-O2", "-I", str(stage), "-I", str(HERE), *gencodes,
         str(HERE / "check_cuda.cu"), "-o", str(out_exe)],
        cwd=stage, check=True,
    )
    if os.name == "nt":
        for junk in (dest / "wizza-nc-check.lib", dest / "wizza-nc-check.exp"):
            if junk.exists():
                junk.unlink()


def build_pairs(src: Path, build: Path, dest: Path):
    if os.name == "nt":
        libs = build / "ggml/src"
        sp.run(
            ["cl", "/nologo", "/O2", "/EHsc", "/std:c++17", "/MD",
             "/I" + str(src / "ggml/include"), str(HERE / "check_pairs.cpp"),
             str(libs / "ggml-base.lib"), str(libs / "ggml-cuda/ggml-cuda.lib"),
             "/Fe:" + str(dest / "wizza-nc-pairs.exe")],
            cwd=build.parent, check=True,
        )
    else:
        cxx = os.environ.get("CXX", "c++")
        sp.run(
            [cxx, "-O2", "-std=c++17", "-I", str(src / "ggml/include"),
             str(HERE / "check_pairs.cpp"),
             "-L", str(dest), "-Wl,-rpath,$ORIGIN",
             "-lggml-base", "-lggml-cuda", "-lm", "-lpthread",
             "-o", str(dest / "wizza-nc-pairs")],
            cwd=build.parent, check=True,
        )


def copy_runtime_files(build_bin: Path, dest: Path):
    if os.name == "nt":
        for p in build_bin.iterdir():
            if p.suffix.lower() == ".dll" or p.name == "llama-server.exe":
                shutil.copyfile(p, dest / ("wizza-gguf.exe" if p.suffix.lower() == ".exe" else p.name))
    else:
        for p in build_bin.iterdir():
            if p.name == "llama-server":
                shutil.copy2(p, dest / "wizza-gguf")
                os.chmod(dest / "wizza-gguf", 0o755)
            elif ".so" in p.name:
                target = dest / p.name
                if p.is_symlink():
                    os.symlink(os.readlink(p), target)
                else:
                    shutil.copy2(p, target)


def record(dest: Path, arches: list[int], cpu_isa: str):
    if os.name == "nt":
        files = [p for p in dest.iterdir() if p.is_file() and p.suffix.lower() in (".dll", ".exe")]
    else:
        files = [p for p in dest.iterdir() if p.is_file() and not p.is_symlink()
                 and (p.name in ("wizza-gguf", "wizza-nc-check", "wizza-nc-pairs") or ".so" in p.name)]
    info = dict(
        layout="wizza-nc-v2",
        expert_index=1, native_pack=2,
        commit=COMMIT,
        targets=arches,
        ptx=max(arches),
        system=sys.platform,
        machine=platform.machine().lower(),
        cpu_isa=cpu_isa,
        sha256={p.name: sha(p) for p in sorted(files)},
    )
    if dest.name == "nemo-hypercore-v2":
        info["hypercore"] = 2
    (dest / "manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def stage_source(work: Path, archive: Path, hypercore=False) -> Path:
    src = work / "src"
    if not archive.is_file():
        raise FileNotFoundError(f"Pinned source archive not found: {archive}")
    if sha(archive) != SHA:
        raise ValueError("Pinned llama.cpp source does not match expected SHA-256")
    src.mkdir(parents=True)
    sp.run(["tar", "-xzf", str(archive.resolve()), "-C", str(src), "--strip-components", "1"], check=True)
    for patch in [*PATCHES, "universal-dense.patch", "rtx-types.patch"]:
        sp.run(["git", "apply", "--no-index", "--ignore-space-change", str(MUSE / patch)], cwd=src, check=True)
    # Keep the reference MMVQ reduction and fused gate path for HyperCore.
    mmvq = src / "ggml/src/ggml-cuda/mmvq.cu"
    original = mmvq.read_bytes() if hypercore else None
    prepare(src)
    if hypercore:
        sys.path.insert(0, str(ROOT / "native-v2"))
        from nemo_hypercore import integrate
        mmvq.write_bytes(original)
        integrate(src)
    return src


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path, help="New scratch directory for staging and build output")
    ap.add_argument("--archive", type=Path, required=True, help="Pinned llama.cpp tarball")
    ap.add_argument("--jobs", type=int, default=max(4, (os.cpu_count() or 8) // 2))
    ap.add_argument("--arches", default="all",
                    help="'all' (all RTX+DGX SMs supported by nvcc), 'rtx', 'native', or comma-separated SMs")
    ap.add_argument("--cpu-isa", choices=("auto", "avx2", "native", "baseline"), default="auto")
    ap.add_argument("--resume", action="store_true", help="Resume an existing staged/configured work dir")
    ap.add_argument("--hypercore", action="store_true",
                    help="Build the Native v2 Nemo latent MoE and HC3 backend with the GGML worker")
    args = ap.parse_args()

    supported = detect_supported_sms()
    arches = resolve_arches(args.arches, supported)
    arch_str = ";".join([f"{sm}-real" for sm in arches] + [f"{max(arches)}-virtual"])
    cpu_flags, cpu_label = cpu_cmake_flags(args.cpu_isa)

    work = args.work.resolve()
    src = work / "src"
    build = work / "build"
    print(f"[wizza-nc] Building for {sys.platform}/{platform.machine()} | CUDA SMs={arches} (+PTX {max(arches)}) | CPU={cpu_label}")

    if not args.resume:
        work.mkdir(parents=True, exist_ok=False)
        src = stage_source(work, args.archive.resolve(), args.hypercore)
        cmake_cmd = [
            "cmake", "-S", str(src), "-B", str(build), "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DGGML_CUDA=ON",
            f"-DCMAKE_CUDA_ARCHITECTURES={arch_str}",
            *cpu_flags,
            "-DGGML_CUDA_GRAPHS=ON",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_TOOLS=ON",
            "-DLLAMA_BUILD_SERVER=ON",
            "-DLLAMA_BUILD_UI=OFF",
            "-DLLAMA_OPENSSL=OFF",
            "-DGGML_CCACHE=OFF",
            "-DLLAMA_BUILD_COMMON=ON",
            "-DBUILD_SHARED_LIBS=ON",
        ]
        if os.name != "nt":
            cmake_cmd.extend([
                "-DCMAKE_BUILD_RPATH=$ORIGIN",
                "-DCMAKE_INSTALL_RPATH=$ORIGIN",
            ])
        sp.run(cmake_cmd, check=True)
    ops = src / "ggml/src/ggml-cuda/wizza-nemo-hypercore.cuh"
    if ops.exists() != args.hypercore:
        raise ValueError("Build variant mismatch. Resume with the original --hypercore setting.")
    sp.run(["cmake", "--build", str(build), "--target", "llama-server", "-j", str(max(1, args.jobs))], check=True)

    dest = work / ("nemo-hypercore-v2" if args.hypercore else "nemo-cuda-v2")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir()
    copy_runtime_files(build / "bin", dest)
    shutil.copyfile(src / "LICENSE", dest / "LICENSE")
    shutil.copytree(src / "licenses", dest / "licenses")
    check_binary(src, work, dest, arches)
    build_pairs(src, build, dest)
    record(dest, arches, cpu_label)
    print(dest)


if __name__ == "__main__":
    main()
