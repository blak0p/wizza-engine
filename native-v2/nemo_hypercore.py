"""Install the HyperCore v2 NemoChonk CUDA operators in a prepared, pinned worker tree."""
from pathlib import Path
import shutil

def patch(path, old, new):
    data = path.read_text(encoding="utf-8")
    if data.count(old) != 1:
        raise ValueError(f"Unexpected upstream source in {path.name} at {old[:48]}")
    path.write_text(data.replace(old, new), encoding="utf-8")

def integrate(src: Path, engine=None):
    engine = engine or Path(__file__).resolve().parent / "engine"
    cuda = src / "ggml/src/ggml-cuda"
    kernels = engine / "src/kernels/cuda"
    for name in ("native_moe.hpp", "verify_kernels.hpp", "window_limits.hpp"):
        rel = Path("wizza/kernels") / name
        (cuda / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(engine / "include" / rel, cuda / rel)
    # Compile the same source as Qwen/Flash once, in the device dispatch translation unit.
    shutil.copyfile(kernels / "native_moe.cu", cuda / "wizza-native-moe.cuh")
    shutil.copyfile(kernels / "nemo_hypercore.cuh", cuda / "wizza-nemo-hypercore.cuh")
    ops = cuda / "internal-ops.cu"
    anchor = '#include "wizza-nc-hc.cuh"'
    patch(ops, anchor, anchor + '\n#include "wizza-nemo-hypercore.cuh"')
    table = "static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {"
    patch(ops, table, table + """
    { "wizza_nemo_reduce", wizza_nemo_reduce_ok, wizza_nemo_reduce },
    { "wizza_nemo_delta",  wizza_nemo_delta_ok,  wizza_nemo_delta  },""")
    cmake = cuda / "CMakeLists.txt"
    link = "    target_link_libraries(ggml-cuda PRIVATE ${CMAKE_DL_LIBS})"
    patch(cmake, link, "    target_include_directories(ggml-cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})\n" + link)
    graph = src / "src/llama-graph.cpp"
    anchor = """    if (!weight_before_ffn) {
        experts = ggml_mul(ctx0, experts, weights);"""
    patch(graph, anchor, (kernels / "nemo_reduce.inc").read_text(encoding="utf-8") + "\n" + anchor)
    hc = src / "src/models/wizza-nc-graph.inc"
    anchor = "            auto * mix = build_lora_mm(skip, state);"
    patch(hc, anchor, anchor + "\n" + (kernels / "nemo_delta.inc").read_text(encoding="utf-8"))
