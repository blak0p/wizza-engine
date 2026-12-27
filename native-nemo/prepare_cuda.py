"""Apply Wizza's NemoChonk CUDA pipeline to a staged, pinned GGML source tree."""
from pathlib import Path
import shutil
import subprocess
import sys

here = Path(__file__).resolve().parent


def inject(p, anchor, text):
    s = p.read_text(encoding="utf-8")
    if s.count(anchor) != 1:
        raise ValueError(f"Unexpected source in {p}: {anchor}")
    p.write_text(s.replace(anchor, anchor + "\n" + text), encoding="utf-8")


def replace_once(p, old, new):
    s = p.read_text(encoding="utf-8")
    if s.count(old) != 1:
        raise ValueError(f"Unexpected replace anchor in {p}: {old[:120]}")
    p.write_text(s.replace(old, new), encoding="utf-8")


def install_index(stage):
    loader = stage / "src/llama-model-loader.cpp"
    shutil.copyfile(here / "wizza-nc-index.h", stage / "src/wizza-nc-index.h")
    inject(loader, '#include "llama-model-loader.h"', '#include "wizza-nc-index.h"')
    inject(loader, 'GGML_ASSERT(size_data != 0 && "call init_mappings() first");',
           '    wizza_nc_index nc_index(*this);')
    replace_once(loader, "uint8_t * data = (uint8_t *) mapping->addr() + weight->offs;",
                 "uint8_t * data = (uint8_t *) mapping->addr() + nc_index.mapped_offset(weight);")
    replace_once(loader, """                file->seek(weight->offs, SEEK_SET);
                file->read_raw(cur->data, n_size);""",
                 """                if (!nc_index.load(weight, file.get(), cur)) {
                    file->seek(weight->offs, SEEK_SET);
                    file->read_raw(cur->data, n_size);
                }""")


def prepare(stage):
    install_index(stage)
    subprocess.run(["git", "apply", "--no-index", "--ignore-space-change", str(here / "nemochonk.patch")],
                   cwd=stage, check=True)
    # Dense-v2 also tracks per-window timings. Anchor additions on statements,
    # independent of the timing fields above them.
    spec = stage / "common/speculative.cpp"
    source = spec.read_text(encoding="utf-8")
    chunk = []
    applied = 0
    for line in (here / "nemo-yield.patch").read_text(encoding="utf-8").splitlines():
        if line.startswith("+++") or not line:
            continue
        if line.startswith("+"):
            chunk.append(line[1:])
        elif chunk:
            anchor = line[1:]
            if not line.startswith(" ") or source.splitlines().count(anchor) != 1:
                raise ValueError(f"Ambiguous Nemo patch location: {anchor}")
            source = source.replace("\n" + anchor + "\n", "\n" + "\n".join(chunk + [anchor]) + "\n")
            applied += 1
            chunk.clear()
    if applied != 4 or chunk or "if (nc_gate)" not in source:
        raise ValueError("Unexpected yield patch")
    # Apply adaptive half-width clamp when nc_gate steps down draft width instead of sleeping.
    draft_line = "            const int32_t n_draft = adaptive ? w.width : params.n_max;"
    if source.count(draft_line) != 1:
        raise ValueError("Unexpected n_draft line in speculative.cpp")
    source = source.replace(
        draft_line,
        "            const int32_t n_draft_base = adaptive ? w.width : params.n_max;\n"
        "            const int32_t n_draft = (nc_gate && w.nc_cap > 0 && w.nc_cap < n_draft_base) ? w.nc_cap : n_draft_base;",
    )
    spec.write_text(source, encoding="utf-8")

    inject(stage / "src/llama-moe-cache.cpp", "    std::vector<ggml_backend_t> borrow_backends() const {",
           """        const char * keep = getenv("WIZZA_NC_DEDICATED");
        if (keep && keep[0] == '1') return {};""")

    models = stage / "src/models"
    gpu = stage / "ggml/src/ggml-cuda"
    cpu = stage / "ggml/src/ggml-cpu"

    # 1. Coalesced multi-column ternary kernels (TQ1_0, PTQ1_0, TQ2_0)
    shutil.copyfile(here / "wizza-nc-trits.cuh", gpu / "wizza-nc-trits.cuh")
    cu = gpu / "ggml-cuda.cu"
    inject(cu, '#include "ggml-cuda/fusion.cuh"', '#include "wizza-nc-trits.cuh"')
    inject(cu, 'static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {',
           """    if (nc_ternary(dst)) {
        if (dst->src[0]->type == GGML_TYPE_TQ1_0) nc_run<GGML_TYPE_TQ1_0>(ctx, dst);
        else if (dst->src[0]->type == GGML_TYPE_PTQ1_0) nc_run<GGML_TYPE_PTQ1_0>(ctx, dst);
        else nc_run<GGML_TYPE_TQ2_0>(ctx, dst);
        return true;
    }""")
    txt = cu.read_text(encoding="utf-8")
    marker = "    switch (op->op) {"
    i = txt.index(marker, txt.index("static bool ggml_backend_cuda_device_supports_op("))
    txt = txt[:i] + "    if (nc_ternary(op)) return true;\n" + txt[i:]
    # Legacy MMVQ fusion can claim unsupported trit weights before dispatch.
    fuse = "ggml_cuda_fusion_disabled() ? 0 : ggml_cuda_try_fuse"
    if txt.count(fuse) != 1:
        raise ValueError("Unexpected CUDA fusion entry")
    txt = txt.replace(fuse, "(ggml_cuda_fusion_disabled() || nc_ternary(node)) ? 0 : ggml_cuda_try_fuse")
    cu.write_text(txt, encoding="utf-8")

    # 2. Bounded multi-width CUDA Graph cache key:
    #    Key ONLY by (nodes[0], decode/verify token-width bucket) — NEVER by KV length (n_kv) —
    #    and enforce a strict 4-entry LRU cap so VRAM never grows across long generations.
    replace_once(
        cu,
        """static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    return cgraph->nodes[0];
}""",
        """static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    if (cgraph->n_nodes <= 0) {
        return nullptr;
    }
    uintptr_t key = reinterpret_cast<uintptr_t>(cgraph->nodes[0]);
    uintptr_t bucket = 0u;
    const int scan = cgraph->n_nodes < 8 ? cgraph->n_nodes : 8;
    for (int i = 0; i < scan; ++i) {
        const ggml_tensor * t = cgraph->nodes[i];
        if (t->op == GGML_OP_GET_ROWS && t->src[1] != nullptr) {
            const int64_t n_tok = ggml_nelements(t->src[1]);
            bucket = (n_tok == 1) ? 1u : ((n_tok >= 2 && n_tok <= 8) ? 2u : 0u);
            break;
        }
    }
    return reinterpret_cast<const void *>(key ^ bucket);
}""",
    )
    replace_once(
        cu,
        """    auto it = cuda_graphs.find(first_node_ptr);
    if (it == cuda_graphs.end()) {
        it = cuda_graphs.emplace(first_node_ptr, std::make_unique<ggml_cuda_graph>()).first;
    }""",
        """    auto it = cuda_graphs.find(first_node_ptr);
    if (it == cuda_graphs.end()) {
        constexpr size_t wizza_max_graphs = 4;
        while (cuda_graphs.size() >= wizza_max_graphs) {
            auto oldest = cuda_graphs.begin();
            for (auto cur = std::next(oldest); cur != cuda_graphs.end(); ++cur) {
                if (cur->second->last_used_time < oldest->second->last_used_time) {
                    oldest = cur;
                }
            }
            cuda_graphs.erase(oldest);
        }
        it = cuda_graphs.emplace(first_node_ptr, std::make_unique<ggml_cuda_graph>()).first;
    }""",
    )

    # 3. Full-width (<=128) warp-parallel lookup + streaming PTX page copy + selective per-fill stream join
    shutil.copyfile(here / "wizza-nc-lookup.cuh", gpu / "wizza-nc-lookup.cuh")
    shutil.copyfile(here / "wizza-nc.cuh", gpu / "wizza-nc.cuh")
    shutil.copyfile(here / "wizza-nc-hc.cuh", gpu / "wizza-nc-hc.cuh")

    inject(
        gpu / "internal-ops.cuh",
        "    std::vector<const ggml_tensor *> fills; // copies that did not join yet, in turn on the first streams",
        "    std::vector<int>                 fill_streams;\n"
        "    int                              next_fill_stream = 0;",
    )

    iops = gpu / "internal-ops.cu"
    inject(iops, "#define GGML_CUDA_INTERNAL_CACHE_OPS", '#include "wizza-nc.cuh"')
    inject(iops, "// ggml_internal_cache_assign: give a cache slot to each selected expert of a layer",
           '#include "wizza-nc-lookup.cuh"')
    inject(iops,
           "    const cache_state st = cache_state_init(dst, dst->src[1], dst->src[2], dst->src[3], dst->src[4], dst->src[5], dst->src[6]);",
           """    static const bool nc = [] {
        const char * value = getenv("WIZZA_NC_ENGINE");
        return value && value[0] == '1' && !getenv("WIZZA_NC_GENERAL_LOOKUP");
    }();
    const int64_t width = ggml_nelements(ids);
    if (nc && !carry && st.n_expert == 512 && width <= 128 && width <= st.n_slots) {
        const ggml_cuda_kernel_launch_params launch(dim3(1), dim3(32), 0, ctx.stream());
        ggml_cuda_kernel_launch(wizza_nc_lookup, launch, (const int *) ids->data, (int *) dst->data,
                                st, il, int(width), int(ggml_nrows(ids)));
        return;
    }""")

    # Per-fill selective stream join so ffn_down_exps transfer overlaps with mul_mat_id(ffn_up_exps)
    replace_once(
        iops,
        """static void cache_join_fills(ggml_backend_cuda_context & ctx) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    for (int i = 0; i < std::min<int>(as.fills.size(), CUDA_CACHE_FILL_STREAMS); ++i) {
        cache_stream_wait(as, ctx.stream(), as.streams[i]);
    }
    as.fills.clear();
}

// the copies run on side streams next to the nodes after them, until a node takes the result of one of them:
// the cached rows are read while the missing ones are copied, and the copies of a layer run next to each other
static void ggml_cuda_internal_cache_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const ggml_tensor * rows = dst->src[1];
    const int32_t       dim  = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const char        * host = ggml_cuda_internal_cache_fill_host(dst);
    GGML_ASSERT(host != nullptr);

    // a copy to the rows of an open copy runs after it
    for (const ggml_tensor * open : as.fills) {
        if (cache_overlap(open->src[1], rows)) {
            cache_join_fills(ctx);
            break;
        }
    }

    cudaStream_t side = cache_side_stream(as, as.fills.size() % CUDA_CACHE_FILL_STREAMS);
    cache_stream_wait(as, side, ctx.stream());
    as.fills.push_back(dst);""",
        """static void cache_join_fill_streams(ggml_backend_cuda_context & ctx, uint32_t stream_mask) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    for (int s = 0; s < CUDA_CACHE_FILL_STREAMS; ++s) {
        if ((stream_mask & (1u << s)) && as.streams[s] != nullptr) {
            cache_stream_wait(as, ctx.stream(), as.streams[s]);
        }
    }
    size_t write_idx = 0;
    for (size_t i = 0; i < as.fills.size(); ++i) {
        const int s = as.fill_streams[i];
        if ((stream_mask & (1u << s)) == 0) {
            as.fills[write_idx] = as.fills[i];
            as.fill_streams[write_idx] = s;
            ++write_idx;
        }
    }
    as.fills.resize(write_idx);
    as.fill_streams.resize(write_idx);
}

static void cache_join_fills(ggml_backend_cuda_context & ctx) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    uint32_t mask = 0u;
    for (int s : as.fill_streams) {
        mask |= (1u << s);
    }
    if (mask != 0u) {
        cache_join_fill_streams(ctx, mask);
    } else {
        as.fills.clear();
        as.fill_streams.clear();
    }
}

// the copies run on side streams next to the nodes after them, until a node takes the result of one of them:
// selective per-fill join lets ffn_down_exps keep transferring while mul_mat_id(ffn_up_exps) executes.
static void ggml_cuda_internal_cache_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const ggml_tensor * rows = dst->src[1];
    const int32_t       dim  = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const char        * host = ggml_cuda_internal_cache_fill_host(dst);
    GGML_ASSERT(host != nullptr);

    // a copy to the rows of an open copy runs after it
    uint32_t overlap_mask = 0u;
    for (size_t i = 0; i < as.fills.size(); ++i) {
        if (cache_overlap(as.fills[i]->src[1], rows)) {
            overlap_mask |= (1u << as.fill_streams[i]);
        }
    }
    if (overlap_mask != 0u) {
        cache_join_fill_streams(ctx, overlap_mask);
    }

    const int s_idx = as.next_fill_stream % CUDA_CACHE_FILL_STREAMS;
    as.next_fill_stream = (s_idx + 1) % CUDA_CACHE_FILL_STREAMS;
    cudaStream_t side = cache_side_stream(as, s_idx);
    cache_stream_wait(as, side, ctx.stream());
    as.fills.push_back(dst);
    as.fill_streams.push_back(s_idx);
    if (wizza_nc_copy(dst, rows, dim, host, side)) return;""",
    )

    replace_once(
        iops,
        """    // a node that takes the result of an open copy, or writes to the list that an open copy reads
    join = node == nullptr || cache_reads_fill(as, node);
    for (size_t i = 0; i < as.fills.size() && !join && !cache_is_fill(node); ++i) {
        join = cache_overlap(node, as.fills[i]);
    }
    if (join && !as.fills.empty()) {
        cache_join_fills(ctx);
    }""",
        """    // Selective per-fill stream join: wait only for the fill stream(s) that this node depends on.
    // Also join same-shape companion fills (e.g. gate_exps + up_exps) so fused gate/up kernels remain safe,
    // while keeping different-shape fills (NemoChonk up [768,4096] vs down [4096,768]) overlapped.
    if (!as.fills.empty()) {
        if (node == nullptr) {
            cache_join_fills(ctx);
        } else if (!cache_is_fill(node)) {
            uint32_t join_mask = 0u;
            for (size_t i = 0; i < as.fills.size(); ++i) {
                const ggml_tensor * fill = as.fills[i];
                bool dep = cache_overlap(node, fill);
                for (int j = 0; j < GGML_MAX_SRC && !dep; ++j) {
                    for (const ggml_tensor * src = node->src[j]; src != nullptr;
                         src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
                        if (src == fill) {
                            dep = true;
                            break;
                        }
                    }
                }
                if (dep) {
                    join_mask |= (1u << as.fill_streams[i]);
                    const ggml_tensor * r_i = fill->src[1];
                    for (size_t k = 0; k < as.fills.size(); ++k) {
                        const ggml_tensor * r_k = as.fills[k]->src[1];
                        if (r_i && r_k && r_i->ne[0] == r_k->ne[0] && r_i->ne[1] == r_k->ne[1]) {
                            join_mask |= (1u << as.fill_streams[k]);
                        }
                    }
                }
            }
            if (join_mask != 0u) {
                cache_join_fill_streams(ctx, join_mask);
            }
        }
    }""",
    )

    # 4. Register fused 3-lane Hyper-Connection internal ops on both CUDA and CPU backends
    replace_once(iops, "struct ggml_cuda_internal_op {", '#include "wizza-nc-hc.cuh"\n\nstruct ggml_cuda_internal_op {')
    inject(
        iops,
        '    { "ggml_internal_saxpy",        ggml_cuda_internal_saxpy_supported,        ggml_cuda_internal_saxpy        },',
        '    { "wizza_nc_hc_read",           ggml_cuda_internal_wizza_hc_read_supported,  ggml_cuda_internal_wizza_hc_read  },\n'
        '    { "wizza_nc_hc_merge",          ggml_cuda_internal_wizza_hc_merge_supported, ggml_cuda_internal_wizza_hc_merge },',
    )

    cpu_ops = cpu / "ops.cpp"
    inject(
        cpu_ops,
        "typedef void (*ggml_internal_op_fun)(const ggml_compute_params * params, ggml_tensor * dst);",
        """
static void ggml_compute_forward_wizza_hc_read(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * state = dst->src[0];
    const ggml_tensor * w     = dst->src[1];
    const float * s_d = (const float *) state->data;
    const float * w_d = (const float *) w->data;
    float * dst_d     = (float *) dst->data;
    const int64_t cols = ggml_nelements(dst);
    const int64_t c0 = cols * params->ith / params->nth;
    const int64_t c1 = cols * (params->ith + 1) / params->nth;
    const float w0 = w_d[0], w1 = w_d[1], w2 = w_d[2];
    for (int64_t c = c0; c < c1; ++c) {
        const float * s = s_d + 3 * c;
        dst_d[c] = w0 * s[0] + w1 * s[1] + w2 * s[2];
    }
}

static void ggml_compute_forward_wizza_hc_merge(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * state = dst->src[0];
    const ggml_tensor * skip  = dst->src[1];
    const ggml_tensor * gain  = dst->src[2];
    const ggml_tensor * y     = dst->src[3];
    const float * s_d = (const float *) state->data;
    const float * m   = (const float *) skip->data;
    const float * g   = (const float *) gain->data;
    const float * y_d = (const float *) y->data;
    float * dst_d     = (float *) dst->data;
    const int64_t cols = ggml_nelements(y);
    const int64_t c0 = cols * params->ith / params->nth;
    const int64_t c1 = cols * (params->ith + 1) / params->nth;
    for (int64_t c = c0; c < c1; ++c) {
        const float * s = s_d + 3 * c;
        const float s0 = s[0], s1 = s[1], s2 = s[2], yc = y_d[c];
        float * o = dst_d + 3 * c;
        o[0] = m[0] * s0 + m[1] * s1 + m[2] * s2 + g[0] * yc;
        o[1] = m[3] * s0 + m[4] * s1 + m[5] * s2 + g[1] * yc;
        o[2] = m[6] * s0 + m[7] * s1 + m[8] * s2 + g[2] * yc;
    }
}
""",
    )
    inject(
        cpu_ops,
        '    { "ggml_internal_saxpy",      ggml_compute_forward_internal_saxpy },',
        '    { "wizza_nc_hc_read",         ggml_compute_forward_wizza_hc_read  },\n'
        '    { "wizza_nc_hc_merge",        ggml_compute_forward_wizza_hc_merge },',
    )

    # 5. Universal SM75..SM121 multi-column MMVQ reuse for IQ2_XXS, IQ2_S, and IQ2_XS + GB10 prefetch
    shutil.copyfile(here / "wizza-nc-mmvq.cuh", gpu / "wizza-nc-mmvq.cuh")
    mmvq = gpu / "mmvq.cu"
    inject(mmvq, '#include "vecdotq.cuh"', '#include "wizza-nc-mmvq.cuh"')
    replace_once(
        mmvq,
        "        case GGML_TYPE_IQ1_M:\n"
        "        case GGML_TYPE_IQ4_NL:\n"
        "        case GGML_TYPE_IQ4_XS:\n"
        "            return true;",
        "        case GGML_TYPE_IQ1_M:\n"
        "        case GGML_TYPE_IQ2_XXS:\n"
        "        case GGML_TYPE_IQ2_XS:\n"
        "        case GGML_TYPE_IQ2_S:\n"
        "        case GGML_TYPE_IQ4_NL:\n"
        "        case GGML_TYPE_IQ4_XS:\n"
        "            return true;",
    )
    replace_once(
        mmvq,
        """#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
        if constexpr (type == GGML_TYPE_IQ2_XS && ncols_dst <= 8 && !small_k) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                const int bx = kbx_offset + i*stride_row_x + kbx;
                wizza_iq2xs(vx, &y[kby], bx, kqs, i, stride_col_y, tmp);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        wizza_iq2xs(vgate, &y[kby], bx, kqs, i, stride_col_y, tmp_gate);
                    }
                }
            }
        } else
#endif""",
        """#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        if constexpr ((type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ2_XS) &&
                      ncols_dst >= 2 && ncols_dst <= 8 && !small_k) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                const int bx = kbx_offset + i*stride_row_x + physical(kbx);
                if constexpr (type == GGML_TYPE_IQ2_XXS) {
                    wizza_iq2xxs_mc(vx, &y[kby], bx, kqs, i, stride_col_y, tmp);
                } else if constexpr (type == GGML_TYPE_IQ2_S) {
                    wizza_iq2s_mc(vx, &y[kby], bx, kqs, i, stride_col_y, tmp);
                } else {
                    wizza_iq2xs_mc(vx, &y[kby], bx, kqs, i, stride_col_y, tmp);
                }
            }
        } else
#endif""",
    )

    # 6. NemoChonk early routing + fused HC graph
    shutil.copyfile(here / "wizza-nc.h", stage / "src/wizza-nc.h")
    shutil.copyfile(here / "wizza-nc-graph.inc", models / "wizza-nc-graph.inc")
    inject(models / "nemochonk.cpp", '#include "models.h"', '#include "../wizza-nc.h"')
    inject(models / "nemochonk.cpp", 'ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp) {',
           '#include "wizza-nc-graph.inc"')
    inject(stage / "src/llama-graph.cpp", '#include "llama-graph.h"', '#include "wizza-nc.h"')
    inject(stage / "src/llama-graph.cpp", 'up_exps_b || gate_exps_b || gate_up_exps_b }, selected_experts);',
           '    wizza_nc::after_lookup(this, il);')


    install_pack(stage)


def install_pack(stage):
    loader = stage / "src/llama-model-loader.cpp"
    replace_once(loader, "        if (from_mapping) {\n            const auto & mapping = mappings.at(weight->idx);",
                 """        if (!from_mapping && nc_index.load_dense(weight, cur, check_tensors)) {
            // The original dtype and byte layout were retained.
        } else if (from_mapping) {
            const auto & mapping = mappings.at(weight->idx);""")
    block = loader.read_text(encoding="utf8")
    i = block.index("if (!nc_index.load(weight, file.get(), cur))")
    j = block.index("size_done +=", i)
    replace_once(loader, block[i:j], block[i:j].replace("weight->offs", "nc_index.mapped_offset(weight)"))
    graph = stage / "src/llama-graph.cpp"
    replace_once(graph, """    ggml_build_forward_expand(gf, cur);

    // the experts of host-resident layers""", """    // Exact router does not depend on the latent projection. Queue the selected
    // experts on CUDA side streams before materializing the latent input.
    const bool nc_defer = wizza_nc::prefetch(this, il);
    if (!nc_defer) ggml_build_forward_expand(gf, cur);

    // the experts of host-resident layers""")
    replace_once(graph, "    wizza_nc::after_lookup(this, il);",
                 "    if (nc_defer) ggml_build_forward_expand(gf, cur);\n    wizza_nc::after_lookup(this, il);")
    cache = stage / "src/llama-moe-cache.cpp"
    inject(cache, "            devices[id].n_fill++;", """            if (getenv("WIZZA_NC_TRACE") && (devices[id].n_fill <= 3 || !(devices[id].n_fill % 64)))
                fprintf(stderr, "[wizza-nc] bank fill=%lld moved=%d slots=%d\\n",
                        (long long)devices[id].n_fill, int(moved), int(g.n_slots));""")
    replace_once(cache, "        if (keep && keep[0] == '1') return {};", """        if (keep && keep[0] == '1') {
            if (getenv("WIZZA_NC_TRACE")) fprintf(stderr, "[wizza-nc] dedicated expert banks\\n");
            return {};
        }""")



if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve())
