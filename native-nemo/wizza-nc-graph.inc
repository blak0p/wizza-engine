// Wizza NemoChonk CUDA graph:
// - Fused 3-lane Hyper-Connection read/merge kernels active on BOTH MoE-cache RTX cards
//   and Full-GPU DGX / Spark / prefill runs (eliminates ~270 cuBLAS calls & 80 adds/token).
// - Early exact routing on MoE-cache decode/verify (n_tokens <= 8): queues exact selected
//   experts first, overlaps attention + shared expert with async PCIe/UMA DMA, and joins
//   up/down fills selectively. Never predicts or truncates expert IDs.
// - Reuses Layer n_layer-1 head tap to avoid duplicating final hc_head_read + output_norm.
{
    const char * mode = std::getenv("WIZZA_NC_ENGINE");
    if (mode && mode[0] == '1' && !cparams.cb_eval) {
        const bool early_route = (n_tokens <= 8 && moe_cache != nullptr);
        const bool use_fused_hc = (hparams.dsv4_hc_mult == 3 && loras->empty() &&
                                   !std::getenv("WIZZA_NC_NO_FUSED_HC"));
        static std::once_flag report_early, report_full;
        if (early_route) {
            std::call_once(report_early, [&] {
                fprintf(stderr, "[wizza-nc] CUDA early routing%s active\n", use_fused_hc ? " + fused HC3" : "");
            });
        } else {
            std::call_once(report_full, [&] {
                fprintf(stderr, "[wizza-nc] CUDA full-GPU/prefill trunk%s active\n", use_fused_hc ? " + fused HC3" : "");
            });
        }
        const int64_t lanes = hparams.dsv4_hc_mult;
        const int64_t cols = n_tokens * n_embd;
        auto * input = build_inp_embd(model.tok_embd);
        auto * state = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, input, 1, cols), lanes, cols, 1, 1);

        auto hc_read = [&](ggml_tensor * weights) -> ggml_tensor * {
            if (use_fused_hc && weights->type == GGML_TYPE_F32 && state->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(weights) && ggml_is_contiguous(state)) {
                ggml_tensor * args[2] = { state, weights };
                return ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd, n_tokens, 1, 1,
                                      args, 2, nullptr, 1, (void *) "wizza_nc_hc_read");
            }
            return ggml_reshape_2d(ctx0, build_lora_mm(weights, state), n_embd, n_tokens);
        };
        auto project = [&](ggml_tensor * weights, ggml_tensor * norm, int block) {
            return build_norm(hc_read(weights), norm, nullptr, LLM_NORM_RMS, block);
        };
        auto merge = [&](ggml_tensor * skip, ggml_tensor * gain, ggml_tensor * y) {
            if (use_fused_hc && skip->type == GGML_TYPE_F32 && gain->type == GGML_TYPE_F32 &&
                y->type == GGML_TYPE_F32 && state->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(skip) && ggml_is_contiguous(gain) &&
                ggml_is_contiguous(y) && ggml_is_contiguous(state)) {
                ggml_tensor * args[4] = { state, skip, gain, y };
                state = ggml_custom_4d(ctx0, GGML_TYPE_F32, lanes, cols, 1, 1,
                                       args, 4, nullptr, 1, (void *) "wizza_nc_hc_merge");
                return;
            }
            auto * mix = build_lora_mm(skip, state);
            auto * delta = build_lora_mm(ggml_reshape_2d(ctx0, gain, 1, lanes), ggml_reshape_2d(ctx0, y, 1, cols));
            state = ggml_add(ctx0, mix, delta);
        };

        const char * tap_mode = std::getenv("WIZZA_NC_TAP");
        const bool norm_tap = early_route || (tap_mode && tap_mode[0] == 'n');
        ggml_tensor * final_norm_tap = nullptr;

        for (int block = 0; block < n_layer; ++block) {
            const auto & w = model.layers[block];
            auto attention = [&](ggml_tensor * q_in) {
                cb(q_in, "attn_norm", block);
                ggml_build_forward_expand(gf, q_in);
                auto * y = hparams.is_recr(block) ? build_gdp(inp->get_recr(), q_in, block) : build_mqa(inp, q_in, block);
                merge(w.hc_attn_mix, w.hc_attn_write, y);
            };
            auto dense = [&](ggml_tensor * up, ggml_tensor * down) {
                return build_ffn(project(w.hc_ffn_read, w.ffn_norm, block), up, nullptr,
                                 nullptr, nullptr, down, nullptr, nullptr, LLM_FFN_RELU_SQR, LLM_FFN_PAR, block);
            };
            if (early_route && w.hc_moe_read && w.ffn_norm) {
                auto * route = project(w.hc_moe_read, w.ffn_pre_exp_norm, block);
                auto * scores = build_lora_mm(w.ffn_gate_inp, route);
                auto * latent = build_lora_mm(w.ffn_latent_down, route);
                ggml_tensor * shared = nullptr;
                auto work = [&] {
                    attention(project(w.hc_attn_read, w.attn_norm, block));
                    shared = dense(w.ffn_up_shexp, w.ffn_down_shexp);
                    ggml_build_forward_expand(gf, shared);
                };
                wizza_nc::defer<decltype(work)> schedule(this, block, work);
                auto * sparse = build_moe_ffn(latent, w.ffn_gate_inp, w.ffn_up_exps, nullptr,
                    w.ffn_down_exps, w.ffn_exp_probs_b, hparams.n_expert, hparams.n_expert_used(block),
                    LLM_FFN_RELU_SQR, hparams.expert_weights_norm, hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func, block, scores);
                if (!shared) { throw std::runtime_error("Nemo cache schedule was not consumed"); }
                auto * norm = build_norm(sparse, w.ffn_routed_norm, nullptr, LLM_NORM_RMS, block);
                merge(w.hc_ffn_mix, w.hc_ffn_write, ggml_add(ctx0, shared, build_lora_mm(w.ffn_latent_up, norm)));
            } else {
                auto * q_in = project(w.hc_attn_read, w.attn_norm, block);
                auto * shortcut = w.hc_moe_read ? project(w.hc_moe_read, w.ffn_pre_exp_norm, block) : nullptr;
                attention(q_in);
                if (w.ffn_norm) {
                    auto * ffn_in = project(w.hc_ffn_read, w.ffn_norm, block);
                    auto * ffn_out = shortcut
                        ? build_moe(ffn_in, shortcut, block)
                        : build_ffn(ffn_in, w.ffn_up, nullptr, nullptr, nullptr, w.ffn_down,
                                    nullptr, nullptr, LLM_FFN_RELU_SQR, LLM_FFN_PAR, block);
                    merge(w.hc_ffn_mix, w.hc_ffn_write, ffn_out);
                }
            }
            if (size_t(block + 1) < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[block + 1]) {
                auto * tap = norm_tap ? project(model.hc_head_read, model.output_norm, block)
                                      : hc_read(model.hc_head_read);
                res->t_layer_inp[block + 1] = tap;
                cb(tap, "layer_inp", block + 1);
                ggml_build_forward_expand(gf, tap);
                if (block == n_layer - 1 && norm_tap) {
                    final_norm_tap = tap;
                }
            }
            cb(state, "l_out", block);
        }
        return final_norm_tap ? final_norm_tap : project(model.hc_head_read, model.output_norm, -1);
    }
}
