    // Reduce directly instead of emitting ten views and nine graph adds for each layer.
    // Keep the generic graph for other shapes, CPU tracing and unsupported layouts.
    if (arch == LLM_ARCH_NEMOCHONK && !cparams.cb_eval && !weight_before_ffn &&
        model.n_gpu_layers() >= model.hparams.n_layer_all &&
        n_embd == 768 && n_expert_used == 10 && hparams.n_expert_used(il) == 10 &&
        n_tokens >= 1 && n_tokens <= 8 && experts->type == GGML_TYPE_F32 &&
        weights->type == GGML_TYPE_F32 && experts->ne[0] == n_embd &&
        experts->ne[1] == 10 && ggml_nelements(experts) == 7680*n_tokens &&
        weights->ne[0] == 1 && ggml_nelements(weights) == 10*n_tokens &&
        ggml_is_contiguous(experts) && ggml_is_contiguous(weights)) {
        const char * mode = std::getenv("WIZZA_NC_HYPERCORE");
        const char * nc = std::getenv("WIZZA_NC_ENGINE");
        if (mode && mode[0] == '1' && nc && nc[0] == '1') {
            ggml_tensor * inputs[] = { experts, weights };
            auto * out = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd, n_tokens, 1, 1,
                                        inputs, 2, nullptr, 1, (void *) "wizza_nemo_reduce");
            ggml_build_forward_expand(gf, out);
            cb(out, "ffn_moe_out", il);
            return out;
        }
    }
