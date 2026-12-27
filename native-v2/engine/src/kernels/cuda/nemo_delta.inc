            // Preserve the original half-precision skip GEMM and its rounding.
            const char * hc = std::getenv("WIZZA_NC_HYPERCORE");
            if (hc && hc[0] == '1' && use_fused_hc && n_tokens <= 8 &&
                model.n_gpu_layers() >= model.hparams.n_layer_all &&
                skip->type == GGML_TYPE_F16 && mix->type == GGML_TYPE_F32 &&
                gain->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 &&
                ggml_nelements(gain) == lanes && ggml_nelements(y) == cols &&
                ggml_is_contiguous(mix) && ggml_is_contiguous(gain) && ggml_is_contiguous(y)) {
                ggml_tensor * inputs[] = { mix, gain, y };
                state = ggml_custom_4d(ctx0, GGML_TYPE_F32, lanes, cols, 1, 1,
                                       inputs, 3, nullptr, 1, (void *) "wizza_nemo_delta");
                return;
            }
