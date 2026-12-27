# Wizza NemoChonk CUDA v2 for Windows

Select the installed NemoChonk target in the offline launcher and press **V**. This selects CUDA v2 with the indexed pack if present, otherwise N-Gram. The original runtime remains available with `WIZZA_NEMO_ENGINE=legacy`.

~~~powershell
.\WIZZA.cmd nemo cuda
.\WIZZA.cmd nemo cuda pack
.\WIZZA.cmd nemo cuda dflash2 hybrid pack
.\WIZZA.cmd nemo cuda dflash2 --target "path\to\target.gguf" --draft "path\to\draft.gguf"
~~~

The v2 worker lives in `bin/nemo-cuda-v2`. Wizza supplies the Nemo decode graph, early expert routing, warp lookup, host page transfers, ternary CUDA projections, TensorFold integration, launcher and hardware policy. It builds on llama.cpp and GGML for GGUF, tokenization, the HTTP server, sampling, target verification, attention, most matrix kernels and the general graph. Keep the upstream licenses with this build.

- The fast path queues exact top-10 expert requests from each routed block's input, then schedules attention and shared FFN work before consuming the remote weights. It needs an active GPU expert cache. Large batches, unsupported memory strides and external evaluation callbacks retain general paths. A complete GPU fit skips the host cache. When even dense weights would leave under 1 GiB of cache, v2 can ask the worker to fit layers in RAM while retaining the requested window. On very small devices the draft and its workspace may still exceed memory.
- Use a single visible Windows RTX, x64, with a compatible CUDA driver. The installed build's manifest lists its compiled SM targets. Only SM89 has been physically tested here. The launcher checks runtime hashes and runs the cache probe on the machine before v2 starts. The draft needs matching TensorFold tensors, tokenizer, layer map and a 128K context. Quant types are checked per tensor. Using the same quant for the target and draft is optional.
- For local checks run `bin/nemo-cuda-v2/wizza-nc-check.exe` and `bin/nemo-cuda-v2/wizza-nc-pairs.exe "$env:TEMP/wizza-pairs.bin"` with CUDA libraries on PATH. The second command writes raw outputs to the specified scratch file. It requires the GPU for both the target expert and the draft projection. The test covers all 30 by 30 ordered storage combinations with one and five columns. It compares the three new ternary formats against GGML dequantization with FP64 accumulation, checks their embedding rows exactly and verifies finite, nonzero projections on all types. These are synthetic tensor tests. Whole-model inference depends on actual files, operations, memory and driver support.
- Rebuild in a VS 2022 x64 developer shell with CUDA 12.9, CMake, Ninja, Git and Python. Run `python native-nemo/build_cuda.py NEW_WORK_DIR --archive PATH_TO_PINNED_LLAMA_CPP_TARBALL`. The archive hash is checked by `native-muse/build_dense.py`. Install the resulting `NEW_WORK_DIR/nemo-cuda-v2` directory under `bin` and preserve the manifest, licenses and matching DLLs. No target weights are converted.

## Original SM89 profile

With the optional SM89 CUDA worker and converted draft installed, select Mistral 5 Nano 95B in WIZZA.cmd and press D while the engine is offline. The CLI equivalent is `WIZZA.cmd nemo dflash2`. For long structured outputs, the CLI also offers `WIZZA.cmd nemo dflash2 hybrid`. Start with `WIZZA.cmd nemo` to use the original profile again.

## Scope

- The tested target is AtomicChat Preview Uncensored IQ2_XXS paired with [TensorFold's Preview draft](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2/tree/58774b4a72a121a0ed1dfdb33de1504649b11a3f). Only draft weights are converted. The target still checks each proposal. Floating-point differences in batched verification can change answers.
- Single CUDA SM89 device. Tested on an RTX 4070 SUPER 12 GB. The launcher budgets the expert cache using free VRAM and a measured allowance for context, draft and runtime buffers. Runtime reservations vary with desktop use. A 131,072-token context is configured. This is separate from the input lengths measured in the tests.
- The draft Q4_0 uses a Q8_0 selector. Native readouts follow blocks 0, 10, 19, 29 and 39, with final RMS normalization before projection into the draft. The output projection and target weights are unchanged.
- The optional controller measures verified position advances over ten draft attempts. If progress is below 28 tokens, the next 96 positions can run without a DFlash proposal. Target feature updates continue. The controller restarts on each new request. The standard DFlash2 mode proposes up to four tokens at a 0.60 threshold. Hybrid mode raises the draft ceiling to seven and the threshold to 0.70. Its N-gram component can independently propose up to seven tokens after a match of 16.
- In hybrid mode acceptance counts may include both sources of proposals. Throughput depends on the type of content and how much repeats.

## Native target Auto Pack

Open a supported NemoChonk Nano GGUF through the launcher, Desktop or API. With AutoTune and a qualified, index-capable CUDA v2 worker on one visible GPU, Wizza prepares the target automatically. The default draft mode stays N-Gram. The `pack` argument after `nemo cuda` still selects the compact DFlash2 draft.

~~~powershell
.\WIZZA.cmd run "D:\models\NemoChonk.gguf"
.\WIZZA.cmd pack "D:\models\NemoChonk.gguf"
.\WIZZA.cmd pack "D:\models\NemoChonk.gguf" --verify-index
.\WIZZA.cmd nemo cuda pack --target "D:\models\NemoChonk.gguf"
~~~

Select the first shard of a split model. Each private model directory under models gets a pack folder. External models, sibling quants and shared directories use cache/nemo/<path hash>/pack. Set WIZZA_NEMO_CACHE to choose a different cache root. An older worker can still use the compact index alone. A read-only model falls back to a cached index when the pack cannot be written.

- dense.bin contains 64-byte-aligned, byte-exact float tensors up to 16 MiB each in a bounded pool. No requantization. The local IQ2_XXS pack adds about 178 MiB. Weights in the original GGUF remain intact.
- index.txt records tensor name, shard, type, absolute source offset, byte length and dense offset (-1 for a direct projection). The GGUF directory remains authoritative. Mapped loading reads the original weights directly.
- native_experts.txt describes each expert bank. The worker reads the equivalent binary experts.ncidx with 56 independent Up/Down records. Expert i starts at offset + i × stride. Types and shards can differ. No expert bank is duplicated on disk.
- wizza_pack_meta.json records layout, source identity and checksums. Each launch validates the directory, source ranges and dense bytes. --verify-index is read-only. --repair-index recreates stale owned files. Do not point --out at another project's pack.

When MoE caching is active on a discrete GPU, DFlash2 can keep its expert banks independent of graph scratch. CUDA begins transferring exact selected experts before latent projection during verification. Wide PCIe links can use a larger copy grid. Standard N-Gram retains the original early CUDA routing schedule. The variables WIZZA_NC_DEDICATED=0 and WIZZA_NC_PREFETCH=0 disable those optimizations separately. WIZZA_NC_COPY_BLOCKS sets the copy grid. Use WIZZA_NC_TRACE=1 for sampled cache diagnostics. These controls leave target verification, sampling, token budget and context length intact.

For CPU-resident experts with pinned host allocations the native loader checks each entry against the active GGUF and reads four independent 128-expert ranges directly into the allocated buffer. With limited RAM it keeps the worker's mapped path. On a full GPU fit there is no host expert bank to fill. No change to routing, sampling, KV type or generation limits is required by the index. Set `WIZZA_NEMO_AUTOPACK=0` to bypass automatic indexing, or `WIZZA_NEMO_ENGINE=legacy` to select the old worker.

For a synthetic check of the 30 × 30 ordered up/down combinations, run `bin/nemo-cuda-v2/wizza-nc-pairs.exe "$env:TEMP/wizza-experts.bin" --experts`. This exercises independent routed projections with input widths 768 and 4096 and a smaller output dimension. Omit `--experts` to test target/draft projections. Neither test replaces model-level evaluation.


## Indexed NemoChonk packs

Use the Windows launcher with the SM89 worker or CUDA v2 installed. Select the target and press **P** to use an installed mixed pack. **D** still prefers the original local Q4_0 when it fits. Regular Nemo keeps N-Gram.

~~~powershell
.\WIZZA.cmd nemo dflash2 pack
.\WIZZA.cmd nemo dflash2 hybrid pack
.\WIZZA.cmd nemo dflash2 --target "path\to\target.gguf" --draft "path\to\draft.gguf"
.\WIZZA.cmd nemo dflash2 pack --target "path\to\target.gguf"
~~~

The compatibility check reads the actual tensors independently on both sides, including mixed GGML types. It verifies 28 MoE layers, the 40-block target, tokenizer identity, 81 draft tensors, selector dimensions and five post-block taps. For a split target use the first shard. Supply a single TensorFold draft. AutoTune estimates the expert cache from free VRAM, the non-expert weights and the selected draft size. Unsupported layouts, incomplete shards and incompatible vocabularies are rejected. The native worker must support the chosen storage types and fit the machine. Header tests cannot establish CUDA support or quality for every pairing.

The draft is dense. Its GGUF directory contains the native aligned offsets. The adjacent .index.json records the map, tokenizer fingerprint and SHA-256 for verification at launch. The worker reads the GGUF directly. No target repack or second expert copy is needed. This format is specific to the Nemo worker.

To build from the local Q4_0 template and original TensorFold BF16 checkpoint, use Python with NumPy plus the installed Nemo ggml-base.dll. Skip --q4-selector for the 469 MB variant retaining Q8_0 selectors. The pack command selects the 402 MB compact variant first. To index an existing compatible draft in place, use --index-only. This keeps its original weights and only adds the index.

~~~powershell
$dir = 'models/mistral5-nano-iq2-xxs'
$target = "$dir/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_XXS.gguf"
$draft = "$dir/dflash2-tensorfold/dflash-NemoChonk-q4_0.gguf"
python native-nemo/pack_dflash2.py $target $draft --mixed --q4-selector
python native-nemo/pack_dflash2.py $target $draft --index-only
python -m unittest discover -s native-nemo -p "test*.py"
~~~

## Rebuild the sidecar

Use the gguf-py module from the same llama.cpp checkout and NumPy. The converter checks the pinned checkpoint SHA-256 and reads the tokenizer from the supplied target. Place config.json and model.safetensors inside the dflash2-tensorfold directory. Choose a fresh output if the file already exists.

```powershell
$dir = 'models/mistral5-nano-iq2-xxs'
$target = "$dir/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_XXS.gguf"
python native-nemo/convert_dflash2.py "$dir/dflash2-tensorfold" $target --quant q4_0
```

The installed sidecar path is `models/mistral5-nano-iq2-xxs/dflash2-tensorfold/dflash-NemoChonk-q4_0.gguf`. Use --draft with an explicit Q8_0 path to compare it.

## Rebuild the original SM89 CUDA runtime

Use a standalone checkout of llama.cpp at `414ec44fc9d2cb3577891a0d00d0991860e3f0bf` with Wizza's existing native-muse/muse-sm89.patch and native-muse/muse-fast.patch applied. Apply nemochonk.patch and nemo-yield.patch in this folder with git apply before building llama-server. Use the SM89 CUDA flags in native-muse/build.ps1. Put the server executable under `bin/nemo-dflash2-sm89/wizza-gguf.exe` with the matching DLLs and upstream license. Keep the general-purpose runtime in bin intact.
