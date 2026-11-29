import Foundation
import MLX
import MLXNN
import KrillCache
import KrillRuntime

/// Unified model loader that auto-detects the model family from config.json
/// and instantiates the correct architecture.
///
/// Returns a `LoadedModel` that provides a uniform interface regardless of family.
public struct LoadedModel: @unchecked Sendable {
    /// The underlying MLXNN Module (LlamaForCausalLM, QwenForCausalLM, etc.)
    public let module: Module

    /// Number of transformer layers
    public let numLayers: Int

    /// The detected model family
    public let family: String

    /// Forward pass returning logits.
    ///
    /// Takes `[KVCacheProtocol]?` so callers can pass either fp16 `KVCache` or `QuantizedKVCache`.
    /// Families that only support fp16 internally (Llama/Qwen/Mistral/Gemma/Phi/GLM) downcast at the
    /// boundary; passing a non-`KVCache` array to those families is a logic error caught by the engine.
    public let forward: (MLXArray, [KVCacheProtocol]?) -> MLXArray

    /// Optional prefill-specialized forward returning logits sliced
    /// to the last position only - shape `[B, 1, vocab]` rather than
    /// `[B, L, vocab]`. Bit-exact for the sampled token (the KV
    /// cache is filled by the attention layers above the head). The
    /// engine prefers this on prefill to drop the
    /// `vocabSize * hidden` matmul over the L-1 unused rows; falls
    /// back to `forward` when nil (text-multimodal paths that have
    /// not yet been wired in).
    public let prefillForward: ((MLXArray, [KVCacheProtocol]?) -> MLXArray)?

    /// Multimodal forward pass - only set for native-multimodal models
    /// (Gemma 4). Arguments:
    /// `(tokens, caches, pixelValues?, audioMel?, audioValidMask?, mediaHash?)`
    /// where `audioMel` is `[1,T,128]` log-mel, `audioValidMask` is `[1,T]`
    /// bool (true = real audio). `mediaHash` (when non-nil) keys the
    /// per-model vision encoder cache; pass nil to bypass. Image and audio
    /// may be supplied together (combined native path).
    public let multimodalForward: ((MLXArray, [KVCacheProtocol]?, MLXArray?, MLXArray?, MLXArray?, String?) -> MLXArray)?

    /// Optional last-token-only multimodal prefill. Same argument
    /// shape as `multimodalForward`, but returns logits sliced to
    /// the last position - bit exact for the sampled token (the
    /// KV cache is populated by the attention layers above the
    /// lm_head) and skips the per-position vocab matmul over the
    /// L-1 unused rows. The engine prefers this on multimodal
    /// prefill when present; falls back to `multimodalForward`.
    public let multimodalPrefillForward: ((MLXArray, [KVCacheProtocol]?, MLXArray?, MLXArray?, MLXArray?, String?) -> MLXArray)?

    /// Optional batched ragged-decode forward (Stage B). Arguments:
    /// `(tokens [R,1], caches, mask, rowOffsets)` -> logits `[R, 1, vocab]`.
    /// One new token per row, each rotated at its own next position
    /// (`rowOffsets[r]`), attending under an explicit per-row additive mask
    /// that hides each row's left-padded prefix in the stacked KV cache. Set
    /// for every family that supports true KV-batched concurrent decode: Llama
    /// and Qwen 2.5/3 dense, Gemma 4 (dense e2b/e4b/12b and 26B-A4B MoE), and
    /// Qwen3 MoE. nil means the family falls back to serialized generation.
    /// fp16 `KVCache` only.
    public let batchedDecodeForward: ((MLXArray, [KVCache], MLXArray, [Int]) -> MLXArray)?

    /// Optional int8-quantized batched ragged-decode forward (Stage C4). Same
    /// `(tokens [R,1], caches, mask, rowOffsets) -> [R,1,vocab]` contract as
    /// `batchedDecodeForward`, but the stacked KV caches are `QuantizedKVCache`
    /// (uint8 storage, dequantized inside attention). Set ONLY for the families
    /// whose attention accepts `KVCacheProtocol` and therefore support int8 KV
    /// serially - currently Gemma 4 (the plain-causal Llama/Qwen/MoE attentions
    /// are hard-typed to fp16 `KVCache`). nil means the engine batches this
    /// model with fp16 KV even when `KRILL_KV_CACHE_DTYPE=int8` is set, matching
    /// its serial behavior (those families already fall back to fp16 serially).
    public let batchedDecodeForwardQuantized: ((MLXArray, [QuantizedKVCache], MLXArray, [Int]) -> MLXArray)?

    /// Optional WINDOWED batched ragged-decode forward for the rotating
    /// (sliding-window-trimmed) stacked layout: `(tokens, caches, fullMask,
    /// slidingMask, rowOffsets) -> [R, L, vocab]`. `slidingMask` is built by
    /// the batcher in the TRIMMED sliding coordinates from the per-row trimmed
    /// widths it recorded at stack time - the full-coordinate mask cannot be
    /// derived into it (after a partial-prefix restore a row's trimmed width
    /// is not a function of its total length). Set only by families with a
    /// rotating cacheSpec (Gemma 4); nil means the batcher must stack
    /// full-width (it only builds trimmed stacks when this closure exists).
    public let batchedDecodeForwardWindowed: ((MLXArray, [KVCache], MLXArray, MLXArray, [Int]) -> MLXArray)?

    /// Vocab size for validation
    public let vocabSize: Int

    /// Optional per-layer KV cache spec (serial fp16 path). nil = uniform
    /// `.standard` (full-history) caches - every family without sliding-window
    /// layers stays byte-for-byte unchanged. Gemma 4 marks its sliding-window
    /// layers `.rotating(window:)` so decode reads O(window) KV instead of
    /// O(context); its full-attention layers (and the KV-shared placeholder
    /// layers, which are never written) stay `.standard`. The batched path and
    /// the int8 path ignore this for now (they allocate their own caches).
    public let cacheSpec: [KVCacheKind]?

    /// Explicit memberwise init so `prefillForward` and
    /// `multimodalForward` can default to `nil` for callers that
    /// only set the bare `forward` (the Swift-synthesized
    /// memberwise init does not accept defaults).
    public init(
        module: Module,
        numLayers: Int,
        family: String,
        forward: @escaping (MLXArray, [KVCacheProtocol]?) -> MLXArray,
        prefillForward: ((MLXArray, [KVCacheProtocol]?) -> MLXArray)? = nil,
        multimodalForward: ((MLXArray, [KVCacheProtocol]?, MLXArray?, MLXArray?, MLXArray?, String?) -> MLXArray)? = nil,
        multimodalPrefillForward: ((MLXArray, [KVCacheProtocol]?, MLXArray?, MLXArray?, MLXArray?, String?) -> MLXArray)? = nil,
        batchedDecodeForward: ((MLXArray, [KVCache], MLXArray, [Int]) -> MLXArray)? = nil,
        batchedDecodeForwardQuantized: ((MLXArray, [QuantizedKVCache], MLXArray, [Int]) -> MLXArray)? = nil,
        batchedDecodeForwardWindowed: ((MLXArray, [KVCache], MLXArray, MLXArray, [Int]) -> MLXArray)? = nil,
        vocabSize: Int,
        cacheSpec: [KVCacheKind]? = nil
    ) {
        self.module = module
        self.numLayers = numLayers
        self.family = family
        self.forward = forward
        self.prefillForward = prefillForward
        self.multimodalForward = multimodalForward
        self.multimodalPrefillForward = multimodalPrefillForward
        self.batchedDecodeForward = batchedDecodeForward
        self.batchedDecodeForwardQuantized = batchedDecodeForwardQuantized
        self.batchedDecodeForwardWindowed = batchedDecodeForwardWindowed
        self.vocabSize = vocabSize
        self.cacheSpec = cacheSpec
    }
}

/// `brew upgrade` deletes the old Cellar, metallib included, minutes before the server restarts.
/// MLX reads it lazily, so a long-running server loads it up front.
public func preloadMLXMetalLibrary() {
    guard (try? MLXMetalRuntime.validateForNativeInference()) != nil else { return }
    _ = MLX.Memory.activeMemory
    MLXMetalRuntime.libraryLoaded = true
}

/// Detect the model family and load the appropriate architecture.
///
/// Reads config.json from the model directory, detects the architecture,
/// instantiates the model, quantizes if needed, and loads weights.
public func loadModel(from directory: URL) throws -> LoadedModel {
    try MLXMetalRuntime.validateForNativeInference()

    // Bound MLX's Metal buffer-recycling pool so it does not inflate the
    // process phys_footprint (the figure the release benchmark samples for
    // memory_ratio). Idempotent; safe to call on every load.
    MLXMemoryConfig.apply()

    if DecisionFamily.detect(directory) != nil {
        throw ModelLoadError.unsupportedArchitecture(
            "A decision model is not a causal LM. Use `krill decide` or POST /v1/decide instead.")
    }
    let configURL = directory.appendingPathComponent("config.json")
    let configData = try Data(contentsOf: configURL)

    // Parse raw JSON to detect architecture
    guard let configJSON = try JSONSerialization.jsonObject(with: configData) as? [String: Any] else {
        throw ModelLoadError.invalidConfig("Cannot parse config.json")
    }

    // Detect the architecture and dispatch to the matching family loader.
    // Detection is a declarative, ordered table (`architectureRules`): the
    // first rule whose matcher claims the (arch, model_type) pair wins, so the
    // table is ordered specific-before-generic. Adding a family is a new table
    // row, not a new branch hand-placed in an if/else chain. The hot decode
    // path is untouched -- this runs once, at load.
    let architectures = configJSON["architectures"] as? [String] ?? []
    let modelType = configJSON["model_type"] as? String ?? ""
    let arch = architectures.first?.lowercased() ?? ""

    guard let rule = architectureRules.first(where: { $0.matches(arch, modelType) }) else {
        // Unreachable: the table's last rule (`fallback`) matches any input.
        throw ModelLoadError.unsupportedArchitecture(
            "No architecture rule matched arch=\(arch), model_type=\(modelType).")
    }
    switch rule.action {
    case .load(let loader):
        return try loader(configData, directory)
    case .reject(let makeError):
        throw makeError(arch, modelType)
    }
}


// MARK: - Per-Family Loaders

func loadLlama(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(LlamaConfig.self, from: configData)
    let model = LlamaForCausalLM(config)
    try loadWeights(into: model, from: directory, quantization: config.quantization)

    return LoadedModel(
        module: model,
        numLayers: config.numHiddenLayers,
        family: "llama",
        forward: { tokens, caches in model(tokens, caches: caches as? [KVCache]) },
        prefillForward: { tokens, caches in
            model(tokens, caches: caches as? [KVCache], lastTokenOnly: true)
        },
        multimodalForward: nil,
        batchedDecodeForward: { tokens, caches, mask, rowOffsets in
            model.batchedDecode(tokens, caches: caches, mask: mask, rowOffsets: rowOffsets)
        },
        vocabSize: config.vocabSize
    )
}

func loadLlava(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(LlavaConfig.self, from: configData)
    let model = LlavaForCausalLM(config)
    // Real LLaVA 4-bit checkpoints quantize the language + vision Linears
    // (the patch-embed Conv2d stays fp; the quantize predicate only matches
    // Linear/Embedding). The tiny synthetic parity fixture is unquantized.
    // `verify: []` tolerates tied-embedding checkpoints that omit lm_head.
    if let q = config.quantization {
        quantize(model: model, groupSize: q.groupSize, bits: q.bits,
                 mode: mlxQuantizationMode(q.mode)) { name, module in
            (module is Linear || module is Embedding) && !name.contains("patch_embedding")
        }
    }
    var flatWeights = try loadWeightArrays(from: directory)
    // CLIP's patch embed is a Conv2d. HF checkpoints ship its weight in
    // PyTorch `[out, in, kH, kW]` layout; MLX Conv2d wants `[out, kH, kW, in]`.
    // Transpose when the tensor is not already in MLX layout (mlx-community
    // checkpoints are pre-sanitized; raw HF ones are not). Mirrors mlx-vlm's
    // VisionModel.sanitize / check_array_shape.
    let patchKey = "vision_tower.vision_model.embeddings.patch_embedding.weight"
    if let w = flatWeights[patchKey], w.ndim == 4 {
        let s = w.shape
        let isMLXLayout = s[0] >= s[1] && s[0] >= s[2] && s[1] == s[2]
        if !isMLXLayout { flatWeights[patchKey] = w.transposed(0, 2, 3, 1) }
    }
    let nested = ModuleParameters.unflattened(flatWeights.map { ($0.key, $0.value) })
    // Strict verify: llava-1.5 has a real lm_head (untied), so every model
    // parameter must be set by the checkpoint and no key may go unused -- a
    // mismatch is a load bug, not something to swallow silently.
    try model.update(parameters: nested, verify: [.all])

    return LoadedModel(
        module: model,
        numLayers: config.numHiddenLayers,
        family: "llava",
        // Text-only turns run straight through the Llama backbone.
        forward: { tokens, caches in model(tokens, caches: caches as? [KVCache]) },
        // Prefill slices to the last position before the vocab projection (the
        // sampler reads only that row), so the long image prefill does not pay
        // a full `[1, L, hidden] -> [1, L, vocab]` lm_head matmul over ~L-1
        // unused rows. Matches every dense family's prefill path.
        prefillForward: { tokens, caches in
            model(tokens, caches: caches as? [KVCache], lastTokenOnly: true)
        },
        // Multimodal: the engine passes the preprocessed `[1, C, H, W]` pixel
        // tensor as the third argument; the model embeds, splices the projected
        // CLIP features at the image-token positions, and runs the text stack.
        multimodalForward: { tokens, caches, pixelValues, _, _, _ in
            guard let pixelValues else {
                return model(tokens, caches: caches as? [KVCache])
            }
            return model(tokens, pixelValues: pixelValues, caches: caches as? [KVCache])
        },
        // Last-token-only multimodal prefill: same lm_head saving as the text
        // path, on the (long, image-bearing) prompt forward.
        multimodalPrefillForward: { tokens, caches, pixelValues, _, _, _ in
            guard let pixelValues else {
                return model(tokens, caches: caches as? [KVCache], lastTokenOnly: true)
            }
            return model(
                tokens, pixelValues: pixelValues, caches: caches as? [KVCache],
                lastTokenOnly: true)
        },
        vocabSize: config.vocabSize
    )
}

func loadLlamaVision(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(Llama32VisionConfig.self, from: configData)
    let model = Llama32VisionForCausalLM(config)
    // Quantize the Linear layers and the text token embedding. The vision
    // patch-embed Conv2d, the raw gate / position parameters, and the vision
    // tower's small aspect-ratio / tile / position Embedding tables stay fp
    // (those tables are typically NOT quantized in 4-bit dumps; quantizing them
    // would mismatch a real checkpoint's fp weights at strict load). The
    // synthetic parity fixture is unquantized; the exact real-4bit-checkpoint
    // quantization layout is validated when the image-serving follow-up runs a
    // real checkpoint on a larger box (the 11B run is RAM-blocked here).
    if let q = config.quantization {
        quantize(model: model, groupSize: q.groupSize, bits: q.bits,
                 mode: mlxQuantizationMode(q.mode)) { name, module in
            guard module is Linear || module is Embedding else { return false }
            if name.contains("patch_embedding") { return false }
            // Skip the vision tower's Embedding tables (tile / aspect-ratio /
            // position), keep the text `embed_tokens`.
            if module is Embedding && name.contains("vision_tower") { return false }
            return true
        }
    }
    var flatWeights = try loadWeightArrays(from: directory)
    // HF ships the vision tower under `vision_model.*`; our module key is
    // `vision_tower.*` (mirrors mlx-vlm's sanitize rename). Also drop the
    // precomputed rotary inv_freq / position_ids buffers mlx-vlm discards.
    var renamed: [String: MLXArray] = [:]
    for (k, v) in flatWeights {
        if k.contains("rotary_emb.inv_freq") || k.contains("position_ids") { continue }
        var key = k
        if key.hasPrefix("vision_model.") {
            key = "vision_tower." + key.dropFirst("vision_model.".count)
        }
        renamed[key] = v
    }
    flatWeights = renamed
    // The vision patch embed is a Conv2d: PyTorch `[out, in, kH, kW]` ->
    // MLX `[out, kH, kW, in]` (transpose when not already in MLX layout).
    let patchKey = "vision_tower.patch_embedding.weight"
    if let w = flatWeights[patchKey], w.ndim == 4 {
        let s = w.shape
        let isMLXLayout = s[0] >= s[1] && s[0] >= s[2] && s[1] == s[2]
        if !isMLXLayout { flatWeights[patchKey] = w.transposed(0, 2, 3, 1) }
    }
    let nested = ModuleParameters.unflattened(flatWeights.map { ($0.key, $0.value) })
    // Strict verify: mllama has an untied lm_head, so every model parameter must
    // be set and no checkpoint key may go unused.
    try model.update(parameters: nested, verify: [.all])

    return LoadedModel(
        module: model,
        numLayers: config.numHiddenLayers,
        family: "llama_vision",
        // Text-only turns run through the decoder (the cross-attention layers
        // contribute ~nothing through their zero-initialized gates).
        forward: { tokens, caches in model(tokens, caches: caches as? [KVCache]) },
        // Unreachable sentinel. `InferenceEngine.generate` intercepts every
        // mllama request (`loadedModel.module as? Llama32VisionForCausalLM`) and
        // routes it through `MllamaRuntime`, which owns the cross-KV cache and
        // the sparse cross-attention mask - neither expressible through the
        // generic six-argument closure. This closure exists ONLY so
        // `multimodalForward != nil` keeps the `.visionInput` capability
        // advertised; if it is ever invoked the mllama interception has
        // regressed, so fail loudly rather than serve a wrong (mask-less) image.
        multimodalForward: { _, _, _, _, _, _ in
            fatalError(
                "Llama-3.2-Vision must run via MllamaRuntime, not the generic "
                + "multimodalForward closure. The mllama interception in "
                + "InferenceEngine.generate has regressed.")
        },
        vocabSize: config.textConfig.vocabSize
    )
}

func loadQwen(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(QwenConfig.self, from: configData)
    let model = QwenForCausalLM(config)
    try loadWeights(
        into: model, from: directory,
        quantization: config.quantization,
        tieWordEmbeddings: config.tieWordEmbeddings)

    return LoadedModel(
        module: model,
        numLayers: config.numHiddenLayers,
        family: "qwen",
        forward: { tokens, caches in model(tokens, caches: caches as? [KVCache]) },
        prefillForward: { tokens, caches in
            model(tokens, caches: caches as? [KVCache], lastTokenOnly: true)
        },
        multimodalForward: nil,
        batchedDecodeForward: { tokens, caches, mask, rowOffsets in
            model.batchedDecode(tokens, caches: caches, mask: mask, rowOffsets: rowOffsets)
        },
        vocabSize: config.vocabSize
    )
}

func loadQwen25VL(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(Qwen25VLConfig.self, from: configData)
    let model = Qwen25VLForConditionalGeneration(config)

    // The mlx-community Qwen2.5-VL 4-bit checkpoints quantize ONLY
    // the language model; the vision tower ships fp16 (verified
    // from the safetensors header - there are no `.scales` tensors
    // under `vision_tower.*`). Quantizing the vision tower's
    // Linears here would make `update(parameters:)` expect packed
    // 4-bit weights the checkpoint does not provide. Restrict the
    // quantization predicate to `language_model.*`, mirroring how
    // `loadGemma4` excludes its vision / PLE towers.
    if let q = config.quantization {
        quantize(model: model, groupSize: q.groupSize, bits: q.bits,
                 mode: mlxQuantizationMode(q.mode)) { name, _ in
            name.contains("language_model")
        }
    }
    let flatWeights = try loadWeightArrays(from: directory)
    let tuples = flatWeights.map { ($0.key, $0.value) }
    let nested = ModuleParameters.unflattened(tuples)
    // `verify: []` tolerates the checkpoint omitting `lm_head.*`
    // when embeddings are tied (the model then has no lm_head
    // module either, so there is nothing to assign).
    try model.update(parameters: nested, verify: [])

    // `family` must round-trip through `ModelFamily(rawValue:)` so
    // `InferenceEngine.capabilities` and the tool-template selector
    // resolve correctly - `ModelFamily.qwen25vl.rawValue` is
    // `"qwen2_5_vl"`, not `"qwen25vl"`.
    return LoadedModel(
        module: model,
        numLayers: config.numHiddenLayers,
        family: "qwen2_5_vl",
        forward: { tokens, caches in
            // Text-only path: no image, no vision tower.
            model(tokens, pixelValues: nil, imageGridMerged: nil,
                  caches: caches as? [KVCache])
        },
        // Unreachable sentinel. `InferenceEngine.generate` intercepts
        // every Qwen 2.5-VL request (`loadedModel.module as?
        // Qwen25VLForConditionalGeneration`) and routes it through
        // the native `Qwen25VLRuntime` driver, which threads the real
        // `(gridH, gridW)` grid and the decode-step mRoPE offset -
        // neither of which the generic six-argument closure can carry
        // (a non-square grid is not recoverable from the patch count).
        // This closure exists ONLY so `multimodalForward != nil`
        // keeps the `.visionInput` capability advertised. If it is
        // ever actually invoked, the VL routing has regressed; fail
        // loudly rather than run a wrong-grid forward.
        multimodalForward: { _, _, _, _, _, _ in
            fatalError(
                "Qwen 2.5-VL must run via Qwen25VLRuntime, not the "
                + "generic multimodalForward closure. The VL "
                + "interception in InferenceEngine.generate has "
                + "regressed.")
        },
        vocabSize: config.vocabSize
    )
}

/// Native NVIDIA LocateAnything-3B loader: MoonViT vision tower + `mlp1`
/// connector + Qwen2.5-3B text decoder (the parity-gated `QwenForCausalLM`).
/// The checkpoint is bf16 and ships weights under `vision_model.*`, `mlp1.*`,
/// `language_model.model.*` / `language_model.lm_head.*` — which map straight
/// onto the module tree after `sanitize` (reshapes the MoonViT Conv2d kernel to
/// a matmul weight and renames the `mlp1` `nn.Sequential` indices). The config
/// declares `tie_word_embeddings: true`, but the checkpoint physically carries
/// `language_model.lm_head.weight`, so we force UNTIE before decoding the text
/// config — otherwise the tied path would leave `lm_head.*` unused. Like the
/// grid-bearing Qwen VL families, the real multimodal path is intercepted in
/// `InferenceEngine.generate` and routed through `LocateAnythingRuntime` (the
/// generic six-arg closure cannot carry the per-image MoonViT `(h,w)` grid).
func loadLocateAnything(configData: Data, directory: URL) throws -> LoadedModel {
    // Force untied embeddings: the checkpoint ships a real lm_head.
    var patched = configData
    if var root = try JSONSerialization.jsonObject(with: configData) as? [String: Any],
        var text = root["text_config"] as? [String: Any] {
        text["tie_word_embeddings"] = false
        root["text_config"] = text
        patched = try JSONSerialization.data(withJSONObject: root)
    }
    let config = try JSONDecoder().decode(LocateAnythingConfig.self, from: patched)
    let model = LocateAnythingForConditionalGeneration(config)

    // Only the text decoder is ever quantized (the MoonViT tower + mlp1
    // connector stay fp, like every other Krill VLM). Mixed-precision aware: a
    // `krill quantize --mode nvfp4` build carries per-module overrides (e.g.
    // 8-bit affine o_proj/down_proj alongside the nvfp4 base), so resolve each
    // module's real precision via `effective(for:)` instead of quantizing
    // uniformly — a uniform pass would build nvfp4 layers that then reject the
    // override layers' affine `.biases` at update time. The bf16 source has no
    // block, so this is a no-op there.
    if let q = config.quantization {
        quantize(model: model) { path, _ in
            guard path.contains("language_model") else { return nil }
            let eff = q.effective(for: path)
            return (eff.groupSize, eff.bits, mlxQuantizationMode(eff.mode))
        }
    }

    let flatWeights = LocateAnythingForConditionalGeneration.sanitize(
        try loadWeightArrays(from: directory))
    let nested = ModuleParameters.unflattened(flatWeights.map { ($0.key, $0.value) })
    try model.update(parameters: nested, verify: [.all])

    return LoadedModel(
        module: model,
        numLayers: config.textConfig.numHiddenLayers,
        family: "locateanything",
        forward: { tokens, caches in
            // Text-only path (no image): straight through the Qwen2.5 decoder.
            model(tokens, caches: caches as? [KVCache])
        },
        // Non-nil so `.visionInput` is advertised; the actual multimodal path is
        // intercepted in InferenceEngine.generate and routed through
        // LocateAnythingRuntime (which threads the real MoonViT `(h,w)` grid the
        // generic closure cannot carry). If ever invoked, VL routing regressed —
        // fail loudly rather than run a wrong-grid forward.
        multimodalForward: { _, _, _, _, _, _ in
            fatalError(
                "LocateAnything-3B must run via LocateAnythingRuntime, not the "
                + "generic multimodalForward closure. The VL interception in "
                + "InferenceEngine.generate has regressed.")
        },
        vocabSize: config.textConfig.vocabSize
    )
}

/// Rewrite a raw HF/torch-format Qwen3.5-VL checkpoint's top-level key
/// prefixes into the mlx_vlm-format layout `Qwen35VLForConditionalGeneration`
/// expects (`vision_tower.*`, `language_model.model.*`,
/// `language_model.lm_head.*`). A no-op when the checkpoint is already in
/// mlx_vlm format (none of the raw prefixes are present), so this is safe to
/// call unconditionally on every checkpoint `loadQwen35VL` sees.
///
/// Mirrors mlx_vlm's own `sanitize_key` (`mlx_vlm/models/qwen3_5/qwen3_5.py`)
/// byte-for-byte:
///
///     raw HF (transformers)          mlx_vlm (what this runtime builds)
///     model.language_model.*    ->   language_model.model.*
///     model.visual.*             ->  vision_tower.*
///     lm_head.*  (bare, top-level) -> language_model.lm_head.*
///
/// Only the top-level prefix differs between the two layouts — everything
/// after it (e.g. `blocks.0.attn.proj.bias`) is byte-identical, verified by
/// diffing the raw `Qwen/Qwen3.5-4B` weight index against
/// `mlx-community/Qwen3.5-4B-MLX-4bit`'s. `mtp.*` keys and the conv1d/RMSNorm
/// layout are handled separately by `loadQwen35VL`'s existing conditional
/// sanitize, which runs after this rewrite.
func qwen35VLKeyRewrite(_ flat: [String: MLXArray]) -> [String: MLXArray] {
    let needsRewrite = flat.keys.contains {
        $0.hasPrefix("model.language_model.") || $0.hasPrefix("model.visual.")
    }
    guard needsRewrite else { return flat }

    var out: [String: MLXArray] = [:]
    out.reserveCapacity(flat.count)
    for (key, value) in flat {
        let rewritten: String
        if key.hasPrefix("model.language_model.") {
            rewritten = "language_model.model." + key.dropFirst("model.language_model.".count)
        } else if key.hasPrefix("model.visual.") {
            rewritten = "vision_tower." + key.dropFirst("model.visual.".count)
        } else if key.hasPrefix("lm_head.") {
            rewritten = "language_model.lm_head." + key.dropFirst("lm_head.".count)
        } else {
            rewritten = key
        }
        out[rewritten] = value
    }
    return out
}

/// Native Qwen3.5-VL (Ornith) multimodal loader. Unlike `loadQwen35` (which
/// drops the vision tower and loads only the text decoder), this materializes
/// the WHOLE checkpoint into `Qwen35VLForConditionalGeneration`: the native
/// vision tower + the native hybrid text decoder. The mlx_vlm-format int4
/// checkpoint's on-disk keys (`vision_tower.*`, `language_model.model.*`,
/// `language_model.lm_head.*`) map straight onto the module tree, so no prefix
/// rewrite is needed for THAT layout. A raw HF/torch snapshot (e.g. `git clone`
/// or `huggingface-cli download Qwen/Qwen3.5-4B` with no `mlx_vlm.convert`
/// step) ships different top-level prefixes — `model.language_model.*`,
/// `model.visual.*`, and a bare top-level `lm_head.*` — because that is how
/// transformers' `Qwen3_5ForConditionalGeneration` names its state dict. Those
/// keys share NO prefix with the module tree above, so `qwen35VLKeyRewrite`
/// below renames them to the mlx_vlm layout first (mirrors mlx_vlm's own
/// `sanitize_key` in `models/qwen3_5/qwen3_5.py` exactly). Skipping this step
/// used to be silently fatal: with the lax `verify: []` below, every renamed
/// key fails to match any module parameter, `model.update` drops all of them
/// without error, and the whole model stays at its random Swift init —
/// `krill serve` starts fine and then emits confident garbage (see
/// docs/ADDING_MODELS.md, "raw HF snapshot loads but produces garbage").
/// Only the language model is quantized (the vision tower
/// ships fp16, exactly like the Qwen 2.5-VL checkpoints) — the quantize
/// predicate is restricted to `language_model.*`. The conditional mlx_lm
/// sanitize (conv1d `moveaxis`, RMSNorm `+1`, torch conv3d transpose) is a
/// no-op for the mlx_vlm-format int4 and only fires for a raw torch checkpoint.
func loadQwen35VL(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(Qwen35VLConfig.self, from: configData)
    let model = Qwen35VLForConditionalGeneration(config)

    if let q = config.quantization {
        // Mixed-precision aware: the nvfp4 checkpoint carries per-module
        // overrides (8-bit affine down_proj with `.biases`) alongside the
        // top-level mode, so resolve each module's real precision instead of
        // quantizing uniformly (which builds biases-less nvfp4 layers that
        // then reject the override layers' `.biases` at update time). The
        // vision tower ships fp16 and is never quantized. Module paths keep
        // the `language_model.` prefix here, matching the override keys.
        quantize(model: model) { path, _ in
            guard path.contains("language_model") else { return nil }
            let eff = q.effective(for: path)
            return (eff.groupSize, eff.bits, mlxQuantizationMode(eff.mode))
        }
    }

    var flat = qwen35VLKeyRewrite(try loadWeightArrays(from: directory))
    // Conditional sanitize (fires only for a raw torch-format checkpoint; the
    // mlx_vlm-format int4 triggers none of these). Detect BEFORE dropping mtp.
    let hasMTP = flat.keys.contains { $0.hasPrefix("mtp.") || $0.contains(".mtp.") }
    let hasUnsanitizedConv = flat.contains { key, value in
        key.hasSuffix("conv1d.weight") && (value.shape.last ?? 1) != 1
    }
    let shouldShiftNorms = hasMTP || hasUnsanitizedConv
    let normSuffixes = [
        ".input_layernorm.weight", ".post_attention_layernorm.weight",
        "model.norm.weight", ".q_norm.weight", ".k_norm.weight",
    ]
    for key in Array(flat.keys) where key.hasPrefix("mtp.") || key.contains(".mtp.") {
        flat.removeValue(forKey: key)
    }
    for (key, value) in flat {
        if key.hasSuffix("conv1d.weight") && (value.shape.last ?? 1) != 1 {
            flat[key] = value.movedAxis(source: 2, destination: 1)
        } else if key.hasSuffix("patch_embed.proj.weight") && value.ndim == 5
            && (value.shape.last ?? 0) != model.config.visionConfig.inChannels {
            // torch Conv3d [O, I, kT, kH, kW] -> mlx [O, kT, kH, kW, I].
            flat[key] = value.transposed(0, 2, 3, 4, 1)
        }
        if shouldShiftNorms, value.ndim == 1,
            normSuffixes.contains(where: { key.hasSuffix($0) }) {
            flat[key] = value + 1.0
        }
    }

    let nested = ModuleParameters.unflattened(flat.map { ($0.key, $0.value) })
    // `verify: []` tolerates tied embeddings omitting lm_head (Ornith is untied,
    // so all keys map, but keep it lax to match loadQwen25VL).
    try model.update(parameters: nested, verify: [])

    // Per-layer cache kinds for the hybrid text decoder.
    let tc = config.textConfig
    let cacheSpec: [KVCacheKind] = (0 ..< tc.numHiddenLayers).map {
        tc.isLinearLayer($0) ? .ssm : .standard
    }

    return LoadedModel(
        module: model,
        numLayers: tc.numHiddenLayers,
        family: "qwen3_5",
        forward: { tokens, caches in
            // Text-only path (no image): straight through the hybrid decoder.
            model(tokens, caches: caches)
        },
        // Non-nil so `.visionInput` is advertised; the actual multimodal path
        // is intercepted in InferenceEngine.generate and routed through
        // Qwen35VLRuntime (which threads the real grid + the decode-step mRoPE
        // offset the generic closure cannot carry). If ever invoked, VL routing
        // has regressed — fail loudly rather than run a wrong-grid forward.
        multimodalForward: { _, _, _, _, _, _ in
            fatalError(
                "Qwen3.5-VL must run via Qwen35VLRuntime, not the generic "
                + "multimodalForward closure. The VL interception in "
                + "InferenceEngine.generate has regressed.")
        },
        vocabSize: tc.vocabSize,
        cacheSpec: cacheSpec
    )
}

/// Rewrite an mlx_vlm-format Muse Glimmer checkpoint into the HF module layout
/// this runtime mirrors. A no-op on an HF-format checkpoint (every key there
/// already starts with `model.` or `lm_head.`).
///
/// The two layouts disagree about where the `model.` prefix goes, verified
/// against `mlx-community/Muse-Glimmer-30B-4bit`'s weight index:
///
///     mlx_vlm                              HF (what this runtime builds)
///     language_model.model.layers.{i}.*    model.language_model.layers.{i}.*
///     language_model.model.embed_tokens.*  model.language_model.embed_tokens.*
///     language_model.model.norm.*          model.language_model.norm.*
///     language_model.lm_head.*             lm_head.*
///     vision_tower.*                       model.vision_tower.*
///     vision_adapter.*                     model.vision_adapter.*
///     vision_projection.*                  model.vision_projection.*
///
/// Note `lm_head` moves in the OPPOSITE direction to everything else: mlx_vlm
/// nests it under `language_model`, HF hoists it to the top level.
func museGlimmerSanitize(_ flat: [String: MLXArray]) -> [String: MLXArray] {
    // Cheap guard: if nothing is in the mlx_vlm layout, hand back the original
    // dictionary untouched rather than rebuilding it.
    let needsRewrite = flat.keys.contains { key in
        key.hasPrefix("language_model.") || key.hasPrefix("vision_tower.")
            || key.hasPrefix("vision_adapter.") || key.hasPrefix("vision_projection.")
    }
    guard needsRewrite else { return flat }

    var out: [String: MLXArray] = [:]
    out.reserveCapacity(flat.count)
    for (key, value) in flat {
        let rewritten: String
        if key.hasPrefix("language_model.lm_head.") {
            rewritten = "lm_head." + key.dropFirst("language_model.lm_head.".count)
        } else if key.hasPrefix("language_model.model.") {
            rewritten = "model.language_model." + key.dropFirst("language_model.model.".count)
        } else if key.hasPrefix("vision_tower.") || key.hasPrefix("vision_adapter.")
            || key.hasPrefix("vision_projection.") {
            rewritten = "model." + key
        } else {
            rewritten = key
        }
        out[rewritten] = value
    }
    return out
}

/// Meta Muse Glimmer 30B (`muse_glimmer`): native Swift+MLX dense decoder with
/// output-gated attention and a 3:1 sliding/NoPE-full layer mix, plus the
/// ViT-G/14 perception encoder when the config carries a `vision_config`.
///
/// The image-serving path runs through `MuseGlimmerRuntime` (it needs the patch
/// grid, which the generic `multimodalForward` signature cannot carry), so
/// `multimodalForward` is deliberately left nil here and the engine intercepts
/// on the module type instead.
///
/// Parity-gated against the transformers reference on a synthetic checkpoint
/// (`MuseGlimmerParityTests`) at four geometries, AND verified on the real
/// `mlx-community/Muse-Glimmer-30B-4bit` weights against mlx-vlm 0.6.12
/// (prefill + cached decode: argmax match, cosine > 0.9999) and end-to-end
/// through `krill run`. See `.claude/skills/native-port/families/muse-glimmer.md`.
func loadMuseGlimmer(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(MuseGlimmerConfig.self, from: configData)
    try config.textConfig.validate()
    let model = MuseGlimmerForConditionalGeneration(config)

    if let q = config.quantization {
        // Everything EXCEPT the perception encoder is quantized. Verified
        // against `mlx-community/Muse-Glimmer-30B-4bit`'s weight index: the
        // `vision_tower.*` tensors carry no `scales`/`biases`, but
        // `vision_adapter.fc{1,2}`, `vision_projection` AND `embed_tokens` all
        // do. Restricting this to `language_model` (the obvious reading, and
        // what the other VL loaders here do) builds the two projector layers
        // unquantized, and they then reject their `.scales` at update time.
        quantize(model: model) { path, _ in
            guard !path.contains("vision_tower") else { return nil }
            let eff = q.effective(for: path)
            return (eff.groupSize, eff.bits, mlxQuantizationMode(eff.mode))
        }
    }

    let flat = museGlimmerSanitize(try loadWeightArrays(from: directory))
    let nested = ModuleParameters.unflattened(flat.map { ($0.key, $0.value) })
    // Strict verify: Muse Glimmer is untied (a real `lm_head.weight` ships in
    // the checkpoint) and every module this runtime builds has weights in both
    // the HF and mlx_vlm layouts, so any parameter left unset means the key
    // mapping is wrong. This MUST stay `.all`: with a lax verify a layout
    // mismatch leaves the whole model randomly initialised and it generates
    // confident garbage with no error — the exact failure the sanitize below
    // exists to prevent.
    try model.update(parameters: nested, verify: [.all])

    let tc = config.textConfig
    return LoadedModel(
        module: model,
        numLayers: tc.numHiddenLayers,
        family: "muse_glimmer",
        forward: { tokens, caches in model(tokens, caches: caches) },
        prefillForward: { tokens, caches in
            model(tokens, caches: caches, lastTokenOnly: true)
        },
        // Non-nil ONLY when the checkpoint actually carries a perception
        // encoder, so `.visionInput` survives the `multimodalForward == nil`
        // strip in `InferenceEngine.capabilities` for a full build and is
        // correctly dropped for a text-only dump. The real image path is
        // intercepted in `generate` and routed through `MuseGlimmerRuntime`,
        // which threads the per-image patch grid this six-arg closure cannot
        // carry (a non-square grid is not recoverable from the patch count).
        // If this is ever invoked, the VL interception has regressed — fail
        // loudly rather than run a wrong-grid forward.
        multimodalForward: config.visionConfig == nil ? nil : { _, _, _, _, _, _ in
            fatalError(
                "Muse Glimmer must run via MuseGlimmerRuntime, not the generic "
                + "multimodalForward closure. The VL interception in "
                + "InferenceEngine.generate has regressed.")
        },
        vocabSize: tc.vocabSize,
        cacheSpec: tc.cacheSpec
    )
}

/// Top-level wrapper for the Ornith / qwen3_5 config: the real checkpoint
/// nests the text decoder hyperparameters under `text_config` (alongside a
/// `vision_config` we ignore - the vision tower is deferred to mlx_vlm) and
/// carries the affine-int4 `quantization` block at the top level. Decoding the
/// wrapper isolates the text decoder so `Qwen35Config` sees the flat key layout
/// its decoder expects. (`rope_theta` lives under `text_config.rope_parameters`
/// in the real config, but `Qwen35Config`'s defaults - 1e7 theta, 0.25 partial
/// - already match Ornith, so the nested block need not be threaded through.)
private struct Qwen35ConfigWrapper: Decodable {
    let textConfig: Qwen35Config
    let quantization: QuantizationConfig?
    enum CodingKeys: String, CodingKey {
        case textConfig = "text_config"
        case quantization
    }
}

/// Qwen3.5 (Ornith-9B) native text decoder: a Qwen3-Next-class HYBRID stack -
/// `full_attention_interval`-spaced full softmax-attention layers interleaved
/// with GatedDeltaNet linear-attention (SSM) layers. TEXT-ONLY: the vision
/// tower is dropped at load (image inference stays on mlx_vlm); only the
/// `language_model.*` weights are materialized.
///
/// The checkpoint ships in mlx_vlm format (prefix `language_model.model.*` /
/// `language_model.lm_head.*`, vision under `vision_tower.*`, no `mtp.*`) and is
/// PRE-QUANTIZED affine int4 (group 64) with `.scales`/`.biases` on every Linear
/// and the embedding. `keyPrefix: "language_model."` strips the prefix so the
/// language weights land on `model.*` / `lm_head.*`; the `keyRewrite` hook drops
/// the vision tower / MTP head and applies the SAME conditional sanitize mlx_lm
/// uses for qwen3_5 - the conv1d `moveaxis(2,1)` and the RMSNorm `+1.0` shift
/// fire ONLY for original torch-format checkpoints (MTP present OR conv1d not
/// already `[.,k,1]`). mlx_vlm-format quants trigger neither, so they load
/// byte-for-byte as the parity-verified `Qwen35ForCausalLM` expects.
func loadQwen35(configData: Data, directory: URL) throws -> LoadedModel {
    let wrapper = try JSONDecoder().decode(Qwen35ConfigWrapper.self, from: configData)
    let config = wrapper.textConfig
    let model = Qwen35ForCausalLM(config)

    try loadWeights(
        into: model,
        from: directory,
        quantization: wrapper.quantization,
        // Strips `language_model.` -> `model.layers.*` / `model.embed_tokens.*`
        // / `model.norm.*` and `language_model.lm_head.*` -> `lm_head.*`. Keys
        // outside the language model (`vision_tower.*`) are preserved here and
        // dropped in the rewrite below.
        keyPrefix: "language_model.",
        // `Qwen35ForCausalLM.lmHead` is nil when `tie_word_embeddings` is
        // true (see that type's doc comment) - skip the generic
        // embed_tokens->lm_head weight duplication so `loadWeights` does not
        // try to assign into a module that no longer exists.
        tieWordEmbeddings: config.tieWordEmbeddings,
        keyRewrite: { weights in
            // mlx_lm's qwen3_5 sanitize() is conditional: both transforms apply
            // only to ORIGINAL torch-format checkpoints. Detect that BEFORE
            // dropping MTP, since `has_mtp` is one of the two triggers.
            let hasMTP = weights.keys.contains { $0.hasPrefix("mtp.") || $0.contains(".mtp.") }
            let hasUnsanitizedConv = weights.contains { key, value in
                key.hasSuffix("conv1d.weight") && (value.shape.last ?? 1) != 1
            }
            let shouldShiftNorms = hasMTP || hasUnsanitizedConv

            // Text-only port: drop the vision tower and the (absent here) MTP
            // speculative head. Their weights have no module in
            // `Qwen35ForCausalLM`, so loading them would only waste memory
            // (and trip strict verify if it were ever enabled).
            for key in Array(weights.keys)
            where key.hasPrefix("vision_tower.") || key.hasPrefix("visual.")
                || key.hasPrefix("mtp.") || key.contains(".mtp.") {
                weights.removeValue(forKey: key)
            }

            // conv1d (out, in/groups, kernel) torch layout -> mlx (out, kernel,
            // in/groups). No-op when already `[.,k,1]` (mlx_vlm-format quants).
            let normSuffixes = [
                ".input_layernorm.weight", ".post_attention_layernorm.weight",
                "model.norm.weight", ".q_norm.weight", ".k_norm.weight",
            ]
            for (key, value) in weights {
                if key.hasSuffix("conv1d.weight") && (value.shape.last ?? 1) != 1 {
                    weights[key] = value.movedAxis(source: 2, destination: 1)
                }
                // qwen3_5 stores RMSNorm weight `w` where the effective scale is
                // `1 + w`; the torch checkpoint needs the shift baked in (mlx_vlm
                // already did this at conversion, hence the guard).
                if shouldShiftNorms, value.ndim == 1,
                    normSuffixes.contains(where: { key.hasSuffix($0) }) {
                    weights[key] = value + 1.0
                }
            }
        },
        strictVerify: true)

    // Per-layer cache kinds: GatedDeltaNet (linear) layers need the SSM
    // conv/recurrent-state cache; full-attention layers use a standard KV cache.
    let cacheSpec: [KVCacheKind] = (0 ..< config.numHiddenLayers).map {
        config.isLinearLayer($0) ? .ssm : .standard
    }

    return LoadedModel(
        module: model,
        numLayers: config.numHiddenLayers,
        family: "qwen3_5",
        forward: { tokens, caches in model(tokens, caches: caches) },
        multimodalForward: nil,
        vocabSize: config.vocabSize,
        cacheSpec: cacheSpec
    )
}

func loadQwen35MoE(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(Qwen35MoEConfig.self, from: configData)
    let weights = try qwen35MoETextWeights(loadWeightArrays(from: directory), config: config)
    func packing(for path: String) -> (groupSize: Int, bits: Int, mode: QuantizationMode)? {
        guard let q = config.quantization, weights[path + ".scales"] != nil else { return nil }
        let lookup = q.moduleOverrides[path] == nil ? "language_model." + path : path
        let effective = q.effective(for: lookup)
        return (effective.groupSize, effective.bits, mlxQuantizationMode(effective.mode))
    }
    let model = Qwen35ForCausalLM(config.text) { layer in
        Qwen35SparseMLP(config) { projection, input, output in
            if let (group, bits, mode) = packing(for: "model.layers.\(layer).mlp.switch_mlp." + projection) {
                return MoEQuantizedSwitchedLinear(inputDims: input, outputDims: output,
                                                 numExperts: config.numExperts, groupSize: group,
                                                 bits: bits, mode: mode)
            }
            return MoESwitchedLinear(weight: MLXArray.zeros([config.numExperts, output, input]))
        }
    }
    if config.quantization != nil {
        quantize(model: model) { path, _ in packing(for: path) }
    }
    try model.update(parameters: ModuleParameters.unflattened(weights.map { ($0.key, $0.value) }),
                     verify: [.allModelKeysSet, .shapeMismatch, .noUnusedKeys])
    return LoadedModel(
        module: model, numLayers: config.numHiddenLayers, family: "qwen3_5_moe",
        forward: { tokens, caches in model(tokens, caches: caches) },
        prefillForward: { tokens, caches in
            let hidden = model.model(tokens, caches: caches)
            return model.project(hidden[0..., (hidden.dim(1) - 1)..., 0...])
        },
        multimodalForward: nil, vocabSize: config.vocabSize,
        cacheSpec: (0 ..< config.numHiddenLayers).map { config.text.isLinearLayer($0) ? .ssm : .standard })
}

/// Prism ML's `prism_hadamard_qwen35` checkpoints (Ternary-Bonsai-2-27B): the
/// SAME Qwen3.5 hybrid decoder `loadQwen35` builds (`Qwen35ForCausalLM`
/// reused, not forked), but 402 of its weight matrices carry a blockwise
/// Hadamard rotation folded into their affine 2-bit/group-128 quantization -
/// see `PrismHadamardQwen35.swift` (`fwht`, `PrismPackedLinear`,
/// `PrismPackedEmbedding`, `PrismHadamardConfig`).
///
/// This deliberately does NOT go through `loadWeights`'s generic
/// `quantize(model:...)`: MLX's `quantize()` swaps `Linear`/`Embedding` for
/// `QuantizedLinear`/`QuantizedEmbedding`, which run a PLAIN quantized matmul
/// with no activation-side transform - exactly the "ordinary affine load
/// produces garbage" failure mode this family exists to avoid. Instead the
/// 402 manifest paths are individually replaced with `PrismPackedLinear`/
/// `PrismPackedEmbedding` (already carrying their real checkpoint tensors)
/// via `Module.update(modules:)` - the same mechanism `quantize()` itself
/// uses to swap `Linear` for `QuantizedLinear` - and the remaining (non-
/// packed) weights load through the ordinary `model.update(parameters:)`
/// path, applying the SAME conditional conv1d/RMSNorm sanitize `loadQwen35`
/// uses. Verified empirically against this pack's real tensors: both are
/// no-ops here (conv1d.weight already ships `[C,k,1]` and every RMSNorm
/// weight already centers near 1.0 - mlx-vlm format, not raw torch) - the
/// guard is kept so a future re-pack in torch layout does not load wrong.
///
/// TEXT-ONLY: the safetensors also carry a `vision_tower.*` weight set (333
/// tensors, `components.vision: true`), but none of them appear in the
/// Hadamard manifest. The pack's documented loader (`PACK-RUNTIME.md` /
/// config.json's `requires_runtime`) points at `runtime/artifact.py`, which
/// refuses this pack outright on its `schema_version == 1` gate - it does
/// not serve it text-only, it does not open it at all. The pack's OTHER
/// bundled loader, `runtime/vision_artifact.py`, does open it and builds a
/// VL model on the unrotated vision tower. Krill drops vision here by
/// choice - no VL runtime is wired to this pack - not because the pack or
/// its runtime are text-only; dropped by construction (only
/// `language_model.`-prefixed keys are read), mirroring `loadQwen35`'s
/// vision-tower drop for Ornith.
func loadPrismHadamardQwen35(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try PrismHadamardConfig(configData: configData, directory: directory)
    let model = Qwen35ForCausalLM(config.textConfig)

    // Strip `language_model.` -> `model.*` / `lm_head.*`. Anything without
    // the prefix (`vision_tower.*` - no `mtp.*` in this pack) has no module
    // in the text-only `Qwen35ForCausalLM` this loader drives, and is
    // dropped here rather than carried forward and rejected later.
    let prefix = "language_model."
    var flat: [String: MLXArray] = [:]
    for (key, value) in try loadWeightArrays(from: directory) where key.hasPrefix(prefix) {
        flat[String(key.dropFirst(prefix.count))] = value
    }

    // Substitute the 402 packed modules BEFORE the generic parameter load
    // below, so that load only has to cover the rest of the tree. Each
    // record's 3 tensors are consumed out of `flat` here so they are not
    // seen as "unused keys" by the strict verify on the second load. The
    // pack also carries a redundant per-tensor `<path>.signs` copy
    // (`artifact.py`'s own loader reads it); this loader sources signs from
    // `hadamard.json`'s width-keyed table instead (the task's ground-truth
    // contract), so that copy is dropped rather than left unmatched.
    var moduleUpdates: [(String, Module)] = []
    moduleUpdates.reserveCapacity(config.modules.count)
    for record in config.modules {
        guard let w = flat.removeValue(forKey: record.path + ".weight"),
            let s = flat.removeValue(forKey: record.path + ".scales"),
            let b = flat.removeValue(forKey: record.path + ".biases")
        else {
            throw ModelLoadError.invalidConfig("Missing packed tensors for \(record.path)")
        }
        flat.removeValue(forKey: record.path + ".signs")

        let packed: Module =
            if record.embedding {
                try makePrismPackedEmbedding(
                    path: record.path, block: record.block, weight: w, scales: s, biases: b,
                    signs: config.signs)
            } else {
                try makePrismPackedLinear(
                    path: record.path, block: record.block, weight: w, scales: s, biases: b,
                    signs: config.signs)
            }
        moduleUpdates.append((record.path, packed))
    }
    // `.noUnusedKeys` catches a manifest path that does not resolve to a real
    // child slot in `Qwen35ForCausalLM` - e.g. a typo, or the manifest
    // drifting from the module tree this loader builds. It does NOT catch
    // every failure mode: `PrismHadamardConfig` already rejects a malformed
    // `record.path` before this point (a non-numeric or out-of-range layer
    // index would otherwise crash or be silently dropped inside
    // `Module.update(modules:)`'s array/dictionary merge), but the count
    // check below is a second, independent layer of defense that costs
    // nothing and catches ANY cause of the same silent-drop shape, not just
    // the one that motivated it.
    try model.update(modules: ModuleChildren.unflattened(moduleUpdates), verify: [.noUnusedKeys])
    let packedCount = model.leafModules().flattened().filter {
        $0.1 is PrismPackedLinear || $0.1 is PrismPackedEmbedding
    }.count
    guard packedCount == config.modules.count else {
        throw ModelLoadError.invalidConfig(
            "Expected \(config.modules.count) packed modules after substitution, found \(packedCount) - "
            + "a manifest path did not resolve to the child slot it named")
    }

    // Same conditional sanitize loadQwen35 uses for conv1d layout / the
    // RMSNorm `+1.0` shift (see that function's doc comment) - both no-ops
    // for this checkpoint, per the empirical check above.
    let hasMTP = flat.keys.contains { $0.hasPrefix("mtp.") || $0.contains(".mtp.") }
    let hasUnsanitizedConv = flat.contains { key, value in
        key.hasSuffix("conv1d.weight") && (value.shape.last ?? 1) != 1
    }
    let shouldShiftNorms = hasMTP || hasUnsanitizedConv
    let normSuffixes = [
        ".input_layernorm.weight", ".post_attention_layernorm.weight",
        "model.norm.weight", ".q_norm.weight", ".k_norm.weight",
    ]
    for (key, value) in flat {
        if key.hasSuffix("conv1d.weight") && (value.shape.last ?? 1) != 1 {
            flat[key] = value.movedAxis(source: 2, destination: 1)
        }
        if shouldShiftNorms, value.ndim == 1, normSuffixes.contains(where: { key.hasSuffix($0) }) {
            flat[key] = value + 1.0
        }
    }

    let nested = ModuleParameters.unflattened(flat.map { ($0.key, $0.value) })
    // NOT `.allModelKeysSet`: the 402 packed submodules' own weight/scales/
    // biases were already set directly above via `update(modules:)`, so they
    // are legitimately absent from `flat`. `.shapeMismatch` + `.noUnusedKeys`
    // still catch a real loader bug in everything else.
    try model.update(parameters: nested, verify: [.shapeMismatch, .noUnusedKeys])

    // Per-layer cache kinds: GatedDeltaNet (linear) layers need the SSM
    // conv/recurrent-state cache; full-attention layers use a standard KV cache.
    let tc = config.textConfig
    let cacheSpec: [KVCacheKind] = (0 ..< tc.numHiddenLayers).map {
        tc.isLinearLayer($0) ? .ssm : .standard
    }

    return LoadedModel(
        module: model,
        numLayers: tc.numHiddenLayers,
        family: "prism_hadamard_qwen35",
        forward: { tokens, caches in model(tokens, caches: caches) },
        multimodalForward: nil,
        vocabSize: tc.vocabSize,
        cacheSpec: cacheSpec
    )
}

func loadMistral(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(MistralConfig.self, from: configData)
    let model = MistralForCausalLM(config)
    try loadWeights(into: model, from: directory, quantization: config.quantization)

    return LoadedModel(
        module: model,
        numLayers: config.numHiddenLayers,
        family: "mistral",
        forward: { tokens, caches in model(tokens, caches: caches as? [KVCache]) },
        prefillForward: { tokens, caches in
            model(tokens, caches: caches as? [KVCache], lastTokenOnly: true)
        },
        multimodalForward: nil,
        vocabSize: config.vocabSize
    )
}

func loadLFM3(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(LFM3Config.self, from: configData)
    let model = LFM3ForCausalLM(config)
    try loadWeights(
        into: model, from: directory, quantization: config.quantization, keyPrefix: "language_model.",
        tieWordEmbeddings: config.tieWordEmbeddings, strictVerify: true)
    return LoadedModel(
        module: model, numLayers: config.numHiddenLayers, family: "lfm3",
        forward: { tokens, caches in model(tokens, caches: caches) },
        prefillForward: { tokens, caches in model(tokens, caches: caches, lastTokenOnly: true) },
        vocabSize: config.vocabSize, cacheSpec: config.cacheSpec)
}

func loadGemma(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(GemmaConfig.self, from: configData)
    let model = GemmaForCausalLM(config)
    try loadWeights(into: model, from: directory, quantization: config.quantization)

    return LoadedModel(
        module: model,
        numLayers: config.numHiddenLayers,
        family: "gemma",
        forward: { tokens, caches in model(tokens, caches: caches as? [KVCache]) },
        prefillForward: { tokens, caches in
            model(tokens, caches: caches as? [KVCache], lastTokenOnly: true)
        },
        multimodalForward: nil,
        vocabSize: config.vocabSize
    )
}

func loadPhi(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(PhiConfig.self, from: configData)
    let model = PhiForCausalLM(config)
    // Phi-4-mini ties its output projection to the input embeddings (no
    // `lm_head.*` in the checkpoint); the flag skips the embed->lm_head copy
    // and the model produces logits from the shared embedding matrix.
    //
    // strictVerify catches the silent weight-drop that hid the original Phi
    // bug: the model declared separate q/k/v_proj while the checkpoint ships a
    // fused qkv_proj, so under lax verify the fused tensor was dropped and
    // attention ran at random init. With strict verify a future module/key
    // mismatch fails loudly at load instead of degenerating into garbage.
    try loadWeights(into: model, from: directory, quantization: config.quantization,
                    tieWordEmbeddings: config.tieWordEmbeddings, strictVerify: true)

    return LoadedModel(
        module: model,
        numLayers: config.numHiddenLayers,
        family: "phi",
        forward: { tokens, caches in model(tokens, caches: caches as? [KVCache]) },
        prefillForward: { tokens, caches in
            model(tokens, caches: caches as? [KVCache], lastTokenOnly: true)
        },
        multimodalForward: nil,
        vocabSize: config.vocabSize
    )
}

/// Per-layer KV cache spec for Gemma 4 (serial path): sliding-window layers
/// get a `RotatingKVCache` capped at the config window, so decode reads
/// O(window) KV instead of O(context) on 40 of 48 layers (the dominant term
/// in the long-context decode cliff). Full-attention layers keep full-history
/// caches (they ARE the model's long-range memory), and KV-shared placeholder
/// layers (e2b/e4b suffix; never written - they read the donor via
/// `sharedCache`) stay standard. Kill-switch for A/B and rollback:
/// `KRILL_ROTATING_KV=0` returns nil (uniform standard caches).
private func gemma4CacheSpec(config: Gemma4Config) -> [KVCacheKind]? {
    if ProcessInfo.processInfo.environment["KRILL_ROTATING_KV"] == "0" { return nil }
    guard config.slidingWindow > 1 else { return nil }
    return (0 ..< config.numHiddenLayers).map { i in
        if config.numKVSharedLayers > 0 && i >= config.firstKVSharedLayer {
            return .standard  // KV-shared placeholder, never written
        }
        return config.isFullAttention(layerIdx: i)
            ? .standard
            : .rotating(window: config.slidingWindow)
    }
}

/// True when the checkpoint ships `per_layer_model_projection` ALREADY quantized.
///
/// Gemma 4 checkpoints disagree here. Some export the PLE projection dense, which is
/// why the loader skips it when quantizing. But 4-bit community exports such as
/// `mlx-community/gemma-4-e2b-it-4bit` ship it packed - `.weight` as uint32 with a
/// companion `.scales`/`.biases` pair - and skipping it there left a dense `Linear`
/// holding a packed tensor: `[8960, 192]` where `[8960, 1536]` was expected (192 =
/// 1536 / 8 values per uint32). Because weights load with `verify: []`, the mismatch
/// was silent until the first matmul, which then trapped:
///
///     [matmul] Last dimension of first input with shape (1,N,1536) must match second
///     to last dimension of second input with shape (192,8960)
///
/// The presence of `.scales` is the reliable signal, so quantize the module exactly
/// when the checkpoint did.
private func checkpointQuantizesPLE(_ keys: some Collection<String>) -> Bool {
    keys.contains { $0.hasSuffix("per_layer_model_projection.scales") }
}

func loadGemma4(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(Gemma4Config.self, from: configData)

    // Parse image/audio token IDs from config
    let rawConfig = try JSONSerialization.jsonObject(with: configData) as? [String: Any]
    let imageTokenId = rawConfig?["image_token_id"] as? Int ?? 258880
    let audioTokenId = rawConfig?["audio_token_id"] as? Int ?? 258881
    let hasVisionConfig = rawConfig?["vision_config"] != nil
    // Use multimodal model if vision config is present
    if hasVisionConfig {
        let audioConfig = AudioConfig(from: rawConfig?["audio_config"] as? [String: Any])
        let model = Gemma4MultimodalModel(
            config, imageTokenId: imageTokenId, audioTokenId: audioTokenId,
            audioConfig: audioConfig)

        // Quantization: skip PLE projection and the non-LM towers; honor
        // per-module overrides (26B-A4B ships 4-bit experts + 8-bit dense
        // MLP + 8-bit router projection, encoded as per-module entries
        // in `config.quantization`). The closure-based form lets each
        // module land on its own (groupSize, bits, mode).
        //
        // Also skip the MoE experts (`experts.switch_glu.*`): each
        // `Gemma4QuantizedSwitchedLinear` already owns its quantized
        // parameter tensors at the right shape from
        // `Gemma4MoEExpertsHolder.init`, and MLX's `quantize` walks
        // leaf modules (Linear / Embedding). The switched linears are
        // not `Linear`, so without this skip the call would no-op on
        // them anyway -- the explicit `nil` makes the intent obvious
        // and saves the path-string match.
        // Load ALL weights — key structure matches module hierarchy directly.
        // This happens BEFORE `quantize` so the predicate can ask what the
        // checkpoint actually ships (see `checkpointQuantizesPLE`).
        var flatWeights = try loadWeightArrays(from: directory)
        let pleIsPacked = checkpointQuantizesPLE(flatWeights.keys)

        if let q = config.quantization {
            quantize(model: model) { path, _ in
                let isLangModel = path.contains("language_model.")
                // The norm is never a quantizable leaf; only the projection is
                // conditional, and only when the checkpoint packed it.
                let isPLE = (path.contains("per_layer_model_projection") && !pleIsPacked)
                    || path.contains("per_layer_projection_norm")
                let isEmbedProj = path.contains("embed_vision.embedding_projection") || path.contains("embed_audio.embedding_projection")
                let isMoEExpert = path.contains(".experts.switch_glu.")
                let shouldQuant = (isLangModel && !isPLE && !isMoEExpert) || isEmbedProj
                guard shouldQuant else { return nil }
                let eff = q.effective(for: path)
                return (eff.groupSize, eff.bits, mlxQuantizationMode(eff.mode))
            }
        }

        // Strip "model." prefix if present (some checkpoints use it)
        var cleaned: [String: MLXArray] = [:]
        for (key, value) in flatWeights {
            if key.hasPrefix("model.") && !key.hasPrefix("model.embed_tokens") {
                cleaned[String(key.dropFirst("model.".count))] = value
            } else {
                cleaned[key] = value
            }
        }
        flatWeights = cleaned

        // The 26B-A4B checkpoint ships its experts as stacked tensors
        // under `experts.switch_glu.{gate_proj,up_proj,down_proj}.*`.
        // The module hierarchy now mirrors that shape exactly via
        // `Gemma4MoEExpertsHolder.switchGLU` -- no unpacking required.
        // (The original implementation rewrote those keys into
        // per-expert `.experts.{e}.{proj}.{field}` form to match an
        // older `[Gemma4MoEExpert]` array module; that path had a
        // per-layer host sync that dominated decode and is gone.)

        // Tied embeddings: Gemma4 uses embed_tokens.as_linear() as the LM head.
        // No separate lm_head weights needed — the model reuses embed_tokens directly.

        // Audio conv weights ship in mlx-vlm/MLX channel-last layout already:
        // Conv2d `subsample_conv_projection.*.conv.weight` is
        // [C_out, kH, kW, C_in] (e.g. [128,3,3,1], [32,3,3,128]) and the
        // depthwise `lconv1d.depthwise_conv1d.weight` is
        // [C_out, kW, C_in/groups] ([1024,5,1]) — exactly what MLXNN.Conv2d
        // and MLX.conv1d expect. No transpose (a prior PyTorch-layout
        // transpose here corrupted these; it was dormant because the audio
        // tower was never instantiated).

        let tuples = flatWeights.map { ($0.key, $0.value) }
        let nested = ModuleParameters.unflattened(tuples)
        try model.update(parameters: nested, verify: [])

        return LoadedModel(
            module: model,
            numLayers: config.numHiddenLayers,
            family: "gemma4",
            forward: { tokens, caches in model(tokens, caches: caches) },
            // Text-only prefill on the multimodal model goes through
            // the text-only overload (no image / audio), which
            // accepts the same `lastTokenOnly` flag the Gemma 4 LM
            // grew below.
            prefillForward: { tokens, caches in
                model(tokens, caches: caches, lastTokenOnly: true)
            },
            multimodalForward: { tokens, caches, imageEmb, audioMel, audioMask, mediaHash in
                model(tokens, caches: caches,
                      pixelValues: imageEmb,
                      audioMel: audioMel, audioValidMask: audioMask,
                      mediaHash: mediaHash)
            },
            multimodalPrefillForward: { tokens, caches, imageEmb, audioMel, audioMask, mediaHash in
                // Multimodal prefill returns logits at the last
                // position only - the engine samples one token from
                // them, so the slice is bit exact and skips the
                // per-position vocab matmul over the L-1 unused
                // rows (Gemma 4 vocab is 262 144). The KV cache is
                // filled inside `languageModel(...)` before the head,
                // so the cache state is identical to the un-sliced
                // path.
                model(tokens, caches: caches,
                      pixelValues: imageEmb,
                      audioMel: audioMel, audioValidMask: audioMask,
                      mediaHash: mediaHash,
                      lastTokenOnly: true)
            },
            // Batched ragged-decode (Stage B/C) for ALL Gemma 4 text paths
            // (e2b/e4b/12b dense AND 26B-A4B MoE). The MoE branch reuses the
            // same Gemma4Block.moeForward the prefill drives - it is token-count
            // (N=B*L) parametric, so the SwitchGLU gather_qmm dispatch runs
            // unchanged at N=R (follow-up #8 Stage C3, proven on Qwen3 MoE).
            batchedDecodeForward: { tokens, caches, mask, rowOffsets in
                model.batchedDecode(tokens, caches: caches, mask: mask, rowOffsets: rowOffsets)
            },
            // int8 batched decode (Stage C4): the same Gemma4 batchedDecode
            // accepts a stacked [QuantizedKVCache] - the attention dequantizes
            // per element and the per-row RoPE / left-pad mask apply unchanged.
            batchedDecodeForwardQuantized: { tokens, caches, mask, rowOffsets in
                model.batchedDecode(tokens, caches: caches, mask: mask, rowOffsets: rowOffsets)
            },
            batchedDecodeForwardWindowed: { tokens, caches, mask, slidingMask, rowOffsets in
                model.batchedDecode(tokens, caches: caches, mask: mask,
                                    rowOffsets: rowOffsets, slidingMask: slidingMask)
            },
            vocabSize: config.vocabSize,
            cacheSpec: gemma4CacheSpec(config: config)
        )
    }

    // Fallback: text-only Gemma4 (no vision_config in checkpoint)
    let model = Gemma4ForCausalLM(config)

    // Loaded before `quantize` so the predicate can see whether this checkpoint
    // packed the PLE projection (see `checkpointQuantizesPLE`).
    var flatWeights = try loadWeightArrays(from: directory)
    let pleIsPacked = checkpointQuantizesPLE(flatWeights.keys)

    if let q = config.quantization {
        quantize(model: model) { path, _ in
            // Skip PLE in the text-only path too. After `language_model.`
            // is stripped from the weight keys, the model's module path
            // is e.g. `model.layers.0.mlp.gate_proj`; override keys in
            // `q` may still carry the `language_model.` prefix from the
            // raw checkpoint config. Look up the de-prefixed path first
            // (this is what the multimodal path also sees because that
            // path does not strip the prefix); if no override exists
            // there, try the prefixed form so 26B-A4B's `language_model.
            // model.layers.0.mlp.gate_proj` override still binds when
            // the same checkpoint is loaded text-only.
            if (path.contains("per_layer_model_projection") && !pleIsPacked)
                || path.contains("per_layer_projection_norm") { return nil }
            let eff: (groupSize: Int, bits: Int, mode: String)
            if q.moduleOverrides[path] != nil {
                eff = q.effective(for: path)
            } else if q.moduleOverrides["language_model." + path] != nil {
                eff = q.effective(for: "language_model." + path)
            } else {
                eff = (q.groupSize, q.bits, q.mode)
            }
            return (eff.groupSize, eff.bits, mlxQuantizationMode(eff.mode))
        }
    }

    var stripped: [String: MLXArray] = [:]
    for (key, value) in flatWeights {
        if key.hasPrefix("language_model.") {
            stripped[String(key.dropFirst("language_model.".count))] = value
        }
    }
    if !stripped.isEmpty { flatWeights = stripped }

    // Tied embeddings: Gemma4 uses embed_tokens.as_linear() as the LM head.
    // The MoE experts (when present) match the in-checkpoint
    // `experts.switch_glu.*` shape directly; no key rewrite needed.

    let tuples = flatWeights.map { ($0.key, $0.value) }
    let nested = ModuleParameters.unflattened(tuples)
    try model.update(parameters: nested, verify: [])

    return LoadedModel(
        module: model,
        numLayers: config.numHiddenLayers,
        family: "gemma4",
        forward: { tokens, caches in model(tokens, caches: caches) },
        prefillForward: { tokens, caches in
            model(tokens, caches: caches, lastTokenOnly: true)
        },
        multimodalForward: nil,
        // Batched ragged-decode (Stage B/C) for all Gemma 4 text paths (dense
        // and MoE). See the multimodal branch for the MoE rationale.
        batchedDecodeForward: { tokens, caches, mask, rowOffsets in
            model.batchedDecode(tokens, caches: caches, mask: mask, rowOffsets: rowOffsets)
        },
        // int8 batched decode (Stage C4): see the multimodal branch.
        batchedDecodeForwardQuantized: { tokens, caches, mask, rowOffsets in
            model.batchedDecode(tokens, caches: caches, mask: mask, rowOffsets: rowOffsets)
        },
        batchedDecodeForwardWindowed: { tokens, caches, mask, slidingMask, rowOffsets in
            model.batchedDecode(tokens, caches: caches, mask: mask,
                                rowOffsets: rowOffsets, slidingMask: slidingMask)
        },
        vocabSize: config.vocabSize,
        cacheSpec: gemma4CacheSpec(config: config)
    )
}

/// Gemma 4 12B "unified" (encoder-free multimodal). The text decoder is the
/// same dense Gemma 4 backbone (`Gemma4Config` parses it from the nested
/// `text_config`); the media front-ends are the two thin encoder-free
/// projectors built by `Gemma4UnifiedModel`. Weight keys map directly onto
/// the module hierarchy (`language_model.model.*`, `vision_embedder.*`,
/// `embed_vision.*`, `embed_audio.*`).
func loadGemma4Unified(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(Gemma4Config.self, from: configData)

    let rawConfig = try JSONSerialization.jsonObject(with: configData) as? [String: Any]
    let imageTokenId = rawConfig?["image_token_id"] as? Int ?? 258880
    let audioTokenId = rawConfig?["audio_token_id"] as? Int ?? 258881
    let visionConfig = Gemma4UnifiedVisionConfig(
        from: rawConfig?["vision_config"] as? [String: Any])
    let audioConfig = Gemma4UnifiedAudioConfig(
        from: rawConfig?["audio_config"] as? [String: Any])

    let model = Gemma4UnifiedModel(
        config, visionConfig: visionConfig, audioConfig: audioConfig,
        imageTokenId: imageTokenId, audioTokenId: audioTokenId)

    // The LM, the vision `patch_dense`, and both media
    // `embedding_projection`s ship quantized; the LayerNorms and the
    // `pos_embedding` table do not (and `quantize` only touches
    // Linear/Embedding leaves, so those are skipped regardless).
    if let q = config.quantization {
        quantize(model: model) { path, _ in
            let isLangModel = path.contains("language_model.")
            let isPatchDense = path.contains("vision_embedder.patch_dense")
            let isEmbedProj = path.contains("embed_vision.embedding_projection")
                || path.contains("embed_audio.embedding_projection")
            guard isLangModel || isPatchDense || isEmbedProj else { return nil }
            let eff = q.effective(for: path)
            return (eff.groupSize, eff.bits, mlxQuantizationMode(eff.mode))
        }
    }

    var flatWeights = try loadWeightArrays(from: directory)
    var cleaned: [String: MLXArray] = [:]
    for (key, value) in flatWeights {
        // Tied embeddings: the LM head reuses `embed_tokens`, so a separate
        // `lm_head.weight` (if shipped) is dropped. Rotary inv_freq buffers
        // are derived at runtime.
        if key.hasPrefix("lm_head.") { continue }
        if key.contains("rotary_emb.inv_freq") { continue }
        cleaned[key] = value
    }
    flatWeights = cleaned

    let tuples = flatWeights.map { ($0.key, $0.value) }
    let nested = ModuleParameters.unflattened(tuples)
    try model.update(parameters: nested, verify: [])

    let patchDim = visionConfig.patchDim

    return LoadedModel(
        module: model,
        numLayers: config.numHiddenLayers,
        family: "gemma4_unified",
        forward: { tokens, caches in model(tokens, caches: caches) },
        prefillForward: { tokens, caches in
            model(tokens, caches: caches, lastTokenOnly: true)
        },
        // multimodalForward seam packing (gemma4-unified only): the image
        // slot carries `[1, N, patchDim+2]` (raw patches ++ (x, y) grid
        // positions); the audio slot carries raw `[1, N, audioSamplesPerToken]`
        // frames; the mask slot is unused. The unified vision front-end needs
        // per-patch positions, which the single-MLXArray seam cannot pass
        // separately, so they ride along and are split back out here.
        multimodalForward: { tokens, caches, packedImage, audioFeats, _, hash in
            let (pixels, posIds) = Gemma4UnifiedModel.unpackImage(
                packedImage, patchDim: patchDim)
            return model(tokens, caches: caches,
                         pixelValues: pixels, imagePositionIds: posIds,
                         audioFeatures: audioFeats, mediaHash: hash)
        },
        multimodalPrefillForward: { tokens, caches, packedImage, audioFeats, _, hash in
            let (pixels, posIds) = Gemma4UnifiedModel.unpackImage(
                packedImage, patchDim: patchDim)
            return model(tokens, caches: caches,
                         pixelValues: pixels, imagePositionIds: posIds,
                         audioFeatures: audioFeats, mediaHash: hash, lastTokenOnly: true)
        },
        batchedDecodeForward: { tokens, caches, mask, rowOffsets in
            model.batchedDecode(tokens, caches: caches, mask: mask, rowOffsets: rowOffsets)
        },
        batchedDecodeForwardQuantized: { tokens, caches, mask, rowOffsets in
            model.batchedDecode(tokens, caches: caches, mask: mask, rowOffsets: rowOffsets)
        },
        batchedDecodeForwardWindowed: { tokens, caches, mask, slidingMask, rowOffsets in
            model.batchedDecode(tokens, caches: caches, mask: mask,
                                rowOffsets: rowOffsets, slidingMask: slidingMask)
        },
        vocabSize: config.vocabSize,
        cacheSpec: gemma4CacheSpec(config: config)
    )
}

func loadLaguna(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(LagunaConfig.self, from: configData)
    let weights = try lagunaWeightKeys(loadWeightArrays(from: directory), config: config)
    let quantizedPaths = Set(weights.keys.compactMap { key in
        key.hasSuffix(".scales") ? String(key.dropLast(".scales".count)) : nil
    })
    if config.quantization == nil, !quantizedPaths.isEmpty {
        throw ModelLoadError.invalidConfig("Laguna packed weights require a quantization config")
    }
    func quantization(_ path: String) -> (groupSize: Int, bits: Int, mode: QuantizationMode)? {
        guard quantizedPaths.contains(path), let q = config.quantization else { return nil }
        let lookup = q.moduleOverrides[path] == nil ? "language_model." + path : path
        let format = q.effective(for: lookup)
        return (format.groupSize, format.bits, mlxQuantizationMode(format.mode))
    }

    let model = LagunaForCausalLM(config, quantization: quantization)
    quantize(model: model, filter: { path, _ in quantization(path) })
    try model.update(parameters: ModuleParameters.unflattened(weights.map { ($0.key, $0.value) }),
                     verify: [.allModelKeysSet, .shapeMismatch, .noUnusedKeys])
    return LoadedModel(
        module: model, numLayers: config.numHiddenLayers, family: "laguna",
        forward: { model($0, caches: $1) },
        prefillForward: { model($0, caches: $1, lastTokenOnly: true) },
        vocabSize: config.vocabSize, cacheSpec: config.cacheSpec)
}

private func lagunaWeightKeys(
    _ flat: [String: MLXArray], config: LagunaConfig
) throws -> [String: MLXArray] {
    let wrapper = "language_model."
    var weights: [String: MLXArray] = [:]
    for (key, value) in flat {
        let path = key.hasPrefix(wrapper) ? String(key.dropFirst(wrapper.count)) : key
        guard weights.updateValue(value, forKey: path) == nil else {
            throw ModelLoadError.invalidConfig("Duplicate Laguna weight \(path)")
        }
    }
    if config.tieWordEmbeddings { weights.removeValue(forKey: "lm_head.weight") }

    for layer in config.mlpTypes.indices where config.mlpTypes[layer] == .sparse {
        let mlp = "model.layers.\(layer).mlp"
        if let gate = weights.removeValue(forKey: mlp + ".gate.weight") {
            weights[mlp + ".gate.proj.weight"] = gate
        }
        if let bias = weights.removeValue(forKey: mlp + ".experts.e_score_correction_bias") {
            weights[mlp + ".gate.e_score_correction_bias"] = bias
        }
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            for suffix in ["weight", "scales", "biases"] {
                let field = "\(proj).\(suffix)"
                guard weights["\(mlp).experts.0.\(field)"] != nil else { continue }
                let experts = try (0 ..< config.numExperts).map { index in
                    let key = "\(mlp).experts.\(index).\(field)"
                    guard let value = weights.removeValue(forKey: key) else {
                        throw ModelLoadError.invalidConfig("Missing Laguna weight \(key)")
                    }
                    return value
                }
                guard experts.allSatisfy({ $0.shape == experts[0].shape && $0.dtype == experts[0].dtype }) else {
                    throw ModelLoadError.invalidConfig("Inconsistent Laguna expert tensors for \(mlp).\(field)")
                }
                weights["\(mlp).switch_mlp.\(field)"] = stacked(experts)
            }
        }
    }
    return weights
}

func loadQwen3MoE(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(Qwen3MoEConfig.self, from: configData)
    let model = Qwen3MoEForCausalLM(config)
    // No key rewrite: the mlx-community checkpoint ships its experts as
    // stacked `mlp.switch_mlp.{gate_proj,up_proj,down_proj}.*` tensors,
    // and the module hierarchy now mirrors that shape directly via
    // `Qwen3MoESparseMLP.switchMLP` (a `Qwen3SwitchGLU` of stacked
    // `Qwen3QuantizedSwitchedLinear`s), dispatched in a single
    // `gatherQuantizedMM` per projection. The earlier path unpacked
    // those keys into per-expert `mlp.experts.{e}.*` form to feed a
    // Swift `for` loop with a per-layer host sync; that stall dominated
    // decode and is gone (mirrors Gemma 4's PR #82 rewrite). The router
    // `mlp.gate` stays a `Linear` and is quantized by `loadWeights`'
    // quantize pass (8-bit per the checkpoint's per-module override);
    // the switched linears are not `Linear`, so that pass skips them and
    // they load their quantized parameters directly.
    try loadWeights(
        into: model, from: directory,
        quantization: config.quantization,
        tieWordEmbeddings: config.tieWordEmbeddings,
        strictVerify: true)

    // `family` returned here must round-trip through
    // `ModelFamily(rawValue:)` so that `InferenceEngine.capabilities`
    // can look up the declared capability set, and so that the tool
    // template selector picks the right format. We return "moe" so
    // the capability lookup hits `.moe` cleanly; the tool format
    // adapter maps `.moe` to `.qwen` (the only native MoE today is
    // Qwen 3 MoE, which uses the Qwen chat / tool template).
    return LoadedModel(
        module: model,
        numLayers: config.numHiddenLayers,
        family: "moe",
        forward: { tokens, caches in model(tokens, caches: caches as? [KVCache]) },
        prefillForward: { tokens, caches in
            model(tokens, caches: caches as? [KVCache], lastTokenOnly: true)
        },
        multimodalForward: nil,
        // Batched ragged-decode (Stage C3): attention is the proven
        // QwenAttention per-row RoPE path and the sparse MoE MLP is N-parametric
        // (same dispatch as prefill, at N=R), so batching reuses both unchanged.
        batchedDecodeForward: { tokens, caches, mask, rowOffsets in
            model.batchedDecode(tokens, caches: caches, mask: mask, rowOffsets: rowOffsets)
        },
        vocabSize: config.vocabSize
    )
}

func loadMellum(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(MellumConfig.self, from: configData)
    try config.validate()
    var weights = try loadWeightArrays(from: directory)
    if config.tieWordEmbeddings { weights.removeValue(forKey: "lm_head.weight") }
    for layer in 0 ..< config.numHiddenLayers {
        let mlp = "model.layers.\(layer).mlp"
        for projection in ["gate_proj", "up_proj", "down_proj"] {
            guard weights["\(mlp).experts.0.\(projection).weight"] != nil else { continue }
            let key = "\(mlp).switch_mlp.\(projection).weight"
            let experts = (0 ..< config.numExperts).compactMap {
                weights.removeValue(forKey: "\(mlp).experts.\($0).\(projection).weight")
            }
            guard weights[key] == nil, experts.count == config.numExperts,
                  experts.dropFirst().allSatisfy({ $0.shape == experts[0].shape }) else {
                throw ModelLoadError.invalidConfig("Invalid Mellum expert weights for \(key)")
            }
            weights[key] = stacked(experts)
        }
    }
    func packing(_ path: String) -> (Int, Int, QuantizationMode)? {
        guard weights[path + ".scales"] != nil, let q = config.quantization else { return nil }
        let effective = q.effective(for: path)
        return (effective.groupSize, effective.bits, mlxQuantizationMode(effective.mode))
    }
    let model = MellumForCausalLM(config) { layer, projection, input, output in
        if let (group, bits, mode) = packing("model.layers.\(layer).mlp.switch_mlp." + projection) {
            return MoEQuantizedSwitchedLinear(inputDims: input, outputDims: output,
                                             numExperts: config.numExperts, groupSize: group,
                                             bits: bits, mode: mode)
        }
        return MoESwitchedLinear(weight: MLXArray.zeros([config.numExperts, output, input]))
    }
    quantize(model: model) { path, _ in packing(path) }
    try model.update(
        parameters: ModuleParameters.unflattened(weights.map { ($0.key, $0.value) }),
        verify: [.allModelKeysSet, .shapeMismatch, .noUnusedKeys])
    return LoadedModel(
        module: model, numLayers: config.numHiddenLayers, family: "mellum",
        forward: { tokens, caches in model(tokens, caches: caches) },
        prefillForward: { tokens, caches in model(tokens, caches: caches, lastTokenOnly: true) },
        vocabSize: config.vocabSize, cacheSpec: config.cacheSpec)
}

func loadMixtral(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(MixtralConfig.self, from: configData)
    let model = MixtralForCausalLM(config)
    // No key rewrite: mlx-community Mixtral checkpoints ship their experts
    // as stacked `block_sparse_moe.switch_mlp.{gate_proj,up_proj,down_proj}.*`
    // tensors (the original HF `block_sparse_moe.experts.{e}.w1/w2/w3` are
    // sanitized into that layout at convert time), and the module hierarchy
    // mirrors it directly via `MixtralSparseMLP.switchMLP`. The router
    // `block_sparse_moe.gate` stays a `Linear` and is quantized by
    // `loadWeights`' quantize pass; the switched linears are not `Linear`,
    // so that pass skips them and they load their packed parameters directly.
    try loadWeights(
        into: model, from: directory,
        quantization: config.quantization,
        strictVerify: true)

    return LoadedModel(
        module: model,
        numLayers: config.numHiddenLayers,
        family: "moe",
        forward: { tokens, caches in model(tokens, caches: caches as? [KVCache]) },
        prefillForward: { tokens, caches in
            model(tokens, caches: caches as? [KVCache], lastTokenOnly: true)
        },
        multimodalForward: nil,
        batchedDecodeForward: { tokens, caches, mask, rowOffsets in
            model.batchedDecode(tokens, caches: caches, mask: mask, rowOffsets: rowOffsets)
        },
        vocabSize: config.vocabSize
    )
}

func loadQwen2MoE(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(Qwen2MoEConfig.self, from: configData)
    let model = Qwen2MoEForCausalLM(config)
    // mlx-community Qwen2-MoE checkpoints ship the routed experts as stacked
    // `mlp.switch_mlp.{gate_proj,up_proj,down_proj}.*` tensors, which bind
    // directly to `Qwen2MoESparseMLP.switchMLP`. The router `mlp.gate`, the
    // dense `mlp.shared_expert` projections, and `mlp.shared_expert_gate`
    // stay `Linear` and are quantized by `loadWeights`' quantize pass; the
    // switched linears are born quantized and load their packed parameters
    // directly. No key rewrite needed.
    try loadWeights(
        into: model, from: directory,
        quantization: config.quantization,
        tieWordEmbeddings: config.tieWordEmbeddings,
        strictVerify: true)

    return LoadedModel(
        module: model,
        numLayers: config.numHiddenLayers,
        family: "moe",
        forward: { tokens, caches in model(tokens, caches: caches as? [KVCache]) },
        prefillForward: { tokens, caches in
            model(tokens, caches: caches as? [KVCache], lastTokenOnly: true)
        },
        multimodalForward: nil,
        batchedDecodeForward: { tokens, caches, mask, rowOffsets in
            model.batchedDecode(tokens, caches: caches, mask: mask, rowOffsets: rowOffsets)
        },
        vocabSize: config.vocabSize
    )
}

func loadOLMoE(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(OLMoEConfig.self, from: configData)
    let model = OLMoEForCausalLM(config)
    // mlx-community OLMoE checkpoints ship the experts as stacked
    // `mlp.switch_mlp.{gate_proj,up_proj,down_proj}.*` tensors (mlx-lm's
    // sanitize stacks any per-expert `mlp.experts.{e}.*` at convert time),
    // binding directly to `OLMoESparseMLP.switchMLP`. The router `mlp.gate`
    // and the attention/embedding Linears are quantized by `loadWeights`'
    // quantize pass; the switched linears are born quantized.
    try loadWeights(
        into: model, from: directory,
        quantization: config.quantization,
        tieWordEmbeddings: config.tieWordEmbeddings,
        strictVerify: true)

    return LoadedModel(
        module: model,
        numLayers: config.numHiddenLayers,
        family: "moe",
        forward: { tokens, caches in model(tokens, caches: caches as? [KVCache]) },
        prefillForward: { tokens, caches in
            model(tokens, caches: caches as? [KVCache], lastTokenOnly: true)
        },
        multimodalForward: nil,
        batchedDecodeForward: { tokens, caches, mask, rowOffsets in
            model.batchedDecode(tokens, caches: caches, mask: mask, rowOffsets: rowOffsets)
        },
        vocabSize: config.vocabSize
    )
}

func loadGlm4MoeLite(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(Glm4MoeLiteConfig.self, from: configData)
    guard let quantization = config.quantization, quantization.mode == "affine" else {
        throw ModelLoadError.unsupportedArchitecture(
            "GLM-4.7-Flash requires an affine-quantized MLX checkpoint such as glm-4.7-flash")
    }
    let model = DeepSeekForCausalLM(config.backbone)
    try loadWeights(
        into: model, from: directory, quantization: quantization,
        keyRewrite: config.discardPredictionLayers, strictVerify: true)
    return LoadedModel(
        module: model,
        numLayers: config.numHiddenLayers,
        family: Glm4MoeLiteConfig.modelType,
        forward: { tokens, caches in model(tokens, caches: caches as? [KVCache]) },
        prefillForward: { tokens, caches in
            model(tokens, caches: caches as? [KVCache], lastTokenOnly: true)
        },
        multimodalForward: nil,
        vocabSize: config.vocabSize)
}

func loadDeepSeek(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(DeepSeekConfig.self, from: configData)
    // DeepSeek-V2 / V2-Lite use the `kv_b_proj` MLA expansion; V3 (and V3.2)
    // use the absorbed `embed_q` / unembed_out per-head linears + a latent KV
    // cache. `DeepSeekDecoderLayer` builds the right attention per
    // `config.usesAbsorbedMLA`; both share the YaRN RoPE, shared expert,
    // dense-layer prefix, and (for V3) the `noaux_tc` sigmoid group gate. The
    // 671B real V3 is RAM-blocked on a small host, but the runtime + synthetic
    // logit parity (`tools/verify_deepseek_parity.py <dir> v3`) run here.
    let model = DeepSeekForCausalLM(config)
    // mlx-community DeepSeek checkpoints ship the routed experts as stacked
    // `mlp.switch_mlp.{gate_proj,up_proj,down_proj}.*` tensors (mlx-lm's
    // sanitize stacks per-expert `mlp.experts.{e}.*` at convert time), and
    // the MLA / shared-expert / dense Linears match by name. The MoE gate
    // (`mlp.gate.weight` + `e_score_correction_bias`) is a raw parameter,
    // not a Linear, so the quantize pass leaves it unquantized (matching
    // mlx-lm's MoEGate). No key rewrite needed.
    try loadWeights(
        into: model, from: directory,
        quantization: config.quantization,
        strictVerify: true)

    // The DeepSeek manifest family is `.deepseek` (dense chat routing), so
    // return that family for the capability / tool-template lookup; the
    // server reaches this loader through the dense engine, not the `.moe`
    // bridge dispatch.
    return LoadedModel(
        module: model,
        numLayers: config.numHiddenLayers,
        family: "deepseek",
        forward: { tokens, caches in model(tokens, caches: caches as? [KVCache]) },
        prefillForward: { tokens, caches in
            model(tokens, caches: caches as? [KVCache], lastTokenOnly: true)
        },
        multimodalForward: nil,
        batchedDecodeForward: { tokens, caches, mask, rowOffsets in
            model.batchedDecode(tokens, caches: caches, mask: mask, rowOffsets: rowOffsets)
        },
        vocabSize: config.vocabSize
    )
}

/// Unlimited-OCR (DeepSeek-OCR) — TEXT-ONLY native load. The checkpoint nests
/// its DeepSeek-MoE language backbone under `language_config` (standard
/// attention, `use_mla:false`) and ships the SAM/CLIP vision towers + projector
/// alongside it in one safetensors. Until the DeepEncoder vision port lands we
/// build only the `DeepSeekForCausalLM` language model and drop the vision /
/// projector / glue tensors before the strict-verify update (so language
/// coverage is still verified, but the unported vision keys don't trip
/// `.noUnusedKeys`).
func loadUnlimitedOCR(configData: Data, directory: URL) throws -> LoadedModel {
    guard let top = try JSONSerialization.jsonObject(with: configData) as? [String: Any],
          let lang = top["language_config"] as? [String: Any] else {
        throw ModelLoadError.invalidConfig(
            "unlimited-ocr: config.json has no `language_config` block")
    }
    let langData = try JSONSerialization.data(withJSONObject: lang)
    let config = try JSONDecoder().decode(DeepSeekConfig.self, from: langData)

    // 1. Language backbone (DeepSeek-MoE, nvfp4 experts + 8-bit non-expert
    //    overrides resolved at load). Drop the vision/glue tensors so strict
    //    verify only sees the language keys.
    let lm = DeepSeekForCausalLM(config)
    let visionPrefixes = ["model.sam_model.", "model.vision_model.", "model.projector."]
    let visionExact: Set<String> = ["model.image_newline", "model.view_seperator"]
    try loadWeights(
        into: lm, from: directory,
        quantization: config.quantization,
        keyRewrite: { weights in
            for key in Array(weights.keys)
            where visionPrefixes.contains(where: key.hasPrefix) || visionExact.contains(key) {
                weights.removeValue(forKey: key)
            }
        },
        strictVerify: true)

    // 2. Vision DeepEncoder. The ship checkpoint stores the SAM/CLIP Linears as
    //    8-bit affine and the Conv2d kernels already in MLX layout (the
    //    conversion tool transposed them + dropped CLIP's bypassed
    //    patch_embedding), so quantize the encoder's Linears to 8-bit and bind
    //    the pre-quantized tensors directly (the Conv2d weights bind raw).
    let enc = DeepEncoder()
    var visionWeights: [String: MLXArray] = [:]
    var imageNewline = MLXArray.zeros([config.hiddenSize])
    var viewSeparator = MLXArray.zeros([config.hiddenSize])
    let shards = try FileManager.default.contentsOfDirectory(atPath: directory.path)
        .filter { $0.hasSuffix(".safetensors") }
    var visionQuantized = false
    for shard in shards {
        for (key, value) in try MLX.loadArrays(url: directory.appendingPathComponent(shard)) {
            if key == "model.image_newline" { imageNewline = value.asType(.float32); continue }
            if key == "model.view_seperator" { viewSeparator = value.asType(.float32); continue }
            guard visionPrefixes.contains(where: key.hasPrefix) else { continue }
            if key.hasSuffix(".scales") { visionQuantized = true }
            visionWeights[String(key.dropFirst("model.".count))] = value
        }
    }
    // The DeepEncoder ships either bf16 (OCR-fidelity default) or 8-bit affine
    // Linears. Quantize the encoder's Linears ONLY when the checkpoint carries
    // vision `.scales` (8-bit); a bf16 tower binds raw. The CLIP
    // `position_embedding` is an Embedding read raw, so the quant pass is
    // restricted to `Linear` (the tool likewise leaves it unquantized).
    if visionQuantized {
        quantize(model: enc, groupSize: 64, bits: 8, mode: .affine) { _, module in
            module is Linear
        }
    }
    try enc.update(
        parameters: ModuleParameters.unflattened(visionWeights.map { ($0.key, $0.value) }),
        verify: [.allModelKeysSet, .shapeMismatch, .noUnusedKeys])
    eval(enc)

    // 3. Multimodal forward: embed tokens, run the vision tower, assemble the
    //    base-view token grid (image_newline columns + view_seperator), splice
    //    at the `<image>` block, decode from the spliced embeddings. Text-only
    //    turns (no pixels) run straight through the LM.
    let newline = imageNewline
    let sep = viewSeparator
    func splice(
        _ tokens: MLXArray, _ caches: [KVCacheProtocol]?, _ pixels: MLXArray?,
        lastTokenOnly: Bool
    ) -> MLXArray {
        guard let pixels else {
            return lm(tokens, caches: caches as? [KVCache], lastTokenOnly: lastTokenOnly)
        }
        let embeds = lm.embedTokens(tokens).asType(.float32)
        let vis = enc(image: pixels).asType(.float32)
        let assembled = assembleBaseViewTokens(
            features: vis, imageNewline: newline, viewSeparator: sep)
        let spliced = UnlimitedOCR.spliceBaseView(embeds: embeds, vision: assembled, tokens: tokens)
        return lm(inputsEmbeds: spliced, caches: caches as? [KVCache], lastTokenOnly: lastTokenOnly)
    }

    return LoadedModel(
        module: lm,
        numLayers: config.numHiddenLayers,
        family: "unlimited_ocr",
        forward: { tokens, caches in lm(tokens, caches: caches as? [KVCache]) },
        prefillForward: { tokens, caches in
            lm(tokens, caches: caches as? [KVCache], lastTokenOnly: true)
        },
        multimodalForward: { tokens, caches, pixels, _, _, _ in
            splice(tokens, caches, pixels, lastTokenOnly: false)
        },
        multimodalPrefillForward: { tokens, caches, pixels, _, _, _ in
            splice(tokens, caches, pixels, lastTokenOnly: true)
        },
        vocabSize: config.vocabSize
    )
}

func loadGLM(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(GLMConfig.self, from: configData)
    let model = GLMForCausalLM(config)
    try loadWeights(into: model, from: directory, quantization: config.quantization)

    return LoadedModel(
        module: model,
        numLayers: config.numHiddenLayers,
        family: "glm",
        forward: { tokens, caches in model(tokens, caches: caches as? [KVCache]) },
        prefillForward: { tokens, caches in
            model(tokens, caches: caches as? [KVCache], lastTokenOnly: true)
        },
        multimodalForward: nil,
        vocabSize: config.vocabSize
    )
}

/// GLM-4-0414 / GLM-Z1 (`Glm4ForCausalLM`, model_type "glm4"). Native Swift+MLX
/// runtime in `Glm4Model.swift` - distinct from the legacy ChatGLM `loadGLM`
/// above (separate q/k/v/o, sandwich norm, partial RoPE, fused gate_up).
func loadGlm4(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(Glm4Config.self, from: configData)
    let model = Glm4ForCausalLM(config)
    try loadWeights(into: model, from: directory, quantization: config.quantization)

    return LoadedModel(
        module: model,
        numLayers: config.numHiddenLayers,
        family: "glm4",
        forward: { tokens, caches in model(tokens, caches: caches as? [KVCache]) },
        prefillForward: { tokens, caches in
            model(tokens, caches: caches as? [KVCache], lastTokenOnly: true)
        },
        multimodalForward: nil,
        vocabSize: config.vocabSize
    )
}

/// Nanbeige 4.2 (`NanbeigeForCausalLM`, model_type "nanbeige"). Native Swift+MLX
/// looped-transformer runtime in `NanbeigeModel.swift`.
///
/// `numLayers` reports `numLoops * numHiddenLayers` (44 for Nanbeige4.2-3B, not
/// 22): the engine sizes its KV cache array from this field, and the looped
/// forward indexes `caches[loop * layerCount + i]`. Reporting 22 here would make
/// the second loop index past the end of the array.
func loadNanbeige(configData: Data, directory: URL) throws -> LoadedModel {
    let config = try JSONDecoder().decode(NanbeigeConfig.self, from: configData)
    try config.validate()
    let model = NanbeigeForCausalLM(config)
    // Strict: a looped model reuses one weight set across every loop, so a
    // silently-dropped or mis-shaped tensor degrades all `num_loops` passes and
    // surfaces only as bad text. Fail at load with the offending key instead.
    try loadWeights(
        into: model, from: directory, quantization: config.quantization,
        strictVerify: true)

    return LoadedModel(
        module: model,
        numLayers: model.cacheCount,
        family: "nanbeige",
        forward: { tokens, caches in model(tokens, caches: caches as? [KVCache]) },
        prefillForward: { tokens, caches in
            model(tokens, caches: caches as? [KVCache], lastTokenOnly: true)
        },
        multimodalForward: nil,
        vocabSize: config.vocabSize
    )
}

// MARK: - Errors

public enum ModelLoadError: Error, CustomStringConvertible {
    case invalidConfig(String)
    case unsupportedArchitecture(String)
    /// A WS7 specialized model type (ASR / TTS / diffusion / video /
    /// OCR) with no native runtime in this build. See
    /// `SpecializedModelType` / `detectSpecializedModelType`.
    case specializedModelUnsupported(String)

    public var description: String {
        switch self {
        case .invalidConfig(let msg): return "Invalid config: \(msg)"
        case .unsupportedArchitecture(let arch): return "Unsupported architecture: \(arch)"
        case .specializedModelUnsupported(let msg): return "Unsupported model type: \(msg)"
        }
    }
}
