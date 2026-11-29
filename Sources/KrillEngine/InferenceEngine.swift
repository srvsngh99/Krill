import Foundation
import os
import MLX
import KrillCore
import KrillCache
import KrillTokenizer
import KrillSampler
import KrillGrammar
import KrillRegistry
#if canImport(CoreGraphics) && canImport(ImageIO)
import CoreGraphics
import ImageIO
#endif

/// Orchestrates model loading, tokenization, and the prefill + decode loop.
///
/// The engine owns the model, tokenizer, and sampler. It provides a streaming
/// generation interface via AsyncStream<TokenEvent>.
/// Supports all model families: Llama, Qwen, Mistral, Gemma, Phi.
///
/// Performance features wired in:
/// - Prefix cache: skips prefill for cached token prefixes (TTFT <100ms)
/// - Speculative decoding: draft model proposes K tokens per step (1.5-3x decode)
public final class InferenceEngine: @unchecked Sendable {
    private var loadedModel: LoadedModel?
    private var tokenizer: KrillTokenizer?
    private var modelDirectory: URL
    /// Memoized `contextWindow`; cleared whenever a different model is loaded.
    private var cachedContextWindow: Int?

    /// Prefix cache for reusing KV state across requests.
    public let prefixCache: PrefixCache

    /// Optional speculative decoder (loaded separately via loadDraftModel).
    private var specDecoder: SpeculativeDecoder?

    /// Grammar-constrained decoding caches (parity plan §8). All guarded by
    /// `jsonMaskLock`. The per-model token-piece table (every vocab id decoded
    /// to its string) is decoded once and shared by every mask. `cachedJSONMask`
    /// is the Stage A any-JSON-value mask; `cachedSchemaMask` memoizes the most
    /// recent Stage B schema mask keyed by (schema string, stop set) so a
    /// repeated schema request does not recompile/rebuild.
    private var cachedPieces: [String]?
    private var cachedJSONMask: JSONTokenMask?
    private var cachedSchemaMask: (schema: String, mask: any GrammarLogitMask)?
    /// Memoized most-recent COMPACT (no-whitespace) schema mask for forced tool
    /// calls, keyed by (schema, stop set).
    private var cachedCompactSchemaMask: (schema: String, mask: any GrammarLogitMask)?
    /// Memoized most-recent Stage C regex mask, keyed by (pattern, stop set).
    private var cachedRegexMask: (pattern: String, mask: any GrammarLogitMask)?
    /// Memoized most-recent Stage D CFG mask, keyed by (grammar, stop set).
    private var cachedCFGMask: (grammar: String, mask: any GrammarLogitMask)?
    /// Memoized tool-name mask. The offered tool set is stable across an agent
    /// run, so this hits on every turn after the first.
    private var cachedToolNameMask:
        (sentinels: [String], names: [String], mask: any GrammarLogitMask)?
    private let jsonMaskLock = NSLock()

    /// Display name of the loaded draft model (alias or directory name).
    /// Nil when no draft is loaded.
    public private(set) var draftModelName: String?

    /// When true, requests default to `useSpeculative: true` once a draft
    /// model is loaded. Set by `loadDraftModel()`. Generates that explicitly
    /// pass `useSpeculative: false` still skip the spec path (used by tests
    /// and by paths that must match a non-spec reference).
    private var autoUseSpec: Bool = false

    /// When true, greedy requests default to **n-gram (prompt-lookup)**
    /// speculative decode (no draft model - the draft is matched from the
    /// context). **Default ON**, and it now governs BOTH paths:
    /// - Single stream: a per-generation stall monitor (`NgramProposer.stalled`)
    ///   hands off to the plain pipeline decode loop the moment the lookup stops
    ///   paying off.
    /// - Concurrent batcher: each epoch chooses the spec round only while a
    ///   majority of its (all-greedy) rows are still drafting productively, and
    ///   otherwise falls back to the byte-exact overlap pipeline
    ///   (`ContinuousBatcher.epochUsesSpec`). So non-echo concurrent traffic
    ///   keeps the overlap win, while echo-heavy traffic keeps the ~1.85x win.
    /// Disable both with `KRILL_NGRAM_SPEC=0` / config `ngram_spec = false`. A
    /// loaded draft model takes precedence; an explicit `useNgramSpeculative:
    /// false` opts out per single-stream request.
    private var autoUseNgram: Bool = {
        guard let v = ProcessInfo.processInfo.environment["KRILL_NGRAM_SPEC"] else { return true }
        return !(v == "0" || v.lowercased() == "false" || v.lowercased() == "off")
    }()

    /// True while a model swap is in progress. Checked by server to return 503.
    private let _isSwapping = OSAllocatedUnfairLock(initialState: false)
    public var isSwapping: Bool { _isSwapping.withLock { $0 } }

    /// The detected model family (nil if not loaded).
    public var family: String? { loadedModel?.family }

    /// True when the loaded model's chat template opens a reasoning block, so
    /// output tokens are spent thinking before anything visible is emitted.
    /// Callers budgeting `maxTokens` must allow headroom for BOTH the hidden
    /// chain and the answer. False when no model is loaded.
    public var emitsReasoningBlock: Bool { tokenizer?.emitsReasoningBlock ?? false }

    /// Internal access for the Stage B batched decoder (BatchedDecode.swift),
    /// which lives in a separate file and so cannot see the `private` stored
    /// model/tokenizer directly.
    var loadedModelForBatching: LoadedModel? { loadedModel }
    var tokenizerEOS: Int? { tokenizer?.eosTokenId }
    /// Tokenize raw text for the Stage B batched-decode tests.
    func encodeForBatchTest(_ text: String) -> [Int]? { tokenizer?.encode(text) }

    /// The exact bytes a generated token represents, for the OpenAI
    /// `logprobs.content[].bytes` field (docs/LOGPROBS_PLAN.md §4.2). `nil`
    /// when no model is loaded (never happens on a real logprobs request,
    /// which requires a loaded model to have generated the token at all).
    public func rawTokenBytes(for tokenId: Int) -> [UInt8]? { tokenizer?.rawTokenBytes(for: tokenId) }
    /// Best-effort, possibly-lossy display string for `rawTokenBytes(for:)`'s
    /// bytes (U+FFFD where the bytes are not valid UTF-8 alone). Server-side
    /// helper so response builders never need direct tokenizer access.
    public func lossyTokenString(bytes: [UInt8]) -> String {
        tokenizer?.lossyTokenString(bytes: bytes) ?? String(decoding: bytes, as: UTF8.self)
    }
    /// True for a structural/special token whose `decodeForOutput` is always
    /// `""` by design (Gemma media markers, `TokenizerWrapper.
    /// outputSuppressedTokenIDs`) - as opposed to a token that merely
    /// decodes to `""` because it is one piece of a multi-byte character
    /// (byte-fallback, partial UTF-8). `LogprobsAggregator`
    /// (docs/LOGPROBS_PLAN.md finding #1) uses this to distinguish "never
    /// gets an entry" from "empty text now, but still part of the visible
    /// answer and must be attributed."
    public func isOutputSuppressedToken(_ tokenId: Int) -> Bool {
        tokenizer?.outputSuppressedTokenIDs.contains(tokenId) ?? false
    }

    /// Raw prompt token ids for `/v1/completions` `echo`/usage accounting
    /// (docs/LOGPROBS_PLAN.md Phase 3, §3.2): plain `tokenizer.encode`, no
    /// chat template - matching the RAW prompt string the client sent, not
    /// whatever `generate(prompt:)` internally wraps it into for the actual
    /// completion (see `echoPromptLogprobs` below for why that split is
    /// deliberate). Cheap - tokenization only, no forward pass - so it is
    /// safe to call even when the request does not want logprobs at all
    /// (e.g. `echo: true, logprobs: absent`, or `max_tokens: 0` usage
    /// counting).
    public func promptTokenIds(_ prompt: String) -> [Int] {
        tokenizer?.encode(prompt) ?? []
    }

    /// Chunk width for `echoPromptLogprobs`' per-position log-softmax, capped
    /// well below the model's own `prefillChunkSize` (which can be as large
    /// as 2048): unlike normal prefill (which only ever needs the LAST
    /// position's logits per chunk, via `prefillForward`), echo needs a
    /// float32 log-softmax over EVERY position in the chunk, so its
    /// `[chunk, vocab]` working set is `chunk`x bigger. 512 keeps that under
    /// ~550MB even at Gemma 4's 262144-entry vocab, on a machine that may
    /// already be under memory pressure from other jobs.
    public static let echoLogprobsChunkSize = 512

    /// Phase 3 (docs/LOGPROBS_PLAN.md §3.2/§5.4): raw per-position logprobs
    /// for EVERY prompt token, for legacy `/v1/completions` `echo` +
    /// `logprobs`. This is an ECHO-ONLY path, entirely separate from
    /// `generate(messages:)`'s prefill:
    ///  - It tokenizes the RAW prompt string the client sent with NO chat
    ///    template (`tokenizer.encode`, the same as `promptTokenIds` above) -
    ///    Krill's `/v1/completions` already always wraps the prompt into one
    ///    chat-template user turn for the actual COMPLETION (a pre-existing,
    ///    unrelated behavior `runGenerate(prompt:)` retains unchanged); echo's
    ///    prompt tokens/logprobs are scored against the prompt AS SENT,
    ///    matching both the legacy completions API's historical
    ///    no-chat-wrapping behavior and this repo's own `mlx_lm` parity oracle
    ///    (a full-sequence forward over the same token ids, no template).
    ///  - It always does a full, uncached forward: a fresh, request-scoped
    ///    `KVCache` that is never looked up in or stored into the shared
    ///    `PrefixCache` (§5.4 option (a) - "bypass the prefix cache entirely").
    ///    Chunked (`echoLogprobsChunkSize`) so a long prompt's per-position
    ///    log-softmax is never materialized as one `[promptLen, vocab]`
    ///    matrix - only one `[chunk, vocab]` slice at a time, discarded
    ///    between chunks.
    ///  - It never touches `Sampler.sample`/`sampleArray`/`sampleWithLogprobs`
    ///    or any decode-loop state, so the plain decode path (and every other
    ///    request) is provably byte-for-byte unaffected by this method's
    ///    existence.
    ///
    /// - Returns: `nil` when no model is loaded. Otherwise `(tokenIds,
    ///   tokenStrings, infos)`, all the same length as `tokenIds`.
    ///   `infos[0]` is `nil` when there is truly no preceding context to
    ///   score the first REPORTED token against - OpenAI's documented
    ///   convention. `infos[i]` for `i > 0` scores `tokenIds[i]` given
    ///   `tokenIds[0..<i]`, computed from the model's raw (pre-sampling)
    ///   logits, identically to every other logprob this repo reports (§4.1).
    ///
    ///   One wrinkle `tokenIds`/`tokenStrings` handle so callers don't have
    ///   to: `tokenizer.encode` prepends a leading BOS token (needed to feed
    ///   the model correctly) that is NOT literal text the client sent - its
    ///   `decodeForOutput` can be a non-empty string like
    ///   `"<|begin_of_text|>"`, which would break the
    ///   "concatenating `tokens` reproduces the returned `text`" invariant
    ///   `/v1/completions`' response shape promises. A leading BOS is
    ///   therefore STRIPPED from the returned arrays (though it is still fed
    ///   to the model as hidden context, so the new first entry's logprob -
    ///   if any - is a REAL, meaningfully-conditioned value scored against
    ///   that BOS, not forced to `nil`; only a prompt with no preceding
    ///   context at all, BOS or otherwise, gets a `nil` first entry).
    ///
    /// - Parameter chunkSize: overrides `echoLogprobsChunkSize` (512). An
    ///   internal knob for tests only (`EchoChunkingTests`) — production
    ///   callers never pass it, so they get the real default. Exists so the
    ///   chunk-boundary arithmetic (a chunk's last position scoring the
    ///   FIRST token of the next chunk; the final chunk's one-fewer
    ///   `scoreCount`; the running KV offset across chunks) can be exercised
    ///   at small, deliberately-awkward chunk sizes against a real prompt
    ///   without needing a multi-thousand-token real one.
    public func echoPromptLogprobs(
        prompt: String, topLogprobs: Int, chunkSize: Int = InferenceEngine.echoLogprobsChunkSize
    ) -> (tokenIds: [Int], tokenStrings: [String], infos: [TokenLogprobInfo?])? {
        guard let loadedModel, let tokenizer else { return nil }
        let tokenIds = tokenizer.encode(prompt)
        let tokenStrings = tokenIds.map { tokenizer.decodeForOutput(token: $0) }
        // Drop a leading BOS from what gets REPORTED (see the doc comment
        // above) - `dropLeadingBOS` slices it off `tokenIds`/`tokenStrings`/
        // `infos` uniformly right before every return in this function.
        let hasLeadingBOS = tokenIds.first == tokenizer.bosTokenId && tokenIds.count > 1
        func dropLeadingBOS<T>(_ arr: [T]) -> [T] { hasLeadingBOS ? Array(arr.dropFirst()) : arr }

        guard tokenIds.count > 1 else {
            // A single-token (or empty) prompt has no position with a known
            // "next" token to score - the one token present (if any) is the
            // first, which is always null per the convention above.
            return (tokenIds, tokenStrings, tokenIds.isEmpty ? [] : [nil])
        }

        let caches: [KVCacheProtocol] = makeKVCaches(
            spec: loadedModel.cacheSpec, numLayers: loadedModel.numLayers)
        let infos = chunkedPromptLogprobs(
            tokenIds: tokenIds, caches: caches, chunkSize: chunkSize,
            topLogprobs: topLogprobs, forward: loadedModel.forward)
        return (dropLeadingBOS(tokenIds), dropLeadingBOS(tokenStrings), dropLeadingBOS(infos))
    }

    /// The loaded model's directory name (useful for display/status).
    public var modelName: String? { isLoaded ? modelDirectory.lastPathComponent : nil }

    /// Filesystem path to the loaded model directory.
    /// Returns nil if no model is currently loaded.
    public var modelDirectoryPath: String? { isLoaded ? modelDirectory.path : nil }

    /// The loaded model's context window in tokens, or 0 when it cannot be
    /// determined. Read from `config.json`'s `max_position_embeddings`, falling
    /// back to the text sub-config that multimodal checkpoints place it under.
    ///
    /// This is what makes a derived token budget possible: the real ceiling on
    /// a reply is the context window minus the prompt, not a constant.
    public var contextWindow: Int {
        guard isLoaded else { return 0 }
        if let cached = cachedContextWindow { return cached }
        let value = Self.contextWindow(modelDirectory: modelDirectory)
        cachedContextWindow = value
        return value
    }

    static func contextWindow(modelDirectory: URL) -> Int {
        let url = modelDirectory.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: url),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return 0 }
        if let n = json["max_position_embeddings"] as? Int, n > 0 { return n }
        // Multimodal checkpoints place the language model's limit one level down.
        for key in ["text_config", "llm_config", "language_config"] {
            if let sub = json[key] as? [String: Any],
               let n = sub["max_position_embeddings"] as? Int, n > 0 {
                return n
            }
        }
        return 0
    }

    /// The loaded model's declared capability set. Combines the family's
    /// static registry entry (`ModelCapabilities.capabilities(for:)`)
    /// with checkpoint-level facts that only the loader knows (e.g. a
    /// `gemma4_text` checkpoint declares family=gemma4 but ships no
    /// `vision_config`, so vision/audio must be revoked).
    public var capabilities: Set<Capability> {
        guard let loaded = loadedModel,
              let family = ModelFamily(rawValue: loaded.family) else {
            return []
        }
        var caps = ModelCapabilities.capabilities(for: family)
        // Multimodal capabilities also require the checkpoint to carry
        // the corresponding sub-config: a text-only Gemma 4 dump has
        // `multimodalForward == nil` and must NOT advertise vision or
        // audio even though its family does in general. This keeps
        // server pre-generation media gating honest.
        if loaded.multimodalForward == nil {
            caps.remove(.visionInput)
            caps.remove(.audioInput)
        }
        return caps
    }

    /// Whether the loaded model can natively handle image input via the
    /// engine. Sourced from `capabilities.contains(.visionInput)`.
    public var supportsNativeImage: Bool {
        capabilities.contains(.visionInput)
    }

    /// Whether the loaded model accepts MORE THAN ONE image in a single request.
    /// mllama (Llama-3.2-Vision) attends each `<|image|>` token to its own image
    /// via the sparse cross-attention mask, so it serves interleaved multi-image
    /// prompts; the other VLM runtimes are single-image and the server caps them
    /// at one. Gated on a vision-capable mllama model being loaded.
    public var supportsMultiImage: Bool {
        guard supportsNativeImage, let loaded = loadedModel else { return false }
        return loaded.family == "llama_vision"
    }

    /// Whether the loaded model can handle audio input. Audio runs
    /// exclusively on the native Swift+MLX USM path (the mlx-vlm bridge
    /// was retired in WS6 Step 4 after native was validated and
    /// benchmarked faster than Ollama; see
    /// `docs/NATIVE_GEMMA4_AUDIO_PLAN.md`). Sourced from
    /// `capabilities.contains(.audioInput)`.
    public var supportsAudio: Bool {
        capabilities.contains(.audioInput)
    }

    /// True when the loaded model can run audio. Audio is always native now;
    /// this is exactly `supportsAudio`. Retained as stable API for the CLI
    /// and server, which gate audio acceptance on it.
    public var canUseNativeAudio: Bool { supportsAudio }

    /// A generation stream that surfaces a hard pre-generation failure (e.g.
    /// native audio decode error) so it is **never swallowed**. The message
    /// is a NON-terminal content event followed by a SEPARATE terminal
    /// event: consumers that break on `isEnd` before reading `text` (CLI,
    /// non-streaming server loops) still receive the message in the prior
    /// event, and streaming consumers emit it as a content chunk before the
    /// final chunk. (PR #21 rereview P1b.)
    static func mediaErrorStream(
        _ message: String
    ) -> (stream: AsyncStream<TokenEvent>, stats: @Sendable () -> GenerationStats?) {
        let stream = AsyncStream<TokenEvent> { continuation in
            continuation.yield(TokenEvent(
                tokenId: 0, text: message, elapsed: 0, isEnd: false))
            continuation.yield(TokenEvent(
                tokenId: 0, text: "", elapsed: 0, isEnd: true))
            continuation.finish()
        }
        return (stream, { nil })
    }

    /// Model identifier for cache keying.
    private var modelId: String { modelDirectory.lastPathComponent }

    /// The set of token ids that terminate generation. Reads
    /// `generation_config.json`'s `eos_token_id` (scalar or array) from the
    /// model directory and unions it with the tokenizer's single EOS so
    /// multi-stop models (e.g. Gemma 4: `[1, 106, 50]`) halt correctly
    /// instead of leaking `<end_of_turn>`. Falls back to just the tokenizer
    /// EOS if the file is absent or unparseable.
    static func stopTokenIds(modelDirectory: URL, tokenizerEOS: Int) -> Set<Int> {
        var ids: Set<Int> = [tokenizerEOS]
        // `generation_config.json` is authoritative when present; `config.json`
        // is the fallback. Phi-4-mini ships no generation_config and its
        // tokenizer EOS is `<|endoftext|>` (199999), but its chat turns end on
        // `<|end|>` (200020) - declared only in config.json's `eos_token_id`.
        // Without unioning that the assistant never halts and runs on into a
        // hallucinated next turn.
        for file in ["generation_config.json", "config.json"] {
            let url = modelDirectory.appendingPathComponent(file)
            if let data = try? Data(contentsOf: url),
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let eos = obj["eos_token_id"] {
                if let single = eos as? Int {
                    ids.insert(single)
                } else if let many = eos as? [Int] {
                    ids.formUnion(many)
                }
            }
        }
        return ids
    }

    /// Timestamp when the model was loaded (nil if not loaded).
    public private(set) var loadedAt: Date?

    /// KV cache dtype: "fp16" (default) or "int8" (quantized). Read from arg or
    /// `KRILL_KV_CACHE_DTYPE` env var.
    private let kvCacheDtype: String

    /// Max query tokens per prefill forward. MLX's SDPA has no flash prefill
    /// kernel - it materializes the full `[heads, L, L]` bf16 score matrix for
    /// any query length > 1. That buffer grows quadratically and crosses MLX's
    /// 14.3GB single-buffer limit around L ~ 21k tokens (16 heads x L^2 x 2B), so
    /// a single forward over a long prompt hard-OOMs past there on a 24GB box;
    /// below that it still spikes peak memory (e.g. ~8.6GB of scores alone at
    /// 16k) and pressures swap. Forwarding the prompt in query-chunks of this
    /// size bounds the scores to `[heads, chunk, L]` while the shared KV cache
    /// accumulates exactly as in one pass. Default 2048 (scores ~2GB at 32k ctx,
    /// well under the limit to ~50k+); lower it via `KRILL_PREFILL_CHUNK` for
    /// even longer contexts, or set 0 to disable chunking. Read once at init.
    private let prefillChunkSize: Int

    /// Continuous batched-decode driver (follow-up #8, Stage C1). Lazily
    /// created on the first eligible `submitBatched` call against the current
    /// model and torn down on `unload()`, so a model swap never decodes against
    /// a stale model's captured forward closures. Guarded by `batcherLock`.
    private var continuousBatcher: ContinuousBatcher?
    private let batcherLock = NSLock()

    public init(modelDirectory: URL, prefixCache: PrefixCache? = nil,
                kvCacheDtype: String? = nil, prefillChunkSize: Int? = nil) {
        self.modelDirectory = modelDirectory
        self.cachedContextWindow = nil
        self.prefixCache = prefixCache ?? PrefixCache()
        if let dtype = kvCacheDtype {
            self.kvCacheDtype = dtype
        } else {
            self.kvCacheDtype = ProcessInfo.processInfo.environment["KRILL_KV_CACHE_DTYPE"] ?? "fp16"
        }
        if let n = prefillChunkSize, n >= 0 {
            self.prefillChunkSize = n
        } else if let raw = ProcessInfo.processInfo.environment["KRILL_PREFILL_CHUNK"],
                  let n = Int(raw), n >= 0 {
            self.prefillChunkSize = n
        } else {
            self.prefillChunkSize = 2048
        }
    }

    /// Whether this engine is configured to use int8 quantized KV cache.
    public var usesQuantizedKVCache: Bool { kvCacheDtype == "int8" }

    /// Load the model and tokenizer from disk.
    /// Auto-detects model family from config.json.
    public func load() async throws {
        let loaded = try loadModel(from: modelDirectory)
        self.loadedModel = loaded
        self.tokenizer = try await KrillTokenizer(from: modelDirectory)
        self.loadedAt = Date()
    }

    /// Run a tiny dry forward to pre-warm compile caches, kernel
    /// JIT, and lazy graph state so the first user request does not
    /// pay the one-time costs. Honors `KRILL_SKIP_WARMUP=1` to opt
    /// out (CI / cold-startup sensitive use). Safe to call after
    /// `load()` on any family - the call returns silently if the
    /// model is not loaded yet, and any error is swallowed (warmup
    /// is best-effort by design; an unrelated failure here must not
    /// block the server from accepting real requests).
    ///
    /// What this actually pre-warms:
    /// - `MLX.compile` block-forward caches that PR #48 builds
    ///   lazily on first call. For VL families, this means the 32
    ///   vision-block compiled forwards; for text-only families,
    ///   the JIT-compiled fused SwiGLU + any future text-block
    ///   compile slots.
    /// - The custom Metal kernel binaries (fused SwiGLU JIT).
    /// - Tokenizer / weight access page-cache.
    ///
    /// Behaviour is family-aware: VL models warm with a tiny
    /// synthetic image so the vision tower's compile cache fills;
    /// other families warm with text only. Cost is well under one
    /// second on the families this build ships.
    public func warmup() async {
        if let v = ProcessInfo.processInfo.environment["KRILL_SKIP_WARMUP"],
           !v.isEmpty, v != "0", v.lowercased() != "false" {
            return
        }
        guard loadedModel != nil, tokenizer != nil else { return }
        let messages: [[String: String]] = [
            ["role": "user", "content": "Warmup."],
        ]
        // For vision-capable families, attach a tiny synthetic gray
        // PNG so the vision tower's MLX.compile cache fills here
        // instead of on the user's first image request. The data is
        // discarded with the stream. Best effort: a platform without
        // CoreGraphics (or any PNG-encoding failure) just falls
        // through to a text-only warmup.
        var imageData: Data? = nil
        if supportsNativeImage {
            imageData = Self.warmupImagePNG()
        }
        let (stream, _) = generate(
            messages: messages, params: .greedy, maxTokens: 1,
            usePrefixCache: false, imageData: imageData)
        for await event in stream {
            if event.isEnd { break }
        }
    }

    /// Build a tiny solid-gray 224x224 PNG for the VL warmup. The
    /// content does not matter - only the shape does, since warmup
    /// is purely about pre-compiling the vision tower. Returns nil
    /// on platforms without CoreGraphics or on encoder failure.
    private static func warmupImagePNG() -> Data? {
        #if canImport(CoreGraphics) && canImport(ImageIO)
        let w = 224, h = 224
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: nil, width: w, height: h, bitsPerComponent: 8,
            bytesPerRow: w * 4, space: cs,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else { return nil }
        ctx.setFillColor(CGColor(red: 0.5, green: 0.5, blue: 0.5, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
        guard let image = ctx.makeImage() else { return nil }
        let out = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(
            out, "public.png" as CFString, 1, nil)
        else { return nil }
        CGImageDestinationAddImage(dest, image, nil)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return out as Data
        #else
        return nil
        #endif
    }

    /// Swap the current model for a new one at the given directory.
    /// Loads the new model first — if loading fails, the previous model remains active.
    public func swap(modelDirectory newDir: URL) async throws {
        _isSwapping.withLock { $0 = true }

        let newModel: LoadedModel
        let newTokenizer: KrillTokenizer
        do {
            // Load new model into temporaries before touching current state.
            newModel = try loadModel(from: newDir)
            newTokenizer = try await KrillTokenizer(from: newDir)
        } catch {
            // Failed before any state changed - clear the lock and
            // rethrow. The previous model remains active.
            _isSwapping.withLock { $0 = false }
            throw error
        }

        // Success — now swap atomically.
        unload()
        self.modelDirectory = newDir
        self.cachedContextWindow = nil
        self.loadedModel = newModel
        self.tokenizer = newTokenizer
        self.loadedAt = Date()
        // Release the swap lock BEFORE warmup so the server can
        // accept requests on the new model while warmup runs.
        // Warmup is a pre-compile / pre-JIT optimization, not a
        // correctness requirement; new requests routed through
        // the same compile-on-demand path naturally elide the
        // remaining warmup work.
        _isSwapping.withLock { $0 = false }
        await warmup()
    }

    /// Load a draft model for speculative decoding. Once loaded, subsequent
    /// `generate()` calls will use the spec path by default (greedy-only;
    /// the engine falls back to standard decode for non-greedy / penalized
    /// requests).
    ///
    /// - Parameter draftDirectory: Path to the draft model weights
    public func loadDraftModel(from draftDirectory: URL) throws {
        guard let targetModel = loadedModel else {
            throw EngineError.modelNotLoaded
        }
        let draft = try loadModel(from: draftDirectory)
        self.specDecoder = SpeculativeDecoder(
            targetModel: targetModel,
            draftModel: draft
        )
        self.draftModelName = draftDirectory.lastPathComponent
        self.autoUseSpec = true
    }

    /// Check if the model is loaded and ready.
    public var isLoaded: Bool {
        loadedModel != nil && tokenizer != nil
    }

    /// Whether speculative decoding is available.
    public var hasSpeculativeDecoding: Bool {
        specDecoder != nil
    }

    /// Toggle the auto-spec opt-in. When false, even with a draft loaded,
    /// `generate()` will not use spec unless the caller explicitly passes
    /// `useSpeculative: true`. Used by parity tests that need a non-spec
    /// reference output from the same engine instance.
    public func setAutoUseSpec(_ enabled: Bool) {
        self.autoUseSpec = enabled && specDecoder != nil
    }

    /// True if the engine will currently take the spec path on a greedy,
    /// non-penalized, fp16-cache request.
    public var willUseSpeculativeByDefault: Bool { autoUseSpec }

    /// Toggle the n-gram (prompt-lookup) speculative default. No draft model is
    /// required — the proposer matches against the running context. Used by the
    /// load-adaptive scheduler and by parity tests.
    ///
    /// Note: the continuous batcher captures `specEnabled` from this flag when
    /// it is first constructed (lazily, on the first `submitBatched`). Flipping
    /// this *after* the batcher exists only affects the single-stream path; the
    /// already-built batcher keeps its cached value for its lifetime. This is
    /// fine for the env/startup path (`KRILL_NGRAM_SPEC` / `serve --ngram-spec`
    /// set the flag before any request arrives) — set it before serving to
    /// govern the batched path.
    public func setNgramSpec(_ enabled: Bool) {
        self.autoUseNgram = enabled
    }

    /// True if the engine will take the n-gram speculative path by default on a
    /// greedy, non-penalized, fp16-cache request (and no draft model loaded).
    public var willUseNgramByDefault: Bool { autoUseNgram }

    /// Prepend `<|image|>` and/or `<|audio|>` placeholder runs to the first
    /// user message's content. The vision encoder produces N soft tokens, so
    /// we insert N copies of `<|image|>` for `injectEmbeddings` to fill.
    /// Returns messages unchanged when no media is provided.
    func injectMediaPlaceholders(
        into messages: [[String: String]],
        imageData: Data?,
        audioData: Data?,
        audioTokenCount: Int = 1,
        wrapGemma4Markers: Bool = false
    ) -> [[String: String]] {
        guard imageData != nil || audioData != nil else { return messages }
        let prefix = Self.mediaPlaceholderPrefix(
            imageTokenCount: imageData.map { computeImageTokenCount(imageData: $0) },
            audioTokenCount: audioData != nil ? max(1, audioTokenCount) : nil,
            wrapGemma4Markers: wrapGemma4Markers)
        var result = messages
        if let firstUserIndex = result.firstIndex(where: { $0["role"] == "user" }) {
            let existing = result[firstUserIndex]["content"] ?? ""
            result[firstUserIndex]["content"] = prefix + existing
        } else {
            result.append(["role": "user", "content": prefix])
        }
        return result
    }

    // Gemma media placeholder/marker token strings. These are the literal
    // `content` forms of the checkpoint's added_tokens, NOT the prose names:
    // they round-trip through the Gemma tokenizer to the ids below (verified
    // live, and gated by Gemma4UnifiedLiveDiag.testMediaMarkerTokenIds when a
    // model is present).
    static let gemma4ImageSoftToken = "<|image|>"   // 258880
    static let gemma4AudioSoftToken = "<|audio|>"   // 258881
    static let gemma4BeginImage = "<|image>"        // 255999 (<start_of_image>)
    static let gemma4EndImage = "<image|>"          // 258882 (<end_of_image>)
    static let gemma4BeginAudio = "<|audio>"        // 256000 (<start_of_audio>)
    static let gemma4EndAudio = "<audio|>"          // 258883 (<end_of_audio>)

    /// Build the media-placeholder prefix string spliced ahead of the first
    /// user turn. Pure (no I/O) so it is unit-testable without a tokenizer.
    ///
    /// `wrapGemma4Markers` wraps each soft-token run in the begin/end markers
    /// the model was trained with (`<start_of_image>` ... `<end_of_image>`,
    /// likewise audio). The encoder-free Gemma 4 12B "unified" SKU REQUIRES
    /// them - without the markers the soft tokens are not demarcated and the
    /// model misreads the media (verified: a red image is reported as "white"
    /// with a bare run, correct with the markers). It is scoped to that family
    /// only (false here) so the e2b/e4b bare-run behavior is unchanged.
    static func mediaPlaceholderPrefix(
        imageTokenCount: Int?,
        audioTokenCount: Int?,
        wrapGemma4Markers: Bool
    ) -> String {
        let boi = wrapGemma4Markers ? gemma4BeginImage : ""
        let eoi = wrapGemma4Markers ? gemma4EndImage : ""
        let boa = wrapGemma4Markers ? gemma4BeginAudio : ""
        let eoa = wrapGemma4Markers ? gemma4EndAudio : ""
        var prefix = ""
        if let n = imageTokenCount, n > 0 {
            prefix += boi + String(repeating: gemma4ImageSoftToken, count: n) + eoi
        }
        if let n = audioTokenCount, n > 0 {
            prefix += boa + String(repeating: gemma4AudioSoftToken, count: max(1, n)) + eoa
        }
        return prefix
    }

    /// Compute the number of soft tokens the vision encoder will produce for an image.
    /// This depends on the preprocessed image size.
    func computeImageTokenCount(imageData: Data) -> Int {
        guard let tensor = try? preprocessImage(imageData) else { return 256 }
        let H = tensor.dim(2)
        let W = tensor.dim(3)
        let patchSize = 16
        let poolingKernel = 3
        let pH = H / patchSize
        let pW = W / patchSize
        let numPatches = pH * pW
        return numPatches / (poolingKernel * poolingKernel)
    }

    /// Generate tokens from a single prompt string (convenience wrapper).
    /// Render a created model's Modelfile `TEMPLATE` override (an Ollama
    /// Go text/template) against the chat messages. Returns the rendered
    /// prompt string, or `nil` if the template fails to parse/evaluate --
    /// in which case the caller falls back to the model's built-in chat
    /// template so an exotic override never hard-fails a request.
    private func renderWithOverrideTemplate(
        _ template: String, messages: [[String: String]]
    ) -> String? {
        do {
            let context = OllamaTemplateContext.build(messages: messages)
            return try GoTemplate.render(template, context)
        } catch {
            FileHandle.standardError.write(Data((
                "[Krill] TEMPLATE override render failed (\(error)); "
                + "falling back to the built-in chat template.\n").utf8))
            return nil
        }
    }

    /// The per-model token-piece table (every vocab id decoded to its string),
    /// decoded once and cached. Caller must hold `jsonMaskLock`. `nil` when the
    /// tokenizer cannot report a vocab size.
    private func pieceTableLocked() -> [String]? {
        if let cachedPieces { return cachedPieces }
        guard let tokenizer, let vocabSize = tokenizer.vocabSize, vocabSize > 0 else {
            return nil
        }
        let start = CFAbsoluteTimeGetCurrent()
        var pieces = [String](repeating: "", count: vocabSize)
        for id in 0 ..< vocabSize { pieces[id] = tokenizer.decode(token: id) }
        cachedPieces = pieces
        if ProcessInfo.processInfo.environment["KRILL_DEBUG"] != nil {
            FileHandle.standardError.write(Data((
                "[Krill] built grammar token-piece table (vocab=\(vocabSize)) in "
                + String(format: "%.0fms", (CFAbsoluteTimeGetCurrent() - start) * 1000)
                + "\n").utf8))
        }
        return pieces
    }

    /// Build/reuse the grammar logit mask for the requested `format`. Returns
    /// `nil` (mask disabled, request relies on guided-prompt + post-extraction)
    /// when the tokenizer cannot report a vocab size. For `.jsonSchema`, an
    /// uncompilable schema falls back to the plain JSON-validity mask.
    private func grammarMask(for format: OutputFormat, stopIds: Set<Int>) -> (any GrammarLogitMask)? {
        jsonMaskLock.lock(); defer { jsonMaskLock.unlock() }
        guard let pieces = pieceTableLocked() else { return nil }

        switch format {
        case .json:
            return jsonValidityMaskLocked(pieces: pieces, stopIds: stopIds)

        case .jsonSchema(let schema):
            // Memoize the most recent (schema, stopIds) so a repeated schema
            // request reuses the compiled automaton + built mask.
            if let cached = cachedSchemaMask, cached.schema == schema,
               cached.mask.stopIdSet == stopIds {
                return cached.mask
            }
            guard let grammar = SchemaGrammar.compile(schema) else {
                FileHandle.standardError.write(Data((
                    "[Krill] JSON schema did not compile; falling back to the "
                    + "plain JSON-validity mask.\n").utf8))
                return jsonValidityMaskLocked(pieces: pieces, stopIds: stopIds)
            }
            let mask = GrammarTokenMask(automaton: grammar, pieces: pieces, stopIds: stopIds,
                                        outputWidth: loadedModel?.vocabSize)
            cachedSchemaMask = (schema, mask)
            return mask

        case .jsonSchemaCompact(let schema):
            // Same as .jsonSchema but no structural whitespace (forced tool
            // calls): the model must emit the value immediately, so a greedy
            // thinking-prone model cannot loop on grammar-permitted whitespace.
            if let cached = cachedCompactSchemaMask, cached.schema == schema,
               cached.mask.stopIdSet == stopIds {
                return cached.mask
            }
            guard let grammar = SchemaGrammar.compile(schema, compact: true) else {
                FileHandle.standardError.write(Data((
                    "[Krill] compact JSON schema did not compile; falling back to "
                    + "the plain JSON-validity mask.\n").utf8))
                return jsonValidityMaskLocked(pieces: pieces, stopIds: stopIds)
            }
            let mask = GrammarTokenMask(automaton: grammar, pieces: pieces, stopIds: stopIds,
                                        outputWidth: loadedModel?.vocabSize)
            cachedCompactSchemaMask = (schema, mask)
            return mask

        case .regex(let pattern):
            if let cached = cachedRegexMask, cached.pattern == pattern,
               cached.mask.stopIdSet == stopIds {
                return cached.mask
            }
            guard let grammar = RegexGrammar.compile(pattern) else {
                FileHandle.standardError.write(Data((
                    "[Krill] regex did not compile; decoding unconstrained "
                    + "for this request.\n").utf8))
                return nil
            }
            let mask = GrammarTokenMask(automaton: grammar, pieces: pieces, stopIds: stopIds,
                                        outputWidth: loadedModel?.vocabSize)
            cachedRegexMask = (pattern, mask)
            return mask

        case .cfg(let grammarText):
            if let cached = cachedCFGMask, cached.grammar == grammarText,
               cached.mask.stopIdSet == stopIds {
                return cached.mask
            }
            guard let grammar = CFGGrammar.compile(grammarText) else {
                FileHandle.standardError.write(Data((
                    "[Krill] CFG grammar did not compile; decoding unconstrained "
                    + "for this request.\n").utf8))
                return nil
            }
            let mask = GrammarTokenMask(automaton: grammar, pieces: pieces, stopIds: stopIds,
                                        outputWidth: loadedModel?.vocabSize)
            cachedCFGMask = (grammarText, mask)
            return mask

        case .toolNames(let sentinels, let nameKey, let names):
            // No sentinel (family has no unambiguous marker) or no tools on
            // offer means there is nothing to constrain: decode unconstrained
            // rather than install a mask that can only ever pass through.
            guard !sentinels.isEmpty, !names.isEmpty else { return nil }
            if let cached = cachedToolNameMask, cached.sentinels == sentinels,
               cached.names == names, cached.mask.stopIdSet == stopIds {
                return cached.mask
            }
            let grammar = ToolNameAutomaton(sentinels: sentinels, nameKey: nameKey, names: names)
            let mask = GrammarTokenMask(automaton: grammar, pieces: pieces, stopIds: stopIds,
                                        outputWidth: loadedModel?.vocabSize)
            cachedToolNameMask = (sentinels, names, mask)
            return mask
        }
    }

    /// The Stage A any-JSON-value mask. Caller must hold `jsonMaskLock`.
    /// Rebuilt when the request's stop set differs from the cached one (a
    /// Modelfile `PARAMETER stop` can vary it per request; the mask gates EOS
    /// on exactly that set).
    private func jsonValidityMaskLocked(pieces: [String], stopIds: Set<Int>) -> JSONTokenMask {
        if let cached = cachedJSONMask, cached.stopIdSet == stopIds { return cached }
        let mask = JSONTokenMask(pieces: pieces, stopIds: stopIds,
                                 outputWidth: loadedModel?.vocabSize)
        cachedJSONMask = mask
        return mask
    }

    /// Resolve whether to enable the reasoning channel for a generation. An
    /// explicit per-call flag wins; else `KRILL_ENABLE_THINKING` (1/true/yes/on
    /// => on, anything else => off); else OFF. Pure + static so the precedence is
    /// unit-testable without an engine. Interactive callers pass their config
    /// `thinking` value as `explicit`, so chat is on by default while the server
    /// and single-shot (which pass nil) keep their prior off-unless-env behavior.
    public static func resolveThinking(explicit: Bool?, env: String?) -> Bool {
        if let explicit { return explicit }
        if let env { return ["1", "true", "yes", "on"].contains(env.lowercased()) }
        return false
    }

    /// Reasoning-depth levels Krill's Qwen3.8-class templates accept. The
    /// per-request `reasoning_effort` field (OpenAI dialect) is intersected
    /// against this SAME list — Krill does not map OpenAI's own values
    /// (`"high"`, `"minimal"`) onto it; an unrecognized level is ignored, not
    /// guessed at (see `resolveReasoningEffort` below).
    static let supportedReasoningEffortLevels = KrillConfig.reasoningEffortLevels

    /// Precedence: per-request > `KRILL_REASONING_EFFORT` > config `reasoning_effort` >
    /// nil (template default). An unrecognized value at any level is skipped, never an
    /// error: the chat template would `raise_exception` on a bad level.
    public static func resolveReasoningEffort(
        explicit: String? = nil, env: String?, config: String? = nil
    ) -> String? {
        for raw in [explicit, env, config] {
            if let level = raw?.lowercased().trimmingCharacters(in: .whitespaces),
               supportedReasoningEffortLevels.contains(level) { return level }
        }
        return nil
    }

    /// Whether the loaded model's chat template honours `reasoning_effort`.
    public var supportsReasoningEffort: Bool { tokenizer?.supportsReasoningEffort ?? false }

    public func generate(
        prompt: String,
        systemPrompt: String? = nil,
        params: SamplingParams = .greedy,
        maxTokens: Int = TokenBudget.unlimited,
        useSpeculative: Bool? = nil,
        usePrefixCache: Bool = true,
        imageData: Data? = nil,
        audioData: Data? = nil,
        contextLimit: Int? = nil,
        promptTemplateOverride: String? = nil,
        format: OutputFormat? = nil,
        useNgramSpeculative: Bool? = nil,
        imagesData: [Data] = [],
        enableThinking: Bool? = nil,
        reasoningEffort: String? = nil,
        wantLogprobs: Bool = false,
        topLogprobs: Int = 0
    ) -> (stream: AsyncStream<TokenEvent>, stats: @Sendable () -> GenerationStats?) {
        var messages: [[String: String]] = []
        if let sys = systemPrompt {
            messages.append(["role": "system", "content": sys])
        }
        messages.append(["role": "user", "content": prompt])
        // Placeholder run is injected by generate(messages:) so the chat path
        // and the prompt path agree on tokenization.
        return generate(messages: messages, params: params, maxTokens: maxTokens,
                        useSpeculative: useSpeculative, usePrefixCache: usePrefixCache,
                        imageData: imageData, audioData: audioData,
                        contextLimit: contextLimit,
                        promptTemplateOverride: promptTemplateOverride,
                        format: format,
                        useNgramSpeculative: useNgramSpeculative,
                        imagesData: imagesData,
                        enableThinking: enableThinking,
                        reasoningEffort: reasoningEffort,
                        wantLogprobs: wantLogprobs,
                        topLogprobs: topLogprobs)
    }

    /// Generate tokens from a full conversation history, streaming results.
    ///
    /// - Parameters:
    ///   - messages: Array of `["role": ..., "content": ...]` messages (full chat history)
    ///   - params: Sampling parameters
    ///   - maxTokens: Maximum tokens to generate
    ///   - useSpeculative: Tri-state spec opt-in. `nil` defers to the engine
    ///     default (`autoUseSpec`, set by `loadDraftModel`). `false` is an
    ///     explicit opt-out honored even when a draft is loaded; `true` is
    ///     an explicit opt-in still subject to greedy / non-int8 / no-penalty
    ///     guards.
    ///   - usePrefixCache: Enable prefix cache lookup/store
    /// - Returns: AsyncStream of TokenEvents + stats accessor
    public func generate(
        messages: [[String: String]],
        params: SamplingParams = .greedy,
        maxTokens: Int = TokenBudget.unlimited,
        useSpeculative: Bool? = nil,
        usePrefixCache: Bool = true,
        imageData: Data? = nil,
        audioData: Data? = nil,
        contextLimit: Int? = nil,
        promptTemplateOverride: String? = nil,
        format: OutputFormat? = nil,
        useNgramSpeculative: Bool? = nil,
        imagesData: [Data] = [],
        enableThinking: Bool? = nil,
        reasoningEffort: String? = nil,
        wantLogprobs: Bool = false,
        topLogprobs: Int = 0
    ) -> (stream: AsyncStream<TokenEvent>, stats: @Sendable () -> GenerationStats?) {
        guard let loadedModel, let tokenizer else {
            let emptyStream = AsyncStream<TokenEvent> { $0.finish() }
            return (emptyStream, { nil })
        }

        // Resolve the budget ONCE, here, so every caller - CLI, agent loop, and
        // all five server dialects - gets the same policy without threading it
        // through each call site. A non-positive value means "derive it" (see
        // `TokenBudget`); anything positive is an explicit, deliberate ceiling
        // and is honoured as given. `contextLimit` narrows the window when a
        // caller pinned a smaller one than the checkpoint declares.
        let requestedMaxTokens = maxTokens
        let effectiveWindow = contextWindow > 0
            ? Swift.min(contextWindow, contextLimit ?? .max)
            : (contextLimit ?? 0)
        // Prompt length is not known yet (the chat template has not been
        // applied), so this is the window-wide ceiling. The generic decode path
        // narrows it once the prompt is tokenized - without that, a long prompt
        // plus a full-window budget could decode past the context edge.
        var derivedMaxTokens = TokenBudget.resolve(
            requested: requestedMaxTokens, contextWindow: effectiveWindow)

        // Llama-3.2-Vision (mllama) native runtime. The image enters via gated
        // cross-attention that every decode step must re-attend to, so (like
        // Qwen 2.5-VL) every request - image or text-only - routes to the
        // dedicated `MllamaRuntime` driver, which owns the cross-KV cache and
        // the sparse cross-attention mask. Supports multiple images per request.
        if let mllama = loadedModel.module as? Llama32VisionForCausalLM {
            // Prefer the full image list; fall back to the single `imageData`.
            let images = !imagesData.isEmpty ? imagesData : (imageData.map { [$0] } ?? [])
            return generateLlamaVision(
                model: mllama, tokenizer: tokenizer, messages: messages,
                params: params, maxTokens: derivedMaxTokens, images: images,
                wantLogprobs: wantLogprobs, topLogprobs: topLogprobs)
        }

        // Qwen 2.5-VL native runtime. Its 3D-mRoPE decode loop needs
        // a per-step positional offset that the generic decode path
        // does not thread (after an image span the KV-cache length
        // is not the next mRoPE position), so every VL request -
        // image or text-only - routes to the dedicated driver.
        if let vlModel = loadedModel.module as? Qwen25VLForConditionalGeneration {
            return generateQwen25VL(
                model: vlModel, tokenizer: tokenizer, messages: messages,
                params: params, maxTokens: derivedMaxTokens, imageData: imageData,
                usePrefixCache: usePrefixCache,
                wantLogprobs: wantLogprobs, topLogprobs: topLogprobs)
        }

        // Muse Glimmer native runtime. Routed here ONLY for image requests: its
        // decode is plain 1-D (no mRoPE), so a text-only turn is served by the
        // generic dense path below — which is the parity-gated, prefix-cached,
        // speculation-capable one, and there is no reason to give that up. An
        // image request needs the dedicated driver because the per-image patch
        // grid cannot travel through the generic `multimodalForward` closure.
        if let mg = loadedModel.module as? MuseGlimmerForConditionalGeneration,
           imageData != nil || !imagesData.isEmpty {
            return generateMuseGlimmer(
                model: mg, tokenizer: tokenizer, messages: messages,
                params: params, maxTokens: derivedMaxTokens,
                imageData: imageData ?? imagesData.first,
                wantLogprobs: wantLogprobs, topLogprobs: topLogprobs)
        }

        // Qwen3.5-VL (Ornith) native runtime. Same 3D-mRoPE decode reason as
        // Qwen 2.5-VL above; its hybrid decoder also forbids the prefix cache
        // (SSM state is non-restorable), so the dedicated driver always full-
        // prefills. Image and text-only requests both route here.
        if let vlModel = loadedModel.module as? Qwen35VLForConditionalGeneration {
            // This intercept sits before the generic path's thinking
            // resolution, so resolve it here (same rule: explicit flag, else
            // env, else off) - the qwen3_5 template needs the decision to
            // emit the right think scaffold after the assistant cue.
            //
            // This is the actual root cause of the "logprobs.content is
            // always []" bug for qwen3_5 models (docs/LOGPROBS_QWEN35_EMPTY.md):
            // `qwen3.5-4b`'s checkpoint carries `vision_config`/`image_token_id`
            // in its config.json even though it is used purely as a text model,
            // so `ArchitectureDetection`'s `hasVision` check
            // (Sources/KrillCore/ArchitectureDetection.swift) routes EVERY
            // request - image or text-only - through this dedicated native
            // runtime instead of the generic dense decode loop below. The SSM
            // cache guard (`hasSSMCacheSpec`) further down in this function
            // never even runs for these requests, and neither `wantLogprobs`
            // nor `topLogprobs` was threaded through this call before - the
            // generic loop's `sampleWithLogprobs` plumbing was simply never
            // reachable. Same class of gap as the other native multimodal
            // runtimes (`generateQwen25VL`, `generateLlamaVision`,
            // `generateLocateAnything`, `generateMuseGlimmer`'s image path) -
            // see docs/LOGPROBS_PLAN.md's "Verification results" section.
            return generateQwen35VL(
                model: vlModel, tokenizer: tokenizer, messages: messages,
                params: params, maxTokens: derivedMaxTokens, imageData: imageData,
                enableThinking: Self.resolveThinking(
                    explicit: enableThinking,
                    env: ProcessInfo.processInfo.environment["KRILL_ENABLE_THINKING"]),
                reasoningEffort: Self.resolveReasoningEffort(
                    explicit: reasoningEffort,
                    env: ProcessInfo.processInfo.environment["KRILL_REASONING_EFFORT"],
                    config: KrillConfig.load().reasoningEffort),
                wantLogprobs: wantLogprobs,
                topLogprobs: topLogprobs)
        }

        // LocateAnything-3B native runtime. Uses 1D RoPE (so decode needs no
        // mRoPE offset), but the per-image MoonViT (h,w) grid must be threaded
        // into the vision tower — not recoverable from the patch count, so the
        // generic multimodalForward closure cannot carry it. Image and text-only
        // requests both route to the dedicated driver.
        if let laModel = loadedModel.module as? LocateAnythingForConditionalGeneration {
            return generateLocateAnything(
                model: laModel, tokenizer: tokenizer, messages: messages,
                params: params, maxTokens: derivedMaxTokens, imageData: imageData,
                wantLogprobs: wantLogprobs, topLogprobs: topLogprobs)
        }

        // Inject media placeholders into the first user message before
        // tokenization so the chat path matches the prompt path. Gemma 4's
        // multimodal forward replaces embeddings at placeholder token positions
        // (image_token_id=258880, audio_token_id=258881); without these tokens
        // the encoder output has nowhere to land and image/audio requests
        // become silently text-only.
        // Native audio: decode the container (WAV/mp3/flac/ogg/m4a) ->
        // log-mel + validity once, up front, so the `<|audio|>` placeholder
        // count matches the encoder frame count.
        // Audio is always native when the model is audio-capable.
        // LLaVA-1.5 reuses this generic multimodal path (its loader wires
        // `multimodalForward`); the family-specific seams are the image
        // preprocessing (CLIP 336 + normalize) and the prompt construction
        // (the vicuna prompt with the image-token run placed directly), both
        // handled below. No dedicated driver is needed -- unlike Qwen 2.5-VL,
        // LLaVA uses standard 1D RoPE, so the generic decode loop is correct.
        let llavaModel = (loadedModel.family == "llava")
            ? (loadedModel.module as? LlavaForCausalLM) : nil

        // Unlimited-OCR builds its own prompt token run (BOS + base-view
        // `<image>` block + instruction) in the `plain` DeepSeek template, so it
        // skips both the `<|image|>` text-placeholder injection and the generic
        // chat-template tokenization, mirroring how LLaVA places its image run.
        let isUnlimitedOCR = loadedModel.family == "unlimited_ocr"

        // WS3: the per-family load-time decisions (prompt tokenization,
        // int8-KV support) are read off the declarative `ModelAdapter` once
        // per request instead of scattered `family == "..."` string compares.
        // An unrecognized family string (only the Llama fallback loader emits
        // one, and it sets "llama") maps to `.llama` -> the safe default
        // policies.
        let archAdapter = ModelAdapter(
            family: ModelFamily(rawValue: loadedModel.family) ?? .llama)

        // Native audio is gated on the audioInput capability, which only the
        // Gemma 4 family declares today; `canUseNativeAudio` already encodes
        // that, so no family-string check is needed here.
        let nativeAudioChosen = audioData != nil && canUseNativeAudio
        // Gemma 4 12B "unified" is encoder-free: it projects RAW 640-sample
        // frames, not USM log-mel. So for that family we decode the waveform
        // and reshape into frames instead of running the mel pipeline; the
        // frames ride the same `audioMel` seam slot the mel path uses.
        let unifiedModel = loadedModel.module as? Gemma4UnifiedModel
        let isUnifiedModel = unifiedModel != nil
        var nativeAudio: AudioPreprocessor.Features?
        var unifiedAudioFrames: MLXArray?
        var unifiedAudioTokens: Int?
        if nativeAudioChosen, let aud = audioData {
            do {
                if let unifiedModel {
                    // Frame width comes from the checkpoint's audio_config, not
                    // a hardcoded 640, so a future SKU with a different
                    // `audio_samples_per_token` stays consistent between the
                    // frame reshape and the placeholder count (mirrors how the
                    // vision path threads `visionConfig.modelPatchSize`).
                    let spt = unifiedModel.audioConfig.audioSamplesPerToken
                    let wave = try AudioPreprocessor.monoWaveform(fromAudio: aud)
                    unifiedAudioFrames = preprocessGemma4UnifiedAudio(wave, samplesPerToken: spt)
                    unifiedAudioTokens = gemma4UnifiedAudioTokenCount(
                        sampleCount: wave.count, samplesPerToken: spt)
                } else {
                    nativeAudio = try AudioPreprocessor.features(fromAudio: aud)
                }
            } catch {
                // The native path was selected for this audio request but
                // decoding failed. Fail loudly: never silently drop the audio
                // and answer the prompt as if it were text-only.
                return Self.mediaErrorStream(
                    "Error: native audio decode failed: \(error)")
            }
        } else {
            nativeAudio = nil
        }

        // LLaVA places its image-token run inside `formatLlavaTokenIds`, so it
        // skips the `<|image|>` text-placeholder injection the Gemma 4 / VL
        // path relies on.
        let preparedMessages = (llavaModel != nil || isUnlimitedOCR)
            ? messages
            : injectMediaPlaceholders(
                into: messages, imageData: imageData, audioData: audioData,
                audioTokenCount: unifiedAudioTokens ?? nativeAudio?.numTokens ?? 1,
                wrapGemma4Markers: isUnifiedModel)

        // Reasoning models gate their chain-of-thought on `enable_thinking` in
        // the chat template. Resolution: an explicit per-call flag wins, else the
        // `KRILL_ENABLE_THINKING` env, else OFF. Interactive callers (the chat
        // TUI / classic REPL) pass their `thinking` config value here, so chat is
        // on by default; the server and single-shot pass nil. `thinkingExplicit`
        // tracks whether thinking was DECIDED (flag or env) vs unset: only an
        // explicit decision pins `enable_thinking` in the template (both ways), so
        // a model that defaults thinking ON (Qwen 3) can actually be turned OFF
        // while the server's no-decision requests keep the template default
        // unchanged. A no-op for models with no thinking channel.
        let thinkingEnv = ProcessInfo.processInfo.environment["KRILL_ENABLE_THINKING"]
        let thinkingExplicit = enableThinking != nil || thinkingEnv != nil
        let effectiveThinking = Self.resolveThinking(explicit: enableThinking, env: thinkingEnv)

        // Use direct token ID path for Gemma4 to avoid decode→re-encode
        // round-trip that loses special tokens (105, 106, 107).
        var promptTokensBuilt: [Int]
        // Which of the builders below actually ran, for `KRILL_DEBUG_PROMPT`.
        // A tokenizer unit test can prove `applyChatTemplateTokens` is right and
        // still tell you nothing about this request: the engine picks between
        // five builders, and only one of them is that call.
        var promptBuilder = "unknown"
        var prependThinkingTag = false
        if isUnlimitedOCR, imageData != nil {
            // Base-view OCR prompt: [BOS] + 273 `<image>` tokens + instruction,
            // in the `plain` DeepSeek template (the instruction lands after the
            // image block). `encodeNoSpecial` mimics the reference's
            // `add_special_tokens=False` by stripping a leading auto-BOS.
            let userText = preparedMessages.last(where: { $0["role"] == "user" })?["content"]
                ?? preparedMessages.last?["content"] ?? ""
            let bos = tokenizer.bosTokenId
            promptBuilder = "unlimitedOCR"
            promptTokensBuilt = UnlimitedOCR.promptTokens(userText: userText) { text in
                guard !text.isEmpty else { return [] }
                var ids = tokenizer.encode(text)
                if ids.first == bos { ids.removeFirst() }
                return ids
            }
        } else if let overrideTemplate = promptTemplateOverride,
           !overrideTemplate.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
           let rendered = renderWithOverrideTemplate(
               overrideTemplate, messages: preparedMessages) {
            // A created model's Modelfile `TEMPLATE` override. Ollama
            // TEMPLATEs are Go text/templates and embed their own special
            // tokens as literal text, so encode the rendered string
            // without injecting an extra BOS (the template owns the
            // structure). `renderWithOverrideTemplate` returns nil on a
            // parse/eval failure, falling through to the built-in path so
            // an exotic Modelfile never hard-fails a request.
            promptBuilder = "modelfileTemplateOverride"
            promptTokensBuilt = tokenizer.encodeWithoutExtraBOS(rendered)
        } else if thinkingExplicit, archAdapter.tokenizerPrompt != .lfm3,
                  archAdapter.tokenizerPrompt != .glm4MoeLite,
                  archAdapter.tokenizerPrompt != .qwen35MoE,
                  archAdapter.tokenizerPrompt != .laguna,
                  archAdapter.tokenizerPrompt != .mellum,
                  let thinking = tokenizer.enableThinkingPrompt(
                      messages: preparedMessages, on: effectiveThinking) {
            // Thinking was explicitly decided (flag or env) AND the template has an
            // `enable_thinking` variable: pin it to the decision (ON or OFF) and
            // encode. This is what lets a default-on template (Qwen 3) be turned
            // OFF. Returns nil for the Gemma-4 channel template (handled in the
            // switch below via gemma4ChannelPrompt) and for models with no thinking
            // variable (fall through to the normal path).
            promptBuilder = "enableThinkingPrompt"
            promptTokensBuilt = thinking
        } else {
            // Family-specific prompt tokenization, selected by the declarative
            // `ModelAdapter.tokenizerPrompt` policy (WS3) rather than a chain of
            // `family == "..."` compares.
            promptBuilder = "\(archAdapter.tokenizerPrompt)"
            switch archAdapter.tokenizerPrompt {
            case .glm4MoeLite:
                prependThinkingTag = !thinkingExplicit || effectiveThinking
                let prompt = KrillTokenizer.glm4MoeLitePrompt(
                    messages: preparedMessages, enableThinking: prependThinkingTag)
                promptTokensBuilt = tokenizer.encodeWithoutSpecialTokens(prompt)
            case .qwen35MoE:
                prependThinkingTag = effectiveThinking
                promptTokensBuilt = tokenizer.encodeWithoutSpecialTokens(
                    KrillTokenizer.qwen35MoEPrompt(messages: preparedMessages, enableThinking: effectiveThinking))
            case .laguna:
                prependThinkingTag = !thinkingExplicit || effectiveThinking
                let prompt = KrillTokenizer.lagunaPrompt(
                    messages: preparedMessages, enableThinking: prependThinkingTag)
                promptTokensBuilt = tokenizer.encodeWithoutSpecialTokens(prompt)
            case .mellum:
                let prompt = KrillTokenizer.mellumPrompt(
                    messages: preparedMessages, enableThinking: !thinkingExplicit || effectiveThinking)
                promptTokensBuilt = tokenizer.encodeWithoutSpecialTokens(prompt)
            case .lfm3:
                prependThinkingTag = !thinkingExplicit || effectiveThinking
                let prompt = KrillTokenizer.lfm3Prompt(
                    messages: preparedMessages, enableThinking: prependThinkingTag)
                promptTokensBuilt = tokenizer.encodeWithoutSpecialTokens(prompt)
            case .llavaVicuna:
                // LLaVA-1.5: render the vicuna prompt and place
                // `(image_size/patch_size)^2` image tokens (one per CLIP patch,
                // CLS dropped) directly, so the multimodal forward finds exactly
                // that many positions to splice the projected CLIP features into.
                // (`llavaModel` is non-nil whenever the family resolves to llava.)
                if let llava = llavaModel {
                    let padCount = imageData != nil ? llava.config.visionConfig.numPatches : 0
                    promptTokensBuilt = tokenizer.formatLlavaTokenIds(
                        messages: preparedMessages,
                        imageTokenId: llava.config.imageTokenIndex,
                        imagePadCount: padCount)
                } else if let direct = tokenizer.applyChatTemplateTokens(messages: preparedMessages) {
                    promptTokensBuilt = direct
                } else {
                    promptTokensBuilt = tokenizer.encodeWithoutExtraBOS(
                        tokenizer.applyChatTemplate(messages: preparedMessages))
                }
            case .gemma4DirectIds:
                // The Gemma-4 "channel" reasoning fine-tunes (coder) ship a
                // `<|turn>` / `<|channel>thought` template the stock direct-id
                // builder can't express - and its non-thinking form needs the
                // empty `<|channel>thought` suffix to stay on-distribution. For
                // those models, render the channel prompt faithfully for BOTH
                // modes (thought block opened when thinking is on, empty thought
                // channel when off) and re-encode. Stock Gemma-4 (no channel
                // template) keeps the standard direct-id construction.
                if tokenizer.usesGemmaChannelTemplate {
                    promptTokensBuilt = tokenizer.encodeWithoutExtraBOS(
                        tokenizer.gemma4ChannelPrompt(
                            messages: preparedMessages, enableThinking: effectiveThinking))
                } else {
                    promptTokensBuilt = tokenizer.formatGemma4TokenIds(messages: preparedMessages)
                }
            case .phiRenderReencode:
                // Phi-4-mini's tokenizer is the o200k (GPT-4o / tiktoken) BPE.
                // ROOT CAUSE: swift-transformers' direct `applyChatTemplateTokens`
                // mis-tokenizes the message *body* against that BPE - the ids
                // decode back to the right text but use non-canonical token
                // boundaries (different merges than `encode` picks), so the model
                // sees an off-distribution prompt and degenerates into fluent
                // garbage. Proven by isolation: raw `/v1/completions` (which goes
                // through `encode`) generates coherently on the same checkpoint;
                // only the chat path garbled.
                //
                // FIX: render the template to a string and re-encode through the
                // canonical `encode` path, which tokenizes both the body and the
                // `<|user|>`/`<|end|>`/`<|assistant|>` special tokens correctly.
                // This is the SAME decode->re-encode round-trip the default path
                // warns against - but the trade-off inverts per tokenizer: for
                // Qwen 3 Coder the round-trip drops ChatML/FIM specials and the
                // DIRECT path is correct; for phi's o200k BPE the DIRECT path is
                // the broken one and the round-trip is correct. Covered by a
                // live-gated golden in PhiPromptTokenizationTests.
                let formatted = tokenizer.applyChatTemplate(messages: preparedMessages)
                promptTokensBuilt = tokenizer.encodeWithoutExtraBOS(formatted)
            case .directTokenIdsWithRenderFallback:
                if let direct = tokenizer.applyChatTemplateTokens(messages: preparedMessages) {
                    // Keep the IDs swift-transformers produced (embedded template
                    // or the separate `chat_template.jinja`) instead of decoding
                    // to text and re-encoding, which silently drops ChatML / FIM /
                    // tool special tokens on Qwen 3 Coder and similar checkpoints
                    // and rots generation into pure special-token loops.
                    promptBuilder += "(direct)"
                    promptTokensBuilt = direct
                } else {
                    // Last resort: the wrapper's manual Llama 3 fallback path, for
                    // checkpoints with neither an embedded nor an external
                    // template. Lossy round-trip but the alternative is no chat
                    // formatting at all.
                    promptBuilder += "(renderFallback)"
                    let formatted = tokenizer.applyChatTemplate(messages: preparedMessages)
                    promptTokensBuilt = tokenizer.encodeWithoutExtraBOS(formatted)
                }
            }
        }

        // The prompt is tokenized now, so a DERIVED budget can be narrowed to
        // what the context actually leaves: window - prompt - reserve. An
        // explicitly requested ceiling is left exactly as the caller set it.
        if TokenBudget.isDerived(requestedMaxTokens), effectiveWindow > 0 {
            derivedMaxTokens = TokenBudget.resolve(
                requested: nil,
                contextWindow: effectiveWindow,
                promptTokens: promptTokensBuilt.count)
        }
        // Immutable from here on: the decode closures below are escaping and
        // capture this, so it must not stay mutable.
        let maxTokens = derivedMaxTokens

        // `KRILL_DEBUG_PROMPT=1`: dump the ids this request actually feeds the
        // model, plus the builder that produced them and the inputs that select
        // it. Token COUNT parity with a reference proves nothing about the ids
        // themselves, so this prints ids — diff them, don't eyeball the length.
        if ProcessInfo.processInfo.environment["KRILL_DEBUG_PROMPT"] != nil {
            var out = "[krill-debug] prompt builder=\(promptBuilder)"
                + " family=\(loadedModel.family) roles=\(preparedMessages.map { $0["role"] ?? "?" })"
                + " thinkingExplicit=\(thinkingExplicit) effectiveThinking=\(effectiveThinking)"
                + " templateOverride=\(promptTemplateOverride?.isEmpty == false)"
                + " media=\(imageData != nil || audioData != nil)\n"
            out += "[krill-debug] prompt count=\(promptTokensBuilt.count)\n"
            out += "[krill-debug] prompt ids=\(promptTokensBuilt)\n"
            FileHandle.standardError.write(Data(out.utf8))
        }

        // WS-D D4: honor a context-length cap (num_ctx / KRILL_CONTEXT_LENGTH).
        // Keep the most recent `contextLimit` tokens so the latest turn and
        // any tool results survive; warn rather than silently overflow.
        if let limit = contextLimit, limit > 0, promptTokensBuilt.count > limit {
            let dropped = promptTokensBuilt.count - limit
            promptTokensBuilt = Array(promptTokensBuilt.suffix(limit))
            FileHandle.standardError.write(Data(
                "[Krill] num_ctx=\(limit): prompt truncated, dropped \(dropped) leading token(s).\n".utf8))
        }
        let promptTokens = promptTokensBuilt

        guard !promptTokens.isEmpty else {
            let emptyStream = AsyncStream<TokenEvent> { continuation in
                continuation.yield(TokenEvent(tokenId: 0, text: "", elapsed: 0, isEnd: true))
                continuation.finish()
            }
            return (emptyStream, { nil })
        }

        let sampler = Sampler(params: params)
        let eosId = tokenizer.eosTokenId
        // Stop on ANY of the model's declared end tokens, not just the
        // tokenizer's single `eos_token`. Gemma 4's generation_config.json
        // declares `eos_token_id: [1, 106, 50]` — the model emits 106
        // (`<end_of_turn>`) to end a turn, not `<eos>` (1). Checking only
        // `eosId` let `<turn|>` leak into native output; the mlx-vlm oracle
        // stops correctly because it honors the full list.
        let stopIds = Self.stopTokenIds(
            modelDirectory: modelDirectory, tokenizerEOS: eosId)
        // Grammar-constrained decoding (parity plan §8): when a structured
        // output format is requested, build/reuse the token-level logit mask
        // (any-JSON-value for `.json`, schema-constrained for `.jsonSchema`).
        // EOS/stop tokens are passed so the mask can forbid them until the
        // value is complete. nil format → no work.
        let grammarMask: (any GrammarLogitMask)? = format.map { self.grammarMask(for: $0, stopIds: stopIds) } ?? nil
        let numLayers = loadedModel.numLayers
        let cacheSpec = loadedModel.cacheSpec
        let forwardFn = loadedModel.forward
        let prefillForwardFn = loadedModel.prefillForward
        let multimodalFn = loadedModel.multimodalForward
        let multimodalPrefillFn = loadedModel.multimodalPrefillForward
        let statsHolder = StatsHolder()

        // Bundle every value the Task closure needs into a single
        // @unchecked Sendable struct. The closure then captures just
        // {statsHolder, captures}, sidestepping the Swift 6.2.4 SIL
        // SendNonSendable pass crash that fires when many individual
        // nonisolated(unsafe) values are captured under -O. Inside
        // the closure body we re-bind each field to its original
        // `capturedX` name as a closure-local `let`, so the body
        // diff stays empty.
        //
        // Field rationale (was on the per-field declarations):
        //   prefillForward: when present, returns logits sliced to
        //     the last position. Used on prefill (sampling reads the
        //     last position only) so the [1, L, hidden] -> [1, L,
        //     vocab] matmul drops to a single position. Bit-exact
        //     for the sampled token; decode-step forwards keep using
        //     `forward` (single-token input makes the slice a no-op).
        //   multimodalPrefillForward: optional last-token-only
        //     multimodal prefill (Gemma 4 wires this; same
        //     `lastTokenOnly` win as the text path).
        //   moeModel: Native MoE runtime when this is one; used to
        //     scope and read expert-utilization telemetry around the
        //     generation. nil for every dense family, so the
        //     reset/read calls become no-ops.
        struct Captures: @unchecked Sendable {
            typealias ForwardFn = (MLXArray, [KVCacheProtocol]?) -> MLXArray
            typealias MultimodalForwardFn = (
                MLXArray, [KVCacheProtocol]?, MLXArray?, MLXArray?, MLXArray?, String?
            ) -> MLXArray
            let forward: ForwardFn
            let prefillForward: ForwardFn?
            let multimodalForward: MultimodalForwardFn?
            let multimodalPrefillForward: MultimodalForwardFn?
            let tokenizer: KrillTokenizer
            let prefixCache: PrefixCache
            let specDecoder: SpeculativeDecoder?
            let ngramDecoder: SpeculativeDecoder?
            let ngramProposer: NgramProposer?
            let modelId: String
            let imageData: Data?
            let audioMel: MLXArray?
            let audioMask: MLXArray?
            let moeModel: Qwen3MoEForCausalLM?
            let grammarMask: (any GrammarLogitMask)?
            // Family-specific image preprocessing. Gemma 4 / VL use the
            // longest-side block-aligned `preprocessImage`; LLaVA uses the
            // CLIP shortest-edge + center-crop + normalize path. Captured as a
            // closure so the Task body picks the right one without a
            // family string compare in the hot prefill.
            let preprocessImageFn: @Sendable (Data) throws -> MLXArray
        }
        // int8 KV is gated to Gemma 4: other model loaders downcast caches to
        // [KVCache] in their forward closures (see ModelLoader.swift), so a
        // [QuantizedKVCache] would crash at first attention. Speculative
        // decoding also assumes fp16 target/draft caches.
        let useInt8KV: Bool = {
            guard self.usesQuantizedKVCache else { return false }
            if archAdapter.kvCacheQuantization != .supportsInt8 {
                FileHandle.standardError.write(Data(
                    "[Krill] warning: int8 KV cache is supported for Gemma 4 only; falling back to fp16 for family=\(loadedModel.family).\n".utf8))
                return false
            }
            return true
        }()
        // Penalty/mirostat sampling needs a sequential per-step recent-token
        // window, which the multi-token speculative path cannot honor; fall
        // back to the standard decode loop when penalties are active.
        //
        // Spec also requires greedy semantics (the decoder verifies against
        // its own internal greedy sampler); non-greedy without Leviathan
        // rejection sampling would silently diverge from the per-request
        // sampler. Until rejection sampling is implemented, restrict to
        // pure greedy.
        let greedyRequest = params.temperature <= 0 && params.topP >= 1.0
            && params.topK <= 0 && params.minP <= 0
        // `useSpeculative` is tri-state:
        //   nil   -> use the engine's auto opt-in (set true by
        //            `loadDraftModel`; can be cleared with
        //            `setAutoUseSpec(false)`),
        //   false -> explicit opt-out, honored even with a draft loaded,
        //   true  -> explicit opt-in (still subject to the guards below).
        // The explicit-false case is what tests and parity reference paths
        // need: they want to call generate() on the same engine instance
        // and get the non-spec output for comparison.
        let wantsSpec = useSpeculative ?? autoUseSpec
        // Grammar masking advances a per-token JSON automaton in the
        // standard serial loop; the multi-token speculative path cannot
        // honor a per-step mask, so a format request disables spec.
        // Hybrid (SSM) models cannot speculate: a rejected draft truncates the
        // KV cache back, but `GatedDeltaCache.truncate` is inert (recurrent SSM
        // state is not position-addressable), so the linear layers would keep the
        // rejected tokens' state and drift out of sync with the rolled-back
        // attention layers. Force the plain serial loop for qwen3_5 / Ornith.
        let hasSSMCacheSpec = (cacheSpec ?? []).contains(.ssm)
        // A `logprobs` request needs the raw pre-filter logits at the exact
        // step a token is chosen (docs/LOGPROBS_PLAN.md §5.1/§5.3). Phase 1
        // fell back to the plain decode loop here because neither spec path
        // computed a log-softmax at all. Phase 2 threads `wantLogprobs`
        // through both `SpeculativeDecoder.step`/`ngramStep`, which derive
        // logprobs from the verify step's own `targetLogits` (no extra
        // forward pass) — so a logprobs request no longer needs to decline
        // spec for that reason. It still declines for every OTHER existing
        // reason below (penalties/non-greedy/int8-KV/grammar/SSM) exactly as
        // before.
        let shouldSpec = wantsSpec && specDecoder != nil && !useInt8KV
            && !params.penaltiesActive && greedyRequest && grammarMask == nil
            && !hasSSMCacheSpec && specDecoder?.draft?.cacheSpec?.contains(.ssm) != true
        // N-gram (prompt-lookup) speculative decode shares every guard with the
        // draft path (greedy, fp16, no penalties, no grammar), needs no draft
        // model, and yields only when draft spec is NOT taken (a loaded draft
        // pair wins). The decoder + proposer are per-request (the proposer owns
        // generation-local token history), so they are built here, not stored.
        let wantsNgram = useNgramSpeculative ?? autoUseNgram
        let shouldNgram = wantsNgram && !shouldSpec && !useInt8KV && !hasSSMCacheSpec
            && !params.penaltiesActive && greedyRequest && grammarMask == nil
        let ngramDecoder = shouldNgram ? SpeculativeDecoder.ngram(targetModel: loadedModel) : nil
        let ngramProposer = shouldNgram
            ? NgramProposer(config: NgramProposer.Config(), eosIds: stopIds) : nil
        let captures = Captures(
            forward: forwardFn,
            prefillForward: prefillForwardFn,
            multimodalForward: multimodalFn,
            multimodalPrefillForward: multimodalPrefillFn,
            tokenizer: tokenizer,
            prefixCache: self.prefixCache,
            specDecoder: self.specDecoder,
            ngramDecoder: ngramDecoder,
            ngramProposer: ngramProposer,
            modelId: self.modelId,
            imageData: imageData,
            // For the unified family this slot carries raw audio frames
            // `[1, N, 640]`, not log-mel; the mask slot is unused (all frames
            // are real - padding is zero frames the model tolerates).
            audioMel: unifiedAudioFrames ?? nativeAudio?.mel,
            audioMask: unifiedAudioFrames != nil ? nil : nativeAudio?.validMask,
            moeModel: loadedModel.module as? Qwen3MoEForCausalLM,
            grammarMask: grammarMask,
            preprocessImageFn: {
                if let llava = llavaModel {
                    let size = llava.config.visionConfig.imageSize
                    return { try LlavaImagePreprocessor.preprocess($0, imageSize: size) }
                }
                // Gemma 4 12B "unified" (encoder-free): patchify into 48x48
                // model-patches and pack the per-patch grid positions onto the
                // tensor (the loader's multimodalForward splits them back out).
                if let unified = loadedModel.module as? Gemma4UnifiedModel {
                    let mps = unified.visionConfig.modelPatchSize
                    return { try preprocessGemma4UnifiedImage($0, modelPatchSize: mps) }
                }
                // Unlimited-OCR (DeepSeek-OCR): pad-to-1024 base view, normalize
                // to [-1,1], channels-last [1,1024,1024,3] for the DeepEncoder.
                if loadedModel.family == "unlimited_ocr" {
                    return { try UnlimitedOCRImagePreprocessor.preprocess($0) }
                }
                return { try preprocessImage($0) }
            }()
        )

        // int8 KV + prefix cache coexist via the quantized snapshot path
        // (PrefixCache.lookupQuantized / storeQuantized).
        //
        // HYBRID (SSM) MODELS: a GatedDeltaNet linear-attention layer's state is
        // a recurrent conv+SSM state, NOT a position-addressable key/value cache,
        // so `GatedDeltaCache` is non-restorable (snapshot()==nil, truncate inert).
        // The prefix-cache hit path restores the full-attention KV and then
        // forwards only the diverging suffix - which leaves the SSM layers COLD
        // (zero history) while the attention layers carry the full prefix, so the
        // model degenerates into garbage. Force a cold full-prompt prefill for any
        // model whose cacheSpec contains an `.ssm` layer (qwen3_5 / Ornith).
        let effectiveUsePrefixCache = usePrefixCache && !hasSSMCacheSpec
        // Bind the prefix-cache key to all non-text conditioning. Without this,
        // a prompt+image request can mis-hit a prior entry computed under a
        // different image (or no image at all) and serve stale KV state.
        let mediaHash: String? = {
            guard imageData != nil || audioData != nil else { return nil }
            var parts: [String] = []
            if let img = imageData { parts.append("img:" + VisionEncoderCache.key(forImageBytes: img)) }
            if let aud = audioData {
                let digest = VisionEncoderCache.key(forImageBytes: aud) // SHA-256 of bytes
                parts.append("aud:" + digest)
            }
            return parts.joined(separator: "|")
        }()

        let capturedPrefillChunkSize = self.prefillChunkSize
        // Cooperative cancellation: when the consumer stops iterating (e.g. the
        // REPL cancels the reply on Ctrl-C), AsyncStream fires onTermination,
        // which trips this flag; the decode loops below poll it and stop so the
        // GPU is not left decoding an abandoned reply. Mirrors the
        // ContinuousBatcher CancelFlag pattern.
        let genCancel = GenerationCancelToken()
        let stream = AsyncStream<TokenEvent> { continuation in
            continuation.onTermination = { _ in genCancel.cancel() }
            Task { [statsHolder, captures, capturedPrefillChunkSize, genCancel, prependThinkingTag] in
                // Re-bind each Captures field to the closure-body
                // local name the rest of this Task body uses. Doing
                // this here (rather than referencing `captures.x`
                // throughout) keeps the body diff against the
                // pre-refactor version effectively empty.
                let capturedForward = captures.forward
                let capturedPrefillForward = captures.prefillForward
                let capturedMultimodalForward = captures.multimodalForward
                let capturedMultimodalPrefillForward = captures.multimodalPrefillForward
                let capturedTokenizer = captures.tokenizer
                let capturedPrefixCache = captures.prefixCache
                let capturedSpecDecoder = captures.specDecoder
                let capturedNgramDecoder = captures.ngramDecoder
                let capturedNgramProposer = captures.ngramProposer
                let capturedModelId = captures.modelId
                let capturedImageData = captures.imageData
                let capturedAudioMel = captures.audioMel
                let capturedAudioMask = captures.audioMask
                let capturedMoEModel = captures.moeModel
                let capturedGrammarMask = captures.grammarMask
                let capturedPreprocessImage = captures.preprocessImageFn

                let startTime = CFAbsoluteTimeGetCurrent()
                // Scope expert-utilization telemetry to this generation
                // (no-op for dense models).
                capturedMoEModel?.resetMoEUtilizationStats()
                var generatedCount = 0
                var prefillDuration: Double = 0
                var cacheHit = false

                // Create KV caches. fp16 path uses RestorableKVCache so the
                // prefix-cache path (snapshot/restore/truncate) works across
                // both full-history `KVCache` and windowed `RotatingKVCache`
                // (per the family's `cacheSpec`); int8 uses QuantizedKVCache
                // and its parallel quantized snapshot/restore path.
                let fp16Caches: [RestorableKVCache]? = useInt8KV
                    ? nil : makeKVCaches(spec: cacheSpec, numLayers: numLayers)
                let int8Caches: [QuantizedKVCache]? = useInt8KV ? makeQuantizedKVCaches(numLayers: numLayers) : nil
                let caches: [KVCacheProtocol] = useInt8KV ? int8Caches! : fp16Caches!

                // -- Prefix Cache Lookup (full match) --
                // A FULL hit (cached tokens == prompt tokens) restores the whole
                // prompt's KV; the prefill below trims the last position and
                // re-forwards one token for logits. A PARTIAL (shared-prefix) hit
                // is handled separately just below.
                if effectiveUsePrefixCache {
                    if let fp16Caches {
                        if let hit = capturedPrefixCache.lookup(
                            tokens: promptTokens, modelId: capturedModelId, mediaHash: mediaHash
                        ), !hit.keys.isEmpty, hit.prefixLength == promptTokens.count,
                           Self.spansCanSeed(hit: hit, caches: fp16Caches) {
                            for (i, cache) in fp16Caches.enumerated() {
                                if i < hit.keys.count, let k = hit.keys[i].first,
                                   i < hit.values.count, let v = hit.values[i].first {
                                    // totalSeen places a window-trimmed span
                                    // (rotating layer) at its true absolute
                                    // position; for full-history layers the
                                    // span IS the whole prefix.
                                    cache.restore(keys: k, values: v,
                                                  totalSeen: hit.storedLength)
                                }
                            }
                            cacheHit = true
                        }
                    } else if let int8Caches {
                        // Gemma 4 KV sharing leaves a suffix of caches empty
                        // (shared layers reuse the donor's K/V via sharedCache),
                        // so a hit may carry fewer snapshots than caches. Match
                        // the fp16 contract: hit.layers cover caches[0..count].
                        if let hit = capturedPrefixCache.lookupQuantized(
                            tokens: promptTokens, modelId: capturedModelId, mediaHash: mediaHash
                        ), !hit.layers.isEmpty,
                           hit.layers.count <= int8Caches.count,
                           hit.prefixLength == promptTokens.count {
                            for i in 0 ..< hit.layers.count {
                                int8Caches[i].restoreQuantized(hit.layers[i])
                            }
                            cacheHit = true
                        }
                    }
                }

                // -- Partial-prefix (shared-prefix) reuse --
                // When there is no full hit, restore the longest cached prefix
                // this request SHARES with a recent prefill (same system prompt /
                // context, different tail) and prefill only the diverging suffix.
                // This is the agentic/RAG and multi-turn-chat win: a long shared
                // scaffold is prefilled once and reused across requests. Scoped to
                // the fp16 cache and TEXT-only requests: `createCachedCausalMask`
                // already builds the [suffix, prefix+suffix] mask and RoPE already
                // applies the cache offset, so this is pure orchestration. The
                // `mediaHash == nil` gate is exactly "no image AND no audio" (see
                // its construction above), so the multimodal encoder/placeholder
                // path is never reached with a partially warm cache.
                //
                // Gemma 4 participates here too: its cross-layer KV sharing only
                // needed the shared layers to rotate the suffix Q at its TRUE
                // positions [LCP, count) instead of their empty-cache offset 0,
                // which `Gemma4Attention` now does for a multi-token resume. Both
                // the fp16 and the int8 serial caches reuse here; the concurrent
                // batched path reuses for Gemma 4 too (same per-row serial
                // prefill - see `makeBatchedPrefillRow`).
                var partialReuseLen = 0
                if effectiveUsePrefixCache, !cacheHit, mediaHash == nil {
                    if let fp16Caches,
                       let hit = capturedPrefixCache.lookupLongestPrefix(
                           tokens: promptTokens, modelId: capturedModelId, mediaHash: mediaHash
                       ), !hit.keys.isEmpty, hit.prefixLength <= promptTokens.count,
                       // Rotating layers store only the window tail, so a
                       // partial hit is reusable only when (a) every span can
                       // seed its cache kind at all (`spansCanSeed` - a
                       // trimmed span must never seed a full-history cache)
                       // and (b) the kept prefix still lies inside every
                       // rotating layer's retained span
                       // (`keep >= storedLength - retained`). Infeasible
                       // (divergence deeper than ~a window before the entry's
                       // end) -> skip reuse, cold chunked prefill. Computed
                       // from the hit BEFORE restoring so no cache is left
                       // half-restored.
                       Self.spansCanSeed(hit: hit, caches: fp16Caches),
                       {
                           let keep = min(hit.prefixLength, promptTokens.count - 1)
                           return fp16Caches.enumerated().allSatisfy { i, cache in
                               guard cache is RotatingKVCache,
                                     i < hit.keys.count, let k = hit.keys[i].first
                               else { return true }
                               return keep >= hit.storedLength - k.dim(2)
                           }
                       }() {
                        for (i, cache) in fp16Caches.enumerated() {
                            if i < hit.keys.count, let k = hit.keys[i].first,
                               i < hit.values.count, let v = hit.values[i].first {
                                cache.restore(keys: k, values: v,
                                              totalSeen: hit.storedLength)
                            }
                        }
                        partialReuseLen = hit.prefixLength
                    } else if let int8Caches,
                       let hit = capturedPrefixCache.lookupLongestPrefixQuantized(
                           tokens: promptTokens, modelId: capturedModelId, mediaHash: mediaHash
                       ), !hit.layers.isEmpty, hit.layers.count <= int8Caches.count,
                       hit.prefixLength <= promptTokens.count {
                        // KV sharing (Gemma 4) leaves a suffix of caches empty,
                        // so the hit covers caches[0..<layers.count]; the rest
                        // stay empty and reuse the donor via sharedCache. The
                        // `layers.count <= int8Caches.count` bound matches the
                        // int8 full-match path so the indexed restore is in range.
                        for i in 0 ..< hit.layers.count {
                            int8Caches[i].restoreQuantized(hit.layers[i])
                        }
                        partialReuseLen = hit.prefixLength
                    }
                }

                // -- Prefill --
                // On a full cache hit we already have KV for the entire prompt.
                // We truncate the last position and re-forward that single token
                // to get logits without duplicating a KV entry. On a partial hit
                // we keep the shared prefix and forward only the suffix. On a miss
                // we forward the entire prompt normally.
                let tokensToProcess: [Int]
                if cacheHit {
                    let trimmedLength = max(0, promptTokens.count - 1)
                    if let fp16Caches {
                        for cache in fp16Caches { cache.truncate(to: trimmedLength) }
                    } else if let int8Caches {
                        for cache in int8Caches { cache.truncate(to: trimmedLength) }
                    }
                    tokensToProcess = [promptTokens.last!]
                } else if partialReuseLen > 0 {
                    // Keep exactly the shared prefix (clamped so at least one
                    // token is always forwarded for logits), then prefill the
                    // remaining suffix against it. Same for fp16 and int8 caches.
                    let keep = min(partialReuseLen, promptTokens.count - 1)
                    if let fp16Caches { for cache in fp16Caches { cache.truncate(to: keep) } }
                    if let int8Caches { for cache in int8Caches { cache.truncate(to: keep) } }
                    tokensToProcess = Array(promptTokens[keep...])
                } else {
                    tokensToProcess = promptTokens
                }

                let inputArray = MLXArray(tokensToProcess.map { Int32($0) })
                    .reshaped(1, tokensToProcess.count)

                // Multimodal prefill: route image and/or native audio through
                // the Swift encoder pipeline. Image and audio can be present
                // together (single native pass, no bridge).
                let prefillLogits: MLXArray
                if let mmForward = capturedMultimodalForward,
                   !cacheHit,
                   capturedImageData != nil || capturedAudioMel != nil {
                    do {
                        var pixelValues: MLXArray? = nil
                        var imageHash: String? = nil
                        if let imgData = capturedImageData {
                            pixelValues = try capturedPreprocessImage(imgData)
                            // Only key the vision cache for pure-image
                            // requests (combined audio bypasses the cache).
                            imageHash = capturedAudioMel == nil
                                ? VisionEncoderCache.key(forImageBytes: imgData)
                                : nil
                        }
                        // Prefer the last-token-only multimodal
                        // prefill closure when the family wired it.
                        let mmPrefill = capturedMultimodalPrefillForward
                            ?? mmForward
                        prefillLogits = mmPrefill(
                            inputArray, caches, pixelValues,
                            capturedAudioMel, capturedAudioMask, imageHash)
                    } catch {
                        // Fall back to text-only if preprocessing fails -
                        // honor `prefillForward` (chunked) here too.
                        prefillLogits = chunkedTextPrefill(
                            input: inputArray, caches: caches,
                            chunkSize: capturedPrefillChunkSize,
                            prefillForward: capturedPrefillForward, forward: capturedForward)
                    }
                } else {
                    // Text-only prefill. Prefer the `prefillForward`
                    // last-token-only path when the family wired it;
                    // otherwise fall back to the full forward. On a
                    // prefix-cache hit the input is 1 token, so the
                    // slice is a no-op either way. Chunked so a long prompt
                    // does not OOM on MLX's materialized prefill scores.
                    prefillLogits = chunkedTextPrefill(
                        input: inputArray, caches: caches,
                        chunkSize: capturedPrefillChunkSize,
                        prefillForward: capturedPrefillForward, forward: capturedForward)
                }
                MLX.eval(prefillLogits)
                prefillDuration = CFAbsoluteTimeGetCurrent() - startTime

                // `KRILL_DEBUG_FIRST_TOKEN=1`: the engine's first-token logits
                // next to the logits of the path the parity oracle actually
                // gates (full forward, NO caches, sliced to the last position),
                // computed on the SAME loaded weights in the SAME process. A
                // gate that only ever ran `forward(tokens, nil)` cannot tell
                // these two apart; on a 30B checkpoint one load is all we get,
                // so bisect prompt-vs-forward inside it rather than across runs.
                if ProcessInfo.processInfo.environment["KRILL_DEBUG_FIRST_TOKEN"] != nil {
                    func top5(_ logits: MLXArray) -> String {
                        let row = logits.asArray(Float.self)
                        return row.indices.sorted { row[$0] > row[$1] }.prefix(5)
                            .map { "\($0):\(String(format: "%.4f", row[$0]))" }
                            .joined(separator: " ")
                    }
                    let enginePos = prefillLogits.dim(1) - 1
                    let engineRow = prefillLogits[0, enginePos, 0...]
                    eval(engineRow)
                    var out = "[krill-debug] prefill int8KV=\(useInt8KV)"
                        + " spec=\(shouldSpec) cacheHit=\(cacheHit)"
                        + " partialReuse=\(partialReuseLen)"
                        + " chunkSize=\(capturedPrefillChunkSize)"
                        + " forwarded=\(tokensToProcess.count)/\(promptTokens.count)"
                        + " prefillForward=\(capturedPrefillForward != nil)"
                        + " logitsShape=\(prefillLogits.shape)\n"
                    out += "[krill-debug] engine  top5: \(top5(engineRow))\n"
                    // Gate path: fresh full forward over the WHOLE prompt with
                    // no caches — the exact call MuseGlimmerParityTests makes.
                    let refInput = MLXArray(promptTokens.map { Int32($0) })
                        .reshaped(1, promptTokens.count)
                    let refLogits = capturedForward(refInput, nil)
                    let refRow = refLogits[0, promptTokens.count - 1, 0...]
                    eval(refRow)
                    out += "[krill-debug] gateref top5: \(top5(refRow))\n"
                    FileHandle.standardError.write(Data(out.utf8))
                }

                // -- Store in prefix cache (write-behind) --
                // We cache KV for the full prompt (all tokens that have been
                // forwarded). On the next request with the same prefix, the
                // restored KV will cover all prompt tokens, and the "full cache
                // hit" path above trims the last token and re-forwards it.
                if effectiveUsePrefixCache && !cacheHit && promptTokens.count >= 8 {
                    if let fp16Caches {
                        var snapshotKeys: [[MLXArray]] = []
                        var snapshotValues: [[MLXArray]] = []
                        for cache in fp16Caches {
                            if let snap = cache.snapshot() {
                                snapshotKeys.append([snap.keys])
                                snapshotValues.append([snap.values])
                            }
                        }
                        if !snapshotKeys.isEmpty {
                            capturedPrefixCache.store(
                                tokens: promptTokens,
                                modelId: capturedModelId,
                                keys: snapshotKeys,
                                values: snapshotValues,
                                mediaHash: mediaHash
                            )
                        }
                    } else if let int8Caches {
                        // Mirror the fp16 path: append snapshots in cache order,
                        // skipping layers that have no own state (KV-shared
                        // suffix in Gemma 4). The first empty cache marks the
                        // end of the prefix we persist — caches beyond that are
                        // always empty for this checkpoint family.
                        var snapshots: [QuantizedKVSnapshot] = []
                        for cache in int8Caches {
                            if let snap = cache.quantizedSnapshot() {
                                snapshots.append(snap)
                            }
                        }
                        if !snapshots.isEmpty {
                            capturedPrefixCache.storeQuantized(
                                tokens: promptTokens,
                                modelId: capturedModelId,
                                snapshots: snapshots,
                                mediaHash: mediaHash
                            )
                        }
                    }
                }

                // Sample first token. For the spec-decoding path we need a host
                // Int up front; for the standard path we keep the token as a
                // lazy 1-element MLXArray so we can chain it directly into the
                // next forward without paying a GPU↔CPU sync per step.
                // Grammar-constrained decoding cursor for this generation
                // (any-JSON-value or schema-constrained). nil when no format
                // was requested or the mask was disabled. Validate the mask
                // width against the real logits width once (config vocab_size
                // can be padded relative to the lm_head); disable on mismatch.
                var grammarSession: (any GrammarLogitSession)?
                if let m = capturedGrammarMask {
                    let logitsVocab = prefillLogits.dim(prefillLogits.ndim - 1)
                    // The mask is emitted at `maskWidth` (= the model's padded
                    // logits width, e.g. Gemma 4's 262144 vs 261707 pieces).
                    // Only a genuine width mismatch disables it.
                    if m.maskWidth != logitsVocab {
                        FileHandle.standardError.write(Data((
                            "[Krill] grammar mask disabled: mask width "
                            + "\(m.maskWidth) != logits vocab \(logitsVocab).\n").utf8))
                    } else {
                        grammarSession = m.makeSession()
                    }
                }

                var nextToken: Int
                var nextTokenArr: MLXArray
                // Logprob info for `nextToken`, computed at the moment it was
                // sampled (here, for the first/prefill-sampled token; inside
                // the decode loop below for every subsequent one) and carried
                // one iteration forward to be attached to the `TokenEvent`
                // when that token is actually yielded (docs/LOGPROBS_PLAN.md
                // §5.1/§5.3 - only the plain decode path computes this).
                var pendingLogprobInfo: TokenLogprobInfo?
                if shouldSpec || shouldNgram {
                    if wantLogprobs {
                        let (tok, _, info) = sampler.sampleWithLogprobs(
                            prefillLogits, topLogprobs: topLogprobs)
                        nextToken = tok
                        pendingLogprobInfo = info
                    } else {
                        nextToken = sampler.sample(prefillLogits)
                    }
                    nextTokenArr = MLXArray(Int32(nextToken))
                } else {
                    let prefillMask = grammarSession?.currentMask()
                    if wantLogprobs {
                        let (tok, tokArr, info) = sampler.sampleWithLogprobs(
                            prefillLogits, mask: prefillMask, topLogprobs: topLogprobs)
                        nextToken = tok
                        nextTokenArr = tokArr
                        pendingLogprobInfo = info
                        asyncEval(nextTokenArr)
                    } else {
                        nextTokenArr = sampler.sampleArray(prefillLogits, mask: prefillMask)
                        asyncEval(nextTokenArr)
                        nextToken = nextTokenArr.item(Int.self)
                    }
                }
                // Advance the grammar by the first (prefill) token. If the
                // chosen token's piece does not extend the grammar (a mask
                // fail-open step let an off-grammar token through, or
                // single-id detok diverged from streaming detok), disable the
                // mask for the rest of this generation rather than freeze the
                // cursor and emit a stuck mask every step. `coerce` remains the
                // validity safety net.
                if let s = grammarSession, !s.advance(token: nextToken) {
                    grammarSession = nil
                }

                // Prefill the draft model on the FULL prompt BEFORE we
                // start the decode-time clock. Draft prefill is one-time
                // setup per generation (analogous to target prefill,
                // already in `prefillDuration`); attributing it to decode
                // would inflate per-token decode cost and depress tok/s
                // unfairly versus the non-spec baseline.
                //
                // Critical: must use `promptTokens`, NOT `inputArray`. On
                // a prefix-cache hit the target's `tokensToProcess` is
                // trimmed to the last prompt token (its KV was restored
                // from snapshot for everything else); the draft has no
                // such snapshot, so feeding it the trimmed input would
                // leave its cache covering 1 token vs the target's full
                // L, collapsing acceptance on every warm-server request.
                let draftCaches: [KVCache]?
                if shouldSpec, let specDec = capturedSpecDecoder, let draftModel = specDec.draft {
                    let dCaches = makeKVCaches(numLayers: draftModel.numLayers)
                    let draftInput = MLXArray(promptTokens.map { Int32($0) })
                        .reshaped(1, promptTokens.count)
                    // Draft prefill's logits are never sampled or
                    // returned - it exists only to fill the draft
                    // KV cache. The cache is populated by the
                    // attention layers above the lm_head, so slicing
                    // the head output to the last position is bit
                    // exact and skips the full vocab matmul. Fall
                    // back to `forward` for drafts that have not
                    // wired `prefillForward` yet.
                    let draftPrefillFn = draftModel.prefillForward ?? draftModel.forward
                    let draftPrefillLogits = draftPrefillFn(
                        draftInput, dCaches)
                    MLX.eval(draftPrefillLogits)
                    specDec.reset()
                    draftCaches = dCaches
                } else {
                    draftCaches = nil
                }
                // Roll draft prefill into the prefill time so decode tok/s
                // is comparable with the baseline path.
                prefillDuration = CFAbsoluteTimeGetCurrent() - startTime

                var thinkingOpenerPending = prependThinkingTag
                func outputText(for token: Int) -> String {
                    let text = capturedTokenizer.decodeForOutput(token: token)
                    guard thinkingOpenerPending, !text.isEmpty else { return text }
                    thinkingOpenerPending = false
                    return "<think>" + text
                }

                // -- Decode loop --
                let decodeStart = CFAbsoluteTimeGetCurrent()

                // Publish stats BEFORE every terminal event. Consumers such as
                // EngineGenerator stop at the first `isEnd` and immediately read
                // the accessor; setting stats first keeps the (stream, stats)
                // contract race-free, matching all vision decode drivers.
                // `sawStop` distinguishes a clean stop-token finish from a reply
                // cut off at the token ceiling, so consumers can say which
                // happened instead of presenting a truncated answer as complete.
                let publishStats: (_ sawStop: Bool) -> Void = { sawStop in
                    let speculative: SpeculativeStats?
                    if shouldSpec, let decoder = capturedSpecDecoder, decoder.totalRounds > 0 {
                        speculative = SpeculativeStats(
                            rounds: decoder.totalRounds,
                            acceptedTokens: decoder.totalAccepted,
                            finalK: decoder.currentK,
                            acceptanceRate: decoder.acceptanceRate)
                    } else if shouldNgram, let decoder = capturedNgramDecoder,
                              decoder.totalRounds > 0 {
                        speculative = SpeculativeStats(
                            rounds: decoder.totalRounds,
                            acceptedTokens: decoder.totalAccepted,
                            finalK: decoder.currentK,
                            acceptanceRate: decoder.acceptanceRate)
                    } else {
                        speculative = nil
                    }
                    statsHolder.stats = GenerationStats(
                        promptTokens: promptTokens.count,
                        generatedTokens: generatedCount,
                        prefillTime: prefillDuration,
                        decodeTime: CFAbsoluteTimeGetCurrent() - decodeStart,
                        speculative: speculative,
                        moe: capturedMoEModel?.moeUtilization(),
                        hitTokenLimit: GenerationStats.truncated(
                            generated: generatedCount, limit: maxTokens, sawStop: sawStop))
                }

                // Plain (non-spec) decode, factored into a closure so the n-gram
                // path can hand off to it mid-generation when its stall monitor
                // trips. Entry invariant: `nextToken`/`nextTokenArr` is the next
                // token to forward and has NOT been emitted; the KV caches cover
                // everything before it. Captures the surrounding `var`s by
                // reference, so the fresh `else` call below is byte-for-byte the
                // old inline path.
                let runStandardDecode: () -> Void = {
                    // === Standard Decode Path ===
                    // WS-D D3: only when the request opts into penalties /
                    // mirostat do we maintain a recent-token window; the
                    // default path below is byte-for-byte unchanged.
                    let trackHistory = sampler.needsHistory
                    var recent: [Int] = trackHistory
                        ? Array(promptTokens.suffix(512)) : []

                    // Two-deep on-GPU pipeline: the just-sampled token stays as
                    // a lazy MLXArray and is fed directly into the next forward.
                    // We schedule the next forward + sample, then sync only on
                    // the *current* token's host int for decode/yield/EOS. By
                    // the time we sync, the GPU has already started executing
                    // forward N+1, so kernel launch and host string work overlap
                    // with kernel execution.
                    // KRILL_DECODE_PIPELINE: build+dispatch the NEXT forward from
                    // the current lazy token BEFORE syncing the current token, so
                    // CPU graph-construction of step N+1 overlaps GPU compute of
                    // step N (dispatched last iteration). The split-timer showed
                    // ~56% of per-token time is CPU graph-build running serially
                    // with the ~43% GPU-sync; this collapses them to ~max() and
                    // matches mlx-lm's generate_step double-buffer. Greedy /
                    // non-penalty only (penalties need the current host token
                    // before sampling the next, which cannot overlap); the trailing
                    // over-generated forward on stop/maxTokens is discarded. The
                    // default `else` path below is byte-for-byte unchanged.
                    // Also excludes grammar (grammarSession == nil): the reorder
                    // syncs the CURRENT token, so a per-step `advance(cur)` would
                    // re-advance the already-advanced token (prefill advances T0,
                    // each iter advances the token it just accepted) and shift the
                    // mask off-by-one. Grammar-constrained generations fall to the
                    // unchanged default loop.
                    //
                    // Default ON; disable with KRILL_DECODE_PIPELINE=0/false/off or
                    // config.toml `decode_pipeline = false` (bridged to the env by
                    // the CLI). An explicit env value wins over config.
                    let pEnv = ProcessInfo.processInfo.environment["KRILL_DECODE_PIPELINE"]
                    let pipelineEnabled = !(pEnv == "0" || pEnv == "false" || pEnv == "off")
                    // `logprobs` needs the raw pre-filter logits paired with
                    // the exact token they produced; the 2-deep pipeline
                    // below samples token N+1 before token N's TokenEvent is
                    // built, which would need logprob info carried across an
                    // extra iteration for no benefit (logprobs is not the
                    // path this optimization exists for). Fall to the plain
                    // loop instead - correctness over throughput here.
                    let usePipeline = pipelineEnabled && !trackHistory && grammarSession == nil && !wantLogprobs
                    if usePipeline {
                        while generatedCount < maxTokens {
                            if genCancel.isCancelled { break }
                            let logits = capturedForward(nextTokenArr.reshaped(1, 1), caches)
                            let nextTokenArr2 = sampler.sampleArray(logits, mask: nil)
                            asyncEval(nextTokenArr2)

                            // Sync the CURRENT token (dispatched last iteration; the
                            // GPU finished it while we built the next forward above).
                            let cur = nextTokenArr.item(Int.self)
                            if stopIds.contains(cur) {
                                // This iteration's forward already appended the stop
                                // token's KV; the serial loop stops BEFORE building the
                                // stop token's forward, so drop that one position to
                                // match the serial cache offset on a reused (keep-alive)
                                // cache. Only RestorableKVCache (fp16 / rotating) is
                                // trimmed; QuantizedKVCache (int8-KV) is not, so its
                                // offset stays one ahead. Harmless today: decode caches
                                // are never persisted (the prefix cache stores only the
                                // prompt prefix at prefill, before decode), so nothing
                                // reuses this offset. A future "store generated suffix"
                                // must trim int8-KV too.
                                for case let c as RestorableKVCache in caches {
                                    c.truncate(to: Swift.max(0, c.sequenceLength - 1))
                                }
                                publishStats(true)
                                continuation.yield(TokenEvent(
                                    tokenId: cur, text: "",
                                    elapsed: CFAbsoluteTimeGetCurrent() - startTime, isEnd: true))
                                break
                            }
                            let text = ProcessInfo.processInfo.environment["KRILL_BENCH_NO_DETOK"] != nil
                                ? "" : outputText(for: cur)
                            continuation.yield(TokenEvent(
                                tokenId: cur, text: text,
                                elapsed: CFAbsoluteTimeGetCurrent() - startTime))
                            generatedCount += 1
                            nextToken = cur
                            nextTokenArr = nextTokenArr2
                        }
                    } else {
                    while generatedCount < maxTokens {
                        if genCancel.isCancelled { break }
                        if stopIds.contains(nextToken) {
                            publishStats(true)
                            continuation.yield(TokenEvent(
                                tokenId: nextToken, text: "",
                                elapsed: CFAbsoluteTimeGetCurrent() - startTime, isEnd: true))
                            break
                        }

                        // Reuse the on-GPU sampled token as forward input —
                        // avoids the per-step `MLXArray([Int32(nextToken)])`
                        // allocation and keeps the dependency graph on-device.
                        let tokenInput = nextTokenArr.reshaped(1, 1)
                        let logits = capturedForward(tokenInput, caches)
                        // Grammar mask for the NEXT token, given everything
                        // accepted so far (reflected in the grammar cursor).
                        let stepMask = grammarSession?.currentMask()
                        let nextTokenArr2: MLXArray
                        // The logprob info for the token THIS step samples
                        // (nextTokenArr2) - carried into `pendingLogprobInfo`
                        // and attached to ITS OWN TokenEvent one iteration
                        // from now, not this one's (this iteration's event is
                        // for `yieldedToken` = `nextToken`, sampled last step).
                        var stepLogprobInfo: TokenLogprobInfo?
                        if wantLogprobs {
                            let (tok, tokArr, info) = trackHistory
                                ? sampler.sampleWithLogprobs(
                                    logits, recent: recent + [nextToken], mask: stepMask, topLogprobs: topLogprobs)
                                : sampler.sampleWithLogprobs(
                                    logits, mask: stepMask, topLogprobs: topLogprobs)
                            if trackHistory { recent.append(nextToken) }
                            _ = tok
                            nextTokenArr2 = tokArr
                            stepLogprobInfo = info
                        } else if trackHistory {
                            recent.append(nextToken)
                            nextTokenArr2 = sampler.sampleArray(logits, recent: recent, mask: stepMask)
                        } else {
                            nextTokenArr2 = sampler.sampleArray(logits, mask: stepMask)
                        }

                        // Schedule both the forward and the next sample to run
                        // on the GPU in the background while we decode/yield.
                        asyncEval(nextTokenArr2)

                        // While GPU is busy with iteration N+1, decode and yield N.
                        let yieldedToken = nextToken
                        let yieldedLogprob = pendingLogprobInfo
                        // KRILL_BENCH_NO_DETOK isolates compute-rate from the
                        // per-token detokenization+yield cost folded into the
                        // decode timer (a benchmarking diagnostic only).
                        let tokenText = ProcessInfo.processInfo.environment["KRILL_BENCH_NO_DETOK"] != nil
                            ? "" : outputText(for: yieldedToken)
                        continuation.yield(TokenEvent(
                            tokenId: yieldedToken, text: tokenText,
                            elapsed: CFAbsoluteTimeGetCurrent() - startTime, logprob: yieldedLogprob))
                        generatedCount += 1

                        // Sync once per step on a single 1-element int32 array.
                        nextTokenArr = nextTokenArr2
                        nextToken = nextTokenArr.item(Int.self)
                        pendingLogprobInfo = stepLogprobInfo
                        // Advance the grammar by the freshly accepted token so
                        // the next iteration masks from the correct state. On a
                        // non-extending token, disable the mask for the rest of
                        // this generation (see the prefill site above) instead
                        // of freezing and re-emitting a stuck mask each step.
                        if let s = grammarSession, !s.advance(token: nextToken) {
                            grammarSession = nil
                        }
                    }
                    }
                }

                if shouldSpec, let specDec = capturedSpecDecoder, let draftCaches {

                    // Emit the first token sampled from prefill logits — specDec.step
                    // only returns tokens *after* lastToken, so we must yield it here.
                    if stopIds.contains(nextToken) {
                        publishStats(true)
                        continuation.yield(TokenEvent(
                            tokenId: nextToken, text: "",
                            elapsed: CFAbsoluteTimeGetCurrent() - startTime, isEnd: true))
                    } else {
                        let firstText = outputText(for: nextToken)
                        continuation.yield(TokenEvent(
                            tokenId: nextToken, text: firstText,
                            elapsed: CFAbsoluteTimeGetCurrent() - startTime,
                            logprob: pendingLogprobInfo))
                        generatedCount += 1
                    }

                    while generatedCount < maxTokens && !stopIds.contains(nextToken) {
                        if genCancel.isCancelled { break }
                        // Speculative step: get multiple tokens at once.
                        // Spec path requires fp16 caches; shouldSpec already excludes int8.
                        let (accepted, acceptedLogprobs) = specDec.step(
                            lastToken: nextToken,
                            targetCaches: fp16Caches!,
                            draftCaches: draftCaches,
                            wantLogprobs: wantLogprobs,
                            topLogprobs: topLogprobs
                        )

                        // A stop token can appear before the end of an accepted
                        // run (a draft EOS that was verified, then a bonus token
                        // forwarded past it). Stop the WHOLE generation at the
                        // first stop id, not just the inner loop — otherwise the
                        // non-stop bonus becomes the next lastToken and the outer
                        // loop emits content after `isEnd`.
                        var hitStop = false
                        for (idx, token) in accepted.enumerated() {
                            let tokenLogprob = acceptedLogprobs?[idx]
                            if stopIds.contains(token) {
                                publishStats(true)
                                continuation.yield(TokenEvent(
                                    tokenId: token, text: "",
                                    elapsed: CFAbsoluteTimeGetCurrent() - startTime, isEnd: true))
                                hitStop = true
                                break
                            }

                            let text = outputText(for: token)
                            continuation.yield(TokenEvent(
                                tokenId: token, text: text,
                                elapsed: CFAbsoluteTimeGetCurrent() - startTime,
                                logprob: tokenLogprob))
                            generatedCount += 1

                            if generatedCount >= maxTokens { break }
                        }
                        if hitStop { break }

                        nextToken = accepted.last ?? eosId
                        if stopIds.contains(nextToken) || generatedCount >= maxTokens { break }
                    }
                } else if shouldNgram, let ngramDec = capturedNgramDecoder,
                          let proposer = capturedNgramProposer, let fp16Caches {
                    // === N-gram (prompt-lookup) speculative path ===
                    // No draft model / no draft cache: the proposer matches the
                    // running context. Seed it with the FULL prompt (not the
                    // prefix-trimmed input) + the prefill-sampled first token. Each
                    // accepted token is the target's greedy argmax, so output
                    // matches the standard path except at fp16 verify-vs-decode
                    // near-ties (same as the batched decoder).
                    proposer.reset(prompt: promptTokens)
                    // Set when the stall monitor trips: finish on the plain
                    // pipeline path instead of paying the lookup tax (see below).
                    var ngramHandoff = false

                    // Emit the first token (ngramStep returns tokens AFTER lastToken).
                    if stopIds.contains(nextToken) {
                        publishStats(true)
                        continuation.yield(TokenEvent(
                            tokenId: nextToken, text: "",
                            elapsed: CFAbsoluteTimeGetCurrent() - startTime, isEnd: true))
                    } else {
                        proposer.append([nextToken])
                        let firstText = outputText(for: nextToken)
                        continuation.yield(TokenEvent(
                            tokenId: nextToken, text: firstText,
                            elapsed: CFAbsoluteTimeGetCurrent() - startTime,
                            logprob: pendingLogprobInfo))
                        generatedCount += 1
                    }

                    while generatedCount < maxTokens && !stopIds.contains(nextToken) {
                        if genCancel.isCancelled { break }
                        // ngramStep appends accepted tokens to the proposer itself.
                        let (accepted, acceptedLogprobs) = ngramDec.ngramStep(
                            lastToken: nextToken,
                            targetCaches: fp16Caches,
                            proposer: proposer,
                            wantLogprobs: wantLogprobs,
                            topLogprobs: topLogprobs)

                        // Stop the whole generation at the first stop id in the
                        // accepted run (a verified EOS draft followed by a bonus),
                        // not just the inner loop — see the draft-spec path above.
                        var hitStop = false
                        for (idx, token) in accepted.enumerated() {
                            let tokenLogprob = acceptedLogprobs?[idx]
                            if stopIds.contains(token) {
                                publishStats(true)
                                continuation.yield(TokenEvent(
                                    tokenId: token, text: "",
                                    elapsed: CFAbsoluteTimeGetCurrent() - startTime, isEnd: true))
                                hitStop = true
                                break
                            }
                            let text = outputText(for: token)
                            continuation.yield(TokenEvent(
                                tokenId: token, text: text,
                                elapsed: CFAbsoluteTimeGetCurrent() - startTime,
                                logprob: tokenLogprob))
                            generatedCount += 1
                            if generatedCount >= maxTokens { break }
                        }
                        if hitStop { break }

                        nextToken = accepted.last ?? eosId
                        if stopIds.contains(nextToken) || generatedCount >= maxTokens { break }
                        // Stall monitor tripped: the lookup stopped paying off
                        // (non-echo workload). Abandon the n-gram loop and finish
                        // on the plain pipeline path, recovering its overlap win.
                        if proposer.stalled { ngramHandoff = true; break }
                    }

                    // Hand off to the plain pipeline decode loop. `nextToken` was
                    // emitted but not forwarded; forward it once to advance the KV
                    // cache and sample the next token WITHOUT re-emitting it, which
                    // restores `runStandardDecode`'s entry invariant exactly (the
                    // pipeline loop then forwards-and-emits from the next token on).
                    if ngramHandoff, generatedCount < maxTokens, !stopIds.contains(nextToken) {
                        let seed = MLXArray(Int32(nextToken)).reshaped(1, 1)
                        let logits = capturedForward(seed, caches)
                        if wantLogprobs {
                            let (tok, tokArr, info) = sampler.sampleWithLogprobs(
                                logits, topLogprobs: topLogprobs)
                            nextTokenArr = tokArr
                            nextToken = tok
                            // `runStandardDecode`'s entry invariant: `pendingLogprobInfo`
                            // holds the unemitted `nextToken`'s own logprob, consumed as
                            // `yieldedLogprob` at the top of its first loop iteration.
                            pendingLogprobInfo = info
                        } else {
                            nextTokenArr = sampler.sampleArray(logits, mask: nil)
                            asyncEval(nextTokenArr)
                            nextToken = nextTokenArr.item(Int.self)
                        }
                        runStandardDecode()
                    }
                } else {
                    runStandardDecode()
                }

                // Also publish for cancellation/stream-finish paths that do not
                // emit a terminal token. For max-token termination this must
                // happen before the synthetic terminal event below.
                publishStats(false)
                if generatedCount >= maxTokens {
                    continuation.yield(TokenEvent(
                        tokenId: -1, text: "",
                        elapsed: CFAbsoluteTimeGetCurrent() - startTime, isEnd: true))
                }
                continuation.finish()
            }
        }

        return (stream, { statsHolder.stats })
    }

    /// Native Qwen 2.5-VL generation: preprocess the image, render
    /// the ChatML prompt with the `<|image_pad|>` run, and drive
    /// `Qwen25VLRuntime` (prefill + 3D-mRoPE-correct decode).
    /// Returns the same `(stream, stats)` contract as `generate`.
    /// OpenAI-CLIP normalization constants (what Llama-3.2-Vision ships),
    /// overridden by the model's `preprocessor_config.json` when present.
    private static func mllamaNormalization(modelDirectory: URL) -> (mean: [Float], std: [Float]) {
        var mean: [Float] = [0.48145466, 0.4578275, 0.40821073]
        var std: [Float] = [0.26862954, 0.26130258, 0.27577711]
        if let data = try? Data(
                contentsOf: modelDirectory.appendingPathComponent("preprocessor_config.json")),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            if let m = obj["image_mean"] as? [Double], m.count == 3 { mean = m.map { Float($0) } }
            if let s = obj["image_std"] as? [Double], s.count == 3 { std = s.map { Float($0) } }
        }
        return (mean, std)
    }

    /// Native decode driver entry for Llama-3.2-Vision (mllama). Preprocesses the
    /// image(s), builds the Llama-3 prompt with one `<|image|>` marker per image,
    /// and streams `MllamaRuntime.generate` (cross-KV prefill + decode). Text-only
    /// requests run the decoder with its zero-gated cross-attention.
    private func generateLlamaVision(
        model: Llama32VisionForCausalLM,
        tokenizer: KrillTokenizer,
        messages: [[String: String]],
        params: SamplingParams,
        maxTokens: Int,
        images: [Data],
        wantLogprobs: Bool = false,
        topLogprobs: Int = 0
    ) -> (stream: AsyncStream<TokenEvent>, stats: @Sendable () -> GenerationStats?) {
        var vision: MllamaProcessing.VisionInputs? = nil
        if !images.isEmpty {
            do {
                let (mean, std) = Self.mllamaNormalization(modelDirectory: modelDirectory)
                vision = try MllamaProcessing.preprocess(
                    images: images,
                    tileSize: model.config.visionConfig.imageSize,
                    maxTiles: model.config.visionConfig.maxNumTiles,
                    mean: mean, std: std)
            } catch {
                // Never silently answer an image prompt as text-only.
                return Self.mediaErrorStream(
                    "Error: Llama-3.2-Vision image preprocessing failed: \(error)")
            }
        }

        let promptTokens = tokenizer.formatLlamaVisionTokenIds(
            messages: messages, imageTokenId: model.config.imageTokenIndex,
            imageCount: images.count)
        guard !promptTokens.isEmpty else {
            let empty = AsyncStream<TokenEvent> { c in
                c.yield(TokenEvent(tokenId: 0, text: "", elapsed: 0, isEnd: true))
                c.finish()
            }
            return (empty, { nil })
        }

        let stopIds = Self.stopTokenIds(
            modelDirectory: modelDirectory, tokenizerEOS: tokenizer.eosTokenId)
        let statsHolder = StatsHolder()
        struct Captures: @unchecked Sendable {
            let model: Llama32VisionForCausalLM
            let tokenizer: KrillTokenizer
            let vision: MllamaProcessing.VisionInputs?
            let prompt: [Int]
            let stops: Set<Int>
            let params: SamplingParams
            let max: Int
        }
        let captures = Captures(
            model: model, tokenizer: tokenizer, vision: vision, prompt: promptTokens,
            stops: stopIds, params: params, max: maxTokens)

        let stream = AsyncStream<TokenEvent> { continuation in
            Task { [statsHolder, captures] in
                let startTime = CFAbsoluteTimeGetCurrent()
                let output = MllamaRuntime.generate(
                    model: captures.model,
                    promptTokens: captures.prompt,
                    vision: captures.vision,
                    maxTokens: captures.max,
                    stopIds: captures.stops,
                    params: captures.params,
                    wantLogprobs: wantLogprobs,
                    topLogprobs: topLogprobs,
                    onToken: { token, logprob in
                        guard !captures.stops.contains(token) else { return }
                        continuation.yield(TokenEvent(
                            tokenId: token,
                            text: captures.tokenizer.decodeForOutput(token: token),
                            elapsed: CFAbsoluteTimeGetCurrent() - startTime,
                            logprob: logprob))
                    })
                let sawStop = output.tokens.last.map { captures.stops.contains($0) } ?? false
                statsHolder.stats = GenerationStats(
                    promptTokens: captures.prompt.count,
                    generatedTokens: output.tokens.count,
                    prefillTime: output.prefillSeconds,
                    decodeTime: output.decodeSeconds,
                    hitTokenLimit: GenerationStats.truncated(
                        generated: output.tokens.count, limit: captures.max, sawStop: sawStop))
                continuation.yield(TokenEvent(
                    tokenId: sawStop ? (output.tokens.last ?? -1) : -1,
                    text: "",
                    elapsed: CFAbsoluteTimeGetCurrent() - startTime,
                    isEnd: true))
                continuation.finish()
            }
        }
        return (stream, { statsHolder.stats })
    }

    private func generateQwen25VL(
        model: Qwen25VLForConditionalGeneration,
        tokenizer: KrillTokenizer,
        messages: [[String: String]],
        params: SamplingParams,
        maxTokens: Int,
        imageData: Data?,
        usePrefixCache: Bool = true,
        wantLogprobs: Bool = false,
        topLogprobs: Int = 0
    ) -> (stream: AsyncStream<TokenEvent>, stats: @Sendable () -> GenerationStats?) {
        // Preprocess the image (if any) into the per-patch batch and
        // its post-spatial-merge grid. The grid sizes the
        // `<|image_pad|>` placeholder run and drives mRoPE.
        var pixelValues: MLXArray? = nil
        var gridMerged: (Int, Int)? = nil
        var imagePadCount = 0
        if let imgData = imageData {
            do {
                let prepped = try Qwen25VLImagePreprocessor.preprocess(
                    imgData, vision: model.config.vision)
                pixelValues = prepped.patches
                gridMerged = (prepped.gridHMerged, prepped.gridWMerged)
                imagePadCount = prepped.gridHMerged * prepped.gridWMerged
            } catch {
                // Never silently answer an image prompt as text-only.
                return Self.mediaErrorStream(
                    "Error: Qwen 2.5-VL image preprocessing failed: \(error)")
            }
        }

        let promptTokens = tokenizer.formatQwen25VLTokenIds(
            messages: messages,
            imagePadCount: imagePadCount,
            imageTokenId: model.config.imageTokenId,
            visionStartTokenId: model.config.visionStartTokenId,
            visionEndTokenId: model.config.visionEndTokenId)
        guard !promptTokens.isEmpty else {
            let empty = AsyncStream<TokenEvent> { c in
                c.yield(TokenEvent(tokenId: 0, text: "", elapsed: 0, isEnd: true))
                c.finish()
            }
            return (empty, { nil })
        }

        let stopIds = Self.stopTokenIds(
            modelDirectory: modelDirectory, tokenizerEOS: tokenizer.eosTokenId)
        // Hash the image bytes once so the model can consult its
        // per-instance vision-encoder cache and skip the vision tower
        // on a same-image follow-up (mirrors the Gemma 4 path).
        let mediaHash: String? = imageData.map {
            "img:" + VisionEncoderCache.key(forImageBytes: $0)
        }
        let statsHolder = StatsHolder()
        // Same Swift-6.2.4 SIL-pass workaround as `generate()`:
        // bundle every value the Task closure needs into a single
        // @unchecked Sendable struct and capture just that, then
        // re-bind to the original `capturedX` names inside the
        // closure so the body diff stays empty.
        //
        // Field rationale (was on the per-field declarations):
        //   prefixCache: the VL path consults the same PrefixCache
        //     the dense path uses; a same-image, same-prompt
        //     follow-up restores KV for the whole prompt and
        //     forwards just the last token, bypassing the 36-layer
        //     text prefill (~125 ms). The mediaHash includes the
        //     image bytes so a different image misses safely.
        //     Honor the request's `usePrefixCache` flag - the
        //     warmup forward passes `false` so its synthetic-image
        //     entry does not pollute the cache.
        struct Captures: @unchecked Sendable {
            let model: Qwen25VLForConditionalGeneration
            let tokenizer: KrillTokenizer
            let pixels: MLXArray?
            let grid: (Int, Int)?
            let prompt: [Int]
            let stops: Set<Int>
            let params: SamplingParams
            let max: Int
            let mediaHash: String?
            let prefixCache: PrefixCache?
            let modelId: String
        }
        let captures = Captures(
            model: model,
            tokenizer: tokenizer,
            pixels: pixelValues,
            grid: gridMerged,
            prompt: promptTokens,
            stops: stopIds,
            params: params,
            max: maxTokens,
            mediaHash: mediaHash,
            prefixCache: usePrefixCache ? self.prefixCache : nil,
            modelId: self.modelId
        )

        let stream = AsyncStream<TokenEvent> { continuation in
            Task { [statsHolder, captures] in
                let capturedModel = captures.model
                let capturedTokenizer = captures.tokenizer
                let capturedPixels = captures.pixels
                let capturedGrid = captures.grid
                let capturedPrompt = captures.prompt
                let capturedStops = captures.stops
                let capturedParams = captures.params
                let capturedMax = captures.max
                let capturedMediaHash = captures.mediaHash
                let capturedPrefixCache = captures.prefixCache
                let capturedModelId = captures.modelId

                let startTime = CFAbsoluteTimeGetCurrent()
                let output = Qwen25VLRuntime.generate(
                    model: capturedModel,
                    promptTokens: capturedPrompt,
                    pixelValues: capturedPixels,
                    imageGridMerged: capturedGrid,
                    maxTokens: capturedMax,
                    stopIds: capturedStops,
                    params: capturedParams,
                    mediaHash: capturedMediaHash,
                    prefixCache: capturedPrefixCache,
                    modelId: capturedModelId,
                    wantLogprobs: wantLogprobs,
                    topLogprobs: topLogprobs,
                    onToken: { token, logprob in
                        // Stream content tokens only. The terminal
                        // (isEnd) event is emitted below - AFTER the
                        // stats are published - so a consumer that
                        // breaks on the first isEnd event always
                        // observes populated GenerationStats. A stop
                        // token carries no text, so nothing is lost
                        // by not emitting it here.
                        guard !capturedStops.contains(token) else { return }
                        continuation.yield(TokenEvent(
                            tokenId: token,
                            text: capturedTokenizer.decodeForOutput(token: token),
                            elapsed: CFAbsoluteTimeGetCurrent() - startTime,
                            logprob: logprob))
                    })
                // Publish stats BEFORE the terminal event. The server
                // reads the stats accessor as soon as it sees isEnd;
                // setting stats first keeps the (stream, stats)
                // contract race-free.
                // One terminal event: the stop token id if generation
                // ended on a stop, else -1 (maxTokens reached).
                let sawStop = output.tokens.last.map {
                    capturedStops.contains($0)
                } ?? false
                statsHolder.stats = GenerationStats(
                    promptTokens: capturedPrompt.count,
                    generatedTokens: output.tokens.count,
                    prefillTime: output.prefillSeconds,
                    decodeTime: output.decodeSeconds,
                    hitTokenLimit: GenerationStats.truncated(
                        generated: output.tokens.count, limit: capturedMax, sawStop: sawStop))
                continuation.yield(TokenEvent(
                    tokenId: sawStop ? (output.tokens.last ?? -1) : -1,
                    text: "",
                    elapsed: CFAbsoluteTimeGetCurrent() - startTime,
                    isEnd: true))
                continuation.finish()
            }
        }
        return (stream, { statsHolder.stats })
    }

    private func generateLocateAnything(
        model: LocateAnythingForConditionalGeneration,
        tokenizer: KrillTokenizer,
        messages: [[String: String]],
        params: SamplingParams,
        maxTokens: Int,
        imageData: Data?,
        wantLogprobs: Bool = false,
        topLogprobs: Int = 0
    ) -> (stream: AsyncStream<TokenEvent>, stats: @Sendable () -> GenerationStats?) {
        // Preprocess the image (if any) into the flattened patch batch + the
        // pre-merge (gridH, gridW). The merged token count sizes the
        // `<IMG_CONTEXT>` placeholder run.
        var pixelValues: MLXArray? = nil
        var grid: (Int, Int)? = nil
        var imageTokenCount = 0
        if let imgData = imageData {
            do {
                let prepped = try LocateAnythingImagePreprocessor.preprocess(
                    imgData, config: model.config.visionConfig)
                pixelValues = prepped.patches
                grid = (prepped.gridH, prepped.gridW)
                let mergeArea = model.config.visionConfig.mergeH * model.config.visionConfig.mergeW
                imageTokenCount = (prepped.gridH * prepped.gridW) / mergeArea
            } catch {
                return Self.mediaErrorStream(
                    "Error: LocateAnything-3B image preprocessing failed: \(error)")
            }
        }

        // `<img>`=151666, `</img>`=151667 (added_tokens.json); the image token
        // `<IMG_CONTEXT>` is the model's configured image_token_index.
        let promptTokens = tokenizer.formatLocateAnythingTokenIds(
            messages: messages,
            imageTokenCount: imageTokenCount,
            imageTokenId: model.config.imageTokenIndex,
            imageStartId: 151_666,
            imageEndId: 151_667)
        guard !promptTokens.isEmpty else {
            let empty = AsyncStream<TokenEvent> { c in
                c.yield(TokenEvent(tokenId: 0, text: "", elapsed: 0, isEnd: true)); c.finish()
            }
            return (empty, { nil })
        }

        let stopIds = Self.stopTokenIds(
            modelDirectory: modelDirectory, tokenizerEOS: tokenizer.eosTokenId)
        let statsHolder = StatsHolder()
        struct Captures: @unchecked Sendable {
            let model: LocateAnythingForConditionalGeneration
            let tokenizer: KrillTokenizer
            let pixels: MLXArray?
            let grid: (Int, Int)?
            let prompt: [Int]
            let stops: Set<Int>
            let params: SamplingParams
            let max: Int
        }
        let captures = Captures(
            model: model, tokenizer: tokenizer, pixels: pixelValues, grid: grid,
            prompt: promptTokens, stops: stopIds, params: params, max: maxTokens)

        let stream = AsyncStream<TokenEvent> { continuation in
            Task { [statsHolder, captures] in
                let startTime = CFAbsoluteTimeGetCurrent()
                let output = LocateAnythingRuntime.generate(
                    model: captures.model,
                    promptTokens: captures.prompt,
                    pixelValues: captures.pixels,
                    grid: captures.grid,
                    maxTokens: captures.max,
                    stopIds: captures.stops,
                    params: captures.params,
                    wantLogprobs: wantLogprobs,
                    topLogprobs: topLogprobs,
                    onToken: { token, logprob in
                        guard !captures.stops.contains(token) else { return }
                        continuation.yield(TokenEvent(
                            tokenId: token,
                            text: captures.tokenizer.decodeForOutput(token: token),
                            elapsed: CFAbsoluteTimeGetCurrent() - startTime,
                            logprob: logprob))
                    })
                let sawStop = output.tokens.last.map { captures.stops.contains($0) } ?? false
                statsHolder.stats = GenerationStats(
                    promptTokens: captures.prompt.count,
                    generatedTokens: output.tokens.count,
                    prefillTime: output.prefillSeconds,
                    decodeTime: output.decodeSeconds,
                    hitTokenLimit: GenerationStats.truncated(
                        generated: output.tokens.count, limit: captures.max, sawStop: sawStop))
                continuation.yield(TokenEvent(
                    tokenId: sawStop ? (output.tokens.last ?? -1) : -1,
                    text: "", elapsed: CFAbsoluteTimeGetCurrent() - startTime, isEnd: true))
                continuation.finish()
            }
        }
        return (stream, { statsHolder.stats })
    }

    /// Muse Glimmer image request: preprocess, splice a `<|patch|>` run into
    /// the prompt, then drive `MuseGlimmerRuntime`.
    ///
    /// The prompt is built by INJECTING the placeholder text into the user turn
    /// and re-running `applyChatTemplateTokens`, rather than hand-assembling the
    /// turn structure the way the Qwen/LocateAnything builders do. That is
    /// deliberate: this checkpoint's template renders a dated system block,
    /// reasoning strength and a valid-recipients list, and the direct-ids path
    /// is already verified to reproduce it exactly. `<|patch|>` is an added
    /// token (id 200092 == `config.image_token_id`), so it survives the
    /// round-trip as a single id.
    private func generateMuseGlimmer(
        model: MuseGlimmerForConditionalGeneration,
        tokenizer: KrillTokenizer,
        messages: [[String: String]],
        params: SamplingParams,
        maxTokens: Int,
        imageData: Data?,
        wantLogprobs: Bool = false,
        topLogprobs: Int = 0
    ) -> (stream: AsyncStream<TokenEvent>, stats: @Sendable () -> GenerationStats?) {
        var pixelValues: MLXArray? = nil
        var grid: (t: Int, h: Int, w: Int)? = nil
        var patchCount = 0
        if let imgData = imageData {
            // A text-only Muse Glimmer dump ships no `vision_config` and builds
            // no tower, so it cannot serve an image. Say so instead of failing
            // somewhere deeper.
            guard let visionConfig = model.config.visionConfig else {
                return Self.mediaErrorStream(
                    "Error: this Muse Glimmer checkpoint carries no vision "
                    + "config (text-only build); it cannot process images.")
            }
            do {
                let prepped = try MuseGlimmerImagePreprocessor.preprocess(
                    imgData, vision: visionConfig)
                pixelValues = prepped.patches
                grid = prepped.grid
                patchCount = MuseGlimmerRuntime.placeholderCount(
                    grid: prepped.grid, mergeSize: visionConfig.mergeSize)
            } catch {
                return Self.mediaErrorStream(
                    "Error: Muse Glimmer image preprocessing failed: \(error)")
            }
        }

        // Place the run at the START of the first user turn's content, which is
        // where the template's `render_content` emits `<|patch|>` for an image
        // content part.
        var prepared = messages
        if patchCount > 0,
           let idx = prepared.firstIndex(where: { $0["role"] == "user" }) {
            let run = String(repeating: "<|patch|>", count: patchCount)
            prepared[idx]["content"] = run + (prepared[idx]["content"] ?? "")
        }

        let promptTokens = tokenizer.applyChatTemplateTokens(messages: prepared)
            ?? tokenizer.encodeWithoutExtraBOS(
                tokenizer.applyChatTemplate(messages: prepared))

        // The splice in the model asserts span == feature count. Catch a
        // placeholder/tokenizer disagreement HERE, where it can be reported,
        // instead of as a precondition crash inside the forward.
        let placed = promptTokens.filter { $0 == model.config.imageTokenId }.count
        guard placed == patchCount else {
            return Self.mediaErrorStream(
                "Error: Muse Glimmer prompt carries \(placed) <|patch|> token(s) "
                + "but the image needs \(patchCount). The chat template did not "
                + "round-trip the placeholder run.")
        }
        guard !promptTokens.isEmpty else {
            let empty = AsyncStream<TokenEvent> { c in
                c.yield(TokenEvent(tokenId: 0, text: "", elapsed: 0, isEnd: true)); c.finish()
            }
            return (empty, { nil })
        }

        let stopIds = Self.stopTokenIds(
            modelDirectory: modelDirectory, tokenizerEOS: tokenizer.eosTokenId)
        let statsHolder = StatsHolder()
        struct Captures: @unchecked Sendable {
            let model: MuseGlimmerForConditionalGeneration
            let tokenizer: KrillTokenizer
            let pixels: MLXArray?
            let grid: (t: Int, h: Int, w: Int)?
            let prompt: [Int]
            let stops: Set<Int>
            let params: SamplingParams
            let max: Int
            let mediaHash: String?
        }
        let captures = Captures(
            model: model, tokenizer: tokenizer, pixels: pixelValues, grid: grid,
            prompt: promptTokens, stops: stopIds, params: params, max: maxTokens,
            mediaHash: imageData.map { VisionEncoderCache.key(forImageBytes: $0) })

        let stream = AsyncStream<TokenEvent> { continuation in
            Task { [statsHolder, captures] in
                let startTime = CFAbsoluteTimeGetCurrent()
                let output = MuseGlimmerRuntime.generate(
                    model: captures.model,
                    promptTokens: captures.prompt,
                    pixelValues: captures.pixels,
                    grid: captures.grid,
                    maxTokens: captures.max,
                    stopIds: captures.stops,
                    params: captures.params,
                    mediaHash: captures.mediaHash,
                    wantLogprobs: wantLogprobs,
                    topLogprobs: topLogprobs,
                    onToken: { token, logprob in
                        guard !captures.stops.contains(token) else { return }
                        continuation.yield(TokenEvent(
                            tokenId: token,
                            text: captures.tokenizer.decodeForOutput(token: token),
                            elapsed: CFAbsoluteTimeGetCurrent() - startTime,
                            logprob: logprob))
                    })
                let sawStop = output.tokens.last.map { captures.stops.contains($0) } ?? false
                statsHolder.stats = GenerationStats(
                    promptTokens: captures.prompt.count,
                    generatedTokens: output.tokens.count,
                    prefillTime: output.prefillSeconds,
                    decodeTime: output.decodeSeconds,
                    hitTokenLimit: GenerationStats.truncated(
                        generated: output.tokens.count, limit: captures.max, sawStop: sawStop))
                continuation.yield(TokenEvent(
                    tokenId: sawStop ? (output.tokens.last ?? -1) : -1,
                    text: "", elapsed: CFAbsoluteTimeGetCurrent() - startTime, isEnd: true))
                continuation.finish()
            }
        }
        return (stream, { statsHolder.stats })
    }

    private func generateQwen35VL(
        model: Qwen35VLForConditionalGeneration,
        tokenizer: KrillTokenizer,
        messages: [[String: String]],
        params: SamplingParams,
        maxTokens: Int,
        imageData: Data?,
        enableThinking: Bool,
        reasoningEffort: String? = nil,
        wantLogprobs: Bool = false,
        topLogprobs: Int = 0
    ) -> (stream: AsyncStream<TokenEvent>, stats: @Sendable () -> GenerationStats?) {
        // Preprocess the image (if any) into the flattened patch batch + full
        // patch grid. The merged grid sizes the `<|image_pad|>` run + mRoPE.
        var pixelValues: MLXArray? = nil
        var grid: (t: Int, h: Int, w: Int)? = nil
        var imagePadCount = 0
        if let imgData = imageData {
            do {
                let prepped = try Qwen35VLImagePreprocessor.preprocess(
                    imgData, vision: model.config.visionConfig)
                pixelValues = prepped.patches
                grid = prepped.grid
                let ms = model.config.visionConfig.spatialMergeSize
                imagePadCount = (prepped.grid.h / ms) * (prepped.grid.w / ms)
            } catch {
                return Self.mediaErrorStream(
                    "Error: Qwen3.5-VL image preprocessing failed: \(error)")
            }
        }

        let promptTokens = tokenizer.formatQwen35VLTokenIds(
            messages: messages,
            imagePadCount: imagePadCount,
            imageTokenId: model.config.imageTokenId,
            visionStartTokenId: model.config.visionStartTokenId,
            visionEndTokenId: model.config.visionEndTokenId,
            enableThinking: enableThinking,
            reasoningEffort: reasoningEffort)
        guard !promptTokens.isEmpty else {
            let empty = AsyncStream<TokenEvent> { c in
                c.yield(TokenEvent(tokenId: 0, text: "", elapsed: 0, isEnd: true))
                c.finish()
            }
            return (empty, { nil })
        }

        let stopIds = Self.stopTokenIds(
            modelDirectory: modelDirectory, tokenizerEOS: tokenizer.eosTokenId)
        let mediaHash: String? = imageData.map {
            "img:" + VisionEncoderCache.key(forImageBytes: $0)
        }
        let statsHolder = StatsHolder()

        struct Captures: @unchecked Sendable {
            let model: Qwen35VLForConditionalGeneration
            let tokenizer: KrillTokenizer
            let pixels: MLXArray?
            let grid: (t: Int, h: Int, w: Int)?
            let prompt: [Int]
            let stops: Set<Int>
            let params: SamplingParams
            let max: Int
            let mediaHash: String?
        }
        let captures = Captures(
            model: model, tokenizer: tokenizer, pixels: pixelValues, grid: grid,
            prompt: promptTokens, stops: stopIds, params: params, max: maxTokens,
            mediaHash: mediaHash)

        let stream = AsyncStream<TokenEvent> { continuation in
            Task { [statsHolder, captures] in
                let capturedTokenizer = captures.tokenizer
                let capturedPrompt = captures.prompt
                let capturedStops = captures.stops
                let openerPending = FlagBox(enableThinking)
                let startTime = CFAbsoluteTimeGetCurrent()
                let output = Qwen35VLRuntime.generate(
                    model: captures.model,
                    promptTokens: capturedPrompt,
                    pixelValues: captures.pixels,
                    grid: captures.grid,
                    maxTokens: captures.max,
                    stopIds: capturedStops,
                    params: captures.params,
                    mediaHash: captures.mediaHash,
                    wantLogprobs: wantLogprobs,
                    topLogprobs: topLogprobs,
                    onToken: { token, logprob in
                        guard !capturedStops.contains(token) else { return }
                        // When thinking is on, the template pre-opens the
                        // reasoning block INSIDE the prompt (`<think>\n` after
                        // the assistant cue), so the raw output would carry
                        // only the bare `</think>` close. Re-prepend the
                        // opener so every downstream reasoning parser
                        // (server strip, streaming filter, TUI) sees a
                        // balanced block, exactly as if the model emitted it.
                        var text = capturedTokenizer.decodeForOutput(token: token)
                        if openerPending.value, !text.isEmpty {
                            text = "<think>\n" + text
                            openerPending.value = false
                        }
                        continuation.yield(TokenEvent(
                            tokenId: token,
                            text: text,
                            elapsed: CFAbsoluteTimeGetCurrent() - startTime,
                            logprob: logprob))
                    })
                let sawStop = output.tokens.last.map {
                    capturedStops.contains($0)
                } ?? false
                statsHolder.stats = GenerationStats(
                    promptTokens: capturedPrompt.count,
                    generatedTokens: output.tokens.count,
                    prefillTime: output.prefillSeconds,
                    decodeTime: output.decodeSeconds,
                    hitTokenLimit: GenerationStats.truncated(
                        generated: output.tokens.count, limit: captures.max, sawStop: sawStop))
                continuation.yield(TokenEvent(
                    tokenId: sawStop ? (output.tokens.last ?? -1) : -1,
                    text: "",
                    elapsed: CFAbsoluteTimeGetCurrent() - startTime,
                    isEnd: true))
                continuation.finish()
            }
        }
        return (stream, { statsHolder.stats })
    }

    /// Unload the model from memory and release resources.
    public func unload() {
        // Tear down the continuous batcher first so its background decode loop
        // stops and finishes every in-flight / waiting stream before the model
        // it captured is dropped (its forward closures would otherwise dangle).
        batcherLock.lock()
        let batcher = continuousBatcher
        continuousBatcher = nil
        batcherLock.unlock()
        batcher?.stop()
        loadedModel = nil
        tokenizer = nil
        specDecoder = nil
        draftModelName = nil
        autoUseSpec = false
        loadedAt = nil
    }
}

// MARK: - Batched concurrent decode (live streaming entry)

/// Tiny thread-safe live-stream counter: when every row's consumer has gone
/// away the shared decode Task can stop early. `NSLock`-backed to avoid
/// pulling in another dependency just for one counter.
private final class BatchLiveCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var n: Int
    init(_ n: Int) { self.n = n }
    func decrementReachedZero() -> Bool {
        lock.lock(); defer { lock.unlock() }
        n -= 1
        return n <= 0
    }
}

extension InferenceEngine {
    /// Everything the batched-decode Task needs, bundled into one
    /// `@unchecked Sendable` struct so the Task closure captures a single
    /// value rather than ~12 individual nonisolated ones — the same workaround
    /// `generate(...)`'s `Captures` uses for the Swift 6.2.4 SIL
    /// SendNonSendable crash under `-O`.
    private struct BatchedCaptures: @unchecked Sendable {
        /// Prefix-cache-aware per-row prefill (tokens, fresh caches, the row's
        /// usePrefixCache flag) -> prefill logits. The SAME protocol-typed
        /// closures the continuous batcher uses, so the static cohort and the
        /// live batcher consult the shared prefix cache identically and share the
        /// fp16/int8 dispatch. `useQuantizedKV` selects the per-row cache factory.
        let prefillRow: ([Int], [KVCacheProtocol], Bool) -> MLXArray
        let batchedForward: (MLXArray, [KVCacheProtocol], MLXArray, [Int]) -> MLXArray
        let numLayers: Int
        let useQuantizedKV: Bool
        let tokenizer: KrillTokenizer
        let stopIds: Set<Int>
        let promptRows: [[Int]]
        /// Per-row prefix-cache opt-in, mirroring each `BatchGenRequest`.
        let usePrefixCache: [Bool]
        let samplers: [Sampler]
        let perRowMax: [Int]
        let conts: [AsyncStream<TokenEvent>.Continuation]
        let statsHolders: [StatsHolder]
        /// docs/LOGPROBS_PLAN.md Phase 2, per-row (mirroring `BatchGenRequest`).
        /// A row with `wantLogprobs[r] == false` never enters `sampleWithLogprobs`
        /// — its slice of the per-step logits is sampled exactly as before.
        let wantLogprobs: [Bool]
        let topLogprobs: [Int]
    }

    /// Decode several ragged-length, **text-only** prompts for a plain-causal
    /// family (Llama 3.x / Qwen 2.5-3 dense) in ONE batched forward per step,
    /// streaming each row's tokens to its own `AsyncStream`. The correctness
    /// core — per-row RoPE offsets, left-padded KV stacking, and the additive
    /// pad mask — is the verified Stage B path (`batchedGreedyDecode` /
    /// `teacherForcedBatchedVsSerialMaxDiff`); this adds per-row sampling,
    /// per-row stop/maxTokens, and live streaming on top of it.
    ///
    /// Returns one `(stream, stats)` per request, in request order. Falls back
    /// to per-row serial `generate(...)` when the batched path cannot apply
    /// (unsupported family, nothing loaded, an empty prompt, or a single row)
    /// so the entry is always total-correct regardless of how it is called.
    ///
    /// Scope: fp16 KV, no speculative decode; finished rows stay in the batch
    /// (they simply stop emitting) until every row completes. The shared prefix
    /// cache IS consulted per row at prefill (Stage C4), honoring each row's
    /// `usePrefixCache` - a full hit restores that prompt's KV and forwards only
    /// the last token, identical to a cold prefill, so the stacked decode is
    /// byte-for-byte the same. Shrinking the batch mid-flight and continuous
    /// admission are the continuous batcher (`submitBatched`), not this static
    /// cohort.
    public func generateBatched(_ requests: [BatchGenRequest])
        -> [(stream: AsyncStream<TokenEvent>, stats: @Sendable () -> GenerationStats?)]
    {
        // A fallback row is NOT a batched row - it is the request running
        // alone on the serial path - so it honors that request's own
        // useSpeculative / usePrefixCache rather than forcing them off. This
        // keeps a single-row cohort (or an ineligible model) byte-identical to
        // calling generate() directly. (The true R>1 batched loop below now
        // consults the shared prefix cache per row (Stage C4); it still never
        // runs speculative decode, per the batched-path scope.)
        func serialFallback()
            -> [(stream: AsyncStream<TokenEvent>, stats: @Sendable () -> GenerationStats?)]
        {
            requests.map { r in
                generate(messages: r.messages, params: r.params,
                         maxTokens: r.maxTokens, useSpeculative: r.useSpeculative,
                         usePrefixCache: r.usePrefixCache, contextLimit: r.contextLimit,
                         promptTemplateOverride: r.promptTemplateOverride,
                         wantLogprobs: r.wantLogprobs, topLogprobs: r.topLogprobs)
            }
        }

        guard !requests.isEmpty else { return [] }
        guard requests.count > 1,
              let model = loadedModelForBatching,
              model.batchedDecodeForward != nil,
              let tokenizer, let eosId = tokenizerEOS
        else { return serialFallback() }

        // Per-row prompt tokens, built with the SAME text-path logic as
        // generate() so a batched row reproduces that prompt's solo run.
        var promptRows: [[Int]] = []
        promptRows.reserveCapacity(requests.count)
        for r in requests {
            let toks = buildBatchedPromptTokens(
                messages: r.messages, contextLimit: r.contextLimit,
                promptTemplateOverride: r.promptTemplateOverride, tokenizer: tokenizer)
            guard !toks.isEmpty else { return serialFallback() }
            promptRows.append(toks)
        }

        let R = requests.count
        let stopIds = Self.stopTokenIds(
            modelDirectory: modelDirectory, tokenizerEOS: eosId)

        var conts: [AsyncStream<TokenEvent>.Continuation] = []
        var streams: [AsyncStream<TokenEvent>] = []
        conts.reserveCapacity(R)
        streams.reserveCapacity(R)
        for _ in 0 ..< R {
            var captured: AsyncStream<TokenEvent>.Continuation!
            let s = AsyncStream<TokenEvent> { captured = $0 }
            conts.append(captured)
            streams.append(s)
        }
        let statsHolders = (0 ..< R).map { _ in StatsHolder() }

        let caps = BatchedCaptures(
            prefillRow: protocolPrefillRow(model),
            batchedForward: protocolBatchedForward(model),
            numLayers: model.numLayers,
            useQuantizedKV: useQuantizedBatched(model),
            tokenizer: tokenizer,
            stopIds: stopIds,
            promptRows: promptRows,
            usePrefixCache: requests.map { $0.usePrefixCache },
            samplers: requests.map { Sampler(params: $0.params) },
            // Resolved per row: this path never calls `generate(messages:)`, and
            // the decode loop compares `generated >= perRowMax[r]` directly, so
            // an unresolved sentinel would end the row before its first token.
            perRowMax: requests.enumerated().map { index, request in
                TokenBudget.resolve(
                    requested: request.maxTokens,
                    contextWindow: contextWindow > 0
                        ? Swift.min(contextWindow, request.contextLimit ?? .max)
                        : (request.contextLimit ?? 0),
                    promptTokens: promptRows[index].count,
                    ceiling: TokenBudget.batchedDerivedCeiling)
            },
            conts: conts,
            statsHolders: statsHolders,
            wantLogprobs: requests.map { $0.wantLogprobs },
            topLogprobs: requests.map { $0.topLogprobs })

        // The decode loop runs off the caller's (event-loop) context.
        let task = Task(priority: .userInitiated) { Self.runBatchedDecode(caps) }
        let live = BatchLiveCounter(R)
        for c in conts {
            c.onTermination = { _ in if live.decrementReachedZero() { task.cancel() } }
        }

        return (0 ..< R).map { r in
            (streams[r], { [statsHolders] in statsHolders[r].stats })
        }
    }

    /// Build the prefix-cache-aware per-row prefill closure for the batched
    /// path (Stage C4). Mirrors the dense `generate()` prefill exactly, fp16
    /// only: on a FULL prefix hit (`usePrefixCache` set and the cached prefix
    /// covers the whole prompt) it restores each layer's KV, trims the last
    /// position, and forwards just that token - so the resulting per-row caches
    /// are identical to a cold prefill and the stacked decode is byte-for-byte
    /// the same. On a full-match MISS it tries a shared-prefix (partial) hit:
    /// restore the longest cached prefix this row shares with a recent prefill
    /// and forward only the diverging suffix, so concurrent rows sharing one
    /// scaffold reuse it instead of each re-prefilling (the agentic/RAG win).
    /// Otherwise it prefills cold and stores write-behind (>= 8 tokens). Gemma 4
    /// KV-shared layers leave a suffix of caches empty, so the store skips nil
    /// snapshots and the restore only fills the layers the hit carries - matching
    /// the dense path. Gemma 4 participates in partial reuse here too: the per-row
    /// prefill runs through the SERIAL forward (`prefillForward`), so the
    /// shared-layer suffix-Q RoPE fix applies exactly as on the serial path. (Its
    /// reused cache is numerically correct but bf16-rounding can flip a downstream
    /// greedy tie; dense families stay byte-identical - see
    /// `Gemma4PartialReuseLiveTests` for the standard.) `mediaHash` is nil: the
    /// batched path is text-only (image/audio requests are routed serially).
    /// Whether every span a prefix-cache hit carries can seed the cache it
    /// would be restored into. A `RotatingKVCache` understands window-trimmed
    /// spans (it places them at their absolute position via `totalSeen`); a
    /// full-history `KVCache` does NOT - adopting a trimmed span there would
    /// set its length to the window instead of the true prefix, no-op the
    /// follow-up `truncate(to: count-1)`, and forward the last token at the
    /// wrong RoPE position (silent corruption). Trimmed entries are written by
    /// the serial rotating path; the batched path (standard caches) and a
    /// `KRILL_ROTATING_KV=0` serial run must therefore DECLINE them (treat as
    /// a miss) rather than restore them.
    static func spanCanSeed(
        cache: KVCacheProtocol, spanLength: Int, storedLength: Int
    ) -> Bool {
        cache is RotatingKVCache || spanLength >= storedLength
    }

    /// `spanCanSeed` over every layer a hit carries (layers the hit does not
    /// cover - the Gemma KV-shared empty suffix - pass trivially).
    static func spansCanSeed(hit: PrefixCacheHit, caches: [any KVCacheProtocol]) -> Bool {
        caches.enumerated().allSatisfy { i, cache in
            guard i < hit.keys.count, let k = hit.keys[i].first else { return true }
            return spanCanSeed(cache: cache, spanLength: k.dim(2),
                               storedLength: hit.storedLength)
        }
    }

    private func makeBatchedPrefillRow(
        _ model: LoadedModel
    ) -> ([Int], [RestorableKVCache], Bool) -> MLXArray {
        let modelPrefillForward = model.prefillForward
        let modelForward = model.forward
        let pc = self.prefixCache
        let pcModelId = self.modelId
        let chunkSize = self.prefillChunkSize
        return { tokens, caches, usePrefixCache in
            var cacheHit = false
            // `spansCanSeed`: a window-trimmed entry (serial rotating store) may
            // seed a row's RotatingKVCache layers but never a full-history
            // cache (restoring it there would corrupt the row - see
            // spanCanSeed). Rows allocated from the cacheSpec accept trimmed
            // entries on their rotating layers exactly like the serial path.
            if usePrefixCache,
               let hit = pc.lookup(tokens: tokens, modelId: pcModelId, mediaHash: nil),
               !hit.keys.isEmpty, hit.prefixLength == tokens.count,
               Self.spansCanSeed(hit: hit, caches: caches) {
                for (i, cache) in caches.enumerated() {
                    if i < hit.keys.count, let k = hit.keys[i].first,
                       i < hit.values.count, let v = hit.values[i].first {
                        cache.restore(keys: k, values: v, totalSeen: hit.storedLength)
                    }
                }
                cacheHit = true
            }

            // Shared-prefix reuse: on a full-match miss, restore the longest
            // cached prefix this row shares with a recent prefill and forward
            // only the diverging suffix. This is the concurrent agentic/RAG win
            // - many rows sharing one scaffold each reuse it instead of
            // re-prefilling. Mirrors the serial `generate` path; the batched
            // decode already handles a row whose cache is shorter than its
            // prompt (`epochBaseLen` drives the ragged mask + offsets).
            var partialReuseLen = 0
            if usePrefixCache, !cacheHit,
               let hit = pc.lookupLongestPrefix(tokens: tokens, modelId: pcModelId, mediaHash: nil),
               !hit.keys.isEmpty, hit.prefixLength <= tokens.count,
               Self.spansCanSeed(hit: hit, caches: caches),
               // Rotating layers can only truncate within their retained span
               // (mirrors the serial LCP pre-check): infeasible -> skip reuse,
               // cold chunked prefill. Checked BEFORE restoring.
               {
                   let keep = min(hit.prefixLength, tokens.count - 1)
                   return caches.enumerated().allSatisfy { i, cache in
                       guard cache is RotatingKVCache,
                             i < hit.keys.count, let k = hit.keys[i].first
                       else { return true }
                       return keep >= hit.storedLength - k.dim(2)
                   }
               }() {
                for (i, cache) in caches.enumerated() {
                    if i < hit.keys.count, let k = hit.keys[i].first,
                       i < hit.values.count, let v = hit.values[i].first {
                        cache.restore(keys: k, values: v, totalSeen: hit.storedLength)
                    }
                }
                partialReuseLen = hit.prefixLength
            }

            let toProcess: [Int]
            if cacheHit {
                let trimmed = max(0, tokens.count - 1)
                for cache in caches { cache.truncate(to: trimmed) }
                toProcess = [tokens.last!]
            } else if partialReuseLen > 0 {
                let keep = min(partialReuseLen, tokens.count - 1)
                for cache in caches { cache.truncate(to: keep) }
                toProcess = Array(tokens[keep...])
            } else {
                toProcess = tokens
            }

            let input = MLXArray(toProcess.map { Int32($0) }).reshaped(1, toProcess.count)
            // Chunked so a long concurrent-row prompt does not OOM on MLX's
            // materialized prefill scores (same bound as the serial path).
            let logits = chunkedTextPrefill(
                input: input, caches: caches, chunkSize: chunkSize,
                prefillForward: modelPrefillForward, forward: modelForward)
            MLX.eval(logits)   // realize the cache fills before snapshotting for store

            if usePrefixCache, !cacheHit, tokens.count >= 8 {
                var snapshotKeys: [[MLXArray]] = []
                var snapshotValues: [[MLXArray]] = []
                for cache in caches {
                    if let snap = cache.snapshot() {
                        snapshotKeys.append([snap.keys])
                        snapshotValues.append([snap.values])
                    }
                }
                if !snapshotKeys.isEmpty {
                    pc.store(tokens: tokens, modelId: pcModelId,
                             keys: snapshotKeys, values: snapshotValues, mediaHash: nil)
                }
            }
            return logits
        }
    }

    /// int8 analogue of ``makeBatchedPrefillRow``: the prefix-cache-aware per-row
    /// prefill closure for the QUANTIZED batched path (Stage C4). Mirrors the
    /// int8 serial prefill exactly (`lookupQuantized` / `restoreQuantized` /
    /// `storeQuantized`): a full hit restores each layer's uint8 KV (avoiding a
    /// dequant->requant round trip), trims the last position, and forwards just
    /// that token - so the resulting per-row quantized caches are identical to a
    /// cold int8 prefill and the stacked decode is byte-for-byte the same. On a
    /// full-match miss it tries a shared-prefix (partial) hit
    /// (`lookupLongestPrefixQuantized`): restore the longest shared quantized
    /// prefix and forward only the diverging suffix (the concurrent agentic/RAG
    /// win), otherwise it prefills cold and stores write-behind (>= 8 tokens).
    /// Gemma 4 (the only int8-batched family) participates: the per-row prefill
    /// runs the serial forward, so the shared-layer suffix-Q offset fix applies,
    /// and per-token quantization makes the restored prefix bit-identical (the
    /// bf16 standard in `Gemma4PartialReuseLiveTests` applies to the underlying
    /// compute). Gemma 4 KV-shared layers leave a suffix of caches empty, so the
    /// store skips nil snapshots and the restore fills only the layers the hit
    /// carries.
    private func makeBatchedPrefillRowQuantized(
        _ model: LoadedModel
    ) -> ([Int], [QuantizedKVCache], Bool) -> MLXArray {
        let modelPrefillForward = model.prefillForward
        let modelForward = model.forward
        let pc = self.prefixCache
        let pcModelId = self.modelId
        let chunkSize = self.prefillChunkSize
        return { tokens, caches, usePrefixCache in
            var cacheHit = false
            if usePrefixCache,
               let hit = pc.lookupQuantized(tokens: tokens, modelId: pcModelId, mediaHash: nil),
               !hit.layers.isEmpty, hit.layers.count <= caches.count,
               hit.prefixLength == tokens.count {
                for i in 0 ..< hit.layers.count {
                    caches[i].restoreQuantized(hit.layers[i])
                }
                cacheHit = true
            }

            // Shared-prefix (partial) reuse on a full-match miss, mirroring the
            // int8 serial path: restore the longest shared quantized prefix and
            // forward only the diverging suffix.
            var partialReuseLen = 0
            if usePrefixCache, !cacheHit,
               let hit = pc.lookupLongestPrefixQuantized(tokens: tokens, modelId: pcModelId, mediaHash: nil),
               !hit.layers.isEmpty, hit.layers.count <= caches.count,
               hit.prefixLength <= tokens.count {
                for i in 0 ..< hit.layers.count {
                    caches[i].restoreQuantized(hit.layers[i])
                }
                partialReuseLen = hit.prefixLength
            }

            let toProcess: [Int]
            if cacheHit {
                let trimmed = max(0, tokens.count - 1)
                for cache in caches { cache.truncate(to: trimmed) }
                toProcess = [tokens.last!]
            } else if partialReuseLen > 0 {
                let keep = min(partialReuseLen, tokens.count - 1)
                for cache in caches { cache.truncate(to: keep) }
                toProcess = Array(tokens[keep...])
            } else {
                toProcess = tokens
            }

            let input = MLXArray(toProcess.map { Int32($0) }).reshaped(1, toProcess.count)
            // Chunked so a long concurrent-row prompt does not OOM on MLX's
            // materialized prefill scores (same bound as the serial path).
            let logits = chunkedTextPrefill(
                input: input, caches: caches, chunkSize: chunkSize,
                prefillForward: modelPrefillForward, forward: modelForward)
            MLX.eval(logits)

            if usePrefixCache, !cacheHit, tokens.count >= 8 {
                var snapshots: [QuantizedKVSnapshot] = []
                for cache in caches {
                    if let snap = cache.quantizedSnapshot() { snapshots.append(snap) }
                }
                if !snapshots.isEmpty {
                    pc.storeQuantized(tokens: tokens, modelId: pcModelId,
                                      snapshots: snapshots, mediaHash: nil)
                }
            }
            return logits
        }
    }

    /// Whether the engine should batch this model with int8 KV: int8 is
    /// configured AND a quantized batched forward is wired (Gemma 4). Other
    /// families have no quantized forward, so they batch fp16 - matching their
    /// serial behavior (they also fall back to fp16 KV serially).
    func useQuantizedBatched(_ model: LoadedModel) -> Bool {
        usesQuantizedKVCache && model.batchedDecodeForwardQuantized != nil
    }

    /// Adapt the chosen fp16/int8 prefill closure to the protocol-typed shape
    /// the batcher holds. The batcher allocates caches from the matching factory
    /// (`useQuantizedKV`), so the downcast is always valid.
    private func protocolPrefillRow(
        _ model: LoadedModel
    ) -> ([Int], [KVCacheProtocol], Bool) -> MLXArray {
        if useQuantizedBatched(model) {
            let q = makeBatchedPrefillRowQuantized(model)
            return { toks, caches, upc in q(toks, caches.map { $0 as! QuantizedKVCache }, upc) }
        }
        let f = makeBatchedPrefillRow(model)
        // Rows may mix KVCache (full-attention) and RotatingKVCache (sliding)
        // per the model's cacheSpec; both conform to RestorableKVCache.
        return { toks, caches, upc in f(toks, caches.map { $0 as! RestorableKVCache }, upc) }
    }

    /// Adapt the WINDOWED batched forward (trimmed sliding stacks) to the
    /// protocol-typed shape, or nil when the family does not wire it.
    private func protocolBatchedForwardWindowed(
        _ model: LoadedModel
    ) -> ((MLXArray, [KVCacheProtocol], MLXArray, MLXArray, [Int]) -> MLXArray)? {
        guard let wf = model.batchedDecodeForwardWindowed else { return nil }
        return { inp, caches, mask, smask, offs in
            wf(inp, caches.map { $0 as! KVCache }, mask, smask, offs)
        }
    }

    /// Adapt the chosen fp16/int8 batched forward to the protocol-typed shape.
    private func protocolBatchedForward(
        _ model: LoadedModel
    ) -> (MLXArray, [KVCacheProtocol], MLXArray, [Int]) -> MLXArray {
        if useQuantizedBatched(model), let qf = model.batchedDecodeForwardQuantized {
            return { inp, caches, mask, offs in qf(inp, caches.map { $0 as! QuantizedKVCache }, mask, offs) }
        }
        let ff = model.batchedDecodeForward!
        return { inp, caches, mask, offs in ff(inp, caches.map { $0 as! KVCache }, mask, offs) }
    }

    /// Submit ONE request to the engine's persistent continuous batcher
    /// (follow-up #8, Stage C1) and get back its own `(stream, stats)`. Unlike
    /// `generateBatched` (a static cohort decoded to completion), the batcher
    /// admits this row into the *running* batch between steps and drops finished
    /// rows, so concurrent requests share one decode loop with rolling
    /// admission. The batcher is created lazily on the first eligible call
    /// against the current model (`maxRows` = `KRILL_NUM_PARALLEL`, `windowMs` =
    /// the cold-start gather window) and torn down on `unload()`.
    ///
    /// Returns nil when the loaded model is not batch-eligible (unknown family,
    /// nothing loaded, or an empty prompt) so the caller falls back to serial
    /// `generate(...)`. The batched families are text-only Llama 3.x / Qwen
    /// 2.5-3 dense, Gemma 4 (dense + MoE) and Qwen3 MoE; fp16 KV; the shared
    /// prefix cache IS consulted per row (Stage C4); no speculative decode.
    public func submitBatched(
        _ req: BatchGenRequest, maxRows: Int, windowMs: Int
    ) -> (stream: AsyncStream<TokenEvent>, stats: @Sendable () -> GenerationStats?)? {
        guard let model = loadedModelForBatching,
              model.batchedDecodeForward != nil,
              let tokenizer, let eosId = tokenizerEOS
        else { return nil }
        let promptTokens = buildBatchedPromptTokens(
            messages: req.messages, contextLimit: req.contextLimit,
            promptTemplateOverride: req.promptTemplateOverride, tokenizer: tokenizer)
        guard !promptTokens.isEmpty else { return nil }

        // Resolve the budget HERE too. This path does not go through
        // `generate(messages:)`, so an unresolved sentinel would reach the
        // batcher's `row.generated >= row.maxTokens` as `0 >= -1` and terminate
        // the row before its first token - an empty reply on every batched
        // request. The prompt is already tokenized, so the derived budget can
        // account for it.
        let resolvedMaxTokens = TokenBudget.resolve(
            requested: req.maxTokens,
            contextWindow: contextWindow > 0
                ? Swift.min(contextWindow, req.contextLimit ?? .max)
                : (req.contextLimit ?? 0),
            promptTokens: promptTokens.count,
            ceiling: TokenBudget.batchedDerivedCeiling)

        let stopIds = Self.stopTokenIds(
            modelDirectory: modelDirectory, tokenizerEOS: eosId)

        batcherLock.lock()
        if continuousBatcher == nil {
            let deps = ContinuousBatcher.Deps(
                prefillRow: protocolPrefillRow(model),
                batchedForward: protocolBatchedForward(model),
                // Windowed forward for the trimmed sliding stacked layout
                // (nil for non-Gemma and int8 - rows then stack full-width).
                batchedForwardWindowed: useQuantizedBatched(model)
                    ? nil : protocolBatchedForwardWindowed(model),
                numLayers: model.numLayers,
                useQuantizedKV: useQuantizedBatched(model),
                // Rotating sliding-window caches for the rows (Gemma 4): the
                // per-row prefill and the stacked decode read O(window) KV on
                // sliding layers. nil for every other family (and int8).
                cacheSpec: useQuantizedBatched(model) ? nil : model.cacheSpec,
                decode: { tokenizer.decodeForOutput(token: $0) },
                stopIds: stopIds,
                // Batched n-gram speculation when enabled + fp16 (the spec round
                // commits to fp16 KVCache). Degenerates to one token/round on
                // non-repetitive input, so it never loses to the plain path.
                specEnabled: autoUseNgram && !useQuantizedBatched(model))
            continuousBatcher = ContinuousBatcher(
                deps: deps, maxRows: maxRows, windowMs: windowMs)
        }
        let batcher = continuousBatcher!
        batcherLock.unlock()
        return batcher.submit(
            promptTokens: promptTokens, req: req.withMaxTokens(resolvedMaxTokens))
    }

    /// Build one row's prompt tokens. This is the non-Gemma-4 (plain-causal)
    /// subset of `generate(...)`'s prompt-prep: a created model's `TEMPLATE`
    /// override, else the tokenizer's chat template (token-id path, no lossy
    /// decode→re-encode), else the manual fallback — then the same num_ctx
    /// suffix truncation. The batched path is text-only, so generate()'s
    /// media-placeholder injection (a no-op without media) and its Gemma 4 / VL
    /// branches (never batch-eligible) are intentionally omitted; for a
    /// text-only Llama/Qwen prompt this yields the identical token stream.
    private func buildBatchedPromptTokens(
        messages: [[String: String]], contextLimit: Int?,
        promptTemplateOverride: String?, tokenizer: KrillTokenizer
    ) -> [Int] {
        var built: [Int]
        if let overrideTemplate = promptTemplateOverride,
           !overrideTemplate.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
           let rendered = renderWithOverrideTemplate(overrideTemplate, messages: messages) {
            built = tokenizer.encodeWithoutExtraBOS(rendered)
        } else if let direct = tokenizer.applyChatTemplateTokens(messages: messages) {
            built = direct
        } else {
            built = tokenizer.encodeWithoutExtraBOS(
                tokenizer.applyChatTemplate(messages: messages))
        }
        if let limit = contextLimit, limit > 0, built.count > limit {
            built = Array(built.suffix(limit))
        }
        return built
    }

    /// The shared batched decode loop: per-row prefill, left-padded KV stack,
    /// then one batched forward per step advancing every row by a token, with
    /// per-row sampling / stop / maxTokens and live per-row streaming. Mirrors
    /// the serial standard-decode loop's emit semantics (check the current
    /// token, emit-or-end, then forward to the next) so each row equals its
    /// solo run.
    private static func runBatchedDecode(_ c: BatchedCaptures) {
        let R = c.promptRows.count
        let startTime = CFAbsoluteTimeGetCurrent()

        // Per-row prefill (B=1 path) → per-row cache + first token. The
        // prefix-cache-aware closure restores a full hit's KV (then forwards
        // only the last token, so the cache matches a cold prefill) or prefills
        // cold and stores write-behind, honoring this row's usePrefixCache. It
        // evaluates the logits internally before returning.
        var perRowCaches: [[KVCacheProtocol]] = []
        var lengths: [Int] = []
        var current: [Int] = []
        perRowCaches.reserveCapacity(R)
        lengths.reserveCapacity(R)
        current.reserveCapacity(R)
        // docs/LOGPROBS_PLAN.md Phase 2: the logprob info for `current[r]`
        // (the token about to be emitted at the TOP of the decode loop below),
        // carried one step ahead — the same "compute at sample time, attach at
        // yield time" convention as the plain single-stream loop's
        // `pendingLogprobInfo`. `nil` for a row that never asked for logprobs.
        var pendingLogprobInfo: [TokenLogprobInfo?] = Array(repeating: nil, count: R)
        for (i, tokens) in c.promptRows.enumerated() {
            let caches: [KVCacheProtocol] = c.useQuantizedKV
                ? makeQuantizedKVCaches(numLayers: c.numLayers)
                : makeKVCaches(numLayers: c.numLayers)
            let logits = c.prefillRow(tokens, caches, c.usePrefixCache[i])
            perRowCaches.append(caches)
            lengths.append(tokens.count)
            if c.wantLogprobs[i] {
                let (tok, _, info) = c.samplers[i].sampleWithLogprobs(
                    logits, topLogprobs: c.topLogprobs[i])
                current.append(tok)
                pendingLogprobInfo[i] = info
            } else {
                current.append(c.samplers[i].sample(logits))
            }
        }
        let prefillDuration = CFAbsoluteTimeGetCurrent() - startTime

        let sMax = lengths.max() ?? 0
        let caches = stackCachesLeftPaddedAny(perRow: perRowCaches, lengths: lengths)
        let kDtype = caches.first?.snapshot()?.keys.dtype ?? .float16

        var generated = [Int](repeating: 0, count: R)
        var done = [Bool](repeating: false, count: R)
        // Per row: did it end on a stop token, or run into its ceiling? Only the
        // stop-token branch below sets this, so a row that merely ran out of
        // budget is correctly reported as truncated.
        var rowSawStop = [Bool](repeating: false, count: R)
        var recent: [[Int]] = (0 ..< R).map {
            c.samplers[$0].needsHistory ? Array(c.promptRows[$0].suffix(512)) : []
        }
        let decodeStart = CFAbsoluteTimeGetCurrent()

        // Emit `current[r]` for one row, applying the serial loop's
        // top-of-iteration semantics: maxTokens terminal, stop-token terminal,
        // or a normal text token (with an inline maxTokens terminal when the
        // just-emitted token was the last one).
        func emit(_ r: Int, now: Double) {
            guard !done[r] else { return }
            if generated[r] >= c.perRowMax[r] {
                c.conts[r].yield(TokenEvent(tokenId: -1, text: "", elapsed: now, isEnd: true))
                done[r] = true
                return
            }
            if c.stopIds.contains(current[r]) {
                c.conts[r].yield(TokenEvent(
                    tokenId: current[r], text: "", elapsed: now, isEnd: true))
                done[r] = true
                rowSawStop[r] = true
                return
            }
            let text = c.tokenizer.decodeForOutput(token: current[r])
            c.conts[r].yield(TokenEvent(
                tokenId: current[r], text: text, elapsed: now, logprob: pendingLogprobInfo[r]))
            generated[r] += 1
            if generated[r] >= c.perRowMax[r] {
                c.conts[r].yield(TokenEvent(tokenId: -1, text: "", elapsed: now, isEnd: true))
                done[r] = true
            }
        }

        var step = 0
        let maxStep = (c.perRowMax.max() ?? 0) + 4   // safety bound
        while !done.allSatisfy({ $0 }) {
            if Task.isCancelled { break }
            let now = CFAbsoluteTimeGetCurrent() - startTime
            for r in 0 ..< R { emit(r, now: now) }
            if done.allSatisfy({ $0 }) { break }

            // One batched forward advances every row by one token. Done rows
            // stay in the batch (their output is ignored) — the v1 no-shrink
            // simplification — so the stacked layout / offsets stay aligned.
            let rowOffsets = (0 ..< R).map { lengths[$0] + step }
            let totalLen = sMax + step + 1
            let mask = buildBatchedDecodeMask(
                lengths: lengths, sMax: sMax, totalLen: totalLen, dtype: kDtype)
            let input = MLXArray(current.map { Int32($0) }).reshaped(R, 1)
            let logits = c.batchedForward(input, caches, mask, rowOffsets)
            MLX.eval(logits)
            for r in 0 ..< R {
                let rowLogits = logits[r ..< (r + 1)]
                // Only a row with `wantLogprobs[r]` pays for a log-softmax here
                // — `rowLogits` is already this row's own slice, so no other
                // row's data is ever touched by this branch.
                if c.samplers[r].needsHistory {
                    if !done[r] { recent[r].append(current[r]) }
                    if c.wantLogprobs[r] {
                        let (tok, _, info) = c.samplers[r].sampleWithLogprobs(
                            rowLogits, recent: recent[r], topLogprobs: c.topLogprobs[r])
                        current[r] = tok
                        pendingLogprobInfo[r] = info
                    } else {
                        current[r] = c.samplers[r].sample(rowLogits, recent: recent[r])
                    }
                } else if c.wantLogprobs[r] {
                    let (tok, _, info) = c.samplers[r].sampleWithLogprobs(
                        rowLogits, topLogprobs: c.topLogprobs[r])
                    current[r] = tok
                    pendingLogprobInfo[r] = info
                } else {
                    current[r] = c.samplers[r].sample(rowLogits)
                }
            }
            step += 1
            if step > maxStep { break }
        }
        let decodeDuration = CFAbsoluteTimeGetCurrent() - decodeStart

        let end = CFAbsoluteTimeGetCurrent() - startTime
        for r in 0 ..< R {
            // A row that did not reach a natural terminal (cancel / safety
            // bound) still gets a terminal event so consumers always see one.
            if !done[r] {
                c.conts[r].yield(TokenEvent(tokenId: -1, text: "", elapsed: end, isEnd: true))
            }
            c.statsHolders[r].stats = GenerationStats(
                promptTokens: lengths[r], generatedTokens: generated[r],
                prefillTime: prefillDuration, decodeTime: decodeDuration,
                // Batched rows carry their own ceiling; a row that reached it
                // was cut off just as a single-stream generation would be.
                hitTokenLimit: GenerationStats.truncated(
                    generated: generated[r], limit: c.perRowMax[r], sawStop: rowSawStop[r]))
            c.conts[r].finish()
        }
    }
}
