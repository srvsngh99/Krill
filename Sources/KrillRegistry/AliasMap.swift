import Foundation

/// Curated alias map: short model names -> HuggingFace repos.
///
/// These are the recommended MLX-quantized models from mlx-community
/// for each supported family. krill pull <alias> resolves through
/// this map before falling back to treating the input as a raw HF repo path.
public struct AliasMap: Sendable {
    /// Resolve a model name to a HuggingFace repo path.
    ///
    /// Priority:
    /// 1. Exact match in the built-in alias map
    /// 2. Exact match in the on-disk catalog cache, when a `catalog`
    ///    store is supplied (lets models be added without rebuilding)
    /// 3. Treat as raw HF repo path if it contains "/"
    /// 4. Return nil (not found)
    ///
    /// The built-in map always wins over the catalog, so a catalog can
    /// never silently shadow a curated, tested alias.
    public static func resolve(
        _ name: String, catalog: ModelCatalogStore? = nil
    ) -> ResolvedModel? {
        let normalized = name.lowercased().trimmingCharacters(in: .whitespaces)

        if normalized == dmjepa.repo.lowercased() { return dmjepa }

        // Direct alias match (built-in, curated map).
        if let entry = aliases[normalized] {
            return entry
        }
        if normalized == "fastino/glide-0.4b" { return aliases["glide-0.4b"] }

        // Catalog fallback: a model added via `krill catalog` without
        // a binary rebuild. Only consulted when a store is supplied.
        if let fromCatalog = catalog?.resolve(normalized) {
            return fromCatalog
        }

        // If it looks like a HF repo path (org/name), use directly
        if name.contains("/") {
            return ResolvedModel(
                repo: name,
                name: name.split(separator: "/").last.map(String.init) ?? name,
                family: .llama,  // will be detected from config.json
                params: "?",
                quant: "4bit",
                context: 8192
            )
        }

        return nil
    }

    /// All available aliases for display.
    public static var allAliases: [(shortName: String, model: ResolvedModel)] {
        aliases.sorted { $0.key < $1.key }.map { ($0.key, $0.value) }
    }

    static let dmjepa = ResolvedModel(
        repo: "DangerLabs/DM-JEPA", name: "dm-jepa", family: .decision,
        params: "0.16B", quant: "fp32", context: 16384)
}

/// A resolved model reference from the alias map.
public struct ResolvedModel: Sendable {
    public let repo: String
    public let name: String
    public let family: ModelFamily
    public let params: String
    public let quant: String
    public let context: Int
    /// Optional per-alias tool-call PARSER override (e.g. "pythonic"). When set,
    /// `ToolCalling.ToolFormat.forModel` uses it instead of the family default
    /// for PARSING only; the inject/prompt still follows the family template.
    /// Stored as a String to keep KrillRegistry free of a KrillTooling import.
    /// Valid values: hermes, gemma4, llama, qwen, mistral, phi, pythonic.
    public let toolFormat: String?

    public init(
        repo: String, name: String, family: ModelFamily, params: String,
        quant: String, context: Int, toolFormat: String? = nil
    ) {
        self.repo = repo
        self.name = name
        self.family = family
        self.params = params
        self.quant = quant
        self.context = context
        self.toolFormat = toolFormat
    }
}

// MARK: - Alias Database

private let aliases: [String: ResolvedModel] = [
    "dm-jepa": AliasMap.dmjepa,
    "glide-0.4b": ResolvedModel(
        repo: "fastino/GLiDE-0.4B",
        name: "glide-0.4b", family: .decision, params: "0.4B", quant: "bf16", context: 7999),
    // Llama 3.2
    "llama-3.2-1b": ResolvedModel(
        repo: "mlx-community/Llama-3.2-1B-Instruct-4bit",
        name: "llama-3.2-1b", family: .llama, params: "1B", quant: "4bit", context: 131072),
    "llama-3.2-3b": ResolvedModel(
        repo: "mlx-community/Llama-3.2-3B-Instruct-4bit",
        name: "llama-3.2-3b", family: .llama, params: "3B", quant: "4bit", context: 131072),

    // Llama 3.1
    "llama-3.1-8b": ResolvedModel(
        repo: "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
        name: "llama-3.1-8b", family: .llama, params: "8B", quant: "4bit", context: 131072),

    // Qwen 2.5
    "qwen2.5-0.5b": ResolvedModel(
        repo: "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
        name: "qwen2.5-0.5b", family: .qwen, params: "0.5B", quant: "4bit", context: 32768),
    "qwen2.5-1.5b": ResolvedModel(
        repo: "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        name: "qwen2.5-1.5b", family: .qwen, params: "1.5B", quant: "4bit", context: 32768),
    "qwen2.5-3b": ResolvedModel(
        repo: "mlx-community/Qwen2.5-3B-Instruct-4bit",
        name: "qwen2.5-3b", family: .qwen, params: "3B", quant: "4bit", context: 32768),
    "qwen2.5-7b": ResolvedModel(
        repo: "mlx-community/Qwen2.5-7B-Instruct-4bit",
        name: "qwen2.5-7b", family: .qwen, params: "7B", quant: "4bit", context: 131072),
    "qwen2.5-14b": ResolvedModel(
        repo: "mlx-community/Qwen2.5-14B-Instruct-4bit",
        name: "qwen2.5-14b", family: .qwen, params: "14B", quant: "4bit", context: 131072),
    // NVIDIA LocateAnything-3B visual-grounding VLM (MoonViT vision + Qwen2.5-3B).
    // Points at our mixed-precision nvfp4 MLX build (g16 base + o_proj/down_proj
    // @8-bit affine, vision fp) — ~3.1GB, grounding-parity with bf16, and it
    // ships tokenizer.json (the upstream repo has only the slow BPE). NVIDIA
    // non-commercial research license.
    "locateanything-3b": ResolvedModel(
        repo: "srv-sngh/LocateAnything-3B-mlx-nvfp4",
        name: "locateanything-3b", family: .locateAnything, params: "3B", quant: "nvfp4", context: 32768),

    "lfm3-1.7b": ResolvedModel(
        repo: "LiquidAI/LFM3-1.7B-MLX-4bit",
        name: "lfm3-1.7b", family: .lfm3, params: "1.7B", quant: "4bit", context: 262144),

    // Nanbeige 4.2 3B: a LOOPED transformer - 22 blocks run twice over the same
    // weights for 44 effective layers, so it holds 44 KV cache slots and decodes
    // at roughly half the speed its parameter count suggests. Points at our
    // nvfp4 MLX build (~2.3GB from 8.3GB bf16). An agentic/reasoning model: its
    // template opens the assistant turn inside `<think>`, so a small
    // `--max-tokens` returns an EMPTY reply (the block never closes) - budget
    // thousands of tokens. Apache 2.0.
    "nanbeige-4.2-3b": ResolvedModel(
        repo: "srv-sngh/Nanbeige4.2-3B-mlx-nvfp4",
        name: "nanbeige-4.2-3b", family: .nanbeige, params: "3B", quant: "nvfp4", context: 262144),

    // Meta Muse Glimmer 30B (Apache 2.0, released 2026-08). Dense 52-layer
    // decoder with output-gated attention and a 3:1 sliding(2048)/NoPE-full
    // layer mix, plus a ~1.8B ViT-G/14 perception encoder. Points at the
    // mlx-community 4-bit build — the SMALLEST published MLX variant at
    // 19.4 GB, so this needs a 32GB+ (realistically 48GB) machine; there is no
    // sub-4-bit MLX conversion. The runtime is parity-gated on a synthetic
    // checkpoint but has never been run on these real weights (see
    // ModelCapabilities.supportTier), so the first real load is unproven.
    "muse-glimmer-30b": ResolvedModel(
        repo: "mlx-community/Muse-Glimmer-30B-4bit",
        name: "muse-glimmer-30b", family: .museGlimmer, params: "30B", quant: "4bit",
        context: 131072),

    // Qwen 3 (dense variants; MoE variants tracked under WS6)
    // Architecture delta vs Qwen 2.5: no QKV bias, per-head q_norm/k_norm
    // before RoPE, tied embeddings, explicit head_dim. Same Qwen family
    // dispatch + the QwenConfig flags detected from `model_type: qwen3`.
    "qwen3-0.6b": ResolvedModel(
        repo: "mlx-community/Qwen3-0.6B-4bit",
        name: "qwen3-0.6b", family: .qwen, params: "0.6B", quant: "4bit", context: 40960),
    "qwen3-1.7b": ResolvedModel(
        repo: "mlx-community/Qwen3-1.7B-4bit",
        name: "qwen3-1.7b", family: .qwen, params: "1.7B", quant: "4bit", context: 40960),
    "qwen3-4b": ResolvedModel(
        repo: "mlx-community/Qwen3-4B-4bit",
        name: "qwen3-4b", family: .qwen, params: "4B", quant: "4bit", context: 40960),
    "qwen3-8b": ResolvedModel(
        repo: "mlx-community/Qwen3-8B-4bit",
        name: "qwen3-8b", family: .qwen, params: "8B", quant: "4bit", context: 40960),
    "qwen3-14b": ResolvedModel(
        repo: "mlx-community/Qwen3-14B-4bit",
        name: "qwen3-14b", family: .qwen, params: "14B", quant: "4bit", context: 40960),

    // Qwen 2.5-VL vision-language (WS5 foundation tier: family
    // detection + clear rejection only; native vision tower lands
    // in follow-up PRs).
    "qwen2.5-vl-3b": ResolvedModel(
        repo: "mlx-community/Qwen2.5-VL-3B-Instruct-4bit",
        name: "qwen2.5-vl-3b", family: .qwen25vl, params: "3B", quant: "4bit", context: 128000),
    "qwen2.5-vl-7b": ResolvedModel(
        repo: "mlx-community/Qwen2.5-VL-7B-Instruct-4bit",
        name: "qwen2.5-vl-7b", family: .qwen25vl, params: "7B", quant: "4bit", context: 128000),
    "qwen2.5-vl-32b": ResolvedModel(
        repo: "mlx-community/Qwen2.5-VL-32B-Instruct-4bit",
        name: "qwen2.5-vl-32b", family: .qwen25vl, params: "32B", quant: "4bit", context: 128000),

    // Ornith-9B (qwen3_5): Qwen3-Next-class hybrid (GatedDeltaNet
    // linear-attention + full attention). Native text decoder; the
    // vision tower is deferred to mlx_vlm. `repo` points at the Krill-ready
    // affine-int4 quant we publish under srv-sngh (linked to the upstream
    // `deepreinforce-ai/Ornith-1.0-9B`); see the HF-publish step.
    "ornith-9b": ResolvedModel(
        repo: "srv-sngh/Ornith-1.0-9B-MLX-4bit",
        name: "ornith-9b", family: .qwen35, params: "9B", quant: "4bit", context: 262144),
    "ornith-1.5-35b": ResolvedModel(
        repo: "ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit",
        name: "ornith-1.5-35b", family: .qwen35MoE, params: "35B-A3B", quant: "4bit", context: 262144),
    // nvfp4 mixed-precision build (g16 base + down_proj/o_proj @8-bit, vision
    // preserved); same complete-VLM weights, smaller/faster than the int4.
    "ornith-9b-nvfp4": ResolvedModel(
        repo: "srv-sngh/Ornith-9B-mlx-nvfp4",
        name: "ornith-9b-nvfp4", family: .qwen35, params: "9B", quant: "nvfp4", context: 262144),

    // Qwythos-9B (qwen3_5): same Qwen3.5-class hybrid arch as Ornith — runs on
    // the native GatedDeltaNet + full-attention text decoder; vision deferred to
    // mlx_vlm. Mixed-precision nvfp4 build (g16 base + down_proj/o_proj @8-bit,
    // vision preserved) published under srv-sngh, from the upstream
    // `empero-ai/Qwythos-9B-Claude-Mythos-5-1M`.
    "qwythos-9b-nvfp4": ResolvedModel(
        repo: "srv-sngh/Qwythos-9B-Claude-Mythos-5-1M-mlx-nvfp4",
        name: "qwythos-9b-nvfp4", family: .qwen35, params: "9B", quant: "nvfp4", context: 262144),

    // Qwen3.8-27B (Aug 2026): Alibaba's own qwen3_5-class model — the same
    // hybrid 3×GatedDeltaNet→1×gated-attention decoder Ornith/Qwythos use, scaled
    // to 64 layers / 5120 hidden, plus the identical Qwen3-VL vision tower. Runs
    // on Krill's native `.qwen35` runtime with no architecture work; `mrope_section`
    // is [11,11,10] for both. Affine int4 gs64 (vision preserved bf16, MTP head
    // stripped), mirrored under srv-sngh from `mlx-community/Qwen3.8-27B-4bit`.
    // NOTE: ~16.1 GiB resident — it fits a 24 GB box but leaves little headroom;
    // expect memory pressure under concurrent load.
    "qwen3.8-27b": ResolvedModel(
        repo: "srv-sngh/Qwen3.8-27B-mlx-4bit",
        name: "qwen3.8-27b", family: .qwen35, params: "27B", quant: "4bit", context: 262144),

    // Qwen3.5-4B (2026): Alibaba's small qwen3_5-class model — same hybrid
    // decoder as Ornith/Qwythos/Qwen3.8-27B, scaled to 32 layers / 2560
    // hidden. Weight layout already matches `loadQwen35VL` (mlx_vlm-style) —
    // no repackaging needed, so this points straight at
    // `mlx-community/Qwen3.5-4B-MLX-4bit`. ~2.8 GiB on disk.
    //
    // UNLIKE the larger members, this checkpoint uses TIED embeddings
    // (`text_config.tie_word_embeddings: true`) with no `lm_head.*` weight —
    // see the `Qwen35ForCausalLM.lmHead` doc comment and this PR for the fix
    // that was needed. Verified via a real `krill run`/`krill serve` load
    // test: coherent chat + reasoning, correct arithmetic.
    "qwen3.5-4b": ResolvedModel(
        repo: "mlx-community/Qwen3.5-4B-MLX-4bit",
        name: "qwen3.5-4b", family: .qwen35, params: "4B", quant: "4bit", context: 262144),

    // Prism ML Ternary-Bonsai-2-27B (2026): a from-scratch ternary requant of
    // Alibaba's Qwen3.8-27B - architecture UNCHANGED (same Qwen3-Next-class
    // hybrid decoder, ~75% GatedDeltaNet linear-attention / ~25% full
    // attention), but 402 weight matrices carry a blockwise Hadamard
    // rotation folded into their affine 2-bit/group-128 quantization (a true
    // ~1.72 bits/weight; MLX's per-group scale+bias container stores it at
    // ~2.25 bits/weight nominal, config declares `bits: 2`). 27.36B total
    // params (24.35B backbone + 2.54B embed/lm_head + 0.46B vision tower).
    // `family: .prismHadamardQwen35` routes to `loadPrismHadamardQwen35`
    // (PrismHadamardQwen35.swift), NOT the generic `.qwen35` path - an
    // ordinary affine load silently produces garbage (the Hadamard rotation
    // must be undone on ACTIVATIONS at inference; it is not baked into the
    // stored weights). Bisected against an mlx_lm-based reference: fwht /
    // embedding-inverse / logits all match to ~1e-6-3e-6 with the correct
    // argmax, cached decode is self-consistent with cacheless, and real
    // generation is coherent (see PrismHadamardReferenceParityTests). TEXT-
    // ONLY in Krill: the pack ships a 333-tensor vision tower, but it sits
    // outside the Hadamard manifest and this loader drops it - see
    // ModelCapabilities (deliberately no `.visionInput`). Apache 2.0.
    "bonsai-2-27b": ResolvedModel(
        repo: "prism-ml/Ternary-Bonsai-2-27B-mlx-2bit",
        name: "bonsai-2-27b", family: .prismHadamardQwen35, params: "27B", quant: "2bit",
        context: 262144),

    // Unlimited-OCR (DeepSeek-OCR): native multimodal OCR runtime — DeepSeek-MoE
    // backbone (nvfp4 experts) + native DeepEncoder vision tower (SAM-ViT-B +
    // CLIP-L + projector, 8-bit). Mixed-precision Krill blob published under
    // srv-sngh (from `baidu/Unlimited-OCR`). `krill run unlimited-ocr --image
    // <page> "document parsing."` parses documents/images to grounded text.
    "unlimited-ocr": ResolvedModel(
        repo: "srv-sngh/Unlimited-OCR-mixed-nvfp4",
        name: "unlimited-ocr", family: .unlimitedOcr, params: "3B", quant: "nvfp4", context: 32768),

    // Mixture-of-experts (WS6 foundation tier: family detection +
    // clear rejection only; router + expert dispatch lands in
    // follow-up PRs).
    "laguna-xs.2": ResolvedModel(
        repo: "mlx-community/Laguna-XS.2-4bit",
        name: "laguna-xs.2", family: .laguna, params: "33B-A3B", quant: "4bit", context: 131072),
    "mixtral-8x7b": ResolvedModel(
        repo: "mlx-community/Mixtral-8x7B-Instruct-v0.1-4bit",
        name: "mixtral-8x7b", family: .moe, params: "8x7B", quant: "4bit", context: 32768),
    "qwen3-30b-a3b": ResolvedModel(
        repo: "mlx-community/Qwen3-30B-A3B-4bit",
        name: "qwen3-30b-a3b", family: .moe, params: "30B-A3B", quant: "4bit", context: 40960),
    "olmoe-1b-7b": ResolvedModel(
        repo: "mlx-community/OLMoE-1B-7B-0924-Instruct-4bit",
        name: "olmoe-1b-7b", family: .moe, params: "1B-7B", quant: "4bit", context: 4096),

    // Mistral
    "mistral-7b": ResolvedModel(
        repo: "mlx-community/Mistral-7B-Instruct-v0.3-4bit",
        name: "mistral-7b", family: .mistral, params: "7B", quant: "4bit", context: 32768),

    // Gemma 2
    "gemma-2-2b": ResolvedModel(
        repo: "mlx-community/gemma-2-2b-it-4bit",
        name: "gemma-2-2b", family: .gemma, params: "2B", quant: "4bit", context: 8192),
    "gemma-2-9b": ResolvedModel(
        repo: "mlx-community/gemma-2-9b-it-4bit",
        name: "gemma-2-9b", family: .gemma, params: "9B", quant: "4bit", context: 8192),

    // Phi-3/4
    "phi-3-mini": ResolvedModel(
        repo: "mlx-community/Phi-3-mini-4k-instruct-4bit",
        name: "phi-3-mini", family: .phi, params: "3.8B", quant: "4bit", context: 4096),
    "phi-4-mini": ResolvedModel(
        repo: "mlx-community/phi-4-mini-instruct-4bit",
        name: "phi-4-mini", family: .phi, params: "3.8B", quant: "4bit", context: 131072),

    // DeepSeek R1 Distill (dense models - use Qwen/Llama architecture)
    "deepseek-r1-7b": ResolvedModel(
        repo: "mlx-community/DeepSeek-R1-Distill-Qwen-7B-4bit",
        name: "deepseek-r1-7b", family: .qwen, params: "7B", quant: "4bit", context: 131072),
    "deepseek-r1-14b": ResolvedModel(
        repo: "mlx-community/DeepSeek-R1-Distill-Qwen-14B-4bit",
        name: "deepseek-r1-14b", family: .qwen, params: "14B", quant: "4bit", context: 131072),
    "deepseek-r1-8b": ResolvedModel(
        repo: "mlx-community/DeepSeek-R1-Distill-Llama-8B-4bit",
        name: "deepseek-r1-8b", family: .llama, params: "8B", quant: "4bit", context: 131072),

    // Gemma 4 (all variants - text mode)
    "gemma-4-e2b": ResolvedModel(
        repo: "mlx-community/gemma-4-e2b-it-4bit",
        name: "gemma-4-e2b", family: .gemma4, params: "2B", quant: "4bit", context: 131072),
    "gemma-4-e4b": ResolvedModel(
        repo: "mlx-community/gemma-4-e4b-it-4bit",
        name: "gemma-4-e4b", family: .gemma4, params: "4B", quant: "4bit", context: 131072),
    // Gemma 4 12B "unified" (released 2026-06-03): the encoder-free
    // multimodal SKU. `family: .gemma4Unified` routes it to the
    // `Gemma4UnifiedModel` loader (raw-patch / raw-audio linear front-ends
    // over the shared dense Gemma 4 backbone), NOT the SigLIP/USM path the
    // e2b/e4b/.gemma4 entries use. Trained window 131072 (the checkpoint's
    // max_position_embeddings; an earlier 262144 here was the vocab size).
    "gemma-4-12b": ResolvedModel(
        repo: "mlx-community/gemma-4-12B-it-4bit",
        name: "gemma-4-12b", family: .gemma4Unified, params: "12B", quant: "4bit",
        context: 131072),
    // Community coding/reasoning fine-tune of gemma-4-12B-it, served natively in
    // MLX. Converted GGUF-free from the upstream NVFP4 safetensors
    // (compressed-tensors) via tools/convert_gemma4_compressed_nvfp4_to_bf16.py
    // + tools/requant_gemma4_nvfp4.py (the proven mixed-nvfp4 recipe: 8-bit
    // o_proj + vision/audio projectors). Same `gemma4_unified` backbone as
    // gemma-4-12b - see docs/GEMMA4_12B_CODER_FINETUNE.md.
    "gemma-4-12b-coder": ResolvedModel(
        repo: "srv-sngh/gemma-4-12B-coder-fable5-composer2.5-nvfp4",
        name: "gemma-4-12b-coder", family: .gemma4Unified, params: "12B",
        quant: "nvfp4", context: 131072),
    // Community AGENTIC fine-tune of gemma-4-12B-it (tool-use / tau2), served
    // natively in MLX. Converted from bf16 safetensors -> MLX-layout key remap
    // -> the proven mixed-nvfp4 requant (8-bit o_proj + vision/audio projectors).
    // Same `gemma4_unified` backbone - see docs/GEMMA4_12B_AGENTIC_FINETUNE.md.
    // No toolFormat override: this finetune emits the gemma4 SENTINEL
    // (`<|tool_call>call:NAME{json}<tool_call|>`), not pythonic, so it uses the
    // family gemma4 parser plus the robust default (name-recovery for its
    // `tools__name__arg__val` manglings, casing canonicalization, and the
    // pythonic fallback). Verified by the cross-family agentic benchmark.
    "gemma-4-12b-agentic": ResolvedModel(
        repo: "srv-sngh/gemma-4-12B-agentic-fable5-composer2.5-v2-nvfp4",
        name: "gemma-4-12b-agentic", family: .gemma4Unified, params: "12B",
        quant: "nvfp4", context: 131072),
    // Google's Gemma 4 lineup is E2B / E4B / 12B (unified) / 26B-A4B / 31B.
    // 26B-A4B and 31B are not aliased here yet (the `Gemma4Model` loader is
    // currently e2b-shape-specific) - see docs/FOLLOWUPS_AGENT_DOGFOOD.md §1.

    // GLM-4 (legacy ChatGLM architecture -> `.glm` / `loadGLM`)
    "glm-4-9b": ResolvedModel(
        repo: "mlx-community/glm-4-9b-chat-4bit",
        name: "glm-4-9b", family: .glm, params: "9B", quant: "4bit", context: 131072),

    "glm-4.7-flash": ResolvedModel(
        repo: "mlx-community/GLM-4.7-Flash-4bit",
        name: "glm-4.7-flash", family: .glm4MoeLite, params: "30B", quant: "4bit", context: 202752),

    // GLM-4-0414 / GLM-Z1 generation (arch Glm4ForCausalLM -> `.glm4` /
    // `loadGlm4`, the native Swift+MLX runtime in Glm4Model.swift). mlx-community
    // already hosts these MLX weights, so the aliases point straight at them.
    "glm-4-9b-0414": ResolvedModel(
        repo: "mlx-community/GLM-4-9B-0414-4bit",
        name: "glm-4-9b-0414", family: .glm4, params: "9B", quant: "4bit", context: 32768),
    "glm-z1-9b": ResolvedModel(
        repo: "mlx-community/GLM-Z1-9B-0414-4bit",
        name: "glm-z1-9b", family: .glm4, params: "9B", quant: "4bit", context: 32768),
    "glm-4-32b-0414": ResolvedModel(
        repo: "mlx-community/GLM-4-32B-0414-4bit",
        name: "glm-4-32b-0414", family: .glm4, params: "32B", quant: "4bit", context: 32768),

    // Sentence-embedding models (dedicated encoders for /api/embed,
    // /v1/embeddings). Original sentence-transformers/BAAI repos ship
    // model.safetensors + tokenizer.json, loaded by EmbeddingEngine.
    "all-minilm": ResolvedModel(
        repo: "sentence-transformers/all-MiniLM-L6-v2",
        name: "all-minilm", family: .bert, params: "23M", quant: "fp32", context: 512),
    "all-minilm-l6-v2": ResolvedModel(
        repo: "sentence-transformers/all-MiniLM-L6-v2",
        name: "all-minilm-l6-v2", family: .bert, params: "23M", quant: "fp32", context: 512),
    "bge-small-en": ResolvedModel(
        repo: "BAAI/bge-small-en-v1.5",
        name: "bge-small-en", family: .bert, params: "33M", quant: "fp32", context: 512),
    "bge-base-en": ResolvedModel(
        repo: "BAAI/bge-base-en-v1.5",
        name: "bge-base-en", family: .bert, params: "109M", quant: "fp32", context: 512),

    // EmbeddingGemma 2 (Google, Apache-2.0): Gemma-4-derived bidirectional
    // embedder; text, image, audio and video inputs (768/512/256/128 MRL dims,
    // 8K context). The vision and audio towers load lazily on first media
    // input. See docs/EMBEDDINGGEMMA2.md. 1.49 GB bf16; computed in fp32 by default.
    "embeddinggemma-2": ResolvedModel(
        repo: "google/embeddinggemma-2",
        name: "embeddinggemma-2", family: .bert, params: "740M", quant: "bf16", context: 8192),
    // Quantized EmbeddingGemma 2 builds (`krill quantize`, recipes in
    // docs/EMBEDDINGGEMMA2.md): mxfp8 keeps the text layers and the vision
    // attention dense (~1.01 GB); nvfp4 quantizes every linear (~0.44 GB).
    "embeddinggemma-2-mxfp8": ResolvedModel(
        repo: "srv-sngh/embeddinggemma-2-mlx-mixed-mxfp8",
        name: "embeddinggemma-2-mxfp8", family: .bert, params: "740M", quant: "mxfp8", context: 8192),
    "embeddinggemma-2-nvfp4": ResolvedModel(
        repo: "srv-sngh/embeddinggemma-2-mlx-nvfp4",
        name: "embeddinggemma-2-nvfp4", family: .bert, params: "740M", quant: "nvfp4", context: 8192),
    // The affine ladder (`krill quantize --bits N`, measured gate in
    // docs/bench/embeddinggemma2-2026-10-08.md). "dyn" builds keep the measured
    // most sensitive tensors at 8-bit.
    "embeddinggemma-2-8bit": ResolvedModel(
        repo: "srv-sngh/embeddinggemma-2-mlx-8bit",
        name: "embeddinggemma-2-8bit", family: .bert, params: "740M", quant: "8bit", context: 8192),
    "embeddinggemma-2-6bit": ResolvedModel(
        repo: "srv-sngh/embeddinggemma-2-mlx-6bit",
        name: "embeddinggemma-2-6bit", family: .bert, params: "740M", quant: "6bit", context: 8192),
    "embeddinggemma-2-6bit-dyn": ResolvedModel(
        repo: "srv-sngh/embeddinggemma-2-mlx-6bit-dyn",
        name: "embeddinggemma-2-6bit-dyn", family: .bert, params: "740M", quant: "6bit-dyn", context: 8192),
    "embeddinggemma-2-5bit": ResolvedModel(
        repo: "srv-sngh/embeddinggemma-2-mlx-5bit",
        name: "embeddinggemma-2-5bit", family: .bert, params: "740M", quant: "5bit", context: 8192),
    "embeddinggemma-2-4bit-g32": ResolvedModel(
        repo: "srv-sngh/embeddinggemma-2-mlx-4bit-g32",
        name: "embeddinggemma-2-4bit-g32", family: .bert, params: "740M", quant: "4bit-g32", context: 8192),
    "embeddinggemma-2-4bit-dyn": ResolvedModel(
        repo: "srv-sngh/embeddinggemma-2-mlx-4bit-dyn",
        name: "embeddinggemma-2-4bit-dyn", family: .bert, params: "740M", quant: "4bit-dyn", context: 8192),
    "embeddinggemma-2-4bit-dyn-text": ResolvedModel(
        repo: "srv-sngh/embeddinggemma-2-mlx-4bit-dyn-text",
        name: "embeddinggemma-2-4bit-dyn-text", family: .bert, params: "740M", quant: "4bit-dyn-text", context: 8192),

    // MPNet encoder: relative-attention-bias backbone (not vanilla BERT),
    // routed to MPNetEmbeddingModel by model_type. 768-dim, mean pooling.
    "all-mpnet-base-v2": ResolvedModel(
        repo: "sentence-transformers/all-mpnet-base-v2",
        name: "all-mpnet-base-v2", family: .bert, params: "109M", quant: "fp32", context: 514),

    // GTE-v1.5 ("NewModel"): RoPE encoder, GeGLU MLP, CLS-pooled, 8192 ctx.
    // gte-large adds fixed-NTK rope_scaling (theta 160000, factor 2), handled
    // by the GTE encoder's custom-freqs path; gte-base has no scaling.
    "gte-base-en-v1.5": ResolvedModel(
        repo: "Alibaba-NLP/gte-base-en-v1.5",
        name: "gte-base-en-v1.5", family: .bert, params: "137M", quant: "fp32", context: 8192),
    "gte-large-en-v1.5": ResolvedModel(
        repo: "Alibaba-NLP/gte-large-en-v1.5",
        name: "gte-large-en-v1.5", family: .bert, params: "434M", quant: "fp32", context: 8192),

    // ModernBERT encoder: pre-norm RoPE, alternating global/local attention,
    // GeGLU. CLS-pooled, 8192 ctx.
    "gte-modernbert-base": ResolvedModel(
        repo: "Alibaba-NLP/gte-modernbert-base",
        name: "gte-modernbert-base", family: .bert, params: "149M", quant: "fp32", context: 8192),

    // JinaBERT encoder: ALiBi (no positional embeddings) + GLU MLP, mean-pooled.
    "jina-embeddings-v2-base-en": ResolvedModel(
        repo: "jinaai/jina-embeddings-v2-base-en",
        name: "jina-embeddings-v2-base-en", family: .bert, params: "137M", quant: "fp32", context: 8192),

    // nomic-embed-text: a `nomic_bert` RoPE encoder (fused Wqkv + SwiGLU),
    // 768-dim, served fp32. Routed to NomicBertEmbeddingModel by model_type at
    // load. `nomic-embed-text` tracks Ollama's default tag (v1.5).
    "nomic-embed-text": ResolvedModel(
        repo: "nomic-ai/nomic-embed-text-v1.5",
        name: "nomic-embed-text", family: .bert, params: "137M", quant: "fp32", context: 2048),
    "nomic-embed-text-v1.5": ResolvedModel(
        repo: "nomic-ai/nomic-embed-text-v1.5",
        name: "nomic-embed-text-v1.5", family: .bert, params: "137M", quant: "fp32", context: 2048),
    "nomic-embed-text-v1": ResolvedModel(
        repo: "nomic-ai/nomic-embed-text-v1",
        name: "nomic-embed-text-v1", family: .bert, params: "137M", quant: "fp32", context: 2048),

    // nomic-embed-text-v2-moe: a `nomic_bert` MoE encoder (top-2 of 8 experts on
    // every 2nd layer, XLM-R vocab). Routed to NomicBertV2MoEModel by the MoE
    // config fields. Needs the XLM-R Metaspace tokenizer fix. Mean-pooled, fp32.
    "nomic-embed-text-v2-moe": ResolvedModel(
        repo: "nomic-ai/nomic-embed-text-v2-moe",
        name: "nomic-embed-text-v2-moe", family: .bert, params: "475M", quant: "fp32", context: 2048),

    // Decoder-LLM embedders: causal backbones (family .qwen) repurposed as
    // sentence embedders via last-token pooling. Served through the same Qwen
    // loader as chat; the embeddings engine detects the sentence-transformers
    // pooling head on disk and pools the final hidden state. 1536/3584-dim.
    "gte-qwen2-1.5b": ResolvedModel(
        repo: "Alibaba-NLP/gte-Qwen2-1.5B-instruct",
        name: "gte-qwen2-1.5b", family: .qwen, params: "1.5B", quant: "fp32", context: 32768),
    "gte-qwen2-7b": ResolvedModel(
        repo: "Alibaba-NLP/gte-Qwen2-7B-instruct",
        name: "gte-qwen2-7b", family: .qwen, params: "7B", quant: "fp32", context: 32768),

    // Mistral-backbone instruction embedders (e5-mistral, SFR). Shipped as base
    // `MistralModel` checkpoints (no `model.` prefix, no lm_head), normalized by
    // the loader's base-model prefix path; fp16 residual overflow is handled by
    // the embeddings engine's embed_tokens fp32 upcast. Queries take the
    // "Instruct: {task}\nQuery: " prefix (via the endpoint's `instruction`
    // field); documents are sent raw. Verified cosine 1.0 vs transformers.
    "e5-mistral-7b-instruct": ResolvedModel(
        repo: "intfloat/e5-mistral-7b-instruct",
        name: "e5-mistral-7b-instruct", family: .mistral, params: "7B", quant: "fp16", context: 4096),
    "sfr-embedding-mistral": ResolvedModel(
        repo: "Salesforce/SFR-Embedding-Mistral",
        name: "sfr-embedding-mistral", family: .mistral, params: "7B", quant: "fp16", context: 4096),

    // Cross-encoder rerankers (WS7 foundation tier: family
    // detection + clear rejection only; cross-encoder scoring
    // runtime + /v1/rerank endpoint land in follow-up PRs).
    "bge-reranker-base": ResolvedModel(
        repo: "BAAI/bge-reranker-base",
        name: "bge-reranker-base", family: .reranker, params: "278M", quant: "fp32", context: 512),
    "bge-reranker-large": ResolvedModel(
        repo: "BAAI/bge-reranker-large",
        name: "bge-reranker-large", family: .reranker, params: "560M", quant: "fp32", context: 512),
    "bge-reranker-v2-m3": ResolvedModel(
        repo: "BAAI/bge-reranker-v2-m3",
        name: "bge-reranker-v2-m3", family: .reranker, params: "568M", quant: "fp32", context: 8192),

    // Prebuilt Neural Engine (Core ML) packages, published under srv-sngh so
    // `krill pull <model>-ane-<variant>` replaces `make ane-package`. Each repo
    // is the package directory as the ANE loader expects it (krill_ane.json,
    // s64..s512.mlmodelc bundles, embed_tokens.f16, tokenizer and config files).
    // Pull the source model too: it is the fallback for text past 512 tokens.
    // See docs/ANE_EMBEDDER.md. Only models marked supported there are listed.
    "all-minilm-l6-v2-ane-fp16": ResolvedModel(
        repo: "srv-sngh/all-minilm-l6-v2-ane-fp16",
        name: "all-minilm-l6-v2-ane-fp16", family: .bert, params: "?", quant: "ane-fp16", context: 512),
    "bge-small-en-ane-fp16": ResolvedModel(
        repo: "srv-sngh/bge-small-en-ane-fp16",
        name: "bge-small-en-ane-fp16", family: .bert, params: "?", quant: "ane-fp16", context: 512),
    "bge-base-en-ane-fp16": ResolvedModel(
        repo: "srv-sngh/bge-base-en-ane-fp16",
        name: "bge-base-en-ane-fp16", family: .bert, params: "?", quant: "ane-fp16", context: 512),
    "all-mpnet-base-v2-ane-fp16": ResolvedModel(
        repo: "srv-sngh/all-mpnet-base-v2-ane-fp16",
        name: "all-mpnet-base-v2-ane-fp16", family: .bert, params: "?", quant: "ane-fp16", context: 512),
    "gte-base-en-v1.5-ane-fp16": ResolvedModel(
        repo: "srv-sngh/gte-base-en-v1.5-ane-fp16",
        name: "gte-base-en-v1.5-ane-fp16", family: .bert, params: "?", quant: "ane-fp16", context: 512),
    "jina-embeddings-v2-base-en-ane-fp16": ResolvedModel(
        repo: "srv-sngh/jina-embeddings-v2-base-en-ane-fp16",
        name: "jina-embeddings-v2-base-en-ane-fp16", family: .bert, params: "?", quant: "ane-fp16", context: 512),
    "nomic-embed-text-ane-fp16": ResolvedModel(
        repo: "srv-sngh/nomic-embed-text-ane-fp16",
        name: "nomic-embed-text-ane-fp16", family: .bert, params: "?", quant: "ane-fp16", context: 512),
    "nomic-embed-text-v1-ane-fp16": ResolvedModel(
        repo: "srv-sngh/nomic-embed-text-v1-ane-fp16",
        name: "nomic-embed-text-v1-ane-fp16", family: .bert, params: "?", quant: "ane-fp16", context: 512),
    "nomic-embed-text-v2-moe-ane-fp16": ResolvedModel(
        repo: "srv-sngh/nomic-embed-text-v2-moe-ane-fp16",
        name: "nomic-embed-text-v2-moe-ane-fp16", family: .bert, params: "?", quant: "ane-fp16", context: 512),
    "bge-reranker-base-ane-lin8": ResolvedModel(
        repo: "srv-sngh/bge-reranker-base-ane-lin8",
        name: "bge-reranker-base-ane-lin8", family: .reranker, params: "?", quant: "ane-lin8", context: 512),
    "embeddinggemma-2-ane-lin8": ResolvedModel(
        repo: "srv-sngh/embeddinggemma-2-ane-lin8",
        name: "embeddinggemma-2-ane-lin8", family: .bert, params: "?", quant: "ane-lin8", context: 512),
]
