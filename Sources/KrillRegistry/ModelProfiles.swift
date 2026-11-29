import Foundation

/// A curated, hand-written profile for a model family: the editorial half of the
/// `/model` deep-dive (the factual half - params, quant, context, inputs, size -
/// is derived live from the registry/capabilities, never from here). Kept
/// deliberately short and general so it stays accurate without per-SKU churn.
public struct ModelProfile: Sendable {
    public let displayName: String     // wordmark text, e.g. "LLAMA"
    public let vendor: String          // e.g. "Meta"
    public let released: String        // month + year where known, e.g. "Sep 2024 (3.2)"
    public let trainingCutoff: String  // vendor-published cutoff, else "not publicly disclosed"
    public let tagline: String
    public let strengths: [String]
    public let weaknesses: [String]
    public let goodFor: [String]
}

public enum ModelProfiles {
    /// Curated profile for a model, falling back to its family.
    ///
    /// Most families are single-vendor, so the family profile is the right
    /// altitude. `.qwen35` is not: the runtime serves Ornith and Qwythos
    /// (community Qwen3.5-class models) alongside Alibaba's own Qwen3.8, so a
    /// family-only lookup would stamp an ORNITH wordmark on a Qwen model. Keyed
    /// by the canonical `ResolvedModel.name`.
    public static func profile(for family: ModelFamily, name: String? = nil) -> ModelProfile? {
        if let name, let perModel = perModelProfiles[name.lowercased()] { return perModel }
        return profile(for: family)
    }

    /// Per-model overrides, consulted before the family profile.
    private static let perModelProfiles: [String: ModelProfile] = [
        "qwen3.8-27b": ModelProfile(
            displayName: "QWEN3.8", vendor: "Alibaba", released: "Aug 2026 (Qwen3.8)",
            trainingCutoff: "not publicly disclosed",
            tagline: "Dense 27B vision-language model on the Qwen3.5 hybrid decoder; thinking on by default with tunable reasoning effort.",
            strengths: ["Strong coding and long-horizon agentic execution",
                        "Native image and video understanding",
                        "Efficient hybrid decoder (3× GatedDeltaNet → 1× gated attention)",
                        "262K context natively, extensible to 1M with YaRN"],
            weaknesses: ["~16 GiB resident at int4 — little headroom on a 24GB box",
                         "Thinking mode is on by default and can be verbose unless effort is lowered"],
            goodFor: ["Coding and agents", "Vision-language", "Long-context research", "Multilingual tasks"]),
        "qwen3.5-4b": ModelProfile(
            displayName: "QWEN3.5", vendor: "Alibaba", released: "2026 (Qwen3.5)",
            trainingCutoff: "not publicly disclosed",
            tagline: "Small 4B vision-language model on the same Qwen3.5 hybrid decoder as Qwen3.8-27B, sized for constrained hardware.",
            strengths: ["Same hybrid decoder efficiency as the larger Qwen3.5-class models at a fraction of the memory",
                        "Native image understanding",
                        "262K context natively"],
            weaknesses: ["Much lower raw capability than the 9B/27B members of the same runtime family"],
            goodFor: ["Low-memory devices", "Fast local chat", "Vision-language on a budget"]),
    ]

    /// Curated profile for a family, or nil if we have not written one.
    public static func profile(for family: ModelFamily) -> ModelProfile? {
        switch family {
        case .llama, .llava, .llamaVision:
            return ModelProfile(
                displayName: "LLAMA", vendor: "Meta", released: "Sep 2024 (Llama 3.2)",
                trainingCutoff: "Dec 2023",
                tagline: "Open general-purpose models with a deep ecosystem.",
                strengths: ["Strong general reasoning and instruction following",
                            "Long context and wide tooling/community support",
                            "Reliable, well-behaved tool calling"],
                weaknesses: ["No native multimodality in the base text SKUs",
                             "Smaller sizes trail larger frontier models on hard tasks"],
                goodFor: ["General chat and assistants", "Coding and agents", "RAG"])
        case .gemma, .gemma4, .gemma4Unified:
            return ModelProfile(
                displayName: "GEMMA", vendor: "Google", released: "2024-2025",
                trainingCutoff: "not publicly disclosed",
                tagline: "Compact, capable models; Gemma 4 adds native vision + audio.",
                strengths: ["Strong quality for the size", "Native image and audio input (Gemma 4)",
                            "Good structured output and tool calling"],
                weaknesses: ["A built-in thinking channel can ramble if unprompted",
                             "Large SKUs are memory hungry on a 24GB box"],
                goodFor: ["Multimodal chat (image/audio)", "On-device assistants", "Structured extraction"])
        case .qwen, .qwen25vl:
            return ModelProfile(
                displayName: "QWEN", vendor: "Alibaba", released: "Sep 2024 (Qwen2.5)",
                trainingCutoff: "not publicly disclosed",
                tagline: "Broad, multilingual family with strong coding and a VL variant.",
                strengths: ["Strong coding and math", "Excellent multilingual coverage",
                            "Vision-language variant (Qwen2.5-VL)"],
                weaknesses: ["Tool-call format varies by SKU", "Larger sizes are RAM-bound locally"],
                goodFor: ["Coding", "Multilingual tasks", "Vision-language"])
        case .qwen35:
            return ModelProfile(
                displayName: "ORNITH", vendor: "Ornith", released: "2025 (Ornith 1.0)",
                trainingCutoff: "not publicly disclosed",
                tagline: "Qwen3.5-class hybrid (GatedDeltaNet linear-attention + full attention); text and vision both served natively.",
                strengths: ["Efficient linear-attention hybrid decoder",
                            "Native vision tower (image understanding, no Python bridge)",
                            "Strong multilingual + coding inheritance from the Qwen3.5 lineage",
                            "Compact 9B that fits a 24GB box at int4"],
                weaknesses: ["Newer lineage with a smaller ecosystem than base Qwen"],
                goodFor: ["General chat", "Coding", "Multilingual tasks", "Vision-language"])
        case .qwen35MoE:
            return ModelProfile(
                displayName: "QWEN3.5 MOE", vendor: "Alibaba / Ornith", released: "2026",
                trainingCutoff: "not publicly disclosed",
                tagline: "Hybrid linear and full attention with routed and shared experts.",
                strengths: ["Text generation with native XML tool calling", "262K context on Ornith 1.5"],
                weaknesses: ["Inference needs memory for all expert weights", "Text inputs only"],
                goodFor: ["Coding", "Tool use", "Text chat"])
        case .prismHadamardQwen35:
            return ModelProfile(
                displayName: "BONSAI 2", vendor: "Prism ML", released: "2026 (Ternary-Bonsai-2-27B)",
                trainingCutoff: "not publicly disclosed",
                tagline: "27B-class reasoning ternary-requantized from Qwen3.8-27B to ~1.72 bits/weight; thinking on by default at xhigh reasoning effort.",
                strengths: ["27B-class quality at ~8.6 GB on disk (2-bit/group-128 affine, Hadamard-folded)",
                            "Loads in ~1.2s; ~12.8 tok/s decode on an M-series Mac",
                            "Retains reasoning/coding/agentic ability deep in sub-4-bit (per the publisher's benchmarks)",
                            "262K context inherited from the Qwen3.5 hybrid decoder"],
                weaknesses: ["Prefill is slow (~2.8 tok/s on this box) - the Hadamard rotation runs every packed matmul",
                             "Thinking is ON by default at `reasoning_effort: xhigh` and the template auto-opens `<think>` - "
                             + "a small EXPLICIT --max-tokens is spent entirely inside the (correctly hidden) reasoning "
                             + "block and the reply comes back empty; give it real headroom (hundreds of tokens) or omit "
                             + "--max-tokens and let it derive from the context window",
                             "Text-only in Krill - the pack's 333-tensor vision tower is not in the Hadamard manifest and this loader drops it"],
                goodFor: ["General chat and reasoning", "Coding", "Resource-constrained high-quality local inference"])
        case .locateAnything:
            return ModelProfile(
                displayName: "LOCATEANYTHING", vendor: "NVIDIA", released: "2025 (LocateAnything-3B)",
                trainingCutoff: "not publicly disclosed",
                tagline: "Visual-grounding VLM: MoonViT vision + Qwen2.5-3B; locates anything as bounding boxes.",
                strengths: ["Open-vocabulary object detection and phrase grounding",
                            "GUI-element / text / point localization across domains",
                            "Native-resolution MoonViT tower (up to ~2.5K images)",
                            "Compact 3B that fits a 24GB box"],
                weaknesses: ["Task-specialized (grounding), not a general chat model",
                             "NVIDIA non-commercial research license"],
                goodFor: ["Object detection / grounding", "GUI agents", "Layout / OCR localization"])
        case .mistral:
            return ModelProfile(
                displayName: "MISTRAL", vendor: "Mistral AI", released: "2023-2024",
                trainingCutoff: "not publicly disclosed",
                tagline: "Efficient European models; strong throughput per parameter.",
                strengths: ["Fast and efficient", "Solid general reasoning",
                            "Native [TOOL_CALLS] function calling"],
                weaknesses: ["No native multimodality", "Shorter context than some peers"],
                goodFor: ["General chat", "Tool use", "Latency-sensitive serving"])
        case .phi:
            return ModelProfile(
                displayName: "PHI", vendor: "Microsoft", released: "2024 (Phi-3 / Phi-4)",
                trainingCutoff: "not publicly disclosed",
                tagline: "Small models punching above their weight via curated data.",
                strengths: ["High quality at very small sizes", "Strong on reasoning benchmarks",
                            "Cheap to run"],
                weaknesses: ["Narrower world knowledge than larger models",
                             "Less robust on open-ended creative tasks"],
                goodFor: ["On-device and edge", "Reasoning at low cost", "Drafting"])
        case .deepseek:
            return ModelProfile(
                displayName: "DEEPSEEK", vendor: "DeepSeek", released: "Dec 2024 (V3)",
                trainingCutoff: "not publicly disclosed",
                tagline: "MoE-heavy models with standout coding and reasoning.",
                strengths: ["Top-tier coding and math", "Efficient mixture-of-experts inference",
                            "Strong long-form reasoning"],
                weaknesses: ["Flagship sizes are far beyond a 24GB box",
                             "MoE memory footprint is large"],
                goodFor: ["Coding", "Math and reasoning", "Agentic workflows"])
        case .glm:
            return ModelProfile(
                displayName: "GLM", vendor: "Zhipu AI", released: "2024",
                trainingCutoff: "not publicly disclosed",
                tagline: "Bilingual (Chinese/English) general-purpose models.",
                strengths: ["Strong Chinese and English", "Good general chat", "Tool calling"],
                weaknesses: ["Smaller ecosystem", "Less coverage on niche English tasks"],
                goodFor: ["Bilingual chat", "General assistants"])
        case .glm4:
            return ModelProfile(
                displayName: "GLM-4", vendor: "Zhipu AI / Z.ai", released: "Apr 2025 (0414)",
                trainingCutoff: "not publicly disclosed",
                tagline: "GLM-4-0414 / GLM-Z1: stronger reasoning and coding, English+Chinese.",
                strengths: ["Strong reasoning (GLM-Z1)", "Good coding", "Bilingual"],
                weaknesses: ["32B is tight on a 24GB box", "Flagship GLM-4.5+ are MoE and far larger"],
                goodFor: ["Reasoning", "Coding", "Bilingual chat"])
        case .glm4MoeLite:
            return ModelProfile(
                displayName: "GLM-4.7-FLASH", vendor: "Z.ai", released: "Jan 2026",
                trainingCutoff: "not publicly disclosed",
                tagline: "Sparse text decoder with latent attention and optional reasoning.",
                strengths: ["202,752-token model context", "Native XML tool calls"],
                weaknesses: ["The 4-bit checkpoint requires roughly 17 GB for weights"],
                goodFor: ["Coding and agents", "Bilingual chat"])
        case .laguna:
            return ModelProfile(
                displayName: "Laguna-XS.2", vendor: "Poolside", released: "2026",
                trainingCutoff: "not publicly disclosed",
                tagline: "33B mixture of experts with about 3B active parameters per token.",
                strengths: ["Coding", "Switchable reasoning", "Native tool calls"],
                weaknesses: ["The 4-bit checkpoint requires about 19 GB for weights"],
                goodFor: ["Coding agents", "Local reasoning"])
        case .mellum:
            return ModelProfile(
                displayName: "Mellum2.1 Thinking", vendor: "JetBrains", released: "2026",
                trainingCutoff: "not publicly disclosed",
                tagline: "Coding and reasoning MoE with 12.1B parameters and 2.5B active per token.",
                strengths: ["131,072-token context", "Native JSON tool calls"],
                weaknesses: ["Reasoning can consume short output budgets"],
                goodFor: ["Coding", "Reasoning", "Agentic workflows"])
        case .lfm3:
            return ModelProfile(
                displayName: "LFM3", vendor: "Liquid AI", released: "2026",
                trainingCutoff: "not publicly disclosed",
                tagline: "Compact hybrid decoder with short convolutions and full and sliding attention.",
                strengths: ["262,144-token model context", "Native XML tool calls"],
                weaknesses: ["Reasoning can consume short output budgets"],
                goodFor: ["Local chat", "Tool calling"])
        case .nanbeige:
            return ModelProfile(
                displayName: "NANBEIGE", vendor: "BOSS Zhipin", released: "2026 (4.2)",
                trainingCutoff: "not publicly disclosed",
                tagline: "Looped-transformer agentic small models: 3B-class depth from a 22-block stack.",
                strengths: ["Strong agent / tool-use for the size", "Reuses layers for depth at low memory",
                            "Long 256K context", "Bilingual (Chinese/English)"],
                weaknesses: ["Looping costs ~2x compute per token vs its parameter count",
                             "Small ecosystem and few community quants"],
                goodFor: ["Agentic workflows", "Tool calling", "On-device assistants"])
        case .museGlimmer:
            return ModelProfile(
                displayName: "MUSE GLIMMER", vendor: "Meta", released: "2026-08 (30B)",
                trainingCutoff: "2026-01-04",
                tagline: "Local agentic multimodal: 30B distilled from Muse Spark, Apache 2.0.",
                strengths: ["Built for autonomous agent loops and failure recovery",
                            "Multimodal reasoning (ViT-G/14 perception encoder)",
                            "131K context", "100+ languages", "Apache 2.0"],
                weaknesses: ["30B needs ~20GB even at 4-bit — not a small-Mac model",
                             "Tool calls use an XML format Krill does not yet parse natively"],
                goodFor: ["Agentic workflows", "Document and screenshot understanding",
                          "Local assistants on 48GB+ machines"])
        case .bert, .reranker:
            return ModelProfile(
                displayName: "BERT", vendor: "Encoder", released: "various",
                trainingCutoff: "n/a",
                tagline: "Sentence-embedding / reranker encoders (not a chat model).",
                strengths: ["Fast vector embeddings", "Reranking / retrieval scoring"],
                weaknesses: ["Cannot generate text", "Not usable for chat"],
                goodFor: ["Embeddings", "RAG retrieval", "Reranking"])
        case .decision:
            return ModelProfile(
                displayName: "Decision model", vendor: "Encoder", released: "various",
                trainingCutoff: "n/a",
                tagline: "Picks one option (or none) or answers yes/no. Never generates text.",
                strengths: ["Routing, intent and moderation decisions", "Calibrated option scores"],
                weaknesses: ["Cannot generate text", "Not usable for chat"],
                goodFor: ["Routing", "Classification", "Yes/no checks"])
        case .unlimitedOcr:
            return ModelProfile(
                displayName: "UNLIMITED-OCR", vendor: "DeepSeek-OCR", released: "2025",
                trainingCutoff: "not publicly disclosed",
                tagline: "Native document/image OCR: DeepEncoder vision + DeepSeek-MoE.",
                strengths: ["High-fidelity document and image OCR",
                            "Native Apple-Silicon MLX runtime (no Python)",
                            "Compact nvfp4 mixed-precision footprint"],
                weaknesses: ["Single-purpose OCR, not a general chat model",
                             "Base-view resolution (gundam tiling is a follow-up)"],
                goodFor: ["Document OCR", "Image-to-markdown", "Layout/text extraction"])
        case .moe:
            // Generic MoE bucket - no single curated story; the deep-dive still
            // shows the live specs derived from the registry.
            return nil
        }
    }
}
