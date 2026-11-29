import Foundation
import KrillCache
import MLX
import MLXNN

public struct LagunaConfig: Decodable, ModelConfig {
    enum AttentionType: String, Decodable {
        case full = "full_attention"
        case sliding = "sliding_attention"
    }

    enum MLPType: String, Decodable {
        case dense, sparse
    }

    enum RouterScore: String, Decodable {
        case sigmoid, sqrtsoftplus
    }

    struct Rotary: Decodable {
        enum Kind: String, Decodable {
            case `default`, linear, yarn
        }

        let base: Float?
        let partial: Float?
        let type: Kind
        let scaling: DeepSeekRopeScaling

        enum CodingKeys: String, CodingKey {
            case base = "rope_theta"
            case partial = "partial_rotary_factor"
            case ropeType = "rope_type"
            case type
        }

        init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            base = try c.decodeIfPresent(Float.self, forKey: .base)
            partial = try c.decodeIfPresent(Float.self, forKey: .partial)
            type = try c.decodeIfPresent(Kind.self, forKey: .type)
                ?? c.decodeIfPresent(Kind.self, forKey: .ropeType) ?? .default
            scaling = try DeepSeekRopeScaling(from: decoder)
        }
    }

    public let hiddenSize: Int
    public let intermediateSize: Int
    public let numHiddenLayers: Int
    public let numAttentionHeads: Int
    public let numKeyValueHeads: Int
    public let headDim: Int
    public let vocabSize: Int
    public let maxPositionEmbeddings: Int
    public let rmsNormEps: Float
    public let quantization: QuantizationConfig?
    public var ropeTheta: Float { rotary(for: .full)?.base ?? 10_000 }

    let attentionBias: Bool
    let qkvBias: Bool
    let gating: Bool
    let tieWordEmbeddings: Bool
    let slidingWindow: Int
    let layerTypes: [AttentionType]
    let headsPerLayer: [Int]
    let mlpTypes: [MLPType]
    let numExperts: Int
    let topK: Int
    let moeIntermediateSize: Int
    let sharedExpertSize: Int
    let routedScale: Float
    let routerSoftcap: Float
    let routerScore: RouterScore
    private let partialRotaryFactor: Float
    private let ropeParameters: [String: Rotary]

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case vocabSize = "vocab_size"
        case maxPositionEmbeddings = "max_position_embeddings"
        case rmsNormEps = "rms_norm_eps"
        case quantization
        case attentionBias = "attention_bias"
        case qkvBias = "qkv_bias"
        case gating
        case tieWordEmbeddings = "tie_word_embeddings"
        case slidingWindow = "sliding_window"
        case layerTypes = "layer_types"
        case headsPerLayer = "num_attention_heads_per_layer"
        case mlpTypes = "mlp_layer_types"
        case numExperts = "num_experts"
        case topK = "num_experts_per_tok"
        case moeIntermediateSize = "moe_intermediate_size"
        case sharedExpertSize = "shared_expert_intermediate_size"
        case routedScale = "moe_routed_scaling_factor"
        case routerSoftcap = "moe_router_logit_softcapping"
        case routerScore = "moe_router_score_func"
        case partialRotaryFactor = "partial_rotary_factor"
        case ropeParameters = "rope_parameters"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 2048
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 8192
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 40
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 48
        numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? 8
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? 128
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 100_352
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 262_144
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        quantization = try c.decodeIfPresent(QuantizationConfig.self, forKey: .quantization)
        if let q = quantization,
           q.groupSize <= 0 || q.bits <= 0 || q.moduleOverrides.values.contains(where: { $0.groupSize <= 0 || $0.bits <= 0 }) {
            throw ModelLoadError.invalidConfig("Invalid Laguna quantization parameters")
        }
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        qkvBias = try c.decodeIfPresent(Bool.self, forKey: .qkvBias) ?? false
        gating = try c.decodeIfPresent(Bool.self, forKey: .gating) ?? true
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        slidingWindow = try c.decodeIfPresent(Int.self, forKey: .slidingWindow) ?? 512
        guard numHiddenLayers > 0, hiddenSize > 0, headDim > 0, numKeyValueHeads > 0,
              numAttentionHeads > 0, vocabSize > 0, intermediateSize > 0, maxPositionEmbeddings > 0 else {
            throw ModelLoadError.invalidConfig("Invalid Laguna model dimensions")
        }
        layerTypes = try c.decodeIfPresent([AttentionType].self, forKey: .layerTypes)
            ?? Array(repeating: .full, count: numHiddenLayers)
        headsPerLayer = try c.decodeIfPresent([Int].self, forKey: .headsPerLayer)
            ?? Array(repeating: numAttentionHeads, count: numHiddenLayers)
        mlpTypes = try c.decodeIfPresent([MLPType].self, forKey: .mlpTypes)
            ?? [.dense] + Array(repeating: .sparse, count: numHiddenLayers - 1)
        numExperts = try c.decodeIfPresent(Int.self, forKey: .numExperts) ?? 256
        topK = try c.decodeIfPresent(Int.self, forKey: .topK) ?? 8
        moeIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 512
        sharedExpertSize = try c.decodeIfPresent(Int.self, forKey: .sharedExpertSize) ?? 512
        routedScale = try c.decodeIfPresent(Float.self, forKey: .routedScale) ?? 1
        routerSoftcap = try c.decodeIfPresent(Float.self, forKey: .routerSoftcap) ?? 0
        routerScore = try c.decodeIfPresent(RouterScore.self, forKey: .routerScore) ?? .sigmoid
        partialRotaryFactor = try c.decodeIfPresent(Float.self, forKey: .partialRotaryFactor) ?? 1
        ropeParameters = try c.decodeIfPresent([String: Rotary].self, forKey: .ropeParameters) ?? [:]

        guard layerTypes.count == numHiddenLayers, headsPerLayer.count == numHiddenLayers,
              mlpTypes.count == numHiddenLayers,
              headsPerLayer.allSatisfy({ $0 > 0 && $0 % numKeyValueHeads == 0 }),
              !layerTypes.contains(.sliding) || slidingWindow > 1 else {
            throw ModelLoadError.invalidConfig("Invalid Laguna layer schedule")
        }
        if mlpTypes.contains(.sparse),
           !(topK > 0 && topK <= numExperts && moeIntermediateSize > 0 && sharedExpertSize > 0) {
            throw ModelLoadError.invalidConfig("Invalid Laguna expert dimensions")
        }
        for type in Set(layerTypes) {
            let params = rotary(for: type)
            let partial = params?.partial ?? partialRotaryFactor
            let width = Double(headDim) * Double(partial)
            guard partial <= 1, width >= 2, width < Double(Int.max),
                  Int(width).isMultiple(of: 2) else {
                throw ModelLoadError.invalidConfig("Invalid Laguna rotary dimensions for \(type.rawValue)")
            }
            if let params, params.type != .default,
               !(params.scaling.factor > 0 && (params.base ?? 10_000) > 1
                 && params.scaling.originalMaxPositionEmbeddings > 0
                 && params.scaling.betaFast > 0 && params.scaling.betaSlow > 0) {
                throw ModelLoadError.invalidConfig("Invalid Laguna rotary scaling for \(type.rawValue)")
            }
        }
    }

    func rotary(for type: AttentionType) -> Rotary? { ropeParameters[type.rawValue] }

    func rotaryDimensions(for type: AttentionType) -> Int {
        Int(Double(headDim) * Double(rotary(for: type)?.partial ?? partialRotaryFactor))
    }

    var cacheSpec: [KVCacheKind] {
        layerTypes.map { $0 == .sliding ? .rotating(window: slidingWindow) : .standard }
    }
}

final class LagunaAttention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm
    @ModuleInfo(key: "g_proj") var gProj: Linear?

    let heads: Int
    private let kvHeads: Int
    private let headDim: Int
    private let scale: Float

    init(_ config: LagunaConfig, index: Int) {
        let heads = config.headsPerLayer[index]
        let dim = config.headDim
        let hidden = config.hiddenSize
        self.heads = heads
        self.kvHeads = config.numKeyValueHeads
        self.headDim = dim
        self.scale = 1 / sqrt(Float(dim))

        _qProj = ModuleInfo(wrappedValue: Linear(hidden, heads * dim, bias: config.qkvBias), key: "q_proj")
        _kProj = ModuleInfo(wrappedValue: Linear(hidden, kvHeads * dim, bias: config.qkvBias), key: "k_proj")
        _vProj = ModuleInfo(wrappedValue: Linear(hidden, kvHeads * dim, bias: config.qkvBias), key: "v_proj")
        _oProj = ModuleInfo(wrappedValue: Linear(heads * dim, hidden, bias: config.attentionBias), key: "o_proj")
        _gProj = ModuleInfo(wrappedValue: config.gating ? Linear(hidden, heads, bias: false) : nil, key: "g_proj")
        _qNorm = ModuleInfo(wrappedValue: RMSNorm(dimensions: dim, eps: config.rmsNormEps), key: "q_norm")
        _kNorm = ModuleInfo(wrappedValue: RMSNorm(dimensions: dim, eps: config.rmsNormEps), key: "k_norm")
    }

    func callAsFunction(
        _ x: MLXArray, rope: (MLXArray, Int) -> MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCacheProtocol?
    ) -> MLXArray {
        let b = x.dim(0)
        let l = x.dim(1)
        let offset = cache?.sequenceLength ?? 0
        let q = rope(qNorm(qProj(x).reshaped(b, l, heads, headDim)).transposed(0, 2, 1, 3), offset)
        var k = rope(kNorm(kProj(x).reshaped(b, l, kvHeads, headDim)).transposed(0, 2, 1, 3), offset)
        var v = vProj(x).reshaped(b, l, kvHeads, headDim).transposed(0, 2, 1, 3)
        if let cache { (k, v) = cache.update(keys: k, values: v) }
        var y = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: mask).transposed(0, 2, 1, 3)
        if let gProj {
            let gate = softplus(gProj(x).asType(.float32)).asType(y.dtype)
            y = y * gate.expandedDimensions(axis: -1)
        }
        return oProj(y.reshaped(b, l, heads * headDim))
    }
}

final class LagunaGate: Module {
    @ModuleInfo var proj: Linear
    @ParameterInfo(key: "e_score_correction_bias") var correctionBias: MLXArray

    private let topK: Int
    private let score: LagunaConfig.RouterScore
    private let softcap: Float

    init(_ config: LagunaConfig) {
        _proj = ModuleInfo(wrappedValue: Linear(config.hiddenSize, config.numExperts, bias: false))
        _correctionBias = ParameterInfo(
            wrappedValue: MLXArray.zeros([config.numExperts]), key: "e_score_correction_bias")
        topK = config.topK
        score = config.routerScore
        softcap = config.routerSoftcap
    }

    func callAsFunction(_ x: MLXArray) -> (MLXArray, MLXArray) {
        var logits = proj(x).asType(.float32)
        if softcap > 0 { logits = tanh(logits / softcap) * softcap }
        let scores = score == .sigmoid ? sigmoid(logits) : sqrt(softplus(logits))
        let indices = argPartition(-(scores + correctionBias), kth: topK - 1, axis: -1)[0..., 0 ..< topK]
        let weights = takeAlong(scores, indices, axis: -1)
        return (indices, weights / weights.sum(axis: -1, keepDims: true))
    }
}

final class LagunaMoE: Module, UnaryLayer {
    @ModuleInfo var gate: LagunaGate
    @ModuleInfo(key: "switch_mlp") var switchMLP: MoESwitchGLU
    @ModuleInfo(key: "shared_expert") var sharedExpert: Qwen35MLP

    private let routedScale: Float

    init(_ config: LagunaConfig, quantization: (String) -> (groupSize: Int, bits: Int, mode: QuantizationMode)?) {
        _gate = ModuleInfo(wrappedValue: LagunaGate(config))
        _switchMLP = ModuleInfo(wrappedValue: MoESwitchGLU(
            inputDims: config.hiddenSize, hiddenDims: config.moeIntermediateSize, activation: .swiglu
        ) { name, input, output in
            guard let q = quantization(name) else {
                return MoESwitchedLinear(weight: MLXArray.zeros([config.numExperts, output, input]))
            }
            return MoEQuantizedSwitchedLinear(inputDims: input, outputDims: output, numExperts: config.numExperts,
                                              groupSize: q.groupSize, bits: q.bits, mode: q.mode)
        }, key: "switch_mlp")
        _sharedExpert = ModuleInfo(wrappedValue: Qwen35MLP(config.hiddenSize, config.sharedExpertSize), key: "shared_expert")
        routedScale = config.routedScale
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let flat = x.reshaped(-1, x.dim(-1))
        let (ids, weights) = gate(flat)
        let routed = (switchMLP(flat, indices: ids) * weights.expandedDimensions(axis: -1))
            .sum(axis: -2).asType(x.dtype).reshaped(x.shape)
        return routed * routedScale + sharedExpert(x)
    }
}

final class LagunaBlock: Module {
    @ModuleInfo(key: "self_attn") var attention: LagunaAttention
    @ModuleInfo var mlp: any UnaryLayer
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: RMSNorm

    init(_ config: LagunaConfig, index: Int, quantization: (String) -> (groupSize: Int, bits: Int, mode: QuantizationMode)?) {
        _attention = ModuleInfo(wrappedValue: LagunaAttention(config, index: index), key: "self_attn")
        let mlp: any UnaryLayer
        switch config.mlpTypes[index] {
        case .dense:
            mlp = Qwen35MLP(config.hiddenSize, config.intermediateSize)
        case .sparse:
            mlp = LagunaMoE(config) { quantization("model.layers.\(index).mlp.switch_mlp.\($0)") }
        }
        _mlp = ModuleInfo(wrappedValue: mlp)
        _inputNorm = ModuleInfo(wrappedValue: RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps), key: "input_layernorm")
        _postAttentionNorm = ModuleInfo(wrappedValue: RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps), key: "post_attention_layernorm")
    }

    func callAsFunction(
        _ x: MLXArray, rope: (MLXArray, Int) -> MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCacheProtocol?
    ) -> MLXArray {
        let h = x + attention(inputNorm(x), rope: rope, mask: mask, cache: cache)
        return h + mlp(postAttentionNorm(h))
    }
}

final class LagunaBackbone: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo var layers: [LagunaBlock]
    @ModuleInfo var norm: RMSNorm

    private let config: LagunaConfig
    private let rope: [LagunaConfig.AttentionType: (MLXArray, Int) -> MLXArray]

    init(_ config: LagunaConfig, quantization: (String) -> (groupSize: Int, bits: Int, mode: QuantizationMode)?) {
        self.config = config
        rope = Dictionary(uniqueKeysWithValues: Set(config.layerTypes).map { type in
            let params = config.rotary(for: type)
            let dims = config.rotaryDimensions(for: type)
            let base = params?.base ?? 10_000
            if let params, params.type == .yarn {
                let yarn = DeepSeekYaRNRoPE(dim: dims, base: base, scaling: params.scaling, traditional: false)
                return (type, { yarn($0, offset: $1) })
            }
            let scale = params?.type == .linear ? 1 / (params?.scaling.factor ?? 1) : 1
            return (type, { MLXFast.RoPE($0, dimensions: dims, traditional: false,
                                        base: base, scale: scale, offset: $1) })
        })
        _embedTokens = ModuleInfo(wrappedValue: Embedding(
            embeddingCount: config.vocabSize, dimensions: config.hiddenSize), key: "embed_tokens")
        _layers = ModuleInfo(wrappedValue: (0 ..< config.numHiddenLayers).map {
            LagunaBlock(config, index: $0, quantization: quantization)
        })
        _norm = ModuleInfo(wrappedValue: RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps))
    }

    func callAsFunction(_ tokens: MLXArray, caches: [KVCacheProtocol]?) -> MLXArray {
        var x = embedTokens(tokens)
        let len = x.dim(1)
        let offset = caches?.first?.sequenceLength ?? 0
        let fullMask = createCachedCausalMask(newLen: len, cacheLen: offset, dtype: x.dtype)
        var slidingMask: MLXArray?
        if let index = config.layerTypes.firstIndex(of: .sliding) {
            let rotating = caches?[index] as? RotatingKVCache
            if len > 1 || rotating == nil {
                slidingMask = createSlidingWindowCausalMask(
                    newLen: len, cacheLen: rotating?.maskCacheLength ?? offset,
                    window: config.slidingWindow, dtype: x.dtype)
            }
        }
        for (index, layer) in layers.enumerated() {
            let type = config.layerTypes[index]
            let mask = (type == .sliding ? slidingMask : fullMask).map {
                MLXFast.ScaledDotProductAttentionMaskMode.array($0)
            } ?? .none
            x = layer(x, rope: rope[type]!, mask: mask, cache: caches?[index])
        }
        return norm(x)
    }
}

public final class LagunaForCausalLM: Module {
    @ModuleInfo var model: LagunaBackbone
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    init(_ config: LagunaConfig, quantization: (String) -> (groupSize: Int, bits: Int, mode: QuantizationMode)?) {
        _model = ModuleInfo(wrappedValue: LagunaBackbone(config, quantization: quantization))
        _lmHead = ModuleInfo(wrappedValue: config.tieWordEmbeddings
            ? nil : Linear(config.hiddenSize, config.vocabSize, bias: false), key: "lm_head")
    }

    public func callAsFunction(
        _ tokens: MLXArray, caches: [KVCacheProtocol]? = nil, lastTokenOnly: Bool = false
    ) -> MLXArray {
        let hidden = model(tokens, caches: caches)
        let out = lastTokenOnly ? hidden[0..., (hidden.dim(1) - 1)..., 0...] : hidden
        return lmHead?(out) ?? model.embedTokens.asLinear(out)
    }
}
