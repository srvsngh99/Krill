import Foundation
import KrillCache
import MLX
import MLXFast
import MLXNN

public struct MellumConfig: Decodable, ModelConfig {
    enum LayerType: String, Decodable, Sendable {
        case full = "full_attention"
        case sliding = "sliding_attention"
    }

    struct RopeParameters: Decodable, Sendable {
        let theta: Float
        let type: String?
        let scaling: DeepSeekRopeScaling

        enum CodingKeys: String, CodingKey {
            case theta = "rope_theta"
            case type = "rope_type"
        }

        init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            theta = try c.decode(Float.self, forKey: .theta)
            type = try c.decodeIfPresent(String.self, forKey: .type)
            scaling = try DeepSeekRopeScaling(from: decoder)
        }
    }

    public let hiddenSize: Int
    public let intermediateSize: Int
    public let numAttentionHeads: Int
    public let numKeyValueHeads: Int
    public let numHiddenLayers: Int
    public let vocabSize: Int
    public let rmsNormEps: Float
    public let maxPositionEmbeddings: Int
    public let headDim: Int
    public let quantization: QuantizationConfig?
    public var ropeTheta: Float { ropeParameters[LayerType.full.rawValue]?.theta ?? 0 }

    let numExperts: Int
    let numExpertsPerToken: Int
    let moeIntermediateSize: Int
    let normTopKProbability: Bool
    let tieWordEmbeddings: Bool
    let slidingWindow: Int
    let layerTypes: [LayerType]
    let ropeParameters: [String: RopeParameters]

    var cacheSpec: [KVCacheKind] {
        layerTypes.map { $0 == .full ? .standard : .rotating(window: slidingWindow) }
    }

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case numHiddenLayers = "num_hidden_layers"
        case vocabSize = "vocab_size"
        case rmsNormEps = "rms_norm_eps"
        case maxPositionEmbeddings = "max_position_embeddings"
        case headDim = "head_dim"
        case quantization
        case numExperts = "num_experts"
        case numExpertsPerToken = "num_experts_per_tok"
        case moeIntermediateSize = "moe_intermediate_size"
        case normTopKProbability = "norm_topk_prob"
        case tieWordEmbeddings = "tie_word_embeddings"
        case slidingWindow = "sliding_window"
        case layerTypes = "layer_types"
        case ropeParameters = "rope_parameters"
    }

    func validate() throws {
        guard hiddenSize > 0, vocabSize > 0, headDim > 0, headDim.isMultiple(of: 2),
              rmsNormEps > 0, numAttentionHeads > 0, numKeyValueHeads > 0,
              numAttentionHeads.isMultiple(of: numKeyValueHeads), moeIntermediateSize > 0,
              numExpertsPerToken > 0, numExpertsPerToken <= numExperts,
              layerTypes.count == numHiddenLayers, layerTypes.contains(.full),
              !layerTypes.contains(.sliding) || slidingWindow > 1 else {
            throw ModelLoadError.invalidConfig("Invalid Mellum dimensions or layer types")
        }
        for layer in Set(layerTypes) {
            guard let parameters = ropeParameters[layer.rawValue], parameters.theta > 0,
                  ["default", "linear", "yarn", "deepseek_yarn", "telechat3-yarn"]
                    .contains(parameters.type ?? "default") else {
                throw ModelLoadError.invalidConfig("Unsupported Mellum RoPE for \(layer.rawValue)")
            }
        }
    }
}

final class MellumAttention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    let config: MellumConfig
    let ropeBase: Float
    let yarn: DeepSeekYaRNRoPE?
    let scale: Float

    init(_ config: MellumConfig, type: MellumConfig.LayerType) {
        self.config = config
        let qWidth = config.numAttentionHeads * config.headDim
        let kvWidth = config.numKeyValueHeads * config.headDim
        _qProj = ModuleInfo(wrappedValue: Linear(config.hiddenSize, qWidth, bias: false), key: "q_proj")
        _kProj = ModuleInfo(wrappedValue: Linear(config.hiddenSize, kvWidth, bias: false), key: "k_proj")
        _vProj = ModuleInfo(wrappedValue: Linear(config.hiddenSize, kvWidth, bias: false), key: "v_proj")
        _oProj = ModuleInfo(wrappedValue: Linear(qWidth, config.hiddenSize, bias: false), key: "o_proj")
        _qNorm = ModuleInfo(wrappedValue: RMSNorm(dimensions: config.headDim, eps: config.rmsNormEps), key: "q_norm")
        _kNorm = ModuleInfo(wrappedValue: RMSNorm(dimensions: config.headDim, eps: config.rmsNormEps), key: "k_norm")
        let parameters = config.ropeParameters[type.rawValue]!
        ropeBase = parameters.theta
        switch parameters.type ?? "default" {
        case "default", "linear":
            yarn = nil
        default:
            yarn = DeepSeekYaRNRoPE(
                dim: config.headDim, base: parameters.theta, scaling: parameters.scaling,
                traditional: false)
        }
        scale = 1 / sqrt(Float(config.headDim))
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCacheProtocol?
    ) -> MLXArray {
        let batch = x.dim(0)
        let length = x.dim(1)
        let headDim = config.headDim
        let q = qNorm(qProj(x).reshaped(batch, length, config.numAttentionHeads, headDim))
            .transposed(0, 2, 1, 3)
        let k = kNorm(kProj(x).reshaped(batch, length, config.numKeyValueHeads, headDim))
            .transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped(batch, length, config.numKeyValueHeads, headDim)
            .transposed(0, 2, 1, 3)
        let offset = cache?.sequenceLength ?? 0
        func rotate(_ states: MLXArray) -> MLXArray {
            yarn?(states, offset: offset) ?? MLXFast.RoPE(
                states, dimensions: headDim, traditional: false, base: ropeBase, scale: 1,
                offset: offset)
        }
        let queries = rotate(q)
        let keys = rotate(k)
        let (cachedKeys, cachedValues) = cache?.update(keys: keys, values: v) ?? (keys, v)
        let output = MLXFast.scaledDotProductAttention(
            queries: queries, keys: cachedKeys, values: cachedValues, scale: scale, mask: mask)
        return oProj(output.transposed(0, 2, 1, 3).reshaped(batch, length, -1))
    }
}

final class MellumMLP: Module {
    @ModuleInfo var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: MoESwitchGLU
    let config: MellumConfig

    init(_ config: MellumConfig, makeProjection: (String, Int, Int) -> MoESwitchedLinear) {
        self.config = config
        _gate = ModuleInfo(wrappedValue: Linear(config.hiddenSize, config.numExperts, bias: false))
        _switchMLP = ModuleInfo(wrappedValue: MoESwitchGLU(
            inputDims: config.hiddenSize, hiddenDims: config.moeIntermediateSize,
            activation: .swiglu, makeProjection: makeProjection), key: "switch_mlp")
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let flat = x.reshaped(-1, config.hiddenSize)
        let probabilities = softmax(gate(flat), axis: -1, precise: true)
        let cutoff = config.numExperts - config.numExpertsPerToken
        let indices = stopGradient(argPartition(probabilities, kth: cutoff, axis: -1)[0..., cutoff...])
        var scores = takeAlong(probabilities, indices, axis: -1)
        if config.normTopKProbability {
            scores = scores / scores.sum(axis: -1, keepDims: true)
        }
        return (switchMLP(flat, indices: indices) * scores.expandedDimensions(axis: -1))
            .sum(axis: -2).reshaped(x.shape)
    }
}

final class MellumBlock: Module {
    @ModuleInfo(key: "self_attn") var attention: MellumAttention
    @ModuleInfo var mlp: MellumMLP
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: RMSNorm

    init(_ config: MellumConfig, index: Int, makeProjection: (String, Int, Int) -> MoESwitchedLinear) {
        _attention = ModuleInfo(wrappedValue: MellumAttention(config, type: config.layerTypes[index]), key: "self_attn")
        _mlp = ModuleInfo(wrappedValue: MellumMLP(config, makeProjection: makeProjection))
        _inputNorm = ModuleInfo(wrappedValue: RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps), key: "input_layernorm")
        _postAttentionNorm = ModuleInfo(wrappedValue: RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps), key: "post_attention_layernorm")
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCacheProtocol?
    ) -> MLXArray {
        let hidden = x + attention(inputNorm(x), mask: mask, cache: cache)
        return hidden + mlp(postAttentionNorm(hidden))
    }
}

final class MellumBackbone: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo var layers: [MellumBlock]
    @ModuleInfo var norm: RMSNorm

    let config: MellumConfig
    let firstSliding: Int?

    init(_ config: MellumConfig, makeProjection: (Int, String, Int, Int) -> MoESwitchedLinear) {
        self.config = config
        firstSliding = config.layerTypes.firstIndex(of: .sliding)
        _embedTokens = ModuleInfo(wrappedValue: Embedding(
            embeddingCount: config.vocabSize, dimensions: config.hiddenSize), key: "embed_tokens")
        _layers = ModuleInfo(wrappedValue: config.layerTypes.indices.map { index in
            MellumBlock(config, index: index) { makeProjection(index, $0, $1, $2) }
        })
        _norm = ModuleInfo(wrappedValue: RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps))
    }

    func callAsFunction(_ tokens: MLXArray, caches: [KVCacheProtocol]?) -> MLXArray {
        var x = embedTokens(tokens)
        let length = x.dim(1)
        let fullMask: MLXFast.ScaledDotProductAttentionMaskMode = length > 1 ? .causal : .none
        var slidingMask = fullMask
        if let index = firstSliding {
            let cache = caches?[index]
            let retained = (cache as? RotatingKVCache)?.maskCacheLength ?? cache?.sequenceLength ?? 0
            if retained + length > config.slidingWindow {
                let queries = MLXArray(retained ..< (retained + length)).reshaped(length, 1)
                let keys = MLXArray(0 ..< (retained + length)).reshaped(1, -1)
                slidingMask = .array((keys .<= queries) .&& ((queries - keys) .< config.slidingWindow))
            }
        }
        for (index, layer) in layers.enumerated() {
            let mask = config.layerTypes[index] == .full ? fullMask : slidingMask
            x = layer(x, mask: mask, cache: caches?[index])
        }
        return norm(x)
    }
}

public final class MellumForCausalLM: Module {
    @ModuleInfo var model: MellumBackbone
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    init(_ config: MellumConfig, makeProjection: (Int, String, Int, Int) -> MoESwitchedLinear) {
        _model = ModuleInfo(wrappedValue: MellumBackbone(config, makeProjection: makeProjection))
        _lmHead = ModuleInfo(wrappedValue: config.tieWordEmbeddings
            ? nil : Linear(config.hiddenSize, config.vocabSize, bias: false), key: "lm_head")
    }

    public func callAsFunction(
        _ tokens: MLXArray, caches: [KVCacheProtocol]? = nil, lastTokenOnly: Bool = false
    ) -> MLXArray {
        var hidden = model(tokens, caches: caches)
        if lastTokenOnly { hidden = hidden[0..., (hidden.dim(1) - 1)..., 0...] }
        return lmHead?(hidden) ?? model.embedTokens.asLinear(hidden)
    }
}
