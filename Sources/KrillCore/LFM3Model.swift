import Foundation
import KrillCache
import MLX
import MLXFast
import MLXNN

public struct LFM3Config: ModelConfig, Decodable, Sendable {
    enum LayerType: String, Decodable, Sendable {
        case conv
        case fullAttention = "full_attention"
        case slidingAttention = "sliding_attention"
    }

    struct RopeParameters: Decodable, Sendable {
        let ropeTheta: Float
        let partialRotaryFactor: Float?
        let ropeType: String?

        enum CodingKeys: String, CodingKey {
            case ropeTheta = "rope_theta"
            case partialRotaryFactor = "partial_rotary_factor"
            case ropeType = "rope_type"
        }
    }

    public let hiddenSize: Int
    public let intermediateSize: Int
    public let numAttentionHeads: Int
    public let numKeyValueHeads: Int
    public let numHiddenLayers: Int
    public let vocabSize: Int
    public let headDim: Int
    public let rmsNormEps: Float
    public let maxPositionEmbeddings: Int
    public let quantization: QuantizationConfig?
    public var ropeTheta: Float { ropeParameters[.fullAttention]?.ropeTheta ?? 1_000_000 }

    let layerTypes: [LayerType]
    let ropeParameters: [LayerType: RopeParameters]
    let slidingWindow: Int
    let convKernelSize: Int
    let convBias: Bool
    let useSandwichNorm: Bool
    let tieWordEmbeddings: Bool

    var cacheSpec: [KVCacheKind] {
        layerTypes.map {
            switch $0 {
            case .conv: return .ssm
            case .fullAttention: return .standard
            case .slidingAttention: return .rotating(window: slidingWindow)
            }
        }
    }

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case numHiddenLayers = "num_hidden_layers"
        case vocabSize = "vocab_size"
        case headDim = "head_dim"
        case rmsNormEps = "norm_eps"
        case maxPositionEmbeddings = "max_position_embeddings"
        case quantization
        case layerTypes = "layer_types"
        case ropeParameters = "rope_parameters"
        case slidingWindow = "sliding_window"
        case convKernelSize = "conv_L_cache"
        case convBias = "conv_bias"
        case useSandwichNorm = "use_sandwich_norm"
        case tieWordEmbeddings = "tie_word_embeddings"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        numAttentionHeads = try c.decode(Int.self, forKey: .numAttentionHeads)
        numKeyValueHeads = try c.decode(Int.self, forKey: .numKeyValueHeads)
        numHiddenLayers = try c.decode(Int.self, forKey: .numHiddenLayers)
        vocabSize = try c.decode(Int.self, forKey: .vocabSize)
        guard numHiddenLayers > 0, numAttentionHeads > 0, numKeyValueHeads > 0,
              numAttentionHeads.isMultiple(of: numKeyValueHeads),
              hiddenSize > 0, intermediateSize > 0, vocabSize > 0 else {
            throw DecodingError.dataCorrupted(.init(codingPath: c.codingPath,
                                                     debugDescription: "Invalid LFM3 model dimensions"))
        }
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? hiddenSize / numAttentionHeads
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-5
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 128_000
        quantization = try c.decodeIfPresent(QuantizationConfig.self, forKey: .quantization)
        slidingWindow = try c.decodeIfPresent(Int.self, forKey: .slidingWindow) ?? 256
        convKernelSize = try c.decodeIfPresent(Int.self, forKey: .convKernelSize) ?? 7
        convBias = try c.decodeIfPresent(Bool.self, forKey: .convBias) ?? false
        useSandwichNorm = try c.decodeIfPresent(Bool.self, forKey: .useSandwichNorm) ?? true
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? true
        layerTypes = try c.decodeIfPresent([LayerType].self, forKey: .layerTypes)
            ?? (0 ..< numHiddenLayers).map { index in
                if index % 4 == 2 { return .fullAttention }
                if index % 4 == 0 && index > 0 { return .slidingAttention }
                return .conv
            }
        guard layerTypes.count == numHiddenLayers else {
            throw DecodingError.dataCorruptedError(
                forKey: .layerTypes, in: c, debugDescription: "Expected one LFM3 operator per layer")
        }
        guard headDim > 0, headDim.isMultiple(of: 2), convKernelSize > 0,
              !layerTypes.contains(.slidingAttention) || slidingWindow > 1 else {
            throw DecodingError.dataCorrupted(.init(codingPath: c.codingPath,
                                                     debugDescription: "Invalid LFM3 head, kernel or window size"))
        }

        let rope = try c.decodeIfPresent([String: RopeParameters].self, forKey: .ropeParameters)
            ?? [
                LayerType.fullAttention.rawValue:
                    RopeParameters(ropeTheta: 1_000_000, partialRotaryFactor: 0.5, ropeType: nil),
                LayerType.slidingAttention.rawValue:
                    RopeParameters(ropeTheta: 10_000, partialRotaryFactor: nil, ropeType: nil),
            ]
        var parameters: [LayerType: RopeParameters] = [:]
        for type in Set(layerTypes) where type != .conv {
            guard let spec = rope[type.rawValue], spec.ropeType ?? "default" == "default",
                  spec.ropeTheta > 0, (0 ... 1).contains(spec.partialRotaryFactor ?? 1) else {
                throw DecodingError.dataCorruptedError(
                    forKey: .ropeParameters, in: c, debugDescription: "Unsupported LFM3 RoPE for \(type.rawValue)")
            }
            parameters[type] = spec
        }
        ropeParameters = parameters
    }
}

struct LFM3Rotary {
    let cosines: MLXArray
    let sines: MLXArray

    init(headDim: Int, parameters: LFM3Config.RopeParameters, offset: Int, length: Int, dtype: DType) {
        let rotatedPairs = Int(Float(headDim) * (parameters.partialRotaryFactor ?? 1)) / 2
        // Partial RoPE zeroes the tail of the full-head frequency table.
        let frequencies = (0 ..< headDim / 2).map {
            $0 < rotatedPairs ? powf(parameters.ropeTheta, -Float(2 * $0) / Float(headDim)) : 0
        }
        let positions = MLXArray(Int32(offset) ..< Int32(offset + length)).asType(.float32)
        let angles = positions.expandedDimensions(axis: -1) * MLXArray(frequencies)
        let fullAngles = concatenated([angles, angles], axis: -1)
        cosines = cos(fullAngles).asType(dtype).asType(.float32)
        sines = sin(fullAngles).asType(dtype).asType(.float32)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let x32 = x.asType(.float32)
        let halves = split(x32, parts: 2, axis: -1)
        let rotated = concatenated([-halves[1], halves[0]], axis: -1)
        return (x32 * cosines + rotated * sines).asType(x.dtype)
    }
}

final class LFM3Attention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float

    init(_ config: LFM3Config) {
        heads = config.numAttentionHeads
        kvHeads = config.numKeyValueHeads
        headDim = config.headDim
        scale = 1 / Float(headDim).squareRoot()
        let dim = config.hiddenSize
        _qProj = ModuleInfo(wrappedValue: Linear(dim, heads * headDim, bias: false), key: "q_proj")
        _kProj = ModuleInfo(wrappedValue: Linear(dim, kvHeads * headDim, bias: false), key: "k_proj")
        _vProj = ModuleInfo(wrappedValue: Linear(dim, kvHeads * headDim, bias: false), key: "v_proj")
        _oProj = ModuleInfo(wrappedValue: Linear(heads * headDim, dim, bias: false), key: "o_proj")
        _gateProj = ModuleInfo(wrappedValue: Linear(dim, heads, bias: false), key: "gate_proj")
        _qNorm = ModuleInfo(wrappedValue: RMSNorm(dimensions: headDim, eps: config.rmsNormEps), key: "q_norm")
        _kNorm = ModuleInfo(wrappedValue: RMSNorm(dimensions: headDim, eps: config.rmsNormEps), key: "k_norm")
    }

    func callAsFunction(_ x: MLXArray, rotary: LFM3Rotary, mask: MLXArray?, cache: KVCacheProtocol?) -> MLXArray {
        let batch = x.dim(0), length = x.dim(1)
        let q = rotary(qNorm(qProj(x).reshaped(batch, length, heads, headDim)).transposed(0, 2, 1, 3))
        var k = rotary(kNorm(kProj(x).reshaped(batch, length, kvHeads, headDim)).transposed(0, 2, 1, 3))
        var v = vProj(x).reshaped(batch, length, kvHeads, headDim).transposed(0, 2, 1, 3)
        if let cache { (k, v) = cache.update(keys: k, values: v) }
        let attention = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: mask)
        let gate = sigmoid(gateProj(x)).expandedDimensions(axis: -1)
        return oProj((attention.transposed(0, 2, 1, 3) * gate).reshaped(batch, length, -1))
    }
}

final class LFM3ShortConv: Module {
    @ModuleInfo(key: "in_proj") var inProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear
    @ModuleInfo var conv: Conv1d

    let channels: Int
    let historyLength: Int

    init(_ config: LFM3Config) {
        channels = config.hiddenSize
        historyLength = config.convKernelSize - 1
        _inProj = ModuleInfo(wrappedValue: Linear(channels, 3 * channels, bias: config.convBias), key: "in_proj")
        _outProj = ModuleInfo(wrappedValue: Linear(channels, channels, bias: config.convBias), key: "out_proj")
        _conv = ModuleInfo(wrappedValue: Conv1d(
            inputChannels: channels, outputChannels: channels, kernelSize: config.convKernelSize,
            groups: channels, bias: config.convBias))
    }

    func callAsFunction(_ x: MLXArray, cache: GatedDeltaCache?) -> MLXArray {
        let parts = split(inProj(x), parts: 3, axis: -1)
        let signal = parts[0] * parts[2]
        let history = cache?.convState ?? MLXArray.zeros([x.dim(0), historyLength, channels], dtype: signal.dtype)
        let input = concatenated([history, signal], axis: 1)
        if let cache {
            cache.convState = input[0..., x.dim(1)..., 0...]
            cache.advance(x.dim(1))
        }
        return outProj(parts[1] * conv(input.asType(conv.weight.dtype)).asType(signal.dtype))
    }
}

final class LFM3MLP: Module {
    @ModuleInfo var w1: Linear
    @ModuleInfo var w2: Linear
    @ModuleInfo var w3: Linear

    init(_ config: LFM3Config) {
        _w1 = ModuleInfo(wrappedValue: Linear(config.hiddenSize, config.intermediateSize, bias: false))
        _w2 = ModuleInfo(wrappedValue: Linear(config.intermediateSize, config.hiddenSize, bias: false))
        _w3 = ModuleInfo(wrappedValue: Linear(config.hiddenSize, config.intermediateSize, bias: false))
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { w2(silu(w1(x)) * w3(x)) }
}

final class LFM3Block: Module {
    @ModuleInfo(key: "self_attn") var attention: LFM3Attention?
    @ModuleInfo var conv: LFM3ShortConv?
    @ModuleInfo(key: "feed_forward") var feedForward: LFM3MLP
    @ModuleInfo(key: "operator_norm") var operatorNorm: RMSNorm
    @ModuleInfo(key: "post_operator_norm") var postOperatorNorm: RMSNorm?
    @ModuleInfo(key: "ffn_norm") var ffnNorm: RMSNorm
    @ModuleInfo(key: "post_ffn_norm") var postFFNNorm: RMSNorm?

    init(_ config: LFM3Config, type: LFM3Config.LayerType) {
        _attention = ModuleInfo(wrappedValue: type == .conv ? nil : LFM3Attention(config), key: "self_attn")
        _conv = ModuleInfo(wrappedValue: type == .conv ? LFM3ShortConv(config) : nil)
        _feedForward = ModuleInfo(wrappedValue: LFM3MLP(config), key: "feed_forward")
        func norm() -> RMSNorm { RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps) }
        _operatorNorm = ModuleInfo(wrappedValue: norm(), key: "operator_norm")
        _ffnNorm = ModuleInfo(wrappedValue: norm(), key: "ffn_norm")
        _postOperatorNorm = ModuleInfo(wrappedValue: config.useSandwichNorm ? norm() : nil, key: "post_operator_norm")
        _postFFNNorm = ModuleInfo(wrappedValue: config.useSandwichNorm ? norm() : nil, key: "post_ffn_norm")
    }

    func callAsFunction(_ x: MLXArray, rotary: LFM3Rotary?, mask: MLXArray?, cache: KVCacheProtocol?) -> MLXArray {
        let normalized = operatorNorm(x)
        let mixed: MLXArray
        if let conv {
            mixed = conv(normalized, cache: cache as? GatedDeltaCache)
        } else {
            mixed = attention!(normalized, rotary: rotary!, mask: mask, cache: cache)
        }
        let h = x + (postOperatorNorm?(mixed) ?? mixed)
        let ffn = feedForward(ffnNorm(h))
        return h + (postFFNNorm?(ffn) ?? ffn)
    }
}

final class LFM3Backbone: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo var layers: [LFM3Block]
    @ModuleInfo(key: "embedding_norm") var embeddingNorm: RMSNorm

    let config: LFM3Config

    init(_ config: LFM3Config) {
        self.config = config
        _embedTokens = ModuleInfo(wrappedValue: Embedding(
            embeddingCount: config.vocabSize, dimensions: config.hiddenSize), key: "embed_tokens")
        _layers = ModuleInfo(wrappedValue: config.layerTypes.map { LFM3Block(config, type: $0) })
        _embeddingNorm = ModuleInfo(wrappedValue: RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps), key: "embedding_norm")
    }

    func callAsFunction(_ tokens: MLXArray, caches: [KVCacheProtocol]?) -> MLXArray {
        var x = embedTokens(tokens)
        let length = x.dim(1)
        var rotary: [LFM3Config.LayerType: LFM3Rotary] = [:]
        var masks: [LFM3Config.LayerType: MLXArray] = [:]
        for (type, parameters) in config.ropeParameters {
            let cache = config.layerTypes.firstIndex(of: type).flatMap { caches?[$0] }
            let offset = cache?.sequenceLength ?? 0
            rotary[type] = LFM3Rotary(
                headDim: config.headDim, parameters: parameters, offset: offset, length: length, dtype: x.dtype)
            if type == .slidingAttention {
                let cachedRows = (cache as? RotatingKVCache)?.maskCacheLength ?? offset
                masks[type] = createSlidingWindowCausalMask(
                    newLen: length, cacheLen: cachedRows, window: config.slidingWindow, dtype: x.dtype)
            } else {
                masks[type] = createCachedCausalMask(newLen: length, cacheLen: offset, dtype: x.dtype)
            }
        }
        for (index, layer) in layers.enumerated() {
            let type = config.layerTypes[index]
            x = layer(x, rotary: rotary[type], mask: masks[type], cache: caches?[index])
        }
        return embeddingNorm(x)
    }
}

public final class LFM3ForCausalLM: Module {
    @ModuleInfo var model: LFM3Backbone
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: LFM3Config) {
        _model = ModuleInfo(wrappedValue: LFM3Backbone(config))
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
