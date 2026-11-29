import Foundation
import MLX
import MLXNN

struct Qwen35MoEConfig: Decodable, ModelConfig {
    let text: Qwen35Config
    let quantization: QuantizationConfig?
    let numExperts: Int
    let topK: Int
    let moeIntermediateSize: Int
    let sharedExpertIntermediateSize: Int
    let normTopKProb: Bool
    let maxPositionEmbeddings: Int

    var hiddenSize: Int { text.hiddenSize }
    var intermediateSize: Int { moeIntermediateSize }
    var numAttentionHeads: Int { text.numAttentionHeads }
    var numKeyValueHeads: Int { text.numKeyValueHeads }
    var numHiddenLayers: Int { text.numHiddenLayers }
    var vocabSize: Int { text.vocabSize }
    var rmsNormEps: Float { text.rmsNormEps }
    var ropeTheta: Float { text.ropeTheta }
    var headDim: Int { text.headDim }

    private enum Keys: String, CodingKey {
        case text = "text_config"
        case quantization
        case quantizationConfig = "quantization_config"
        case numExperts = "num_experts"
        case topK = "num_experts_per_tok"
        case moeIntermediateSize = "moe_intermediate_size"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case normTopKProb = "norm_topk_prob"
        case maxPositionEmbeddings = "max_position_embeddings"
    }

    init(from decoder: Decoder) throws {
        let root = try decoder.container(keyedBy: Keys.self)
        let textDecoder = root.contains(.text) ? try root.superDecoder(forKey: .text) : decoder
        let c = try textDecoder.container(keyedBy: Keys.self)
        text = try Qwen35Config(from: textDecoder, moe: true)
        quantization = try root.decodeIfPresent(QuantizationConfig.self, forKey: .quantization)
            ?? root.decodeIfPresent(QuantizationConfig.self, forKey: .quantizationConfig)
        numExperts = try c.decode(Int.self, forKey: .numExperts)
        topK = try c.decode(Int.self, forKey: .topK)
        moeIntermediateSize = try c.decode(Int.self, forKey: .moeIntermediateSize)
        sharedExpertIntermediateSize = try c.decode(Int.self, forKey: .sharedExpertIntermediateSize)
        normTopKProb = try c.decodeIfPresent(Bool.self, forKey: .normTopKProb) ?? true
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 131072
        guard topK > 0, numExperts >= topK,
              moeIntermediateSize > 0, sharedExpertIntermediateSize > 0,
              text.numHiddenLayers > 0, text.fullAttentionInterval > 0,
              text.numKeyValueHeads > 0, text.numAttentionHeads % text.numKeyValueHeads == 0,
              text.linearNumKeyHeads > 0, text.linearNumValueHeads > 0,
              text.linearNumValueHeads % text.linearNumKeyHeads == 0,
              text.linearConvKernelDim > 0 else {
            throw ModelLoadError.invalidConfig("Invalid Qwen3.5 MoE expert or attention dimensions")
        }
    }
}

final class Qwen35SparseMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: MoESwitchGLU
    @ModuleInfo(key: "shared_expert") var sharedExpert: Qwen35MLP
    @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear
    let topK: Int
    let normTopKProb: Bool

    init(_ c: Qwen35MoEConfig, makeProjection: (String, Int, Int) -> MoESwitchedLinear) {
        topK = c.topK
        normTopKProb = c.normTopKProb
        _gate = ModuleInfo(wrappedValue: Linear(c.hiddenSize, c.numExperts, bias: false), key: "gate")
        _switchMLP = ModuleInfo(
            wrappedValue: MoESwitchGLU(inputDims: c.hiddenSize, hiddenDims: c.moeIntermediateSize,
                                       activation: .swiglu, makeProjection: makeProjection),
            key: "switch_mlp")
        _sharedExpert = ModuleInfo(wrappedValue: Qwen35MLP(c.hiddenSize, c.sharedExpertIntermediateSize),
                                   key: "shared_expert")
        _sharedExpertGate = ModuleInfo(wrappedValue: Linear(c.hiddenSize, 1, bias: false), key: "shared_expert_gate")
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let flat = x.reshaped(-1, x.dim(-1))
        let gates = softmax(gate(flat), axis: -1, precise: true)
        let selected = argPartition(gates, kth: -topK, axis: -1)[0..., (gates.dim(-1) - topK)...]
        var scores = takeAlong(gates, selected, axis: -1)
        if normTopKProb {
            scores = scores / scores.sum(axis: -1, keepDims: true)
        }
        let routed = (switchMLP(flat, indices: selected) * scores.expandedDimensions(axis: -1)).sum(axis: -2)
        return (routed + sigmoid(sharedExpertGate(flat)) * sharedExpert(flat)).reshaped(x.shape)
    }
}

func qwen35MoETextWeights(
    _ checkpoint: [String: MLXArray], config: Qwen35MoEConfig
) throws -> [String: MLXArray] {
    var weights: [String: MLXArray] = [:]
    for (key, value) in checkpoint {
        if key.hasPrefix("vision_tower.") || key.hasPrefix("model.visual.")
            || key.hasPrefix("mtp.") || key.contains(".mtp.") {
            continue
        }
        let name: String
        if key.hasPrefix("model.language_model.") {
            name = "model." + key.dropFirst("model.language_model.".count)
        } else if key.hasPrefix("language_model.") {
            name = String(key.dropFirst("language_model.".count))
        } else {
            name = key
        }
        if config.text.tieWordEmbeddings && name.hasPrefix("lm_head.") { continue }
        guard weights.updateValue(value, forKey: name) == nil else {
            throw ModelLoadError.invalidConfig("Duplicate Qwen3.5 MoE weight: \(name)")
        }
    }

    let transposeConv = weights.contains {
        $0.key.hasSuffix("conv1d.weight") && $0.value.ndim == 3 && $0.value.dim(-1) != 1
    }
    let normSuffixes = [".input_layernorm.weight", ".post_attention_layernorm.weight",
                        "model.norm.weight", ".q_norm.weight", ".k_norm.weight"]
    for (key, value) in weights {
        if key.hasSuffix("conv1d.weight"), value.ndim == 3, value.dim(-1) != 1 {
            weights[key] = value.movedAxis(source: 2, destination: 1)
        } else if transposeConv, value.ndim == 1, normSuffixes.contains(where: { key.hasSuffix($0) }) {
            weights[key] = value + 1
        }
    }

    for layer in 0 ..< config.numHiddenLayers {
        let mlp = "model.layers.\(layer).mlp"
        guard let fused = weights.removeValue(forKey: mlp + ".experts.gate_up_proj") else { continue }
        let mid = config.moeIntermediateSize
        guard fused.shape == [config.numExperts, 2 * mid, config.hiddenSize],
              let down = weights.removeValue(forKey: mlp + ".experts.down_proj") else {
            throw ModelLoadError.invalidConfig("Invalid fused Qwen3.5 MoE experts in layer \(layer)")
        }
        let prefix = mlp + ".switch_mlp."
        weights[prefix + "gate_proj.weight"] = fused[0..., 0 ..< mid, 0...]
        weights[prefix + "up_proj.weight"] = fused[0..., mid..., 0...]
        weights[prefix + "down_proj.weight"] = down
    }
    return weights
}
