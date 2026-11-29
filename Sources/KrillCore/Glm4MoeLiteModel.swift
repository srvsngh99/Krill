import Foundation
import MLX

struct Glm4MoeLiteConfig: Decodable, Sendable, ModelConfig {
    static let modelType = "glm4_moe_lite"

    let backbone: DeepSeekConfig
    var hiddenSize: Int { backbone.hiddenSize }
    var intermediateSize: Int { backbone.intermediateSize }
    var numAttentionHeads: Int { backbone.numAttentionHeads }
    var numKeyValueHeads: Int { backbone.numKeyValueHeads }
    var numHiddenLayers: Int { backbone.numHiddenLayers }
    var vocabSize: Int { backbone.vocabSize }
    var rmsNormEps: Float { backbone.rmsNormEps }
    var ropeTheta: Float { backbone.ropeTheta }
    var maxPositionEmbeddings: Int { backbone.maxPositionEmbeddings }
    var headDim: Int { backbone.headDim }
    var quantization: QuantizationConfig? { backbone.quantization }

    init(from decoder: Decoder) throws {
        backbone = try DeepSeekConfig(from: decoder, modelTypeOverride: Self.modelType)
        guard backbone.topkMethod == "noaux_tc", backbone.moeLayerFreq > 0 else {
            throw ModelLoadError.unsupportedArchitecture("Invalid GLM-4.7-Flash MoE routing configuration")
        }
    }

    func discardPredictionLayers(_ weights: inout [String: MLXArray]) {
        for key in weights.keys where key.hasPrefix("model.layers.") {
            let parts = key.split(separator: ".", maxSplits: 3)
            if parts.count == 4, let layer = Int(parts[2]), layer >= numHiddenLayers {
                weights.removeValue(forKey: key)
            }
        }
    }
}
