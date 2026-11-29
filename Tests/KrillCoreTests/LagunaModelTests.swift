import KrillCache
import KrillRegistry
import KrillRuntime
import MLX
import MLXNN
import MLXRandom
import XCTest
@testable import KrillCore

final class LagunaModelTests: XCTestCase {
    private let tinyJSON = """
    {
        "model_type": "laguna",
        "hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 3,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32, "vocab_size": 64,
        "layer_types": ["full_attention", "sliding_attention", "full_attention"],
        "num_attention_heads_per_layer": [2, 4, 2],
        "mlp_layer_types": ["dense", "sparse", "sparse"],
        "num_experts": 4, "num_experts_per_tok": 2,
        "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32,
        "moe_routed_scaling_factor": 2.5, "sliding_window": 4,
        "rope_parameters": {
            "full_attention": {"rope_type": "yarn", "rope_theta": 500000, "factor": 32, "partial_rotary_factor": 0.5},
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000}
        },
        "quantization": {
            "bits": 4, "group_size": 32,
            "model.layers.1.mlp.gate.proj": {"bits": 8, "group_size": 64}
        }
    }
    """

    func testReferenceConfigAndRuntimeRouting() throws {
        let fixture = try XCTUnwrap(Bundle.module.url(forResource: "laguna-config", withExtension: "json",
                                                      subdirectory: "Fixtures"))
        let data = try Data(contentsOf: fixture)
        let config = try JSONDecoder().decode(LagunaConfig.self, from: data)
        XCTAssertEqual(config.numHiddenLayers, 40)
        XCTAssertEqual(config.headsPerLayer.prefix(5), [48, 64, 64, 64, 48])
        XCTAssertEqual(config.numKeyValueHeads, 8)
        XCTAssertEqual(config.mlpTypes.first, .dense)
        XCTAssertEqual(config.mlpTypes.filter { $0 == .sparse }.count, 39)
        XCTAssertEqual(config.cacheSpec.filter { $0 == .rotating(window: 512) }.count, 30)
        XCTAssertEqual(config.rotaryDimensions(for: .full), 64)
        XCTAssertEqual(config.rotaryDimensions(for: .sliding), 128)
        XCTAssertEqual(config.rotary(for: .full)?.type, .yarn)
        XCTAssertEqual(config.rotary(for: .full)?.scaling.factor, 64)
        XCTAssertEqual(config.rotary(for: .full)?.scaling.betaFast, 64)
        XCTAssertEqual(config.ropeTheta, 500_000)
        XCTAssertEqual(config.rotary(for: .sliding)?.base, 10_000)
        XCTAssertEqual(config.numExperts, 256)
        XCTAssertEqual(config.topK, 8)
        XCTAssertEqual(config.routedScale, 2.5)
        XCTAssertEqual(config.routerScore, .sigmoid)
        XCTAssertFalse(config.qkvBias)
        XCTAssertFalse(config.attentionBias)
        XCTAssertTrue(config.gating)
        XCTAssertNil(config.quantization)

        XCTAssertEqual(detectedArchitectureID(architectures: ["LagunaForCausalLM"], modelType: ""), "laguna")
        XCTAssertEqual(detectedArchitectureID(architectures: [], modelType: "laguna"), "laguna")
        XCTAssertEqual(ModelFamily.detect(from: ["architectures": ["LagunaForCausalLM"]]), .laguna)
        XCTAssertEqual(ModelFamily.detect(from: ["model_type": "laguna"]), .laguna)
        let adapter = ModelAdapter(family: .laguna)
        XCTAssertEqual(adapter.tokenizerPrompt, .laguna)
        XCTAssertEqual(adapter.chatTemplate, .laguna)
        XCTAssertEqual(adapter.kvCacheQuantization, .fp16Only)
        XCTAssertEqual(ModelCapabilities.capabilities(for: .laguna), [.textGeneration, .moe, .tools])
        XCTAssertEqual(AliasMap.resolve("laguna-xs.2")?.repo, "mlx-community/Laguna-XS.2-4bit")
    }

    func testRejectsInconsistentScheduleAndInvalidQuantization() throws {
        let malformed = tinyJSON.replacingOccurrences(of: "[2, 4, 2]", with: "[2, 4]")
        XCTAssertThrowsError(try JSONDecoder().decode(LagunaConfig.self, from: Data(malformed.utf8)))
        let invalidGroup = tinyJSON.replacingOccurrences(of: #""group_size": 32"#, with: #""group_size": 0"#)
        XCTAssertThrowsError(try JSONDecoder().decode(LagunaConfig.self, from: Data(invalidGroup.utf8)))
    }

    func testLoadsPackedExpertsAndCachedDecodeMatchesFullForward() throws {
        try XCTSkipUnless(MLXMetalRuntime.canInitializeMLXForTests, "MLX Metal is unavailable to this test process.")
        try Device.withDefaultDevice(.cpu) {
            let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }

            let config = Data(tinyJSON.utf8)
            let file = directory.appendingPathComponent("model.safetensors")
            let weights = try tinyWeights()
            try save(arrays: weights, url: file)
            try config.write(to: directory.appendingPathComponent("config.json"))
            let loaded = try loadModel(from: directory)
            let model = try XCTUnwrap(loaded.module as? LagunaForCausalLM)

            XCTAssertEqual(ModelFamily(rawValue: loaded.family), .laguna)
            XCTAssertEqual(loaded.cacheSpec, [.standard, .rotating(window: 4), .standard])
            XCTAssertEqual(model.model.layers.map { $0.attention.heads }, [2, 4, 2])
            XCTAssertTrue(model.model.layers[0].mlp is Qwen35MLP)
            let sparse = try XCTUnwrap(model.model.layers[1].mlp as? LagunaMoE)
            let mixed = try XCTUnwrap(model.model.layers[2].mlp as? LagunaMoE)
            XCTAssertFalse(mixed.switchMLP.gateProj is MoEQuantizedSwitchedLinear)
            XCTAssertEqual(mixed.switchMLP.gateProj.weight.shape, [4, 32, 64])
            XCTAssertEqual((sparse.gate.proj as? QuantizedLinear)?.bits, 8)
            XCTAssertEqual(sparse.switchMLP.upProj.weight.shape, [4, 32, 8])
            XCTAssertEqual((sparse.switchMLP.downProj as? MoEQuantizedSwitchedLinear)?.scales.shape, [4, 64, 1])
            XCTAssertEqual(sparse.gate.correctionBias.dtype, .bfloat16)
            XCTAssertEqual((model.model.layers[0].attention.gProj as? QuantizedLinear)?.bits, 4)
            XCTAssertFalse(model.model.layers[1].attention.gProj is QuantizedLinear)
            XCTAssertEqual(Set(model.parameters().flattened().map(\.0)),
                           Set(weights.keys))

            let tokens = MLXArray((0 ..< 40).map { Int32(($0 * 13) % 64) }).reshaped(1, 40)
            let full = loaded.forward(tokens, nil)
            eval(full)
            let caches = makeKVCaches(spec: loaded.cacheSpec, numLayers: loaded.numLayers)
            let steps = [0 ..< 2, 2 ..< 37, 37 ..< 39, 39 ..< 40].map { span in
                let logits = loaded.forward(tokens[0..., span], caches)
                eval(logits)
                return logits
            }
            XCTAssertTrue(allClose(full, concatenated(steps, axis: 1), rtol: 2e-4, atol: 5e-5).item(Bool.self))
            XCTAssertEqual(caches.map(\.sequenceLength), [40, 40, 40])
            XCTAssertEqual(caches.map { $0.snapshot()?.keys.dim(2) }, [40, 4, 40])
            let prefill = try XCTUnwrap(loaded.prefillForward)
            XCTAssertTrue(allClose(prefill(tokens, nil), steps[3], rtol: 2e-4, atol: 5e-5).item(Bool.self))

            var legacy = weights
            let prefix = "model.layers.1.mlp."
            legacy[prefix + "experts.e_score_correction_bias"] = legacy.removeValue(forKey: prefix + "gate.e_score_correction_bias")
            legacy[prefix + "gate.weight"] = legacy.removeValue(forKey: prefix + "gate.proj.weight")
            for key in weights.keys where key.hasPrefix(prefix + "switch_mlp.") {
                let tensor = try XCTUnwrap(legacy.removeValue(forKey: key))
                let field = key.dropFirst((prefix + "switch_mlp.").count)
                for expert in 0 ..< 4 { legacy[prefix + "experts.\(expert).\(field)"] = tensor[expert] }
            }
            let wrapped = Dictionary(uniqueKeysWithValues: legacy.map { ("language_model." + $0.key, $0.value) })
            try save(arrays: wrapped, url: file)
            let repacked = try loadLaguna(configData: config, directory: directory)
            XCTAssertTrue(allClose(repacked.forward(tokens, nil), full).item(Bool.self))
            legacy.removeValue(forKey: prefix + "experts.2.up_proj.scales")
            try save(arrays: legacy, url: file)
            XCTAssertThrowsError(try loadLaguna(configData: config, directory: directory))
        }
    }

    private func tinyWeights() throws -> [String: MLXArray] {
        MLXRandom.seed(42)
        var weights: [String: MLXArray] = [:]
        func norm(_ path: String, _ width: Int) {
            weights["model." + path + ".weight"] = .ones([width])
        }
        func projection(_ path: String, _ shape: [Int], bits: Int? = 4, groupSize: Int = 32) throws {
            let weight = MLXRandom.normal(shape) * 0.08
            if let bits {
                let packed = quantized(weight, groupSize: groupSize, bits: bits)
                weights[path + ".weight"] = packed.wq
                weights[path + ".scales"] = packed.scales
                weights[path + ".biases"] = try XCTUnwrap(packed.biases)
            } else {
                weights[path + ".weight"] = weight
            }
        }

        try projection("model.embed_tokens", [64, 64])
        try projection("lm_head", [64, 64])
        norm("norm", 64)
        for layer in 0 ..< 3 {
            let path = "layers.\(layer)"
            let queryWidth = layer == 1 ? 128 : 64
            norm(path + ".input_layernorm", 64)
            norm(path + ".post_attention_layernorm", 64)
            norm(path + ".self_attn.q_norm", 32)
            norm(path + ".self_attn.k_norm", 32)
            let attn = "model." + path + ".self_attn."
            for (name, shape) in [("q", [queryWidth, 64]), ("k", [32, 64]), ("v", [32, 64]), ("o", [64, queryWidth])] {
                try projection(attn + name + "_proj", shape)
            }
            try projection(attn + "g_proj", [queryWidth / 32, 64], bits: layer == 1 ? nil : 4)
            let mlp = "model." + path + ".mlp."
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                if layer == 0 {
                    try projection(mlp + proj, [64, 64])
                } else {
                    let shape = proj == "down_proj" ? [64, 32] : [32, 64]
                    let bits: Int? = layer == 2 && proj == "gate_proj" ? nil : 4
                    try projection(mlp + "switch_mlp." + proj, [4] + shape, bits: bits)
                    try projection(mlp + "shared_expert." + proj, shape)
                }
            }
            if layer > 0 {
                try projection(mlp + "gate.proj", [4, 64], bits: layer == 1 ? 8 : 4,
                               groupSize: layer == 1 ? 64 : 32)
                weights[mlp + "gate.e_score_correction_bias"] = MLXArray([Float(0.01), 0.02, 0, -0.01])
                    .asType(.bfloat16)
            }
        }
        return weights
    }
}
