import Foundation
import KrillCache
import KrillRegistry
import KrillRuntime
import KrillTokenizer
import MLX
import MLXNN
import MLXRandom
import XCTest
@testable import KrillCore

final class Qwen35MoEModelTests: XCTestCase {
    private let tinyText = """
        {
          "hidden_size": 64, "vocab_size": 64, "num_hidden_layers": 3,
          "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
          "full_attention_interval": 2,
          "linear_num_key_heads": 1, "linear_num_value_heads": 2,
          "linear_key_head_dim": 32, "linear_value_head_dim": 32, "linear_conv_kernel_dim": 3,
          "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 64,
          "shared_expert_intermediate_size": 64, "max_position_embeddings": 262144,
          "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25}
        }
        """

    private func configData(packed: Bool) -> Data {
        let quantization = packed ? """
            , "quantization": {
              "bits": 4, "group_size": 64, "mode": "affine",
              "language_model.model.layers.0.mlp.gate": {"bits": 8, "group_size": 64},
              "language_model.model.layers.0.mlp.shared_expert_gate": {"bits": 8, "group_size": 64}
            }
            """ : ""
        return Data("""
            {"model_type": "qwen3_5_moe", "architectures": ["Qwen3_5MoeForConditionalGeneration"],
             "vision_config": {}, "text_config": \(tinyText) \(quantization)}
            """.utf8)
    }

    func testConfigAndFamilyDispatch() throws {
        let data = configData(packed: true)
        let config = try JSONDecoder().decode(Qwen35MoEConfig.self, from: data)
        let flat = try JSONDecoder().decode(Qwen35MoEConfig.self, from: Data(tinyText.utf8))
        XCTAssertEqual(config.hiddenSize, 64)
        XCTAssertEqual(config.headDim, 32)
        XCTAssertEqual(config.text.partialRotaryFactor, 0.25)
        XCTAssertEqual(config.ropeTheta, 10_000_000)
        XCTAssertEqual(config.maxPositionEmbeddings, 262144)
        XCTAssertEqual(config.numExperts, 4)
        XCTAssertEqual(config.topK, 2)
        XCTAssertEqual(config.moeIntermediateSize, 64)
        XCTAssertEqual(config.sharedExpertIntermediateSize, 64)
        XCTAssertTrue(config.normTopKProb)
        XCTAssertEqual(config.quantization?.bits, 4)
        XCTAssertEqual(config.quantization?.effective(for: "language_model.model.layers.0.mlp.gate").bits, 8)
        XCTAssertNil(flat.quantization)
        XCTAssertEqual((0 ..< config.numHiddenLayers).map(config.text.isLinearLayer), [true, false, true])
        XCTAssertEqual(detectedArchitectureID(architectures: ["Qwen3_5MoeForConditionalGeneration"],
                                              modelType: ""), "qwen3_5_moe")
        XCTAssertEqual(detectedArchitectureID(architectures: [], modelType: "qwen3_5_moe_text"), "qwen3_5_moe")
        XCTAssertEqual(detectedArchitectureID(architectures: ["Qwen3_5ForConditionalGeneration"],
                                              modelType: "qwen3_5"), "qwen3_5")
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(ModelFamily.detect(from: json), .qwen35MoE)
        XCTAssertEqual(ModelFamily.detect(from: ["architectures": ["Qwen3_5MoeForCausalLM"]]), .qwen35MoE)
        XCTAssertEqual(ModelCapabilities.capabilities(for: .qwen35MoE), [.textGeneration, .tools])
        XCTAssertEqual(AliasMap.resolve("ornith-1.5-35b")?.repo, "ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit")
    }

    func testPackedCheckpointKeysAndIncrementalDecode() throws {
        try withMLX {
            let data = configData(packed: true)
            let config = try JSONDecoder().decode(Qwen35MoEConfig.self, from: data)
            let weights = randomWeights(config)
            let routerPaths = ["model.layers.0.mlp.gate.weight", "model.layers.0.mlp.shared_expert_gate.weight"]
            let packedLinearPath = "model.layers.0.linear_attn.in_proj_a.weight"
            var packed: [String: MLXArray] = [:]
            for (path, value) in weights {
                let key = "language_model." + path
                if path.contains(".switch_mlp.") || routerPaths.contains(path) || path == packedLinearPath {
                    let prefix = String(key.dropLast(".weight".count))
                    let bits = routerPaths.contains(path) ? 8 : 4
                    let (weight, scales, biases) = quantized(value, groupSize: 64, bits: bits)
                    packed[key] = weight
                    packed[prefix + ".scales"] = scales
                    packed[prefix + ".biases"] = biases
                } else {
                    packed[key] = value
                }
            }
            try withCheckpoint(config: data, weights: packed) { directory in
                let loaded = try loadModel(from: directory)
                XCTAssertEqual(ModelFamily(rawValue: loaded.family), .qwen35MoE)
                XCTAssertEqual(loaded.cacheSpec, [.ssm, .standard, .ssm])
                XCTAssertNil(loaded.multimodalForward)
                let model = try XCTUnwrap(loaded.module as? Qwen35ForCausalLM)
                let mlp = try XCTUnwrap(model.model.layers[0].mlp as? Qwen35SparseMLP)
                XCTAssertEqual((mlp.gate as? QuantizedLinear)?.bits, 8)
                XCTAssertEqual((mlp.sharedExpertGate as? QuantizedLinear)?.bits, 8)
                XCTAssertEqual((mlp.switchMLP.gateProj as? MoEQuantizedSwitchedLinear)?.bits, 4)
                XCTAssertEqual((model.model.layers[0].linearAttn?.inProjA as? QuantizedLinear)?.bits, 4)
                XCTAssertFalse(model.model.layers[0].linearAttn?.inProjB is QuantizedLinear)
                XCTAssertNotNil(model.model.layers[1].selfAttn)
                let keys = Set(model.parameters().flattened().map { "language_model." + $0.0 })
                XCTAssertEqual(keys, Set(packed.keys))
                XCTAssertTrue(keys.contains("language_model.model.layers.0.mlp.switch_mlp.down_proj.scales"))

                let tokens = MLXArray([Int32(1), 5, 9, 4, 7, 3]).reshaped(1, 6)
                let full = loaded.forward(tokens, nil)
                let caches = makeKVCaches(spec: loaded.cacheSpec, numLayers: loaded.numLayers)
                let prefill = try XCTUnwrap(loaded.prefillForward)
                let first = prefill(tokens[0..., 0 ..< 2], caches)
                let second = prefill(tokens[0..., 2 ..< 4], caches)
                let decoded = loaded.forward(tokens[0..., 4 ..< 5], caches)
                let last = loaded.forward(tokens[0..., 5 ..< 6], caches)
                for (position, logits) in [(1, first), (3, second), (4, decoded), (5, last)] {
                    XCTAssertTrue(allClose(logits, full[0..., position ..< (position + 1)],
                                           rtol: 1e-4, atol: 1e-5).item(Bool.self), "Position \(position)")
                }
                XCTAssertEqual(caches.map(\.sequenceLength), [6, 6, 6])
                XCTAssertNotNil((caches[0] as? GatedDeltaCache)?.ssmState)
                XCTAssertNotNil((caches[2] as? GatedDeltaCache)?.convState)

                packed.removeValue(forKey: "language_model.model.layers.0.mlp.switch_mlp.gate_proj.scales")
                try save(arrays: packed, url: directory.appendingPathComponent("model.safetensors"))
                XCTAssertThrowsError(try loadModel(from: directory))
            }
        }
    }

    func testRawFusedExpertsAndNormConversionMatchMLXLayout() throws {
        try withMLX {
            let data = configData(packed: false)
            let config = try JSONDecoder().decode(Qwen35MoEConfig.self, from: data)
            let weights = randomWeights(config)
            var raw: [String: MLXArray] = ["model.visual.weight": MLXArray(0), "mtp.weight": MLXArray(0)]
            for (key, weight) in weights where !key.contains(".switch_mlp.") {
                let path = key.hasPrefix("model.") ? "model.language_model." + key.dropFirst(6) : key
                if key.hasSuffix("conv1d.weight") {
                    raw[path] = weight.movedAxis(source: 1, destination: 2)
                } else if key.hasSuffix("layernorm.weight") || key == "model.norm.weight"
                            || key.hasSuffix(".q_norm.weight") || key.hasSuffix(".k_norm.weight") {
                    raw[path] = weight - 1
                } else {
                    raw[path] = weight
                }
            }
            for i in 0 ..< config.numHiddenLayers {
                let rawPrefix = "model.language_model.layers.\(i).mlp.experts."
                let mlxPrefix = "model.layers.\(i).mlp.switch_mlp."
                let gate = try XCTUnwrap(weights[mlxPrefix + "gate_proj.weight"])
                let up = try XCTUnwrap(weights[mlxPrefix + "up_proj.weight"])
                raw[rawPrefix + "gate_up_proj"] = concatenated([gate, up], axis: 1)
                raw[rawPrefix + "down_proj"] = try XCTUnwrap(weights[mlxPrefix + "down_proj.weight"])
            }
            let mapped = try qwen35MoETextWeights(raw, config: config)
            XCTAssertEqual(Set(mapped.keys), Set(weights.keys))
            for (key, weight) in weights {
                XCTAssertTrue(allClose(try XCTUnwrap(mapped[key]), weight).item(Bool.self), key)
            }
            try withCheckpoint(config: data, weights: raw) { directory in
                let loaded = try loadModel(from: directory)
                let tokens = MLXArray([Int32(1), 5]).reshaped(1, 2)
                let logits = loaded.forward(tokens, nil)
                XCTAssertEqual(logits.shape, [1, 2, 64])
                XCTAssertTrue(isFinite(logits).all().item(Bool.self))
            }
        }
    }

    func testOfficialCheckpointGreedyParity() async throws {
        struct Reference: Decodable {
            let prompt: String
            let promptIDs: [Int]
            let generatedIDs: [Int]
        }
        let env = ProcessInfo.processInfo.environment
        guard let path = env["KRILL_QWEN35_MOE_MODEL_DIR"], let fixture = env["KRILL_QWEN35_MOE_REFERENCE"] else {
            throw XCTSkip("Set KRILL_QWEN35_MOE_MODEL_DIR and KRILL_QWEN35_MOE_REFERENCE to run mlx-lm parity.")
        }
        try XCTSkipUnless(MLXMetalRuntime.canInitializeMLXForTests, "MLX Metal is unavailable to this test process.")
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        let reference = try JSONDecoder().decode(Reference.self, from: Data(contentsOf: URL(fileURLWithPath: fixture)))
        let tokenizer = try await KrillTokenizer(from: directory)
        let rendered = KrillTokenizer.qwen35MoEPrompt(
            messages: [["role": "user", "content": reference.prompt]], enableThinking: false)
        let prompt = tokenizer.encodeWithoutSpecialTokens(rendered)
        XCTAssertEqual(prompt, reference.promptIDs)
        XCTAssertFalse(reference.generatedIDs.isEmpty)
        let model = try loadModel(from: directory)
        let caches = makeKVCaches(spec: model.cacheSpec, numLayers: model.numLayers)
        let prefill = try XCTUnwrap(model.prefillForward)
        var logits = prefill(MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count), caches)
        for (position, expected) in reference.generatedIDs.enumerated() {
            let token = argMax(logits, axis: -1).item(Int.self)
            guard token == expected else {
                XCTFail("Token \(position): expected \(expected), got \(token)")
                break
            }
            if position + 1 < reference.generatedIDs.count {
                logits = model.forward(MLXArray([Int32(token)]).reshaped(1, 1), caches)
            }
        }
    }

    private func randomWeights(_ config: Qwen35MoEConfig) -> [String: MLXArray] {
        MLXRandom.seed(42)
        let model = Qwen35ForCausalLM(config.text) { _ in
            Qwen35SparseMLP(config) { _, input, output in
                MoESwitchedLinear(weight: MLXArray.zeros([config.numExperts, output, input]))
            }
        }
        return Dictionary(uniqueKeysWithValues: model.parameters().flattened().sorted { $0.0 < $1.0 }.map { path, value in
            let center: Float = path.hasSuffix("norm.weight") ? 1 : 0
            return (path, center + 0.08 * MLXRandom.normal(value.shape))
        })
    }

    private func withMLX(_ body: () throws -> Void) throws {
        try XCTSkipUnless(MLXMetalRuntime.canInitializeMLXForTests, "MLX Metal is unavailable to this test process.")
        try Device.withDefaultDevice(.cpu, body)
    }

    private func withCheckpoint(
        config: Data, weights: [String: MLXArray], body: (URL) throws -> Void
    ) throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        try config.write(to: directory.appendingPathComponent("config.json"))
        try save(arrays: weights, url: directory.appendingPathComponent("model.safetensors"))
        try body(directory)
    }
}
