import KrillCache
import KrillRegistry
import KrillRuntime
import MLX
import MLXRandom
import XCTest
@testable import KrillCore

final class Glm4MoeLiteModelTests: XCTestCase {
    private let tinyConfig = Data("""
    {
        "architectures": ["Glm4MoeLiteForCausalLM"],
        "model_type": "glm4_moe_lite",
        "hidden_size": 64, "intermediate_size": 96, "vocab_size": 64,
        "num_hidden_layers": 3, "num_attention_heads": 2,
        "q_lora_rank": 32, "kv_lora_rank": 64, "qk_nope_head_dim": 32,
        "qk_rope_head_dim": 8, "v_head_dim": 64, "rms_norm_eps": 0.00001,
        "n_routed_experts": 4, "moe_intermediate_size": 32, "num_experts_per_tok": 2,
        "first_k_dense_replace": 1, "moe_layer_freq": 2,
        "quantization": {"bits": 4, "group_size": 32, "mode": "affine"}
    }
    """.utf8)

    func testPublishedConfigAndFamilyRouting() throws {
        let data = Data("""
        {
            "architectures": ["Glm4MoeLiteForCausalLM"], "model_type": "glm4_moe_lite",
            "hidden_size": 2048, "intermediate_size": 10240, "vocab_size": 154880,
            "num_hidden_layers": 47, "num_attention_heads": 20, "num_key_value_heads": 20,
            "q_lora_rank": 768, "kv_lora_rank": 512, "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64, "v_head_dim": 256, "rope_theta": 1000000,
            "rope_scaling": null, "rms_norm_eps": 0.00001, "attention_bias": false,
            "n_routed_experts": 64, "n_shared_experts": 1, "moe_intermediate_size": 1536,
            "num_experts_per_tok": 4, "routed_scaling_factor": 1.8, "norm_topk_prob": true,
            "topk_method": "noaux_tc", "n_group": 1, "topk_group": 1,
            "first_k_dense_replace": 1, "max_position_embeddings": 202752,
            "quantization": {"bits": 4, "group_size": 64, "mode": "affine"}
        }
        """.utf8)
        let config = try JSONDecoder().decode(Glm4MoeLiteConfig.self, from: data)
        let model = config.backbone
        XCTAssertEqual(config.numHiddenLayers, 47)
        XCTAssertEqual(config.vocabSize, 154880)
        XCTAssertEqual(model.qLoraRank, 768)
        XCTAssertEqual(model.kvLoraRank, 512)
        XCTAssertEqual(model.headDim, 256)
        XCTAssertEqual(model.qkRopeHeadDim, 64)
        XCTAssertEqual(model.vHeadDim, 256)
        XCTAssertEqual(model.ropeTheta, 1_000_000)
        XCTAssertEqual(model.rmsNormEps, 1e-5)
        XCTAssertFalse(model.attentionBias)
        XCTAssertEqual(model.nRoutedExperts, 64)
        XCTAssertEqual(model.numExpertsPerToken, 4)
        XCTAssertEqual(model.routedScalingFactor, 1.8)
        XCTAssertTrue(model.normTopKProb)
        XCTAssertTrue(model.usesAbsorbedMLA)
        XCTAssertEqual((0 ..< 47).filter(model.isMoELayer), Array(1 ..< 47))
        XCTAssertEqual(config.quantization?.bits, 4)
        XCTAssertEqual(config.quantization?.groupSize, 64)

        let family = ModelFamily.glm4MoeLite
        XCTAssertEqual(family.rawValue, Glm4MoeLiteConfig.modelType)
        XCTAssertEqual(detectedArchitectureID(architectures: ["Glm4MoeLiteForCausalLM"], modelType: ""), family.rawValue)
        XCTAssertEqual(detectedArchitectureID(architectures: [], modelType: family.rawValue), family.rawValue)
        XCTAssertEqual(detectedArchitectureID(architectures: ["Glm4ForCausalLM"], modelType: "glm4"), "glm4")
        XCTAssertEqual(detectedArchitectureID(architectures: ["Glm4MoeForCausalLM"], modelType: "glm4_moe"), "glm")
        XCTAssertEqual(ModelFamily.detect(from: ["architectures": ["Glm4MoeLiteForCausalLM"]]), family)
        XCTAssertEqual(ModelFamily.detect(from: ["model_type": family.rawValue]), family)
        let alias = try XCTUnwrap(AliasMap.resolve("glm-4.7-flash"))
        XCTAssertEqual(alias.repo, "mlx-community/GLM-4.7-Flash-4bit")
        XCTAssertEqual(alias.family, family)
        XCTAssertEqual(alias.context, model.maxPositionEmbeddings)
        XCTAssertEqual(ModelCapabilities.capabilities(for: family), [.textGeneration, .tools])
        XCTAssertEqual(ModelAdapter(family: family).chatRouting, .denseEngine)
        XCTAssertEqual(ModelAdapter(family: family).kvCacheQuantization, .fp16Only)
    }

    func testQuantizedCheckpointKeyMappingAndCachedDecode() throws {
        try XCTSkipUnless(MLXMetalRuntime.canInitializeMLXForTests, "MLX Metal is unavailable to this test process.")
        try Device.withDefaultDevice(.cpu) {
            let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            let file = directory.appendingPathComponent("model.safetensors")
            var weights = try makeWeights()
            let predictionKey = "model.layers.3.input_layernorm.weight"
            weights[predictionKey] = .ones([64])
            try save(arrays: weights, url: file)

            let loaded = try loadGlm4MoeLite(configData: tinyConfig, directory: directory)
            let model = try XCTUnwrap(loaded.module as? DeepSeekForCausalLM)
            let layers = model.model.layers
            XCTAssertEqual(layers.map(\.isMoE), [false, false, true])
            XCTAssertTrue(layers.allSatisfy { $0.selfAttn is DeepSeekV3Attention })
            XCTAssertTrue(layers[0].mlp is DeepSeekMLP)
            let moe = try XCTUnwrap(layers[2].mlp as? DeepSeekMoE)
            XCTAssertNotNil(moe.sharedExperts)
            XCTAssertEqual(moe.switchMLP.gateProj.weight.shape, [4, 32, 8])
            XCTAssertEqual(moe.switchMLP.gateProj.weight.dtype, .uint32)
            XCTAssertEqual(moe.gate.eScoreBias?.dtype, .float32)
            XCTAssertEqual(ModelFamily(rawValue: loaded.family), .glm4MoeLite)
            let expected = Set(weights.keys).subtracting([predictionKey])
            XCTAssertEqual(Set(model.parameters().flattened().map(\.0)), expected)

            let tokens = MLXArray([Int32(1), 6, 3, 9, 12, 5]).reshaped(1, 6)
            let full = loaded.forward(tokens, nil)
            let caches = makeKVCaches(spec: loaded.cacheSpec, numLayers: loaded.numLayers)
            let prefill = try XCTUnwrap(loaded.prefillForward)
            let first = prefill(tokens[0..., 0 ..< 2], caches)
            XCTAssertTrue(allClose(first, full[0..., 1 ..< 2], rtol: 1e-4, atol: 1e-5).item(Bool.self))
            for range in [2 ..< 4, 4 ..< 5, 5 ..< 6] {
                let step = loaded.forward(tokens[0..., range], caches)
                XCTAssertTrue(allClose(step, full[0..., range], rtol: 1e-4, atol: 1e-5).item(Bool.self))
            }
            XCTAssertEqual(caches.map(\.sequenceLength), [6, 6, 6])
            XCTAssertEqual(caches.first?.snapshot()?.keys.shape, [1, 1, 6, 64])
            XCTAssertEqual(caches.first?.snapshot()?.values.shape, [1, 1, 6, 8])

            weights.removeValue(forKey: "model.layers.2.mlp.switch_mlp.down_proj.scales")
            try save(arrays: weights, url: file)
            XCTAssertThrowsError(try loadGlm4MoeLite(configData: tinyConfig, directory: directory))
        }
    }

    func testRejectsRawCheckpointBeforeAllocatingWeights() throws {
        var config = try XCTUnwrap(JSONSerialization.jsonObject(with: tinyConfig) as? [String: Any])
        config.removeValue(forKey: "quantization")
        let data = try JSONSerialization.data(withJSONObject: config)
        XCTAssertThrowsError(try loadGlm4MoeLite(configData: data, directory: URL(fileURLWithPath: "."))) {
            XCTAssertTrue(String(describing: $0).contains("affine-quantized MLX checkpoint"))
        }
    }

    private func makeWeights() throws -> [String: MLXArray] {
        MLXRandom.seed(47)
        var weights: [String: MLXArray] = [:]
        func norm(_ key: String, _ width: Int) {
            weights[key + ".weight"] = .ones([width])
        }
        func packed(_ key: String, _ shape: [Int]) throws {
            let q = quantized(MLXRandom.normal(shape) * 0.08, groupSize: 32, bits: 4)
            weights[key + ".weight"] = q.wq
            weights[key + ".scales"] = q.scales
            weights[key + ".biases"] = try XCTUnwrap(q.biases)
        }
        try packed("model.embed_tokens", [64, 64])
        try packed("lm_head", [64, 64])
        norm("model.norm", 64)
        for index in 0 ..< 3 {
            let layer = "model.layers.\(index)"
            let attention = layer + ".self_attn"
            norm(layer + ".input_layernorm", 64)
            norm(layer + ".post_attention_layernorm", 64)
            norm(attention + ".q_a_layernorm", 32)
            norm(attention + ".kv_a_layernorm", 64)
            try packed(attention + ".q_a_proj", [32, 64])
            try packed(attention + ".q_b_proj", [80, 32])
            try packed(attention + ".kv_a_proj_with_mqa", [72, 64])
            try packed(attention + ".embed_q", [2, 64, 32])
            try packed(attention + ".unembed_out", [2, 64, 64])
            try packed(attention + ".o_proj", [64, 128])

            let mlp = layer + (index == 2 ? ".mlp.shared_experts" : ".mlp")
            let width = index == 2 ? 32 : 96
            try packed(mlp + ".gate_proj", [width, 64])
            try packed(mlp + ".up_proj", [width, 64])
            try packed(mlp + ".down_proj", [64, width])
            if index == 2 {
                weights[layer + ".mlp.gate.weight"] = MLXRandom.normal([4, 64]) * 0.08
                weights[layer + ".mlp.gate.e_score_correction_bias"] = MLXRandom.normal([4]) * 0.04
                try packed(layer + ".mlp.switch_mlp.gate_proj", [4, 32, 64])
                try packed(layer + ".mlp.switch_mlp.up_proj", [4, 32, 64])
                try packed(layer + ".mlp.switch_mlp.down_proj", [4, 64, 32])
            }
        }
        return weights
    }
}
