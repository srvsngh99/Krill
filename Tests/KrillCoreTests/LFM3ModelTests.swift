import KrillCache
import KrillRegistry
import KrillRuntime
import MLX
import XCTest
@testable import KrillCore

final class LFM3ModelTests: XCTestCase {
    private let tinyConfig = """
    {
        "model_type": "lfm3",
        "architectures": ["Lfm3ForCausalLM"],
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "num_hidden_layers": 3,
        "head_dim": 32,
        "vocab_size": 32,
        "layer_types": ["conv", "full_attention", "sliding_attention"],
        "sliding_window": 3
    }
    """

    func testOfficialConfigFieldsAndFamilyRouting() throws {
        let configJSON = """
        {
            "hidden_size": 2048, "intermediate_size": 7680,
            "num_attention_heads": 16, "num_key_value_heads": 4,
            "num_hidden_layers": 24, "head_dim": 128, "vocab_size": 128000,
            "max_position_embeddings": 262144, "norm_eps": 0.00001,
            "layer_types": [
                "conv", "conv", "full_attention", "conv", "sliding_attention", "conv",
                "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv",
                "sliding_attention", "conv", "full_attention", "conv", "sliding_attention", "conv",
                "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv"
            ],
            "conv_L_cache": 7, "conv_bias": false, "use_sandwich_norm": true,
            "tie_word_embeddings": true, "sliding_window": 256,
            "rope_parameters": {
                "full_attention": {"rope_type": "default", "rope_theta": 1000000, "partial_rotary_factor": 0.5},
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000}
            },
            "quantization": {"bits": 4, "group_size": 64, "mode": "affine"}
        }
        """
        let config = try JSONDecoder().decode(LFM3Config.self, from: Data(configJSON.utf8))
        XCTAssertEqual(config.numAttentionHeads, 16)
        XCTAssertEqual(config.numKeyValueHeads, 4)
        XCTAssertEqual(config.headDim, 128)
        XCTAssertEqual(config.maxPositionEmbeddings, 262144)
        XCTAssertEqual(config.rmsNormEps, 1e-5)
        XCTAssertEqual(config.convKernelSize, 7)
        XCTAssertFalse(config.convBias)
        XCTAssertTrue(config.tieWordEmbeddings)
        XCTAssertTrue(config.useSandwichNorm)
        XCTAssertEqual(config.ropeTheta, 1_000_000)
        XCTAssertEqual(config.ropeParameters[.fullAttention]?.partialRotaryFactor, 0.5)
        XCTAssertEqual(config.ropeParameters[.slidingAttention]?.ropeTheta, 10_000)
        XCTAssertEqual(config.quantization?.bits, 4)
        XCTAssertEqual(config.quantization?.groupSize, 64)
        XCTAssertEqual(config.quantization?.mode, "affine")
        XCTAssertEqual(config.cacheSpec.filter { $0 == .ssm }.count, 13)
        XCTAssertEqual(config.cacheSpec.filter { $0 == .standard }.count, 6)
        XCTAssertEqual(config.cacheSpec.filter { $0 == .rotating(window: 256) }.count, 5)

        XCTAssertEqual(detectedArchitectureID(architectures: ["Lfm3ForCausalLM"], modelType: ""), "lfm3")
        XCTAssertEqual(detectedArchitectureID(architectures: [], modelType: "lfm3"), "lfm3")
        XCTAssertEqual(ModelFamily.detect(from: ["architectures": ["Lfm3ForCausalLM"]]), .lfm3)
        XCTAssertEqual(ModelFamily.detect(from: ["model_type": "lfm3"]), .lfm3)
        XCTAssertEqual(ModelAdapter(family: .lfm3).tokenizerPrompt, .lfm3)
        XCTAssertEqual(AliasMap.resolve("lfm3-1.7b")?.repo, "LiquidAI/LFM3-1.7B-MLX-4bit")
        XCTAssertEqual(ModelCapabilities.capabilities(for: .lfm3), [.textGeneration, .tools])
    }

    func testLayerDispatchAcrossChunkedPrefillAndDecode() throws {
        try withMLXCPU {
            let config = try JSONDecoder().decode(LFM3Config.self, from: Data(tinyConfig.utf8))
            let model = LFM3ForCausalLM(config)
            XCTAssertNotNil(model.model.layers[0].conv)
            XCTAssertNil(model.model.layers[0].attention)
            XCTAssertNil(model.model.layers[1].conv)
            XCTAssertNotNil(model.model.layers[1].attention)
            XCTAssertNotNil(model.model.layers[2].attention)
            let caches = makeKVCaches(spec: config.cacheSpec, numLayers: config.numHiddenLayers)
            let tokens = MLXArray([Int32(1), 4, 7, 2, 10, 11, 13, 6]).reshaped(1, 8)
            let full = model(tokens)
            let parts = [0 ..< 2, 2 ..< 5, 5 ..< 7, 7 ..< 8].map {
                let logits = model(tokens[0..., $0], caches: caches)
                eval(logits)
                return logits
            }
            XCTAssertTrue(allClose(full, concatenated(parts, axis: 1), rtol: 1e-4, atol: 1e-5).item(Bool.self))
            XCTAssertEqual(caches.map(\.sequenceLength), [8, 8, 8])
            XCTAssertEqual((caches[0] as? GatedDeltaCache)?.convState?.shape, [1, 6, 64])
            XCTAssertEqual(caches[1].snapshot()?.keys.dim(2), 8)
            XCTAssertEqual(caches[2].snapshot()?.keys.dim(2), 3)
        }
    }

    func testQuantizedCheckpointMatchesOfficialKeyLayout() throws {
        try withMLXCPU {
            var config = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(tinyConfig.utf8)) as? [String: Any])
            config["quantization"] = ["bits": 4, "group_size": 64, "mode": "affine"]
            let configData = try JSONSerialization.data(withJSONObject: config)
            let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }

            var weights: [String: MLXArray] = [:]
            func norm(_ key: String, _ width: Int) {
                weights["language_model.model.\(key).weight"] = .ones([width], dtype: .bfloat16)
            }
            func packed(_ key: String, _ output: Int, _ input: Int = 64) {
                let prefix = "language_model.model.\(key)"
                weights[prefix + ".weight"] = .zeros([output, input / 8], dtype: .uint32)
                weights[prefix + ".scales"] = .ones([output, input / 64], dtype: .bfloat16)
                weights[prefix + ".biases"] = .zeros([output, input / 64], dtype: .bfloat16)
            }
            packed("embed_tokens", 32)
            norm("embedding_norm", 64)
            for index in 0 ..< 3 {
                let layer = "layers.\(index)"
                for key in ["operator_norm", "ffn_norm", "post_operator_norm", "post_ffn_norm"] {
                    norm(layer + "." + key, 64)
                }
                packed(layer + ".feed_forward.w1", 128)
                packed(layer + ".feed_forward.w2", 64, 128)
                packed(layer + ".feed_forward.w3", 128)
                if index == 0 {
                    weights["language_model.model.\(layer).conv.conv.weight"] = .zeros([64, 7, 1], dtype: .bfloat16)
                    packed(layer + ".conv.in_proj", 192)
                    packed(layer + ".conv.out_proj", 64)
                } else {
                    let attn = layer + ".self_attn"
                    for (name, width) in [("q", 64), ("k", 32), ("v", 32), ("o", 64), ("gate", 2)] {
                        packed(attn + ".\(name)_proj", width)
                    }
                    norm(attn + ".q_norm", 32)
                    norm(attn + ".k_norm", 32)
                }
            }

            let file = directory.appendingPathComponent("model.safetensors")
            try save(arrays: weights, url: file)
            let loaded = try loadLFM3(configData: configData, directory: directory)
            let model = try XCTUnwrap(loaded.module as? LFM3ForCausalLM)
            XCTAssertEqual(ModelFamily(rawValue: loaded.family), .lfm3)
            XCTAssertEqual(loaded.cacheSpec, [.ssm, .standard, .rotating(window: 3)])
            XCTAssertNil(model.lmHead)
            let expectedKeys = Set(weights.keys.map { String($0.dropFirst("language_model.".count)) })
            XCTAssertEqual(Set(model.parameters().flattened().map(\.0)), expectedKeys)
            XCTAssertEqual(model.model.layers[0].conv?.conv.weight.dtype, .bfloat16)

            let prefill = try XCTUnwrap(loaded.prefillForward)
            let tokens = MLXArray([Int32(1), 2]).reshaped(1, 2)
            let logits = prefill(tokens, makeKVCaches(spec: loaded.cacheSpec, numLayers: loaded.numLayers))
            XCTAssertEqual(logits.shape, [1, 1, 32])
            XCTAssertEqual(logits.asArray(Float.self), Array(repeating: 0, count: 32))

            weights.removeValue(forKey: "language_model.model.layers.0.conv.conv.weight")
            try save(arrays: weights, url: file)
            XCTAssertThrowsError(try loadLFM3(configData: configData, directory: directory))
        }
    }

    func testConvCacheStepMatchesFullRecompute() throws {
        try withMLXCPU {
            let config = try JSONDecoder().decode(LFM3Config.self, from: Data(tinyConfig.utf8))
            let conv = LFM3ShortConv(config)
            let input = MLXArray((0 ..< 9 * 64).map { Float($0 % 37) / 37 }).reshaped(1, 9, 64)
            let cache = GatedDeltaCache()
            eval(conv(input[0..., 0 ..< 8], cache: cache))
            let step = conv(input[0..., 8 ..< 9], cache: cache)
            let full = conv(input, cache: nil)
            XCTAssertTrue(allClose(step, full[0..., 8 ..< 9], rtol: 1e-4, atol: 1e-6).item(Bool.self))
            XCTAssertEqual(cache.sequenceLength, 9)
            XCTAssertEqual(cache.convState?.shape, [1, 6, 64])
        }
    }

    func testPartialRotaryUsesFullHeadSpacingAndLeavesTailPairsAlone() throws {
        try withMLXCPU {
            let config = try JSONDecoder().decode(LFM3Config.self, from: Data(tinyConfig.utf8))
            let params = try XCTUnwrap(config.ropeParameters[.fullAttention])
            let rotary = LFM3Rotary(headDim: 8, parameters: params, offset: 2, length: 1, dtype: .float32)
            let input = MLXArray([Float(1), 2, 3, 4, 5, 6, 7, 8]).reshaped(1, 1, 1, 8)
            let result = rotary(input).asArray(Float.self)
            let angle = 2 * powf(params.ropeTheta, -2.0 / 8)
            XCTAssertEqual(result[1], 2 * cosf(angle) - 6 * sinf(angle), accuracy: 1e-6)
            XCTAssertEqual(result[5], 6 * cosf(angle) + 2 * sinf(angle), accuracy: 1e-6)
            XCTAssertEqual([result[2], result[3], result[6], result[7]], [3, 4, 7, 8])
        }
    }

    private func withMLXCPU(_ body: () throws -> Void) throws {
        try XCTSkipUnless(MLXMetalRuntime.canInitializeMLXForTests, "MLX Metal is unavailable to this test process.")
        try Device.withDefaultDevice(.cpu, body)
    }
}
