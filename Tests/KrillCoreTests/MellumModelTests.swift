import KrillCache
import KrillRegistry
import KrillRuntime
import KrillTokenizer
import MLX
import XCTest
@testable import KrillCore

final class MellumModelTests: XCTestCase {
    private var tiny: [String: Any] {
        [
            "architectures": ["MellumForCausalLM"], "model_type": "mellum",
            "hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 64,
            "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 1,
            "head_dim": 32, "num_experts": 4, "num_experts_per_tok": 2, "vocab_size": 32,
            "rms_norm_eps": 1e-6, "max_position_embeddings": 128, "norm_topk_prob": true,
            "sliding_window": 3, "tie_word_embeddings": false,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention"],
            "rope_parameters": [
                "full_attention": ["rope_type": "yarn", "rope_theta": 500_000,
                                   "factor": 16, "original_max_position_embeddings": 8192],
                "sliding_attention": ["rope_type": "default", "rope_theta": 500_000],
            ],
        ]
    }

    func testConfigAndFamilyRouting() throws {
        var json = tiny
        json["hidden_size"] = 2304
        json["intermediate_size"] = 7168
        json["moe_intermediate_size"] = 896
        json["num_attention_heads"] = 32
        json["num_key_value_heads"] = 4
        json["head_dim"] = 128
        json["num_experts"] = 64
        json["num_experts_per_tok"] = 8
        json["num_hidden_layers"] = 28
        json["vocab_size"] = 98304
        json["max_position_embeddings"] = 131072
        json["sliding_window"] = 1024
        json["layer_types"] = (0 ..< 28).map { $0 % 4 == 3 ? "full_attention" : "sliding_attention" }
        let config = try JSONDecoder().decode(MellumConfig.self, from: data(json))
        try config.validate()
        XCTAssertEqual(config.hiddenSize, 2304)
        XCTAssertEqual(config.numAttentionHeads * config.headDim, 4096)
        XCTAssertEqual(config.numKeyValueHeads, 4)
        XCTAssertEqual(config.numExperts, 64)
        XCTAssertEqual(config.numExpertsPerToken, 8)
        XCTAssertEqual(config.moeIntermediateSize, 896)
        XCTAssertEqual(config.vocabSize, 98304)
        XCTAssertEqual(config.maxPositionEmbeddings, 131072)
        XCTAssertEqual(config.cacheSpec.filter { $0 == .standard }.count, 7)
        XCTAssertEqual(config.cacheSpec.filter { $0 == .rotating(window: 1024) }.count, 21)
        XCTAssertEqual(config.ropeTheta, 500_000)
        XCTAssertEqual(config.ropeParameters["full_attention"]?.scaling.factor, 16)
        XCTAssertEqual(config.ropeParameters["full_attention"]?.scaling.originalMaxPositionEmbeddings, 8192)
        XCTAssertTrue(config.normTopKProbability)
        XCTAssertFalse(config.tieWordEmbeddings)
        XCTAssertNil(config.quantization)

        XCTAssertEqual(detectedArchitectureID(architectures: ["MellumForCausalLM"], modelType: ""), "mellum")
        XCTAssertEqual(detectedArchitectureID(architectures: [], modelType: "mellum"), "mellum")
        XCTAssertEqual(ModelFamily.detect(from: ["architectures": ["MellumForCausalLM"]]), .mellum)
        XCTAssertEqual(ModelFamily.detect(from: ["model_type": "mellum"]), .mellum)
        XCTAssertEqual(ModelCapabilities.capabilities(for: .mellum), [.textGeneration, .tools])
        let adapter = ModelAdapter(family: .mellum)
        XCTAssertEqual(adapter.chatRouting, .denseEngine)
        XCTAssertEqual(adapter.chatTemplate, .mellum)
        XCTAssertEqual(adapter.tokenizerPrompt, .mellum)
        XCTAssertEqual(adapter.kvCacheQuantization, .fp16Only)
        XCTAssertFalse(adapter.requiresImageInput)
    }

    func testPackedCheckpointAndIncrementalDecodeMatchFullForward() throws {
        try withFixture { directory in
            var json = tiny
            let routerPath = "model.layers.0.mlp.gate"
            let upProjPath = "model.layers.0.mlp.switch_mlp.up_proj"
            let override = ["group_size": 64, "bits": 8]
            json["quantization"] = [
                "group_size": 64, "bits": 4, routerPath: override, upProjPath: override,
            ] as [String: Any]
            var packedWeights = [String: MLXArray]()
            for (key, weight) in weights() {
                let path = String(key.dropLast(".weight".count))
                if path.contains("norm") || path.hasSuffix(".v_proj") {
                    packedWeights[key] = weight
                    continue
                }
                let (packed, scales, biases) = quantized(
                    weight, groupSize: 64, bits: [routerPath, upProjPath].contains(path) ? 8 : 4)
                packedWeights[key] = packed
                packedWeights[path + ".scales"] = scales
                packedWeights[path + ".biases"] = biases
            }

            let file = directory.appendingPathComponent("model.safetensors")
            try save(arrays: packedWeights, url: file)
            let loaded = try loadMellum(configData: data(json), directory: directory)
            let model = try XCTUnwrap(loaded.module as? MellumForCausalLM)
            let layers = model.model.layers
            XCTAssertEqual(ModelFamily(rawValue: loaded.family), .mellum)
            XCTAssertEqual(loaded.cacheSpec, [.rotating(window: 3), .standard, .rotating(window: 3)])
            XCTAssertNil(layers[0].attention.yarn)
            XCTAssertNotNil(layers[1].attention.yarn)
            XCTAssertNil(layers[2].attention.yarn)
            XCTAssertEqual(layers[0].mlp.gate.weight.shape, [4, 16])
            XCTAssertEqual(layers[1].mlp.gate.weight.shape, [4, 8])
            let upProj = try XCTUnwrap(layers[0].mlp.switchMLP.upProj as? MoEQuantizedSwitchedLinear)
            XCTAssertEqual(upProj.weight.shape, [4, 64, 16])
            XCTAssertEqual(layers[1].mlp.switchMLP.upProj.weight.shape, [4, 64, 8])
            XCTAssertEqual(upProj.scales.shape, [4, 64, 1])
            XCTAssertEqual(layers[0].attention.vProj.weight.dtype, .float32)
            XCTAssertEqual(Set(model.parameters().flattened().map(\.0)), Set(packedWeights.keys))

            let tokens = MLXArray((0 ..< 37).map { Int32($0 * 7 % 32) }).reshaped(1, 37)
            let full = loaded.forward(tokens, nil)
            let caches = makeKVCaches(spec: loaded.cacheSpec, numLayers: loaded.numLayers)
            let chunks = [0 ..< 7, 7 ..< 35, 35 ..< 36, 36 ..< 37].map {
                let logits = loaded.forward(tokens[0..., $0], caches)
                eval(logits)
                return logits
            }
            XCTAssertGreaterThan(abs(full).max().item(Float.self), 0.01)
            XCTAssertTrue(allClose(full, concatenated(chunks, axis: 1), rtol: 1e-4, atol: 1e-5).item(Bool.self))
            XCTAssertEqual(caches.map(\.sequenceLength), [37, 37, 37])
            XCTAssertEqual(caches.map { $0.snapshot()?.keys.dim(2) }, [3, 37, 3])

            let prefill = try XCTUnwrap(loaded.prefillForward)
            let last = prefill(tokens, makeKVCaches(spec: loaded.cacheSpec, numLayers: loaded.numLayers))
            XCTAssertTrue(allClose(last, full[0..., 36..., 0...], rtol: 1e-4, atol: 1e-5).item(Bool.self))

            packedWeights.removeValue(forKey: "lm_head.weight")
            try save(arrays: packedWeights, url: file)
            XCTAssertThrowsError(try loadMellum(configData: data(json), directory: directory))
        }
    }

    func testRawExpertKeysStackInExpertOrder() throws {
        try withFixture { directory in
            var raw = [String: MLXArray]()
            let stackedWeights = weights()
            for (key, weight) in stackedWeights {
                if key.contains(".switch_mlp.") {
                    for expert in 0 ..< 4 {
                        raw[key.replacingOccurrences(of: ".switch_mlp.", with: ".experts.\(expert).")] = weight[expert]
                    }
                } else {
                    raw[key] = weight
                }
            }
            try save(arrays: raw, url: directory.appendingPathComponent("model.safetensors"))
            let loaded = try loadMellum(configData: data(tiny), directory: directory)
            let parameters = Dictionary(uniqueKeysWithValues: loaded.module.parameters().flattened())
            XCTAssertEqual(Set(parameters.keys), Set(stackedWeights.keys))
            let key = "model.layers.0.mlp.switch_mlp.gate_proj.weight"
            XCTAssertTrue(arrayEqual(try XCTUnwrap(parameters[key]), try XCTUnwrap(stackedWeights[key])).item(Bool.self))
            let logits = loaded.forward(MLXArray([Int32(1), 2]).reshaped(1, 2), nil)
            XCTAssertEqual(logits.shape, [1, 2, 32])
            XCTAssertGreaterThan(abs(logits).max().item(Float.self), 0.01)
        }
    }

    func testRealCheckpointParity() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["MELLUM_CHECKPOINT"], let reference = env["MELLUM_REFERENCE"] else {
            throw XCTSkip("Set MELLUM_CHECKPOINT and MELLUM_REFERENCE to run mlx-lm parity.")
        }
        let directory = URL(fileURLWithPath: path)
        let model = try loadModel(from: directory)
        let tokenizer = try await KrillTokenizer(from: directory)
        let prompt = KrillTokenizer.mellumPrompt(
            messages: [["role": "user", "content": "What is 2 + 2?"]], enableThinking: false)
        let tokens = tokenizer.encodeWithoutSpecialTokens(prompt)
        let arrays = try loadArrays(url: URL(fileURLWithPath: reference))
        XCTAssertEqual(tokens, try XCTUnwrap(arrays["tokens"]).asArray(Int.self))
        XCTAssertEqual(tokenizer.eosTokenId, 28)

        let caches = makeKVCaches(spec: model.cacheSpec, numLayers: model.numLayers)
        let prefill = try XCTUnwrap(model.prefillForward)
        let input = MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count)
        let first = prefill(input, caches).flattened().asType(.float32)
        eval(first)
        let expectedFirst = try XCTUnwrap(arrays["prefill"])
        let next = argMax(expectedFirst).item(Int32.self)
        let decoded = model.forward(MLXArray([next]).reshaped(1, 1), caches).flattened().asType(.float32)
        for (stage, actual) in [("prefill", first), ("decode", decoded)] {
            let expected = try XCTUnwrap(arrays[stage])
            let floor = try XCTUnwrap(
                arrays[stage + "_floor"], "Regenerate the reference with tools/verify_mellum_parity.py.")
                .asArray(Float.self)
            guard floor.count == 2 else {
                XCTFail("Expected max abs diff and cosine for the mlx-lm \(stage) floor.")
                continue
            }
            let maxAbs = abs(actual - expected).max().item(Float.self)
            let similarity = (actual * expected).sum() / sqrt((actual * actual).sum() * (expected * expected).sum())
            let cosine = similarity.item(Float.self)
            let metrics = "\(stage) max abs diff \(maxAbs) (mlx-lm \(floor[0])), cosine \(cosine) (mlx-lm \(floor[1]))"
            print(metrics)
            XCTAssertLessThanOrEqual(maxAbs, floor[0], metrics)
            XCTAssertGreaterThanOrEqual(cosine, floor[1], metrics)
            XCTAssertEqual(argMax(actual).item(Int.self), argMax(expected).item(Int.self), stage)
        }
    }

    private func data(_ json: [String: Any]) throws -> Data {
        try JSONSerialization.data(withJSONObject: json)
    }

    private func weights() -> [String: MLXArray] {
        var weights = [String: MLXArray]()
        var seed: UInt64 = 1
        func random(_ key: String, _ shape: [Int]) {
            weights[key + ".weight"] = MLXRandom.normal(shape, scale: 0.08, key: MLXRandom.key(seed))
            seed += 1
        }
        func norm(_ key: String, _ width: Int) {
            weights[key + ".weight"] = .ones([width])
        }
        random("model.embed_tokens", [32, 64])
        random("lm_head", [32, 64])
        norm("model.norm", 64)
        for index in 0 ..< 3 {
            let layer = "model.layers.\(index)"
            norm(layer + ".input_layernorm", 64)
            norm(layer + ".post_attention_layernorm", 64)
            let attention = layer + ".self_attn"
            for (name, shape) in [("q", [128, 64]), ("k", [32, 64]), ("v", [32, 64]), ("o", [64, 128])] {
                random(attention + ".\(name)_proj", shape)
            }
            norm(attention + ".q_norm", 32)
            norm(attention + ".k_norm", 32)
            random(layer + ".mlp.gate", [4, 64])
            for projection in ["gate_proj", "up_proj", "down_proj"] {
                random(layer + ".mlp.switch_mlp." + projection, [4, 64, 64])
            }
        }
        return weights
    }

    private func withFixture(_ body: (URL) throws -> Void) throws {
        try XCTSkipUnless(MLXMetalRuntime.canInitializeMLXForTests, "MLX Metal is unavailable to this test process.")
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Device.withDefaultDevice(.cpu) { try body(directory) }
    }
}
