import Foundation
import MLX
import MLXNN
import MLXFast
import KrillCache

// Native Swift+MLX runtime for the Qwen3.5 (`qwen3_5_text`) decoder — the text
// backbone of Ornith-1.0-9B. This is a Qwen3-Next-class HYBRID: most layers are
// GatedDeltaNet linear attention (SSM / delta-rule), a minority are full softmax
// attention (every `fullAttentionInterval`-th). Spec + weight contract in
// `.claude/skills/native-port/families/qwen3_5.md`.
//
// Vision tower is intentionally NOT implemented here (text-only port); image
// inference stays on mlx_vlm. Parity oracle: `mlx_lm.models.qwen3_5`.
//
// Status: core GatedDeltaNet (this file) lands first, parity-gated in isolation
// before the full decoder is wired up.

// MARK: - Config

public struct Qwen35Config: Codable, Sendable {
    public var hiddenSize: Int
    public var intermediateSize: Int
    public var numHiddenLayers: Int
    public var numAttentionHeads: Int
    public var numKeyValueHeads: Int
    public var headDim: Int
    public var rmsNormEps: Float
    public var vocabSize: Int
    public var tieWordEmbeddings: Bool
    var attentionBias: Bool
    var usesMoEDeltaMath = false
    public var fullAttentionInterval: Int

    // Linear-attention (GatedDeltaNet) dims
    public var linearNumValueHeads: Int
    public var linearNumKeyHeads: Int
    public var linearKeyHeadDim: Int
    public var linearValueHeadDim: Int
    public var linearConvKernelDim: Int

    // RoPE (partial; mRoPE collapses to standard RoPE for text-only)
    public var ropeTheta: Float
    public var partialRotaryFactor: Float
    /// Interleaved mRoPE t/h/w split, summing to `rotaryDim / 2`.
    public var mropeSection: [Int]

    /// transformers 5.x moved the rope knobs into a nested `rope_parameters`
    /// object (Qwen3.8 ships them ONLY there; Ornith ships `partial_rotary_factor`
    /// in both places). Decoded as a fallback source so either layout works — and
    /// so a checkpoint with a non-default `rope_theta` is not silently read as the
    /// 10M default.
    private struct RopeParameters: Decodable {
        let ropeTheta: Float?
        let partialRotaryFactor: Float?
        let mropeSection: [Int]?

        enum CodingKeys: String, CodingKey {
            case ropeTheta = "rope_theta"
            case partialRotaryFactor = "partial_rotary_factor"
            case mropeSection = "mrope_section"
        }
    }

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case vocabSize = "vocab_size"
        case tieWordEmbeddings = "tie_word_embeddings"
        case attentionBias = "attention_bias"
        case fullAttentionInterval = "full_attention_interval"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case ropeTheta = "rope_theta"
        case partialRotaryFactor = "partial_rotary_factor"
    }

    /// Separate from `CodingKeys` so the synthesized `Encodable` conformance stays
    /// valid (a key with no stored property breaks it) — `rope_parameters` is a
    /// decode-only fallback source, never re-emitted.
    private enum RopeKeys: String, CodingKey {
        case ropeParameters = "rope_parameters"
    }

    public init(from decoder: Decoder) throws {
        try self.init(from: decoder, moe: false)
    }

    init(from decoder: Decoder, moe: Bool) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        usesMoEDeltaMath = moe
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        intermediateSize = if moe {
            try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 14336
        } else {
            try c.decode(Int.self, forKey: .intermediateSize)
        }
        numHiddenLayers = try c.decode(Int.self, forKey: .numHiddenLayers)
        numAttentionHeads = try c.decode(Int.self, forKey: .numAttentionHeads)
        guard numAttentionHeads > 0 else {
            throw DecodingError.dataCorruptedError(
                forKey: .numAttentionHeads, in: c, debugDescription: "Expected positive attention head count")
        }
        numKeyValueHeads = try c.decode(Int.self, forKey: .numKeyValueHeads)
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim)
            ?? (try c.decode(Int.self, forKey: .hiddenSize) / c.decode(Int.self, forKey: .numAttentionHeads))
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        vocabSize = try c.decode(Int.self, forKey: .vocabSize)
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        attentionBias = moe ? try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false : false
        fullAttentionInterval = try c.decodeIfPresent(Int.self, forKey: .fullAttentionInterval) ?? 4
        linearNumValueHeads = try c.decode(Int.self, forKey: .linearNumValueHeads)
        linearNumKeyHeads = try c.decode(Int.self, forKey: .linearNumKeyHeads)
        linearKeyHeadDim = try c.decode(Int.self, forKey: .linearKeyHeadDim)
        linearValueHeadDim = try c.decode(Int.self, forKey: .linearValueHeadDim)
        linearConvKernelDim = try c.decodeIfPresent(Int.self, forKey: .linearConvKernelDim) ?? 4
        let rp = try decoder.container(keyedBy: RopeKeys.self)
            .decodeIfPresent(RopeParameters.self, forKey: .ropeParameters)
        let theta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta)
        let partial = try c.decodeIfPresent(Float.self, forKey: .partialRotaryFactor)
        ropeTheta = moe ? rp?.ropeTheta ?? theta ?? 100_000 : theta ?? rp?.ropeTheta ?? 10_000_000
        partialRotaryFactor = (moe ? rp?.partialRotaryFactor ?? partial : partial ?? rp?.partialRotaryFactor) ?? 0.25
        mropeSection = rp?.mropeSection ?? [11, 11, 10]
    }

    /// True for GatedDeltaNet (linear-attention) layers under the hybrid schedule.
    public func isLinearLayer(_ idx: Int) -> Bool {
        (idx + 1) % fullAttentionInterval != 0
    }
}

// MARK: - Helpers

/// Apply interleaved sectioned mRoPE to the first `rotaryDim` dims of a
/// `[B, H, L, D]` tensor; dims `>= rotaryDim` pass through (partial rotary).
/// `cos`/`sin` are `[1, 1, L, rotaryDim/2]` tables already gathered per
/// selected t/h/w axis (see `Qwen35VLMRoPE.buildCosSin`). The pairing is
/// half-split (`rotate_half`), matching mlx_vlm's interleaved style. For
/// text-only positions (t == h == w) this equals the standard partial RoPE.
@inline(__always)
func applyPartialMRoPE(_ x: MLXArray, cos: MLXArray, sin: MLXArray, rotaryDim: Int) -> MLXArray {
    let dtype = x.dtype
    let d = x.dim(-1)
    let half = rotaryDim / 2
    let xf = x.asType(.float32)
    let xRot = xf[.ellipsis, 0 ..< rotaryDim]
    let x1 = xRot[.ellipsis, 0 ..< half]
    let x2 = xRot[.ellipsis, half ..< rotaryDim]
    let y1 = x1 * cos - x2 * sin
    let y2 = x1 * sin + x2 * cos
    let rotated = MLX.concatenated([y1, y2], axis: -1)
    if rotaryDim == d { return rotated.asType(dtype) }
    let xPass = xf[.ellipsis, rotaryDim ..< d]
    return MLX.concatenated([rotated, xPass], axis: -1).asType(dtype)
}

/// RMS-normalise over the last axis with NO learned weight (mlx `rms_norm(x, None, eps)`).
@inline(__always)
func rmsNormNoWeight(_ x: MLXArray, eps: Float) -> MLXArray {
    let xf = x.asType(.float32)
    let norm = rsqrt(xf.square().mean(axis: -1, keepDims: true) + eps)
    return (xf * norm).asType(x.dtype)
}

/// Qwen3-Next gated RMSNorm: rms_norm(h, weight) then, if gated, `silu(z)·x` in fp32.
final class Qwen35RMSNormGated: Module {
    @ModuleInfo(key: "weight") var weight: MLXArray
    let eps: Float

    init(_ dim: Int, eps: Float) {
        self.eps = eps
        _weight = ModuleInfo(wrappedValue: MLXArray.ones([dim]), key: "weight")
    }

    func callAsFunction(_ hidden: MLXArray, gate: MLXArray) -> MLXArray {
        let x = MLXFast.rmsNorm(hidden, weight: weight, eps: eps)
        let g = silu(gate.asType(.float32))
        return (g * x.asType(.float32)).asType(hidden.dtype)
    }
}

/// Depthwise causal Conv1d, weight `[C, kW, 1]` (MLX layout) — same as AudioEncoder's.
final class Qwen35DepthwiseConv1d: Module {
    @ModuleInfo(key: "weight") var weight: MLXArray
    let groups: Int
    init(channels: Int, kernel: Int) {
        groups = channels
        _weight = ModuleInfo(wrappedValue: MLXArray.zeros([channels, kernel, 1]), key: "weight")
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        conv1d(x, weight, stride: 1, padding: 0, dilation: 1, groups: groups)
    }
}

/// Sequential delta-rule scan (ops reference port of `gated_delta_ops`).
/// Inputs (already split into heads, q/k at `numKHeads`, repeated to `numVHeads`
/// internally): q,k `[B,S,Hk,Dk]`, v `[B,S,Hv,Dv]`, g,beta `[B,S,Hv]`.
/// Returns y `[B,S,Hv,Dv]` and final state `[B,Hv,Dv,Dk]` (float32).
func gatedDeltaScan(
    q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray,
    state initialState: MLXArray? = nil
) -> (MLXArray, MLXArray) {
    let B = q.dim(0), S = q.dim(1), Hk = q.dim(2), Dk = q.dim(3)
    let Hv = v.dim(2), Dv = v.dim(3)

    var qh = q, kh = k
    let rep = Hv / Hk
    if rep > 1 {
        // repeat along the head axis (Hk -> Hv), matching mx.repeat(..., -2)
        qh = repeated(q, count: rep, axis: 2)
        kh = repeated(k, count: rep, axis: 2)
    }

    var state = initialState ?? MLXArray.zeros([B, Hv, Dv, Dk], dtype: .float32)
    var ys: [MLXArray] = []
    ys.reserveCapacity(S)

    for t in 0 ..< S {
        let qt = qh[0..., t].asType(.float32)        // [B,Hv,Dk]
        let kt = kh[0..., t].asType(.float32)        // [B,Hv,Dk]
        let vt = v[0..., t].asType(.float32)         // [B,Hv,Dv]
        let gt = g[0..., t].asType(.float32)         // [B,Hv]
        let bt = beta[0..., t].asType(.float32)      // [B,Hv]

        // decay: state *= g[...,None,None]
        let decay = gt.expandedDimensions(axis: -1).expandedDimensions(axis: -1)  // [B,Hv,1,1]
        state = state * decay

        let ktE = kt.expandedDimensions(axis: 2)     // [B,Hv,1,Dk]
        let kvMem = (state * ktE).sum(axis: -1)      // [B,Hv,Dv]
        let delta = (vt - kvMem) * bt.expandedDimensions(axis: -1)  // [B,Hv,Dv]
        state = state + ktE * delta.expandedDimensions(axis: -1)    // [B,Hv,Dv,Dk]

        let qtE = qt.expandedDimensions(axis: 2)     // [B,Hv,1,Dk]
        let yt = (state * qtE).sum(axis: -1)         // [B,Hv,Dv]
        ys.append(yt)
    }

    let y = stacked(ys, axis: 1).asType(q.dtype)     // [B,S,Hv,Dv]
    return (y, state)
}

// MARK: - GatedDeltaNet (linear-attention layer)

final class Qwen35GatedDeltaNet: Module {
    let hiddenSize: Int
    let numVHeads: Int
    let numKHeads: Int
    let headKDim: Int
    let headVDim: Int
    let keyDim: Int
    let valueDim: Int
    let convKernel: Int
    let convDim: Int
    let eps: Float
    let usesMoEDeltaMath: Bool

    // `inProjQkv`/`inProjZ`/`outProj` are `UnaryLayer` (not `Linear`) so a
    // Prism-Hadamard checkpoint (`loadPrismHadamardQwen35`) can substitute a
    // `PrismPackedLinear` at these paths post-construction via
    // `Module.update(modules:)` - see PrismHadamardQwen35.swift. Ordinary
    // checkpoints are unaffected: `Linear` conforms to `UnaryLayer` and every
    // existing call site here is already just `xProj(x)`. `inProjA`/
    // `inProjB` stay plain `Linear` - the Prism manifest never folds them.
    @ModuleInfo(key: "in_proj_qkv") var inProjQkv: UnaryLayer
    @ModuleInfo(key: "in_proj_z") var inProjZ: UnaryLayer
    @ModuleInfo(key: "in_proj_b") var inProjB: Linear
    @ModuleInfo(key: "in_proj_a") var inProjA: Linear
    @ModuleInfo(key: "conv1d") var conv1dLayer: Qwen35DepthwiseConv1d
    @ModuleInfo(key: "norm") var norm: Qwen35RMSNormGated
    @ModuleInfo(key: "out_proj") var outProj: UnaryLayer

    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray

    init(_ c: Qwen35Config) {
        hiddenSize = c.hiddenSize
        numVHeads = c.linearNumValueHeads
        numKHeads = c.linearNumKeyHeads
        headKDim = c.linearKeyHeadDim
        headVDim = c.linearValueHeadDim
        keyDim = headKDim * numKHeads
        valueDim = headVDim * numVHeads
        convKernel = c.linearConvKernelDim
        convDim = keyDim * 2 + valueDim
        eps = c.rmsNormEps
        usesMoEDeltaMath = c.usesMoEDeltaMath

        _inProjQkv = ModuleInfo(wrappedValue: Linear(hiddenSize, keyDim * 2 + valueDim, bias: false) as UnaryLayer, key: "in_proj_qkv")
        _inProjZ = ModuleInfo(wrappedValue: Linear(hiddenSize, valueDim, bias: false) as UnaryLayer, key: "in_proj_z")
        _inProjB = ModuleInfo(wrappedValue: Linear(hiddenSize, numVHeads, bias: false), key: "in_proj_b")
        _inProjA = ModuleInfo(wrappedValue: Linear(hiddenSize, numVHeads, bias: false), key: "in_proj_a")
        _conv1dLayer = ModuleInfo(wrappedValue: Qwen35DepthwiseConv1d(channels: convDim, kernel: convKernel), key: "conv1d")
        _norm = ModuleInfo(wrappedValue: Qwen35RMSNormGated(headVDim, eps: eps), key: "norm")
        _outProj = ModuleInfo(wrappedValue: Linear(valueDim, hiddenSize, bias: false) as UnaryLayer, key: "out_proj")
        _aLog = ParameterInfo(wrappedValue: MLXArray.zeros([numVHeads]), key: "A_log")
        _dtBias = ParameterInfo(wrappedValue: MLXArray.ones([numVHeads]), key: "dt_bias")
    }

    /// Forward. `x`: `[B,S,hiddenSize]`. With `cache`, carries conv + SSM state
    /// across calls for incremental decode; without it, a fresh prefill.
    func callAsFunction(_ x: MLXArray, cache: GatedDeltaCache? = nil) -> MLXArray {
        let B = x.dim(0), S = x.dim(1)

        let qkv = inProjQkv(x)                                   // [B,S,convDim]
        let z = inProjZ(x).reshaped(B, S, numVHeads, headVDim)
        let a = inProjA(x)                                       // [B,S,numVHeads]
        let b = inProjB(x)                                       // [B,S,numVHeads]

        // causal depthwise conv: prepend the (k-1)-col conv state, conv, silu.
        let convState = cache?.convState ?? MLXArray.zeros([B, convKernel - 1, convDim], dtype: x.dtype)
        let convInput = concatenated([convState, qkv], axis: 1)  // [B,S+k-1,convDim]
        if let cache {
            let nKeep = convKernel - 1
            let total = convInput.dim(1)
            cache.convState = convInput[0..., (total - nKeep) ..< total].asType(x.dtype)
        }
        let convOut = silu(conv1dLayer(convInput))               // [B,S,convDim]

        let parts = split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        var qh = parts[0].reshaped(B, S, numKHeads, headKDim)
        var kh = parts[1].reshaped(B, S, numKHeads, headKDim)
        let vh = parts[2].reshaped(B, S, numVHeads, headVDim)

        let invScale = Float(headKDim).squareRoot()  // == headKDim^0.5 ; inv = 1/that
        let inv = 1.0 / invScale
        let normEps: Float = usesMoEDeltaMath ? 1e-6 / Float(headKDim) : 1e-6
        qh = (inv * inv) * rmsNormNoWeight(qh, eps: normEps)
        kh = inv * rmsNormNoWeight(kh, eps: normEps)

        // g = exp(-exp(A_log_f32) * softplus(a + dt_bias)) ; beta = sigmoid(b)
        let gateInput = usesMoEDeltaMath ? a + dtBias : a.asType(.float32) + dtBias.asType(.float32)
        let g = exp(-exp(aLog.asType(.float32)) * softplus(gateInput))
        let beta = sigmoid(b)

        let (y, newState) = gatedDeltaScan(q: qh, k: kh, v: vh, g: g, beta: beta, state: cache?.ssmState)
        if let cache {
            cache.ssmState = newState
            cache.advance(S)
        }
        let out = norm(y, gate: z)                               // [B,S,numVHeads,headVDim]
        return outProj(out.reshaped(B, S, numVHeads * headVDim))
    }
}

// The per-layer GatedDeltaNet cache (`GatedDeltaCache`: conv-state + SSM
// recurrent state) lives in KrillCache so the engine's `makeKVCaches(spec:)`
// can build it for `.ssm` layers.

// MARK: - Full softmax attention (Qwen3-Next gated attention)

final class Qwen35Attention: Module {
    let numHeads: Int
    let numKVHeads: Int
    let headDim: Int
    let scale: Float

    // `UnaryLayer`, not `Linear` - see the injectable-seam comment on
    // `Qwen35GatedDeltaNet`'s `inProjQkv` above; same reason here.
    @ModuleInfo(key: "q_proj") var qProj: UnaryLayer
    @ModuleInfo(key: "k_proj") var kProj: UnaryLayer
    @ModuleInfo(key: "v_proj") var vProj: UnaryLayer
    @ModuleInfo(key: "o_proj") var oProj: UnaryLayer
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm
    let rope: RoPE
    /// Number of leading dims rotated (partial rotary). Shared by the standard
    /// `rope` path and the mRoPE path (`applyPartialMRoPE`).
    let rotaryDim: Int

    init(_ c: Qwen35Config) {
        numHeads = c.numAttentionHeads
        numKVHeads = c.numKeyValueHeads
        headDim = c.headDim
        scale = 1.0 / Float(c.headDim).squareRoot()
        _qProj = ModuleInfo(wrappedValue: Linear(c.hiddenSize, numHeads * headDim * 2, bias: c.attentionBias) as UnaryLayer, key: "q_proj")
        _kProj = ModuleInfo(wrappedValue: Linear(c.hiddenSize, numKVHeads * headDim, bias: c.attentionBias) as UnaryLayer, key: "k_proj")
        _vProj = ModuleInfo(wrappedValue: Linear(c.hiddenSize, numKVHeads * headDim, bias: c.attentionBias) as UnaryLayer, key: "v_proj")
        _oProj = ModuleInfo(wrappedValue: Linear(numHeads * headDim, c.hiddenSize, bias: c.attentionBias) as UnaryLayer, key: "o_proj")
        _qNorm = ModuleInfo(wrappedValue: RMSNorm(dimensions: headDim, eps: c.rmsNormEps), key: "q_norm")
        _kNorm = ModuleInfo(wrappedValue: RMSNorm(dimensions: headDim, eps: c.rmsNormEps), key: "k_norm")
        // Partial rotary: rotate the first floor(headDim * partialRotaryFactor) dims.
        // mRoPE collapses to standard RoPE for text-only positions.
        self.rotaryDim = Int(Float(headDim) * c.partialRotaryFactor)
        self.rope = RoPE(dimensions: rotaryDim, traditional: false, base: c.ropeTheta)
    }

    /// `mropeCosSin`: optional precomputed 3D interleaved-mRoPE `(cos, sin)`
    /// tables of shape `[1, 1, L, rotaryDim/2]` (built by `Qwen35VLMRoPE` for
    /// the VL path). When nil, the standard cache-offset `rope` is used — the
    /// text-only decode path is byte-identical to before.
    func callAsFunction(
        _ x: MLXArray, cache: KVCache? = nil,
        mropeCosSin: (cos: MLXArray, sin: MLXArray)? = nil
    ) -> MLXArray {
        let B = x.dim(0), L = x.dim(1)

        let qp = qProj(x).reshaped(B, L, numHeads, headDim * 2)
        let qParts = split(qp, indices: [headDim], axis: -1)
        var queries = qNorm(qParts[0])                                  // [B,L,numHeads,headDim]
        let gate = qParts[1].reshaped(B, L, numHeads * headDim)
        var keys = kNorm(kProj(x).reshaped(B, L, numKVHeads, headDim))
        var values = vProj(x).reshaped(B, L, numKVHeads, headDim)

        queries = queries.transposed(0, 2, 1, 3)
        keys = keys.transposed(0, 2, 1, 3)
        values = values.transposed(0, 2, 1, 3)

        let offset = cache?.sequenceLength ?? 0
        if let (cos, sin) = mropeCosSin {
            queries = applyPartialMRoPE(queries, cos: cos, sin: sin, rotaryDim: rotaryDim)
            keys = applyPartialMRoPE(keys, cos: cos, sin: sin, rotaryDim: rotaryDim)
        } else {
            queries = rope(queries, offset: offset)
            keys = rope(keys, offset: offset)
        }
        if let cache {
            (keys, values) = cache.update(keys: keys, values: values)
        }

        // Build the causal mask HERE (not at the model level) so it spans the
        // cached prefix: a multi-token query block forwarded against a non-empty
        // cache (chunked prefill of a long prompt, or a partial-prefix reuse)
        // needs a `[L, offset+L]` mask, not `[L, L]`. A single-token decode step
        // (L == 1) needs no mask. At offset 0 this is the plain causal mask, so
        // cacheless prefill is unchanged (parity-preserving).
        let mask: MLXArray? = L > 1
            ? qwen35CausalMask(L, offset: offset, queries.dtype) : nil

        let out = MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: scale, mask: mask)
        let o = out.transposed(0, 2, 1, 3).reshaped(B, L, numHeads * headDim)
        return oProj(o * sigmoid(gate))
    }
}

// MARK: - MLP

final class Qwen35MLP: Module, UnaryLayer {
    // `UnaryLayer`, not `Linear` - same injectable-seam reason as
    // `Qwen35GatedDeltaNet.inProjQkv` above.
    @ModuleInfo(key: "gate_proj") var gateProj: UnaryLayer
    @ModuleInfo(key: "up_proj") var upProj: UnaryLayer
    @ModuleInfo(key: "down_proj") var downProj: UnaryLayer

    init(_ dim: Int, _ hidden: Int) {
        _gateProj = ModuleInfo(wrappedValue: Linear(dim, hidden, bias: false) as UnaryLayer, key: "gate_proj")
        _upProj = ModuleInfo(wrappedValue: Linear(dim, hidden, bias: false) as UnaryLayer, key: "up_proj")
        _downProj = ModuleInfo(wrappedValue: Linear(hidden, dim, bias: false) as UnaryLayer, key: "down_proj")
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(silu(gateProj(x)) * upProj(x))
    }
}

// MARK: - Decoder layer (hybrid: linear vs full attention)

final class Qwen35DecoderLayer: Module {
    let isLinear: Bool
    @ModuleInfo(key: "linear_attn") var linearAttn: Qwen35GatedDeltaNet?
    @ModuleInfo(key: "self_attn") var selfAttn: Qwen35Attention?
    @ModuleInfo(key: "input_layernorm") var inputLayernorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayernorm: RMSNorm
    @ModuleInfo(key: "mlp") var mlp: UnaryLayer

    init(_ c: Qwen35Config, layerIdx: Int, mlp: UnaryLayer? = nil) {
        isLinear = c.isLinearLayer(layerIdx)
        if isLinear {
            _linearAttn = ModuleInfo(wrappedValue: Qwen35GatedDeltaNet(c), key: "linear_attn")
            _selfAttn = ModuleInfo(wrappedValue: nil, key: "self_attn")
        } else {
            _linearAttn = ModuleInfo(wrappedValue: nil, key: "linear_attn")
            _selfAttn = ModuleInfo(wrappedValue: Qwen35Attention(c), key: "self_attn")
        }
        _inputLayernorm = ModuleInfo(wrappedValue: RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps), key: "input_layernorm")
        _postAttentionLayernorm = ModuleInfo(wrappedValue: RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps), key: "post_attention_layernorm")
        _mlp = ModuleInfo(wrappedValue: mlp ?? Qwen35MLP(c.hiddenSize, c.intermediateSize), key: "mlp")
    }

    func callAsFunction(
        _ x: MLXArray, cache: KVCacheProtocol? = nil,
        mropeCosSin: (cos: MLXArray, sin: MLXArray)? = nil
    ) -> MLXArray {
        let normed = inputLayernorm(x)
        let r: MLXArray
        if isLinear {
            // Linear (GatedDeltaNet) layers carry no positional rotary — the
            // scan itself is causal; mRoPE only applies to full-attn layers.
            r = linearAttn!(normed, cache: cache as? GatedDeltaCache)
        } else {
            // Full-attention layer builds its own causal mask from the cache
            // offset (see Qwen35Attention); the linear layer is causal by scan.
            r = selfAttn!(normed, cache: cache as? KVCache, mropeCosSin: mropeCosSin)
        }
        let h = x + r
        return h + mlp(postAttentionLayernorm(h))
    }
}

// MARK: - Model + LM head

/// Additive causal mask `[L, offset+L]` for a query block of length `L` whose
/// first query sits at absolute position `offset` (i.e. `offset` cached keys
/// precede it): 0 where a query may attend, -inf strictly above its diagonal.
/// At `offset == 0` this is the plain `[L, L]` causal mask (cacheless prefill).
@inline(__always)
func qwen35CausalMask(_ L: Int, offset: Int, _ dtype: DType) -> MLXArray {
    let kv = offset + L
    let qPos = MLXArray(Int32(offset) ..< Int32(kv)).expandedDimensions(axis: 1)  // [L,1] abs query pos
    let kPos = MLXArray(Int32(0) ..< Int32(kv)).expandedDimensions(axis: 0)       // [1,kv] key pos
    let future = kPos .> qPos                                                     // [L,kv] true where key is ahead
    return MLX.where(future, MLXArray(-Float.greatestFiniteMagnitude), MLXArray(Float(0))).asType(dtype)
}

final class Qwen35Model: Module {
    // `UnaryLayer`, not `Embedding` - same injectable-seam reason as
    // `Qwen35GatedDeltaNet.inProjQkv` above (`Embedding` conforms to
    // `UnaryLayer` too, so ordinary checkpoints are unaffected).
    @ModuleInfo(key: "embed_tokens") var embedTokens: UnaryLayer
    let layers: [Qwen35DecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    init(_ c: Qwen35Config, makeMLP: ((Int) -> UnaryLayer)? = nil) {
        _embedTokens = ModuleInfo(wrappedValue: Embedding(embeddingCount: c.vocabSize, dimensions: c.hiddenSize) as UnaryLayer, key: "embed_tokens")
        layers = (0 ..< c.numHiddenLayers).map { Qwen35DecoderLayer(c, layerIdx: $0, mlp: makeMLP?($0)) }
        _norm = ModuleInfo(wrappedValue: RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps), key: "norm")
    }

    /// Forward. `tokens`: `[B, L]`. With per-layer `caches` (one `KVCache` per
    /// full-attn layer, one `GatedDeltaCache` per linear layer) this carries
    /// state for incremental decode; without them it is a cacheless prefill.
    func callAsFunction(_ tokens: MLXArray, caches: [KVCacheProtocol]? = nil) -> MLXArray {
        forward(embedTokens(tokens), caches: caches, mropeCosSin: nil)
    }

    /// VL entry point: run the decoder over precomputed `inputsEmbeds`
    /// (with image features already scattered in) and 3D interleaved-mRoPE
    /// `(cos, sin)` tables. `embeds`: `[B, L, hidden]`.
    func callAsFunction(
        embeds: MLXArray, caches: [KVCacheProtocol]? = nil,
        mropeCosSin: (cos: MLXArray, sin: MLXArray)? = nil
    ) -> MLXArray {
        forward(embeds, caches: caches, mropeCosSin: mropeCosSin)
    }

    private func forward(
        _ initial: MLXArray, caches: [KVCacheProtocol]?,
        mropeCosSin: (cos: MLXArray, sin: MLXArray)?
    ) -> MLXArray {
        var h = initial
        for (i, layer) in layers.enumerated() {
            h = layer(h, cache: caches?[i], mropeCosSin: mropeCosSin)
        }
        return norm(h)
    }
}

public final class Qwen35ForCausalLM: Module {
    @ModuleInfo(key: "model") var model: Qwen35Model
    // `UnaryLayer?`, not `Linear` - same injectable-seam reason as
    // `Qwen35GatedDeltaNet.inProjQkv` (see that comment): lets
    // `loadPrismHadamardQwen35` substitute a `PrismPackedLinear` here.
    // Optional (nil when `tie_word_embeddings` is true, e.g.
    // `mlx-community/Qwen3.5-4B-MLX-4bit`): such a checkpoint ships NO
    // `lm_head.*` weight at all, matching QwenModel/Qwen25VLModel/
    // Qwen3MoEModel's established tied-embedding pattern elsewhere in this
    // codebase. `loadPrismHadamardQwen35` always requires
    // `tie_word_embeddings: false` (see PrismHadamardQwen35.swift), so its
    // module substitution only ever swaps into the non-nil case.
    @ModuleInfo(key: "lm_head") var lmHead: UnaryLayer?
    public let config: Qwen35Config

    public convenience init(_ c: Qwen35Config) {
        self.init(c, makeMLP: nil)
    }

    init(_ c: Qwen35Config, makeMLP: ((Int) -> UnaryLayer)?) {
        self.config = c
        _model = ModuleInfo(wrappedValue: Qwen35Model(c, makeMLP: makeMLP), key: "model")
        if !c.tieWordEmbeddings {
            _lmHead = ModuleInfo(
                wrappedValue: Linear(c.hiddenSize, c.vocabSize, bias: false) as UnaryLayer, key: "lm_head")
        }
    }

    public func callAsFunction(_ tokens: MLXArray, caches: [KVCacheProtocol]? = nil) -> MLXArray {
        project(model(tokens, caches: caches))
    }

    /// VL forward: decode over image-augmented `embeds` with 3D mRoPE tables.
    public func callAsFunction(
        embeds: MLXArray, caches: [KVCacheProtocol]? = nil,
        mropeCosSin: (cos: MLXArray, sin: MLXArray)? = nil
    ) -> MLXArray {
        project(model(embeds: embeds, caches: caches, mropeCosSin: mropeCosSin))
    }

    /// Pre-lm_head normed hidden states over image-augmented `embeds` (lets the
    /// VL wrapper slice to the last token before the wide vocab projection).
    public func hiddenStates(
        embeds: MLXArray, caches: [KVCacheProtocol]? = nil,
        mropeCosSin: (cos: MLXArray, sin: MLXArray)? = nil
    ) -> MLXArray {
        model(embeds: embeds, caches: caches, mropeCosSin: mropeCosSin)
    }

    /// Project normed hidden states to vocab logits via the lm_head - or, when
    /// `tie_word_embeddings` is true and `lmHead` is therefore nil, by reusing
    /// the input embedding matrix transposed (`Embedding.asLinear`), matching
    /// QwenModel/Qwen25VLModel/Qwen3MoEModel's tied-embedding pattern. The
    /// downcast is safe here: the only non-`Embedding` `embed_tokens`
    /// (`PrismPackedEmbedding`, via `loadPrismHadamardQwen35`) is reachable
    /// only when `tie_word_embeddings: false`, which always leaves `lmHead`
    /// non-nil and takes the first branch instead.
    public func project(_ hidden: MLXArray) -> MLXArray {
        if let lmHead { return lmHead(hidden) }
        guard let embedding = model.embedTokens as? Embedding else {
            fatalError(
                "Qwen3.5: tie_word_embeddings=true requires a plain Embedding "
                + "embed_tokens (got \(type(of: model.embedTokens)))")
        }
        return embedding.asLinear(hidden)
    }

    /// Token embedding lookup (for the VL wrapper's image-feature scatter).
    public func embed(_ tokens: MLXArray) -> MLXArray { model.embedTokens(tokens) }

    /// One per-layer cache: `KVCache` for full-attn layers, `GatedDeltaCache`
    /// for GatedDeltaNet layers. Pass to `callAsFunction` for incremental decode.
    public func makeCaches() -> [KVCacheProtocol] {
        (0 ..< config.numHiddenLayers).map { idx -> KVCacheProtocol in
            config.isLinearLayer(idx) ? GatedDeltaCache() : KVCache()
        }
    }
}
