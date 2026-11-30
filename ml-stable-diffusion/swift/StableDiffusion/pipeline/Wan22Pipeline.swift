// FastWan2.2 TI2V-5B text-to-video (3 steps, 81 frames, 832x480) on Core ML / ANE.
//
// Port of the probe runner tools/ane_probe/scripts/wan_probe_run.swift (runT5Encoder, runGenerate, runBlocks,
// runDecoder) of the MobileDiffuser repository. The numerics are kept IDENTICAL to that runner: the same
// operations in the same order, float32 arithmetic on the CPU, vImage for every float32 -> float16 conversion and
// for strided-row float16 -> float32 conversion of model outputs, strides honoured when reading outputs, and the
// Float16 output of every transformer block fed straight into the next block. Do not "optimise" the CPU loops
// (e.g. with vDSP multiply-add): a fused multiply-add changes the rounding and breaks bit parity.
//
// Stages (all .mlmodelc, loaded, run and released one at a time; the next one can be loaded in the background):
//   text      CPU embedding lookup (int8 x row scale, fp16 fallback rows) / R, T5Layer00..23 (each returns an
//             `update`; the residual stream h is kept in float32 on the CPU: h += update, the next layer gets
//             f16(h)), T5Final -> text_emb [256, 4096] (rows >= L zeroed), TextProj -> text [256, 3072]
//             (rows > L zeroed; row L is the shared pad row)
//   denoiser  per step: PatchEmbed -> Block00..29 -> Head -> v; x0 = x - sigma v;
//             x <- (1 - sigma_next) x0 + sigma_next noise_s
//   decoder   TaeDecoder per latent frame with its mem_* state carried from mem_out_*; the first 3 output frames
//             are dropped; clamp [0, 1], x255, round to nearest even -> RGB8
// Latent layout everywhere: torch latent[0].permute(1, 0, 2, 3) = [21, 48, 30, 52].

import Accelerate
import CoreML
import Foundation

@available(iOS 17.0, macOS 14.0, *)
public final class Wan22Pipeline {
    public enum WanError: LocalizedError {
        case missingResource(String)
        case badResource(String)
        case badInput(String)
        case nonFinite(String)
        case cancelled

        public var errorDescription: String? {
            switch self {
            case .missingResource(let n): return "Missing Wan2.2 resource: \(n)"
            case .badResource(let n): return "Invalid Wan2.2 resource: \(n)"
            case .badInput(let n): return "Invalid Wan2.2 input: \(n)"
            case .nonFinite(let n): return "Non-finite values in \(n)"
            case .cancelled: return "Generation cancelled"
            }
        }
    }

    /// Timing of one Core ML stage invocation.
    public struct StageTiming: Sendable {
        public var name: String
        /// Model load (includes the on-device ANE compilation on first use); for a prefetched stage this is
        /// the background load time, of which only `waitSeconds` was spent waiting.
        public var loadSeconds: Double
        public var waitSeconds: Double
        public var predictSeconds: Double
        public var prefetched: Bool
    }

    public enum Phase: Sendable {
        /// Before text-encoder layer `layer` (1-based) of `total`.
        case encodingText(layer: Int, total: Int)
        /// Before transformer block `block` (1-based) of `totalBlocks` in step `step` of `totalSteps`.
        case denoising(step: Int, totalSteps: Int, block: Int, totalBlocks: Int)
        case decoding
        /// After every Core ML stage ran.
        case stageFinished(StageTiming)
    }

    public struct Timings: Sendable {
        /// Wall time of the phases (seconds).
        public var text = 0.0, denoise = 0.0, decode = 0.0, total = 0.0
        /// Seconds spent loading models (or waiting for a prefetched load).
        public var load = 0.0
        public var steps: [Double] = []
        public var stages: [StageTiming] = []
    }

    public struct Video: Sendable {
        /// 81 x 480 x 832 x 3 RGB8, frame-major.
        public var frames: [UInt8]
        public var frameCount: Int, width: Int, height: Int
        /// Token ids fed to the text encoder (including `</s>`).
        public var tokenIds: [Int32]
        /// The prompt was longer than `maxTokens` and was truncated.
        public var truncated: Bool
    }

    public static let frameCount = 81, width = 832, height = 480, fps: Int32 = 24
    public static let latentShape = [21, 48, 30, 52]
    public static let latentCount = 21 * 48 * 30 * 52
    /// Text rows held by the stages (S); at most S - 1 tokens including `</s>`.
    public static let textRows = 256
    public static var maxTokens: Int { textRows - 1 }
    static let textLayers = 24, blocks = 30
    static let ropeRows = 8190, ropeDim = 128, modelDim = 3072, textDim = 4096
    static let trimmedFrames = 3
    /// Stage loads slower than this (seconds) are treated as first-use ANE compilations (cached loads take well
    /// under 0.2 s, compilations 2 s to 35 s); see `run`.
    static let prefetchLoadLimit = 1.0

    // MARK: - Resources

    public static func requiredResourceNames(sampler timesteps: [Int] = [1000, 757, 522]) -> [String] {
        (0..<blocks).map { String(format: "Block%02d.mlmodelc", $0) }
            + (0..<textLayers).map { String(format: "T5Layer%02d.mlmodelc", $0) }
            + ["T5Final.mlmodelc", "TextProj.mlmodelc", "PatchEmbed.mlmodelc", "Head.mlmodelc", "TaeDecoder.mlmodelc",
               "t5_encoder.json", "t5_embed.json", "t5_embed.int8", "t5_embed_rowscale.f32",
               "t5_embed_fallback_ids.i32", "t5_embed_fallback_rows.f16", "sampler.json", "rope_cos.bin", "rope_sin.bin"]
            + timesteps.flatMap { ["mod_t\($0).bin", "head_t\($0).bin"] }
    }

    /// tokenizer.json at the folder root or in tokenizer/.
    public static func tokenizerURL(in root: URL) -> URL? {
        let fm = FileManager.default
        for rel in ["tokenizer.json", "tokenizer/tokenizer.json"] {
            let u = root.appending(path: rel)
            if fm.fileExists(atPath: u.path) { return u }
        }
        return nil
    }

    /// Names of required files missing from `root` (empty = ready).
    public static func missingResources(at root: URL) -> [String] {
        let fm = FileManager.default
        var missing = requiredResourceNames().filter { !fm.fileExists(atPath: root.appending(path: $0).path) }
        if tokenizerURL(in: root) == nil { missing.append("tokenizer.json") }
        return missing
    }

    // MARK: - State

    let root: URL
    let configuration: MLModelConfiguration
    public let tokenizer: UMT5Tokenizer
    let nLayers: Int, R: Double, S: Int, D: Int, vocab: Int
    let timesteps: [Int], sigmas: [Double]
    public private(set) var lastTimings = Timings()
    /// Set false to load every stage synchronously (A/B timing). At most two stages are resident either way
    /// (PatchEmbed and Head, a few MB, stay loaded during the denoising loop as in the reference runner).
    public var prefetchStages = true
    private var isCancelled: () -> Bool = { false }
    private var progress: (Phase) -> Void = { _ in }

    public init(resourcesAt root: URL, configuration: MLModelConfiguration) throws {
        self.root = root
        self.configuration = configuration
        func json(_ name: String) throws -> [String: Any] {
            let u = root.appending(path: name)
            guard let d = FileManager.default.contents(atPath: u.path) else { throw WanError.missingResource(name) }
            guard let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { throw WanError.badResource(name) }
            return o
        }
        let enc = try json("t5_encoder.json"), emb = try json("t5_embed.json"), smp = try json("sampler.json")
        guard let nl = enc["layers"] as? Int, let r = enc["R"] as? Double, let s = enc["S"] as? Int,
              let d = enc["dim"] as? Int, s == Self.textRows, d == Self.textDim else { throw WanError.badResource("t5_encoder.json") }
        guard let v = emb["vocab"] as? Int, let ed = emb["dim"] as? Int, ed == d else { throw WanError.badResource("t5_embed.json") }
        guard let ts = smp["timesteps"] as? [Int], let sg = smp["sigmas"] as? [Double], ts.count == sg.count, !ts.isEmpty else {
            throw WanError.badResource("sampler.json")
        }
        nLayers = nl; R = r; S = s; D = d; vocab = v; timesteps = ts; sigmas = sg
        guard let tu = Self.tokenizerURL(in: root) else { throw WanError.missingResource("tokenizer.json") }
        tokenizer = try UMT5Tokenizer(tokenizerJSON: tu)
    }

    /// Token ids (HF truncation to `maxTokens`, `</s>` last) and whether the prompt was truncated.
    public func tokenize(_ prompt: String) -> (ids: [Int32], truncated: Bool) {
        tokenizer.encode(prompt, maxLength: Self.maxTokens)
    }

    /// Default noise for `seed`: torch.randn((1, 48, 21, 30, 52)) with TorchRandomSource(seed), permuted to
    /// [21, 48, 30, 52]. Call with seed, seed &+ 1000, seed &+ 2000 for the initial and injected noise.
    public static func seedNoise(_ seed: UInt32) -> [Float] {
        var rng = TorchRandomSource(seed: seed)
        let n = rng.normalArray(count: latentCount)          // torch layout [48, 21, 30, 52]
        let (T, C, HW) = (21, 48, 30 * 52)
        var out = [Float](repeating: 0, count: latentCount)
        for c in 0..<C {
            for t in 0..<T {
                let src = (c * T + t) * HW, dst = (t * C + c) * HW
                for k in 0..<HW { out[dst + k] = Float(n[src + k]) }
            }
        }
        return out
    }

    // MARK: - Array helpers (same as the reference runner)

    private func url(_ name: String) -> URL { root.appending(path: name) }

    private func readFloats(_ name: String, _ n: Int) throws -> [Float] {
        guard let data = FileManager.default.contents(atPath: url(name).path) else { throw WanError.missingResource(name) }
        guard data.count == n * 4 else { throw WanError.badResource("\(name): \(data.count) bytes, want \(n * 4)") }
        var out = [Float](repeating: 0, count: n)
        _ = out.withUnsafeMutableBytes { data.copyBytes(to: $0) }
        return out
    }

    /// float32 values (row-major) -> new dense Float16 MLMultiArray (vImage conversion).
    static func f16From(_ src: UnsafeBufferPointer<Float>, _ shape: [Int]) throws -> MLMultiArray {
        let n = shape.reduce(1, *)
        guard src.count == n else { throw WanError.badInput("f16From: \(src.count) values for shape \(shape)") }
        let arr = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
        var expect = 1
        for d in stride(from: shape.count - 1, through: 0, by: -1) {
            guard arr.strides[d].intValue == expect else { throw WanError.badInput("non-contiguous allocation \(shape)") }
            expect *= shape[d]
        }
        var err = kvImageNoError
        arr.withUnsafeMutableBytes { dst, _ in
            var s = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: src.baseAddress!), height: 1,
                                  width: vImagePixelCount(n), rowBytes: n * 4)
            var d = vImage_Buffer(data: dst.baseAddress!, height: 1, width: vImagePixelCount(n), rowBytes: n * 2)
            err = vImageConvert_PlanarFtoPlanar16F(&s, &d, vImage_Flags(kvImageNoFlags))
        }
        guard err == kvImageNoError else { throw WanError.badInput("vImage f32->f16 \(err)") }
        return arr
    }

    static func f16From(_ src: [Float], _ shape: [Int]) throws -> MLMultiArray {
        try src.withUnsafeBufferPointer { try f16From($0, shape) }
    }

    static func zerosF16(_ shape: [Int]) throws -> MLMultiArray {
        let arr = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
        arr.withUnsafeMutableBytes { p, _ in _ = memset(p.baseAddress!, 0, p.count) }
        return arr
    }

    /// Float16 / Float32 MLMultiArray -> float32 row-major array, honouring strides.
    static func toF32(_ arr: MLMultiArray) throws -> [Float] {
        let shape = arr.shape.map { $0.intValue }, strides = arr.strides.map { $0.intValue }
        let rank = shape.count, n = shape.reduce(1, *), last = shape[rank - 1], ls = strides[rank - 1]
        guard arr.dataType == .float16 || arr.dataType == .float32 else { throw WanError.badResource("output dtype") }
        var out = [Float](repeating: 0, count: n)
        let rows = n / last
        var err = kvImageNoError
        arr.withUnsafeBytes { raw in
            out.withUnsafeMutableBufferPointer { ob in
                var idx = [Int](repeating: 0, count: rank)
                for r in 0..<rows {
                    var base = 0
                    for d in 0..<(rank - 1) { base += idx[d] * strides[d] }
                    let dstp = ob.baseAddress! + r * last
                    if arr.dataType == .float16 {
                        let srcp = raw.baseAddress!.assumingMemoryBound(to: Float16.self) + base
                        if ls == 1 {
                            var s = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: srcp), height: 1,
                                                  width: vImagePixelCount(last), rowBytes: last * 2)
                            var d = vImage_Buffer(data: dstp, height: 1, width: vImagePixelCount(last), rowBytes: last * 4)
                            let e = vImageConvert_Planar16FtoPlanarF(&s, &d, vImage_Flags(kvImageNoFlags))
                            if e != kvImageNoError { err = e }
                        } else {
                            for j in 0..<last { dstp[j] = Float(srcp[j * ls]) }
                        }
                    } else {
                        let srcp = raw.baseAddress!.assumingMemoryBound(to: Float.self) + base
                        for j in 0..<last { dstp[j] = srcp[j * ls] }
                    }
                    var d = rank - 2
                    while d >= 0 { idx[d] += 1; if idx[d] < shape[d] { break }; idx[d] = 0; d -= 1 }
                }
            }
        }
        guard err == kvImageNoError else { throw WanError.badResource("vImage f16->f32 \(err)") }
        return out
    }

    private static func out(_ r: MLFeatureProvider, _ name: String, _ what: String) throws -> MLMultiArray {
        guard let a = r.featureValue(for: name)?.multiArrayValue else { throw WanError.badResource("no output \(name) from \(what)") }
        return a
    }

    private static func countNonFinite(_ a: [Float]) -> Int {
        var n = 0
        for v in a where !v.isFinite { n += 1 }
        return n
    }

    // MARK: - Stage loading (at most one prefetched stage in flight)

    private final class Pending {
        let name: String
        let group = DispatchGroup()
        var result: Result<MLModel, Error>?
        var seconds = 0.0
        init(name: String) { self.name = name }
    }
    private var pending: Pending?
    private let prefetchQueue = DispatchQueue(label: "wan22.stage-prefetch", qos: .userInitiated)

    private func loadNow(_ name: String) throws -> (MLModel, Double) {
        let u = url("\(name).mlmodelc")
        guard FileManager.default.fileExists(atPath: u.path) else { throw WanError.missingResource("\(name).mlmodelc") }
        let t = CFAbsoluteTimeGetCurrent()
        let m = try MLModel(contentsOf: u, configuration: configuration)
        return (m, CFAbsoluteTimeGetCurrent() - t)
    }

    private func prefetch(_ name: String?) {
        guard prefetchStages, let name else { return }
        dropPending()
        let u = url("\(name).mlmodelc")
        let p = Pending(name: name)
        let configuration = self.configuration
        p.group.enter()
        pending = p
        prefetchQueue.async {
            let t = CFAbsoluteTimeGetCurrent()
            p.result = Result { try MLModel(contentsOf: u, configuration: configuration) }
            p.seconds = CFAbsoluteTimeGetCurrent() - t
            p.group.leave()
        }
    }

    /// Wait for (and release) a background load that is no longer wanted.
    private func dropPending() {
        if let p = pending { pending = nil; p.group.wait() }
    }

    /// The model for `name`: the prefetched one if it is the announced stage, else a synchronous load.
    /// Returns (model, load seconds, wait seconds, prefetched).
    private func model(_ name: String) throws -> (MLModel, Double, Double, Bool) {
        if let p = pending {
            pending = nil
            let t = CFAbsoluteTimeGetCurrent()
            p.group.wait()                                    // never leave a load running behind our back
            let w = CFAbsoluteTimeGetCurrent() - t
            if p.name == name, let r = p.result {
                let m = try r.get()
                lastTimings.load += w
                return (m, p.seconds, w, true)
            }
        }
        let (m, s) = try loadNow(name)
        lastTimings.load += s
        return (m, s, 0, false)
    }

    private func checkCancel() throws {
        if isCancelled() { dropPending(); throw WanError.cancelled }
    }

    /// Load `name` (or take the prefetched model), announce `next`, predict once, release the model.
    private func run(_ name: String, next: String?, _ feed: [String: MLFeatureValue]) throws -> MLFeatureProvider {
        try checkCancel()
        var result: MLFeatureProvider?
        try autoreleasepool {
            let (m, ls, ws, pf) = try model(name)
            // A slow load means this stage has just been compiled for the ANE (first run on a device). Do not
            // compile the next stage in the background while this one is resident and predicting: on iPhone
            // 15 Pro the first in-app run with that overlap got a system memory warning at the first block and
            // the app was pushed to the background a few minutes later, while the same compilation without
            // overlap (probe runner) went through. Prefetch only pays off when loads come from the cache anyway.
            if ls < Self.prefetchLoadLimit { prefetch(next) }
            let tp = CFAbsoluteTimeGetCurrent()
            result = try m.prediction(from: MLDictionaryFeatureProvider(dictionary: feed))
            let st = StageTiming(name: name, loadSeconds: ls, waitSeconds: ws,
                                 predictSeconds: CFAbsoluteTimeGetCurrent() - tp, prefetched: pf)
            lastTimings.stages.append(st)
            progress(.stageFinished(st))
        }
        return result!
    }

    // MARK: - Text encoder

    /// umT5 encoder alone: token ids (1 <= L <= 255, `</s>` included) -> text_emb float32 [256, 4096],
    /// rows >= L zero.
    public func encodeText(tokenIds ids: [Int32], isCancelled: @escaping () -> Bool = { false },
                           progress: @escaping (Phase) -> Void = { _ in }) throws -> [Float] {
        lastTimings = Timings()
        self.isCancelled = isCancelled
        self.progress = progress
        defer { self.isCancelled = { false }; self.progress = { _ in }; dropPending() }
        let t0 = CFAbsoluteTimeGetCurrent()
        let emb = try encodeText(ids, nextAfterFinal: nil)
        lastTimings.text = CFAbsoluteTimeGetCurrent() - t0
        lastTimings.total = lastTimings.text
        return emb
    }

    private func encodeText(_ ids: [Int32], nextAfterFinal: String?) throws -> [Float] {
        let (S, D, V, L) = (self.S, self.D, self.vocab, ids.count)
        guard L >= 1 && L < S else { throw WanError.badInput("token count \(L) not in 1..\(S - 1)") }
        // ---- embedding lookup on the CPU
        let scales = try readFloats("t5_embed_rowscale.f32", V)
        guard let fbData = FileManager.default.contents(atPath: url("t5_embed_fallback_ids.i32").path) else {
            throw WanError.missingResource("t5_embed_fallback_ids.i32")
        }
        var fbIds = [Int32](repeating: 0, count: fbData.count / 4)
        _ = fbIds.withUnsafeMutableBytes { fbData.copyBytes(to: $0) }
        var fbPos: [Int32: Int] = [:]
        for (k, i) in fbIds.enumerated() { fbPos[i] = k }
        let fq = try FileHandle(forReadingFrom: url("t5_embed.int8"))
        let ff = try FileHandle(forReadingFrom: url("t5_embed_fallback_rows.f16"))
        defer { try? fq.close(); try? ff.close() }
        var hid = [Float](repeating: 0, count: S * D)
        for (r, id) in ids.enumerated() {
            guard id >= 0 && Int(id) < V else { throw WanError.badInput("token id \(id) out of range") }
            if let k = fbPos[id] {
                try ff.seek(toOffset: UInt64(k * D * 2))
                guard let d = try ff.read(upToCount: D * 2), d.count == D * 2 else { throw WanError.badResource("t5_embed_fallback_rows.f16") }
                d.withUnsafeBytes { raw in
                    let p = raw.bindMemory(to: Float16.self)
                    for j in 0..<D { hid[r * D + j] = Float(p[j]) / Float(R) }
                }
            } else {
                try fq.seek(toOffset: UInt64(Int(id) * D))
                guard let d = try fq.read(upToCount: D), d.count == D else { throw WanError.badResource("t5_embed.int8") }
                let s = scales[Int(id)]
                d.withUnsafeBytes { raw in
                    let p = raw.bindMemory(to: Int8.self)
                    for j in 0..<D { hid[r * D + j] = Float(p[j]) * s / Float(R) }
                }
            }
        }
        var kb = [Float](repeating: -1e4, count: S), rm = [Float](repeating: 0, count: S)
        for r in 0..<L { kb[r] = 0; rm[r] = 1 }
        let keyBias = MLFeatureValue(multiArray: try Self.f16From(kb, [1, 1, 1, S]))
        let rowMask = MLFeatureValue(multiArray: try Self.f16From(rm, [1, S, 1]))
        var hidden = try Self.f16From(hid, [1, S, D])
        // ---- layers: float32 residual stream on the CPU
        for i in 0..<nLayers {
            progress(.encodingText(layer: i + 1, total: nLayers))
            let name = String(format: "T5Layer%02d", i)
            let res = try run(name, next: i + 1 < nLayers ? String(format: "T5Layer%02d", i + 1) : "T5Final",
                              ["hidden": MLFeatureValue(multiArray: hidden), "key_bias": keyBias, "row_mask": rowMask])
            if let u = res.featureValue(for: "update")?.multiArrayValue {
                let upd = try Self.toF32(u)
                guard upd.count == S * D else { throw WanError.badResource("\(name) update shape") }
                for k in 0..<(S * D) { hid[k] += upd[k] }
                hidden = try Self.f16From(hid, [1, S, D])
            } else {
                hidden = try Self.out(res, "hidden_out", name)
                hid = try Self.toF32(hidden)
            }
        }
        // ---- final norm
        let fr = try run("T5Final", next: nextAfterFinal, ["hidden": MLFeatureValue(multiArray: hidden), "row_mask": rowMask])
        var emb = try Self.toF32(try Self.out(fr, "text_emb", "T5Final"))
        guard emb.count == S * D else { throw WanError.badResource("T5Final output shape") }
        for i in (L * D)..<(S * D) { emb[i] = 0 }
        let nf = Self.countNonFinite(emb)
        if nf > 0 { dropPending(); throw WanError.nonFinite("text encoder output (\(nf) values)") }
        return emb
    }

    /// TextProj on f16(text_emb); rows > L zeroed (row L, the shared pad row, stays) -> Float16 [1, 256, 3072].
    func projectText(_ textEmb: [Float], L: Int, next: String?) throws -> MLMultiArray {
        let r = try run("TextProj", next: next, ["text_emb": MLFeatureValue(multiArray: try Self.f16From(textEmb, [1, S, D]))])
        var t32 = try Self.toF32(try Self.out(r, "text", "TextProj"))
        guard t32.count == S * Self.modelDim else { throw WanError.badResource("TextProj output shape") }
        for i in ((L + 1) * Self.modelDim)..<(S * Self.modelDim) { t32[i] = 0 }
        if Self.countNonFinite(t32) > 0 { dropPending(); throw WanError.nonFinite("text projection") }
        return try Self.f16From(t32, [1, S, Self.modelDim])
    }

    // MARK: - Generate

    /// Runs the whole pipeline.
    /// - Parameters:
    ///   - seed: noise seed (initial noise from `seed`, injected noise after step 1 / 2 from `seed &+ 1000` /
    ///     `seed &+ 2000`, see `seedNoise`).
    ///   - noise: optional injected noise for parity tests: [initial, after step 1, after step 2], each float32
    ///     [21, 48, 30, 52] (overrides `seed`).
    ///   - tokenIds: optional token ids to use instead of tokenising `prompt` (parity tests).
    ///   - dumpDirectory: optional debug dump (ids.i32, text_emb.bin, x0_step{1,2,3}.bin, x0_final.bin,
    ///     frames_u8.rgb, timing.json).
    ///   - isCancelled: polled before every stage; returning true aborts with `WanError.cancelled`.
    ///   - progress: called synchronously on the calling thread.
    public func generate(prompt: String, seed: UInt32, noise: [[Float]]? = nil, tokenIds: [Int32]? = nil,
                         dumpDirectory: URL? = nil,
                         isCancelled: @escaping () -> Bool = { false },
                         progress: @escaping (Phase) -> Void = { _ in }) throws -> Video {
        let tAll = CFAbsoluteTimeGetCurrent()
        lastTimings = Timings()
        self.isCancelled = isCancelled
        self.progress = progress
        defer { self.isCancelled = { false }; self.progress = { _ in }; dropPending() }
        let nSteps = timesteps.count
        let LATN = Self.latentCount
        if let d = dumpDirectory { try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true) }
        func dump(_ a: [Float], _ name: String) throws {
            guard let d = dumpDirectory else { return }
            try a.withUnsafeBufferPointer { try Data(buffer: $0).write(to: d.appending(path: name)) }
        }

        // ---- tokens
        let ids: [Int32], truncated: Bool
        if let t = tokenIds { ids = t; truncated = false } else { (ids, truncated) = tokenize(prompt) }
        let L = ids.count
        if let d = dumpDirectory { try ids.withUnsafeBufferPointer { try Data(buffer: $0).write(to: d.appending(path: "ids.i32")) } }

        // ---- constants + noise
        let ropeCos = MLFeatureValue(multiArray: try Self.f16From(try readFloats("rope_cos.bin", Self.ropeRows * Self.ropeDim),
                                                                   [Self.ropeRows, Self.ropeDim]))
        let ropeSin = MLFeatureValue(multiArray: try Self.f16From(try readFloats("rope_sin.bin", Self.ropeRows * Self.ropeDim),
                                                                   [Self.ropeRows, Self.ropeDim]))
        var mods: [MLFeatureValue] = [], heads: [MLFeatureValue] = []
        for s in 0..<nSteps {
            mods.append(MLFeatureValue(multiArray: try Self.f16From(try readFloats("mod_t\(timesteps[s]).bin", 6 * Self.modelDim),
                                                                     [1, 6, Self.modelDim])))
            heads.append(MLFeatureValue(multiArray: try Self.f16From(try readFloats("head_t\(timesteps[s]).bin", 2 * Self.modelDim),
                                                                      [1, 2, Self.modelDim])))
        }
        var noises: [[Float]]
        if let n = noise {
            guard n.count == nSteps, n.allSatisfy({ $0.count == LATN }) else {
                throw WanError.badInput("noise: want \(nSteps) arrays of \(LATN) floats")
            }
            noises = n
        } else {
            noises = (0..<nSteps).map { Self.seedNoise(seed &+ UInt32(1000 * $0)) }
        }
        var x = noises[0]

        // ---- text
        var t0 = CFAbsoluteTimeGetCurrent()
        let textEmb = try encodeText(ids, nextAfterFinal: "TextProj")
        try dump(textEmb, "text_emb.bin")
        var tb = [Float](repeating: -1e4, count: S)
        for i in 0..<L { tb[i] = 0 }
        tb[L] = Float(log(Double(512 - L)))
        let textBias = MLFeatureValue(multiArray: try Self.f16From(tb, [1, 1, 1, S]))
        let text = MLFeatureValue(multiArray: try projectText(textEmb, L: L, next: nil))
        lastTimings.text = CFAbsoluteTimeGetCurrent() - t0

        // ---- denoiser (PatchEmbed and Head stay resident for the loop, as in the reference runner)
        t0 = CFAbsoluteTimeGetCurrent()
        var x0 = [Float](repeating: 0, count: LATN)
        try checkCancel()
        let (patch, plt, _, _) = try model("PatchEmbed")
        let (head, hlt, _, _) = try model("Head")
        lastTimings.stages.append(StageTiming(name: "PatchEmbed", loadSeconds: plt, waitSeconds: 0, predictSeconds: 0, prefetched: false))
        lastTimings.stages.append(StageTiming(name: "Head", loadSeconds: hlt, waitSeconds: 0, predictSeconds: 0, prefetched: false))
        let shared: [String: MLFeatureValue] = ["text": text, "text_bias": textBias, "rope_cos": ropeCos, "rope_sin": ropeSin]
        for s in 0..<nSteps {
            let ts = CFAbsoluteTimeGetCurrent()
            try autoreleasepool {
                try checkCancel()
                prefetch("Block00")
                var tp = CFAbsoluteTimeGetCurrent()
                let xin = MLFeatureValue(multiArray: try Self.f16From(x, Self.latentShape))
                var hidden = try Self.out(try patch.prediction(from: MLDictionaryFeatureProvider(dictionary: ["latent": xin])),
                                          "hidden", "PatchEmbed")
                lastTimings.stages.append(StageTiming(name: "PatchEmbed", loadSeconds: 0, waitSeconds: 0,
                                                      predictSeconds: CFAbsoluteTimeGetCurrent() - tp, prefetched: false))
                var feats = shared
                feats["mod"] = mods[s]
                for i in 0..<Self.blocks {
                    progress(.denoising(step: s + 1, totalSteps: nSteps, block: i + 1, totalBlocks: Self.blocks))
                    feats["hidden"] = MLFeatureValue(multiArray: hidden)
                    let name = String(format: "Block%02d", i)
                    let next: String? = i + 1 < Self.blocks ? String(format: "Block%02d", i + 1)
                        : (s + 1 < nSteps ? nil : "TaeDecoder")
                    try autoreleasepool {
                        let r = try run(name, next: next, feats)
                        // Float16 output fed straight into the next block (no conversion)
                        guard let o = r.featureValue(for: "hidden_out")?.multiArrayValue
                            ?? r.featureNames.first.flatMap({ r.featureValue(for: $0)?.multiArrayValue }) else {
                            throw WanError.badResource("no output from \(name)")
                        }
                        hidden = o
                    }
                }
                try checkCancel()
                tp = CFAbsoluteTimeGetCurrent()
                let v16 = try Self.out(try head.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                    "hidden": MLFeatureValue(multiArray: hidden), "head_mod": heads[s]])), "v", "Head")
                let v = try Self.toF32(v16)
                lastTimings.stages.append(StageTiming(name: "Head", loadSeconds: 0, waitSeconds: 0,
                                                      predictSeconds: CFAbsoluteTimeGetCurrent() - tp, prefetched: false))
                guard v.count == LATN else { throw WanError.badResource("Head output shape") }
                // sampler arithmetic (float32, CPU; plain loops, no fused multiply-add)
                let sg = Float(sigmas[s])
                var xs = [Float](repeating: 0, count: LATN)
                for i in 0..<LATN { xs[i] = x[i] - sg * v[i] }
                x0 = xs
                if s + 1 < nSteps {
                    let sn = Float(sigmas[s + 1]), a = 1 - sn
                    let nz = noises[s + 1]
                    for i in 0..<LATN { x[i] = a * x0[i] + sn * nz[i] }
                }
                try dump(x0, "x0_step\(s + 1).bin")
                let nf = Self.countNonFinite(x0)
                if nf > 0 { throw WanError.nonFinite("denoiser step \(s + 1) (\(nf) values)") }
            }
            lastTimings.steps.append(CFAbsoluteTimeGetCurrent() - ts)
        }
        try dump(x0, "x0_final.bin")
        lastTimings.denoise = CFAbsoluteTimeGetCurrent() - t0

        // ---- decoder
        progress(.decoding)
        t0 = CFAbsoluteTimeGetCurrent()
        var frames = [UInt8](repeating: 0, count: Self.frameCount * Self.height * Self.width * 3)
        try decode(x0, into: &frames)
        lastTimings.decode = CFAbsoluteTimeGetCurrent() - t0
        if let d = dumpDirectory { try Data(frames).write(to: d.appending(path: "frames_u8.rgb")) }
        lastTimings.total = CFAbsoluteTimeGetCurrent() - tAll
        if let d = dumpDirectory {
            try writeTimingJSON(to: d.appending(path: "timing.json"), tokens: L, truncated: truncated)
        }
        return Video(frames: frames, frameCount: Self.frameCount, width: Self.width, height: Self.height,
                     tokenIds: ids, truncated: truncated)
    }

    /// Decoder over all latent frames. x0: float32 [21, 48, 30, 52] -> RGB8 frames (first 3 decoded frames dropped).
    private func decode(_ x0: [Float], into frameBuf: inout [UInt8]) throws {
        try checkCancel()
        let (dec, lt, wt, pf) = try model("TaeDecoder")
        let ins = dec.modelDescription.inputDescriptionsByName
        guard let latShape = ins["lat"]?.multiArrayConstraint?.shape.map({ $0.intValue }), latShape.count == 4 else {
            throw WanError.badResource("TaeDecoder: no lat input")
        }
        let K = latShape[0], C = latShape[1], h = latShape[2], w = latShape[3]
        let frameLen = C * h * w, T = x0.count / frameLen
        guard T * frameLen == x0.count, T % K == 0 else { throw WanError.badResource("TaeDecoder: latent frames vs chunk \(K)") }
        var mems: [String: MLFeatureValue] = [:]
        for (name, d) in ins where name.hasPrefix("mem_") {
            guard let c = d.multiArrayConstraint else { throw WanError.badResource("TaeDecoder \(name)") }
            mems[name] = MLFeatureValue(multiArray: try Self.zerosF16(c.shape.map { $0.intValue }))
        }
        let trim = Self.trimmedFrames, nOut = Self.frameCount, H = Self.height, W = Self.width
        var predictSum = 0.0, nonfinite = 0, g = 0
        try frameBuf.withUnsafeMutableBufferPointer { fbp in
            let frameBuf = fbp.baseAddress!
            for c in 0..<(T / K) {
                try checkCancel()
                try autoreleasepool {
                    var feats = mems
                    try x0.withUnsafeBufferPointer { p in
                        feats["lat"] = MLFeatureValue(multiArray: try Self.f16From(
                            UnsafeBufferPointer(rebasing: p[(c * K * frameLen)..<((c + 1) * K * frameLen)]), latShape))
                    }
                    let tp = CFAbsoluteTimeGetCurrent()
                    let res = try dec.prediction(from: MLDictionaryFeatureProvider(dictionary: feats))
                    predictSum += CFAbsoluteTimeGetCurrent() - tp
                    for name in mems.keys {
                        mems[name] = MLFeatureValue(multiArray: try Self.out(res, name.replacingOccurrences(of: "mem_", with: "mem_out_"),
                                                                             "TaeDecoder"))
                    }
                    let fr = try Self.out(res, "frames", "TaeDecoder")
                    guard fr.dataType == .float16 else { throw WanError.badResource("TaeDecoder frames dtype") }
                    let shape = fr.shape.map { $0.intValue }, st = fr.strides.map { $0.intValue }
                    guard shape.count == 4, shape[1] == 3, shape[2] == H, shape[3] == W else {
                        throw WanError.badResource("TaeDecoder frames shape \(shape)")
                    }
                    let F = shape[0]
                    var row = [Float](repeating: 0, count: W)
                    fr.withUnsafeBytes { raw in
                        let base16 = raw.baseAddress!.assumingMemoryBound(to: Float16.self)
                        row.withUnsafeMutableBufferPointer { rb in
                            for f in 0..<F {
                                let o = g + f - trim
                                if o < 0 || o >= nOut { continue }
                                for ch in 0..<3 {
                                    for y in 0..<H {
                                        let srcp = base16 + f * st[0] + ch * st[1] + y * st[2]
                                        if st[3] == 1 {
                                            var s = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: srcp), height: 1,
                                                                  width: vImagePixelCount(W), rowBytes: W * 2)
                                            var d = vImage_Buffer(data: rb.baseAddress!, height: 1, width: vImagePixelCount(W),
                                                                  rowBytes: W * 4)
                                            _ = vImageConvert_Planar16FtoPlanarF(&s, &d, vImage_Flags(kvImageNoFlags))
                                        } else {
                                            for x in 0..<W { rb[x] = Float(srcp[x * st[3]]) }
                                        }
                                        let dst = frameBuf + ((o * H + y) * W) * 3 + ch
                                        for x in 0..<W {
                                            var v = rb[x]
                                            if !v.isFinite { nonfinite += 1; v = 0 }
                                            v = v < 0 ? 0 : (v > 1 ? 1 : v)
                                            dst[x * 3] = UInt8((v * 255).rounded(.toNearestOrEven))
                                        }
                                    }
                                }
                            }
                        }
                    }
                    g += F
                }
            }
        }
        lastTimings.stages.append(StageTiming(name: "TaeDecoder", loadSeconds: lt, waitSeconds: wt, predictSeconds: predictSum,
                                              prefetched: pf))
        progress(.stageFinished(lastTimings.stages.last!))
        guard g - trim >= nOut else { throw WanError.badResource("TaeDecoder produced \(g - trim) frames, want \(nOut)") }
        if nonfinite > 0 { throw WanError.nonFinite("decoded frames (\(nonfinite) values)") }
    }

    // MARK: - Diagnostics

    /// Peak resident memory of this process (MB).
    public static func peakResidentMB() -> Double {
        var info = mach_task_basic_info()
        var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size) / 4
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
            }
        }
        return kr == KERN_SUCCESS ? Double(info.resident_size_max) / 1_048_576 : -1
    }

    private func writeTimingJSON(to u: URL, tokens: Int, truncated: Bool) throws {
        func r(_ v: Double) -> Double { (v * 1000).rounded() / 1000 }
        let t = lastTimings
        var agg: [String: [String: Double]] = [:]
        for st in t.stages {
            let key = st.name.hasPrefix("Block") ? "Block" : (st.name.hasPrefix("T5Layer") ? "T5Layer" : st.name)
            agg[key, default: [:]]["load_s", default: 0] += st.loadSeconds
            agg[key, default: [:]]["wait_s", default: 0] += st.waitSeconds
            agg[key, default: [:]]["predict_s", default: 0] += st.predictSeconds
            agg[key, default: [:]]["calls", default: 0] += 1
        }
        let obj: [String: Any] = [
            "tokens": tokens, "truncated": truncated, "prefetch": prefetchStages,
            "phases_s": ["text": r(t.text), "denoise": r(t.denoise), "decode": r(t.decode), "total": r(t.total),
                         "load_or_wait": r(t.load)],
            "steps_s": t.steps.map(r),
            "stage_totals_s": agg.mapValues { $0.mapValues(r) },
            "stages": t.stages.map { ["name": $0.name, "load_s": r($0.loadSeconds), "wait_s": r($0.waitSeconds),
                                      "predict_s": r($0.predictSeconds), "prefetched": $0.prefetched] as [String: Any] },
            "peak_rss_mb": (Self.peakResidentMB() * 10).rounded() / 10,
        ]
        try JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys]).write(to: u)
    }
}
