// Timing / placement helper for wan_probe.py (derived from placement.swift).
// Build: swiftc -O -parse-as-library wan_probe_run.swift -o ../results/wan_probe/wan_probe_run
//   (-parse-as-library because the same file is compiled into the iOS probe app, tools/ane_probe/ANEProbe)
// Usage: wan_probe_run <model.mlmodelc> [--predict N] [--inputs DIR] [--out FILE]
//   1. first MLModel load on .cpuAndNeuralEngine (includes ANE compile), timed
//   2. one warm-up prediction, then N timed predictions (each printed, median reported)
//   3. writes the first output (float32, logical row-major) to FILE if given
//   4. releases the model, loads it a second time (cached), timed
//   5. MLComputePlan placement: per-device op counts, est. cost, op types not on the ANE
// Inputs are read from DIR/<input name>.bin (float32, row-major); missing files -> uniform(-1,1).
//
// Chain mode (added for the Wan2.2 phase 2 sampler; the single-model mode above is unchanged):
//   wan_probe_run --chain STAGE_DIR --inputs DIR [--range 0-29] [--prefetch] [--dump 0,1,9]
//                 [--dump-dir DIR] [--out FILE]
//   For i in range: load STAGE_DIR/BlockNN.mlmodelc on .cpuAndNeuralEngine, predict, release it, and feed the
//   Float16 output MLMultiArray directly (no conversion) as the next block's `hidden` input. The six inputs of
//   the first block are read once from DIR/<name>.bin (float32 row-major) and converted to Float16 with vImage;
//   text, text_bias, mod, rope_cos, rope_sin are shared by all blocks. --prefetch loads block i+1 on a
//   background queue while block i predicts (at most two blocks resident). --dump writes the outputs of the
//   listed blocks to DUMP_DIR/hidden_after_NN.bin (float32); --out writes the last block's output (float32).
//   Float16 -> Float32 uses vImageConvert_Planar16FtoPlanarF row by row over the innermost (stride-1) axis,
//   honouring the array strides. Prints per block "block NN load_ms X predict_ms Y", then totals and peak RSS.
//
// Generate / decode modes (phase 3; single-model and --chain modes above are unchanged):
//   wan_probe_run --generate STAGE_DIR --inputs DIR --out DIR --text-len L [--steps 3] [--prefetch] [--no-decode]
//                 [--dump-latents] [--decoder PATH]
//   wan_probe_run --decode STAGE_DIR --latent FILE --out DIR [--decoder PATH]
//   See the comment above runGenerate() for the file formats.
//
// Multi-case mode (phase 4): wan_probe_run --multi MODEL --cases FILE [--units ane|cpu|gpu|all] [--repeat N]
//   [--no-plan]; see runMulti(). The single-model mode also accepts --units (default ane, as before).
//
// umT5 encoder mode (phase 4): wan_probe_run --t5 STAGE_DIR --token-ids FILE --out DIR [--units U] [--prefetch]
//   [--dump-dir DIR]; see runT5Encoder(). --generate additionally accepts --token-ids FILE [--t5-units U]
//   [--t5-prefetch]: the encoder runs first in the same process and replaces text_emb.bin / text_bias.bin
//   (--text-len is then implied by the number of ids). Without --token-ids --generate is unchanged.
import Accelerate
import CoreML
import Foundation

func rssMB() -> Double {
    var info = mach_task_basic_info()
    var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size) / 4
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
        }
    }
    return kr == KERN_SUCCESS ? Double(info.resident_size_max) / 1_048_576 : -1
}

func devName(_ d: MLComputeDevice?) -> String {
    switch d {
    case .some(.neuralEngine): return "ANE"
    case .some(.gpu): return "GPU"
    case .some(.cpu): return "CPU"
    default: return "none"
    }
}

func say(_ s: String) { print(s); fflush(stdout) }

/// Optional per-stage progress callback (unset on the Mac). The iOS probe app sets it so that a long first run
/// (on-device ANE compilation) shows which stage is being worked on.
var progressHook: ((String) -> Void)? = nil

// ---------------------------------------------------------------- chain mode
func chainFail(_ s: String) -> Never { say("ERROR: \(s)"); exit(2) }

/// float32 file -> new contiguous Float16 MLMultiArray of `shape` (vImage conversion).
func loadF16(_ path: String, _ shape: [NSNumber]) -> MLMultiArray {
    guard let data = FileManager.default.contents(atPath: path) else { chainFail("missing input \(path)") }
    let n = shape.map { $0.intValue }.reduce(1, *)
    guard data.count == n * 4 else { chainFail("size mismatch \(path): \(data.count) bytes, want \(n * 4)") }
    guard let arr = try? MLMultiArray(shape: shape, dataType: .float16) else { chainFail("alloc \(path)") }
    var expect = 1                                   // verify the allocation is dense row-major
    for d in stride(from: shape.count - 1, through: 0, by: -1) {
        guard arr.strides[d].intValue == expect else { chainFail("non-contiguous allocation for \(path)") }
        expect *= shape[d].intValue
    }
    data.withUnsafeBytes { raw in
        arr.withUnsafeMutableBytes { dst, _ in
            var s = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: raw.baseAddress!), height: 1,
                                  width: vImagePixelCount(n), rowBytes: n * 4)
            var d = vImage_Buffer(data: dst.baseAddress!, height: 1, width: vImagePixelCount(n), rowBytes: n * 2)
            let e = vImageConvert_PlanarFtoPlanar16F(&s, &d, vImage_Flags(kvImageNoFlags))
            if e != kvImageNoError { chainFail("vImage f32->f16 \(e)") }
        }
    }
    return arr
}

/// Float16 (or Float32) MLMultiArray -> float32 row-major file, honouring strides. Returns ms.
func writeF32(_ arr: MLMultiArray, _ path: String) -> Double {
    let t0 = Date()
    let shape = arr.shape.map { $0.intValue }, strides = arr.strides.map { $0.intValue }
    let rank = shape.count, n = shape.reduce(1, *), last = shape[rank - 1], ls = strides[rank - 1]
    var out = [Float](repeating: 0, count: n)
    let rows = n / last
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
                        if e != kvImageNoError { chainFail("vImage f16->f32 \(e)") }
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
    out.withUnsafeBufferPointer { FileManager.default.createFile(atPath: path, contents: Data(buffer: $0)) }
    return Date().timeIntervalSince(t0) * 1000
}

final class Box: @unchecked Sendable { var model: MLModel?; var ms: Double = 0; var err: String? }

func runChain(_ args: [String]) {
    func opt(_ k: String) -> String? { args.firstIndex(of: k).map { args[$0 + 1] } }
    let stage = opt("--chain")!
    guard let inDir = opt("--inputs") else { chainFail("--inputs DIR required") }
    let rng = (opt("--range") ?? "0-29").split(separator: "-").map { Int($0)! }
    let (lo, hi) = (rng[0], rng.count > 1 ? rng[1] : rng[0])
    let prefetch = args.contains("--prefetch")
    let dumps = Set((opt("--dump") ?? "").split(separator: ",").compactMap { Int($0) })
    let dumpDir = opt("--dump-dir") ?? inDir
    let outFile = opt("--out")
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .cpuAndNeuralEngine
    func load(_ i: Int) -> Box {
        let b = Box(), t = Date()
        let u = URL(fileURLWithPath: String(format: "%@/Block%02d.mlmodelc", stage, i))
        do { b.model = try MLModel(contentsOf: u, configuration: cfg) } catch { b.err = "\(error)" }
        b.ms = Date().timeIntervalSince(t) * 1000
        return b
    }
    let tAll = Date()
    let first = load(lo)
    if let e = first.err { chainFail("load Block\(lo): \(e)") }
    var feats: [String: MLFeatureValue] = [:]
    var hiddenName = "hidden"
    let t = Date()
    for (name, desc) in first.model!.modelDescription.inputDescriptionsByName {
        guard let c = desc.multiArrayConstraint else { chainFail("input \(name) not a multiarray") }
        if c.dataType != .float16 { say("  note: input \(name) dtype \(c.dataType.rawValue) (fed Float16)") }
        feats[name] = MLFeatureValue(multiArray: loadF16("\(inDir)/\(name).bin", c.shape))
        if name.hasPrefix("hidden") { hiddenName = name }
    }
    let inputMs = Date().timeIntervalSince(t) * 1000
    say(String(format: "chain %d-%d prefetch=%@ inputs read+f16 %.0f ms", lo, hi, prefetch ? "yes" : "no", inputMs))
    let outName = first.model!.modelDescription.outputDescriptionsByName.keys.first!
    var cur: Box? = first
    var pending: (Int, DispatchSemaphore, Box)? = nil
    let q = DispatchQueue(label: "prefetch", qos: .userInitiated)
    var loadSum = 0.0, predSum = 0.0, waitSum = 0.0, dumpSum = 0.0
    var lastOut: MLMultiArray? = nil
    for i in lo...hi {
        var loadMs = 0.0
        if i == lo {
            loadMs = first.ms
        } else if let (pi, sem, box) = pending, pi == i {
            let tw = Date()
            sem.wait()
            let w = Date().timeIntervalSince(tw) * 1000
            waitSum += w
            if let e = box.err { chainFail("load Block\(i): \(e)") }
            cur = box
            loadMs = box.ms
            pending = nil
            say(String(format: "  (prefetched Block%02d: load %.0f ms, waited %.0f ms)", i, box.ms, w))
        } else {
            let b = load(i)
            if let e = b.err { chainFail("load Block\(i): \(e)") }
            cur = b
            loadMs = b.ms
        }
        if prefetch && i < hi {
            let sem = DispatchSemaphore(value: 0), box = Box(), nxt = i + 1
            pending = (nxt, sem, box)
            q.async {
                let b = load(nxt)
                box.model = b.model; box.ms = b.ms; box.err = b.err
                sem.signal()
            }
        }
        let provider: MLDictionaryFeatureProvider
        do { provider = try MLDictionaryFeatureProvider(dictionary: feats) } catch { chainFail("provider: \(error)") }
        let tp = Date()
        let res: MLFeatureProvider
        do { res = try cur!.model!.prediction(from: provider) } catch { chainFail("predict Block\(i): \(error)") }
        let predMs = Date().timeIntervalSince(tp) * 1000
        guard let out = res.featureValue(for: outName)?.multiArrayValue else { chainFail("no output Block\(i)") }
        cur = nil                                                   // release block i
        if i == lo { first.model = nil }
        loadSum += loadMs; predSum += predMs
        var extra = ""
        if dumps.contains(i) {
            let dm = writeF32(out, String(format: "%@/hidden_after_%02d.bin", dumpDir, i))
            dumpSum += dm
            extra = String(format: " dump_ms %.0f", dm)
        }
        if i == lo { say("  output dtype \(out.dataType == .float16 ? "fp16" : "other") shape \(out.shape) strides \(out.strides)") }
        say(String(format: "block %02d load_ms %.1f predict_ms %.1f rss_peak_mb %.0f%@", i, loadMs, predMs, rssMB(), extra))
        feats[hiddenName] = MLFeatureValue(multiArray: out)       // Float16 output -> next hidden, no conversion
        lastOut = out
    }
    var outMs = 0.0
    if let f = outFile, let o = lastOut { outMs = writeF32(o, f) }
    let n = Double(hi - lo + 1)
    say(String(format: "TOTAL blocks %d load_sum_ms %.1f predict_sum_ms %.1f prefetch_wait_ms %.1f dump_ms %.1f out_write_ms %.1f input_ms %.1f wall_ms %.1f mean_predict_ms %.1f mean_load_ms %.1f peak_rss_mb %.0f",
               hi - lo + 1, loadSum, predSum, waitSum, dumpSum, outMs, inputMs, Date().timeIntervalSince(tAll) * 1000,
               predSum / n, loadSum / n, rssMB()))
}

// ---------------------------------------------------------------- umT5 encoder mode (phase 4)
// wan_probe_run --t5 STAGE_DIR --token-ids FILE --out DIR [--units ane|cpu|gpu|all] [--prefetch] [--dump-dir DIR]
//   FILE: int32 little-endian token ids (FastVideo tokenisation, 1 <= L <= 255). Embedding lookup exactly as
//   STAGE_DIR/t5_embed.json documents (int8 row x float32 row scale, fp16 fallback rows), hidden = e / R
//   (t5_encoder.json), then T5Layer00..NN (load, predict, release; Float16 output fed straight into the next layer),
//   then T5Final -> OUT/text_emb.bin (float32 [256,4096], rows >= L zero) + OUT/t5_timing.json.
//   --dump-dir: hidden_after_NN.bin (float32 [256,4096], residual / R). Warns on non-finite values or max |e| > 8.
//   Stages with an `update` output (Part B): the residual stream is kept in float32 on the CPU (h += update) and the
//   next stage gets f16(h); stages with `hidden_out` are chained in fp16 as before.
struct T5Result { var emb: [Float]; var L: Int; var timing: [String: Any] }

func runT5Encoder(_ stage: String, _ idsPath: String, _ units: MLComputeUnits, _ prefetch: Bool, _ dumpDir: String?) -> T5Result {
    let t0 = Date()
    guard let mj = FileManager.default.contents(atPath: "\(stage)/t5_encoder.json"),
          let meta = try? JSONSerialization.jsonObject(with: mj) as? [String: Any],
          let nLayers = meta["layers"] as? Int, let R = meta["R"] as? Double, let S = meta["S"] as? Int,
          let D = meta["dim"] as? Int else { chainFail("t5_encoder.json") }
    guard let ej = FileManager.default.contents(atPath: "\(stage)/t5_embed.json"),
          let emeta = try? JSONSerialization.jsonObject(with: ej) as? [String: Any],
          let V = emeta["vocab"] as? Int, let ED = emeta["dim"] as? Int, ED == D else { chainFail("t5_embed.json") }
    guard let idData = FileManager.default.contents(atPath: idsPath), idData.count % 4 == 0 else { chainFail("token ids \(idsPath)") }
    var ids = [Int32](repeating: 0, count: idData.count / 4)
    _ = ids.withUnsafeMutableBytes { idData.copyBytes(to: $0) }
    let L = ids.count
    guard L >= 1 && L < S else { chainFail("token count \(L) not in 1..\(S - 1)") }
    // ---- embedding lookup
    var tl = Date()
    let scales = readFloats("\(stage)/t5_embed_rowscale.f32", V)
    let fbData = FileManager.default.contents(atPath: "\(stage)/t5_embed_fallback_ids.i32") ?? Data()
    var fbIds = [Int32](repeating: 0, count: fbData.count / 4)
    _ = fbIds.withUnsafeMutableBytes { fbData.copyBytes(to: $0) }
    var fbPos: [Int32: Int] = [:]
    for (k, i) in fbIds.enumerated() { fbPos[i] = k }
    guard let fq = FileHandle(forReadingAtPath: "\(stage)/t5_embed.int8"),
          let ff = FileHandle(forReadingAtPath: "\(stage)/t5_embed_fallback_rows.f16") else { chainFail("t5_embed files") }
    var hid = [Float](repeating: 0, count: S * D)
    var nFallback = 0
    for (r, id) in ids.enumerated() {
        guard id >= 0 && Int(id) < V else { chainFail("token id \(id) out of range") }
        if let k = fbPos[id] {
            try? ff.seek(toOffset: UInt64(k * D * 2))
            let d = ff.readData(ofLength: D * 2)
            d.withUnsafeBytes { raw in
                let p = raw.bindMemory(to: Float16.self)
                for j in 0..<D { hid[r * D + j] = Float(p[j]) / Float(R) }
            }
            nFallback += 1
        } else {
            try? fq.seek(toOffset: UInt64(Int(id) * D))
            let d = fq.readData(ofLength: D)
            let s = scales[Int(id)]
            d.withUnsafeBytes { raw in
                let p = raw.bindMemory(to: Int8.self)
                for j in 0..<D { hid[r * D + j] = Float(p[j]) * s / Float(R) }
            }
        }
    }
    try? fq.close(); try? ff.close()
    var kb = [Float](repeating: -1e4, count: S), rm = [Float](repeating: 0, count: S)
    for r in 0..<L { kb[r] = 0; rm[r] = 1 }
    let lookupMs = ms(tl)
    tl = Date()
    let keyBias = f16From(kb, [1, 1, 1, S]), rowMask = f16From(rm, [1, S, 1])
    var hidden = f16From(hid, [1, S, D])
    let prepMs = ms(tl)
    let cfg = MLModelConfiguration()
    cfg.computeUnits = units
    func load(_ i: Int) -> Box {
        let b = Box(), t = Date()
        let u = URL(fileURLWithPath: String(format: "%@/T5Layer%02d.mlmodelc", stage, i))
        do { b.model = try MLModel(contentsOf: u, configuration: cfg) } catch { b.err = "\(error)" }
        b.ms = Date().timeIntervalSince(t) * 1000
        return b
    }
    var per: [[String: Double]] = []
    var pending: (Int, DispatchSemaphore, Box)? = nil
    let q = DispatchQueue(label: "prefetch-t5", qos: .userInitiated)
    var waitSum = 0.0, dumpSum = 0.0
    for i in 0..<nLayers {
        autoreleasepool {
            var cur: Box
            var w = 0.0
            if let (pi, sem, box) = pending, pi == i {
                let tw = Date(); sem.wait(); w = ms(tw); waitSum += w; pending = nil; cur = box
            } else { cur = load(i) }
            if let e = cur.err { chainFail("load T5Layer\(i): \(e)") }
            if prefetch && i + 1 < nLayers {
                let sem = DispatchSemaphore(value: 0), box = Box(), nxt = i + 1
                pending = (nxt, sem, box)
                q.async { let b = load(nxt); box.model = b.model; box.ms = b.ms; box.err = b.err; sem.signal() }
            }
            let tp = Date()
            let res = predict(cur.model!, ["hidden": MLFeatureValue(multiArray: hidden), "key_bias": MLFeatureValue(multiArray: keyBias),
                                           "row_mask": MLFeatureValue(multiArray: rowMask)], "T5Layer\(i)")
            let pm = ms(tp)
            let outNames = cur.model!.modelDescription.outputDescriptionsByName.keys
            var resMs = 0.0
            if outNames.contains("update") {
                // fp32 residual stream on the CPU: h += update; next stage input = f16(h)
                let tr = Date()
                let upd = toF32(outArray(res, "update", "T5Layer\(i)"))
                for k in 0..<(S * D) { hid[k] += upd[k] }
                hidden = f16From(hid, [1, S, D])
                resMs = ms(tr)
            } else {
                hidden = outArray(res, "hidden_out", "T5Layer\(i)")
                hid = toF32(hidden)
            }
            cur.model = nil
            var rec: [String: Double] = ["layer": Double(i), "load_ms": r1(cur.ms), "predict_ms": r1(pm), "prefetch_wait_ms": r1(w),
                                         "residual_add_ms": r1(resMs)]
            if let dd = dumpDir {
                let td = Date()
                writeFloats(hid, String(format: "%@/hidden_after_%02d.bin", dd, i))
                rec["dump_ms"] = r1(ms(td))
                dumpSum += rec["dump_ms"]!
            }
            per.append(rec)
            progressHook?(String(format: "t5 layer %02d load_ms %.0f predict_ms %.0f wait_ms %.0f", i, cur.ms, pm, w))
        }
    }
    // ---- final norm
    tl = Date()
    let (fin, flm) = loadModel("\(stage)/T5Final.mlmodelc", cfg)
    let tq = Date()
    let fr = predict(fin, ["hidden": MLFeatureValue(multiArray: hidden), "row_mask": MLFeatureValue(multiArray: rowMask)], "T5Final")
    let fpm = ms(tq)
    var emb = toF32(outArray(fr, "text_emb", "T5Final"))
    for i in (L * D)..<(S * D) { emb[i] = 0 }
    let finalMs = ms(tl)
    var nonfinite = 0, maxAbs: Float = 0
    for v in emb { if !v.isFinite { nonfinite += 1 } else if abs(v) > maxAbs { maxAbs = abs(v) } }
    if nonfinite > 0 { say("WARNING: text_emb has \(nonfinite) non-finite values") }
    if maxAbs > 8 { say(String(format: "WARNING: text_emb max |e| = %.3f > 8", maxAbs)) }
    let ls = per.reduce(0) { $0 + $1["load_ms"]! }, ps = per.reduce(0) { $0 + $1["predict_ms"]! }
    let tim: [String: Any] = ["tokens": L, "fallback_rows_used": nFallback, "embedding_lookup_ms": r1(lookupMs), "input_f16_ms": r1(prepMs),
                              "per_layer": per, "layers_load_sum_ms": r1(ls), "layers_predict_sum_ms": r1(ps), "prefetch_wait_ms": r1(waitSum),
                              "dump_ms": r1(dumpSum), "final_load_ms": r1(flm), "final_predict_ms": r1(fpm), "final_total_ms": r1(finalMs),
                              "encoder_total_ms": r1(ms(t0)), "nonfinite": nonfinite, "max_abs_emb": Double(maxAbs), "prefetch": prefetch,
                              "peak_rss_mb": r1(rssMB())]
    say(String(format: "t5 encoder: L=%d, %d layers load %.0f ms predict %.0f ms, final %.0f ms, total %.0f ms, max|e| %.3f, nonfinite %d, rss %.0f MB",
               L, nLayers, ls, ps, finalMs, ms(t0), maxAbs, nonfinite, rssMB()))
    return T5Result(emb: emb, L: L, timing: tim)
}

func runT5(_ args: [String]) {
    func opt(_ k: String) -> String? { args.firstIndex(of: k).map { args[$0 + 1] } }
    let stage = opt("--t5")!
    guard let ids = opt("--token-ids"), let outDir = opt("--out") else { chainFail("--token-ids FILE and --out DIR required") }
    try? FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
    let dd = opt("--dump-dir")
    if let d = dd { try? FileManager.default.createDirectory(atPath: d, withIntermediateDirectories: true) }
    let pstart = processStartDate()
    let r = runT5Encoder(stage, ids, unitsFrom(opt("--units")), args.contains("--prefetch"), dd)
    writeFloats(r.emb, "\(outDir)/text_emb.bin")
    var tim = r.timing
    tim["units"] = opt("--units") ?? "ane"
    if let p = pstart { tim["total_wall_s_from_process_start"] = (Date().timeIntervalSince(p) * 100).rounded() / 100 }
    tim["peak_rss_mb"] = r1(rssMB())
    writeJSON(tim, "\(outDir)/t5_timing.json")
}

// ---------------------------------------------------------------- generate / decode modes (phase 3)
// wan_probe_run --generate STAGE_DIR --inputs DIR --out DIR --text-len L [--steps 3] [--prefetch] [--no-decode]
//               [--dump-latents] [--decoder PATH]
//   DIR: text_emb.bin [256,4096], text_bias.bin [256], noise_init.bin, noise_1.bin, noise_2.bin ([21,48,30,52]),
//   all float32 row-major. Latent layout everywhere = torch latent[0].permute(1,0,2,3) = [21,48,30,52].
//   TextProj (rows > L zeroed) -> per step PatchEmbed -> Block00..29 (chain logic, <= 2 resident) -> Head ->
//   x0 = x - sigma v, x = (1 - s_next) x0 + s_next noise (float32, CPU) -> TaeDecoder over the latent frames ->
//   OUT/frames_u8.rgb (81 x 480 x 832 x 3 RGB), OUT/x0_final.bin, [OUT/x0_step{1,2,3}.bin], OUT/timing.json.
// wan_probe_run --decode STAGE_DIR --latent FILE --out DIR [--decoder PATH]
//   decoder only, FILE float32 [21,48,30,52] -> OUT/frames_u8.rgb, OUT/timing.json
// All models on .cpuAndNeuralEngine; constants from STAGE_DIR (mod_t*.bin, head_t*.bin, rope_*.bin, sampler.json).
func processStartDate() -> Date? {
    var kp = kinfo_proc()
    var size = MemoryLayout<kinfo_proc>.stride
    var mib: [Int32] = [CTL_KERN, KERN_PROC, KERN_PROC_PID, getpid()]
    guard sysctl(&mib, 4, &kp, &size, nil, 0) == 0 else { return nil }
    let tv = kp.kp_proc.p_un.__p_starttime
    return Date(timeIntervalSince1970: Double(tv.tv_sec) + Double(tv.tv_usec) / 1e6)
}

func ms(_ t: Date) -> Double { Date().timeIntervalSince(t) * 1000 }
func r1(_ v: Double) -> Double { (v * 10).rounded() / 10 }

func readFloats(_ path: String, _ n: Int) -> [Float] {
    guard let data = FileManager.default.contents(atPath: path) else { chainFail("missing input \(path)") }
    guard data.count == n * 4 else { chainFail("size mismatch \(path): \(data.count) bytes, want \(n * 4)") }
    var out = [Float](repeating: 0, count: n)
    _ = out.withUnsafeMutableBytes { data.copyBytes(to: $0) }
    return out
}

func writeFloats(_ a: [Float], _ path: String) {
    a.withUnsafeBufferPointer { FileManager.default.createFile(atPath: path, contents: Data(buffer: $0)) }
}

/// float32 values (row-major) -> new dense Float16 MLMultiArray.
func f16From(_ src: UnsafeBufferPointer<Float>, _ shape: [Int]) -> MLMultiArray {
    let n = shape.reduce(1, *)
    guard src.count == n else { chainFail("f16From: \(src.count) values for shape \(shape)") }
    guard let arr = try? MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16) else { chainFail("alloc") }
    var expect = 1
    for d in stride(from: shape.count - 1, through: 0, by: -1) {
        guard arr.strides[d].intValue == expect else { chainFail("non-contiguous allocation \(shape)") }
        expect *= shape[d]
    }
    arr.withUnsafeMutableBytes { dst, _ in
        var s = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: src.baseAddress!), height: 1,
                              width: vImagePixelCount(n), rowBytes: n * 4)
        var d = vImage_Buffer(data: dst.baseAddress!, height: 1, width: vImagePixelCount(n), rowBytes: n * 2)
        let e = vImageConvert_PlanarFtoPlanar16F(&s, &d, vImage_Flags(kvImageNoFlags))
        if e != kvImageNoError { chainFail("vImage f32->f16 \(e)") }
    }
    return arr
}

func f16From(_ src: [Float], _ shape: [Int]) -> MLMultiArray { src.withUnsafeBufferPointer { f16From($0, shape) } }

func zerosF16(_ shape: [Int]) -> MLMultiArray {
    guard let arr = try? MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16) else { chainFail("alloc") }
    arr.withUnsafeMutableBytes { p, _ in memset(p.baseAddress!, 0, p.count) }
    return arr
}

/// Float16/Float32 MLMultiArray -> float32 row-major array, honouring strides (same logic as writeF32).
func toF32(_ arr: MLMultiArray) -> [Float] {
    let shape = arr.shape.map { $0.intValue }, strides = arr.strides.map { $0.intValue }
    let rank = shape.count, n = shape.reduce(1, *), last = shape[rank - 1], ls = strides[rank - 1]
    var out = [Float](repeating: 0, count: n)
    let rows = n / last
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
                        if e != kvImageNoError { chainFail("vImage f16->f32 \(e)") }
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
    return out
}

func loadModel(_ path: String, _ cfg: MLModelConfiguration) -> (MLModel, Double) {
    let t = Date()
    do { return (try MLModel(contentsOf: URL(fileURLWithPath: path), configuration: cfg), ms(t)) }
    catch { chainFail("load \(path): \(error)") }
}

func predict(_ m: MLModel, _ feats: [String: MLFeatureValue], _ what: String) -> MLFeatureProvider {
    do { return try m.prediction(from: try MLDictionaryFeatureProvider(dictionary: feats)) }
    catch { chainFail("predict \(what): \(error)") }
}

func outArray(_ r: MLFeatureProvider, _ name: String, _ what: String) -> MLMultiArray {
    guard let a = r.featureValue(for: name)?.multiArrayValue else { chainFail("no output \(name) from \(what)") }
    return a
}

/// 30 blocks with the chain-mode policy: load, predict, release; Float16 output fed straight into the next block;
/// optional prefetch of block i+1 during block i (at most two blocks resident).
func runBlocks(_ stage: String, _ featsIn: [String: MLFeatureValue], _ nBlocks: Int, _ prefetch: Bool,
               _ cfg: MLModelConfiguration) -> (MLMultiArray, [[String: Double]], Double) {
    var feats = featsIn
    func load(_ i: Int) -> Box {
        let b = Box(), t = Date()
        let u = URL(fileURLWithPath: String(format: "%@/Block%02d.mlmodelc", stage, i))
        do { b.model = try MLModel(contentsOf: u, configuration: cfg) } catch { b.err = "\(error)" }
        b.ms = Date().timeIntervalSince(t) * 1000
        return b
    }
    var per: [[String: Double]] = []
    var waitSum = 0.0
    var pending: (Int, DispatchSemaphore, Box)? = nil
    let q = DispatchQueue(label: "prefetch-gen", qos: .userInitiated)
    var last: MLMultiArray? = nil
    for i in 0..<nBlocks {
        autoreleasepool {
            var cur: Box
            var w = 0.0
            if let (pi, sem, box) = pending, pi == i {
                let tw = Date()
                sem.wait()
                w = ms(tw)
                waitSum += w
                pending = nil
                cur = box
            } else {
                cur = load(i)
            }
            if let e = cur.err { chainFail("load Block\(i): \(e)") }
            if prefetch && i + 1 < nBlocks {
                let sem = DispatchSemaphore(value: 0), box = Box(), nxt = i + 1
                pending = (nxt, sem, box)
                q.async {
                    let b = load(nxt)
                    box.model = b.model; box.ms = b.ms; box.err = b.err
                    sem.signal()
                }
            }
            let tp = Date()
            let res = predict(cur.model!, feats, "Block\(i)")
            let pm = ms(tp)
            let outName = cur.model!.modelDescription.outputDescriptionsByName.keys.first!
            let out = outArray(res, outName, "Block\(i)")
            cur.model = nil                                         // release block i
            per.append(["block": Double(i), "load_ms": r1(cur.ms), "predict_ms": r1(pm), "prefetch_wait_ms": r1(w)])
            progressHook?(String(format: "block %02d load_ms %.0f predict_ms %.0f wait_ms %.0f", i, cur.ms, pm, w))
            feats["hidden"] = MLFeatureValue(multiArray: out)
            last = out
        }
    }
    return (last!, per, waitSum)
}

/// Decoder over all latent frames. x0: float32 [21,48,30,52]. Writes uint8 RGB frames (first `trim` dropped).
func runDecoder(_ path: String, _ x0: [Float], _ cfg: MLModelConfiguration, _ frameBuf: UnsafeMutablePointer<UInt8>,
                _ nOut: Int) -> [String: Any] {
    let tAll = Date()
    let (dec, loadMs) = loadModel(path, cfg)
    let ins = dec.modelDescription.inputDescriptionsByName
    guard let latShape = ins["lat"]?.multiArrayConstraint?.shape.map({ $0.intValue }) else { chainFail("decoder: no lat input") }
    let K = latShape[0], C = latShape[1], h = latShape[2], w = latShape[3]
    let frameLen = C * h * w, T = x0.count / frameLen
    guard T % K == 0 else { chainFail("decoder: \(T) latent frames not divisible by chunk \(K)") }
    var mems: [String: MLFeatureValue] = [:]
    for (name, d) in ins where name.hasPrefix("mem_") {
        mems[name] = MLFeatureValue(multiArray: zerosF16(d.multiArrayConstraint!.shape.map { $0.intValue }))
    }
    let trim = 3
    var predMs: [Double] = [], prepSum = 0.0, convSum = 0.0, written = 0, nonfinite = 0
    var g = 0
    for c in 0..<(T / K) {
        autoreleasepool {
            let tq = Date()
            var feats = mems
            x0.withUnsafeBufferPointer { p in
                feats["lat"] = MLFeatureValue(multiArray: f16From(UnsafeBufferPointer(rebasing: p[(c * K * frameLen)..<((c + 1) * K * frameLen)]),
                                                                  latShape))
            }
            prepSum += ms(tq)
            let tp = Date()
            let res = predict(dec, feats, "decoder chunk \(c)")
            predMs.append(ms(tp))
            let tc = Date()
            for name in mems.keys {
                mems[name] = MLFeatureValue(multiArray: outArray(res, name.replacingOccurrences(of: "mem_", with: "mem_out_"), "decoder"))
            }
            let fr = outArray(res, "frames", "decoder")
            let shape = fr.shape.map { $0.intValue }, st = fr.strides.map { $0.intValue }
            let (F, H, W) = (shape[0], shape[2], shape[3])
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
                                    var d = vImage_Buffer(data: rb.baseAddress!, height: 1, width: vImagePixelCount(W), rowBytes: W * 4)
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
                        written += 1
                    }
                }
            }
            g += F
            convSum += ms(tc)
        }
    }
    let total = ms(tAll)
    let ps = predMs.reduce(0, +)
    say(String(format: "decoder: %d calls (chunk %d), load %.0f ms, predict sum %.0f ms (median %.1f), input prep %.0f ms, frame convert %.0f ms, total %.0f ms, frames %d, nonfinite %d",
               predMs.count, K, loadMs, ps, predMs.sorted()[predMs.count / 2], prepSum, convSum, total, written, nonfinite))
    return ["model": path, "chunk_latent_frames": K, "calls": predMs.count, "load_ms": r1(loadMs),
            "per_call_predict_ms": predMs.map { r1($0) }, "predict_sum_ms": r1(ps),
            "predict_median_ms": r1(predMs.sorted()[predMs.count / 2]), "input_prep_ms": r1(prepSum),
            "frame_convert_ms": r1(convSum), "total_ms": r1(total), "frames_written": written,
            "nonfinite_values": nonfinite, "trimmed_first_frames": trim]
}

func writeJSON(_ obj: [String: Any], _ path: String) {
    guard let d = try? JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys]) else {
        chainFail("json \(path)")
    }
    FileManager.default.createFile(atPath: path, contents: d)
}

func writeFrames(_ buf: UnsafeMutablePointer<UInt8>, _ n: Int, _ path: String) -> Double {
    let t = Date()
    let d = Data(bytesNoCopy: buf, count: n, deallocator: .none)
    guard FileManager.default.createFile(atPath: path, contents: d) else { chainFail("write \(path)") }
    return ms(t)
}

let NF = 81, FH = 480, FW = 832, LATN = 21 * 48 * 30 * 52

func runGenerate(_ args: [String], decodeOnly: Bool) {
    let t0 = Date()
    let pstart = processStartDate()
    func opt(_ k: String) -> String? { args.firstIndex(of: k).map { args[$0 + 1] } }
    let stage = opt(decodeOnly ? "--decode" : "--generate")!
    guard let outDir = opt("--out") else { chainFail("--out DIR required") }
    try? FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
    let decPath = opt("--decoder") ?? "\(stage)/TaeDecoder.mlmodelc"
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .cpuAndNeuralEngine
    var tim: [String: Any] = ["mode": decodeOnly ? "decode" : "generate", "stage": stage, "compute_units": "cpuAndNeuralEngine"]
    let frameBytes = NF * FH * FW * 3
    let frameBuf = UnsafeMutablePointer<UInt8>.allocate(capacity: frameBytes)
    defer { frameBuf.deallocate() }
    memset(frameBuf, 0, frameBytes)
    var x0: [Float] = []
    if decodeOnly {
        guard let lat = opt("--latent") else { chainFail("--latent FILE required") }
        x0 = readFloats(lat, LATN)
        tim["latent"] = lat
    } else {
        guard let inDir = opt("--inputs") else { chainFail("--inputs DIR required") }
        // phase 4: --token-ids FILE runs the umT5 encoder stages first (text length = number of ids)
        let tokIds = opt("--token-ids")
        var tokCount = 0
        if let t = tokIds, let d = FileManager.default.contents(atPath: t) { tokCount = d.count / 4 }
        guard let L = tokIds != nil ? tokCount : opt("--text-len").flatMap({ Int($0) }) else { chainFail("--text-len L required") }
        if tokIds != nil, let tl = opt("--text-len").flatMap({ Int($0) }), tl != L { chainFail("--text-len \(tl) != \(L) token ids") }
        let nSteps = opt("--steps").map { Int($0)! } ?? 3
        let prefetch = args.contains("--prefetch"), dumpLat = args.contains("--dump-latents")
        // debug options (diagnostics only): --first-step S starts at step S (noise_init.bin = that step's input x);
        // --text-f32 FILE bypasses TextProj with a ready [256,3072] float32 compact text
        let firstStep = opt("--first-step").map { Int($0)! } ?? 1
        let textF32 = opt("--text-f32")
        tim["prefetch"] = prefetch; tim["text_len"] = L; tim["steps_requested"] = nSteps; tim["inputs"] = inDir
        tim["first_step"] = firstStep
        if let t = textF32 { tim["text_f32_bypass"] = t }
        // ---- constants + sampler
        var tc = Date()
        guard let sj = FileManager.default.contents(atPath: "\(stage)/sampler.json"),
              let so = try? JSONSerialization.jsonObject(with: sj) as? [String: Any],
              let tsteps = so["timesteps"] as? [Int], let sigmas = so["sigmas"] as? [Double] else { chainFail("sampler.json") }
        guard nSteps >= 1 && nSteps <= tsteps.count else { chainFail("--steps \(nSteps)") }
        let ropeCos = f16From(readFloats("\(stage)/rope_cos.bin", 8190 * 128), [8190, 128])
        let ropeSin = f16From(readFloats("\(stage)/rope_sin.bin", 8190 * 128), [8190, 128])
        var mods: [MLMultiArray] = [], heads: [MLMultiArray] = []
        for s in 0..<nSteps {
            mods.append(f16From(readFloats("\(stage)/mod_t\(tsteps[s]).bin", 6 * 3072), [1, 6, 3072]))
            heads.append(f16From(readFloats("\(stage)/head_t\(tsteps[s]).bin", 2 * 3072), [1, 2, 3072]))
        }
        var x = readFloats("\(inDir)/noise_init.bin", LATN)
        var noises: [[Float]] = []
        for s in 1..<nSteps { noises.append(s >= firstStep ? readFloats("\(inDir)/noise_\(s).bin", LATN) : []) }
        var textEmb: [Float]
        var textBias: MLMultiArray
        if let t = tokIds {
            let enc = runT5Encoder(stage, t, unitsFrom(opt("--t5-units")), args.contains("--t5-prefetch"), nil)
            textEmb = enc.emb
            var tb = [Float](repeating: -1e4, count: 256)
            for i in 0..<L { tb[i] = 0 }
            tb[L] = Float(log(Double(512 - L)))
            textBias = f16From(tb, [1, 1, 1, 256])
            tim["text_encoder"] = enc.timing
            tim["token_ids"] = t
        } else {
            textEmb = readFloats("\(inDir)/text_emb.bin", 256 * 4096)
            textBias = f16From(readFloats("\(inDir)/text_bias.bin", 256), [1, 1, 1, 256])
        }
        tim["inputs_and_constants_read_ms"] = r1(ms(tc))
        // ---- text projection
        tc = Date()
        var textArr: MLMultiArray? = nil
        var tp: [String: Any] = [:]
        if let tf = textF32 {
            textArr = f16From(readFloats(tf, 256 * 3072), [1, 256, 3072])
            tp = ["bypassed_with": tf]
        } else { autoreleasepool {
            let (m, lm) = loadModel("\(stage)/TextProj.mlmodelc", cfg)
            let ti = Date()
            let inp = MLFeatureValue(multiArray: f16From(textEmb, [1, 256, 4096]))
            let im = ms(ti)
            let tq = Date()
            let r = predict(m, ["text_emb": inp], "TextProj")
            let pm = ms(tq)
            let tz = Date()
            var t32 = toF32(outArray(r, "text", "TextProj"))
            for i in ((L + 1) * 3072)..<(256 * 3072) { t32[i] = 0 }      // rows > L (row L = pad row stays)
            textArr = f16From(t32, [1, 256, 3072])
            tp = ["load_ms": r1(lm), "input_f16_ms": r1(im), "predict_ms": r1(pm), "zero_rows_and_f16_ms": r1(ms(tz))]
        } }
        tp["total_ms"] = r1(ms(tc))
        tim["text_projection"] = tp
        say(String(format: "text projection %.0f ms (L = %d)", ms(tc), L))
        // ---- small models resident for the whole run
        tc = Date()
        let (patch, plm) = loadModel("\(stage)/PatchEmbed.mlmodelc", cfg)
        let (head, hlm) = loadModel("\(stage)/Head.mlmodelc", cfg)
        tim["small_models_load_ms"] = ["PatchEmbed": r1(plm), "Head": r1(hlm), "total": r1(ms(tc))]
        var steps: [[String: Any]] = []
        let shared: [String: MLFeatureValue] = ["text": MLFeatureValue(multiArray: textArr!),
                                                 "text_bias": MLFeatureValue(multiArray: textBias),
                                                 "rope_cos": MLFeatureValue(multiArray: ropeCos),
                                                 "rope_sin": MLFeatureValue(multiArray: ropeSin)]
        for s in (firstStep - 1)..<nSteps {
            let ts = Date()
            var rec: [String: Any] = ["step": s + 1, "t": tsteps[s], "sigma": sigmas[s]]
            autoreleasepool {
                // patch embed
                var tq = Date()
                let xin = MLFeatureValue(multiArray: f16From(x, [21, 48, 30, 52]))
                let pin = ms(tq)
                tq = Date()
                let hp = outArray(predict(patch, ["latent": xin], "PatchEmbed"), "hidden", "PatchEmbed")
                rec["patch_embed_ms"] = ["input_f16": r1(pin), "predict": r1(ms(tq))]
                // blocks
                var feats = shared
                feats["mod"] = MLFeatureValue(multiArray: mods[s])
                feats["hidden"] = MLFeatureValue(multiArray: hp)
                tq = Date()
                let (hout, per, wait) = runBlocks(stage, feats, 30, prefetch, cfg)
                let bw = ms(tq)
                let ls = per.reduce(0) { $0 + $1["load_ms"]! }, ps = per.reduce(0) { $0 + $1["predict_ms"]! }
                rec["blocks"] = ["wall_ms": r1(bw), "load_sum_ms": r1(ls), "predict_sum_ms": r1(ps),
                                 "prefetch_wait_ms": r1(wait), "per_block": per]
                // head
                tq = Date()
                let v16 = outArray(predict(head, ["hidden": MLFeatureValue(multiArray: hout), "head_mod": MLFeatureValue(multiArray: heads[s])],
                                           "Head"), "v", "Head")
                let hm = ms(tq)
                tq = Date()
                let v = toF32(v16)
                let vconv = ms(tq)
                rec["head_ms"] = ["predict": r1(hm), "output_to_f32": r1(vconv)]
                // sampler arithmetic (float32, CPU)
                tq = Date()
                let sg = Float(sigmas[s])
                var xs = [Float](repeating: 0, count: LATN)
                for i in 0..<LATN { xs[i] = x[i] - sg * v[i] }
                x0 = xs
                if s + 1 < nSteps {
                    let sn = Float(sigmas[s + 1]), a = 1 - sn
                    let nz = noises[s]
                    for i in 0..<LATN { x[i] = a * x0[i] + sn * nz[i] }
                }
                rec["cpu_arith_ms"] = r1(ms(tq))
                if dumpLat {
                    tq = Date()
                    writeFloats(x0, "\(outDir)/x0_step\(s + 1).bin")
                    rec["dump_ms"] = r1(ms(tq))
                }
                var nf = 0
                for vv in x0 where !vv.isFinite { nf += 1 }
                rec["x0_nonfinite"] = nf
                say(String(format: "step %d t=%d sigma=%.6f: blocks wall %.0f ms (load %.0f, predict %.0f, wait %.0f), head %.0f ms, rss_peak %.0f MB",
                           s + 1, tsteps[s], sigmas[s], bw, ls, ps, wait, hm, rssMB()))
            }
            rec["step_wall_ms"] = r1(ms(ts))
            steps.append(rec)
        }
        tim["steps"] = steps
        let tw = Date()
        writeFloats(x0, "\(outDir)/x0_final.bin")
        tim["x0_final_write_ms"] = r1(ms(tw))
        if args.contains("--no-decode") {
            tim["decoder"] = "skipped"
        }
    }
    if !args.contains("--no-decode") || decodeOnly {
        tim["decoder"] = runDecoder(decPath, x0, cfg, frameBuf, NF)
        let wm = writeFrames(frameBuf, frameBytes, "\(outDir)/frames_u8.rgb")
        tim["frames_file_write_ms"] = r1(wm)
        tim["frames_file"] = ["path": "\(outDir)/frames_u8.rgb", "frames": NF, "height": FH, "width": FW, "layout": "T,H,W,RGB uint8"]
    }
    tim["total_wall_s_from_main"] = (ms(t0) / 10).rounded() / 100
    if let p = pstart { tim["total_wall_s_from_process_start"] = (Date().timeIntervalSince(p) * 100).rounded() / 100 }
    tim["peak_rss_mb"] = r1(rssMB())
    writeJSON(tim, "\(outDir)/timing.json")
    say(String(format: "TOTAL wall %.2f s from process start, peak_rss_mb %.0f", (pstart.map { Date().timeIntervalSince($0) } ?? -1), rssMB()))
}

// ---------------------------------------------------------------- multi-case mode (phase 4, umT5 stages)
// wan_probe_run --multi MODEL.mlmodelc --cases FILE [--units ane|cpu|gpu|all] [--repeat N] [--no-plan]
//   Loads MODEL once (timed), then for every line "INDIR OUTDIR" of FILE: reads INDIR/<input>.bin (float32
//   row-major; converted to the input's declared dtype), predicts once (timed; the first case additionally gets
//   N-1 extra timed repeats), writes EVERY output as OUTDIR/<output name>.bin (float32 row-major). Then prints
//   the MLComputePlan placement like the single-model mode. --units: ane = .cpuAndNeuralEngine (default),
//   cpu = .cpuOnly, gpu = .cpuAndGPU, all = .all.
func unitsFrom(_ s: String?) -> MLComputeUnits {
    switch s ?? "ane" {
    case "cpu": return .cpuOnly
    case "gpu": return .cpuAndGPU
    case "all": return .all
    default: return .cpuAndNeuralEngine
    }
}

func printPlan(_ url: URL, _ cfg: MLModelConfiguration) async throws {
    let t = Date()
    let plan = try await MLComputePlan.load(contentsOf: url, configuration: cfg)
    guard case .program(let program) = plan.modelStructure, let main = program.functions["main"] else {
        say("not an ML program"); return
    }
    var countBy: [String: Int] = [:], costBy: [String: Double] = [:], nonANE: [String: [String: Int]] = [:]
    func walk(_ block: MLModelStructure.Program.Block) {
        for op in block.operations {
            for b in op.blocks { walk(b) }
            if op.operatorName.hasPrefix("const") { continue }
            guard let usage = plan.deviceUsage(for: op) else { continue }
            let dev = devName(usage.preferred)
            countBy[dev, default: 0] += 1
            costBy[dev, default: 0] += plan.estimatedCost(of: op)?.weight ?? 0
            if dev != "ANE" { nonANE[dev, default: [:]][op.operatorName, default: 0] += 1 }
        }
    }
    walk(main.block)
    let total = countBy.values.reduce(0, +)
    say(String(format: "  plan load %.1fs, ops total \(total)", Date().timeIntervalSince(t)))
    for dev in ["ANE", "GPU", "CPU", "none"] where countBy[dev] != nil {
        say(String(format: "  %-4@ ops=%4d (%5.1f%%)  est.cost=%5.1f%%", dev as NSString, countBy[dev]!,
                   100.0 * Double(countBy[dev]!) / Double(total), 100.0 * (costBy[dev] ?? 0)))
    }
    for (dev, ops) in nonANE.sorted(by: { $0.key < $1.key }) {
        say("  on \(dev): " + ops.sorted { $0.value > $1.value }.map { "\($0.key)x\($0.value)" }.joined(separator: ", "))
    }
}

func runMulti(_ args: [String]) {
    func opt(_ k: String) -> String? { args.firstIndex(of: k).map { args[$0 + 1] } }
    let url = URL(fileURLWithPath: opt("--multi")!)
    guard let casesFile = opt("--cases"), let txt = try? String(contentsOfFile: casesFile, encoding: .utf8) else {
        chainFail("--cases FILE required")
    }
    let repeatN = opt("--repeat").map { Int($0)! } ?? 1
    let cfg = MLModelConfiguration()
    cfg.computeUnits = unitsFrom(opt("--units"))
    say("multi: \(url.path) units=\(opt("--units") ?? "ane")")
    let sem = DispatchSemaphore(value: 0)
    Task {
        defer { sem.signal() }
        do {
            let t = Date()
            var model: MLModel? = try MLModel(contentsOf: url, configuration: cfg)
            say(String(format: "  first load %.2fs  peakRSS %.0f MB", Date().timeIntervalSince(t), rssMB()))
            let ins = model!.modelDescription.inputDescriptionsByName
            let outNames = model!.modelDescription.outputDescriptionsByName.keys.sorted()
            var k = 0
            for line in txt.split(separator: "\n") {
                let parts = line.split(separator: " ").map(String.init)
                if parts.count < 2 { continue }
                let (inDir, outDir) = (parts[0], parts[1])
                try? FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
                try autoreleasepool {
                    var feats: [String: MLFeatureValue] = [:]
                    for (name, desc) in ins {
                        let c = desc.multiArrayConstraint!
                        if c.dataType == .float16 {
                            feats[name] = MLFeatureValue(multiArray: loadF16("\(inDir)/\(name).bin", c.shape))
                        } else {
                            let arr = try MLMultiArray(shape: c.shape, dataType: .float32)
                            guard let data = FileManager.default.contents(atPath: "\(inDir)/\(name).bin"),
                                  data.count == arr.count * 4 else { chainFail("input \(inDir)/\(name).bin") }
                            arr.withUnsafeMutableBytes { p, _ in _ = data.copyBytes(to: p) }
                            feats[name] = MLFeatureValue(multiArray: arr)
                        }
                    }
                    let prov = try MLDictionaryFeatureProvider(dictionary: feats)
                    var times: [Double] = []
                    var res: MLFeatureProvider? = nil
                    for _ in 0..<(k == 0 ? max(1, repeatN) : 1) {
                        let tp = Date()
                        res = try model!.prediction(from: prov)
                        times.append(Date().timeIntervalSince(tp) * 1000)
                    }
                    for o in outNames {
                        guard let a = res!.featureValue(for: o)?.multiArrayValue else { chainFail("no output \(o)") }
                        _ = writeF32(a, "\(outDir)/\(o).bin")
                    }
                    say("  case \(k) predict_ms " + times.map { String(format: "%.1f", $0) }.joined(separator: ",") +
                        String(format: " rss_peak_mb %.0f  %@", rssMB(), inDir))
                }
                k += 1
            }
            model = nil
            if !args.contains("--no-plan") { try await printPlan(url, cfg) }
            say(String(format: "  final peakRSS %.0f MB", rssMB()))
        } catch {
            say("ERROR: \(error)")
        }
    }
    sem.wait()
}

// ---------------------------------------------------------------- single-model mode (optional --units, default ane)
func runSingle(_ args: [String]) {
    let url = URL(fileURLWithPath: args[1])
    func opt(_ k: String) -> String? { args.firstIndex(of: k).map { args[$0 + 1] } }
    let predictN = opt("--predict").map { Int($0)! } ?? 5
    let inDir = opt("--inputs")
    let outFile = opt("--out")

    let config = MLModelConfiguration()
    config.computeUnits = unitsFrom(opt("--units"))

    func writeOutput(_ arr: MLMultiArray, _ path: String) {
        let shape = arr.shape.map { $0.intValue }, strides = arr.strides.map { $0.intValue }
        let n = shape.reduce(1, *)
        var out = [Float](repeating: 0, count: n)
        let rank = shape.count
        var idx = [Int](repeating: 0, count: rank)
        let f16 = arr.dataType == .float16
        let p32 = arr.dataPointer.assumingMemoryBound(to: Float.self)
        let p16 = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        let last = shape[rank - 1], lastStride = strides[rank - 1]
        var o = 0
        while o < n {
            var base = 0
            for d in 0..<(rank - 1) { base += idx[d] * strides[d] }
            for j in 0..<last { out[o + j] = f16 ? Float(p16[base + j * lastStride]) : p32[base + j * lastStride] }
            o += last
            var d = rank - 2
            while d >= 0 { idx[d] += 1; if idx[d] < shape[d] { break }; idx[d] = 0; d -= 1 }
        }
        out.withUnsafeBufferPointer { FileManager.default.createFile(atPath: path, contents: Data(buffer: $0)) }
        say("  wrote \(path) dtype=\(f16 ? "fp16" : "fp32") shape=\(shape) strides=\(strides)")
    }

    let sem = DispatchSemaphore(value: 0)
    Task {
        defer { sem.signal() }
        do {
            say("model: \(url.path)")
            var t = Date()
            var model: MLModel? = try MLModel(contentsOf: url, configuration: config)
            say(String(format: "  first load %.2fs  peakRSS %.0f MB", Date().timeIntervalSince(t), rssMB()))
            var feats: [String: MLFeatureValue] = [:]
            for (name, desc) in model!.modelDescription.inputDescriptionsByName {
                let shape = desc.multiArrayConstraint!.shape
                let arr = try MLMultiArray(shape: shape, dataType: .float32)
                let p = arr.dataPointer.assumingMemoryBound(to: Float.self)
                if let dir = inDir, let data = FileManager.default.contents(atPath: "\(dir)/\(name).bin") {
                    precondition(data.count == arr.count * 4, "size mismatch for \(name)")
                    data.withUnsafeBytes { raw in
                        let src = raw.bindMemory(to: Float.self)
                        for i in 0..<arr.count { p[i] = src[i] }
                    }
                    say("  input \(name) \(shape) from file")
                } else {
                    for i in 0..<arr.count { p[i] = Float.random(in: -1...1) }
                    say("  input \(name) \(shape) random")
                }
                feats[name] = MLFeatureValue(multiArray: arr)
            }
            let input = try MLDictionaryFeatureProvider(dictionary: feats)
            t = Date()
            let first = try await model!.prediction(from: input)
            say(String(format: "  warm-up prediction %.1f ms", Date().timeIntervalSince(t) * 1000))
            if let f = outFile, let name = model!.modelDescription.outputDescriptionsByName.keys.first,
               let arr = first.featureValue(for: name)?.multiArrayValue {
                writeOutput(arr, f)
            }
            var ms: [Double] = []
            for _ in 0..<predictN {
                let tp = Date()
                _ = try await model!.prediction(from: input)
                ms.append(Date().timeIntervalSince(tp) * 1000)
            }
            if !ms.isEmpty {
                let s = ms.sorted()
                say("  predict runs ms: " + ms.map { String(format: "%.1f", $0) }.joined(separator: ", "))
                say(String(format: "  predict median %.1f ms over %d  peakRSS %.0f MB", s[s.count / 2], ms.count, rssMB()))
            }
            model = nil
            t = Date()
            model = try MLModel(contentsOf: url, configuration: config)
            say(String(format: "  second load %.2fs", Date().timeIntervalSince(t)))
            model = nil

            t = Date()
            let plan = try await MLComputePlan.load(contentsOf: url, configuration: config)
            guard case .program(let program) = plan.modelStructure,
                  let main = program.functions["main"] else { say("not an ML program"); return }
            var countBy: [String: Int] = [:]
            var costBy: [String: Double] = [:]
            var nonANE: [String: [String: Int]] = [:]
            func walk(_ block: MLModelStructure.Program.Block) {
                for op in block.operations {
                    for b in op.blocks { walk(b) }
                    if op.operatorName.hasPrefix("const") { continue }
                    guard let usage = plan.deviceUsage(for: op) else { continue }
                    let dev = devName(usage.preferred)
                    countBy[dev, default: 0] += 1
                    costBy[dev, default: 0] += plan.estimatedCost(of: op)?.weight ?? 0
                    if dev != "ANE" { nonANE[dev, default: [:]][op.operatorName, default: 0] += 1 }
                }
            }
            walk(main.block)
            let total = countBy.values.reduce(0, +)
            say(String(format: "  plan load %.1fs, ops total \(total)", Date().timeIntervalSince(t)))
            for dev in ["ANE", "GPU", "CPU", "none"] where countBy[dev] != nil {
                say(String(format: "  %-4@ ops=%4d (%5.1f%%)  est.cost=%5.1f%%", dev as NSString, countBy[dev]!,
                           100.0 * Double(countBy[dev]!) / Double(total), 100.0 * (costBy[dev] ?? 0)))
            }
            for (dev, ops) in nonANE.sorted(by: { $0.key < $1.key }) {
                say("  on \(dev): " + ops.sorted { $0.value > $1.value }.map { "\($0.key)x\($0.value)" }.joined(separator: ", "))
            }
            say(String(format: "  final peakRSS %.0f MB", rssMB()))
        } catch {
            say("ERROR: \(error)")
        }
    }
    sem.wait()
}

// ---------------------------------------------------------------- command-line entry (macOS)
// The iOS probe app compiles this file too and calls the run* functions directly (ANEProbe/WanMode.swift), so the
// file must not contain top-level statements: build it with -parse-as-library (see the top of the file).
#if os(macOS)
@main
struct WanProbeRun {
    static func main() {
        let a = CommandLine.arguments
        if a.count > 1 && a[1] == "--t5" { runT5(a); exit(0) }
        if a.count > 1 && (a[1] == "--generate" || a[1] == "--decode") { runGenerate(a, decodeOnly: a[1] == "--decode"); exit(0) }
        if a.count > 1 && a[1] == "--chain" { runChain(a); exit(0) }
        if a.count > 1 && a[1] == "--multi" { runMulti(a); exit(0) }
        runSingle(a)
    }
}
#endif
