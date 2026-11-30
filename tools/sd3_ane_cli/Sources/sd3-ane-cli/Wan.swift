import CoreML
import Foundation
import StableDiffusion

// Wan2.2 TI2V-5B text-to-video (see Wan22Pipeline).
//
//   sd3-ane-cli --wan 1 --resources <coreml_wan22_5b_480x832_81f> --prompt "..." [--seed 42] [--noise-dir DIR]
//               [--token-ids ids.i32] [--dump-dir DIR] [--out video.mp4] [--stop-after text] [--prefetch 0]
//     --noise-dir DIR: noise_init.bin, noise_1.bin, noise_2.bin (float32 [21,48,30,52]) instead of seed noise
//     --token-ids FILE: int32 ids (with </s>) instead of tokenising --prompt
//     --stop-after text: run the text encoder only (writes DIR/ids.i32 + DIR/text_emb.bin when --dump-dir is given)
//   sd3-ane-cli --wan 1 --tokenize FILE [--resources DIR | --tokenizer tokenizer.json] [--max-length N]
//               [--tok-out FILE] [--dump-scores FILE]
//     FILE: one JSON string literal per line (JSON lines, so texts may contain newlines); prints one JSON array
//     of ids (with </s>) per input line. --max-length N applies HF truncation (truncation=True, max_length=N).
//   sd3-ane-cli --wan 1 --seed-noise SEED --out DIR
//     writes the seed-based noise (noise_init.bin, noise_1.bin, noise_2.bin) without running any model.

func wanLog(_ s: String) {
    print("[Wan] \(s)")
    fflush(stdout)
}

func readF32File(_ path: String, _ n: Int) throws -> [Float] {
    let d = try Data(contentsOf: URL(fileURLWithPath: path))
    guard d.count == n * 4 else { throw NSError(domain: "wan", code: 1, userInfo: [NSLocalizedDescriptionKey: "\(path): \(d.count) bytes, want \(n * 4)"]) }
    var a = [Float](repeating: 0, count: n)
    _ = a.withUnsafeMutableBytes { d.copyBytes(to: $0) }
    return a
}

func writeF32File(_ a: [Float], _ path: String) throws {
    try a.withUnsafeBufferPointer { try Data(buffer: $0).write(to: URL(fileURLWithPath: path)) }
}

func runWanCLI(_ opts: [String: String]) throws {
    // ---- seed noise only
    if let s = opts["seed-noise"], let out = opts["out"] {
        let seed = UInt32(s)!
        try FileManager.default.createDirectory(atPath: out, withIntermediateDirectories: true)
        let t = CFAbsoluteTimeGetCurrent()
        for (k, name) in ["noise_init.bin", "noise_1.bin", "noise_2.bin"].enumerated() {
            try writeF32File(Wan22Pipeline.seedNoise(seed &+ UInt32(1000 * k)), "\(out)/\(name)")
        }
        wanLog(String(format: "seed noise %u written to %@ (%.2f s)", seed, out, CFAbsoluteTimeGetCurrent() - t))
        return
    }
    // ---- tokenizer only
    if let file = opts["tokenize"] {
        let tokURL: URL
        if let t = opts["tokenizer"] { tokURL = URL(fileURLWithPath: t) } else {
            guard let r = opts["resources"], let u = Wan22Pipeline.tokenizerURL(in: URL(fileURLWithPath: r)) else {
                throw NSError(domain: "wan", code: 2, userInfo: [NSLocalizedDescriptionKey: "--tokenizer or --resources needed"])
            }
            tokURL = u
        }
        var t = CFAbsoluteTimeGetCurrent()
        let tok = try UMT5Tokenizer(tokenizerJSON: tokURL)
        let loadS = CFAbsoluteTimeGetCurrent() - t
        if let sf = opts["dump-scores"] {
            try tok.pieceScores.withUnsafeBufferPointer { try Data(buffer: $0).write(to: URL(fileURLWithPath: sf)) }
        }
        let text = try String(contentsOfFile: file, encoding: .utf8)
        let lines = text.split(separator: "\n", omittingEmptySubsequences: true)
        let maxLen = opts["max-length"].flatMap { Int($0) }
        var out = ""
        out.reserveCapacity(lines.count * 64)
        var maxMs = 0.0, nTrunc = 0
        t = CFAbsoluteTimeGetCurrent()
        for (n, line) in lines.enumerated() {
            // JSONDecoder, not JSONSerialization (which drops a leading U+FEFF)
            guard let s = try? JSONDecoder().decode(String.self, from: Data(line.utf8)) else {
                throw NSError(domain: "wan", code: 3, userInfo: [NSLocalizedDescriptionKey: "line \(n + 1) is not a JSON string"])
            }
            let t1 = CFAbsoluteTimeGetCurrent()
            let ids: [Int32]
            if let m = maxLen {
                let r = tok.encode(s, maxLength: m)
                ids = r.ids
                if r.truncated { nTrunc += 1 }
            } else {
                ids = tok.encode(s)
            }
            maxMs = max(maxMs, (CFAbsoluteTimeGetCurrent() - t1) * 1000)
            out += "[" + ids.map(String.init).joined(separator: ",") + "]\n"
        }
        let encS = CFAbsoluteTimeGetCurrent() - t
        if let o = opts["tok-out"] { try out.write(toFile: o, atomically: true, encoding: .utf8) } else { print(out, terminator: "") }
        FileHandle.standardError.write(String(format: "[Wan] tokenizer load %.3f s, %d texts in %.3f s (max %.2f ms per text), %d truncated\n",
                                              loadS, lines.count, encS, maxMs, nTrunc).data(using: .utf8)!)
        return
    }

    // ---- pipeline
    guard let resources = opts["resources"] else {
        throw NSError(domain: "wan", code: 4, userInfo: [NSLocalizedDescriptionKey: "--resources DIR required"])
    }
    let rootURL = URL(fileURLWithPath: resources)
    let missing = Wan22Pipeline.missingResources(at: rootURL)
    guard missing.isEmpty else {
        throw NSError(domain: "wan", code: 5, userInfo: [NSLocalizedDescriptionKey: "missing resources: \(missing.joined(separator: ", "))"])
    }
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .cpuAndNeuralEngine
    var t = CFAbsoluteTimeGetCurrent()
    let pipe = try Wan22Pipeline(resourcesAt: rootURL, configuration: cfg)
    wanLog(String(format: "pipeline init (tokenizer) %.2f s", CFAbsoluteTimeGetCurrent() - t))
    if opts["prefetch"] == "0" { pipe.prefetchStages = false }
    let prompt = opts["prompt"] ?? "A golden retriever runs through a field of sunflowers at sunset, cinematic lighting, slow motion, shallow depth of field."
    var ids: [Int32]? = nil
    if let f = opts["token-ids"] {
        let d = try Data(contentsOf: URL(fileURLWithPath: f))
        var a = [Int32](repeating: 0, count: d.count / 4)
        _ = a.withUnsafeMutableBytes { d.copyBytes(to: $0) }
        ids = a
    }
    let dumpDir = opts["dump-dir"]
    if let d = dumpDir { try FileManager.default.createDirectory(atPath: d, withIntermediateDirectories: true) }
    let progress: (Wan22Pipeline.Phase) -> Void = { phase in
        switch phase {
        case .encodingText(let layer, let total):
            if layer == 1 || layer == total { wanLog("text encoder layer \(layer)/\(total)") }
        case .denoising(let step, let total, let block, let blocks):
            if block == 1 { wanLog("denoising step \(step)/\(total)") }
            _ = blocks
        case .decoding:
            wanLog("decoding")
        case .stageFinished(let st):
            if st.loadSeconds > 5 {
                wanLog(String(format: "stage %@ load %.1f s (wait %.1f s) predict %.2f s", st.name, st.loadSeconds, st.waitSeconds, st.predictSeconds))
            }
        }
    }

    if opts["stop-after"] == "text" {
        let (tids, truncated) = ids.map { ($0, false) } ?? pipe.tokenize(prompt)
        wanLog("tokens \(tids.count)\(truncated ? " (truncated)" : ""): \(tids.map(String.init).joined(separator: " "))")
        t = CFAbsoluteTimeGetCurrent()
        let emb = try pipe.encodeText(tokenIds: tids, progress: progress)
        wanLog(String(format: "text encoder %.2f s (load/wait %.2f s), peak RSS %.0f MB", CFAbsoluteTimeGetCurrent() - t,
                      pipe.lastTimings.load, Wan22Pipeline.peakResidentMB()))
        if let d = dumpDir {
            try tids.withUnsafeBufferPointer { try Data(buffer: $0).write(to: URL(fileURLWithPath: "\(d)/ids.i32")) }
            try writeF32File(emb, "\(d)/text_emb.bin")
        }
        return
    }

    var noise: [[Float]]? = nil
    if let nd = opts["noise-dir"] {
        noise = try ["noise_init.bin", "noise_1.bin", "noise_2.bin"].map { try readF32File("\(nd)/\($0)", Wan22Pipeline.latentCount) }
    }
    let seed = UInt32(opts["seed"] ?? "42")!
    wanLog("prompt: \(prompt)")
    wanLog(noise != nil ? "noise: injected from \(opts["noise-dir"]!)" : "noise: seed \(seed)")
    t = CFAbsoluteTimeGetCurrent()
    let video = try pipe.generate(prompt: prompt, seed: seed, noise: noise, tokenIds: ids,
                                  dumpDirectory: dumpDir.map { URL(fileURLWithPath: $0) }, progress: progress)
    let tm = pipe.lastTimings
    wanLog("tokens \(video.tokenIds.count)\(video.truncated ? " (truncated to \(Wan22Pipeline.maxTokens))" : "")")
    wanLog(String(format: "total %.1f s: text %.2f s, steps %@ s, denoise %.1f s, decode %.2f s (model load/wait %.1f s), peak RSS %.0f MB",
                  CFAbsoluteTimeGetCurrent() - t, tm.text, tm.steps.map { String(format: "%.1f", $0) }.joined(separator: "/"),
                  tm.denoise, tm.decode, tm.load, Wan22Pipeline.peakResidentMB()))
    if let o = opts["out"] {
        let tw = CFAbsoluteTimeGetCurrent()
        try MP4VideoWriter.write(rgbFrames: video.frames, frameCount: video.frameCount, width: video.width,
                                 height: video.height, fps: Wan22Pipeline.fps, to: URL(fileURLWithPath: o))
        wanLog(String(format: "wrote %@ (%.2f s)", o, CFAbsoluteTimeGetCurrent() - tw))
    }
}
