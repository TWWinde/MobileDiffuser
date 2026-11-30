// Usage: run_io_probe <model.mlmodelc> <io_dir> <tag> [N]
// env UNITS=ane|cpu|gpu (default ane = cpuAndNeuralEngine)
// Loads raw float32 inputs <io_dir>/in_<name>.bin (shapes from the model description), times
// MLModel load, runs 1 warm-up + N predictions (reports median/min/mean ms and peak RSS), and
// writes each output as float32 to <io_dir>/<tag>_<name>.bin.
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

let args = CommandLine.arguments
let url = URL(fileURLWithPath: args[1])
let io = URL(fileURLWithPath: args[2])
let tag = args[3]
let n = args.count > 4 ? Int(args[4])! : 10
let units = ProcessInfo.processInfo.environment["UNITS"] ?? "ane"
let config = MLModelConfiguration()
switch units {
case "cpu": config.computeUnits = .cpuOnly
case "gpu": config.computeUnits = .cpuAndGPU
default: config.computeUnits = .cpuAndNeuralEngine
}

let sem = DispatchSemaphore(value: 0)
Task {
    defer { sem.signal() }
    do {
        let tl = Date()
        let model = try MLModel(contentsOf: url, configuration: config)
        print(String(format: "[%@] load %.2fs  peakRSS %.0f MB", units, Date().timeIntervalSince(tl), rssMB()))
        var feats: [String: MLFeatureValue] = [:]
        for (name, desc) in model.modelDescription.inputDescriptionsByName {
            let shape = desc.multiArrayConstraint!.shape
            let arr = try MLMultiArray(shape: shape, dataType: .float32)
            let data = try Data(contentsOf: io.appendingPathComponent("in_\(name).bin"))
            precondition(data.count == arr.count * 4, "size mismatch for \(name): \(data.count) vs \(arr.count * 4)")
            data.withUnsafeBytes { src in
                arr.dataPointer.copyMemory(from: src.baseAddress!, byteCount: data.count)
            }
            feats[name] = MLFeatureValue(multiArray: arr)
        }
        let input = try MLDictionaryFeatureProvider(dictionary: feats)
        let tw = Date()
        var out = try await model.prediction(from: input)   // warm-up
        print(String(format: "[%@] first predict %.1f ms", units, Date().timeIntervalSince(tw) * 1000))
        var times: [Double] = []
        for _ in 0..<n {
            let t = Date()
            out = try await model.prediction(from: input)
            times.append(Date().timeIntervalSince(t) * 1000)
        }
        let s = times.sorted()
        let med = s.count % 2 == 1 ? s[s.count / 2] : (s[s.count / 2 - 1] + s[s.count / 2]) / 2
        print(String(format: "[%@] predict median %.1f ms  min %.1f  mean %.1f  max %.1f  (n=%d)  peakRSS %.0f MB",
                     units, med, s.first!, times.reduce(0, +) / Double(n), s.last!, n, rssMB()))
        for name in out.featureNames {
            guard let ma = out.featureValue(for: name)?.multiArrayValue else { continue }
            let sa = MLShapedArray<Float>(converting: ma)
            let d = sa.withUnsafeShapedBufferPointer { p, _, _ in Data(buffer: p) }
            try d.write(to: io.appendingPathComponent("\(tag)_\(name).bin"))
            print("[\(units)] wrote \(tag)_\(name).bin shape \(ma.shape) dtype \(ma.dataType.rawValue)")
        }
    } catch {
        print("ERROR: \(error)")
    }
}
sem.wait()
