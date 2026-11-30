// Wan2.2 TI2V-5B / umT5 modes for ANEProbe: runs the code of the Mac runner (../scripts/wan_probe_run.swift, compiled
// into this target as well) on the phone.
//
//   ANEProbe --wan <arguments exactly as for wan_probe_run>
//     --t5 STAGE --token-ids FILE --out DIR ...      umT5 encoder
//     --generate STAGE --inputs DIR --out DIR ...    text / embeddings -> frames
//     --decode STAGE --latent FILE --out DIR         decoder only
//     --chain STAGE --inputs DIR ...                 block chain
//     --multi MODEL --cases FILE ...                 one model, several input folders, every output written
//     --single MODEL [--predict N] [--inputs DIR]    one model: first load, timed predictions, second load, placement
//
// The working directory is the app's Documents folder, so every path is given relative to it (stage folder
// Documents/wan; copy files with `devicectl device copy to / from --domain-type appDataContainer`). While a command
// runs the screen is kept awake and a heartbeat line with memory and thermal state is printed every 10 s.
// Extra commands:
//   --wan --info [DIR ...]       disk space, memory, OS; byte sizes of the entries of Documents and of each DIR
//   --wan --idle [SECONDS]       stay in the foreground with the screen awake (default 900 s), then exit
//   --wan --plan MODEL.mlmodelc  MLComputePlan placement of one model on .cpuAndNeuralEngine
//   --wan --rm PATH [PATH ...]   remove files / folders below Documents
import CoreML
import Foundation
import UIKit

enum WanMode {
    static let t0 = Date()

    static func thermalName() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "?"
        }
    }

    static func status() -> String {
        let f = Mem.footprintMB()
        return String(format: "t=%.0fs footprint=%.0fMB peak=%.0fMB avail=%.0fMB thermal=%@",
                      Date().timeIntervalSince(t0), f.now, f.peak, Mem.availableMB(), thermalName())
    }

    static func start(_ rest: [String]) {
        setvbuf(stdout, nil, _IOLBF, 0)
        _ = t0
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].path
        FileManager.default.changeCurrentDirectoryPath(docs)
        DispatchQueue.main.async {
            UIApplication.shared.isIdleTimerDisabled = true
            let nc = NotificationCenter.default
            nc.addObserver(forName: UIApplication.didEnterBackgroundNotification, object: nil, queue: nil) { _ in
                say("[WAN] WARNING: app entered background  [" + status() + "]")
            }
            nc.addObserver(forName: UIApplication.willEnterForegroundNotification, object: nil, queue: nil) { _ in
                say("[WAN] app back in foreground  [" + status() + "]")
            }
            nc.addObserver(forName: UIApplication.didReceiveMemoryWarningNotification, object: nil, queue: nil) { _ in
                say("[WAN] WARNING: memory warning  [" + status() + "]")
            }
            nc.addObserver(forName: ProcessInfo.thermalStateDidChangeNotification, object: nil, queue: nil) { _ in
                say("[WAN] thermal state changed  [" + status() + "]")
            }
        }
        let quiet = rest.first == "--idle"
        let hb = Thread {
            while true {
                Thread.sleep(forTimeInterval: quiet ? 60 : 10)
                say("[WAN] hb " + status())
            }
        }
        hb.start()
        let worker = Thread {
            say("[WAN] start: " + rest.joined(separator: " "))
            say("[WAN] " + status() + " lowPower=\(ProcessInfo.processInfo.isLowPowerModeEnabled)"
                + " os=\(ProcessInfo.processInfo.operatingSystemVersionString)")
            progressHook = { say("  " + $0 + "  [" + status() + "]") }
            run(rest)
            say("[WAN] end " + status())
            say("[WAN] DONE")
            exit(0)
        }
        worker.stackSize = 64 << 20
        worker.start()
    }

    static func run(_ rest: [String]) {
        let args = ["wan_probe_run"] + rest
        switch rest.first ?? "" {
        case "--info": info(Array(rest.dropFirst()))
        case "--idle":
            let n = rest.count > 1 ? (Double(rest[1]) ?? 900) : 900
            Thread.sleep(forTimeInterval: n)
        case "--plan":
            guard rest.count > 1 else { say("ERROR: --plan MODEL"); return }
            let cfg = MLModelConfiguration()
            cfg.computeUnits = .cpuAndNeuralEngine
            let sem = DispatchSemaphore(value: 0)
            Task {
                defer { sem.signal() }
                do { try await printPlan(URL(fileURLWithPath: rest[1]), cfg) } catch { say("ERROR: \(error)") }
            }
            sem.wait()
        case "--rm":
            for p in rest.dropFirst() {
                guard !p.hasPrefix("/"), !p.contains("..") else { say("ERROR: --rm takes paths below Documents: \(p)"); continue }
                do { try FileManager.default.removeItem(atPath: p); say("[WAN] removed \(p)") } catch { say("ERROR: rm \(p): \(error)") }
            }
        case "--t5": runT5(args)
        case "--generate": runGenerate(args, decodeOnly: false)
        case "--decode": runGenerate(args, decodeOnly: true)
        case "--chain": runChain(args)
        case "--multi": runMulti(args)
        case "--single": runSingle(["wan_probe_run"] + Array(rest.dropFirst()))   // --single MODEL [--predict N] [--inputs DIR] [--out FILE]
        default: say("ERROR: unknown wan command \(rest.first ?? "(none)")")
        }
    }

    /// Sum of the file sizes below `path` (or the size of the file itself) and the number of files.
    static func du(_ path: String) -> (Int64, Int) {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: path, isDirectory: &isDir) else { return (0, 0) }
        if !isDir.boolValue {
            return (((try? fm.attributesOfItem(atPath: path))?[.size] as? NSNumber)?.int64Value ?? 0, 1)
        }
        var total: Int64 = 0, n = 0
        if let e = fm.enumerator(atPath: path) {
            for case let rel as String in e {
                if let a = e.fileAttributes, (a[.type] as? FileAttributeType) == .typeRegular {
                    total += (a[.size] as? NSNumber)?.int64Value ?? 0
                    n += 1
                }
                _ = rel
            }
        }
        return (total, n)
    }

    static func listing(_ dir: String) {
        let names = ((try? FileManager.default.contentsOfDirectory(atPath: dir)) ?? []).sorted()
        var total: Int64 = 0, files = 0
        say("[WAN] \(dir == "." ? "Documents" : "Documents/" + dir): \(names.count) entries")
        for nm in names {
            let (b, n) = du(dir == "." ? nm : dir + "/" + nm)
            total += b; files += n
            say(String(format: "[WAN]   %12lld bytes %5d files  %@", b, n, nm))
        }
        say(String(format: "[WAN]   %12lld bytes %5d files  (total, %.2f GB)", total, files, Double(total) / 1e9))
    }

    static func info(_ dirs: [String]) {
        let home = URL(fileURLWithPath: NSHomeDirectory())
        if let v = try? home.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey,
                                                      .volumeTotalCapacityKey]) {
            say(String(format: "[WAN] disk: total %.1f GB, available %.1f GB, available for important usage %.1f GB",
                       Double(v.volumeTotalCapacity ?? 0) / 1e9, Double(v.volumeAvailableCapacity ?? 0) / 1e9,
                       Double(v.volumeAvailableCapacityForImportantUsage ?? 0) / 1e9))
        }
        let pi = ProcessInfo.processInfo
        say("[WAN] physical memory \(pi.physicalMemory / 1_048_576) MB, active cores \(pi.activeProcessorCount)")
        for sub in ["Library/Caches", "tmp"] {
            let (b, n) = du(NSHomeDirectory() + "/" + sub)
            say(String(format: "[WAN] %@: %.3f GB in %d files", sub, Double(b) / 1e9, n))
        }
        listing(".")
        for d in dirs { listing(d) }
    }
}
