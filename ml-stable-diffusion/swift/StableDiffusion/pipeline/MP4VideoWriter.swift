// RGB8 frames -> H.264 .mp4 (AVFoundation), synchronous. macOS 14 / iOS 17.

import AVFoundation
import CoreVideo
import Foundation

@available(iOS 17.0, macOS 14.0, *)
public enum MP4VideoWriter {
    public enum WriterError: LocalizedError {
        case badInput(String)
        case failed(String)

        public var errorDescription: String? {
            switch self {
            case .badInput(let s): return "Video writer input: \(s)"
            case .failed(let s): return "Video writing failed: \(s)"
            }
        }
    }

    /// Writes `frameCount` frames of interleaved RGB8 (`width * height * 3` bytes each, frame-major) as an H.264
    /// MP4 at `fps`. An existing file at `url` is replaced. Blocks until the file is finished; do not call it on
    /// the main thread of an app.
    public static func write(rgbFrames: UnsafeBufferPointer<UInt8>, frameCount: Int, width: Int, height: Int,
                             fps: Int32 = 24, bitRate: Int = 8_000_000, to url: URL) throws {
        let frameBytes = width * height * 3
        guard frameCount > 0, width > 0, height > 0, rgbFrames.count >= frameCount * frameBytes else {
            throw WriterError.badInput("\(rgbFrames.count) bytes for \(frameCount) frames of \(width)x\(height)")
        }
        if FileManager.default.fileExists(atPath: url.path) { try FileManager.default.removeItem(at: url) }
        let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
        let settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: bitRate,
                AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
                AVVideoMaxKeyFrameIntervalKey: Int(fps),
                AVVideoExpectedSourceFrameRateKey: Int(fps),
            ] as [String: Any],
            AVVideoColorPropertiesKey: [
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2,
            ],
        ]
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        input.expectsMediaDataInRealTime = false
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: width,
            kCVPixelBufferHeightKey as String: height,
        ])
        guard writer.canAdd(input) else { throw WriterError.failed("cannot add video input") }
        writer.add(input)
        guard writer.startWriting() else { throw WriterError.failed(writer.error?.localizedDescription ?? "startWriting") }
        writer.startSession(atSourceTime: .zero)

        func failure(_ what: String) -> WriterError {
            WriterError.failed("\(what): \(writer.error?.localizedDescription ?? "status \(writer.status.rawValue)")")
        }
        for f in 0..<frameCount {
            while !input.isReadyForMoreMediaData {
                if writer.status != .writing { writer.cancelWriting(); throw failure("frame \(f)") }
                usleep(2_000)
            }
            guard let pool = adaptor.pixelBufferPool else { writer.cancelWriting(); throw failure("no pixel buffer pool") }
            var pbOut: CVPixelBuffer?
            guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pbOut) == kCVReturnSuccess, let pb = pbOut else {
                writer.cancelWriting(); throw failure("pixel buffer")
            }
            CVPixelBufferLockBaseAddress(pb, [])
            let dstBase = CVPixelBufferGetBaseAddress(pb)!.assumingMemoryBound(to: UInt8.self)
            let dstStride = CVPixelBufferGetBytesPerRow(pb)
            let src = rgbFrames.baseAddress! + f * frameBytes
            for y in 0..<height {
                let s = src + y * width * 3, d = dstBase + y * dstStride
                for x in 0..<width {
                    d[4 * x] = s[3 * x + 2]          // B
                    d[4 * x + 1] = s[3 * x + 1]      // G
                    d[4 * x + 2] = s[3 * x]          // R
                    d[4 * x + 3] = 255               // A
                }
            }
            CVPixelBufferUnlockBaseAddress(pb, [])
            guard adaptor.append(pb, withPresentationTime: CMTime(value: CMTimeValue(f), timescale: fps)) else {
                writer.cancelWriting(); throw failure("append frame \(f)")
            }
        }
        input.markAsFinished()
        let done = DispatchSemaphore(value: 0)
        writer.finishWriting { done.signal() }
        done.wait()
        guard writer.status == .completed else { throw failure("finishWriting") }
    }

    public static func write(rgbFrames: [UInt8], frameCount: Int, width: Int, height: Int, fps: Int32 = 24,
                             bitRate: Int = 8_000_000, to url: URL) throws {
        try rgbFrames.withUnsafeBufferPointer {
            try write(rgbFrames: $0, frameCount: frameCount, width: width, height: height, fps: fps, bitRate: bitRate, to: url)
        }
    }
}
