// umT5 tokenizer (Wan2.2 text encoder), self-contained, Foundation only.
//
// Reproduces the Hugging Face `tokenizers` (Rust, 0.19) pipeline defined by the umT5 `tokenizer.json`:
//   1. added tokens (all `normalized: false`, no lstrip / rstrip / single_word) are matched in the raw text
//      first, leftmost-longest (aho-corasick MatchKind::LeftmostLongest), and map straight to their ids;
//   2. normalizer on every remaining piece: Replace regex " {2,}" -> " ";
//   3. pre-tokenizer Metaspace (replacement U+2581, prepend_scheme "always", split true): every U+0020 becomes
//      U+2581, U+2581 is prepended unless the piece already starts with it (an empty piece stays empty), then the
//      piece is split before every U+2581 (SplitDelimiterBehavior::MergedWithNext; a run "▁▁a" gives "▁", "▁a");
//   4. model Unigram (`Unigram::encode_optimized`): Viterbi over UTF-8 byte positions, advancing one Unicode
//      scalar at a time, f64 scores, unknown score = min_score - 10, a candidate replaces the best path of a node
//      only if the node is unset or the candidate is strictly better; consecutive unknown pieces are fused and the
//      fused string is looked up again (unk id if absent); byte_fallback false;
//   5. post-processor: append `</s>`.
// Truncation (`encode(_:maxLength:)`) follows HF `truncation=True, max_length=N` for a single sequence with
// special tokens: keep the first N - 1 model tokens, then `</s>`.
// Everything works on the UTF-8 bytes of the Swift string (never on `Character`s), so grapheme clusters, combining
// marks, ZWJ emoji and canonically-equivalent spellings are handled exactly like the Rust implementation.

import Foundation

public final class UMT5Tokenizer {
    public enum TokenizerError: LocalizedError {
        case unreadable(String)
        case unsupported(String)

        public var errorDescription: String? {
            switch self {
            case .unreadable(let s): return "Unreadable tokenizer.json: \(s)"
            case .unsupported(let s): return "Unsupported tokenizer.json configuration: \(s)"
            }
        }
    }

    /// Id of `</s>`, appended by the post-processor.
    public let eosId: Int32
    public let unkId: Int32
    /// Number of Unigram pieces.
    public let vocabularySize: Int

    // Byte trie over all Unigram pieces: node 0 is the root; children are a singly linked sibling list, except at
    // the root where a 256-entry table is used.
    private var label: [UInt8] = [0]
    private var firstChild: [Int32] = [-1]
    private var nextSibling: [Int32] = [-1]
    private var pieceId: [Int32] = [-1]
    private var rootTable = [Int32](repeating: -1, count: 256)
    private var scores: [Double] = []
    private var unkScore: Double = 0
    /// Added tokens as UTF-8 bytes, grouped by first byte.
    private var addedByFirstByte: [[(bytes: [UInt8], id: Int32)]] = Array(repeating: [], count: 256)

    private static let metaspace: [UInt8] = [0xE2, 0x96, 0x81]     // U+2581 "▁"

    public convenience init(tokenizerJSON url: URL) throws {
        let data: Data
        do { data = try Data(contentsOf: url, options: .mappedIfSafe) } catch {
            throw TokenizerError.unreadable("\(url.path): \(error.localizedDescription)")
        }
        try self.init(tokenizerJSONData: data)
    }

    // tokenizer.json schema (only the parts used here). Decoded with JSONDecoder, NOT JSONSerialization:
    // JSONSerialization silently drops a leading U+FEFF from every string, which corrupts the pieces "\u{FEFF}..."
    // (e.g. "\u{FEFF}[" would overwrite "[").
    private struct File: Decodable {
        struct Added: Decodable {
            let id: Int, content: String
            let single_word: Bool?, lstrip: Bool?, rstrip: Bool?, normalized: Bool?
        }
        struct Pattern: Decodable { let Regex: String? }
        struct Normalizer: Decodable {
            let type: String
            let normalizers: [Normalizer]?
            let pattern: Pattern?
            let content: String?
        }
        struct PreTokenizer: Decodable {
            let type: String, replacement: String?, prepend_scheme: String?, split: Bool?
        }
        struct Item: Decodable {
            struct Seq: Decodable { let id: String }
            struct Special: Decodable { let id: String }
            let Sequence: Seq?
            let SpecialToken: Special?
        }
        struct Special: Decodable { let ids: [Int] }
        struct PostProcessor: Decodable {
            let type: String, single: [Item]?, special_tokens: [String: Special]?
        }
        struct Piece: Decodable {
            let piece: String, score: Double
            init(from decoder: Swift.Decoder) throws {
                var c = try decoder.unkeyedContainer()
                piece = try c.decode(String.self)
                score = try c.decode(Double.self)
                guard c.isAtEnd else {
                    throw DecodingError.dataCorruptedError(in: c, debugDescription: "vocab entry is not [piece, score]")
                }
            }
        }
        struct Model: Decodable {
            let type: String, unk_id: Int?, byte_fallback: Bool?, vocab: [Piece]
        }
        let added_tokens: [Added]
        let normalizer: Normalizer?
        let pre_tokenizer: PreTokenizer?
        let post_processor: PostProcessor?
        let model: Model
    }

    public init(tokenizerJSONData data: Data) throws {
        // guard against a JSON decoder that drops a leading U+FEFF (see above)
        guard let probe = try? JSONDecoder().decode(String.self, from: Data(#""\ufeffx""#.utf8)),
              Array(probe.utf8) == [0xEF, 0xBB, 0xBF, 0x78] else {
            throw TokenizerError.unsupported("this OS's JSONDecoder drops U+FEFF")
        }
        let f: File
        do { f = try JSONDecoder().decode(File.self, from: data) } catch {
            throw TokenizerError.unreadable("\(error)")
        }
        // ---- check that the configuration is the one implemented here
        guard f.model.type == "Unigram", let unk = f.model.unk_id else {
            throw TokenizerError.unsupported("model must be Unigram with unk_id")
        }
        if f.model.byte_fallback == true { throw TokenizerError.unsupported("byte_fallback true") }
        guard let norm = f.normalizer else { throw TokenizerError.unsupported("normalizer") }
        let normList = norm.type == "Sequence" ? (norm.normalizers ?? []) : [norm]
        guard normList.count == 1, normList[0].type == "Replace", normList[0].pattern?.Regex == " {2,}",
              normList[0].content == " " else {
            throw TokenizerError.unsupported("normalizer must be Replace(\" {2,}\" -> \" \")")
        }
        guard let pre = f.pre_tokenizer, pre.type == "Metaspace", pre.replacement == "\u{2581}",
              pre.prepend_scheme == "always", pre.split == true else {
            throw TokenizerError.unsupported("pre_tokenizer must be Metaspace(always, split)")
        }
        guard let post = f.post_processor, post.type == "TemplateProcessing", let single = post.single, single.count == 2,
              single[0].Sequence != nil, let eosName = single[1].SpecialToken?.id,
              let eosIds = post.special_tokens?[eosName]?.ids, eosIds.count == 1 else {
            throw TokenizerError.unsupported("post_processor must be TemplateProcessing [A, </s>]")
        }
        eosId = Int32(eosIds[0])
        unkId = Int32(unk)
        let vocab = f.model.vocab
        vocabularySize = vocab.count

        // ---- pieces + scores, trie
        var sc = [Double](repeating: 0, count: vocab.count)
        var minScore = Double.infinity
        label.reserveCapacity(2_000_000); firstChild.reserveCapacity(2_000_000)
        nextSibling.reserveCapacity(2_000_000); pieceId.reserveCapacity(2_000_000)
        for (id, entry) in vocab.enumerated() {
            sc[id] = entry.score
            if entry.score < minScore { minScore = entry.score }
            insert(Array(entry.piece.utf8), id: Int32(id))
        }
        scores = sc
        unkScore = minScore - 10.0                                      // K_UNK_PENALTY

        // ---- added tokens
        for t in f.added_tokens {
            guard !t.content.isEmpty else { throw TokenizerError.unreadable("empty added token") }
            if t.normalized == true || t.lstrip == true || t.rstrip == true || t.single_word == true {
                throw TokenizerError.unsupported("added token \(t.content) with normalized/lstrip/rstrip/single_word")
            }
            let b = Array(t.content.utf8)
            addedByFirstByte[Int(b[0])].append((b, Int32(t.id)))
        }
    }

    // MARK: - Trie

    private func child(_ node: Int32, _ byte: UInt8) -> Int32 {
        if node == 0 { return rootTable[Int(byte)] }
        var c = firstChild[Int(node)]
        while c >= 0 {
            if label[Int(c)] == byte { return c }
            c = nextSibling[Int(c)]
        }
        return -1
    }

    private func insert(_ bytes: [UInt8], id: Int32) {
        var node: Int32 = 0
        for b in bytes {
            var c = child(node, b)
            if c < 0 {
                c = Int32(label.count)
                label.append(b); firstChild.append(-1); pieceId.append(-1)
                if node == 0 {
                    nextSibling.append(-1)
                    rootTable[Int(b)] = c
                } else {
                    nextSibling.append(firstChild[Int(node)])
                    firstChild[Int(node)] = c
                }
            }
            node = c
        }
        pieceId[Int(node)] = id
    }

    /// Exact lookup of a byte string; nil if it is not a piece.
    private func lookup(_ bytes: ArraySlice<UInt8>) -> Int32? {
        var node: Int32 = 0
        for b in bytes {
            node = child(node, b)
            if node < 0 { return nil }
        }
        let id = pieceId[Int(node)]
        return id >= 0 ? id : nil
    }

    // MARK: - Encoding

    /// Token ids of `text` including the final `</s>` (no truncation).
    public func encode(_ text: String) -> [Int32] {
        var ids = encodeWithoutEOS(Array(text.utf8))
        ids.append(eosId)
        return ids
    }

    /// HF truncation (`truncation=True, max_length=maxLength`, special tokens added): at most `maxLength` ids,
    /// the last one being `</s>`. `truncated` is true when model tokens were dropped.
    public func encode(_ text: String, maxLength: Int) -> (ids: [Int32], truncated: Bool) {
        precondition(maxLength >= 1)
        var ids = encodeWithoutEOS(Array(text.utf8))
        let truncated = ids.count > maxLength - 1
        if truncated { ids.removeSubrange((maxLength - 1)...) }
        ids.append(eosId)
        return (ids, truncated)
    }

    /// Longest added token starting at byte offset `i`.
    private func matchAdded(_ b: [UInt8], at i: Int) -> (length: Int, id: Int32)? {
        var best: (Int, Int32)? = nil
        for (pat, id) in addedByFirstByte[Int(b[i])] where pat.count <= b.count - i {
            if let cur = best, pat.count <= cur.0 { continue }
            var ok = true
            for k in 1..<pat.count where b[i + k] != pat[k] { ok = false; break }
            if ok { best = (pat.count, id) }
        }
        return best
    }

    private func encodeWithoutEOS(_ b: [UInt8]) -> [Int32] {
        var ids: [Int32] = []
        var i = 0, segStart = 0
        while i < b.count {
            if let (len, id) = matchAdded(b, at: i) {
                if i > segStart { encodeSegment(b[segStart..<i], into: &ids) }
                ids.append(id)
                i += len
                segStart = i
            } else {
                i += 1
            }
        }
        if b.count > segStart { encodeSegment(b[segStart..<b.count], into: &ids) }
        return ids
    }

    /// Normalizer + Metaspace + Unigram for one non-empty piece of text between added tokens.
    private func encodeSegment(_ seg: ArraySlice<UInt8>, into ids: inout [Int32]) {
        // Replace " {2,}" -> " ", then " " -> "▁"
        var s: [UInt8] = []
        s.reserveCapacity(seg.count * 3 + 3)
        var prevSpace = false
        for c in seg {
            if c == 0x20 {
                if !prevSpace { s.append(contentsOf: Self.metaspace) }
                prevSpace = true
            } else {
                s.append(c)
                prevSpace = false
            }
        }
        if s.isEmpty { return }
        if !(s.count >= 3 && s[0] == 0xE2 && s[1] == 0x96 && s[2] == 0x81) {
            s.insert(contentsOf: Self.metaspace, at: 0)
        }
        // split before every "▁" (MergedWithNext; consecutive "▁" are NOT merged: "▁▁a" -> "▁", "▁a")
        var start = 0, k = 0
        while k < s.count {
            let isMeta = k + 2 < s.count && s[k] == 0xE2 && s[k + 1] == 0x96 && s[k + 2] == 0x81
            if isMeta && k > start {
                unigram(s[start..<k], into: &ids)
                start = k
            }
            k += isMeta ? 3 : 1
        }
        if s.count > start { unigram(s[start..<s.count], into: &ids) }
    }

    @inline(__always) private static func scalarLength(_ lead: UInt8) -> Int {
        if lead < 0x80 { return 1 }
        if lead < 0xE0 { return 2 }
        if lead < 0xF0 { return 3 }
        return 4
    }

    /// `Unigram::encode_optimized` + id lookup.
    private func unigram(_ piece: ArraySlice<UInt8>, into ids: inout [Int32]) {
        let b = Array(piece)
        let size = b.count
        if size == 0 { return }
        var bestScore = [Double](repeating: 0, count: size + 1)
        var startsAt = [Int](repeating: -1, count: size + 1)
        var nodeId = [Int32](repeating: 0, count: size + 1)
        var pos = 0
        while pos < size {
            let base = bestScore[pos]
            let mblen = Swift.min(Self.scalarLength(b[pos]), size - pos)
            var hasSingle = false
            var node: Int32 = 0
            var k = pos
            while k < size {
                node = child(node, b[k])
                if node < 0 { break }
                k += 1
                let id = pieceId[Int(node)]
                if id >= 0 {
                    let cand = scores[Int(id)] + base
                    if startsAt[k] < 0 || cand > bestScore[k] {
                        bestScore[k] = cand
                        startsAt[k] = pos
                        nodeId[k] = id
                    }
                    if k - pos == mblen { hasSingle = true }
                }
            }
            if !hasSingle {
                let t = pos + mblen
                let cand = unkScore + base
                if startsAt[t] < 0 || cand > bestScore[t] {
                    bestScore[t] = cand
                    startsAt[t] = pos
                    nodeId[t] = unkId
                }
            }
            pos += mblen
        }
        // backtrack; consecutive unknown pieces are fused into one token
        var out: [Int32] = []
        var end = size
        var unkEnd = -1                       // end of the pending fused unknown run (its start is `end`)
        func flushUnk(_ from: Int) {
            if unkEnd >= 0 {
                out.append(lookup(b[from..<unkEnd]) ?? unkId)
                unkEnd = -1
            }
        }
        while end > 0 {
            let st = startsAt[end]
            if nodeId[end] == unkId {
                if unkEnd < 0 { unkEnd = end }
            } else {
                flushUnk(end)
                out.append(nodeId[end])
            }
            end = st
        }
        flushUnk(0)
        ids.append(contentsOf: out.reversed())
    }

    /// Pieces' scores (for parity checks of the JSON number parsing).
    public var pieceScores: [Double] { scores }
}
