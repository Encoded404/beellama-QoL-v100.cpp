#include "arg.h"
#include "chat.h"
#include "common.h"
#include "json.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "../src/llama-ext.h" // staging API: llama_set_embeddings_nextn / llama_get_embeddings_nextn

#include "dump-session.h"      // activation taps: resolve, drain, array naming
#include "dump-spec.h"          // --taps grammar
#include "target-probs-codec.h" // target_probs stream codec (no llama dependency)
#include "target-select.h"      // how many ids to keep (nucleus, min-p, min-ids, extra)
#include "target-tail.h"        // log-log polynomial shape beyond the last kept id

#include <algorithm>
#include <array>
#include <cmath>
#include <clocale>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

// The target-selection loop has an AVX2 clone that is selected at run time. The
// clone is compiled per function instead of for the whole file, because examples
// are built without -march=native: a compile-time switch would be dead code in
// every default build, and forcing -mavx2 on the target would fault on machines
// that do not have it.
#if defined(_MSC_VER)
#  if defined(__AVX2__)
#    include <immintrin.h>
#    define TARGET_HAVE_AVX2 1   // /arch:AVX2 already pins the whole binary to AVX2
#  endif
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#  include <immintrin.h>
#  define TARGET_HAVE_AVX2 1
#  define TARGET_AVX2_ATTR __attribute__((target("avx2,fma")))
#endif

namespace fs = std::filesystem;

//
// Minimal NPZ (zip with stored entries) writer. Each numpy array is stored as a
// single 'key.npy' entry in the zip archive, serialized in the .npy v1.0 format.
//

static void write_le32(std::vector<uint8_t> & out, uint32_t v) {
    out.push_back((uint8_t) (v & 0xFF));
    out.push_back((uint8_t) ((v >>  8) & 0xFF));
    out.push_back((uint8_t) ((v >> 16) & 0xFF));
    out.push_back((uint8_t) ((v >> 24) & 0xFF));
}

static void write_le16(std::vector<uint8_t> & out, uint16_t v) {
    out.push_back((uint8_t) (v & 0xFF));
    out.push_back((uint8_t) ((v >>  8) & 0xFF));
}

static std::vector<uint8_t> make_npy(
        const std::string & dtype,           // e.g. "<f4" or "<i4"
        const std::vector<int64_t> & shape,
        const void * data,
        size_t nbytes) {
    std::string header = std::string("{'descr': '" + dtype + "', 'fortran_order': False, 'shape': (");
    for (size_t i = 0; i < shape.size(); ++i) {
        header += std::to_string(shape[i]);
        if (i + 1 < shape.size()) {
            header += ", ";
        }
    }
    // numpy always emits a trailing comma inside the tuple and a space before
    // the closing brace, regardless of dimensionality
    header += shape.size() == 1 ? ",), }" : ",), }";

    // pad header to a 64-byte aligned total (npy v1.0 requires 16-byte alignment
    // of the data section; header + 10 bytes must be a multiple of 64 for the
    // standard numpy writer, numpy reads any alignment as long as the length is
    // recorded correctly)
    const size_t hdr_len_unaligned = header.size() + 1;
    const size_t total_unaligned   = 10 + hdr_len_unaligned + nbytes;
    const size_t pad = (64 - (total_unaligned % 64)) % 64;
    for (size_t i = 0; i < pad; ++i) {
        header += '\x20'; // spaces
    }
    header += '\n';

    std::vector<uint8_t> out;
    out.reserve(10 + header.size() + nbytes);

    const uint8_t magic[6] = { 0x93, 'N', 'U', 'M', 'P', 'Y' };
    out.insert(out.end(), magic, magic + 6);

    // .npy v1.0: version is a single 2-byte field { major, minor }
    out.push_back(1);
    out.push_back(0);

    const uint16_t hdr_len = (uint16_t) header.size();
    write_le16(out, hdr_len);

    out.insert(out.end(), header.begin(), header.end());

    // an empty array (no kept ids, no flagged positions) still has to produce a
    // valid .npy header; skip the copy so a null data pointer is never advanced
    if (nbytes > 0) {
        const uint8_t * src = (const uint8_t *) data;
        out.insert(out.end(), src, src + nbytes);
    }

    return out;
}

// Returns a complete .npz archive containing the given entries.
// Each entry is {name, array bytes}. Uses the STORE (uncompressed) zip method.
// Table-driven CRC-32 (reflected, 0xEDB88320). The bitwise form this replaces
// cost eight iterations per byte and was run twice per entry - once for the
// local header and once for the central directory - which made it the single
// largest item in the per-document packing phase.
static uint32_t target_crc32(const std::vector<uint8_t> & payload) {
    static const std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();

    uint32_t crc = 0xFFFFFFFFu;
    for (uint8_t b : payload) {
        crc = table[(crc ^ b) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

static std::vector<uint8_t> make_npz(
        const std::vector<std::pair<std::string, std::vector<uint8_t>>> & entries) {
    std::vector<uint8_t> out;
    std::vector<uint32_t> central_offsets;

    // one CRC per entry: both headers need the same value
    std::vector<uint32_t> crcs(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        crcs[i] = target_crc32(entries[i].second);
    }

    for (size_t ei = 0; ei < entries.size(); ++ei) {
        const auto & [name, payload] = entries[ei];
        const std::string fname = name + ".npy";

        const uint32_t crc32 = crcs[ei];

        central_offsets.push_back((uint32_t) out.size());

        // local file header
        write_le32(out, 0x04034b50u);          // local header signature
        write_le16(out, 20);                    // version needed to extract
        write_le16(out, 0);                     // general purpose bit flag
        write_le16(out, 0);                     // compression method: STORE
        write_le16(out, 0);                     // last mod file time
        write_le16(out, 0);                     // last mod file date
        write_le32(out, crc32);                 // crc-32
        write_le32(out, (uint32_t) payload.size()); // compressed size
        write_le32(out, (uint32_t) payload.size()); // uncompressed size
        write_le16(out, (uint16_t) fname.size());
        write_le16(out, 0);                     // extra field length
        out.insert(out.end(), fname.begin(), fname.end());
        out.insert(out.end(), payload.begin(), payload.end());
    }

    const uint32_t cd_offset = (uint32_t) out.size();

    for (size_t i = 0; i < entries.size(); ++i) {
        const auto & [name, payload] = entries[i];
        const std::string fname = name + ".npy";

        const uint32_t crc32 = crcs[i];

        write_le32(out, 0x02014b50u);           // central directory signature
        write_le16(out, 20);                    // version made by
        write_le16(out, 20);                    // version needed to extract
        write_le16(out, 0);                     // general purpose bit flag
        write_le16(out, 0);                     // compression method: STORE
        write_le16(out, 0);                     // last mod file time
        write_le16(out, 0);                     // last mod file date
        write_le32(out, crc32);
        write_le32(out, (uint32_t) payload.size());
        write_le32(out, (uint32_t) payload.size());
        write_le16(out, (uint16_t) fname.size());
        write_le16(out, 0);                     // extra field length
        write_le16(out, 0);                     // file comment length
        write_le16(out, 0);                     // disk number start
        write_le16(out, 0);                     // internal file attributes
        write_le32(out, 0);                     // external file attributes
        write_le32(out, central_offsets[i]);    // relative offset of local header
        out.insert(out.end(), fname.begin(), fname.end());
    }

    const uint32_t cd_size = (uint32_t) (out.size() - cd_offset);

    // end of central directory
    write_le32(out, 0x06054b50u);
    write_le16(out, 0);      // disk number
    write_le16(out, 0);      // disk with central directory
    write_le16(out, (uint16_t) entries.size());
    write_le16(out, (uint16_t) entries.size());
    write_le32(out, cd_size);
    write_le32(out, cd_offset);
    write_le16(out, 0);      // comment length

    return out;
}

// Drop a written file from the page cache, so that a readback of it is served by
// the storage device instead of by the pages the write just filled. A file that
// was just written is served from memory, which is exactly the copy a storage
// path that corrupts writes does not touch, so a readback without this would
// confirm the cache rather than the file.
static void drop_from_cache(const std::string & path) {
#if defined(__linux__)
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        close(fd);
    }
#else
    // no portable equivalent exists: on this platform the readback below can be
    // served from the page cache, which makes the check weaker, so say so
    (void) path;
#endif
}

// Compare a file against the bytes that were supposed to be in it, in chunks so
// that peak memory does not follow the size of the dump, and report the offset of
// the first byte that differs.
static bool file_matches(const std::string & path, const std::vector<uint8_t> & data, size_t * first_bad) {
    std::vector<uint8_t> chunk(4u << 20);

    FILE * f = fopen(path.c_str(), "rb");
    if (f == nullptr) {
        return false;
    }

    bool ok = true;

    for (size_t off = 0; off < data.size(); off += chunk.size()) {
        const size_t want = std::min(chunk.size(), data.size() - off);

        if (fread(chunk.data(), 1, want, f) != want || memcmp(data.data() + off, chunk.data(), want) != 0) {
            ok = false;
            if (first_bad != nullptr) {
                *first_bad = off;
                for (size_t i = 0; i < want; ++i) {
                    if (data[off + i] != chunk.data()[i]) {
                        *first_bad = off + i;
                        break;
                    }
                }
            }
            break;
        }
    }

    // a longer file would mean something other than this write is in it
    if (ok && fgetc(f) != EOF) {
        ok = false;
    }

    fclose(f);
    return ok;
}

// Write a dump file, optionally proving that the bytes reached the device.
//
// Without verification this is the plain fopen/fwrite/fclose it has always been.
// With it, the file is flushed, dropped from the page cache and read back: a
// storage path that silently corrupts part of a large write leaves a file that
// looks written but no longer matches its own CRCs, and only a readback that
// reaches the device can see that. A mismatch rewrites the file, up to `attempts`.
//
// `attempts_used` (optional) reports how many attempts the write took.
static bool write_file(const std::string & path, const std::vector<uint8_t> & data,
                       bool verify, int32_t attempts, int32_t * attempts_used = nullptr) {
    const int32_t tries = verify ? std::max<int32_t>(1, attempts) : 1;

    for (int32_t attempt = 0; attempt < tries; ++attempt) {
        if (attempts_used != nullptr) {
            *attempts_used = attempt + 1;
        }

        FILE * f = fopen(path.c_str(), "wb");
        if (f == nullptr) {
            return false;
        }

        const size_t written = fwrite(data.data(), 1, data.size(), f);

        if (!verify) {
            fclose(f);
            return written == data.size();
        }

        // flush before dropping the pages: a dirty page cannot be evicted, and
        // the point of the readback is to reach the device
        fflush(f);
#if defined(_WIN32)
        _commit(_fileno(f));
#else
        fsync(fileno(f));
#endif
        fclose(f);

        if (written != data.size()) {
            LOG_WRN("%s: %s: short write (%zu of %zu bytes), attempt %d of %d\n",
                    __func__, path.c_str(), written, data.size(), attempt + 1, tries);
            continue;
        }

        drop_from_cache(path);

        size_t first_bad = 0;
        if (file_matches(path, data, &first_bad)) {
            return true;
        }

        LOG_WRN("%s: %s does not match what was written at byte %zu, attempt %d of %d\n",
                __func__, path.c_str(), first_bad, attempt + 1, tries);
    }

    return false;
}

// Serialize one float array into `entries` using the requested dump dtype.
//
// The dump is normally far larger than the model, so the dtype is the main
// lever on disk usage: f16 halves f32 at a negligible cost for activations, and
// q8_0 is roughly half of f16 again.
//
// q8_0 uses ggml's own block format, which is what a q8_0 KV cache stores, so
// the values are bit-identical to the ones a deployment would actually read.
// numpy has no block-quantized dtype, so it is written as two plain arrays: the
// int8 payload named <name>, plus the per-32-value f16 scales named
// <name>_scales. Dequantize with `qs * scales.repeat(32, axis=-1)`.
//
// Returns false if the array cannot be represented in the requested dtype.
static bool add_float_array(
        std::vector<std::pair<std::string, std::vector<uint8_t>>> & entries,
        const std::string & dtype,
        const std::string & name,
        int64_t n_rows,
        int64_t n_per_row,
        const float * data) {
    const int64_t n = n_rows*n_per_row;

    if (dtype == "q8_0") {
        const int64_t blck  = ggml_blck_size(GGML_TYPE_Q8_0);
        const int64_t bsize = (int64_t) ggml_type_size(GGML_TYPE_Q8_0);

        if (n_per_row % blck != 0) {
            LOG_ERR("%s: '%s' has %lld values per row, which q8_0 blocks of %lld cannot represent; "
                    "use f16 or f32 for this array\n",
                    __func__, name.c_str(), (long long) n_per_row, (long long) blck);
            return false;
        }

        // ggml's block layout: a f16 scale followed by the 8-bit quants
        if (bsize != (int64_t) sizeof(ggml_fp16_t) + blck) {
            LOG_ERR("%s: unexpected q8_0 block size %lld\n", __func__, (long long) bsize);
            return false;
        }

        const int64_t n_scales_row = n_per_row / blck;
        const int64_t n_blocks     = n_rows * n_scales_row;

        std::vector<uint8_t> raw(n_blocks * bsize);

        const size_t written = ggml_quantize_chunk(
                GGML_TYPE_Q8_0, data, raw.data(), 0, n_rows, n_per_row, nullptr);

        if (written != raw.size()) {
            LOG_ERR("%s: quantizing '%s' to q8_0 wrote %zu of %zu bytes\n",
                    __func__, name.c_str(), written, raw.size());
            return false;
        }

        std::vector<int8_t>      qs(n);
        std::vector<ggml_fp16_t> scales(n_blocks);

        for (int64_t b = 0; b < n_blocks; ++b) {
            const uint8_t * blk = raw.data() + b*bsize;

            memcpy(&scales[b], blk, sizeof(ggml_fp16_t));
            memcpy(qs.data() + b*blck, blk + sizeof(ggml_fp16_t), blck);
        }

        entries.push_back({ name,
                make_npy("|i1", { n_rows, n_per_row },    qs.data(),     qs.size()) });
        entries.push_back({ name + "_scales",
                make_npy("<f2", { n_rows, n_scales_row }, scales.data(), scales.size()*sizeof(ggml_fp16_t)) });

        return true;
    }

    if (dtype == "i8") {
        // per-token symmetric int8, one f32 scale per row. The encoder is shared
        // with common/dump-io so both tools define the format in one place.
        std::vector<int8_t> qs(n);
        std::vector<float>  scales(n_rows);

        for (int64_t r = 0; r < n_rows; ++r) {
            dump_f32_to_i8_row(data + r*n_per_row, qs.data() + r*n_per_row, n_per_row, &scales[r]);
        }

        entries.push_back({ name,
                make_npy("|i1", { n_rows, n_per_row }, qs.data(), qs.size()) });
        entries.push_back({ name + "_scales",
                make_npy("<f4", { n_rows }, scales.data(), scales.size()*sizeof(float)) });

        return true;
    }

    if (dtype == "f16") {
        std::vector<ggml_fp16_t> half(n);
        ggml_fp32_to_fp16_row(data, half.data(), n);

        entries.push_back({ name,
                make_npy("<f2", { n_rows, n_per_row }, half.data(), half.size()*sizeof(ggml_fp16_t)) });

        return true;
    }

    if (dtype != "f32") {
        // never fall through to f32 for an unknown dtype: the archive would look
        // complete while storing something other than what was asked for
        LOG_ERR("%s: '%s': unknown dtype '%s' (expected f32, f16, i8 or q8_0)\n",
                __func__, name.c_str(), dtype.c_str());
        return false;
    }

    entries.push_back({ name,
            make_npy("<f4", { n_rows, n_per_row }, data, (size_t) n*sizeof(float)) });

    return true;
}

// Parse a --dump-kv-layers spec: "" or "none" (nothing), "all", or a
// comma-separated list of layer indices. Returns false on a malformed list or an
// out-of-range index. Layer selection is explicit rather than derived from any
// one architecture, so the same flag works for any model.
static bool parse_layer_list(
        const std::string & spec,
        int32_t n_layer,
        std::vector<int32_t> & out) {
    out.clear();

    if (spec.empty() || spec == "none") {
        return true;
    }

    if (spec == "all") {
        out.resize(n_layer);
        for (int32_t il = 0; il < n_layer; ++il) {
            out[il] = il;
        }
        return true;
    }

    std::stringstream ss(spec);
    std::string item;

    while (std::getline(ss, item, ',')) {
        const size_t first = item.find_first_not_of(" \t");
        const size_t last  = item.find_last_not_of(" \t");

        if (first == std::string::npos) {
            LOG_ERR("%s: empty entry in --dump-kv-layers '%s'\n", __func__, spec.c_str());
            return false;
        }

        item = item.substr(first, last - first + 1);

        try {
            size_t pos = 0;
            const long il = std::stol(item, &pos);

            if (pos != item.size() || il < 0 || il >= n_layer) {
                LOG_ERR("%s: layer '%s' out of range in --dump-kv-layers '%s' (model has %d layers)\n",
                        __func__, item.c_str(), spec.c_str(), n_layer);
                return false;
            }

            out.push_back((int32_t) il);
        } catch (const std::exception &) {
            LOG_ERR("%s: invalid layer '%s' in --dump-kv-layers '%s'\n", __func__, item.c_str(), spec.c_str());
            return false;
        }
    }

    if (out.empty()) {
        LOG_ERR("%s: --dump-kv-layers '%s' selected no layers\n", __func__, spec.c_str());
        return false;
    }

    return true;
}

// reads a JSONL corpus: one chat document (OpenAI messages array) per line
static bool read_jsonl_corpus(
        const std::string & path,
        std::vector<std::vector<common_chat_msg>> & docs) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        LOG_ERR("%s: failed to open corpus file %s\n", __func__, path.c_str());
        return false;
    }

    char * line = nullptr;
    size_t cap  = 0;
    ssize_t len;

    int line_no = 0;
    while ((len = getline(&line, &cap, f)) != -1) {
        ++line_no;
        std::string text(line, (size_t) len);
        // strip trailing newline
        while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) {
            text.pop_back();
        }
        if (text.empty()) {
            continue;
        }

        try {
            auto obj = common_json::parse(text);
            if (!obj.contains("messages")) {
                LOG_ERR("%s: line %d: missing 'messages'\n", __func__, line_no);
                free(line);
                fclose(f);
                return false;
            }
            auto msgs = common_chat_msgs_parse_oaicompat(obj.at("messages"));
            docs.push_back(std::move(msgs));
        } catch (const std::exception & e) {
            LOG_ERR("%s: line %d: failed to parse JSON: %s\n", __func__, line_no, e.what());
            free(line);
            fclose(f);
            return false;
        }
    }

    free(line);
    fclose(f);
    return true;
}

// sanity check: hidden-state row norm statistics (post-final-norm RMS should be
// close to 1 for RMSNorm models; deviations from a bf16 reference are expected
// with IQ4_XS weights)
static void log_norm_stats(const std::vector<float> & hidden, int64_t n_rows, int64_t n_embd, const char * tag) {
    if (n_rows == 0) {
        return;
    }
    double mean_rms = 0.0, min_rms = 1e30, max_rms = 0.0;
    for (int64_t i = 0; i < n_rows; ++i) {
        double sse = 0.0;
        const float * row = hidden.data() + i * n_embd;
        for (int64_t j = 0; j < n_embd; ++j) {
            sse += (double) row[j] * (double) row[j];
        }
        const double rms = std::sqrt(sse / (double) n_embd);
        mean_rms += rms;
        min_rms = std::min(min_rms, rms);
        max_rms = std::max(max_rms, rms);
    }
    mean_rms /= (double) n_rows;
    LOG_INF("%s: hidden %s: rows=%lld mean_rms=%.4f min_rms=%.4f max_rms=%.4f\n",
            __func__, tag, (long long) n_rows, mean_rms, min_rms, max_rms);
}

// per-token role encoding: 0=user, 1=assistant, 2=system, 3=tool, 4=unknown
static constexpr int32_t ROLE_UNKNOWN = 4;

static void build_role_labels(
        const llama_tokens & tokens,
        const common_chat_msg_delimiters & delimiters,
        const llama_vocab * vocab,
        std::vector<int32_t> & roles,
        std::vector<int32_t> & turn_id) {
    roles.assign(tokens.size(), ROLE_UNKNOWN);
    turn_id.assign(tokens.size(), -1);

    if (delimiters.delimiters.empty()) {
        return;
    }

    auto delims = delimiters;
    delims.tokenize(vocab);

    const auto spans = delims.split(tokens);

    int32_t turn = 0;
    for (const auto & span : spans.spans) {
        if (!span.valid() || span.len == 0) {
            continue;
        }
        for (size_t i = span.pos; i < span.pos + span.len && i < roles.size(); ++i) {
            switch (span.role) {
                case COMMON_CHAT_ROLE_USER:      roles[i] = 0; break;
                case COMMON_CHAT_ROLE_ASSISTANT: roles[i] = 1; break;
                case COMMON_CHAT_ROLE_SYSTEM:    roles[i] = 2; break;
                case COMMON_CHAT_ROLE_TOOL:      roles[i] = 3; break;
                default:                         roles[i] = ROLE_UNKNOWN; break;
            }
        }
        // each user turn starts a new turn id; assistant/system/tool tokens carry it over
        if (span.role == COMMON_CHAT_ROLE_USER) {
            ++turn;
        }
        for (size_t i = span.pos; i < span.pos + span.len && i < turn_id.size(); ++i) {
            turn_id[i] = turn;
        }
    }
}

//
// distillation targets (--dump-targets)
//
// For every position, record the model's next-token distribution truncated at
// --target-top-p and capped at --target-top-k, plus the full-vocabulary
// logsumexp. The lse is what makes a low top-p usable: it records exactly how
// much mass the truncation dropped, so a reader can renormalize deliberately.
// Without it a small top-p silently turns the target into a near-greedy one and
// nothing downstream can tell.
//
// Ids are coded against a per-document table built from the kept ids of that
// same document. That is the table that matches what is being coded: fitted to
// the document's own *text* frequency it lands several bits per id worse, and a
// shared table is worse again once the corpus mixes domains.
//
// Stream layout (MSB-first, records concatenated in position order, ids within a
// position in descending probability):
//
//   0   + 7 bits  -> table[0 .. 127]          8 bits
//   10  + 10      -> table[128 .. 1151]     12 bits
//   110 + 13      -> table[1152 .. 9343]    16 bits
//   111 + 21      -> raw token id           24 bits
//
// The raw tier carries 21 payload bits rather than a full 32: the vocabulary is
// 2^18, so 24 bits round-trips any id while staying byte-aligned.
//
static constexpr int32_t TARGET_TIER1 = 128;
static constexpr int32_t TARGET_TIER2 = 1152;   // 128 + 1024
static constexpr int32_t TARGET_TIER3 = 9344;   // 1152 + 8192
static constexpr int32_t TARGET_TAIL_PAYLOAD_BITS = 21;
// Version 2 added target_prob_meta, which names the probability layout
// explicitly; a reader must consult it (or the version) before touching
// target_probs, because the stick stream is <u1 with the same shape as the
// version-1 i8 stream but a completely different meaning.
// Version 3 added target_sel_meta (the selection rules that produced counts)
// and, when enabled, target_tail_meta/target_tail_poly (the shape of the tail
// beyond the last kept id).
static constexpr int32_t TARGET_CODEC_VERSION = 3;

// per-document accumulation across chunks
struct target_doc {
    std::vector<uint32_t> ids;    // kept ids, position order, descending probability
    std::vector<float>    probs;  // parallel to ids
    std::vector<uint16_t> counts; // kept ids per position
    std::vector<float>    lse;    // logsumexp of the full vocabulary, per position
    std::vector<float>    tail_poly; // 5 per position when the tail is on: c0..c3, band mass
    std::vector<uint8_t>  ce_flag;   // 1 per position: the gold token fell outside the kept set
    std::vector<float>    ce;        // cross-entropy of the gold token, for flagged positions only
    int32_t               n_vocab = 0;
};

using bit_writer = targetprob::bit_writer;

// --target-probs-dtype -> targetprob::mode, or -1 for an unknown name.
static int32_t target_probs_mode(const std::string & name) {
    if (name == "f16") {
        return targetprob::MODE_F16;
    }
    if (name == "i8") {
        return targetprob::MODE_I8;
    }
    if (name == "log") {
        return targetprob::MODE_STICK;
    }
    return -1;
}

// Orders the heap so that its top (front) is the *worst* candidate kept so far.
// Equal logits break on the lower id, so a re-dump of the same document produces
// a byte-identical stream and the CRCs stay comparable.
struct target_worst_first {
    bool operator()(const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) const {
        if (a.first != b.first) {
            return a.first > b.first; // a is better than b
        }
        return a.second < b.second;
    }
};

// One kept candidate at a time: the heap holds the best top_k logits seen so
// far, and its front is the worst of them.
static inline void target_push(
        std::vector<std::pair<float, int32_t>> & heap, float val, int32_t idx, int32_t top_k) {
    if ((int32_t) heap.size() < top_k) {
        heap.emplace_back(val, idx);
        std::push_heap(heap.begin(), heap.end(), target_worst_first{});
        return;
    }

    const auto & w = heap.front();
    if (val > w.first || (val == w.first && idx < w.second)) {
        std::pop_heap(heap.begin(), heap.end(), target_worst_first{});
        heap.back() = { val, idx };
        std::push_heap(heap.begin(), heap.end(), target_worst_first{});
    }
}

// The ranked candidates of one position, descending by logit. Everything the
// heap holds is materialised, because the selection rules read past the nucleus
// and the tail fit reads past the kept set; which of them are kept is decided by
// the caller (targetsel::select_count).
static inline void target_finish(
        std::vector<std::pair<float, int32_t>> & heap,
        uint32_t * out_ids, float * out_probs, int32_t & out_k, float lse) {
    std::sort(heap.begin(), heap.end(), [](const auto & a, const auto & b) {
        if (a.first != b.first) {
            return a.first > b.first;
        }
        return a.second < b.second;
    });

    int32_t k = 0;
    for (const auto & c : heap) {
        out_ids[k]   = (uint32_t) c.second;
        out_probs[k] = (float) std::exp((double) c.first - (double) lse);
        ++k;
    }
    out_k = k;
}

// Rows are split into blocks that fit in L1. Each block is walked twice: once
// for its maximum, then once for the partition function and the candidates.
// The second walk re-reads the block from cache, so the row still costs a single
// trip through memory instead of the two full passes a max-first formulation
// would make.
static constexpr int32_t TARGET_BLOCK = 4096;

// Terms more than this many nats below the maximum are dropped from the sum.
// This is a numerical guard, not a shortcut: on real rows only about 0.06% of
// the vocabulary falls below it, because the partition function is set by the
// bulk of the distribution rather than by its head. Even 2^18 of the smallest
// surviving terms add up to less than 1e-8 of the total.
static constexpr float TARGET_TAIL_CUT = -30.0f;

// 2^f on (-1, 0], degree 6 minimax fit, max relative error 4.4e-9. Written as
// plain arithmetic over the exponent split so that it costs a handful of FMAs
// and no libm call - a call pins the lanes to scalar registers.
//
// The clamp keeps 2^k inside the normal f32 range: everything below -87 nats
// is under 1e-37 of the maximum and cannot influence a sum that is at least 1.
static inline float target_exp_neg(float x) {
    x = x < -87.0f ? -87.0f : x;

    const float t  = x * 1.4426950408889634f; // x * log2(e)
    const float kf = (float) (int32_t) t;    // truncation toward zero; t <= 0
    const float f  = t - kf;                 // (-1, 0]

    float p = 1.084172015e-04f;
    p = p*f + 1.272400007e-03f;
    p = p*f + 9.575735726e-03f;
    p = p*f + 5.548836111e-02f;
    p = p*f + 2.402235655e-01f;
    p = p*f + 6.931469507e-01f;
    p = p*f + 9.999999956e-01f;

    const uint32_t bits = (uint32_t) ((int32_t) kf + 127) << 23;
    float sc;
    memcpy(&sc, &bits, sizeof(sc));
    return p * sc;
}

#if TARGET_HAVE_AVX2
static inline TARGET_AVX2_ATTR __m256 target_exp_neg8(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.0f));

    const __m256 t  = _mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f));
    const __m256i k = _mm256_cvttps_epi32(t);          // truncation, t <= 0
    const __m256  r  = _mm256_sub_ps(t, _mm256_cvtepi32_ps(k)); // (-1, 0]

    __m256 p = _mm256_set1_ps(1.084172015e-04f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.272400007e-03f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(9.575735726e-03f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.548836111e-02f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(2.402235655e-01f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(6.931469507e-01f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(9.999999956e-01f));

    const __m256 sc = _mm256_castsi256_ps(
            _mm256_slli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(p, sc);
}

static inline TARGET_AVX2_ATTR float target_hmax8(__m256 v) {
    __m128 a = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_max_ps(a, _mm_movehl_ps(a, a));
    a = _mm_max_ss(a, _mm_shuffle_ps(a, a, 1));
    return _mm_cvtss_f32(a);
}

// The selection is the reason this is not simply a max and a sum: the top-k has
// to come out of the same walk, and a heap update per element is what makes the
// original loop expensive. Instead the eight lanes are tested as a group - one
// horizontal max against the current worst kept candidate - and the lanes are
// only walked when that group can still contribute. On a peaked row the test
// fails for all but a handful of groups, so the heap costs one compare per eight
// logits and the arithmetic stays in vector registers.
static TARGET_AVX2_ATTR void target_row_avx2(
        const float * logits, int32_t n_vocab, int32_t heap_k,
        std::vector<std::pair<float, int32_t>> & heap,
        uint32_t * out_ids, float * out_probs, int32_t & out_k, float & out_lse) {
    heap.clear();
    heap.reserve(heap_k);

    double s    = 0.0;
    float  m    = -FLT_MAX;
    float  pmin = -FLT_MAX; // smallest logit currently kept

    for (int32_t base = 0; base < n_vocab; base += TARGET_BLOCK) {
        const int32_t n = std::min<int32_t>(TARGET_BLOCK, n_vocab - base);
        const float * z = logits + base;

        __m256 vmax = _mm256_set1_ps(-FLT_MAX);
        int32_t i = 0;
        for (; i + 8 <= n; i += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(z + i));
        }
        float mb = target_hmax8(vmax);
        for (; i < n; ++i) {
            mb = z[i] > mb ? z[i] : mb;
        }
        // a new block maximum rescales what is already summed; rare enough that
        // the accurate libm exp is fine here
        if (mb > m) {
            s *= std::exp((double) m - (double) mb);
            m  = mb;
        }

        const __m256  vm = _mm256_set1_ps(m);
        const __m256  vc = _mm256_set1_ps(TARGET_TAIL_CUT);
        __m256d a0 = _mm256_setzero_pd();
        __m256d a1 = _mm256_setzero_pd();

        i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256 v = _mm256_loadu_ps(z + i);
            const __m256 d = _mm256_sub_ps(v, vm);
            __m256 p = target_exp_neg8(d);
            p = _mm256_and_ps(p, _mm256_cmp_ps(d, vc, _CMP_GT_OQ));

            // f64 lanes rather than one f32 accumulator: 2048 terms per lane at
            // block granularity would leave ~3e-5 of relative error, which is
            // larger than the f16 the probabilities are stored as
            a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm256_castps256_ps128(p)));
            a1 = _mm256_add_pd(a1, _mm256_cvtps_pd(_mm256_extractf128_ps(p, 1)));

            if ((int32_t) heap.size() < heap_k || target_hmax8(v) >= pmin) {
                for (int32_t k = 0; k < 8; ++k) {
                    target_push(heap, z[i + k], base + i + k, heap_k);
                }
                pmin = (int32_t) heap.size() < heap_k ? -FLT_MAX : heap.front().first;
            }
        }

        const __m256d vs = _mm256_add_pd(a0, a1);
        const __m128d h  = _mm_add_pd(_mm256_castpd256_pd128(vs), _mm256_extractf128_pd(vs, 1));
        s += _mm_cvtsd_f64(_mm_hadd_pd(h, h));

        for (; i < n; ++i) {
            const float d = z[i] - m;
            if (d > TARGET_TAIL_CUT) {
                s += (double) target_exp_neg(d);
            }
            target_push(heap, z[i], base + i, heap_k);
            pmin = (int32_t) heap.size() < heap_k ? -FLT_MAX : heap.front().first;
        }
    }

    out_lse = m + (float) std::log(s > 0.0 ? s : 1.0);
    target_finish(heap, out_ids, out_probs, out_k, out_lse);
}
#endif

// Portable version of the same walk: the eight lanes are written out so a
// compiler with no intrinsics in reach can still keep them side by side, and
// the group test keeps the heap off the hot path. This is what non-x86 builds
// and builds without AVX2 use.
static void target_row_scalar(
        const float * logits, int32_t n_vocab, int32_t heap_k,
        std::vector<std::pair<float, int32_t>> & heap,
        uint32_t * out_ids, float * out_probs, int32_t & out_k, float & out_lse) {
    heap.clear();
    heap.reserve(heap_k);

    double s    = 0.0;
    float  m    = -FLT_MAX;
    float  pmin = -FLT_MAX;

    for (int32_t base = 0; base < n_vocab; base += TARGET_BLOCK) {
        const int32_t n = std::min<int32_t>(TARGET_BLOCK, n_vocab - base);
        const float * z = logits + base;

        float mb = -FLT_MAX;
        for (int32_t i = 0; i < n; ++i) {
            mb = z[i] > mb ? z[i] : mb;
        }
        if (mb > m) {
            s *= std::exp((double) m - (double) mb);
            m  = mb;
        }

        const int32_t n8 = (n / 8) * 8;
        for (int32_t i = 0; i < n8; i += 8) {
            const float * q = z + i;

            const float d0 = q[0] - m, d1 = q[1] - m, d2 = q[2] - m, d3 = q[3] - m;
            const float d4 = q[4] - m, d5 = q[5] - m, d6 = q[6] - m, d7 = q[7] - m;

            const float e0 = target_exp_neg(d0), e1 = target_exp_neg(d1);
            const float e2 = target_exp_neg(d2), e3 = target_exp_neg(d3);
            const float e4 = target_exp_neg(d4), e5 = target_exp_neg(d5);
            const float e6 = target_exp_neg(d6), e7 = target_exp_neg(d7);

            s += (double) (((d0 > TARGET_TAIL_CUT ? e0 : 0.0f) + (d1 > TARGET_TAIL_CUT ? e1 : 0.0f)) +
                           ((d2 > TARGET_TAIL_CUT ? e2 : 0.0f) + (d3 > TARGET_TAIL_CUT ? e3 : 0.0f))) +
                 (double) (((d4 > TARGET_TAIL_CUT ? e4 : 0.0f) + (d5 > TARGET_TAIL_CUT ? e5 : 0.0f)) +
                           ((d6 > TARGET_TAIL_CUT ? e6 : 0.0f) + (d7 > TARGET_TAIL_CUT ? e7 : 0.0f)));

            const float g = std::max(std::max(std::max(q[0], q[1]), std::max(q[2], q[3])),
                                     std::max(std::max(q[4], q[5]), std::max(q[6], q[7])));
            if ((int32_t) heap.size() < heap_k || g >= pmin) {
                for (int32_t k = 0; k < 8; ++k) {
                    target_push(heap, q[k], base + i + k, heap_k);
                }
                pmin = (int32_t) heap.size() < heap_k ? -FLT_MAX : heap.front().first;
            }
        }

        for (int32_t i = n8; i < n; ++i) {
            const float d = z[i] - m;
            if (d > TARGET_TAIL_CUT) {
                s += (double) target_exp_neg(d);
            }
            target_push(heap, z[i], base + i, heap_k);
            pmin = (int32_t) heap.size() < heap_k ? -FLT_MAX : heap.front().first;
        }
    }

    out_lse = m + (float) std::log(s > 0.0 ? s : 1.0);
    target_finish(heap, out_ids, out_probs, out_k, out_lse);
}

// The next-token distribution of one position, truncated and capped.
//
// Both walks above produce the same ids and the same counts as the earlier
// per-element formulation; target_lse moves by ~2e-6, which is three orders of
// magnitude below the f16 the probabilities are quantized to.
// Which inner loop runs. LLAMA_DUMP_TARGET_LOOP=portable forces the fallback so a
// test can dump one document through both and compare them; it is not a tuning
// knob, and asking for avx2 on a machine without it still falls back.
static bool target_loop_forced_portable() {
    static const bool forced = [] {
        const char * e = getenv("LLAMA_DUMP_TARGET_LOOP");
        return e != nullptr && strcmp(e, "portable") == 0;
    }();
    return forced;
}

static bool target_uses_avx2() {
#if defined(TARGET_HAVE_AVX2) && defined(TARGET_AVX2_ATTR)
    if (target_loop_forced_portable()) {
        return false;
    }
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
#elif defined(TARGET_HAVE_AVX2)
    return !target_loop_forced_portable(); // MSVC with /arch:AVX2
#else
    return false;
#endif
}

static void target_row(
        const float * logits, int32_t n_vocab, int32_t heap_k,
        std::vector<std::pair<float, int32_t>> & heap,
        uint32_t * out_ids, float * out_probs, int32_t & out_k, float & out_lse) {
#if defined(TARGET_HAVE_AVX2)
    if (target_uses_avx2()) {
        target_row_avx2(logits, n_vocab, heap_k, heap, out_ids, out_probs, out_k, out_lse);
        return;
    }
#endif
    target_row_scalar(logits, n_vocab, heap_k, heap, out_ids, out_probs, out_k, out_lse);
}

// The candidates ranked strictly below the head's worst, best first.
//
// The tail fit needs ranks cnt+1 .. k+tail_n. Ranking top_k+tail_n candidates in
// one heap makes every row pay for the deepest ranks: the heap cutoff drops to
// the (top_k+tail_n)-th logit, far more candidates clear the inner loop's group
// test, and each insertion sifts a heap five times larger. Only `need` ranks are
// actually missing on top of the head, and `need` is at most tail_n.
//
// The selection is exact. A buffer holds the best candidates seen so far; when
// it grows past twice what is needed it is cut back to `need` and the gate moves
// up to the worst survivor. Anything dropped there is worse than `need`
// candidates that are still in hand, so it cannot belong to the answer, and
// everything below the gate is dropped for the same reason.
//
// The gate is what keeps this cheap: `thr` rises to the need-th best after the
// first few thousand elements, so the group test rejects almost every eight-lane
// block without touching the lanes. The first pass is gated at -inf, which is
// what lets the cutoff be established without guessing: it costs the couple of
// thousand elements it takes to fill the buffer once.
static void target_tail_collect_finish(
        std::vector<std::pair<float, int32_t>> & buf, int32_t need) {
    if ((int32_t) buf.size() > need) {
        std::nth_element(buf.begin(), buf.begin() + need, buf.end(), target_worst_first{});
        buf.resize((size_t) need);
    }
    // target_worst_first is the "ranks before" order, so this is best first
    std::sort(buf.begin(), buf.end(), target_worst_first{});
}

static TARGET_AVX2_ATTR void target_tail_collect_avx2(
        const float * logits, int32_t n_vocab, float lim_logit, int32_t lim_id,
        int32_t need, std::vector<std::pair<float, int32_t>> & buf) {
    buf.clear();
    float thr = -FLT_MAX;
    const size_t cap = (size_t) need * 2u + 16u;

    const auto push = [&](float v, int32_t idx) {
        if (v > lim_logit || (v == lim_logit && idx <= lim_id)) {
            return; // belongs to the head
        }
        if (v < thr) {
            return;
        }
        buf.emplace_back(v, idx);
        if (buf.size() >= cap) {
            std::nth_element(buf.begin(), buf.begin() + need, buf.end(), target_worst_first{});
            buf.resize((size_t) need);
            float w = FLT_MAX;
            for (const auto & e : buf) {
                w = e.first < w ? e.first : w;
            }
            thr = w;
        }
    };

    for (int32_t base = 0; base < n_vocab; base += TARGET_BLOCK) {
        const int32_t n = std::min<int32_t>(TARGET_BLOCK, n_vocab - base);
        const float * z = logits + base;

        int32_t i = 0;
        for (; i + 8 <= n; i += 8) {
            if (target_hmax8(_mm256_loadu_ps(z + i)) < thr) {
                continue; // no lane in this group can clear the gate
            }
            for (int32_t k = 0; k < 8; ++k) {
                push(z[i + k], base + i + k);
            }
        }
        for (; i < n; ++i) {
            push(z[i], base + i);
        }
    }
    target_tail_collect_finish(buf, need);
}

static void target_tail_collect_scalar(
        const float * logits, int32_t n_vocab, float lim_logit, int32_t lim_id,
        int32_t need, std::vector<std::pair<float, int32_t>> & buf) {
    buf.clear();
    float thr = -FLT_MAX;
    const size_t cap = (size_t) need * 2u + 16u;

    const auto push = [&](float v, int32_t idx) {
        if (v > lim_logit || (v == lim_logit && idx <= lim_id)) {
            return;
        }
        if (v < thr) {
            return;
        }
        buf.emplace_back(v, idx);
        if (buf.size() >= cap) {
            std::nth_element(buf.begin(), buf.begin() + need, buf.end(), target_worst_first{});
            buf.resize((size_t) need);
            float w = FLT_MAX;
            for (const auto & e : buf) {
                w = e.first < w ? e.first : w;
            }
            thr = w;
        }
    };

    for (int32_t base = 0; base < n_vocab; base += TARGET_BLOCK) {
        const int32_t n = std::min<int32_t>(TARGET_BLOCK, n_vocab - base);
        const float * z = logits + base;
        for (int32_t i = 0; i < n; ++i) {
            push(z[i], base + i);
        }
    }
    target_tail_collect_finish(buf, need);
}

// Fill out_ids/out_probs with the `need` candidates ranked below the head's
// worst, best first. `lse` is the row's partition function, so the values land
// in the same probability domain target_row produced.
static void target_row_tail(
        const float * logits, int32_t n_vocab, float lim_logit, int32_t lim_id,
        int32_t need, float lse,
        std::vector<std::pair<float, int32_t>> & buf,
        uint32_t * out_ids, float * out_probs, int32_t & out_n) {
    out_n = 0;
    if (need <= 0 || logits == nullptr) {
        return;
    }

#if defined(TARGET_HAVE_AVX2)
    if (target_uses_avx2()) {
        target_tail_collect_avx2(logits, n_vocab, lim_logit, lim_id, need, buf);
    } else
#endif
    {
        target_tail_collect_scalar(logits, n_vocab, lim_logit, lim_id, need, buf);
    }

    out_n = (int32_t) buf.size();
    for (int32_t i = 0; i < out_n; ++i) {
        out_ids[i]   = (uint32_t) buf[i].second;
        out_probs[i] = (float) std::exp((double) buf[i].first - (double) lse);
    }
}

// Scratch buffers for one chunk, kept across chunks so a document does not
// allocate a few MB per chunk and throw it away again.
struct target_scratch {
    std::vector<uint32_t> ids;
    std::vector<float>    prb;
    std::vector<int32_t>  cnt;
    std::vector<float>    lse;
    std::vector<int32_t>  keep;      // ids kept per row, decided in the worker
    std::vector<float>    poly;      // 5 per row: c0..c3, band mass
    std::vector<uint8_t>  ce_out;    // 1 per row: gold outside the kept set
    std::vector<float>    ce_val;    // 1 per row: CE, valid when ce_out is set
};

// Collect the targets of one chunk. Rows are independent, so they split across
// threads; each thread keeps its own heap.
//
// Everything that is a function of a single row - which ids to keep, the tail
// fit, the gold's cross-entropy and whether it lies outside the kept set -
// runs in the worker that produced the row. Only the compaction into the
// document's flat arrays is left on the calling thread, because that is where
// row order has to be preserved; it is a handful of memcpys per row.
//
// The heap holds heap_k candidates: the selection rules can reach past top_k
// (min-ids), and the tail fit reaches tail_n ranks past the kept count, so the
// row pass has to rank that many.
static void extract_targets(
        struct llama_context * ctx, int32_t n_chunk, int32_t n_vocab,
        const targetsel::rules & rules, int32_t heap_k,
        int32_t tail_n, int32_t tail_degree,
        const int32_t * gold, bool want_ce, int32_t n_threads,
        target_scratch & sc, target_doc & out) {
    if (n_chunk <= 0) {
        return;
    }

    const size_t rows   = (size_t) n_chunk;
    // storage per row: the head candidates, then the tail ranks appended after
    // them, so a row is one contiguous descending run as the fit expects
    const size_t stride = (size_t) heap_k + (size_t) std::max(0, tail_n);

    if (sc.ids.size() < rows * stride) {
        sc.ids.resize(rows * stride);
        sc.prb.resize(rows * stride);
    }
    sc.cnt.assign(rows, 0);
    sc.lse.assign(rows, 0.0f);
    sc.keep.assign(rows, 0);
    sc.ce_out.assign(rows, 0);
    sc.ce_val.assign(rows, -1.0f);
    if (tail_n > 0) {
        sc.poly.assign(rows * 5u, 0.0f);
    }

    const auto run = [&](int32_t lo, int32_t hi) {
        std::vector<std::pair<float, int32_t>> heap;
        std::vector<std::pair<float, int32_t>> tail;
        for (int32_t r = lo; r < hi; ++r) {
            const float * z = llama_get_logits_ith(ctx, r);
            if (z == nullptr) {
                continue;
            }

            float * pr = sc.prb.data() + (size_t) r * stride;
            target_row(z, n_vocab, heap_k, heap,
                       sc.ids.data() + (size_t) r * stride, pr,
                       sc.cnt[r], sc.lse[r]);

            // select_count only reads the first top_k values, so the head alone
            // decides the kept count. The tail window then needs whatever ranks
            // the head does not already cover.
            int32_t cand = sc.cnt[r];
            const int32_t k = targetsel::select_count(pr, cand, rules);
            sc.keep[r] = k;

            if (tail_n > 0 && k + tail_n > cand && cand < n_vocab && !heap.empty()) {
                int32_t added = 0;
                target_row_tail(z, n_vocab, heap.back().first, heap.back().second,
                                k + tail_n - cand, sc.lse[r], tail,
                                sc.ids.data() + (size_t) r * stride + cand,
                                pr + cand, added);
                cand += added;
            }

            if (tail_n > 0) {
                float * slot = sc.poly.data() + (size_t) r * 5u;
                const int32_t m = std::max(0, std::min(tail_n, cand - k));
                const targettail::fit_result f = targettail::fit(pr + k, m, k + 1, tail_degree);
                if (f.ok) {
                    for (int j = 0; j < 4; ++j) {
                        slot[j] = (float) f.c[j];
                    }
                    slot[4] = (float) f.band_mass;
                }
            }

            // CE is only stored where it is *not* already recoverable: when the
            // gold token is among the kept ids its probability is in
            // target_probs, so a consumer reads it there instead (labels carries
            // the id either way).
            if (want_ce && gold != nullptr) {
                const int32_t g = gold[r];
                if (!(g >= 0 && g < n_vocab)) {
                    continue;
                }
                const double ce = (double) sc.lse[r] - (double) z[g];
                bool outside = true;
                const uint32_t * row_ids = sc.ids.data() + (size_t) r * stride;
                for (int32_t j = 0; j < k; ++j) {
                    if ((int32_t) row_ids[j] == g) {
                        outside = false;
                        break;
                    }
                }
                sc.ce_out[r] = outside ? 1 : 0;
                if (outside) {
                    sc.ce_val[r] = (float) ce;
                }
            }
        }
    };

    const int32_t nthreads = std::max<int32_t>(1, std::min<int32_t>(n_threads, n_chunk));
    if (nthreads <= 1) {
        run(0, n_chunk);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nthreads);
        const int32_t step = (n_chunk + nthreads - 1) / nthreads;
        for (int32_t t = 0; t < nthreads; ++t) {
            const int32_t lo = t*step;
            const int32_t hi = std::min(n_chunk, lo + step);
            if (lo >= hi) {
                break;
            }
            pool.emplace_back(run, lo, hi);
        }
        for (auto & th : pool) {
            th.join();
        }
    }

    // compaction, in row order
    size_t n_keep = 0;
    for (size_t r = 0; r < rows; ++r) {
        n_keep += (size_t) sc.keep[r];
    }
    out.counts.reserve(out.counts.size() + rows);
    out.lse.reserve(out.lse.size() + rows);
    out.ids.reserve(out.ids.size() + n_keep);
    out.probs.reserve(out.probs.size() + n_keep);
    if (want_ce) {
        out.ce_flag.reserve(out.ce_flag.size() + rows);
        out.ce.reserve(out.ce.size() + rows);
    }
    if (tail_n > 0) {
        out.tail_poly.reserve(out.tail_poly.size() + rows * 5u);
    }

    for (size_t r = 0; r < rows; ++r) {
        const int32_t k = sc.keep[r];
        out.counts.push_back((uint16_t) k);
        out.lse.push_back(sc.lse[r]);

        const uint32_t * src_ids = sc.ids.data() + r * stride;
        const float *    src_pr  = sc.prb.data() + r * stride;
        out.ids.insert(out.ids.end(), src_ids, src_ids + k);
        out.probs.insert(out.probs.end(), src_pr, src_pr + k);

        if (want_ce) {
            out.ce_flag.push_back(sc.ce_out[r]);
            if (sc.ce_out[r]) {
                out.ce.push_back(sc.ce_val[r]);
            }
        }
    }

    if (tail_n > 0) {
        out.tail_poly.insert(out.tail_poly.end(), sc.poly.begin(), sc.poly.begin() + rows * 5u);
    }
}

// The table for one document: its kept ids by descending frequency, ties on the
// lower id. Every depth is a prefix of this one ordering, which is why the auto
// depth can be evaluated without rebuilding anything.
// Counting sort over the vocabulary rather than a sort of every occurrence:
// the document's id stream is O(tokens * ids_per_position) and sorting it cost
// O(n log n) per document, which dominated the packing phase on long documents.
// The pairs produced are the same ones the sort produced - one per distinct id,
// ascending by id - so the comparator below yields the identical table.
static std::vector<uint32_t> target_build_table(
        const std::vector<uint32_t> & ids, size_t max_entries, int32_t n_vocab) {
    std::vector<uint32_t> counts((size_t) std::max(1, n_vocab), 0);
    for (uint32_t id : ids) {
        if ((int32_t) id < n_vocab) {
            ++counts[id];
        }
    }

    std::vector<std::pair<uint32_t, uint32_t>> by_count; // (count, id)
    by_count.reserve((size_t) n_vocab);
    for (int32_t id = 0; id < n_vocab; ++id) {
        if (counts[(size_t) id] != 0) {
            by_count.emplace_back(counts[(size_t) id], (uint32_t) id);
        }
    }

    const auto cmp = [](const std::pair<uint32_t, uint32_t> & a, const std::pair<uint32_t, uint32_t> & b) {
        if (a.first != b.first) {
            return a.first > b.first;
        }
        return a.second < b.second;
    };

    const size_t n = std::min(by_count.size(), max_entries);
    std::partial_sort(by_count.begin(), by_count.begin() + n, by_count.end(), cmp);

    std::vector<uint32_t> tbl(n);
    for (size_t i = 0; i < n; ++i) {
        tbl[i] = by_count[i].second;
    }
    return tbl;
}

static int32_t target_code_bits(uint32_t rank, size_t depth) {
    if (rank < (uint32_t) TARGET_TIER1) {
        return 8;
    }
    if (depth >= (size_t) TARGET_TIER2 && rank < (uint32_t) TARGET_TIER2) {
        return 12;
    }
    if (depth >= (size_t) TARGET_TIER3 && rank < (uint32_t) TARGET_TIER3) {
        return 16;
    }
    return 3 + TARGET_TAIL_PAYLOAD_BITS;
}

static void target_put_code(bit_writer & w, uint32_t id, uint32_t rank, size_t depth) {
    if (rank < (uint32_t) TARGET_TIER1) {
        w.put(0u, 1);
        w.put(rank, 7);
    } else if (depth >= (size_t) TARGET_TIER2 && rank < (uint32_t) TARGET_TIER2) {
        w.put(2u, 2);
        w.put(rank - (uint32_t) TARGET_TIER1, 10);
    } else if (depth >= (size_t) TARGET_TIER3 && rank < (uint32_t) TARGET_TIER3) {
        w.put(6u, 3);
        w.put(rank - (uint32_t) TARGET_TIER2, 13);
    } else {
        w.put(7u, 3);
        w.put(id, TARGET_TAIL_PAYLOAD_BITS);
    }
}

// Pack one document's targets into npz entries.
// table_depth == 0 means auto: pick the depth minimizing packed-id bytes plus
// the 4-byte-per-entry table, over this document's actual codes.
static bool add_target_arrays(
        std::vector<std::pair<std::string, std::vector<uint8_t>>> & entries,
        const target_doc & d,
        const targetsel::rules & rules, int32_t table_depth,
        int32_t probs_mode, int32_t prob_bits, int32_t tail_n, int32_t tail_degree) {
    if (d.counts.empty()) {
        return true;
    }

    const std::vector<uint32_t> tbl = target_build_table(d.ids, (size_t) TARGET_TIER3, d.n_vocab);

    std::unordered_map<uint32_t, uint32_t> lut;
    lut.reserve(tbl.size() * 2 + 16);
    for (uint32_t i = 0; i < (uint32_t) tbl.size(); ++i) {
        lut.emplace(tbl[i], i);
    }

    const uint32_t NOT_IN_TABLE = 0xFFFFFFFFu;
    std::vector<uint32_t> rank(d.ids.size(), NOT_IN_TABLE);
    for (size_t i = 0; i < d.ids.size(); ++i) {
        const auto it = lut.find(d.ids[i]);
        if (it != lut.end()) {
            rank[i] = it->second;
        }
    }

    size_t depth = (size_t) table_depth;
    if (depth == 0) {
        size_t best = SIZE_MAX;
        for (size_t cand : { (size_t) TARGET_TIER1, (size_t) TARGET_TIER2, (size_t) TARGET_TIER3 }) {
            size_t bits = 0;
            for (size_t i = 0; i < d.ids.size(); ++i) {
                bits += (size_t) target_code_bits(rank[i], cand);
            }
            const size_t bytes = (bits + 7) / 8 + 4 * std::min(cand, tbl.size());
            if (bytes < best) {
                best  = bytes;
                depth = cand;
            }
        }
    }

    bit_writer bw;
    bw.buf.reserve(d.ids.size() * 2);
    for (size_t i = 0; i < d.ids.size(); ++i) {
        target_put_code(bw, d.ids[i], rank[i], depth);
    }
    bw.flush();

    // store only the part of the table the codes can actually reference
    const size_t n_tbl = std::min(depth, tbl.size());

    // flags: bit 0 is the version-1 absolute-log i8 mode, bit 1 is the stick
    // layout (which target_prob_meta describes in full). They are mutually
    // exclusive so that a reader which predates version 2 cannot mistake a
    // packed stick stream for one value per id: it sees bit 0 clear with a <u1
    // dtype and fails loudly on the mass instead of decoding plausible garbage.
    const int32_t prob_flags = (probs_mode == targetprob::MODE_I8    ? 1 : 0) |
                               (probs_mode == targetprob::MODE_STICK ? 2 : 0);

    std::vector<int32_t> meta = {
        TARGET_CODEC_VERSION,
        (int32_t) std::lround((double) rules.top_p * 1000.0),
        rules.top_k,
        (int32_t) depth,
        (int32_t) d.ids.size(),
        prob_flags,
    };

    entries.push_back({ "target_meta",
            make_npy("<i4", { (int64_t) meta.size() }, meta.data(), meta.size() * sizeof(int32_t)) });

    // the rules that produced target_counts, so a reader can tell a nucleus cut
    // from a floor and can reproduce either. min_p is in millionths.
    const std::vector<int32_t> smeta = {
        rules.min_ids,
        (int32_t) std::llround((double) rules.min_p * 1000000.0),
        rules.extra_ids,
        rules.extra_min,
        rules.extra_max,
        (tail_n > 0 && !d.tail_poly.empty()) ? 1 : 0,
    };
    entries.push_back({ "target_sel_meta",
            make_npy("<i4", { (int64_t) smeta.size() }, smeta.data(), smeta.size() * sizeof(int32_t)) });

    if (tail_n > 0 && !d.tail_poly.empty()) {
        const std::vector<int32_t> tmeta = { tail_n, tail_degree, d.n_vocab };
        std::vector<ggml_fp16_t>    half(d.tail_poly.size());
        ggml_fp32_to_fp16_row(d.tail_poly.data(), half.data(), (int64_t) d.tail_poly.size());

        entries.push_back({ "target_tail_meta",
                make_npy("<i4", { (int64_t) tmeta.size() }, tmeta.data(), tmeta.size() * sizeof(int32_t)) });
        entries.push_back({ "target_tail_poly",
                make_npy("<f2", { (int64_t) d.counts.size(), 5 },
                         half.data(), half.size() * sizeof(ggml_fp16_t)) });
    }
    entries.push_back({ "target_counts",
            make_npy("<u2", { (int64_t) d.counts.size() }, d.counts.data(), d.counts.size() * sizeof(uint16_t)) });
    entries.push_back({ "target_lse",
            make_npy("<f4", { (int64_t) d.lse.size() }, d.lse.data(), d.lse.size() * sizeof(float)) });
    entries.push_back({ "target_ids",
            make_npy("<u1", { (int64_t) bw.buf.size() }, bw.buf.data(), bw.buf.size()) });
    entries.push_back({ "target_table",
            make_npy("<u4", { (int64_t) n_tbl }, tbl.data(), n_tbl * sizeof(uint32_t)) });

    // target_prob_meta names the layout so that a reader never has to infer it
    // from dtype and shape, which collide between the version-1 i8 stream and
    // the version-2 stick stream.
    std::vector<int32_t> pmeta = { probs_mode, 0, 0, 0 };

    if (probs_mode == targetprob::MODE_STICK) {
        const double range = targetprob::stick_range_for(d.probs, d.counts);
        const targetprob::stick_params sp{ prob_bits, targetprob::HEAD_BITS, range };
        const std::vector<uint8_t> q = targetprob::stick_encode(d.probs, d.counts, sp);

        pmeta[1] = prob_bits;
        pmeta[2] = (int32_t) std::llround(range * 1000.0);
        pmeta[3] = targetprob::HEAD_BITS;

        entries.push_back({ "target_probs",
                make_npy("<u1", { (int64_t) q.size() }, q.data(), q.size()) });
    } else if (probs_mode == targetprob::MODE_I8) {
        const std::vector<uint8_t> q = targetprob::i8_encode(d.probs);

        entries.push_back({ "target_probs",
                make_npy("<u1", { (int64_t) q.size() }, q.data(), q.size()) });
    } else {
        std::vector<ggml_fp16_t> half(d.probs.size());
        ggml_fp32_to_fp16_row(d.probs.data(), half.data(), (int64_t) d.probs.size());
        entries.push_back({ "target_probs",
                make_npy("<f2", { (int64_t) half.size() }, half.data(), half.size() * sizeof(ggml_fp16_t)) });
    }

    entries.push_back({ "target_prob_meta",
            make_npy("<i4", { (int64_t) pmeta.size() }, pmeta.data(), pmeta.size() * sizeof(int32_t)) });

    // Cross-entropy of the gold token, stored only for the positions where the
    // gold is not among the kept ids: everywhere else it is already recoverable
    // as -ln(p_gold) from target_probs, with the id in labels. The mask is one
    // bit per position (MSB first), so it costs 1/8 byte per position whether or
    // not any position is flagged; the values are f16 because the -16*ln(p) code
    // saturates at 15.9 nats, which is exactly where a lost teacher lives.
    if (!d.ce_flag.empty()) {
        std::vector<uint8_t> mask((d.ce_flag.size() + 7) / 8, 0);
        for (size_t i = 0; i < d.ce_flag.size(); ++i) {
            if (d.ce_flag[i]) {
                mask[i >> 3] = (uint8_t) (mask[i >> 3] | (0x80u >> (i & 7)));
            }
        }
        std::vector<ggml_fp16_t> ce_half(d.ce.size());
        if (!ce_half.empty()) {
            ggml_fp32_to_fp16_row(d.ce.data(), ce_half.data(), (int64_t) d.ce.size());
        }
        entries.push_back({ "target_ce_mask",
                make_npy("<u1", { (int64_t) mask.size() }, mask.data(), mask.size()) });
        entries.push_back({ "target_ce",
                make_npy("<f2", { (int64_t) ce_half.size() }, ce_half.data(),
                         ce_half.size() * sizeof(ggml_fp16_t)) });
    }

    return true;
}

// One array a resumed run needs: its name and, when the caller can pin it, the
// dtype it must be stored as. An empty dtype accepts any.
struct required_entry {
    std::string name;
    std::string dtype;
};

// The npy descr a dtype is stored as. Mirrors dump-io's npy_descr().
static const char * npy_descr_for(const std::string & dtype) {
    if (dtype == "f16") { return "<f2"; }
    if (dtype == "i32") { return "<i4"; }
    if (dtype == "i8")  { return "|i1"; }
    if (dtype == "f32") { return "<f4"; }
    return nullptr;
}

// Read the 'descr' field out of the npy preamble that starts at `off`.
static bool npy_descr_at(FILE * f, long off, std::string & descr) {
    char buf[256];

    if (fseek(f, off, SEEK_SET) != 0) {
        return false;
    }

    const size_t n = fread(buf, 1, sizeof(buf), f);

    if (n < 12) {
        return false;
    }

    // the dict is ascii; 'NUMPY' + version + u16 length precede it
    const std::string head(buf, n);
    const size_t at = head.find("'descr': ");

    if (at == std::string::npos) {
        return false;
    }

    const size_t q0 = head.find('\'', at + 9);
    if (q0 == std::string::npos) {
        return false;
    }

    const size_t q1 = head.find('\'', q0 + 1);
    if (q1 == std::string::npos) {
        return false;
    }

    descr = head.substr(q0 + 1, q1 - q0 - 1);
    return true;
}

// Does this npz already carry every array the current options would write, with
// the dtype they would write it as?
//
// --skip-existing used to check the file name alone, so resuming with different
// options left a directory that mixed two array sets with nothing saying so. The
// dtype matters for the same reason: an i8 tap array and an f16 one have the same
// key, and an i8 array is only usable together with its scales.
static bool npz_has_entries(const std::string & path, const std::vector<required_entry> & entries) {
    FILE * f = fopen(path.c_str(), "rb");
    if (f == nullptr) {
        return false;
    }

    bool ok = false;
    if (fseek(f, -22, SEEK_END) == 0) {
        uint8_t eocd[22];
        if (fread(eocd, 1, sizeof(eocd), f) == sizeof(eocd) && eocd[0] == 'P' && eocd[1] == 'K' && eocd[2] == 0x05 && eocd[3] == 0x06) {
            const uint16_t n_entries = (uint16_t) (eocd[10] | (eocd[11] << 8));
            const uint32_t cd_offset = (uint32_t) (eocd[16] | (eocd[17] << 8) | (eocd[18] << 16) | ((uint32_t) eocd[19] << 24));

            if (fseek(f, (long) cd_offset, SEEK_SET) == 0) {
                // name -> offset of its local header, so the npy preamble can be
                // read from the entry's data
                std::vector<std::pair<std::string, long>> present;
                present.reserve(n_entries);
                bool parsed = true;
                for (uint16_t i = 0; i < n_entries; ++i) {
                    uint8_t h[46];
                    if (fread(h, 1, sizeof(h), f) != sizeof(h)) { parsed = false; break; }
                    const uint16_t fnlen = (uint16_t) (h[28] | (h[29] << 8));
                    const uint16_t extlen = (uint16_t) (h[30] | (h[31] << 8));
                    const uint16_t cmtlen = (uint16_t) (h[32] | (h[33] << 8));
                    const uint32_t local = (uint32_t) (h[42] | (h[43] << 8) | (h[44] << 16) | ((uint32_t) h[45] << 24));
                    std::string name(fnlen, '\0');
                    if (fnlen && fread(&name[0], 1, fnlen, f) != fnlen) { parsed = false; break; }
                    if (extlen && fseek(f, extlen, SEEK_CUR) != 0) { parsed = false; break; }
                    if (cmtlen && fseek(f, cmtlen, SEEK_CUR) != 0) { parsed = false; break; }
                    if (name.size() > 4 && name.compare(name.size() - 4, 4, ".npy") == 0) {
                        name.resize(name.size() - 4);
                    }
                    // 0xffffffff means the real offset is in a zip64 extra field;
                    // a 4 GiB+ entry is not a case --skip-existing has to verify
                    present.emplace_back(name, local == 0xffffffffu ? -1 : (long) local);
                }

                if (parsed) {
                    ok = true;
                    for (const auto & want : entries) {
                        const auto it = std::find_if(present.begin(), present.end(),
                                [&](const std::pair<std::string, long> & p) { return p.first == want.name; });

                        if (it == present.end()) {
                            ok = false;
                            break;
                        }

                        const char * descr = npy_descr_for(want.dtype);
                        if (descr == nullptr || it->second < 0) {
                            continue;
                        }

                        // the local header's name and extra lengths give the data offset
                        uint8_t lh[30];
                        if (fseek(f, it->second, SEEK_SET) != 0 || fread(lh, 1, sizeof(lh), f) != sizeof(lh)) {
                            ok = false;
                            break;
                        }

                        const uint16_t lfnlen = (uint16_t) (lh[26] | (lh[27] << 8));
                        const uint16_t lext   = (uint16_t) (lh[28] | (lh[29] << 8));

                        std::string got;
                        if (!npy_descr_at(f, it->second + 30 + lfnlen + lext, got) || got != descr) {
                            ok = false;
                            break;
                        }
                    }
                }
            }
        }
    }

    fclose(f);
    return ok;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_EMBEDDING)) {
        return 1;
    }

    if (params.model.path.empty()) {
        LOG_ERR("%s: --model is required\n", __func__);
        return 1;
    }
    if (params.jsonl_path.empty()) {
        LOG_ERR("%s: --jsonl is required\n", __func__);
        return 1;
    }
    if (params.dump_format != "plain" && params.dump_format != "roles" && params.dump_format != "turns") {
        LOG_ERR("%s: invalid --dump-format '%s' (expected plain, roles or turns)\n", __func__, params.dump_format.c_str());
        return 1;
    }
    const auto valid_dtype = [](const std::string & d) {
        return d == "f32" || d == "f16" || d == "q8_0";
    };

    if (!valid_dtype(params.dump_dtype)) {
        LOG_ERR("%s: invalid --dump-dtype '%s' (expected f32, f16 or q8_0)\n", __func__, params.dump_dtype.c_str());
        return 1;
    }
    if (!params.dump_hidden_dtype.empty() && !valid_dtype(params.dump_hidden_dtype)) {
        LOG_ERR("%s: invalid --dump-hidden-dtype '%s' (expected f32, f16 or q8_0)\n", __func__, params.dump_hidden_dtype.c_str());
        return 1;
    }

    // the hidden state is not part of the KV cache and stays exact at serving, so
    // by default it follows the general dtype rather than being quantized with it
    const std::string hidden_dtype = params.dump_hidden_dtype.empty() ? params.dump_dtype : params.dump_hidden_dtype;

    // distillation targets: validate the codec parameters, and cap the batching.
    // the target dump asks for logits on every token, and the context keeps
    // n_vocab*n_outputs_max floats on the host for them: 2048 tokens is 2.1 GiB,
    // so a targets run uses a smaller effective batch. the chunk size follows
    // n_outputs_max below, so the graph never reserves fewer rows than are asked
    // for.
    int32_t target_table_depth = 0; // 0 = auto, resolved per document
    if (params.dump_targets) {
        if (!(params.target_top_p > 0.0f && params.target_top_p <= 1.0f)) {
            LOG_ERR("%s: --target-top-p must be in (0, 1], got %g\n", __func__, (double) params.target_top_p);
            return 1;
        }
        // target_counts is u16, so the cap can be anything that fits; 4096 keeps a
        // bad invocation from asking for a heap large enough to stall a document.
        if (params.target_top_k < 1 || params.target_top_k > 4096) {
            LOG_ERR("%s: --target-top-k must be in [1, 4096] (the per-position count is stored as u16), got %d\n",
                    __func__, params.target_top_k);
            return 1;
        }
        if (params.target_table_depth != "auto" &&
            params.target_table_depth != "128" &&
            params.target_table_depth != "1152" &&
            params.target_table_depth != "9344") {
            LOG_ERR("%s: invalid --target-table-depth '%s' (expected auto, 128, 1152 or 9344)\n",
                    __func__, params.target_table_depth.c_str());
            return 1;
        }
        if (target_probs_mode(params.target_probs_dtype) < 0) {
            LOG_ERR("%s: invalid --target-probs-dtype '%s' (expected f16, i8 or log)\n",
                    __func__, params.target_probs_dtype.c_str());
            return 1;
        }
        if (params.target_prob_bits < targetprob::MIN_BITS || params.target_prob_bits > targetprob::MAX_BITS) {
            LOG_ERR("%s: --target-prob-bits must be in [%d, %d] (one code per id, bit-packed), got %d\n",
                    __func__, (int) targetprob::MIN_BITS, (int) targetprob::MAX_BITS, params.target_prob_bits);
            return 1;
        }
        if (!(params.target_min_p >= 0.0f && params.target_min_p <= 1.0f)) {
            LOG_ERR("%s: --target-min-p must be in [0, 1], got %g\n", __func__, (double) params.target_min_p);
            return 1;
        }
        if (params.target_min_ids < 0) {
            LOG_ERR("%s: --target-min-ids must be >= 0, got %d\n", __func__, params.target_min_ids);
            return 1;
        }
        if (params.target_min_ids > params.target_top_k) {
            LOG_WRN("%s: --target-min-ids %d exceeds --target-top-k %d; clamping\n",
                    __func__, params.target_min_ids, params.target_top_k);
            params.target_min_ids = params.target_top_k;
        }
        if (params.target_extra_ids < 0) {
            LOG_ERR("%s: --target-extra-ids must be >= 0, got %d\n", __func__, params.target_extra_ids);
            return 1;
        }
        if (params.target_extra_ids > 0 &&
            (params.target_extra_min < 1 || params.target_extra_max < params.target_extra_min)) {
            LOG_ERR("%s: --target-extra-min/max must satisfy 1 <= min <= max, got %d/%d\n",
                    __func__, params.target_extra_min, params.target_extra_max);
            return 1;
        }
        if (params.target_tail_n < 0 || params.target_tail_n > 4096) {
            LOG_ERR("%s: --target-tail-n must be in [0, 4096], got %d\n", __func__, params.target_tail_n);
            return 1;
        }
        if (params.target_tail_degree < 1 || params.target_tail_degree > targettail::MAX_DEG) {
            LOG_ERR("%s: --target-tail-degree must be in [1, %d], got %d\n",
                    __func__, targettail::MAX_DEG, params.target_tail_degree);
            return 1;
        }
        if (params.target_table_depth != "auto") {
            target_table_depth = std::stoi(params.target_table_depth);
        }

        // Every position keeps a full logits row on both the device and the
        // host, so the batch is bounded by memory rather than by the graph: at a
        // 167k vocabulary 2048 tokens is 1.37 GiB each side. 512 was a
        // conservative default and it costs real throughput - measured on a 31B
        // Q6_K at 66k context, 663 positions/s at 512 against 830 at 2048. 4096
        // trips the CUDA backend on a 32 GB device, so 2048 is the cap.
        const int32_t target_batch_max = std::min<int32_t>(params.n_batch > 0 ? params.n_batch : 512, 2048);
        if (params.n_outputs_max == 0 || params.n_outputs_max > target_batch_max) {
            if (params.n_batch > target_batch_max) {
                LOG_INF("%s: --dump-targets keeps logits for every token; capping the output batch "
                        "to %d tokens (from -b %d)\n", __func__, target_batch_max, params.n_batch);
            }
            params.n_outputs_max = target_batch_max;
        }
    }

    // nextn hidden states require per-token (unpooled) output
    params.embedding   = false;
    params.pooling_type = LLAMA_POOLING_TYPE_NONE;
    params.embd_normalize = -1;

    llama_backend_init();
    llama_numa_init(params.numa);

    // load model and context (IQ4_XS GGUFs and -ngl all are handled here as usual)
    auto llama_init = common_init_from_params(params);

    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();

    if (model == NULL) {
        LOG_ERR("%s: unable to load model\n", __func__);
        return 1;
    }

    if (llama_model_has_encoder(model) && llama_model_has_decoder(model)) {
        LOG_ERR("%s: dumping hidden states of encoder-decoder models is not supported\n", __func__);
        return 1;
    }
    if (!llama_model_has_decoder(model)) {
        LOG_ERR("%s: model has no decoder; hidden-state dump requires a generative model\n", __func__);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_ctx       = llama_n_ctx(ctx);
    const int32_t n_batch     = llama_n_batch(ctx);
    const int32_t n_embd_out  = llama_model_n_embd_out(model);
    const int32_t n_vocab     = (int32_t) llama_vocab_n_tokens(vocab);

    // the selection rules, resolved against this vocabulary. heap_k is how many
    // candidates a row has to rank: top_k for the kept set, plus the tail window
    // the shape fit reads past it.
    targetsel::rules target_rules;
    target_rules.top_p     = params.target_top_p;
    target_rules.top_k     = params.target_top_k;
    target_rules.min_ids   = params.target_min_ids;
    target_rules.min_p     = params.target_min_p;
    target_rules.extra_ids = params.target_extra_ids;
    target_rules.extra_min = params.target_extra_min;
    target_rules.extra_max = params.target_extra_max;

    const int32_t target_tail_n = params.target_tail_n;
    // the heap now holds only the head: top_k candidates, not top_k+tail_n. The
    // ranks the tail window still needs past it come from a bounded second pass.
    const int32_t target_heap_k = std::min<int32_t>(n_vocab, params.target_top_k);

    // a targets chunk requests logits for every one of its tokens, so it cannot
    // exceed the rows the output buffer was sized for
    const int32_t n_chunk_max = params.dump_targets
            ? std::min<int32_t>(n_batch, params.n_outputs_max > 0 ? params.n_outputs_max : 512)
            : n_batch;

    LOG_INF("%s: n_ctx = %d, n_batch = %d, n_embd_out = %d, n_vocab = %d\n",
            __func__, n_ctx, n_batch, n_embd_out, n_vocab);

    if (params.dump_targets) {
        LOG_INF("%s: recording distillation targets: top-p %.3f, top-k %d, table depth %s, %s probabilities\n",
                __func__, (double) params.target_top_p, params.target_top_k,
                params.target_table_depth == "auto" ? "auto" : params.target_table_depth.c_str(),
                params.target_probs_dtype.c_str());
        if (target_probs_mode(params.target_probs_dtype) == targetprob::MODE_STICK) {
            LOG_INF("%s: stick code at %d bits/id, per-document scale in target_prob_meta\n",
                    __func__, params.target_prob_bits);
        }
        LOG_INF("%s: selection: min-ids %d, min-p %g, extra %+d in [%d, %d]\n", __func__,
                params.target_min_ids, (double) params.target_min_p, params.target_extra_ids,
                params.target_extra_min, params.target_extra_max);
        if (params.target_ce) {
            LOG_INF("%s: gold cross-entropy recorded where the gold is outside the kept set\n", __func__);
        }
        if (target_tail_n > 0) {
            LOG_INF("%s: tail shape: degree %d over %d ranks after the kept set (%.1f B/position)\n",
                    __func__, params.target_tail_degree, target_tail_n, 5.0 * sizeof(ggml_fp16_t));
        }
        LOG_INF("%s: target selection uses the %s inner loop\n", __func__,
                target_uses_avx2() ? "avx2" : "portable");
    }

    // per-layer K/V capture. the layers are named explicitly instead of being
    // derived from the architecture, so any model whose attention goes through
    // the standard attention builders (src/llama-graph.cpp) can be recorded.
    // this is what a shared-KV draft head reads - for a Gemma 4 MTP assistant,
    // the two target layers it borrows.
    std::vector<int32_t> kv_layers;
    if (!parse_layer_list(params.dump_kv_layers, llama_model_n_layer(model), kv_layers)) {
        return 1;
    }

    // Activation taps. One registry drives the legacy --dump-kv-layers selection,
    // the generic --taps option and the --dump-ffn-norm alias, so they can be
    // combined freely and only one graph is ever built.
    std::vector<dump_tap_entry> tap_apply_entries; // everything the context captures
    std::vector<dump_tap_entry> tap_entries;       // only the ones this tool materialises

    for (int32_t il : kv_layers) {
        // dtype here is irrelevant: the K/V rows are read through the legacy
        // getters and honours --dump-dtype, which can also be q8_0
        tap_apply_entries.push_back({ LLAMA_DUMP_TAP_K, il, "f32" });
        tap_apply_entries.push_back({ LLAMA_DUMP_TAP_V, il, "f32" });
    }

    {
        std::string taps_spec   = params.dump_taps;
        std::string dtypes_spec = params.dump_taps_dtype;

        if (params.dump_ffn_norm) {
            taps_spec = taps_spec.empty() ? "ffn_norm:all" : taps_spec + ",ffn_norm:all";
        }
        if (!params.dump_ffn_norm_dtype.empty()) {
            const std::string entry = "ffn_norm=" + params.dump_ffn_norm_dtype;
            dtypes_spec = dtypes_spec.empty() ? entry : dtypes_spec + "," + entry;
        }

        if (!taps_spec.empty()) {
            std::string err;

            if (!dump_resolve_taps(model, taps_spec, dtypes_spec, tap_apply_entries, err)) {
                LOG_ERR("%s: %s\n", __func__, err.c_str());
                return 1;
            }

            // the generic entries are the ones this tool writes; the legacy K/V
            // pairs above are written by the K/V path below
            for (const auto & e : tap_apply_entries) {
                if (e.tap != LLAMA_DUMP_TAP_K && e.tap != LLAMA_DUMP_TAP_V) {
                    tap_entries.push_back(e);
                }
            }
        }
    }

    if (!tap_apply_entries.empty()) {
        std::string err;

        if (!dump_apply_taps(ctx, tap_apply_entries, err)) {
            LOG_ERR("%s: --taps failed: %s\n", __func__, err.c_str());
            return 1;
        }

        if (params.dump_max_ctx_bytes != 0) {
            llama_set_dump_budget(ctx, params.dump_max_ctx_bytes);
        }
    }

    if (!tap_entries.empty()) {
        std::map<std::string, size_t> per_tap;
        for (const auto & e : tap_entries) {
            ++per_tap[llama_dump_tap_name(e.tap)];
        }

        std::string summary;
        for (const auto & [name, n] : per_tap) {
            summary += (summary.empty() ? "" : ", ") + name + " (" + std::to_string(n) + " layer(s))";
        }

        LOG_INF("%s: recording activation taps: %s\n", __func__, summary.c_str());

        // Reserve once now so the row widths are known before the first document.
        // That turns an over-budget selection into a startup error instead of a
        // failure in the middle of a long corpus, and lets the per-document budget
        // below be exact. A failure here is not fatal: the first decode reserves
        // anyway and reports then.
        const uint32_t n_reserve = std::min<uint32_t>(n_ctx, llama_n_ubatch(ctx));

        if (llama_graph_reserve(ctx, n_reserve, 1, 1) != nullptr) {
            size_t n_widths    = 0;
            size_t n_per_token = 0;
            size_t n_batch_b   = 0;

            for (const auto & e : tap_entries) {
                uint32_t width = 0;

                if (!llama_get_dump_tap_n_embd(ctx, e.tap, e.layer, &width)) {
                    continue;
                }

                ++n_widths;
                n_per_token += (size_t) width * dump_dtype_size(e.dtype) + (e.dtype == "i8" ? 4 : 0);
                n_batch_b   += (size_t) width * 4;
            }

            if (n_widths != 0) {
                LOG_INF("%s: %zu tap(s) reserved: %.1f MiB host buffer at -b %d, %.1f KiB per token on disk\n",
                        __func__, n_widths,
                        (double) n_batch_b * n_batch / (1024.0*1024.0), n_batch,
                        (double) n_per_token / 1024.0);
            }
        }
    }

    if (!kv_layers.empty()) {
        // a quantized cache type rotates K/V before storing them, and the trainer
        // or draft head this dump feeds reads the model basis, so it has to be
        // asked for explicitly
        if (params.dump_kv_pre_rotation) {
            llama_set_kv_dump_pre_rotation(ctx, true);
        }

        // read the basis back instead of trusting the flag above: the environment
        // can have set it too, and the arrays must be labelled with what they are
        if (llama_get_kv_dump_pre_rotation(ctx)) {
            LOG_INF("%s: recording the K/V rows from the model basis, before any cache-domain transform\n", __func__);
        } else {
            LOG_INF("%s: recording the K/V rows as stored by the KV cache\n", __func__);
        }

        for (size_t i = 0; i < llama_get_kv_dump_n_layers(ctx); ++i) {
            LOG_INF("%s: dumping layer %d: %u K + %u V floats per token\n", __func__,
                    llama_get_kv_dump_layer(ctx, i),
                    llama_get_kv_dump_n_embd_k(ctx, i),
                    llama_get_kv_dump_n_embd_v(ctx, i));
        }
    }

    // Nothing enabled is a mistake, not a request for an archive of input_ids.
    // Every output this tool can produce is listed here; an empty selection used
    // to write a document with only ids and labels, which looks like a complete
    // dump until a consumer tries to read the arrays it wanted.
    if (!params.dump_hidden && kv_layers.empty() && tap_entries.empty() && !params.dump_targets) {
        LOG_ERR("%s: no dump requested (--dump-hidden, --dump-kv-layers, --dump-ffn-norm, --dump-taps, --dump-targets)\n",
                __func__);
        return 1;
    }

    // enable extraction of the post-final-norm hidden state for every token in
    // the batch (unmasked). gemma4 sets res->t_h_nextn to exactly this tensor
    // (src/models/gemma4.cpp), which is what the MTP drafter consumes as inp_h.
    if (params.dump_hidden) {
        llama_set_embeddings_nextn(ctx, true, /*masked=*/ false);

        if (params.dump_hidden_raw) {
            llama_set_embeddings_nextn_raw(ctx, true);
            LOG_INF("%s: dumping the raw pre-norm last-layer hidden\n", __func__);
        }
    }

    if (params.dump_verify_writes) {
#if defined(__linux__)
        LOG_INF("%s: verifying every written document by reading it back from the device "
                "(up to %d attempts)\n", __func__, std::max<int32_t>(1, params.dump_verify_retries));
#else
        LOG_WRN("%s: --dump-verify-writes cannot drop the page cache on this platform, so the "
                "readback may be served from cache and miss a corrupting storage path "
                "(up to %d attempts)\n", __func__, std::max<int32_t>(1, params.dump_verify_retries));
#endif
    }

    // chat templates (jinja) from the model's GGUF metadata
    common_chat_templates_ptr tmpls;
    try {
        tmpls = common_chat_templates_init(model, params.chat_template);
    } catch (const std::exception & e) {
        LOG_ERR("%s: failed to initialize chat template: %s\n", __func__, e.what());
        return 1;
    }

    // read corpus
    std::vector<std::vector<common_chat_msg>> docs;
    if (!read_jsonl_corpus(params.jsonl_path, docs)) {
        return 1;
    }
    LOG_INF("%s: loaded %zu documents from %s\n", __func__, docs.size(), params.jsonl_path.c_str());

    // ensure output dir exists
    if (!fs::exists(params.dump_outdir)) {
        std::error_code ec;
        fs::create_directories(params.dump_outdir, ec);
        if (ec) {
            LOG_ERR("%s: failed to create output dir %s: %s\n", __func__, params.dump_outdir.c_str(), ec.message().c_str());
            return 1;
        }
    }

    common_batch batch(ctx);

    // every array this run would write into a document. --skip-existing checks
    // these rather than the file name, so resuming with different options cannot
    // leave a directory that mixes two array sets with nothing saying so.
    std::vector<required_entry> required_entries = { { "input_ids", "i32" }, { "labels", "i32" } };
    if (params.dump_format == "roles" || params.dump_format == "turns") {
        required_entries.push_back({ "roles", "i32" });
    }
    if (params.dump_format == "turns") {
        required_entries.push_back({ "turn_id", "i32" });
    }
    if (params.dump_hidden) {
        required_entries.push_back({ "hidden", hidden_dtype });
    }
    if (!kv_layers.empty()) {
        required_entries.push_back({ "kv_layers", "i32" });
        required_entries.push_back({ "kv_basis", "i32" });
        for (int32_t il : kv_layers) {
            // v_l is absent for a K-only layer, so only the K side is required
            required_entries.push_back({ "k_l" + std::to_string(il), params.dump_dtype });
        }
    }
    for (const auto & e : tap_entries) {
        const std::string name = dump_tap_array_name(e.tap, e.layer);

        required_entries.push_back({ name, e.dtype });

        // an i8 array is only usable with its scales, so a document written for
        // another dtype is incomplete rather than merely different
        if (e.dtype == "i8") {
            required_entries.push_back({ name + "_scales", "f32" });
        }
    }
    if (params.dump_targets) {
        // the target arrays keep a name-only check: their dtypes move with
        // --target-probs-dtype and were never pinned here
        for (const char * name : { "target_meta", "target_counts", "target_lse",
                                   "target_ids", "target_probs", "target_table",
                                   "target_prob_meta", "target_sel_meta" }) {
            required_entries.push_back({ name, "" });
        }
        if (params.target_ce) {
            required_entries.push_back({ "target_ce_mask", "" });
            required_entries.push_back({ "target_ce", "" });
        }
        if (target_tail_n > 0) {
            required_entries.push_back({ "target_tail_meta", "" });
            required_entries.push_back({ "target_tail_poly", "" });
        }
    }

    const llama_token eos_token = llama_vocab_eos(vocab);

    size_t n_skipped = 0;

    // write-verification bookkeeping, reported at the end of the run
    size_t n_verified = 0;
    size_t n_retried  = 0;
    size_t n_failed   = 0;

    for (size_t doc_idx = 0; doc_idx < docs.size(); ++doc_idx) {
        // document N always maps to the same file, so --skip-existing resumes an
        // interrupted run instead of redoing it.
        // note: build the path as a std::string - a fixed-size buffer silently
        // truncates a long --output-dir and writes the archive elsewhere
        char base[32];
        snprintf(base, sizeof(base), "%06zu.npz", doc_idx);

        const std::string fpath = params.dump_outdir + "/" + base;

        // skip only when the document carries every array this run would write;
        // a file left by a run with different options is replaced, and it is
        // replaced through a verifying write to <name>.part + rename, so a
        // verified document is only ever swapped for another verified one
        bool overwrite = false;
        if (params.dump_skip_existing && fs::exists(fpath)) {
            if (npz_has_entries(fpath, required_entries)) {
                ++n_skipped;
                continue;
            }
            overwrite = true;
            LOG_WRN("%s: doc %zu: %s exists but is missing arrays this run writes "
                    "(--skip-existing with different options); replacing it\n",
                    __func__, doc_idx, fpath.c_str());
        }

        const auto & msgs = docs[doc_idx];

        // apply the chat template (adds generation prompt; tokenization happens next)
        common_chat_templates_inputs inputs;
        inputs.messages          = msgs;
        inputs.add_generation_prompt = true;
        inputs.use_jinja         = params.use_jinja;

        std::string prompt;
        common_chat_msg_delimiters message_delimiters;
        try {
            auto chat_params = common_chat_templates_apply(tmpls.get(), inputs);
            prompt              = chat_params.prompt;
            message_delimiters  = chat_params.message_delimiters;
        } catch (const std::exception & e) {
            LOG_ERR("%s: doc %zu: chat template failed: %s\n", __func__, doc_idx, e.what());
            continue;
        }

        // tokenize with the chat template applied. parse_special must match the
        // server's tokenization (add_special=true, parse_special=true) so that
        // (a) the ids dumped are the real model inputs and (b) the message
        // delimiter tokens match for role/turn extraction.
        std::vector<llama_token> tokens = common_tokenize(vocab, prompt, /*add_special=*/true, /*parse_special=*/true);

        if (tokens.empty()) {
            LOG_WRN("%s: doc %zu: empty after tokenization, skipping\n", __func__, doc_idx);
            continue;
        }

        if ((int32_t) tokens.size() > n_ctx) {
            LOG_ERR("%s: doc %zu: %zu tokens exceed context size %d; increase -c\n",
                    __func__, doc_idx, tokens.size(), n_ctx);
            continue;
        }

        // run the model over the whole sequence in chunks of n_batch
        std::vector<float> hidden;
        hidden.reserve(tokens.size() * (size_t) n_embd_out);

        // distillation targets, accumulated across chunks
        target_doc tgt;
        tgt.n_vocab = n_vocab;

        // per selected layer, the K/V rows accumulated across chunks as
        // [n_total, n_embd_k/v]. a layer that does not produce a tensor (it
        // caches K only, or reuses an earlier layer's K/V) stays empty.
        const size_t n_kv = llama_get_kv_dump_n_layers(ctx);

        std::vector<std::vector<float>> kv_k(n_kv);
        std::vector<std::vector<float>> kv_v(n_kv);

        // activation taps for this document: sized once the graph has been
        // reserved, then filled chunk by chunk
        std::vector<dump_tap_slot> tap_slots;
        bool   tap_pending   = !tap_entries.empty();
        size_t tap_ubatches  = 0;

        // The archive is packed in memory, so a document that cannot fit the
        // budget is refused before the forward pass instead of after it.
        if (!tap_entries.empty() && params.dump_max_doc_bytes != 0) {
            size_t projected = 0;

            for (const auto & e : tap_entries) {
                uint32_t width = 0;

                if (!llama_get_dump_tap_n_embd(ctx, e.tap, e.layer, &width)) {
                    continue;
                }

                projected += (size_t) width * tokens.size() * dump_dtype_size(e.dtype) +
                             (e.dtype == "i8" ? tokens.size()*sizeof(float) : 0);
            }

            if (projected > params.dump_max_doc_bytes) {
                LOG_ERR("%s: doc %zu: the tap arrays alone would need %.1f MiB, over --max-doc-bytes %.1f MiB; "
                        "skipping the document\n",
                        __func__, doc_idx, (double) projected / (1024.0*1024.0),
                        (double) params.dump_max_doc_bytes / (1024.0*1024.0));
                continue;
            }
        }

        // build aligned labels: label[i] = next token id
        std::vector<int32_t> labels(tokens.size());
        for (size_t i = 0; i + 1 < tokens.size(); ++i) {
            labels[i] = tokens[i + 1];
        }
        if (!tokens.empty()) {
            labels[tokens.size() - 1] = eos_token;
        }

        const int64_t n_total = (int64_t) tokens.size();
        int64_t offset = 0;

        // survives across this document's chunks
        target_scratch sc;

        // clear the KV cache so each document starts from a fresh sequence
        llama_memory_clear(llama_get_memory(ctx), true);

        while (offset < n_total) {
            const int64_t n_chunk = std::min<int64_t>(n_chunk_max, n_total - offset);

            batch.clear();
            for (int64_t i = 0; i < n_chunk; ++i) {
                // logits are needed on the last token of the sequence, and on
                // every token when the next-token distributions are recorded;
                // hidden states are extracted for every token regardless
                const bool want_logits = params.dump_targets || (offset + i == n_total - 1);
                batch.add(tokens[offset + i], offset + i, 0, want_logits);
            }

            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                LOG_ERR("%s: doc %zu: decode failed at offset %lld\n", __func__, doc_idx, (long long) offset);
                return 1;
            }

            // read all hidden rows for this chunk (unmasked -> dense per token)
            if (params.dump_hidden) {
                const float * h = llama_get_embeddings_nextn(ctx);
                if (h == nullptr) {
                    LOG_ERR("%s: doc %zu: no nextn embeddings; is the model graph emitting t_h_nextn?\n",
                            __func__, doc_idx);
                    return 1;
                }

                hidden.insert(hidden.end(), h, h + n_chunk * n_embd_out);

                // the nextn output buffer is sized up front but only filled when the
                // model graph sets t_h_nextn (gemma4, qwen3next/qwen35, deepseek2/4/32,
                // step35, hy-v3, ...). If the arch never sets it, the rows stay zero -
                // fail loudly instead of dumping garbage.
                const size_t n_new = (size_t) n_chunk * n_embd_out;
                bool all_zero = true;
                for (size_t i = hidden.size() - n_new; i < hidden.size(); ++i) {
                    if (hidden[i] != 0.0f) {
                        all_zero = false;
                        break;
                    }
                }
                if (all_zero) {
                    LOG_ERR("%s: doc %zu: hidden states are all zero; this model architecture does "
                            "not expose the post-final-norm hidden state (t_h_nextn)\n",
                            __func__, doc_idx);
                    return 1;
                }
            }

            // read the K/V rows of every selected layer for this chunk. each
            // decode pass starts filling the host buffers at row 0, so this
            // chunk occupies the first n_chunk rows.
            for (size_t i = 0; i < n_kv; ++i) {
                const size_t nk = llama_get_kv_dump_n_embd_k(ctx, i);
                const size_t nv = llama_get_kv_dump_n_embd_v(ctx, i);

                if (const float * k = llama_get_kv_dump_k(ctx, i)) {
                    kv_k[i].insert(kv_k[i].end(), k, k + (size_t) n_chunk * nk);
                }
                if (const float * v = llama_get_kv_dump_v(ctx, i)) {
                    kv_v[i].insert(kv_v[i].end(), v, v + (size_t) n_chunk * nv);
                }
            }

            // activation taps: the first chunk of the document is the first time
            // the reserved graph exists, so that is where the row widths become
            // known and the per-document buffers are sized
            if (tap_pending) {
                std::string err;

                if (!dump_slots_init(ctx, tap_entries, tokens.size(), params.dump_allow_missing, tap_slots, err)) {
                    LOG_ERR("%s: doc %zu: %s\n", __func__, doc_idx, err.c_str());
                    return 1;
                }

                tap_pending = false;
            }

            if (!tap_slots.empty()) {
                if (llama_get_dump_n_tokens(ctx) != (size_t) n_chunk) {
                    LOG_ERR("%s: doc %zu: %zu of %lld tap rows captured at offset %lld\n",
                            __func__, doc_idx, llama_get_dump_n_tokens(ctx),
                            (long long) n_chunk, (long long) offset);
                    return 1;
                }

                std::string err;

                if (!dump_slots_drain(ctx, tap_slots, (size_t) offset, params.dump_allow_missing, err)) {
                    LOG_ERR("%s: doc %zu: %s\n", __func__, doc_idx, err.c_str());
                    return 1;
                }

                tap_ubatches += llama_get_dump_n_ubatches(ctx);
            }

            // the next-token distribution of every position in this chunk. this
            // reads the logits the context already copied to the host, so it does
            // not touch the backend.
            if (params.dump_targets) {
                extract_targets(ctx, (int32_t) n_chunk, n_vocab, target_rules, target_heap_k,
                                target_tail_n, params.target_tail_degree,
                                labels.data() + offset, params.target_ce,
                                params.cpuparams.n_threads, sc, tgt);
            }

            offset += n_chunk;
        }

        // sanity check: post-final-norm hidden-state norms
        if (params.dump_hidden) {
            log_norm_stats(hidden, n_total, n_embd_out, "dump");
        }

        std::vector<int32_t> input_ids(tokens.begin(), tokens.end());

        // optional per-token role / turn metadata derived from the chat template's
        // message delimiters (e.g. gemma4: "<|turn>user" / "<|turn>model")
        std::vector<int32_t> roles;
        std::vector<int32_t> turn_id;
        if (params.dump_format == "roles" || params.dump_format == "turns") {
            build_role_labels(tokens, message_delimiters, vocab, roles, turn_id);
            if (params.dump_format == "roles") {
                turn_id.clear();
            }
        }

        // serialize to .npz. float arrays are [seq, dim]; input_ids/labels are [seq] i32.
        // the K/V arrays are named k_l<il> / v_l<il>, and "kv_layers" records which
        // layer each pair belongs to so a reader does not have to parse names.
        // V is absent for layers that cache K only.
        std::vector<std::pair<std::string, std::vector<uint8_t>>> entries;

        if (params.dump_hidden) {
            if (!add_float_array(entries, hidden_dtype, "hidden", n_total, n_embd_out, hidden.data())) {
                return 1;
            }
        }

        if (n_kv > 0) {
            std::vector<int32_t> kv_meta;
            kv_meta.reserve(n_kv);

            for (size_t i = 0; i < n_kv; ++i) {
                const int32_t il = llama_get_kv_dump_layer(ctx, i);
                const int64_t nk = llama_get_kv_dump_n_embd_k(ctx, i);
                const int64_t nv = llama_get_kv_dump_n_embd_v(ctx, i);

                kv_meta.push_back(il);

                if (!kv_k[i].empty()) {
                    GGML_ASSERT(kv_k[i].size() == (size_t) n_total*nk);
                    if (!add_float_array(entries, params.dump_dtype, "k_l" + std::to_string(il),
                                n_total, nk, kv_k[i].data())) {
                        return 1;
                    }
                }
                if (!kv_v[i].empty()) {
                    GGML_ASSERT(kv_v[i].size() == (size_t) n_total*nv);
                    if (!add_float_array(entries, params.dump_dtype, "v_l" + std::to_string(il),
                                n_total, nv, kv_v[i].data())) {
                        return 1;
                    }
                }
            }

            entries.push_back({ "kv_layers",
                    make_npy("<i4", { (int64_t) kv_meta.size() }, kv_meta.data(), kv_meta.size()*sizeof(int32_t)) });

            // record which basis the K/V arrays above are in, so a reader never has
            // to guess whether the cache type transformed them: 0 = as stored by the
            // cache, 1 = model basis, from before the cache-domain transform
            const int32_t kv_basis = llama_get_kv_dump_pre_rotation(ctx) ? 1 : 0;
            entries.push_back({ "kv_basis",
                    make_npy("<i4", { 1 }, &kv_basis, sizeof(kv_basis)) });
        }

        // requested activation taps: <tap>_<il> as (n_tokens, row width), plus
        // <tap>_layers and <tap>_meta = [version, n_embd, n_ubatches, flags]
        if (!tap_slots.empty()) {
            std::map<enum llama_dump_tap, std::vector<int32_t>> tap_layers;
            std::map<enum llama_dump_tap, int64_t>              tap_width;

            for (const auto & slot : tap_slots) {
                if (!slot.produced) {
                    continue;
                }

                if (!add_float_array(entries, slot.dtype, slot.name, (int64_t) slot.n_rows,
                            (int64_t) slot.width, slot.rows.data())) {
                    return 1;
                }

                tap_layers[slot.tap].push_back(slot.layer);

                if (tap_width.find(slot.tap) == tap_width.end()) {
                    tap_width[slot.tap] = slot.width;
                }
            }

            for (auto & [tap, layers] : tap_layers) {
                const std::string base = llama_dump_tap_name(tap);

                entries.push_back({ base + "_layers",
                        make_npy("<i4", { (int64_t) layers.size() }, layers.data(),
                            layers.size()*sizeof(int32_t)) });

                // flags bit 0: the document was split over more than one ubatch,
                // so the rows come from more than one graph evaluation
                const std::array<int32_t, 4> meta = {
                    1,
                    (int32_t) tap_width[tap],
                    (int32_t) tap_ubatches,
                    tap_ubatches > 1 ? 1 : 0,
                };

                entries.push_back({ base + "_meta",
                        make_npy("<i4", { 4 }, meta.data(), meta.size()*sizeof(int32_t)) });
            }

            if (tap_ubatches > 1) {
                LOG_INF("%s: doc %zu: %zu ubatches per document for the tap arrays\n",
                        __func__, doc_idx, tap_ubatches);
            }
        }

        entries.push_back({ "input_ids", make_npy("<i4", { n_total }, input_ids.data(), input_ids.size() * sizeof(int32_t)) });
        entries.push_back({ "labels",    make_npy("<i4", { n_total }, labels.data(),    labels.size()    * sizeof(int32_t)) });

        if (!roles.empty()) {
            auto npy_roles = make_npy("<i4", { n_total }, roles.data(), roles.size() * sizeof(int32_t));
            entries.push_back({ "roles", std::move(npy_roles) });
        }
        if (!turn_id.empty()) {
            auto npy_turn = make_npy("<i4", { n_total }, turn_id.data(), turn_id.size() * sizeof(int32_t));
            entries.push_back({ "turn_id", std::move(npy_turn) });
        }

        // distillation targets: the truncated next-token distributions, the
        // per-position logsumexp, and the per-document id table the codes index
        if (params.dump_targets) {
            if (!add_target_arrays(entries, tgt, target_rules, target_table_depth,
                                   target_probs_mode(params.target_probs_dtype),
                                   params.target_prob_bits, target_tail_n, params.target_tail_degree)) {
                return 1;
            }
        }

        // make_npz() below is a store-only zip with 32-bit entry sizes, which is
        // what numpy has always accepted and what the existing arrays are written
        // with. It cannot express an entry of 4 GiB or more, so refuse instead of
        // writing an archive whose central directory is wrong. llama-dump uses the
        // streaming writer (common/dump-io) and handles any size.
        {
            size_t projected = 0;
            for (const auto & [name, payload] : entries) {
                (void) name;
                projected += payload.size() + 64;
            }

            if (projected >= 0xFFFFFFFFull) {
                LOG_ERR("%s: doc %zu: the archive would need %.1f GiB, past the 4 GiB limit of this "
                        "writer; select fewer taps or layers, lower -b, or use llama-dump "
                        "(safetensors/npz with zip64)\n",
                        __func__, doc_idx, (double) projected / (1024.0*1024.0*1024.0));
                ++n_failed;
                continue;
            }
        }

        auto npz = make_npz(entries);

        int32_t attempts_used = 1;

        // when replacing an incomplete document, the new bytes go to <name>.part
        // and only take the real name after they verify, so a verified file is
        // never destroyed by a write that fails
        const std::string wpath = overwrite ? (fpath + ".part") : fpath;

        if (!write_file(wpath, npz, params.dump_verify_writes, params.dump_verify_retries, &attempts_used)) {
            if (params.dump_verify_writes) {
                // a file that did not verify must not be left behind for
                // --skip-existing to trust: remove it so that a re-run dumps it
                std::error_code ec;
                fs::remove(wpath, ec);
                LOG_ERR("%s: doc %zu: %s did not verify after %d attempt(s); removed so that a "
                        "re-run dumps it again\n",
                        __func__, doc_idx, wpath.c_str(), attempts_used);
                ++n_failed;
                continue;
            }
            LOG_ERR("%s: doc %zu: failed to write %s\n", __func__, doc_idx, wpath.c_str());
            return 1;
        }

        if (overwrite) {
            std::error_code ec;
            fs::rename(wpath, fpath, ec);
            if (ec) {
                LOG_ERR("%s: doc %zu: could not move %s over %s: %s\n",
                        __func__, doc_idx, wpath.c_str(), fpath.c_str(), ec.message().c_str());
                return 1;
            }
        }

        if (params.dump_verify_writes) {
            ++n_verified;
            if (attempts_used > 1) {
                ++n_retried;
                LOG_INF("%s: doc %zu: verified on attempt %d\n", __func__, doc_idx, attempts_used);
            }
        }

        LOG_INF("%s: doc %zu: wrote %s (%lld tokens, %lld KiB)\n",
                __func__, doc_idx, fpath.c_str(), (long long) n_total,
                (long long) (npz.size() / 1024));
    }

    if (n_skipped > 0) {
        LOG_INF("%s: skipped %zu of %zu documents that were already dumped\n",
                __func__, n_skipped, docs.size());
    }

    if (params.dump_verify_writes) {
        LOG_INF("%s: write verification: %zu verified, %zu needed more than one attempt, %zu failed\n",
                __func__, n_verified, n_retried, n_failed);
    }

    llama_perf_context_print(ctx);

    // clean up
    llama_backend_free();

    return 0;
}
