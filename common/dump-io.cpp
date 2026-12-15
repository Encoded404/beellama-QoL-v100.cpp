#include "dump-io.h"

#include "ggml.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#if defined(_WIN32)
#  include <io.h>
#  define dump_fseek _fseeki64
#  define dump_fileno _fileno
#  define dump_commit _commit
#else
#  include <unistd.h>
#  define dump_fseek fseeko
#  define dump_fileno fileno
static int dump_commit(int fd) { return fsync(fd) == 0 ? 0 : -1; }
#endif

namespace {

// ---------------------------------------------------------------------------
// crc32 (IEEE, as used by zlib and the zip format)
// ---------------------------------------------------------------------------

struct crc32_table {
    uint32_t t[8][256] = {};

    crc32_table() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[0][i] = c;
        }

        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = t[0][i];
            for (int j = 1; j < 8; ++j) {
                c = t[0][c & 0xFF] ^ (c >> 8);
                t[j][i] = c;
            }
        }
    }
};

const crc32_table & get_crc32_table() {
    static const crc32_table table;
    return table;
}

// incremental: start from 0, feed every byte, the running value is the crc
uint32_t crc32_update(uint32_t crc, const void * data, size_t len) {
    const auto & table = get_crc32_table();

    const uint8_t * p = (const uint8_t *) data;

    crc = ~crc;

    while (len >= 8) {
        const uint32_t a = crc ^ ((uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24));
        const uint32_t b =      ((uint32_t) p[4] | ((uint32_t) p[5] << 8) | ((uint32_t) p[6] << 16) | ((uint32_t) p[7] << 24));

        crc = table.t[7][ a        & 0xFF] ^
              table.t[6][(a >>  8) & 0xFF] ^
              table.t[5][(a >> 16) & 0xFF] ^
              table.t[4][(a >> 24) & 0xFF] ^
              table.t[3][ b        & 0xFF] ^
              table.t[2][(b >>  8) & 0xFF] ^
              table.t[1][(b >> 16) & 0xFF] ^
              table.t[0][(b >> 24) & 0xFF];

        p   += 8;
        len -= 8;
    }

    while (len--) {
        crc = table.t[0][(crc ^ *p++) & 0xFF] ^ (crc >> 8);
    }

    return ~crc;
}

// ---------------------------------------------------------------------------
// little-endian byte packing
// ---------------------------------------------------------------------------

void put_u16(std::string & out, uint16_t v) {
    out.push_back((char) (v & 0xFF));
    out.push_back((char) ((v >> 8) & 0xFF));
}

void put_u32(std::string & out, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        out.push_back((char) ((v >> (8*i)) & 0xFF));
    }
}

void put_u64(std::string & out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back((char) ((v >> (8*i)) & 0xFF));
    }
}

// ---------------------------------------------------------------------------
// file handle: positioned reads and writes on one descriptor
// ---------------------------------------------------------------------------

class file_io {
public:
    ~file_io() { close(); }

    bool open(const std::string & path) {
        close();
        f = fopen(path.c_str(), "wb+");
        return f != nullptr;
    }

    void close() {
        if (f) {
            fclose(f);
            f = nullptr;
        }
    }

    bool resize(size_t size) {
        if (size == 0) {
            return true;
        }

        // extend the file to its final size; the untouched middle stays sparse
        if (dump_fseek(f, (int64_t) size - 1, SEEK_SET) != 0) {
            return false;
        }

        const char zero = 0;
        if (fwrite(&zero, 1, 1, f) != 1) {
            return false;
        }

        return fflush(f) == 0;
    }

    bool write_at(size_t offset, const void * data, size_t len) {
        if (len == 0) {
            return true;
        }
        if (dump_fseek(f, (int64_t) offset, SEEK_SET) != 0) {
            return false;
        }
        return fwrite(data, 1, len, f) == len;
    }

    bool read_at(size_t offset, void * data, size_t len) {
        if (len == 0) {
            return true;
        }
        if (dump_fseek(f, (int64_t) offset, SEEK_SET) != 0) {
            return false;
        }
        return fread(data, 1, len, f) == len;
    }

    bool sync() {
        if (fflush(f) != 0) {
            return false;
        }
        return dump_commit(dump_fileno(f)) == 0;
    }

private:
    FILE * f = nullptr;
};

bool file_rename(const std::string & from, const std::string & to) {
    // replacing an existing output is the intended behavior (a re-run of the
    // same document), and rename() refuses an existing destination on Windows
    // and for directories everywhere
    std::error_code ec;
    std::filesystem::remove_all(to, ec);

    ec.clear();
    std::filesystem::rename(from, to, ec);

    return !ec;
}

// ---------------------------------------------------------------------------
// npy preamble (the .npy header that lives inside a zip entry)
// ---------------------------------------------------------------------------

const char * npy_descr(const dump_array & arr) {
    if (arr.dtype == "f16") {
        return "<f2";
    }
    if (arr.dtype == "i32") {
        return "<i4";
    }
    if (arr.dtype == "i8") {
        // one byte needs no byte order, so numpy spells it '|'
        return "|i1";
    }
    return "<f4";
}

std::string npy_header(const dump_array & arr) {
    const char * descr = npy_descr(arr);

    char buf[256];
    if (arr.n_dims <= 1) {
        snprintf(buf, sizeof(buf), "{'descr': '%s', 'fortran_order': False, 'shape': (%lld,), }",
                descr, (long long) arr.n_rows);
    } else {
        snprintf(buf, sizeof(buf), "{'descr': '%s', 'fortran_order': False, 'shape': (%lld, %lld), }",
                descr, (long long) arr.n_rows, (long long) arr.n_per_row);
    }

    // the whole preamble (magic + version + u16 length + dict) is a multiple of 64
    std::string dict = buf;
    const size_t total_before_pad = 10 + dict.size() + 1; // + the trailing '\n'
    const size_t pad = (64 - (total_before_pad % 64)) % 64;
    dict.append(pad, ' ');
    dict.push_back('\n');

    std::string out;
    const char magic[] = { (char) 0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0 };
    out.append(magic, sizeof(magic));
    put_u16(out, (uint16_t) dict.size());
    out.append(dict);

    return out;
}

// ---------------------------------------------------------------------------
// row encoding shared by the three writers
// ---------------------------------------------------------------------------

// Encode n_rows rows of `arr` starting from a row-major f32 buffer. Returns the
// bytes to write and their length; `scratch` holds them for the converted dtypes
// and `scales` receives the per-row scales of an "i8" array. For f32 and i32 the
// source is returned directly, so the common case does not copy.
const void * encode_rows(const dump_array & arr, const float * src, size_t n_rows,
                         std::vector<uint8_t> & scratch, std::vector<float> & scales, size_t & n_bytes) {
    const size_t n = n_rows*(size_t) arr.n_per_row;

    scales.clear();

    if (arr.dtype == "f16") {
        scratch.resize(n*2);
        dump_f32_to_f16(src, (uint16_t *) scratch.data(), n);
        n_bytes = n*2;
        return scratch.data();
    }

    if (arr.dtype == "i8") {
        scratch.resize(n);
        scales.resize(n_rows);

        int8_t * q = (int8_t *) scratch.data();

        for (size_t r = 0; r < n_rows; ++r) {
            dump_f32_to_i8_row(src + r*(size_t) arr.n_per_row, q + r*(size_t) arr.n_per_row,
                    arr.n_per_row, &scales[r]);
        }

        n_bytes = n;
        return scratch.data();
    }

    if (arr.dtype == "f32" || arr.dtype == "i32") {
        n_bytes = n*4;
        return src;
    }

    n_bytes = 0;
    return nullptr;
}

// Resolve every array's scale_name to an index, validating the pairing. Called
// from begin() by each writer so a malformed layout fails before any file exists
// rather than at the first row.
bool resolve_scales(std::vector<dump_array> & arrays) {
    for (auto & arr : arrays) {
        arr.scale_index = (size_t) -1;

        if (!arr.has_scales()) {
            continue;
        }

        if (arr.dtype != "i8") {
            return false;
        }

        bool found = false;

        for (size_t i = 0; i < arrays.size(); ++i) {
            if (arrays[i].name != arr.scale_name) {
                continue;
            }

            // one f32 scale per row, and nothing else
            if (arrays[i].dtype != "f32" || arrays[i].n_dims != 1 || arrays[i].n_rows != arr.n_rows) {
                return false;
            }

            arr.scale_index = i;
            found = true;
            break;
        }

        if (!found) {
            return false;
        }
    }

    return true;
}

// ---------------------------------------------------------------------------
// npz: store-only entries, ZIP64 when needed, data written through known
// offsets so nothing has to be buffered
// ---------------------------------------------------------------------------

struct npz_entry {
    uint64_t entry_size = 0; // npy preamble + data
    uint64_t local_off  = 0;
    uint64_t data_off   = 0; // absolute, points at the npy preamble
    uint64_t pre_len    = 0;
    uint32_t crc        = 0;
    uint64_t bytes_done = 0;
    bool     zip64      = false;
    bool     crc_dirty  = false;
    uint16_t name_len   = 0;
    uint16_t extra_len  = 0;
};

class npz_stream_writer : public dump_writer {
public:
    bool begin(const std::string & path, std::vector<dump_array> & arrays) override {
        path_final = path;
        path_part  = path + ".part";

        if (!file.open(path_part)) {
            return false;
        }

        this->arrays = arrays;

        // pair every i8 array with its scale array before anything is written
        if (!resolve_scales(this->arrays)) {
            return false;
        }
        entries.assign(arrays.size(), npz_entry{});

        uint64_t off = 0;

        for (size_t i = 0; i < arrays.size(); ++i) {
            const auto & arr = arrays[i];
            auto & e = entries[i];

            e.pre_len    = npy_header(arr).size();
            e.entry_size = e.pre_len + arr.n_bytes();
            e.zip64      = e.entry_size >= 0xFFFFFFFFull;
            e.name_len   = (uint16_t) std::min<size_t>(arr.name.size(), 0xFFFF);
            e.extra_len  = e.zip64 ? (4 + 16) : 0;

            e.local_off = off;
            off += 30 + e.name_len + e.extra_len;
            e.data_off = off;
            off += e.entry_size;

            arrays[i].file_offset = (size_t) (e.data_off + e.pre_len);
        }

        cd_offset = off;

        uint64_t cd_size = 0;
        for (const auto & e : entries) {
            const bool zip64_off = e.local_off >= 0xFFFFFFFFull;
            const uint64_t payload = (uint64_t) ((e.zip64 ? 16 : 0) + (zip64_off ? 8 : 0));
            cd_size += 46 + e.name_len + (payload ? payload + 4 : 0);
        }

        need_zip64_eocd = cd_offset >= 0xFFFFFFFFull ||
                          cd_size   >= 0xFFFFFFFFull ||
                          entries.size() > 0xFFFF;

        const uint64_t trailer = cd_size + (need_zip64_eocd ? (56 + 20 + 22) : 22);

        if (!file.resize((size_t) (cd_offset + trailer))) {
            return false;
        }

        for (size_t i = 0; i < this->arrays.size(); ++i) {
            const auto & arr = this->arrays[i];
            auto & e = entries[i];

            std::string hdr;
            put_u32(hdr, 0x04034b50);
            put_u16(hdr, e.zip64 ? 45 : 20);   // version needed to extract
            put_u16(hdr, 0);                   // flags
            put_u16(hdr, 0);                   // method: store
            put_u16(hdr, 0);                   // mod time
            put_u16(hdr, 0);                   // mod date
            put_u32(hdr, 0);                   // crc, patched at finish()
            put_u32(hdr, e.zip64 ? 0xFFFFFFFFu : (uint32_t) e.entry_size);
            put_u32(hdr, e.zip64 ? 0xFFFFFFFFu : (uint32_t) e.entry_size);
            put_u16(hdr, e.name_len);
            put_u16(hdr, e.extra_len);
            hdr.append(arr.name);

            if (e.zip64) {
                put_u16(hdr, 0x0001);          // zip64 extra
                put_u16(hdr, 16);
                put_u64(hdr, e.entry_size);
                put_u64(hdr, e.entry_size);
            }

            assert(hdr.size() == 30 + e.name_len + e.extra_len);

            if (!file.write_at((size_t) e.local_off, hdr.data(), hdr.size())) {
                return false;
            }

            const std::string pre = npy_header(arr);
            if (!file.write_at((size_t) e.data_off, pre.data(), pre.size())) {
                return false;
            }

            // the entry is the npy preamble followed by the rows, and the crc
            // covers the whole entry, not just the rows
            e.crc = crc32_update(0, pre.data(), pre.size());
        }

        return true;
    }

    bool write_rows(size_t index, size_t row_offset, size_t n_rows, const float * src) override {
        if (index >= entries.size() || n_rows == 0) {
            return false;
        }

        const auto & arr = arrays[index];
        const size_t row_bytes = (size_t) arr.n_per_row*dump_dtype_size(arr.dtype);

        size_t n_bytes = 0;
        std::vector<float> scales;
        const void * data = encode_rows(arr, src, n_rows, scratch, scales, n_bytes);

        if (data == nullptr) {
            return false;
        }

        if (!scales.empty() &&
            !write_raw(arr.scale_index, row_offset*sizeof(float), scales.data(), scales.size()*sizeof(float))) {
            return false;
        }

        return write_raw(index, row_offset*row_bytes, data, n_bytes);
    }

    bool write_raw(size_t index, size_t byte_offset, const void * src, size_t n) override {
        if (index >= entries.size() || n == 0) {
            return false;
        }

        const auto & e = entries[index];
        const size_t at = (size_t) (e.data_off + e.pre_len) + byte_offset;

        auto & mut = entries[index];

        if (byte_offset == mut.bytes_done) {
            mut.crc = crc32_update(mut.crc, src, n);
            mut.bytes_done += n;
        } else {
            // bytes arriving out of order break the running crc; replay at finish()
            mut.crc_dirty = true;
        }

        return file.write_at(at, src, n);
    }

    bool finish() override {
        for (size_t i = 0; i < entries.size(); ++i) {
            if (entries[i].crc_dirty) {
                replay_crc(i);
            }
        }

        for (const auto & e : entries) {
            std::string crc;
            put_u32(crc, e.crc);

            if (!file.write_at((size_t) e.local_off + 14, crc.data(), 4)) {
                return false;
            }
        }

        std::string cd;

        for (size_t i = 0; i < entries.size(); ++i) {
            const auto & arr = this->arrays[i];
            const auto & e   = entries[i];

            const bool zip64_off = e.local_off >= 0xFFFFFFFFull;
            const uint16_t cd_payload = (uint16_t) ((e.zip64 ? 16 : 0) + (zip64_off ? 8 : 0));
            const uint16_t cd_extra   = cd_payload ? (uint16_t) (cd_payload + 4) : 0;

            put_u32(cd, 0x02014b50);
            put_u16(cd, 45);                                   // version made by
            put_u16(cd, e.zip64 ? 45 : 20);                    // version needed
            put_u16(cd, 0);                                    // flags
            put_u16(cd, 0);                                    // method
            put_u16(cd, 0);                                    // mod time
            put_u16(cd, 0);                                    // mod date
            put_u32(cd, e.crc);
            put_u32(cd, e.zip64 ? 0xFFFFFFFFu : (uint32_t) e.entry_size);
            put_u32(cd, e.zip64 ? 0xFFFFFFFFu : (uint32_t) e.entry_size);
            put_u16(cd, e.name_len);
            put_u16(cd, cd_extra);
            put_u16(cd, 0);                                    // comment len
            put_u16(cd, 0);                                    // disk number start
            put_u16(cd, 0);                                    // internal attrs
            put_u32(cd, 0);                                    // external attrs
            put_u32(cd, zip64_off ? 0xFFFFFFFFu : (uint32_t) e.local_off);
            cd.append(arr.name);

            if (cd_payload != 0) {
                put_u16(cd, 0x0001);
                put_u16(cd, cd_payload);
                if (e.zip64) {
                    put_u64(cd, e.entry_size);
                    put_u64(cd, e.entry_size);
                }
                if (zip64_off) {
                    put_u64(cd, e.local_off);
                }
            }
        }

        if (!file.write_at((size_t) cd_offset, cd.data(), cd.size())) {
            return false;
        }

        std::string eocd;
        const uint64_t cd_size = cd.size();

        if (need_zip64_eocd) {
            const uint64_t eocd64_off = cd_offset + cd_size;

            put_u32(eocd, 0x06064b50);
            put_u64(eocd, 44);                 // size of the rest of this record
            put_u16(eocd, 45);                 // version made by
            put_u16(eocd, 45);                 // version needed
            put_u32(eocd, 0);                  // this disk
            put_u32(eocd, 0);                  // disk with the central directory
            put_u64(eocd, entries.size());
            put_u64(eocd, entries.size());
            put_u64(eocd, cd_size);
            put_u64(eocd, cd_offset);

            put_u32(eocd, 0x07064b50);         // zip64 end of central directory locator
            put_u32(eocd, 0);                  // disk with the zip64 eocd
            put_u64(eocd, eocd64_off);
            put_u32(eocd, 1);                  // total number of disks
        }

        put_u32(eocd, 0x06054b50);
        put_u16(eocd, 0);
        put_u16(eocd, 0);
        put_u16(eocd, need_zip64_eocd ? 0xFFFF : (uint16_t) entries.size());
        put_u16(eocd, need_zip64_eocd ? 0xFFFF : (uint16_t) entries.size());
        put_u32(eocd, need_zip64_eocd ? 0xFFFFFFFFu : (uint32_t) cd_size);
        put_u32(eocd, need_zip64_eocd ? 0xFFFFFFFFu : (uint32_t) cd_offset);
        put_u16(eocd, 0);                      // comment len

        if (!file.write_at((size_t) (cd_offset + cd_size), eocd.data(), eocd.size())) {
            return false;
        }

        if (!file.sync()) {
            return false;
        }

        file.close();

        return file_rename(path_part, path_final);
    }

    const char * format_name() const override { return "npz"; }

private:
    void replay_crc(size_t i) {
        auto & e = entries[i];

        const uint64_t begin = e.data_off;
        const uint64_t end   = e.data_off + e.pre_len + (uint64_t) arrays[i].n_bytes();

        std::vector<uint8_t> buf(1 << 20);
        uint32_t crc = 0;

        for (uint64_t at = begin; at < end; ) {
            const size_t n = (size_t) std::min<uint64_t>(buf.size(), end - at);

            if (!file.read_at((size_t) at, buf.data(), n)) {
                break;
            }

            crc = crc32_update(crc, buf.data(), n);
            at += n;
        }

        e.crc       = crc;
        e.crc_dirty = false;
    }

    file_io file;

    std::vector<dump_array> arrays;
    std::vector<npz_entry>  entries;

    uint64_t cd_offset = 0;
    bool need_zip64_eocd = false;

    std::vector<uint8_t> scratch;
};

// ---------------------------------------------------------------------------
// safetensors: JSON header at offset 0, raw data after it, no crc, native >4 GiB
// ---------------------------------------------------------------------------

class safetensors_writer : public dump_writer {
public:
    void set_metadata(const std::map<std::string, std::string> & metadata) override {
        this->metadata = metadata;
    }

    bool begin(const std::string & path, std::vector<dump_array> & arrays) override {
        path_final = path;
        path_part  = path + ".part";

        if (!file.open(path_part)) {
            return false;
        }

        this->arrays = arrays;

        // pair every i8 array with its scale array before anything is written
        if (!resolve_scales(this->arrays)) {
            return false;
        }

        uint64_t data_size = 0;
        std::vector<std::string> members;

        if (!metadata.empty()) {
            std::string meta = "\"__metadata__\":{";
            bool first = true;
            for (const auto & [k, v] : metadata) {
                if (!first) {
                    meta += ",";
                }
                first = false;
                meta += quote(k) + ":" + quote(v);
            }
            meta += "}";
            members.push_back(meta);
        }

        for (size_t i = 0; i < arrays.size(); ++i) {
            const uint64_t begin = data_size;
            data_size += arrays[i].n_bytes();

            const char * st_dtype = arrays[i].dtype == "f16" ? "F16" :
                                    arrays[i].dtype == "i32" ? "I32" :
                                    arrays[i].dtype == "i8"  ? "I8"  : "F32";

            std::string m = quote(arrays[i].name) + ":{";
            m += "\"dtype\":" + quote(st_dtype) + ",";
            if (arrays[i].n_dims <= 1) {
                m += "\"shape\":[" + std::to_string(arrays[i].n_rows) + "],";
            } else {
                m += "\"shape\":[" + std::to_string(arrays[i].n_rows) + "," + std::to_string(arrays[i].n_per_row) + "],";
            }
            m += "\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(data_size) + "]";
            m += "}";

            members.push_back(m);
        }

        std::string json = "{";
        for (size_t i = 0; i < members.size(); ++i) {
            if (i != 0) {
                json += ",";
            }
            json += members[i];
        }
        json += "}";

        // the header length is a multiple of 8 in every reference implementation
        while (json.size() % 8 != 0) {
            json.push_back(' ');
        }

        std::string preamble;
        put_u64(preamble, json.size());
        preamble.append(json);

        const size_t header_size = preamble.size();

        // the json above is the source of truth for the relative offsets; the
        // absolute file offset of each array has the header prepended
        uint64_t rel = 0;
        for (size_t i = 0; i < arrays.size(); ++i) {
            const size_t off = (size_t) (header_size + rel);

            rel += arrays[i].n_bytes();

            // both copies: write_rows() reads this->arrays, and the caller may
            // read its own vector afterwards. assign() here would overwrite the
            // scale indices resolved above, so only the offset is touched.
            arrays[i].file_offset      = off;
            this->arrays[i].file_offset = off;
        }

        if (!file.resize(header_size + (size_t) data_size)) {
            return false;
        }

        return file.write_at(0, preamble.data(), preamble.size());
    }

    bool write_rows(size_t index, size_t row_offset, size_t n_rows, const float * src) override {
        if (index >= arrays.size() || n_rows == 0) {
            return false;
        }

        const auto & arr = arrays[index];
        const size_t row_bytes = (size_t) arr.n_per_row*dump_dtype_size(arr.dtype);

        size_t n_bytes = 0;
        std::vector<float> scales;
        const void * data = encode_rows(arr, src, n_rows, scratch, scales, n_bytes);

        if (data == nullptr) {
            return false;
        }

        if (!scales.empty() &&
            !write_raw(arr.scale_index, row_offset*sizeof(float), scales.data(), scales.size()*sizeof(float))) {
            return false;
        }

        return write_raw(index, row_offset*row_bytes, data, n_bytes);
    }

    bool write_raw(size_t index, size_t byte_offset, const void * src, size_t n) override {
        if (index >= arrays.size()) {
            return false;
        }

        return file.write_at(arrays[index].file_offset + byte_offset, src, n);
    }

    bool finish() override {
        if (!file.sync()) {
            return false;
        }

        file.close();

        return file_rename(path_part, path_final);
    }

    const char * format_name() const override { return "safetensors"; }

private:
    static std::string quote(const std::string & s) {
        std::string out = "\"";
        for (char c : s) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n";  break;
                case '\t': out += "\\t";  break;
                default:
                    if ((unsigned char) c < 0x20) {
                        char buf[8];
                        snprintf(buf, sizeof(buf), "\\u%04x", (unsigned) (unsigned char) c);
                        out += buf;
                    } else {
                        out.push_back(c);
                    }
            }
        }
        out += "\"";
        return out;
    }

    file_io file;

    std::vector<dump_array> arrays;
    std::map<std::string, std::string> metadata;

    std::vector<uint8_t> scratch;
};

// ---------------------------------------------------------------------------
// dir: one raw file per array plus a small json manifest (debug format)
// ---------------------------------------------------------------------------

class raw_dir_writer : public dump_writer {
public:
    void set_metadata(const std::map<std::string, std::string> & metadata) override {
        this->metadata = metadata;
    }

    bool begin(const std::string & path, std::vector<dump_array> & arrays) override {
        path_final = path;
        path_part  = path + ".part";

        std::error_code ec;
        std::filesystem::create_directories(path_part, ec);
        if (ec) {
            return false;
        }

        this->arrays = arrays;

        // pair every i8 array with its scale array before anything is written
        if (!resolve_scales(this->arrays)) {
            return false;
        }

        // file_io holds a FILE * and is not movable, so it is stored by pointer
        handles.clear();
        handles.reserve(arrays.size());

        for (size_t i = 0; i < arrays.size(); ++i) {
            const std::string name = path_part + "/" + arrays[i].name + "." + arrays[i].dtype;

            auto h = std::make_unique<file_io>();
            if (!h->open(name) || !h->resize(arrays[i].n_bytes())) {
                return false;
            }

            handles.push_back(std::move(h));
            arrays[i].file_offset = 0;
        }

        return true;
    }

    bool write_rows(size_t index, size_t row_offset, size_t n_rows, const float * src) override {
        if (index >= handles.size() || n_rows == 0) {
            return false;
        }

        const auto & arr = arrays[index];
        const size_t row_bytes = (size_t) arr.n_per_row*dump_dtype_size(arr.dtype);

        size_t n_bytes = 0;
        std::vector<float> scales;
        const void * data = encode_rows(arr, src, n_rows, scratch, scales, n_bytes);

        if (data == nullptr) {
            return false;
        }

        if (!scales.empty() &&
            !write_raw(arr.scale_index, row_offset*sizeof(float), scales.data(), scales.size()*sizeof(float))) {
            return false;
        }

        return write_raw(index, row_offset*row_bytes, data, n_bytes);
    }

    bool write_raw(size_t index, size_t byte_offset, const void * src, size_t n) override {
        if (index >= handles.size()) {
            return false;
        }

        return handles[index]->write_at(byte_offset, src, n);
    }

    bool finish() override {
        for (auto & h : handles) {
            if (!h->sync()) {
                return false;
            }
            h->close();
        }

        // manifest
        std::string json = "{\"version\":1";
        for (const auto & [k, v] : metadata) {
            json += ",\"" + k + "\":\"" + v + "\"";
        }

        json += ",\"arrays\":[";
        for (size_t i = 0; i < arrays.size(); ++i) {
            if (i != 0) {
                json += ",";
            }
            json += "{\"name\":\"" + arrays[i].name + "\"";
            json += ",\"dtype\":\"" + arrays[i].dtype + "\"";
            json += ",\"shape\":[" + std::to_string(arrays[i].n_rows) + "," + std::to_string(arrays[i].n_per_row) + "]}";
        }
        json += "]}";

        if (FILE * f = fopen((path_part + "/meta.json").c_str(), "wb")) {
            fwrite(json.data(), 1, json.size(), f);
            fclose(f);
        } else {
            return false;
        }

        return file_rename(path_part, path_final);
    }

    const char * format_name() const override { return "dir"; }

private:
    std::vector<dump_array> arrays;
    std::vector<std::unique_ptr<file_io>> handles;
    std::map<std::string, std::string> metadata;

    std::vector<uint8_t> scratch;
};

} // namespace

// ---------------------------------------------------------------------------
// public interface
// ---------------------------------------------------------------------------

size_t dump_dtype_size(const std::string & dtype) {
    if (dtype == "i8") {
        return 1;
    }
    if (dtype == "f16") {
        return 2;
    }
    if (dtype == "f32" || dtype == "i32") {
        return 4;
    }

    return 0;
}

void dump_f32_to_f16(const float * src, uint16_t * dst, size_t n) {
    ggml_fp32_to_fp16_row(src, dst, (int64_t) n);
}

void dump_f32_to_i8_row(const float * src, int8_t * dst, int64_t n, float * scale) {
    float amax = 0.0f;

    for (int64_t i = 0; i < n; ++i) {
        amax = std::max(amax, std::fabs(src[i]));
    }

    // a row that is entirely zero has no range to quantize; store it as zeros
    // with a zero scale and let the reader skip the multiply
    if (amax == 0.0f) {
        for (int64_t i = 0; i < n; ++i) {
            dst[i] = 0;
        }
        *scale = 0.0f;
        return;
    }

    const float s    = amax/127.0f;
    const float inv  = 1.0f/s;

    for (int64_t i = 0; i < n; ++i) {
        // nearbyint honours the default rounding mode, which is to nearest even:
        // the same tie-breaking numpy's np.round uses, so a numpy reader can
        // reproduce the encoder bit for bit
        const float q = std::nearbyint(src[i]*inv);

        // x == amax can land one ULP above 127 and an int8 wrap would turn it
        // into -128, so clamp rather than assume
        dst[i] = (int8_t) std::min(127.0f, std::max(-127.0f, q));
    }

    *scale = s;
}

std::unique_ptr<dump_writer> dump_writer_create(const std::string & format) {
    if (format == "npz") {
        return std::make_unique<npz_stream_writer>();
    }
    if (format == "safetensors") {
        return std::make_unique<safetensors_writer>();
    }
    if (format == "dir") {
        return std::make_unique<raw_dir_writer>();
    }

    return nullptr;
}

size_t dump_estimate_bytes(const std::string & format, const std::vector<dump_array> & arrays) {
    size_t data = 0;
    for (const auto & a : arrays) {
        data += a.n_bytes();
    }

    if (format == "safetensors") {
        // header json + length prefix; a generous constant per array covers the
        // names and the offsets
        return data + 128 + arrays.size()*160;
    }

    if (format == "dir") {
        return data;
    }

    // npz: per-entry local header, npy preamble, central directory, trailer.
    // 256 bytes per entry is an upper bound for the headers of a sane name.
    size_t total = data + 22 + arrays.size()*256;

    return total;
}
