#pragma once

// Streaming writers for activation dumps.
//
// The old in-tool writer buffered a whole archive in memory before writing it,
// which capped an archive at 4 GiB (32-bit sizes, no ZIP64) and peaked at about
// three times the captured data. These writers work the other way around: the
// caller declares the arrays and their row counts up front, `begin()` lays the
// file out and truncates it to its final size, `write_rows()` copies row blocks
// into their region, and `finish()` writes the trailer. Peak memory is the
// caller's row block, not the archive.
//
// No llama types appear here on purpose: the format layer is unit-testable
// without a model.

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

// Storage size of one value of `dtype`, or 0 if the dtype is unknown.
size_t dump_dtype_size(const std::string & dtype);

struct dump_array {
    std::string name;        // archive key, e.g. "ffn_norm_12"
    std::string dtype;       // "f32", "f16", "i32" or "i8"
    int64_t     n_rows    = 0;
    int64_t     n_per_row = 0;
    int         n_dims    = 2;  // 1 for a flat array, 2 for a row-major table

    // "i8" only: the archive key of this array's per-row f32 scale array, whose
    // n_rows must match. Empty for every other dtype. The writers resolve it to
    // `scale_index` in begin() so each row write does not have to search.
    std::string scale_name;

    // absolute offset of the first data byte, filled by begin()
    size_t      file_offset = 0;

    // index of `scale_name` in the archive, filled by begin(); max() when the
    // array has no scales
    size_t      scale_index = (size_t) -1;

    int64_t n_elements() const { return n_rows*n_per_row; }
    size_t  n_bytes()    const { return (size_t) n_elements()*dump_dtype_size(dtype); }

    bool has_scales() const { return !scale_name.empty(); }
};

// f32 -> f16 with round-to-nearest-even, matching ggml_fp32_to_fp16_row()
void dump_f32_to_f16(const float * src, uint16_t * dst, size_t n);

// One row of per-token symmetric int8: s = max|x| / 127, q = round(x / s) in
// [-127, 127], and *scale = s. Rounding is half-to-even, which is what numpy's
// np.round does, so a reader that dequantizes as q.astype(f32) * s reproduces
// the encoder exactly. A row of zeros yields scale 0 and all-zero quants; a
// reader must not divide by that scale.
void dump_f32_to_i8_row(const float * src, int8_t * dst, int64_t n, float * scale);

class dump_writer {
public:
    virtual ~dump_writer() = default;

    // Lay out the file and reserve it. Each array's n_rows must already be final;
    // `file_offset` is filled in. Returns false and leaves no output file on
    // error.
    virtual bool begin(const std::string & path, std::vector<dump_array> & arrays) = 0;

    // Copy n_rows rows of array `index`, starting at row `row_offset`, from a
    // row-major f32 buffer. Converts to the array's dtype.
    virtual bool write_rows(size_t index, size_t row_offset, size_t n_rows, const float * src) = 0;

    // Copy raw bytes into array `index` at `byte_offset`. The caller is
    // responsible for matching the array's dtype and n_bytes(). Used for arrays
    // that are already in their final encoding (integer ids, labels, ...).
    virtual bool write_raw(size_t index, size_t byte_offset, const void * src, size_t n) = 0;

    // Write the trailer, then rename `<path>.part` to `<path>`.
    virtual bool finish() = 0;

    // Free-form metadata; ignored by formats that cannot store it.
    virtual void set_metadata(const std::map<std::string, std::string> & metadata) { (void) metadata; }

    virtual const char * format_name() const = 0;

    // The path the writer will produce, for messages.
    const std::string & final_path() const { return path_final; }

protected:
    std::string path_final;
    std::string path_part;
};

// format: "npz" (default, numpy-compatible with ZIP64), "safetensors", "dir".
// Returns nullptr for an unknown format.
std::unique_ptr<dump_writer> dump_writer_create(const std::string & format);

// Byte size of the file `arrays` will produce in `format`, so a caller can check
// it against a budget before opening anything.
size_t dump_estimate_bytes(const std::string & format, const std::vector<dump_array> & arrays);
