// Exercises the streaming dump writers (common/dump-io.h) with synthetic data.
//
// The byte-level format checks live in tests/test-dump-format.py, which reads
// what this binary writes with Python's zipfile and numpy. This half covers what
// is easier to assert in-process: the offsets a caller writes through, the
// out-of-order path, the f16 conversion, and that a failed write leaves no file
// at the final path.

#include "dump-io.h"

#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

static int g_failures = 0;

static void check(bool cond, const std::string & what) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++g_failures;
    }
}

static void check_i8(int got, int want, const std::string & what) {
    if (got != want) {
        fprintf(stderr, "FAIL: %s (got %d, want %d)\n", what.c_str(), got, want);
        ++g_failures;
    }
}

static void check_eq(size_t got, size_t want, const std::string & what) {
    if (got != want) {
        fprintf(stderr, "FAIL: %s (got %zu, want %zu)\n", what.c_str(), got, want);
        ++g_failures;
    }
}

static const int64_t N_ROWS = 4;
static const int64_t N_COLS = 3;

// rows are distinct and easy to recognise on the other side
static std::vector<float> make_data(int64_t n_rows, int64_t n_cols) {
    std::vector<float> data(n_rows*n_cols);

    for (int64_t r = 0; r < n_rows; ++r) {
        for (int64_t c = 0; c < n_cols; ++c) {
            data[r*n_cols + c] = (float) (r*100 + c) + 0.25f;
        }
    }

    return data;
}

// aggregate initialization with named fields: `n_dims` sits between n_per_row
// and file_offset, so a positional initializer is a trap
static dump_array make_array(const std::string & name, const std::string & dtype) {
    dump_array a;
    a.name      = name;
    a.dtype     = dtype;
    a.n_rows    = N_ROWS;
    a.n_per_row = N_COLS;
    a.n_dims    = 2;
    return a;
}

static bool write_simple(const std::string & format, const std::string & path,
        bool out_of_order = false) {
    auto writer = dump_writer_create(format);
    if (!writer) {
        check(false, "writer for " + format + " exists");
        return false;
    }

    std::vector<dump_array> arrays = { make_array("alpha", "f32"), make_array("beta", "f16") };

    if (!writer->begin(path, arrays)) {
        check(false, format + ": begin() succeeded");
        return false;
    }

    check(arrays[0].file_offset > 0, format + ": begin() fills the data offsets");

    const auto data = make_data(N_ROWS, N_COLS);

    if (!out_of_order) {
        for (size_t i = 0; i < arrays.size(); ++i) {
            if (!writer->write_rows(i, 0, N_ROWS, data.data())) {
                check(false, format + ": write_rows() succeeded");
                return false;
            }
        }
    } else {
        // write the second half first, then the first half: the running crc
        // cannot be used, so the writer has to replay the entry
        for (size_t i = 0; i < arrays.size(); ++i) {
            const size_t half = N_ROWS/2;
            if (!writer->write_rows(i, half, N_ROWS - half, data.data() + half*N_COLS)) {
                check(false, format + ": out-of-order write_rows() succeeded");
                return false;
            }
            if (!writer->write_rows(i, 0, half, data.data())) {
                check(false, format + ": out-of-order write_rows() (first half) succeeded");
                return false;
            }
        }
    }

    if (!writer->finish()) {
        check(false, format + ": finish() succeeded");
        return false;
    }

    return true;
}

static bool file_exists(const std::string & path) {
    if (FILE * f = fopen(path.c_str(), "rb")) {
        fclose(f);
        return true;
    }
    return false;
}

static size_t file_size(const std::string & path) {
    if (FILE * f = fopen(path.c_str(), "rb")) {
        fseek(f, 0, SEEK_END);
        const size_t s = (size_t) ftell(f);
        fclose(f);
        return s;
    }
    return 0;
}

int main(int argc, char ** argv) {
    // Writing into the caller's directory would leave an 8.8 GB sparse archive
    // behind (see the zip64 case below), so with no argument the test works in
    // its own temporary directory and removes it.
    std::string dir;
    bool cleanup = false;

    if (argc > 1) {
        dir = argv[1];
    } else {
        const auto tmp = std::filesystem::temp_directory_path() / "llama-test-dump-io";

        std::error_code ec;
        std::filesystem::remove_all(tmp, ec);
        std::filesystem::create_directories(tmp, ec);

        dir = tmp.string();
        cleanup = true;
    }

    // ---- f16 conversion matches ggml exactly
    {
        std::vector<float> src = { 0.0f, -0.0f, 1.0f, -1.0f, 0.1f, 65504.0f, 1e-8f, 3.14159f, -2.71828f, 1234.5f };
        std::vector<uint16_t> ours(src.size());
        std::vector<uint16_t> theirs(src.size());

        dump_f32_to_f16(src.data(), ours.data(), src.size());
        ggml_fp32_to_fp16_row(src.data(), theirs.data(), (int64_t) src.size());

        check(memcmp(ours.data(), theirs.data(), src.size()*2) == 0,
                "dump_f32_to_f16 matches ggml_fp32_to_fp16_row");
    }

    // ---- per-token int8: scale, rounding, zero rows, clamp
    {
        // amax = 1 gives s = 1/127, so the quants are the values times 127
        const float s_ref = 1.0f/127.0f;
        std::vector<float> row = { 1.0f, -1.0f, 0.0f, 0.25f, 62.5f/127.0f, 63.5f/127.0f, -62.5f/127.0f };

        std::vector<int8_t> q(row.size());
        float scale = 0.0f;

        dump_f32_to_i8_row(row.data(), q.data(), (int64_t) row.size(), &scale);

        check(fabsf(scale - s_ref) < 1e-9f, "i8: the scale is max|x| / 127");
        check_i8(q[0],  127, "i8: +max quantizes to +127");
        check_i8(q[1], -127, "i8: -max quantizes to -127");
        check_i8(q[2],    0, "i8: zero quantizes to 0");
        check_i8(q[3],   32, "i8: 0.25 -> 31.75 rounds to 32");

        // .5 ties go to even, which is what numpy's np.round does: 62.5 -> 62, 63.5 -> 64
        check_i8(q[4],  62, "i8: 62.5 rounds down to 62 (half to even)");
        check_i8(q[5],  64, "i8: 63.5 rounds up to 64 (half to even)");
        check_i8(q[6], -62, "i8: -62.5 rounds to -62 (half to even)");

        // every quant stays inside the signed byte range
        bool in_range = true;
        for (int8_t v : q) {
            in_range = in_range && v >= -127 && v <= 127;
        }
        check(in_range, "i8: every quant is within [-127, 127]");

        // a zero row has no range: scale 0 and zero quants, which a reader must
        // not divide by
        std::vector<float> zero(8, 0.0f);
        std::vector<int8_t> zq(zero.size(), 7);

        scale = 42.0f;
        dump_f32_to_i8_row(zero.data(), zq.data(), (int64_t) zero.size(), &scale);

        check(scale == 0.0f, "i8: an all-zero row gives scale 0");

        bool all_zero = true;
        for (int8_t v : zq) {
            all_zero = all_zero && v == 0;
        }
        check(all_zero, "i8: an all-zero row quantizes to zeros");

        // round-trip error on a random row must match the quantization bound
        std::vector<float> rnd(257);
        for (size_t i = 0; i < rnd.size(); ++i) {
            rnd[i] = sinf(0.37f*(float) i)*2.0f;
        }

        std::vector<int8_t> rq(rnd.size());
        dump_f32_to_i8_row(rnd.data(), rq.data(), (int64_t) rnd.size(), &scale);

        double err = 0.0, ref = 0.0, amax = 0.0;
        for (size_t i = 0; i < rnd.size(); ++i) {
            const double x = rnd[i], xh = rq[i]*scale;
            err += (x - xh)*(x - xh);
            ref += x*x;
            amax = std::max(amax, (double) fabsf(rnd[i]));
        }
        // uniform noise of width s has rms s/sqrt(12) = amax/(127*sqrt(12))
        const double predicted = amax/(127.0*sqrt(12.0));
        check(fabs(sqrt(err/rnd.size()) - predicted)/predicted < 0.05,
                "i8: measured error matches the s/sqrt(12) prediction");
        check(sqrt(err/ref) < 0.02, "i8: relative L2 error stays under 2% on this row");
    }

    // ---- int8 archive, for test-dump-format.py to read back
    {
        std::vector<float> rows = {
            1.0f, -1.0f, 0.0f,           // amax 1
            0.0f,  0.0f, 0.0f,           // all zero
            0.5f,  0.25f, -2.0f,         // amax 2
        };

        for (const std::string & format : { "npz", "safetensors" }) {
            const std::string path = dir + "/i8." + (format == "npz" ? "npz" : "safetensors");
            auto writer = dump_writer_create(format);

            std::vector<dump_array> arrays = { make_array("i8vals", "i8"), make_array("i8vals_scales", "f32") };
            arrays[0].scale_name    = "i8vals_scales";
            arrays[0].n_rows        = 3;
            arrays[1].n_rows        = 3;
            arrays[1].n_per_row     = 1;
            arrays[1].n_dims        = 1;

            if (!writer || !writer->begin(path, arrays)) {
                check(false, format + " i8: begin() succeeded");
                continue;
            }

            if (!writer->write_rows(0, 0, 3, rows.data())) {
                check(false, format + " i8: write_rows() succeeded");
                continue;
            }

            check(writer->finish(), format + " i8: finish() succeeded");
            check(file_exists(path), format + " i8: the final file exists");

            if (format == "npz") {
                check(file_size(path) > 0, "i8 npz: the file is not empty");
            }
        }

        // the estimate must count 1 byte per value plus the scales
        std::vector<dump_array> arrays = { make_array("i8vals", "i8"), make_array("i8vals_scales", "f32") };
        arrays[1].n_per_row = 1;
        arrays[1].n_dims    = 1;

        const size_t est = dump_estimate_bytes("dir", arrays);
        const size_t raw = (size_t) (N_ROWS*N_COLS)*1 + (size_t) N_ROWS*4;

        check(est >= raw, "i8: the estimate counts 1 byte per value plus 4 per scale");

        // a scale pairing that does not match must be refused before any file exists
        std::vector<dump_array> bad = { make_array("i8vals", "i8"), make_array("i8vals_scales", "f32") };
        bad[0].scale_name = "i8vals_scales";
        bad[1].n_per_row  = 1;
        bad[1].n_dims     = 1;
        bad[1].n_rows     = N_ROWS + 1;   // one scale short of one per row

        auto w = dump_writer_create("npz");
        const std::string bad_path = dir + "/i8-bad.npz";

        check(!w->begin(bad_path, bad), "i8: a mismatched scale array is refused");
        check(!file_exists(bad_path), "i8: the refused archive leaves no file");
    }

    // ---- npz, sequential
    const std::string npz = dir + "/simple.npz";
    if (write_simple("npz", npz)) {
        check(file_exists(npz), "npz: the final file exists");
        check(!file_exists(npz + ".part"), "npz: the .part file is renamed away");
        check(file_size(npz) > 0, "npz: the file is not empty");
    }

    // ---- npz, out-of-order writes
    const std::string npz_ooo = dir + "/simple-ooo.npz";
    if (write_simple("npz", npz_ooo, /*out_of_order=*/true)) {
        check(file_exists(npz_ooo), "npz out-of-order: the final file exists");
        // the payload must be identical to the sequential run apart from the
        // central directory's ordering-independent bytes, so same size at least
        check_eq(file_size(npz_ooo), file_size(npz), "npz out-of-order: same size as the sequential run");
    }

    // ---- safetensors
    const std::string st = dir + "/simple.safetensors";
    if (write_simple("safetensors", st)) {
        check(file_exists(st), "safetensors: the final file exists");
        check(file_size(st) > N_ROWS*N_COLS*6, "safetensors: file holds both arrays");
    }

    // ---- dir
    const std::string dr = dir + "/simple-dir";
    if (dump_writer_create("dir")) {
        auto writer = dump_writer_create("dir");

        std::vector<dump_array> arrays = { make_array("alpha", "f32"), make_array("beta", "f16") };

        if (writer->begin(dr, arrays)) {
            const auto data = make_data(N_ROWS, N_COLS);
            for (size_t i = 0; i < arrays.size(); ++i) {
                writer->write_rows(i, 0, N_ROWS, data.data());
            }
            check(writer->finish(), "dir: finish() succeeded");
            check(file_exists(dr + "/meta.json"), "dir: the manifest exists");
        }
    }

    // ---- estimate is an upper bound
    {
        std::vector<dump_array> arrays = { make_array("alpha", "f32"), make_array("beta", "f16") };

        const size_t est = dump_estimate_bytes("npz", arrays);

        if (file_exists(npz)) {
            check(est >= file_size(npz), "npz: the size estimate is an upper bound");
        }
    }

    // ---- a writer whose finish() never runs leaves no final file
    {
        auto writer = dump_writer_create("npz");

        std::vector<dump_array> arrays = { make_array("ghost", "f32") };

        if (writer->begin(dir + "/ghost.npz", arrays)) {
            // drop the writer without finishing
            writer.reset();
        }

        check(!file_exists(dir + "/ghost.npz"), "npz: an unfinished write leaves no final file");
    }

    // ---- sparse >4 GiB archive: exercises the ZIP64 records without writing
    //      4 GiB of data (the untouched region stays a hole)
    {
        auto writer = dump_writer_create("npz");

        // 2_200_000_000 f32 values = 8.8 GB: over the 32-bit entry size limit
        std::vector<dump_array> arrays;
        dump_array big = make_array("huge", "f32");
        big.n_rows    = 2200000000LL/4;
        big.n_per_row = 4;
        arrays.push_back(big);

        const std::string huge = dir + "/huge.npz";

        if (writer->begin(huge, arrays)) {
            // no rows are written: the data region stays sparse
            check(writer->finish(), "npz zip64: finish() succeeded");
            check(file_exists(huge), "npz zip64: the final file exists");
            check(file_size(huge) > 0xFFFFFFFFull, "npz zip64: the archive is over 4 GiB");
        } else {
            check(false, "npz zip64: begin() succeeded");
        }
    }

    if (cleanup) {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

    if (g_failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }

    printf("test-dump-io: all checks passed\n");
    return 0;
}
