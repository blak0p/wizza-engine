// NemoChonk target index, v1. The GGUF directory is always the authority.
// One checked descriptor per projection, not one pointer per expert.
#pragma once
#include <cstdlib>
#include <sstream>
#include <memory>
#include <future>
#include <unordered_map>
#include <cstring>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#else
#include <unistd.h>
#include <cerrno>
#endif

struct wizza_nc_index {
    struct row {
        uint32_t layer, down, shard, type;
        uint64_t offset, stride;
    };
    static_assert(sizeof(row) == 32, "unexpected NC index ABI");
    std::unordered_map<const llama_model_loader::llama_tensor_weight *, row> rows;
#ifdef _WIN32
    struct reader {
        HANDLE handle = INVALID_HANDLE_VALUE;
        ~reader() { if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle); }
    } readers[4];
    int active = -1;
#endif
    bool logged = false;
    bool warned = false;

    explicit wizza_nc_index(const llama_model_loader & loader) {
        const char * path = std::getenv("WIZZA_NC_INDEX");
        if (!path || !*path || loader.get_arch_name() != "nemochonk") return;
        try {
            llama_file in(path, "rb");
            if (in.size() != 40 + 56 * sizeof(row)) throw std::runtime_error("wrong size");
            char header[40];
            in.read_raw(header, sizeof(header));
            if (std::memcmp(header, "WZNCIDX1", 8)) throw std::runtime_error("wrong format");
            // Python checked the directory digest. Reconcile every entry again with the
            // native file handles, including the inner GGML block geometry.
            for (int i = 0; i < 56; ++i) {
                row r;
                in.read_raw(&r, sizeof(r));
                if (r.layer >= 40 || r.down > 1 || r.shard >= loader.files.size()) {
                    throw std::runtime_error("invalid layer, projection or shard");
                }
                const auto name = "blk." + std::to_string(r.layer) +
                    (r.down ? ".ffn_down_exps.weight" : ".ffn_up_exps.weight");
                const auto * w = loader.get_weight(name.c_str());
                if (!w || w->idx != r.shard || w->offs != r.offset || uint32_t(w->tensor->type) != r.type ||
                    w->tensor->ne[0] != (r.down ? 4096 : 768) || w->tensor->ne[1] != (r.down ? 768 : 4096) ||
                    w->tensor->ne[2] != 512 || w->tensor->ne[3] != 1 || w->tensor->nb[2] != r.stride ||
                    !r.stride || ggml_nbytes(w->tensor) != 512 * r.stride ||
                    !rows.emplace(w, r).second) throw std::runtime_error("stale or duplicate projection");
            }
            open_pack(loader, std::getenv("WIZZA_NC_PACK"));
        } catch (const std::exception & e) {
            rows.clear();
            fprintf(stderr, "[wizza-nc] ignoring index: %s\n", e.what());
        }
    }

    using weight = llama_model_loader::llama_tensor_weight;

    struct view { uint64_t off; int64_t dense; };
    std::unordered_map<const weight *, view> views;
    std::unique_ptr<llama_file> pool;
    std::vector<uint8_t> slab;
    size_t packed = 0, direct = 0;
    ~wizza_nc_index() {
        if (packed || direct) fprintf(stderr, "[wizza-nc] pack reads: dense=%zu direct=%zu\n", packed, direct);
    }

    void open_pack(const llama_model_loader & loader, const char * path) {
        if (!path || !*path) return;
        try {
            const std::string base = std::string(path) + "/";
            llama_file map((base+"index.txt").c_str(), "rb");
            if (!map.size() || map.size() > (8u << 20)) throw std::runtime_error("pack index size");
            std::string raw(map.size(), '\0');
            map.read_raw(raw.data(), raw.size());
            std::istringstream in(raw);
            std::string magic, name;
            uint64_t count, bytes, end = 0;
            if (!(in >> magic >> count >> bytes) || magic != "WZNCPK2" || !count ||
                    count > 65536 || !bytes || bytes > (512u << 20)) throw std::runtime_error("pack header");
            pool = std::make_unique<llama_file>((base+"dense.bin").c_str(), "rb");
            if (pool->size() != bytes) throw std::runtime_error("pool length");
            for (uint64_t i = 0; i < count; ++i) {
                uint32_t shard, type;
                uint64_t off, len;
                int64_t pos;
                if (!(in >> name >> shard >> type >> off >> len >> pos)) throw std::runtime_error("pack row");
                const weight * w = loader.get_weight(name.c_str());
                if (!w || w->idx != shard || w->offs != off || uint32_t(w->tensor->type) != type ||
                    ggml_nbytes(w->tensor) != len || rows.count(w) || pos < -1 ||
                    !views.emplace(w, view{off, pos}).second) throw std::runtime_error("stale projection");
                if (pos >= 0) {
                    if ((type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) ||
                        uint64_t(pos) != ((end+63)&~uint64_t(63)) || uint64_t(pos) > bytes ||
                        len > bytes - uint64_t(pos) || len > (16u << 20)) throw std::runtime_error("invalid dense range");
                    end = uint64_t(pos) + len;
                }
            }
            if (in >> name || end != bytes || count + rows.size() != loader.weights_map.size())
                throw std::runtime_error("incomplete projection directory");
        } catch (const std::exception & e) {
            fprintf(stderr, "[wizza-nc] using original weights: %s\n", e.what());
            views.clear();
            pool.reset();
        }
    }

    bool load_dense(const weight * w, ggml_tensor * dst, bool check) {
        auto it = views.find(w);
        if (!pool || it == views.end() || it->second.dense < 0 || !dst->data ||
            dst->type != w->tensor->type || !ggml_is_contiguous(dst) ||
            ggml_nbytes(dst) != ggml_nbytes(w->tensor)) return false;
        const size_t n = ggml_nbytes(dst);
        try {
            slab.resize(n);
            pool->seek(size_t(it->second.dense), SEEK_SET);
            pool->read_raw(slab.data(), n);
        } catch (const std::exception & e) {
            fprintf(stderr,"[wizza-nc] dense read failed, reverting to GGUF: %s\n", e.what());
            pool.reset();
            return false;
        }
        if (check && !ggml_validate_row_data(dst->type, slab.data(), n))
            throw std::runtime_error("invalid dense row");
        ggml_backend_tensor_set(dst, slab.data(), 0, n);
        ++packed;
        return true;
    }


    size_t mapped_offset(const weight * w) {
        auto v = views.find(w);
        if (v != views.end()) { ++direct; return size_t(v->second.off); }
        if (rows.empty()) return w->offs;
        const auto it = rows.find(w);
        return it == rows.end() ? w->offs : size_t(it->second.offset);
    }

    // Read from the *same open file*, directly into the pinned buffer. A second
    // whole-file mapping can briefly double the working set on Windows.
    void read_lane(llama_file * file, int lane, uint64_t pos, uint8_t * dst, size_t bytes) {
#ifdef _WIN32
        GGML_UNUSED(file);
        HANDLE h = readers[lane].handle;
        LARGE_INTEGER off;
        off.QuadPart = pos;
        if (!SetFilePointerEx(h, off, nullptr, FILE_BEGIN)) throw std::runtime_error("seek");
#else
        GGML_UNUSED(lane);
#endif
        while (bytes) {
            const size_t n = std::min<size_t>(bytes, 8u << 20);
#ifdef _WIN32
            DWORD got;
            if (!ReadFile(h, dst, DWORD(n), &got, nullptr) || !got) throw std::runtime_error("ReadFile");
#else
            const auto got = pread(file->file_id(), dst, n, off_t(pos));
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) throw std::runtime_error("pread");
#endif
            dst += got;
            pos += got;
            bytes -= got;
        }
    }

    bool load(const weight * w, llama_file * file, ggml_tensor * dst) {
        if (rows.empty() || file->has_direct_io()) return false;
        const auto it = rows.find(w);
        if (it == rows.end() || ggml_nbytes(dst) != ggml_nbytes(w->tensor) ||
            dst->type != w->tensor->type || !ggml_is_contiguous(dst)) return false;
        const row & r = it->second;
        try {
#ifdef _WIN32
            if (active != int(r.shard)) {
                HANDLE src = (HANDLE)_get_osfhandle(file->file_id());
                for (auto & rd : readers) {
                    if (rd.handle != INVALID_HANDLE_VALUE) CloseHandle(rd.handle);
                    rd.handle = ReOpenFile(src, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                           FILE_FLAG_SEQUENTIAL_SCAN);
                    if (rd.handle == INVALID_HANDLE_VALUE) throw std::runtime_error("ReOpenFile");
                }
                active = int(r.shard);
            }
#endif
            auto * out = static_cast<uint8_t *>(dst->data);
            const size_t chunk = size_t(r.stride) * 128;
            const auto read = [&](int i) { read_lane(file, i, r.offset + i*chunk, out + i*chunk, chunk); };
            std::future<void> jobs[3];
            for (int i = 0; i < 3; ++i) jobs[i] = std::async(std::launch::async, read, i);
            read(3);
            for (auto & job : jobs) job.get();
            if (!logged) {
                fprintf(stderr, "[wizza-nc] indexed GGUF -> host, %zu validated projections\n", rows.size());
                logged = true;
            }
            return true;
        } catch (const std::exception & e) {
            if (!warned) fprintf(stderr, "[wizza-nc] indexed load unavailable: %s\n", e.what());
            warned = true;
            rows.clear();
            return false; // caller re-reads the entire tensor, including any partial copy
        }
    }
};
