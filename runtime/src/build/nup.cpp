// The player's game as a .nup package (nup.h).
#include "nup.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <vector>

#include "zstd.h"

namespace fs = std::filesystem;

namespace rt::build {
namespace {

// --- SHA-256 (FIPS 180-4): the TOC's hash and each file's -------------------------------------------------------

class Sha256 {
public:
    void Add(const uint8_t* p, size_t n) {
        length_ += n;
        while (n) {
            const size_t k = std::min(n, sizeof block_ - used_);
            std::memcpy(block_ + used_, p, k);
            used_ += k, p += k, n -= k;
            if (used_ == sizeof block_) Block(), used_ = 0;
        }
    }
    void Finish(uint8_t out[32]) {
        const uint64_t bits = length_ * 8;
        const uint8_t one = 0x80, zero = 0;
        Add(&one, 1);
        while (used_ != 56) Add(&zero, 1);
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) len[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
        Add(len, 8);
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 4; ++j) out[i * 4 + j] = static_cast<uint8_t>(h_[i] >> (24 - 8 * j));
        }
    }

private:
    static uint32_t Rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void Block() {
        static const uint32_t k[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = uint32_t{block_[i * 4]} << 24 | uint32_t{block_[i * 4 + 1]} << 16 | uint32_t{block_[i * 4 + 2]} << 8 |
                   block_[i * 4 + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = Rotr(w[i - 15], 7) ^ Rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = Rotr(w[i - 2], 17) ^ Rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = h + (Rotr(e, 6) ^ Rotr(e, 11) ^ Rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
            const uint32_t t2 = (Rotr(a, 2) ^ Rotr(a, 13) ^ Rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            h = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
        }
        h_[0] += a, h_[1] += b, h_[2] += c, h_[3] += d, h_[4] += e, h_[5] += f, h_[6] += g, h_[7] += h;
    }
    uint32_t h_[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t block_[64];
    size_t used_ = 0;
    uint64_t length_ = 0;
};

// --- The package's table of contents (SPEC.md 2-3) --------------------------------------------------------------

template <typename T> T Le(const uint8_t* p) {
    T v = 0;
    for (size_t i = 0; i < sizeof(T); ++i) v |= static_cast<T>(p[i]) << (8 * i);
    return v;
}

constexpr uint32_t kNone = 0xFFFFFFFF;

struct Package {
    uint64_t title_id;
    uint32_t root, exefs, romfs, version;
    uint8_t kind; // 0 base, 1 update, 2 add-on (DLC)
};
struct Dir {
    uint32_t name_off, name_len, first_child, child_count;
};
struct File {
    uint32_t name_off, name_len;
    uint64_t size, extent_offset, extent_size;
    uint8_t sha256[32];
    uint8_t codec; // 0 raw, 1 zstd
};

struct Toc {
    std::vector<Package> packages;
    std::vector<Dir> dirs;
    std::vector<File> files;
    std::vector<uint32_t> children;
    std::vector<uint8_t> strings;
};

/// The superblock and the TOC, checked (SPEC.md 6.1: the TOC's SHA-256 first, every offset against the file's size).
bool ReadToc(std::ifstream& f, const fs::path& path, Toc& t, std::string* why) {
    const std::string name = path.filename().string();
    const auto damaged = [&](const char* what) { return *why = name + " is not a .nup this game can read (" + what + ").", false; };
    std::error_code ec;
    const uint64_t length = fs::file_size(path, ec);
    uint8_t sb[0x80];
    if (ec || !f.read(reinterpret_cast<char*>(sb), sizeof sb) || std::memcmp(sb, "NUP\x01", 4) != 0) return damaged("no NUP header");
    const uint16_t header_size = Le<uint16_t>(sb + 0x04);
    const uint64_t toc_offset = Le<uint64_t>(sb + 0x08), toc_size = Le<uint64_t>(sb + 0x10);
    const uint64_t blob_offset = Le<uint64_t>(sb + 0x38), file_size = Le<uint64_t>(sb + 0x40);
    const uint32_t package_count = Le<uint32_t>(sb + 0x48), flags = Le<uint32_t>(sb + 0x4C);
    if (file_size != length) return damaged("its size is not the one in its header: cut short?");
    if (header_size < 0x80 || toc_offset != header_size || blob_offset % 16 || toc_size < 0x30 || toc_size > (1ull << 30) ||
        blob_offset < toc_offset + toc_size || blob_offset > file_size || package_count == 0 || flags != 0) {
        return damaged("a damaged header");
    }
    std::vector<uint8_t> toc(toc_size);
    f.seekg(static_cast<std::streamoff>(toc_offset));
    if (!f.read(reinterpret_cast<char*>(toc.data()), static_cast<std::streamsize>(toc.size()))) return damaged("cut short");
    Sha256 h;
    h.Add(toc.data(), toc.size());
    uint8_t sum[32];
    h.Finish(sum);
    if (std::memcmp(sum, sb + 0x18, 32) != 0) return damaged("its table of contents does not match its hash");

    if (std::memcmp(toc.data(), "TOC\x01", 4) != 0 || Le<uint32_t>(toc.data() + 4) != package_count) return damaged("a damaged table of contents");
    const uint64_t dir_count = Le<uint64_t>(toc.data() + 0x08), file_count = Le<uint64_t>(toc.data() + 0x10);
    const uint64_t pool_off = Le<uint64_t>(toc.data() + 0x18), pool_size = Le<uint64_t>(toc.data() + 0x20);
    const uint64_t dirs_at = 0x30 + uint64_t{package_count} * 0x40;
    if (dir_count > toc_size / 0x18 || file_count > toc_size / 0x50) return damaged("a damaged table of contents");
    const uint64_t files_at = dirs_at + dir_count * 0x18, children_at = files_at + file_count * 0x50;
    if (children_at > toc_size || pool_off > toc_size || pool_size > toc_size - pool_off) return damaged("a damaged table of contents");
    t.strings.assign(toc.begin() + static_cast<std::ptrdiff_t>(pool_off), toc.begin() + static_cast<std::ptrdiff_t>(pool_off + pool_size));
    for (uint32_t i = 0; i < package_count; ++i) {
        const uint8_t* p = toc.data() + 0x30 + i * 0x40;
        Package k{Le<uint64_t>(p), Le<uint32_t>(p + 0x08), Le<uint32_t>(p + 0x0C), Le<uint32_t>(p + 0x10), Le<uint32_t>(p + 0x14), p[0x18]};
        if (k.kind >= 5) return damaged("a package of a kind this game does not know");
        t.packages.push_back(k);
    }
    uint64_t slots = 0;
    for (uint64_t i = 0; i < dir_count; ++i) {
        const uint8_t* p = toc.data() + dirs_at + i * 0x18;
        const Dir d{Le<uint32_t>(p), Le<uint32_t>(p + 4), Le<uint32_t>(p + 8), Le<uint32_t>(p + 12)};
        slots = std::max(slots, uint64_t{d.first_child} + d.child_count);
        t.dirs.push_back(d);
    }
    if (children_at + slots * 4 > toc_size) return damaged("a damaged table of contents");
    for (uint64_t i = 0; i < slots; ++i) t.children.push_back(Le<uint32_t>(toc.data() + children_at + i * 4));
    for (uint64_t i = 0; i < file_count; ++i) {
        const uint8_t* p = toc.data() + files_at + i * 0x50;
        File x{Le<uint32_t>(p), Le<uint32_t>(p + 4), Le<uint64_t>(p + 0x08), Le<uint64_t>(p + 0x10), Le<uint64_t>(p + 0x18), {}, p[0x40]};
        std::memcpy(x.sha256, p + 0x20, 32);
        if (x.codec > 1) return damaged("a file stored with a compression this game does not know");
        if (x.extent_size && (x.extent_offset < blob_offset || x.extent_offset > file_size || x.extent_size > file_size - x.extent_offset)) {
            return damaged("a file outside the package");
        }
        if ((x.codec == 0 && x.extent_size != x.size) || (x.size && !x.extent_size)) return damaged("a damaged file record");
        t.files.push_back(x);
    }
    for (const Package& k : t.packages) {
        for (const uint32_t d : {k.root, k.exefs, k.romfs}) {
            if (d != kNone && d >= t.dirs.size()) return damaged("a damaged package record");
        }
    }
    return true;
}

/// A node's name, or "" when it is not one plain name (SPEC.md 6.1: names are labels, never paths).
std::string NodeName(const Toc& t, uint32_t off, uint32_t len) {
    if (uint64_t{off} + len > t.strings.size() || len == 0) return "";
    std::string s(reinterpret_cast<const char*>(t.strings.data()) + off, len);
    if (s == "." || s == ".." || s.find_first_of(std::string("/\\:\0", 4)) != std::string::npos) return "";
    return s;
}

/// The files under directory `dir`, by their path relative to it ('/' between names) into `out` (a later call's
/// files over an earlier's: the update over the base). False for a damaged tree.
bool Collect(const Toc& t, uint32_t dir, const std::string& prefix, int depth, std::map<std::string, const File*>& out) {
    if (depth > 64) return false; // (a loop)
    const Dir& d = t.dirs[dir];
    for (uint64_t i = d.first_child; i < uint64_t{d.first_child} + d.child_count; ++i) {
        const uint32_t node = t.children[i];
        if (node < t.dirs.size()) {
            const std::string name = NodeName(t, t.dirs[node].name_off, t.dirs[node].name_len);
            if (name.empty() || !Collect(t, node, prefix + name + "/", depth + 1, out)) return false;
        } else if (node - t.dirs.size() < t.files.size()) {
            const File& x = t.files[node - t.dirs.size()];
            const std::string name = NodeName(t, x.name_off, x.name_len);
            if (name.empty()) return false;
            out[prefix + name] = &x;
        } else {
            return false;
        }
    }
    return true;
}

fs::path Under(const fs::path& root, const std::string& relative) {
    const std::u8string u(relative.begin(), relative.end());
    return root / fs::path(u);
}

std::string Hex(uint64_t v) {
    char b[24];
    std::snprintf(b, sizeof b, "%016llX", static_cast<unsigned long long>(v));
    return b;
}

} // namespace

bool IsNup(const std::string& path) {
    std::error_code ec;
    if (path.empty() || !fs::is_regular_file(fs::path(path), ec)) return false;
    std::string ext = fs::path(path).extension().string();
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (ext == ".nup") return true;
    std::ifstream f(fs::path(path), std::ios::binary);
    char magic[4];
    return f.read(magic, 4) && std::memcmp(magic, "NUP\x01", 4) == 0;
}

bool UnpackNup(const std::string& nup, const std::string& game, const std::string& log,
               const std::function<void(double, const char*)>& progress, const std::atomic<bool>& cancel,
               std::string* why) {
    const fs::path path(nup);
    const std::string name = path.filename().string();
    std::ifstream f(path, std::ios::binary);
    if (!f) return *why = "Could not open " + nup + ".", false;
    Toc t;
    if (!ReadToc(f, path, t, why)) return false;

    // the packages: the base game, its updates (oldest first); DLC and other titles are left out
    std::string report = "nup: " + name + "\n";
    const Package* base = nullptr;
    for (const Package& k : t.packages) {
        static const char* kinds[] = {"base", "update", "add-on (DLC)", "add-on update", "system"};
        report += std::string("  ") + kinds[k.kind] + " " + Hex(k.title_id) + " version " + std::to_string(k.version) + "\n";
        if (k.kind == 0) {
            if (base) return *why = name + " holds two base games: make it again with only this game in it.", false;
            base = &k;
        }
    }
    if (!base) {
        return *why = name + " holds no base game (an update alone): make it again with NUP from the base game and the "
                             "1.0.1 update together.", false;
    }
    std::vector<const Package*> updates;
    for (const Package& k : t.packages) {
        if (k.kind == 1 && (k.title_id & ~0xFFFull) == (base->title_id & ~0xFFFull)) updates.push_back(&k);
    }
    std::stable_sort(updates.begin(), updates.end(), [](const Package* a, const Package* b) { return a->version < b->version; });

    // what goes where: the newest exefs, the base's romfs with each update's files over it
    const Package* code = base;
    for (const Package* u : updates) {
        if (u->exefs != kNone) code = u;
    }
    if (code->exefs == kNone) return *why = name + " holds no game program (no exefs).", false;
    std::map<std::string, const File*> exefs, romfs;
    bool ok = Collect(t, code->exefs, "", 0, exefs);
    if (base->romfs != kNone) ok = ok && Collect(t, base->romfs, "", 0, romfs);
    for (const Package* u : updates) {
        if (u->romfs != kNone) ok = ok && Collect(t, u->romfs, "", 0, romfs);
    }
    if (!ok) return *why = name + " is not a .nup this game can read (a damaged file tree).", false;
    if (!exefs.count("main")) return *why = name + " holds no game program (no exefs/main).", false;
    if (romfs.empty()) return *why = name + " holds no game data (no romfs).", false;
    report += "  exefs from the " + std::string(code == base ? "base game" : "update") + " (version " +
              std::to_string(code->version) + "), romfs from the base game" +
              (updates.empty() ? std::string() : " and " + std::to_string(updates.size()) + " update(s)") + "\n";

    // room: the unpacked files and some to spare
    uint64_t total = 0;
    for (const auto* m : {&exefs, &romfs}) {
        for (const auto& [_, x] : *m) total += x->size;
    }
    std::error_code ec;
    fs::create_directories(fs::path(game).parent_path(), ec);
    const fs::space_info room = fs::space(fs::path(game).parent_path(), ec);
    if (!ec && room.available < total + (2ull << 30)) {
        char b[160];
        std::snprintf(b, sizeof b, "Not enough free disk space to unpack: %.1f GB needed, %.1f GB free.",
                      (total + (2ull << 30)) / 1e9, room.available / 1e9);
        return *why = b, false;
    }
    fs::remove_all(fs::path(game), ec);

    // the files, each decompressed and checked against its SHA-256
    ZSTD_DStream* zs = ZSTD_createDStream();
    std::vector<char> in(1 << 20), out(std::max<size_t>(ZSTD_DStreamOutSize(), 1 << 20));
    uint64_t written = 0;
    const auto write = [&](const fs::path& to, const std::string& label, const File& x) {
        fs::create_directories(to.parent_path(), ec);
        std::ofstream o(to, std::ios::binary | std::ios::trunc);
        if (!o) return *why = "Could not write " + to.string() + ".", false;
        Sha256 h;
        uint64_t got = 0;
        const auto put = [&](const char* p, size_t n) {
            h.Add(reinterpret_cast<const uint8_t*>(p), n);
            got += n, written += n;
            return static_cast<bool>(o.write(p, static_cast<std::streamsize>(n)));
        };
        f.clear();
        f.seekg(static_cast<std::streamoff>(x.extent_offset));
        if (x.codec == 1) ZSTD_initDStream(zs);
        size_t last = 0; // (zstd: 0 once a whole frame is decoded)
        for (uint64_t left = x.extent_size; left;) {
            if (cancel) return *why = "cancelled", false;
            const size_t k = static_cast<size_t>(std::min<uint64_t>(left, in.size()));
            if (!f.read(in.data(), static_cast<std::streamsize>(k))) return *why = "Could not read " + nup + ".", false;
            left -= k;
            if (x.codec == 0) {
                if (!put(in.data(), k)) return *why = "Could not write " + to.string() + " (disk full?)", false;
            } else {
                ZSTD_inBuffer zin{in.data(), k, 0};
                while (zin.pos < zin.size) {
                    ZSTD_outBuffer zout{out.data(), out.size(), 0};
                    last = ZSTD_decompressStream(zs, &zout, &zin);
                    if (ZSTD_isError(last) || got + zout.pos > x.size) {
                        return *why = name + " is damaged: " + label + " does not decompress.", false;
                    }
                    if (!put(out.data(), zout.pos)) return *why = "Could not write " + to.string() + " (disk full?)", false;
                }
            }
            progress(total ? static_cast<double>(written) / static_cast<double>(total) : 1.0, "Unpacking the game files");
        }
        uint8_t sum[32];
        h.Finish(sum);
        if (got != x.size || (x.codec == 1 && x.size && last != 0) || std::memcmp(sum, x.sha256, 32) != 0) {
            return *why = name + " is damaged: " + label + " does not match its hash. Make the .nup again.", false;
        }
        return true;
    };
    for (const auto& [from, to] : {std::pair{&exefs, std::string("exefs")}, std::pair{&romfs, std::string("romfs")}}) {
        fs::create_directories(fs::path(game) / to, ec);
        for (const auto& [rel, x] : *from) {
            if (!write(Under(fs::path(game) / to, rel), to + "/" + rel, *x)) {
                ZSTD_freeDStream(zs);
                fs::remove_all(fs::path(game), ec);
                return false;
            }
        }
    }
    ZSTD_freeDStream(zs);
    report += "  " + std::to_string(exefs.size() + romfs.size()) + " files, " + std::to_string(total) + " bytes\n";
    std::ofstream(fs::path(log), std::ios::binary | std::ios::trunc) << report;
    return true;
}

} // namespace rt::build
