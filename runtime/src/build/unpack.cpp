// The player's dump unpacked (unpack.h).
#include "unpack.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

#include "../platform/platform.h"

namespace fs = std::filesystem;

namespace rt::build {
namespace {

std::string Utf8(const fs::path& p) {
    const std::u8string s = p.u8string();
    return std::string(s.begin(), s.end());
}

/// Mario & Luigi: Brothership's title ID; its update's is this | 0x800. A Game files folder is often the player's
/// whole Switch folder, other games' .nsp files beside ours: only this title's are used.
constexpr uint64_t kTitleId = 0x01006D0017F7A000ull, kUpdateTitleId = kTitleId | 0x800;

/// A PFS0 container (an .nsp): its files, their offsets counted from the end of the header (16 bytes + 24 per entry
/// + the string table - not from the file's start: README "1.0.1").
struct Nsp {
    fs::path file;
    struct Entry {
        std::string name;
        uint64_t offset, size; // absolute in the file
    };
    std::vector<Entry> entries;
    const Entry* program = nullptr; // the largest .nca: the program's (the others: control, legal, meta)
    const Entry* ticket = nullptr;  // the .tik (rights-ID crypto), if any
    uint64_t title = 0;             // its title ID (TitleOf), 0 when nothing says
};

bool ReadNsp(const fs::path& file, Nsp& n, std::string* why) {
    n.file = file;
    std::ifstream f(file, std::ios::binary);
    uint8_t h[16];
    if (!f.read(reinterpret_cast<char*>(h), 16) || std::memcmp(h, "PFS0", 4) != 0) {
        return *why = file.filename().string() + " is not an .nsp (PFS0) file", false;
    }
    uint32_t count, strings;
    std::memcpy(&count, h + 4, 4);
    std::memcpy(&strings, h + 8, 4);
    if (count > 4096 || strings > (1u << 20)) return *why = file.filename().string() + ": damaged header", false;
    std::vector<uint8_t> e(size_t{count} * 24), s(strings);
    f.read(reinterpret_cast<char*>(e.data()), static_cast<std::streamsize>(e.size()));
    f.read(reinterpret_cast<char*>(s.data()), static_cast<std::streamsize>(s.size()));
    if (!f) return *why = file.filename().string() + ": damaged header", false;
    const uint64_t data = 16 + uint64_t{count} * 24 + strings;
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t off, size;
        uint32_t name;
        std::memcpy(&off, &e[i * 24], 8);
        std::memcpy(&size, &e[i * 24 + 8], 8);
        std::memcpy(&name, &e[i * 24 + 16], 4);
        if (name >= strings) return *why = file.filename().string() + ": damaged header", false;
        n.entries.push_back({std::string(reinterpret_cast<const char*>(&s[name]), strnlen(reinterpret_cast<const char*>(&s[name]), strings - name)),
                             data + off, size});
    }
    for (const Nsp::Entry& x : n.entries) {
        const std::string ext = fs::path(x.name).extension().string();
        const bool meta = x.name.size() > 9 && x.name.compare(x.name.size() - 9, 9, ".cnmt.nca") == 0;
        if (ext == ".nca" && !meta && (!n.program || x.size > n.program->size)) n.program = &x;
        if (ext == ".tik") n.ticket = &x;
    }
    if (!n.program) return *why = file.filename().string() + " holds no program", false;
    return true;
}

std::vector<fs::path> NspFiles(const std::string& source) {
    std::vector<fs::path> files;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(fs::path(source), ec)) {
        std::string ext = e.path().extension().string();
        for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (e.is_regular_file(ec) && ext == ".nsp") files.push_back(e.path());
    }
    std::sort(files.begin(), files.end());
    return files;
}

std::string ReadText(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), {});
}

/// hactool's output with every key value masked (it echoes values in its warnings and errors): no run of 32 or more hex
/// digits survives; the key names and the rest of the line stay (a failure's reason, the player's report).
std::string WithoutKeys(const std::string& text) {
    std::string out;
    for (size_t i = 0; i < text.size();) {
        size_t run = 0;
        while (i + run < text.size() && std::isxdigit(static_cast<unsigned char>(text[i + run]))) ++run;
        if (run >= 32) out += "<key>";
        else out.append(text, i, std::max<size_t>(run, 1));
        i += std::max<size_t>(run, 1);
    }
    return out;
}

/// prod.keys as hactool reads it. Some dumpers (seen 2026-11-01 with a newer console's dump) write the *_kek_source
/// keys with one byte too many - 34 hex digits, the same last byte on all of them, the first 32 the key (checked
/// against an older dump of the same console: 27 of 27 equal) - and hactool stops at the first ("must be 32 hex
/// digits"); no key hactool reads has 34 digits. Those are cut to 32 in a copy in `work` (removed with it); `fixed`
/// gets their names. The player's file itself when nothing needed it.
fs::path KeysForHactool(const fs::path& keys, const fs::path& work, std::vector<std::string>& fixed) {
    std::ifstream in(keys, std::ios::binary);
    std::string text((std::istreambuf_iterator<char>(in)), {}), out, line;
    const auto trim = [](std::string v) {
        const size_t b = v.find_first_not_of(" \t\r"), e = v.find_last_not_of(" \t\r");
        return b == std::string::npos ? std::string() : v.substr(b, e - b + 1);
    };
    for (size_t i = 0; i <= text.size(); ++i) {
        if (i < text.size() && text[i] != '\n') {
            line += text[i];
            continue;
        }
        const size_t eq = line.find('=');
        const std::string value = eq == std::string::npos ? std::string() : trim(line.substr(eq + 1));
        const bool hex = !value.empty() && std::all_of(value.begin(), value.end(), [](char c) { return std::isxdigit(static_cast<unsigned char>(c)) != 0; });
        if (hex && value.size() == 34) {
            const std::string name = trim(line.substr(0, eq));
            fixed.push_back(name);
            line = name + " = " + value.substr(0, 32);
        }
        out += line + (i < text.size() ? "\n" : "");
        line.clear();
    }
    if (fixed.empty()) return keys;
    const fs::path copy = work / "prod.keys";
    std::ofstream(copy, std::ios::binary | std::ios::trunc) << out;
    return copy;
}

/// The ticket's bytes (`b`, its first 0x400) and where its body starts (after the signature, its size by the
/// signature type); 0 for a damaged one.
size_t TicketBody(const Nsp& n, std::vector<uint8_t>& b) {
    std::ifstream t(n.file, std::ios::binary);
    t.seekg(static_cast<std::streamoff>(n.ticket->offset));
    b.assign(std::min<uint64_t>(n.ticket->size, 0x400), 0);
    if (b.size() < 4 || !t.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(b.size()))) return 0;
    uint32_t sig;
    std::memcpy(&sig, b.data(), 4);
    const size_t body = sig == 0x10000 || sig == 0x10003 ? 0x240 : sig == 0x10001 || sig == 0x10004 ? 0x140
                        : sig == 0x10002 || sig == 0x10005 ? 0x80 : 0;
    return body && b.size() >= body + 0x170 ? body : 0;
}

/// A ticket's rights ID and encrypted title key as hex (title.keys' line: "<rights id> = <title key>"). In the body
/// (TicketBody) the title key at 0x40, its type at 0x141 (0 common, 1 personalized: encrypted for one console, which
/// hactool cannot use) and the rights ID at 0x160. False (`why`) for a damaged or personalized ticket.
bool ReadTicket(const Nsp& n, std::string& rights, std::string& key, std::string* why) {
    std::vector<uint8_t> b;
    const size_t body = TicketBody(n, b);
    const std::string name = n.file.filename().string();
    if (!body) return *why = "Damaged ticket in " + name, false;
    if (b[body + 0x141] != 0) {
        return *why = name + " has a personalized ticket (tied to one console). Dump it again with the dumper's option "
                             "to remove console-specific data.", false;
    }
    static const char* hex = "0123456789abcdef";
    const auto hexed = [&](size_t at) {
        std::string s;
        for (size_t i = at; i < at + 16; ++i) s += hex[b[i] >> 4], s += hex[b[i] & 15];
        return s;
    };
    rights = hexed(body + 0x160), key = hexed(body + 0x40);
    return true;
}

uint64_t TreeSize(const fs::path& dir) {
    uint64_t total = 0;
    std::error_code ec;
    for (const auto& e : fs::recursive_directory_iterator(dir, ec)) {
        if (e.is_regular_file(ec)) total += e.file_size(ec);
    }
    return total;
}

/// A title ID in a file's name ("Game [01006D0017F7A000][v0].nsp", the dumpers' and shops' naming): a run of exactly
/// 16 hex digits starting with 01. 0 when there is none.
uint64_t NamedTitle(const fs::path& file) {
    const std::string s = Utf8(file.filename());
    for (size_t i = 0; i < s.size();) {
        size_t run = 0;
        while (i + run < s.size() && std::isxdigit(static_cast<unsigned char>(s[i + run]))) ++run;
        if (run == 16 && s.compare(i, 2, "01") == 0) return std::stoull(s.substr(i, 16), nullptr, 16);
        i += std::max<size_t>(run, 1);
    }
    return 0;
}

/// An .nsp's title ID: its ticket's rights ID (the title ID, then the key generation: an eShop dump's base and every
/// update have a ticket), else its file name's. 0 when neither says (a cartridge dump's base, renamed).
uint64_t TitleOf(const Nsp& n) {
    if (n.ticket) {
        std::vector<uint8_t> b;
        if (const size_t body = TicketBody(n, b)) {
            uint64_t title = 0;
            for (size_t i = 0; i < 8; ++i) title = title << 8 | b[body + 0x160 + i];
            if (title) return title;
        }
    }
    return NamedTitle(n.file);
}

std::string Hex16(uint64_t v) {
    char b[17];
    std::snprintf(b, sizeof b, "%016llX", static_cast<unsigned long long>(v));
    return b;
}

/// The Game files folder's .nsp files sorted out: the base game and its update, other games' skipped.
struct Picked {
    std::vector<Nsp> nsps; // this title's (or saying no title ID), the largest program first
    const Nsp* base = nullptr;
    const Nsp* update = nullptr;
    std::vector<std::string> skipped; // other games' files, by name
};

/// Only this title's files (kTitleId, kUpdateTitleId: TitleOf; one whose ID nothing says counts as ours - a file named
/// for another game is skipped unread). The base: the largest program not the update's; the update: the one with the
/// update's ID, else the next largest saying no ID. False (`why`) when there is no base or a file of ours is damaged.
bool PickNsps(const std::string& source, Picked& p, std::string* why) {
    const auto ours = [](uint64_t title) { return !title || title == kTitleId || title == kUpdateTitleId; };
    for (const fs::path& f : NspFiles(source)) {
        if (!ours(NamedTitle(f))) {
            p.skipped.push_back(Utf8(f.filename()));
            continue;
        }
        Nsp n;
        if (!ReadNsp(f, n, why)) return false;
        n.title = TitleOf(n);
        if (!ours(n.title)) {
            p.skipped.push_back(Utf8(f.filename()));
            continue;
        }
        p.nsps.push_back(std::move(n));
    }
    std::sort(p.nsps.begin(), p.nsps.end(), [](const Nsp& x, const Nsp& y) { return x.program->size > y.program->size; });
    for (const Nsp& n : p.nsps) {
        if (!p.base && n.title == kTitleId) p.base = &n;
        if (!p.update && n.title == kUpdateTitleId) p.update = &n;
    }
    for (const Nsp& n : p.nsps) { // (files saying no title ID: the base when none says it is, then the update)
        if (!n.title && !p.base) p.base = &n;
        else if (!n.title && !p.update && &n != p.base) p.update = &n;
    }
    if (p.base) return true;
    if (p.nsps.empty() && p.skipped.empty()) return *why = "No .nsp files in " + source + ".", false;
    std::string others;
    for (const std::string& s : p.skipped) others += (others.empty() ? " Other games' files skipped: " : ", ") + s;
    *why = "No Mario & Luigi: Brothership base game .nsp in " + source + " (title ID " + Hex16(kTitleId) +
           (p.update ? "; only its update is there" : "") + ")." + (others.empty() ? "" : others + ".");
    return false;
}

/// What the unpacked folder was made from: the base's and the update's names and sizes (<game>/unpacked.txt).
std::string Stamp(const Picked& p) {
    std::vector<fs::path> files;
    for (const Nsp* n : {p.base, p.update}) {
        if (n) files.push_back(n->file);
    }
    std::sort(files.begin(), files.end());
    std::string s;
    std::error_code ec;
    for (const fs::path& f : files) s += f.filename().string() + " " + std::to_string(fs::file_size(f, ec)) + "\n";
    return s;
}

} // namespace

bool IsPacked(const std::string& source) {
    return !source.empty() && !NspFiles(source).empty();
}

bool UnpackNeeded(const std::string& source, const std::string& game) {
    std::error_code ec;
    Picked p;
    std::string why;
    if (!PickNsps(source, p, &why)) return true; // (Unpack says why)
    return !fs::exists(fs::path(game) / "exefs" / "main", ec) || ReadText(fs::path(game) / "unpacked.txt") != Stamp(p);
}

bool Unpack(const UnpackArgs& a, const std::function<void(double, const char*)>& progress,
            const std::atomic<bool>& cancel, std::string* why) {
    std::error_code ec;
    // the files: the base game and its update, as dumped (PickNsps: other games' beside them skipped)
    Picked picked;
    if (!PickNsps(a.source, picked, why)) return false;
    const Nsp& base = *picked.base;
    const Nsp* update = picked.update;
    fs::path keys = a.keys;
    if (fs::is_directory(keys, ec)) keys /= "prod.keys";
    if (a.keys.empty() || !fs::exists(keys, ec)) return *why = "Choose your keys first (Settings: Keys - the folder with prod.keys).", false;

    // room: the cut-out NCAs, then the unpacked game (about the base program's size) and some to spare
    const uint64_t temp = base.program->size + (update ? update->program->size : 0);
    const uint64_t need = temp + base.program->size + (2ull << 30);
    fs::create_directories(fs::path(a.game).parent_path(), ec);
    const fs::space_info room = fs::space(fs::path(a.game).parent_path(), ec);
    if (!ec && room.available < need) {
        char b[160];
        std::snprintf(b, sizeof b, "Not enough free disk space to unpack: %.1f GB needed, %.1f GB free.", need / 1e9,
                      room.available / 1e9);
        return *why = b, false;
    }
    fs::remove_all(fs::path(a.game), ec);
    fs::create_directories(fs::path(a.game), ec); // (hactool makes only the last folder of --exefsdir / --romfsdir)
    fs::create_directories(fs::path(a.work), ec);

    // 1. the program NCAs cut out (hactool reads files, not entries of an .nsp)
    const auto cut = [&](const Nsp& n, const fs::path& to, uint64_t& copied) {
        std::ifstream in(n.file, std::ios::binary);
        std::ofstream out(to, std::ios::binary | std::ios::trunc);
        in.seekg(static_cast<std::streamoff>(n.program->offset));
        std::vector<char> buf(8 << 20);
        for (uint64_t left = n.program->size; left;) {
            if (cancel) return *why = "cancelled", false;
            const size_t k = static_cast<size_t>(std::min<uint64_t>(left, buf.size()));
            if (!in.read(buf.data(), static_cast<std::streamsize>(k)) || !out.write(buf.data(), static_cast<std::streamsize>(k))) {
                return *why = "Could not copy out of " + n.file.filename().string() + " (disk full?)", false;
            }
            left -= k, copied += k;
            progress(0.4 * static_cast<double>(copied) / static_cast<double>(temp), "Reading the game files");
        }
        return true;
    };
    const fs::path base_nca = fs::path(a.work) / "base.nca", update_nca = fs::path(a.work) / "update.nca";
    uint64_t copied = 0;
    const auto clean = [&] { fs::remove_all(fs::path(a.work), ec); };
    if (!cut(base, base_nca, copied) || (update && !cut(*update, update_nca, copied))) return clean(), false;

    // 2. hactool: the update over the base (or the base alone)
    std::vector<std::string> fixed;
    const fs::path hactool_keys = KeysForHactool(keys, fs::path(a.work), fixed);
    std::string note; // (the log's first line: the keys cut to 32 digits, by name)
    for (const std::string& n : fixed) note += (note.empty() ? "keys: 34 hex digits cut to 32 (a dumper's extra byte): " : ", ") + n;
    if (!note.empty()) note += "\n";
    for (size_t i = 0; i < picked.skipped.size(); ++i) {
        note += (i ? ", " : "skipped (not Mario & Luigi: Brothership): ") + picked.skipped[i] + (i + 1 == picked.skipped.size() ? "\n" : "");
    }
    std::vector<std::string> args{a.hactool, "-k", Utf8(hactool_keys), "--exefsdir=" + Utf8(fs::path(a.game) / "exefs"),
                                  "--romfsdir=" + Utf8(fs::path(a.game) / "romfs")};
    // The title keys: --titlekey reaches only the NCA named last, so the base (with --basenca) finds its own in
    // title.keys - an eShop dump's base has a ticket of its own (a cartridge's has none: our dumps, 2026-11-04). hactool
    // reads that file only from $HOME/.switch, so HOME is the work folder for it (the player's own ~/.switch unread).
    std::string title_keys;
    for (const Nsp* n : {&base, update}) {
        if (!n || !n->ticket) continue;
        std::string rights, key;
        if (!ReadTicket(*n, rights, key, why)) return clean(), false;
        title_keys += rights + " = " + key + "\n";
        if (n == (update ? update : &base)) args.push_back("--titlekey=" + key);
    }
    fs::create_directories(fs::path(a.work) / ".switch", ec);
    std::ofstream(fs::path(a.work) / ".switch" / "title.keys", std::ios::binary | std::ios::trunc) << title_keys;
    if (update) args.push_back("--basenca=" + Utf8(base_nca));
    args.push_back(Utf8(update ? update_nca : base_nca));
    const fs::path raw = fs::path(a.work) / "hactool.out";
    std::string error;
    platform::Child* c = platform::StartChild(args, Utf8(raw), &error,
                                              {"HOME=" + Utf8(fs::path(a.work)), "XDG_CONFIG_HOME=" + Utf8(fs::path(a.work))});
    if (!c) return clean(), *why = "Could not start hactool (" + error + "). If antivirus blocked it, allow the tools folder.", false;
    int code = 0;
    for (int tick = 0; !platform::ChildDone(c, &code); ++tick) {
        if (cancel) {
            platform::KillChild(c);
            platform::FreeChild(c);
            clean();
            return *why = "cancelled", false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (tick % 20 == 0) {
            const double done = static_cast<double>(TreeSize(fs::path(a.game))) / static_cast<double>(base.program->size);
            progress(0.4 + 0.6 * std::min(done, 0.99), "Unpacking the game files");
        }
    }
    platform::FreeChild(c);
    const std::string out = note + WithoutKeys(ReadText(raw));
    // (a crash loses the end of hactool's output - its stdout is buffered - so the exit code is the clue left; a crash
    // is negative on both hosts: Windows' 0xC... status, POSIX's -signal)
    std::ofstream(fs::path(a.log), std::ios::binary | std::ios::trunc)
        << out << "\nhactool exit code " << code << (code < 0 ? " (a crash)" : "") << "\n";
    clean(); // (hactool's own output with the keys goes with it)
    if (code != 0 || !fs::exists(fs::path(a.game) / "exefs" / "main", ec) || TreeSize(fs::path(a.game) / "romfs") == 0) {
        std::string last; // (its last line with text)
        const size_t end = out.find_last_not_of(" \t\r\n");
        if (end != std::string::npos) {
            const size_t begin = out.rfind('\n', end);
            last = out.substr(begin == std::string::npos ? 0 : begin + 1, end - (begin == std::string::npos ? 0 : begin + 1) + 1);
            last.erase(0, last.find_first_not_of(" \t"));
        }
        if (code < 0) last = "hactool crashed (after \"" + last + "\").";
        *why = "Unpacking failed" + (last.empty() ? std::string(".") : ": " + last) +
               " Check that the keys match the game (prod.keys from the same console's firmware or newer). Log: " + a.log;
        fs::remove_all(fs::path(a.game), ec);
        return false;
    }
    std::ofstream(fs::path(a.game) / "unpacked.txt", std::ios::binary | std::ios::trunc) << Stamp(picked);
    progress(1.0, "Unpacked");
    return true;
}

} // namespace rt::build
