// The player's game as a .nup package (github.com/a55uka/nup, SPEC.md v1): one unencrypted file that can hold the
// base game with its update (and DLC), so no keys and no hactool. Unpacked into the same exefs/ + romfs/ as the
// .nsp files (unpack.h): the newest update's exefs (else the base's), the base's romfs with the updates' files over
// it (oldest first). DLC packages are left out: the game reads none. Files stored with zstd are decompressed
// (third_party/zstd, the single-file decoder); every file is checked against its SHA-256 as it is written.
#pragma once

#include <atomic>
#include <functional>
#include <string>

namespace rt::build {

/// Whether `path` is a .nup file (by its first bytes, NUP\x01, or its extension).
bool IsNup(const std::string& path);

/// Unpacks `nup` into `game` (<game>/exefs, <game>/romfs, made anew); `log` gets the packages it found and used.
/// `progress` gets (fraction 0-1, step). False (`why`, for the player) on a problem or cancel.
bool UnpackNup(const std::string& nup, const std::string& game, const std::string& log,
               const std::function<void(double, const char*)>& progress, const std::atomic<bool>& cancel,
               std::string* why);

} // namespace rt::build
