"""Validate the single network export and transpose it into 16-column tiles."""

import hashlib
import struct
import sys
import zlib
from pathlib import Path

SHA256 = "cf6dae76c25f547399923d42576309eb58f832f261e2d95c9ca371f61ee70649"
D = 160

PAIRS = (
    0, 11, 1, 7, 2, 3, 4, 8, 5, 22, 6, 9, 10, 14, 12, 15, 13, 31, 16, 18,
    17, 21, 19, 29, 20, 26, 23, 37, 24, 30, 25, 32, 27, 34, 28, 38, 33, 39, 35, 36,
)
STEM_PAIRS = (
    0, 87, 1, 55, 2, 60, 3, 49, 4, 124, 5, 48, 6, 63, 7, 117,
    8, 127, 9, 121, 10, 116, 11, 119, 12, 118, 13, 114, 14, 112, 15, 103,
    16, 108, 17, 109, 18, 107, 19, 122, 20, 32, 21, 120, 22, 104, 23, 102,
    24, 67, 25, 106, 26, 95, 27, 115, 28, 94, 29, 93, 30, 100, 31, 92,
    33, 111, 34, 85, 35, 91, 36, 89, 37, 88, 38, 86, 39, 84, 40, 83,
    41, 81, 42, 79, 43, 82, 44, 78, 45, 98, 46, 113, 47, 96, 50, 77,
    51, 76, 52, 69, 53, 99, 54, 75, 56, 70, 57, 71, 58, 73, 59, 74,
    61, 80, 62, 101, 64, 125, 65, 126, 66, 110, 68, 105, 72, 123, 90, 97,
)


def check_pairs(raw, k, pairs):
    if sorted(pairs) != list(range(k // 4)):
        raise ValueError("Invalid projection permutation")
    for i in range(0, len(raw), k):
        for a, b in zip(pairs[::2], pairs[1::2]):
            for j in (i, i + 2):
                values = (
                    raw[j + 4 * a],
                    raw[j + 4 * a + 1],
                    raw[j + 4 * b],
                    raw[j + 4 * b + 1],
                )
                if (
                    sum(v for v in values if v > 0) > 128
                    or sum(v for v in values if v < 0) < -128
                ):
                    raise ValueError("Quantized projection pair exceeds int16")


def decode(blob):
    if hashlib.sha256(blob).hexdigest() != SHA256:
        raise ValueError("Unexpected network export")
    data = memoryview(zlib.decompress(blob))
    pos = 0
    packed = bytearray()
    tiles = []

    def copy(size):
        nonlocal pos
        packed.extend(data[pos : pos + size])
        pos += size

    def dense(k, c):
        nonlocal pos
        cols = 360 if c == 384 else c
        raw = data[pos : pos + k * cols].cast("b")
        pos += k * cols
        check_pairs(raw, k, PAIRS if k == D else STEM_PAIRS)
        if min(raw) < -63 or max(raw) > 63:
            raise ValueError("Quantized projection partial sum exceeds int16")
        w = [list(raw[i::k]) + [0] * (c - cols) for i in range(k)]
        for j in range(0, c, 16):
            for i in range(0, k, 4):
                tiles.append(
                    [w[r][t] for t in range(j, j + 16) for r in range(i, i + 4)]
                )
        for col in zip(*w):
            packed.extend(struct.pack("<h", sum(col)))
        copy(4 * cols)

    copy(512)
    dense(512, D)
    copy(4 * D)
    for layer in range(7):
        if layer == 4:
            copy(5 * 2 * D)
        copy((31 + 4) * D)
        for width in (320, 320, 160):
            dense(D, width)
    copy(4 * D)
    dense(D, 384)
    tiles.extend([[0] * 64] * ((-D % 64) // 4))
    if pos != len(data):
        raise ValueError("Unexpected network length")
    return packed, tiles


if __name__ == "__main__":
    weights, tiles = decode(Path(sys.argv[1]).read_bytes())
    with Path(sys.argv[2]).open("w", encoding="ascii") as out:
        print("alignas(64) constexpr uint8_t packed[] = {", file=out)
        for i in range(0, len(weights), 32):
            print(",".join(map(str, weights[i : i + 32])) + ",", file=out)
        print("};", file=out)
        print("alignas(64) constexpr Tile matrices[] = {", file=out)
        for tile in tiles:
            print("{" + ",".join(map(str, tile)) + "},", file=out)
        print("};", file=out)
    with Path(sys.argv[3]).open("w", encoding="ascii") as out:
        for name, pairs in (("channel_pairs", PAIRS), ("stem_pairs", STEM_PAIRS)):
            print(f"constexpr int {name}[] = {{", file=out)
            print(",".join(map(str, pairs)), file=out)
            print("};", file=out)
