import hashlib
from pathlib import Path
import struct
import sys

SHA256 = "d707c798f91f148d278d2a5b7ec7cd921904751c12266b9911e1597efd7c5a19"
D = 160


def decode(blob, alternating):
    if hashlib.sha256(blob).hexdigest() != SHA256:
        raise ValueError("Model weight checksum mismatch")

    data = memoryview(blob)[40:]
    pos = 512
    packed = bytearray(data[:pos])
    tiles = []
    tables = []
    for _ in range(42):
        table, symbol = [], 0
        while len(table) < 4096:
            count = data[pos]
            pos += 1
            if not count:
                symbol += data[pos]
                pos += 1
                continue
            if count >= 128:
                count = (count - 128) * 256 + data[pos]
                pos += 1
            table.extend([(symbol, count, len(table))] * count)
            symbol += 1
        tables.append(table)
    states = list(struct.unpack_from("<4I", data, pos))
    pos += 16

    def get(group, lane=0):
        nonlocal pos
        state = states[lane]
        slot = state & 4095
        value, freq, base = tables[group][slot]
        state = freq * (state >> 12) + slot - base
        if state < 65536:
            state = (state << 16) | (data[pos + 1] << 8) | data[pos]
            pos += 2
        states[lane] = state
        return value

    def read(group, n):
        return [get(group) for _ in range(n)]

    def bf(n=D, plane=3):
        full = plane in (6, 18, 19, 20, 22)
        hi = read(plane, n)
        lo = read(4 if full else 25, n)
        words = [(a << 24) | (b << (17 if full else 20)) for a, b in zip(hi, lo)]
        packed.extend(struct.pack(f"<{n}H", *(v >> 16 for v in words)))

    def hidden(k, c):
        mode = read(30, c) if k == 512 else None
        if k == D and get(29):
            rows, cols, grid = read(26, k), read(27, c), read(28, 144)
        else:
            rows, cols = read(0, k), read(1, c)
            grid = [max(0, min(7, i + j - 4)) for i in range(8) for j in range(12)]
        a = b = [0] * c
        for row in rows:
            if mode is None:
                yield [
                    odd(get(7 + grid[12 * row + col], j & 3))
                    for j, col in enumerate(cols)
                ]
                continue
            values = []
            for j, (col, u, v, index) in enumerate(zip(cols, a, b, mode)):
                level = row + col + (abs(u) + abs(v)) // 4 - 5
                delta = odd(get(7 + max(0, min(7, level)), j & 3))
                pred = (-u - 4 * v, 9 * u + 2 * v, -5 * u - v, 3 * u + v)[index]
                if pred & 16:
                    delta = -delta
                values.append((delta + 2 * ((pred + 16) // 32) + 16) % 32 - 16)
            b, a = a, values
            yield values

    def odd(x):
        return -x if x & 1 else x + 1

    def output():
        for label in read(16, D):
            a = b = c = d = e = f = 0
            row = []
            for v in read((5, 17, 31)[label], 360):
                pred = 38 * a + 18 * b - 11 * c - 5 * d + 7 * e + 4 * f
                step = v ^ -(v & 1)
                value = 2 * (pred // 128) + 1 + (step if pred & 64 else -step)
                a, b, c, d, e, f = (value + 32) % 64 - 32, a, b, c, d, e
                row.append(a)
            yield row + [0] * 24

    def dense(k, c):
        head = c == 384
        w = list(output() if head else hidden(k, c))
        for j in range(0, c, 16):
            for i in range(0, k, 4):
                tiles.append(
                    [
                        -w[r][t] if alternating and r % 2 else w[r][t]
                        for t in range(j, j + 16)
                        for r in range(i, i + 4)
                    ]
                )
        tiles.extend([[0] * 64] * ((-k % 64) // 4))
        for col in zip(*w):
            correction = -128 * sum(col)
            if alternating:
                correction += 255 * sum(col[1::2])
            packed.extend(struct.pack("<i", correction))
        if head:
            bf(360, 20)
            bf(360, 21)
        elif c == 320:
            bf(c, 22)
            bf(D, 23)
            bf(D, 24)
        else:
            bf(c, 6)
            bf(c)

    depth = read(2, 192)
    dense(512, D)
    bf(D, 18)
    bf()
    for layer in range(7):
        if layer == 4:
            for _ in range(5):
                bf()
        classes = read(15, D)
        prev = [0] * D
        for row in range(31):
            d = abs(row - 15)
            zone = (d >= 1) + (d >= 2) + (d >= 3) + (d >= 6) + (d >= 15)
            for j, cls in enumerate(classes):
                u = abs(prev[j])
                key = 4 * zone + (u >= 2) + (u >= 7) + (u >= 20)
                v = (get(32 + depth[key * 8 + cls]) + 128) % 256 - 128
                prev[j] = -v if prev[j] < 0 else v
                packed.append(prev[j] & 255)
        bf(D, 19)
        bf(D, 23)
        for width in (320, 320, 160):
            dense(D, width)
    bf(D, 18)
    bf()
    dense(D, 384)
    return packed, tiles


if __name__ == "__main__":
    source, target, arch = sys.argv[1:]
    alternating = arch in ("x86_64", "amd64", "x64")
    weights, tiles = decode(Path(source).read_bytes(), alternating)
    layout = "Alternating" if alternating else "Standard"
    with Path(target).open("w", encoding="ascii") as out:
        print(f"constexpr auto embedded_layout = WeightLayout::{layout};", file=out)
        print("alignas(64) constexpr uint8_t packed[] = {", file=out)
        for i in range(0, len(weights), 32):
            print(",".join(map(str, weights[i : i + 32])) + ",", file=out)
        print("};", file=out)
        print("alignas(64) constexpr Tile matrices[] = {", file=out)
        for tile in tiles:
            print("{" + ",".join(map(str, tile)) + "},", file=out)
        print("};", file=out)
