"""Rebuild tables.txt: additive pattern databases for the 15-puzzle.

Three partitions of the 15 tiles into three groups of five:

    A: (1,2,3,4,5)   (6,7,8,9,10)   (11,12,13,14,15)
    B: (1,2,3,5,6)   (4,7,8,11,12)  (9,10,13,14,15)
    C: (1,5,9,13,14) (10,6,2,3,7)   (11,15,12,8,4)

For one group the abstract state is the positions of its five tiles
plus the blank (P(16,6) = 5,765,760 states).  Sliding a group tile
costs 1, sliding any other tile costs 0, so the abstract distance to
"group tiles home, blank on cell 15" lower-bounds the number of moves
of that group's tiles in any real solution.  The stored table drops
the blank: for each placement of the five tiles (P(16,5) = 524,160
placements, indexed by partial-permutation rank) it keeps the minimum
abstract distance over all blank positions, still a lower bound.
Summed over a partition's three disjoint groups it lower-bounds the
total number of moves; main.py takes the max over the three
partitions as its A* heuristic.

The nine blankless tables are concatenated in partition order,
compressed with lzma (delta filter, preset 9 extreme) and
base64-encoded into tables.txt.  This script is not run by the entry;
it only documents how tables.txt was produced.  It takes a few
minutes (0-1 BFS per group).
"""
import base64
import lzma
import sys
import time
from collections import deque

PARTITIONS = (
    ((1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11, 12, 13, 14, 15)),
    ((1, 2, 3, 5, 6), (4, 7, 8, 11, 12), (9, 10, 13, 14, 15)),
    ((1, 5, 9, 13, 14), (10, 6, 2, 3, 7), (11, 15, 12, 8, 4)),
)
SIZE = 16 * 15 * 14 * 13 * 12 * 11  # P(16, 6) = 5,765,760
LT = tuple((1 << i) - 1 for i in range(16))

NEIGH = []
for _c in range(16):
    _r, _col = divmod(_c, 4)
    _ns = []
    if _r > 0:
        _ns.append(_c - 4)
    if _r < 3:
        _ns.append(_c + 4)
    if _col > 0:
        _ns.append(_c - 1)
    if _col < 3:
        _ns.append(_c + 1)
    NEIGH.append(tuple(_ns))


def rank6(p0, p1, p2, p3, p4, b):
    """Rank of 6 distinct cells among 16 (partial-permutation rank)."""
    m = 1 << p0
    c1 = p1 - (m & LT[p1]).bit_count()
    m |= 1 << p1
    c2 = p2 - (m & LT[p2]).bit_count()
    m |= 1 << p2
    c3 = p3 - (m & LT[p3]).bit_count()
    m |= 1 << p3
    c4 = p4 - (m & LT[p4]).bit_count()
    m |= 1 << p4
    c5 = b - (m & LT[b]).bit_count()
    return ((((p0 * 15 + c1) * 14 + c2) * 13 + c3) * 12 + c4) * 11 + c5


def build_blankless(group):
    """Blankless pattern database for one group of five tiles."""
    goal = [t - 1 for t in group]  # goal cell of tile t is t - 1
    dist = bytearray(b"\xff" * SIZE)
    dq = deque()
    # Single goal abstract state: group tiles home, blank on cell 15,
    # as at the end of every real solution.
    dist[rank6(goal[0], goal[1], goal[2], goal[3], goal[4], 15)] = 0
    dq.append(goal[0] | goal[1] << 4 | goal[2] << 8 | goal[3] << 12
              | goal[4] << 16 | 15 << 20)
    neigh = NEIGH
    rk = rank6
    while dq:
        s = dq.popleft()
        p0 = s & 15
        p1 = (s >> 4) & 15
        p2 = (s >> 8) & 15
        p3 = (s >> 12) & 15
        p4 = (s >> 16) & 15
        b = s >> 20
        d = dist[rk(p0, p1, p2, p3, p4, b)]
        base = s & ~(15 << 20)
        for nb in neigh[b]:
            if nb == p0:
                nr = rk(b, p1, p2, p3, p4, nb)
                if d + 1 < dist[nr]:
                    dist[nr] = d + 1
                    dq.append((base & ~15) | b | (nb << 20))
            elif nb == p1:
                nr = rk(p0, b, p2, p3, p4, nb)
                if d + 1 < dist[nr]:
                    dist[nr] = d + 1
                    dq.append((base & ~(15 << 4)) | (b << 4) | (nb << 20))
            elif nb == p2:
                nr = rk(p0, p1, b, p3, p4, nb)
                if d + 1 < dist[nr]:
                    dist[nr] = d + 1
                    dq.append((base & ~(15 << 8)) | (b << 8) | (nb << 20))
            elif nb == p3:
                nr = rk(p0, p1, p2, b, p4, nb)
                if d + 1 < dist[nr]:
                    dist[nr] = d + 1
                    dq.append((base & ~(15 << 12)) | (b << 12) | (nb << 20))
            elif nb == p4:
                nr = rk(p0, p1, p2, p3, b, nb)
                if d + 1 < dist[nr]:
                    dist[nr] = d + 1
                    dq.append((base & ~(15 << 16)) | (b << 16) | (nb << 20))
            else:
                nr = rk(p0, p1, p2, p3, p4, nb)
                if d < dist[nr]:
                    dist[nr] = d
                    dq.appendleft(base | (nb << 20))
    assert 255 not in dist, "unreached abstract state"
    # rank6 = rank5 * 11 + blank_rank, so blankless entries are the
    # minima of consecutive blocks of 11.
    return bytes(min(dist[j:j + 11]) for j in range(0, SIZE, 11))


def main():
    tables = []
    for part in PARTITIONS:
        for group in part:
            t0 = time.time()
            table = build_blankless(group)
            print(group, "max", max(table),
                  "%.0fs" % (time.time() - t0), file=sys.stderr)
            tables.append(table)
    raw = b"".join(tables)
    filters = [{"id": lzma.FILTER_DELTA, "dist": 1},
               {"id": lzma.FILTER_LZMA2,
                "preset": 9 | lzma.PRESET_EXTREME}]
    comp = lzma.compress(raw, format=lzma.FORMAT_XZ, filters=filters)
    with open("tables.txt", "wb") as f:
        f.write(base64.b64encode(comp) + b"\n")
    print("tables.txt written", file=sys.stderr)


if __name__ == "__main__":
    main()
