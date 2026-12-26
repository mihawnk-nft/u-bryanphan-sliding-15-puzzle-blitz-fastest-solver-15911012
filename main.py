"""Optimal 15-puzzle solver: A* guided by additive pattern databases.

Heuristic: three different partitions of the 15 tiles into three
groups of five.  For one group, tables.txt holds (for every placement
of the group's five tiles, P(16,5) = 524,160 placements) the minimum,
over all blank positions, of the abstract distance to bring those
tiles home, where sliding a group tile costs 1 and sliding any other
tile costs 0.  That value lower-bounds how many moves of that group's
tiles any solution still needs, so the three group values of one
partition sum to a lower bound on the total moves (every move slides
exactly one tile, in exactly one group).  The heuristic is the max of
the three partitions' sums: admissible, so A* proves optimality.

tables.txt is the nine blankless tables concatenated, compressed with
lzma (delta filter + preset 9 extreme) and base64-encoded as text.  gen_tables.py rebuilds it from scratch.

Input: boards back to back, 16 integers each (0 = blank), read to EOF.
Output: one line per board, the minimum number of single-tile slides.
"""
import base64
import heapq
import lzma
import os
import sys

PARTITIONS = (
    ((1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11, 12, 13, 14, 15)),
    ((1, 2, 3, 5, 6), (4, 7, 8, 11, 12), (9, 10, 13, 14, 15)),
    ((1, 5, 9, 13, 14), (10, 6, 2, 3, 7), (11, 15, 12, 8, 4)),
)
NP = len(PARTITIONS)
TABLE_SIZE = 524160  # P(16, 5)
SUM_BASE = 15 * NP  # bit offset of partition sums in the packed int

NEIGH = (
    (1, 4), (0, 2, 5), (1, 3, 6), (2, 7),
    (0, 5, 8), (1, 4, 6, 9), (2, 5, 7, 10), (3, 6, 11),
    (4, 9, 12), (5, 8, 10, 13), (6, 9, 11, 14), (7, 10, 15),
    (8, 13), (9, 12, 14), (10, 13, 15), (11, 14),
)
SHIFT = tuple(4 * i for i in range(16))
LT = tuple((1 << i) - 1 for i in range(16))  # bits below cell i


def load_tables():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'tables.txt')
    with open(path, 'rb') as f:
        raw = lzma.decompress(base64.b64decode(f.read()))
    return [raw[i * TABLE_SIZE:(i + 1) * TABLE_SIZE]
            for i in range(3 * NP)]


TABLES = load_tables()

# Per tile, everything needed to refresh the heuristic after it slides:
# for each partition, (table, shifts of the group's tiles in the packed
# position integer, bit offset of the group value, bit offset of the
# partition sum) inside one packed integer holding 3*NP group values
# (5 bits each) followed by NP partition sums (6 bits each).  Only the
# moved tile's group changes value in each partition.
TILE_INFO = [None] * 16
for _t in range(1, 16):
    _info = []
    for _p in range(NP):
        for _g in range(3):
            if _t in PARTITIONS[_p][_g]:
                _sh = tuple(4 * x for x in PARTITIONS[_p][_g])
                _info.append((TABLES[_p * 3 + _g],) + _sh
                             + (5 * (_p * 3 + _g), SUM_BASE + 6 * _p))
    TILE_INFO[_t] = tuple(_info)


def group_value(table, shifts, pos):
    """Pattern-database value of one group given packed tile positions."""
    p0 = (pos >> shifts[0]) & 15
    p1 = (pos >> shifts[1]) & 15
    p2 = (pos >> shifts[2]) & 15
    p3 = (pos >> shifts[3]) & 15
    p4 = (pos >> shifts[4]) & 15
    m = 1 << p0
    c1 = p1 - (m & ((1 << p1) - 1)).bit_count()
    m |= 1 << p1
    c2 = p2 - (m & ((1 << p2) - 1)).bit_count()
    m |= 1 << p2
    c3 = p3 - (m & ((1 << p3) - 1)).bit_count()
    m |= 1 << p3
    c4 = p4 - (m & ((1 << p4) - 1)).bit_count()
    return table[(((p0 * 15 + c1) * 14 + c2) * 13 + c3) * 12 + c4]


def solve(board):
    """Minimum number of slides for one board (list of 16 ints)."""
    # Packed state: nibble per cell holds the tile there.
    # Packed positions: nibble per tile holds its cell.
    state = 0
    pos = 0
    for cell, tile in enumerate(board):
        state |= tile << (4 * cell)
        pos |= cell << (4 * tile)
    blank = board.index(0)

    packed = 0
    h = 0
    for p in range(NP):
        s = 0
        for g in range(3):
            v = group_value(TABLES[p * 3 + g],
                            tuple(4 * x for x in PARTITIONS[p][g]), pos)
            packed |= v << (5 * (p * 3 + g))
            s += v
        packed |= s << (SUM_BASE + 6 * p)
        if s > h:
            h = s

    # Heap entries: (key, state, pos, packed, blank | prev_blank << 4)
    # with key = f << 7 | (127 - g): smallest f first, deepest node
    # among equal f (cuts expansions several-fold).
    heap = [((h << 7) | 127, state, pos, packed, blank | (blank << 4))]
    best = {state: 0}
    best_get = best.get
    push = heapq.heappush
    pop = heapq.heappop
    neigh = NEIGH
    shift = SHIFT
    lt = LT
    tile_info = TILE_INFO

    while heap:
        key, state, pos, packed, bp = pop(heap)
        g = 127 - (key & 127)
        if best_get(state) != g:
            continue
        if key >> 7 == g:  # heuristic 0: solved, A* proves optimal
            return g
        blank = bp & 15
        prev = bp >> 4
        ng = g + 1
        for nb in neigh[blank]:
            if nb == prev:
                continue
            tile = (state >> shift[nb]) & 15
            nstate = state + (tile << shift[blank]) - (tile << shift[nb])
            if best_get(nstate, 999) <= ng:
                continue
            best[nstate] = ng
            npos = pos + (nb - blank) + ((blank - nb) << shift[tile])
            npacked = packed
            nh = 0
            for table, s0, s1, s2, s3, s4, voff, soff in tile_info[tile]:
                p0 = (npos >> s0) & 15
                p1 = (npos >> s1) & 15
                p2 = (npos >> s2) & 15
                p3 = (npos >> s3) & 15
                p4 = (npos >> s4) & 15
                m = 1 << p0
                c1 = p1 - (m & lt[p1]).bit_count()
                m |= 1 << p1
                c2 = p2 - (m & lt[p2]).bit_count()
                m |= 1 << p2
                c3 = p3 - (m & lt[p3]).bit_count()
                m |= 1 << p3
                c4 = p4 - (m & lt[p4]).bit_count()
                new = table[(((p0 * 15 + c1) * 14 + c2) * 13 + c3)
                            * 12 + c4]
                delta = new - ((packed >> voff) & 31)
                if delta:
                    npacked += delta << voff
                    npacked += delta << soff
                s = (npacked >> soff) & 63
                if s > nh:
                    nh = s
            push(heap, (((ng + nh) << 7) | (127 - ng),
                        nstate, npos, npacked, nb | (blank << 4)))
    return -1  # unreachable for solvable boards

def main():
    nums = list(map(int, sys.stdin.buffer.read().split()))
    out = [str(solve(nums[i:i + 16]))
           for i in range(0, len(nums) - 15, 16)]
    if out:
        sys.stdout.write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
