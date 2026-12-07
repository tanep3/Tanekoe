"""Bit accounting and round-trip checks for Stage 2 key payloads."""

from heapq import heapify, heappop, heappush

import numpy as np


class BitWriter:
    def __init__(self):
        self.bits = []

    def put(self, value, width):
        self.bits.extend((int(value) >> bit) & 1 for bit in range(width - 1, -1, -1))

    def pack(self):
        return np.packbits(np.asarray(self.bits, dtype=np.uint8)).tobytes()


class BitReader:
    def __init__(self, payload):
        self.bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
        self.position = 0

    def get(self, width):
        end = self.position + width
        if end > len(self.bits):
            raise EOFError("truncated key payload")
        value = 0
        for bit in self.bits[self.position:end]:
            value = (value << 1) | int(bit)
        self.position = end
        return value


def entropy_bits(symbols):
    bits = 0.0
    for column in symbols.T:
        _, counts = np.unique(column, return_counts=True)
        if counts.size:
            bits += np.sum(counts * np.log2(len(column) / counts))
    return bits


def zigzag(signed):
    return 2 * np.abs(signed) - (signed < 0)


def unzigzag(code):
    return -(code + 1) // 2 if code & 1 else code // 2


def rice_pack(codes, width, mode):
    writer = BitWriter()
    if mode == "delta":
        symbols = np.diff(codes, axis=0)
        for initial in codes[0]:
            writer.put(initial, width)
    else:
        symbols = codes - (1 << (width - 1))
    mapped = zigzag(symbols)
    for column in mapped.T:
        size = [np.sum(column >> shift) + (shift + 1) * len(column) for shift in range(8)]
        shift = int(np.argmin(size))
        writer.put(shift, 3)
        for value in column:
            writer.put(0, int(value) >> shift)
            writer.put(1, 1)
            writer.put(int(value) & ((1 << shift) - 1), shift)
    return writer.pack(), entropy_bits(symbols) + (codes.shape[1] * width if mode == "delta" else 0)


def rice_unpack(payload, shape, width, mode):
    reader = BitReader(payload)
    n_keys, n_columns = shape
    restored = np.empty(shape, dtype=np.int64)
    if mode == "delta":
        restored[0] = [reader.get(width) for _ in range(n_columns)]
        output = restored[1:]
    else:
        output = restored
    for column in output.T:
        shift = reader.get(3)
        for index in range(len(column)):
            quotient = 0
            while not reader.get(1):
                quotient += 1
            code = (quotient << shift) | reader.get(shift)
            column[index] = unzigzag(code)
    if mode == "delta":
        return np.cumsum(restored, axis=0)
    return restored + (1 << (width - 1))


def huffman_lengths(symbols, alphabet_size):
    histogram = np.bincount(symbols.ravel(), minlength=alphabet_size)
    active = np.flatnonzero(histogram)
    lengths = np.zeros(alphabet_size, dtype=np.int64)
    if len(active) == 1:
        lengths[active] = 1
    queue = [(int(histogram[symbol]), [int(symbol)]) for symbol in active]
    heapify(queue)
    while len(queue) > 1:
        left_count, left = heappop(queue)
        right_count, right = heappop(queue)
        combined = left + right
        lengths[combined] += 1
        heappush(queue, (left_count + right_count, combined))
    return lengths


def canonical_codes(lengths):
    bits = 0
    previous = 0
    codes = {}
    for length, symbol in sorted((int(lengths[s]), int(s)) for s in np.flatnonzero(lengths)):
        bits <<= length - previous
        codes[symbol] = (bits, length)
        bits += 1
        previous = length
    return codes


def huffman_pack(codes, width, mode):
    writer = BitWriter()
    if mode == "delta":
        symbols = zigzag(np.diff(codes, axis=0))
        alphabet_size = 2 * (1 << width) - 1
        for initial in codes[0]:
            writer.put(initial, width)
    else:
        symbols = codes
        alphabet_size = 1 << width
    lengths = huffman_lengths(symbols, alphabet_size)
    count_width = int(lengths.max()).bit_length()
    writer.put(count_width, 3)
    for length in lengths:
        writer.put(length, count_width)
    table = canonical_codes(lengths)
    for symbol in symbols.flat:
        writer.put(*table[symbol])
    return writer.pack()


def huffman_unpack(payload, shape, width, mode):
    reader = BitReader(payload)
    n_keys, n_columns = shape
    restored = np.empty(shape, dtype=np.int64)
    if mode == "delta":
        restored[0] = [reader.get(width) for _ in range(n_columns)]
        output = restored[1:]
        alphabet_size = 2 * (1 << width) - 1
    else:
        output = restored
        alphabet_size = 1 << width
    count_width = reader.get(3)
    lengths = [reader.get(count_width) for _ in range(alphabet_size)]
    table = {code: symbol for symbol, code in canonical_codes(lengths).items()}
    longest = max(lengths)
    for index in np.ndindex(output.shape):
        bits = 0
        for length in range(1, longest + 1):
            bits = (bits << 1) | reader.get(1)
            if (bits, length) in table:
                symbol = table[bits, length]
                break
        else:
            raise ValueError("invalid Huffman code")
        output[index] = unzigzag(symbol) if mode == "delta" else symbol
    return np.cumsum(restored, axis=0) if mode == "delta" else restored


def entropy_rates(codes, width):
    rates = {}
    for mode in ("absolute", "delta"):
        rice, theoretical = rice_pack(codes, width, mode)
        huffman = huffman_pack(codes, width, mode)
        if not np.array_equal(rice_unpack(rice, codes.shape, width, mode), codes):
            raise ValueError(f"Rice round trip failed ({mode})")
        if not np.array_equal(huffman_unpack(huffman, codes.shape, width, mode), codes):
            raise ValueError(f"Huffman round trip failed ({mode})")
        rates[mode] = (theoretical, len(rice) * 8, len(huffman) * 8)
    return rates


def key_position_bits(keys, max_gap):
    width = (max_gap - 1).bit_length()
    writer = BitWriter()
    for gap in np.diff(keys)[:-1]:
        writer.put(gap - 1, width)
    packed = writer.pack()
    reader = BitReader(packed)
    gaps = [reader.get(width) + 1 for _ in range(len(keys) - 2)]
    restored = np.r_[0, np.cumsum(gaps, dtype=int), keys[-1]]
    if not np.array_equal(restored, keys):
        raise ValueError("key position round trip failed")
    return len(packed) * 8
