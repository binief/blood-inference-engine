"""Minimal GGUF reader (v2/v3) + dequantizer for supported types.

Used by reference.py to load the tiny test GGUFs independently of the
C parser (different code path = a real cross-check).
"""
import struct

import numpy as np

GGML_Q4_0, GGML_Q8_0 = 2, 8
GGML_F16, GGML_F32 = 1, 0
_TYPE_SIZE = {GGML_F32: (1, 4), GGML_F16: (1, 2), 2: (32, 18), 3: (32, 20),
              6: (32, 22), 7: (32, 24), 8: (32, 34)}


class GGUF:
    def __init__(self, path):
        self.raw = open(path, "rb").read()
        buf = self.raw
        pos = 0

        def take(fmt):
            nonlocal pos
            s = struct.calcsize(fmt)
            v = struct.unpack_from(fmt, buf, pos)
            pos += s
            return v

        def rstr():
            nonlocal pos
            if self.v3:
                (n,) = take("<Q")
            else:
                (n,) = take("<I")
            s = buf[pos:pos + n].decode("utf-8", "replace")
            pos += n
            return s

        FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
               6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}

        def rval(t):
            if t == 8:
                return rstr()
            if t == 9:
                (et,) = take("<I")
                (n,) = take("<Q" if self.v3 else "<I")
                if et == 8:
                    return [rstr() for _ in range(n)]
                return [take(FMT[et])[0] for _ in range(n)]
            return take(FMT[t])[0]

        assert buf[:4] == b"GGUF", "bad magic"
        pos = 4
        (self.version,) = take("<I")
        self.v3 = self.version == 3
        (nt,) = take("<Q" if self.v3 else "<I")
        (nkv,) = take("<Q" if self.v3 else "<I")
        self.kv = {}
        for _ in range(nkv):
            k = rstr()
            (t,) = take("<I")
            self.kv[k] = rval(t)
        self.tensors = {}
        for _ in range(nt):
            name = rstr()
            (nd,) = take("<I")
            dims = [take("<Q")[0] for _ in range(nd)]
            (tp,) = take("<I")
            (off,) = take("<Q")
            self.tensors[name] = (dims, tp, off)
        alignment = self.kv.get("general.alignment", 32)
        data_start = (pos + alignment - 1) // alignment * alignment
        self.data_start = data_start

    def tensor_bytes(self, name):
        dims, tp, off = self.tensors[name]
        bs, ts = _TYPE_SIZE[tp]
        n = 1
        for d in dims:
            n *= d
        nbytes = (n // bs) * ts
        start = self.data_start + off
        return self.raw[start:start + nbytes], dims, tp

    def dequant(self, name):
        """Return float32 array shaped (dims[1], dims[0]) or (dims[0],)."""
        raw, dims, tp = self.tensor_bytes(name)
        if len(dims) == 1:
            if tp == GGML_F32:
                return np.frombuffer(raw, dtype="<f4").astype(np.float32)
            if tp == GGML_F16:
                return np.frombuffer(raw, dtype="<f2").astype(np.float32)
            raise ValueError(f"quantized 1D tensor {name}")
        rows, cols = dims[1], dims[0]
        if tp == GGML_F32:
            return np.frombuffer(raw, dtype="<f4").reshape(rows, cols).astype(np.float32)
        if tp == GGML_F16:
            return np.frombuffer(raw, dtype="<f2").reshape(rows, cols).astype(np.float32)
        nb = cols // 32
        if tp == GGML_Q8_0:
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nb, 34)
            scales = arr[:, :, 0:2].copy().view("<f2").reshape(rows, nb, 1).astype(np.float32)
            qs = arr[:, :, 2:34].copy().view(np.int8).astype(np.float32)
            return (qs * scales).reshape(rows, cols)
        if tp == GGML_Q4_0:
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nb, 18)
            scales = arr[:, :, 0:2].copy().view("<f2").reshape(rows, nb, 1).astype(np.float32)
            q = arr[:, :, 2:18]
            out = np.empty((rows, nb, 32), dtype=np.float32)
            out[:, :, :16] = (q & 0x0F).astype(np.float32) - 8.0
            out[:, :, 16:] = (q >> 4).astype(np.float32) - 8.0
            return (out * scales).reshape(rows, cols)
        raise ValueError(f"unsupported type {tp} for {name}")
