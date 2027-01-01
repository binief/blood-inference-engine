"""Minimal GGUF reader (v2/v3) + dequantizer for supported types.

Used by reference.py to load the tiny test GGUFs independently of the
C parser (different code path = a real cross-check).
"""
import struct

import numpy as np

GGML_Q4_0, GGML_Q4_1, GGML_Q5_0, GGML_Q5_1, GGML_Q8_0 = 2, 3, 6, 7, 8
GGML_F16, GGML_F32 = 1, 0
GGML_Q2_K, GGML_Q3_K, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K = 10, 11, 12, 13, 14
_TYPE_SIZE = {GGML_F32: (1, 4), GGML_F16: (1, 2), 2: (32, 18), 3: (32, 20),
              6: (32, 22), 7: (32, 24), 8: (32, 34),
              GGML_Q2_K: (256, 84), GGML_Q3_K: (256, 110),
              GGML_Q4_K: (256, 144), GGML_Q5_K: (256, 176),
              GGML_Q6_K: (256, 210)}


def _f16(arr2):
    """(..., 2) uint8 fp16 bytes -> float32 (...,)."""
    shape = arr2.shape[:-1]
    return arr2.copy().view("<f2").reshape(shape).astype(np.float32)


def _scale_min_k4(scales):
    """Unpack the 12 scale bytes of a Q4_K/Q5_K block.

    scales: (..., 12) uint8 -> (sc, mn) each (..., 8) uint8.
    """
    sc = np.empty(scales.shape[:-1] + (8,), dtype=np.uint8)
    mn = np.empty_like(sc)
    for j in range(4):
        sc[..., j] = scales[..., j] & 63
        mn[..., j] = scales[..., j + 4] & 63
    for j in range(4, 8):
        sc[..., j] = (scales[..., j + 4] & 0x0F) | ((scales[..., j - 4] >> 6) << 4)
        mn[..., j] = (scales[..., j + 4] >> 4) | ((scales[..., j] >> 6) << 4)
    return sc, mn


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
        """Return float32 array shaped (dims[1], dims[0]), (dims[0],),
        or (dims[2], dims[1], dims[0]) for 3D expert-stack tensors."""
        raw, dims, tp = self.tensor_bytes(name)
        if len(dims) == 1:
            if tp == GGML_F32:
                return np.frombuffer(raw, dtype="<f4").astype(np.float32)
            if tp == GGML_F16:
                return np.frombuffer(raw, dtype="<f2").astype(np.float32)
            raise ValueError(f"quantized 1D tensor {name}")
        rows = dims[1] * (dims[2] if len(dims) == 3 else 1)
        out = self._dequant_flat(raw, rows, dims[0], tp, name)
        if len(dims) == 3:
            return out.reshape(dims[2], dims[1], dims[0])
        return out

    def _dequant_flat(self, raw, rows, cols, tp, name):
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
        if tp == GGML_Q4_1:
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nb, 20)
            d = _f16(arr[:, :, 0:2])[:, :, None]
            m = _f16(arr[:, :, 2:4])[:, :, None]
            q = arr[:, :, 4:20]
            out = np.empty((rows, nb, 32), dtype=np.float32)
            out[:, :, :16] = (q & 0x0F).astype(np.float32)
            out[:, :, 16:] = (q >> 4).astype(np.float32)
            return (out * d + m).reshape(rows, cols)
        if tp in (GGML_Q5_0, GGML_Q5_1):
            bsz = 22 if tp == GGML_Q5_0 else 24
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nb, bsz)
            d = _f16(arr[:, :, 0:2])[:, :, None]
            off = 2 if tp == GGML_Q5_0 else 4
            qh = arr[:, :, off:off + 4].copy().view("<u4").reshape(rows, nb)
            q = arr[:, :, off + 4:off + 20]
            shifts = np.arange(16, dtype=np.uint32)
            lo = (q & 0x0F).astype(np.uint32) | (((qh[:, :, None] >> shifts) & 1) << 4)
            hi = (q >> 4).astype(np.uint32) | (((qh[:, :, None] >> (shifts + 16)) & 1) << 4)
            out = np.concatenate([lo, hi], axis=2).astype(np.float32)
            if tp == GGML_Q5_0:
                return ((out - 16.0) * d).reshape(rows, cols)
            m = _f16(arr[:, :, 2:4])[:, :, None]
            return (out * d + m).reshape(rows, cols)
        if tp in (GGML_Q4_K, GGML_Q5_K):
            bsz = 144 if tp == GGML_Q4_K else 176
            nsb = cols // 256
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nsb, bsz)
            d = _f16(arr[:, :, 0:2])[:, :, None]
            dm = _f16(arr[:, :, 2:4])[:, :, None]
            sc, mn = _scale_min_k4(arr[:, :, 4:16])
            A = (d * sc.astype(np.float32))[:, :, :, None]
            B = (dm * mn.astype(np.float32))[:, :, :, None]
            qs = arr[:, :, (16 if tp == GGML_Q4_K else 48):].copy()
            qs = qs.reshape(rows, nsb, 4, 32)
            vals = np.empty((rows, nsb, 8, 32), dtype=np.float32)
            for g in range(4):
                vals[:, :, 2 * g] = qs[:, :, g] & 0x0F
                vals[:, :, 2 * g + 1] = qs[:, :, g] >> 4
                if tp == GGML_Q5_K:
                    qh = arr[:, :, 16:48]
                    vals[:, :, 2 * g] += ((qh >> (2 * g)) & 1) * 16
                    vals[:, :, 2 * g + 1] += ((qh >> (2 * g + 1)) & 1) * 16
            return (A * vals - B).reshape(rows, cols)
        if tp == GGML_Q6_K:
            nsb = cols // 256
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nsb, 210)
            d = _f16(arr[:, :, 208:210])[:, :, None]
            ql = arr[:, :, 0:128]
            qh = arr[:, :, 128:192]
            sc = arr[:, :, 192:208].copy().view(np.int8).astype(np.float32)
            out = np.empty((rows, nsb, 2, 4, 32), dtype=np.float32)
            for h in range(2):
                qlh = ql[:, :, h * 64:(h + 1) * 64]
                qhh = qh[:, :, h * 32:(h + 1) * 32]
                packed = [
                    (qlh[:, :, :32] & 0x0F) | (((qhh >> 0) & 3) << 4),
                    (qlh[:, :, 32:] & 0x0F) | (((qhh >> 2) & 3) << 4),
                    (qlh[:, :, :32] >> 4) | (((qhh >> 4) & 3) << 4),
                    (qlh[:, :, 32:] >> 4) | (((qhh >> 6) & 3) << 4),
                ]
                for gg in range(4):
                    sch = sc[:, :, h * 8 + gg * 2:h * 8 + gg * 2 + 2]
                    scale32 = np.repeat(sch, 16, axis=2)
                    out[:, :, h, gg] = (d * scale32 *
                                        (packed[gg].astype(np.float32) - 32.0))
            return out.reshape(rows, cols)
        if tp == GGML_Q3_K:
            nsb = cols // 256
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nsb, 110)
            d = _f16(arr[:, :, 108:110])
            hm = arr[:, :, 0:32]
            qs = arr[:, :, 32:96]
            b = arr[:, :, 96:108]
            sb = np.empty((rows, nsb, 16), dtype=np.uint8)
            for i in range(4):
                sb[:, :, i] = (b[:, :, i] & 0x0F) | (((b[:, :, 8 + i] >> 0) & 3) << 4)
                sb[:, :, 4 + i] = (b[:, :, 4 + i] & 0x0F) | (((b[:, :, 8 + i] >> 2) & 3) << 4)
                sb[:, :, 8 + i] = ((b[:, :, i] >> 4) & 0x0F) | (((b[:, :, 8 + i] >> 4) & 3) << 4)
                sb[:, :, 12 + i] = ((b[:, :, 4 + i] >> 4) & 0x0F) | (((b[:, :, 8 + i] >> 6) & 3) << 4)
            A = np.repeat(d[:, :, None] * (sb.astype(np.float32) - 32.0), 16, axis=2)
            vals = np.empty((rows, nsb, 256), dtype=np.float32)
            for n in range(2):
                q = qs[:, :, n * 32:(n + 1) * 32]
                h = hm  # 32 hmask bytes reused for both halves (ggml)
                for j in range(4):
                    for seg in range(2):
                        idx = slice(seg * 16, seg * 16 + 16)
                        lo = (q[:, :, idx] >> (2 * j)) & 3
                        bit = (h[:, :, idx] >> (4 * n + j)) & 1
                        vals[:, :, n * 128 + j * 32 + seg * 16:
                             n * 128 + j * 32 + seg * 16 + 16] = \
                            lo.astype(np.float32) - np.where(bit == 1, 0.0, 4.0)
            return (A * vals).reshape(rows, cols)
        if tp == GGML_Q2_K:
            nsb = cols // 256
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nsb, 84)
            d = _f16(arr[:, :, 80:82])
            dm = _f16(arr[:, :, 82:84])
            scales = arr[:, :, 0:16]
            qs = arr[:, :, 16:80]
            A = np.repeat(d[:, :, None] * (scales & 0x0F).astype(np.float32), 16, axis=2)
            B = np.repeat(dm[:, :, None] * (scales >> 4).astype(np.float32), 16, axis=2)
            vals = np.empty((rows, nsb, 256), dtype=np.float32)
            for n in range(2):
                q = qs[:, :, n * 32:(n + 1) * 32]
                for j in range(4):
                    for seg in range(2):
                        idx = slice(seg * 16, seg * 16 + 16)
                        vals[:, :, n * 128 + j * 32 + seg * 16:
                             n * 128 + j * 32 + seg * 16 + 16] = \
                            ((q[:, :, idx] >> (2 * j)) & 3).astype(np.float32)
            return (A * vals - B).reshape(rows, cols)
        raise ValueError(f"unsupported type {tp} for {name}")
