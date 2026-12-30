"""Leitor de fragments RAGE de 64 bits (.zft).

Segmento de sistema (ponteiros 0x50000000) seguido do segmento grafico (0x60000000).
Dependencia: numpy.
"""
from __future__ import annotations
import struct
from dataclasses import dataclass, field
import numpy as np


__version__ = "1.2"


class ZftError(Exception):
    pass


@dataclass
class Bone:
    index: int
    name: str
    parent: int
    q: tuple            # quaternion x, y, z, w
    t: np.ndarray
    s: np.ndarray
    children: list = field(default_factory=list)
    local: np.ndarray = None
    world: np.ndarray = None


@dataclass
class TextureSlot:
    param_hash: int
    slot: int
    texture_hash: int


@dataclass
class Material:
    index: int
    shader_hash: int = 0
    preset: int = 0
    bucket: int = 0
    bucket_mask: int = 0
    texture_count: int = 0
    param_count: int = 0
    value_params: int = 0
    textures: list = field(default_factory=list)


@dataclass
class Geometry:
    index: int
    model: int
    index_in_model: int
    vertices: int
    triangles: int
    material: int
    constant_binding: bool
    bounds_min: tuple
    bounds_max: tuple


@dataclass
class GeoData:
    """Geometria original (espaco do modelo) com o osso de cada vertice."""
    geometry: int
    material: int
    pos: np.ndarray      # (N,3) float32
    idx: np.ndarray      # (T,3) int32
    vbone: np.ndarray    # (N,) int32
    uv: np.ndarray = None  # (N,2) float32 ou None


@dataclass
class SubMesh:
    """Parte de uma geometria presa a um unico osso (vertices no espaco local do osso)."""
    id: int
    geometry: int
    model: int
    bone: int
    material: int
    is_glass: bool
    pos: np.ndarray      # (N,3) float32, espaco local do osso
    idx: np.ndarray      # (T,3) int32
    uv: np.ndarray = None  # (N,2) float32 ou None


def quat_matrix(q):
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    x, y, z, w = x / n ** .5, y / n ** .5, z / n ** .5, w / n ** .5
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def axis_rotation(axis: int, degrees: float):
    a = np.radians(degrees); c, s = np.cos(a), np.sin(a)
    R = np.eye(4)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    R[i, i] = c; R[i, j] = -s; R[j, i] = s; R[j, j] = c
    return R


def joaat(text: str) -> int:
    h = 0
    for ch in text.lower().encode('latin1', 'ignore'):
        h = (h + ch) & 0xFFFFFFFF
        h = (h + (h << 10)) & 0xFFFFFFFF
        h ^= h >> 6
    h = (h + (h << 3)) & 0xFFFFFFFF
    h ^= h >> 11
    h = (h + (h << 15)) & 0xFFFFFFFF
    return h


class ZftModel:
    def __init__(self, path):
        self.path = path
        self.name = ""
        self.system_size = 0
        self.graphics_size = 0
        self.bones: list[Bone] = []
        self.materials: list[Material] = []
        self.geometries: list[Geometry] = []
        self.submeshes: list[SubMesh] = []
        self.geo_data: list[GeoData] = []
        self.warnings: list[str] = []
        self.diagnostics: list[dict] = []
        self.bounds_min = np.zeros(3)
        self.bounds_max = np.zeros(3)
        with open(path, 'rb') as f:
            self.d = f.read()
        try:
            self._parse()
        except (struct.error, IndexError, ValueError) as e:
            raise ZftError(f"Arquivo invalido ou nao suportado: {e}")
        finally:
            self.d = b''

    # ---------- leitura basica ----------
    def u16(self, p): return struct.unpack_from('<H', self.d, p)[0]
    def u32(self, p): return struct.unpack_from('<I', self.d, p)[0]
    def u64(self, p): return struct.unpack_from('<Q', self.d, p)[0]
    def f3(self, p): return np.array(struct.unpack_from('<3f', self.d, p), dtype=np.float64)

    def S(self, at, size=1):
        p = self.u64(at)
        if not (0x50000000 <= p <= 0x50000000 + len(self.d)):
            raise ZftError(f"Ponteiro de sistema invalido em 0x{at:x}")
        o = p - 0x50000000
        if o + size > len(self.d):
            raise ZftError(f"Ponteiro fora do arquivo em 0x{at:x}")
        return o

    def G(self, at):
        p = self.u64(at)
        if not (0x60000000 <= p < 0x70000000):
            raise ZftError(f"Ponteiro grafico invalido em 0x{at:x}")
        return p - 0x60000000

    def cstr(self, at):
        e = self.d.index(b'\0', at, at + 256)
        return self.d[at:e].decode('utf-8', 'replace')

    # ---------- parse ----------
    def _parse(self):
        d = self.d
        if len(d) < 0x200 or self.u64(0) != 0:
            raise ZftError("O arquivo nao parece um fragment RAGE (.zft).")
        prim = self.S(24, 176)
        self.name = self.cstr(self.S(168))
        if self.name.endswith('.#ft'):
            self.name = self.name[:-4]
        self._bones(prim)
        self._materials(prim)
        raws = self._collect(prim)
        if not raws:
            raise ZftError("Nenhuma geometria no LOD 0.")
        max_end = max(max(g['vg'] + g['blen'], g['ig'] + g['ilen']) for g in raws)
        self.system_size = self._find_system_size(raws[0], max_end)
        self.graphics_size = len(d) - self.system_size
        lo = np.full(3, np.inf); hi = np.full(3, -np.inf)
        for gi, g in enumerate(raws):
            try:
                mn, mx = self._decode(g, gi)
                lo = np.minimum(lo, mn); hi = np.maximum(hi, mx)
            except (ZftError, ValueError, IndexError, struct.error) as e:
                self.warnings.append(f"Geometria {gi}: {e}")
        if not self.submeshes:
            raise ZftError("Nenhuma geometria pode ser decodificada.")
        self.bounds_min, self.bounds_max = lo, hi

    def _bones(self, prim):
        sk = self.S(prim + 24, 0x70)
        n = self.u16(sk + 0x6c)
        if not 1 <= n <= 4096:
            raise ZftError("Quantidade de ossos invalida.")
        at = self.S(sk + 0x28, n * 0x50)
        for i in range(n):
            s = at + i * 0x50
            q = struct.unpack_from('<4f', self.d, s)
            b = Bone(i, self.cstr(self.S(s + 0x30)), -1 if i == 0 else self.u16(s + 0x46), q,
                     self.f3(s + 0x10), self.f3(s + 0x20))
            if b.parent >= n or b.parent == i:
                b.parent = -1
            L = np.eye(4)
            L[:3, :3] = quat_matrix(q) * b.s[None, :]
            L[:3, 3] = b.t
            b.local = L
            self.bones.append(b)
        for b in self.bones:
            if b.parent >= 0:
                self.bones[b.parent].children.append(b.index)
        self.recompute_world()

    def recompute_world(self, poses=None):
        """poses: {osso: (eixo, graus)} - rotacao aplicada no pivo (espaco local do osso)."""
        poses = poses or {}
        done = [False] * len(self.bones)

        def go(i, depth=0):
            if done[i]:
                return
            b = self.bones[i]
            L = b.local
            if i in poses and abs(poses[i][1]) > 1e-9:
                L = L @ axis_rotation(*poses[i])
            if b.parent >= 0 and depth < 1024:
                go(b.parent, depth + 1)
                b.world = self.bones[b.parent].world @ L
            else:
                b.world = L
            done[i] = True
        for i in range(len(self.bones)):
            go(i)

    def _materials(self, prim):
        if self.u64(prim + 16) == 0:
            return
        grp = self.S(prim + 16, 64)
        cnt = self.u16(grp + 24)
        if not cnt:
            return
        ptrs = self.S(grp + 16, cnt * 8)
        for i in range(cnt):
            m = Material(i)
            self.materials.append(m)
            try:
                sh = self.S(ptrs + i * 8, 64)
                m.shader_hash, m.preset = self.u32(sh), self.u32(sh + 4)
                m.bucket, m.bucket_mask = self.d[sh + 57], self.u32(sh + 60)
                info = self.S(sh + 32, 8)
                m.texture_count, m.param_count = self.d[info + 1], self.d[info + 4]
                arr = self.S(sh + 16, m.texture_count * 8) if m.texture_count else 0
                for p in range(m.param_count):
                    at = info + 8 + p * 8
                    ph, data = self.u32(at), self.u32(at + 4)
                    if data & 3:
                        m.value_params += 1
                        continue
                    slot = (data >> 2) & 255
                    if slot >= m.texture_count or self.u64(arr + slot * 8) == 0:
                        continue
                    tex = self.S(arr + slot * 8, 80)
                    if self.u64(tex + 48) == 0:
                        continue
                    asset = self.S(tex + 48, 16)
                    if asset >= 16:
                        m.textures.append(TextureSlot(ph, slot, self.u32(asset - 8)))
                m.textures.sort(key=lambda t: t.slot)
            except (ZftError, ValueError, struct.error) as e:
                self.warnings.append(f"Material {i}: {e}")

    def _collect(self, prim):
        out = []
        if self.u64(prim + 80) == 0:
            return out
        lod = self.S(prim + 80, 16)
        models = self.u16(lod + 8)
        mlist = self.S(lod, models * 8)
        for mi in range(models):
            model = self.S(mlist + mi * 8, 56)
            cnt = self.u16(model + 16)
            geos = self.S(model + 8, cnt * 8)
            extra = 1 if cnt > 1 else 0
            bounds = self.S(model + 24, (cnt + extra) * 32)
            mp = self.S(model + 32, cnt * 2) if self.u64(model + 32) else -1
            for gi in range(cnt):
                geo = self.S(geos + gi * 8, 160)
                vb = self.S(geo + 8, 80)
                fvf = self.S(vb + 64, 320)
                desc = self.S(geo + 64, 16)
                ib = self.S(desc, 64)
                b = bounds + (gi + extra) * 32
                mat = self.u16(mp + gi * 2) if mp >= 0 else 0
                out.append(dict(
                    model=mi, gi=gi, mat=min(mat, max(len(self.materials) - 1, 0)),
                    vc=self.u32(fvf + 0x138) >> 10, psize=self.d[fvf + 0xD0], fmt=self.d[fvf + 0x104],
                    poff=self.u32(fvf), fvf=fvf, vg=self.G(vb + 24), blen=self.u32(vb + 8) * self.u16(vb + 12),
                    ig=self.G(ib + 24), ilen=self.u32(ib + 8) * self.u16(ib + 12),
                    bmin=self.f3(b), bmax=self.f3(b + 16)))
        return out

    # ---------- segmento grafico ----------
    def _positions(self, base, g):
        v = base + g['vg']
        vc, ps, po = g['vc'], g['psize'], g['poff']
        if not 0 < vc <= 1_000_000 or po < 0 or po + vc * ps > g['blen']:
            raise ZftError("buffer de vertices invalido")
        if ps == 12 and g['fmt'] == 6:
            return np.frombuffer(self.d, '<f4', vc * 3, v + po).reshape(-1, 3).astype(np.float64)
        if ps == 8 and g['fmt'] == 16:
            if po < 128:
                raise ZftError("cabecalho quantizado ausente")
            bias, scale = self.f3(v + 96), self.f3(v + 112)
            axis = self.u32(v + 108)
            if axis > 2:
                raise ZftError("eixo de quantizacao invalido")
            q = np.frombuffer(self.d, '<u8', vc, v + po)
            X = bias[0] + scale[0] * ((q >> np.uint64(8)) & np.uint64(0xFFFFFF)).astype(np.float64)
            Y = bias[1] + scale[1] * ((((q >> np.uint64(32)) & np.uint64(0xFFFF)) << np.uint64(8)) |
                                      (q & np.uint64(0xFF))).astype(np.float64)
            Z = bias[2] + scale[2] * (q >> np.uint64(48)).astype(np.float64)
            P = np.stack([X, Y, Z], 1)
            return P[:, [2, 1, 0]] if axis == 0 else P[:, [1, 2, 0]] if axis == 1 else P
        raise ZftError("codificacao de posicao nao suportada")

    def _uv(self, base, g, n):
        """UV do canal 0: float2 (8 bytes) ou snorm16x2 (4 bytes, escala em vertex[124])."""
        fvf, sem = g['fvf'], 28
        size, fmt, off = self.d[fvf + 0xD0 + sem], self.d[fvf + 0x104 + sem], self.u32(fvf + sem * 4)
        v = base + g['vg']
        if size not in (4, 8) or off + n * size > g['blen']:
            return None
        if size == 8 and fmt == 16:
            uv = np.frombuffer(self.d, '<f4', n * 2, v + off).reshape(-1, 2).astype(np.float32)
        elif size == 4 and fmt == 38 and g['blen'] >= 128:
            sc = struct.unpack_from('<f', self.d, v + 124)[0]
            if not (0 < sc < 1e6):
                return None
            a = np.frombuffer(self.d, '<i2', n * 2, v + off).reshape(-1, 2).astype(np.float32)
            uv = np.maximum(a / 32767.0, -1.0) * sc
        else:
            return None
        return uv if np.isfinite(uv).all() and np.abs(uv).max() < 1e6 else None

    def _vertex_bones(self, g, base, n, cf, constant, nb, geo_index, cluster_bones):
        """Osso de cada vertice. Retorna (ossos, descricao do modo usado).
        - geometria presa a um osso (bit 0x20000000 do cabecalho de indices);
        - 1 indice por vertice (u8 / u16);
        - 4 indices por vertice (u8 / u16 / u32) + 4 pesos (slot 16, 4x u8): usa o osso de maior peso;
        - plano B: palette por cluster (osso do cluster inteiro) quando o formato do vertice nao e conhecido."""
        d, fvf = self.d, g['fvf']
        if constant:
            return np.full(n, min(((cf >> 16) & 0x1FFF) // 2, nb - 1), np.int64), "osso unico"
        v = base + g['vg']
        size, fmt, off = d[fvf + 0xD0 + 20], d[fvf + 0x104 + 20], self.u32(fvf + 80)
        if size in (1, 2) and off + n * size <= g['blen']:
            a = np.frombuffer(d, '<u2' if size == 2 else 'u1', n, v + off).astype(np.int64)
            return np.minimum(a, nb - 1), f"1 indice/vertice (u{size * 8})"
        if size in (4, 8, 16) and off + n * size <= g['blen']:
            dt = {4: 'u1', 8: '<u2', 16: '<u4'}[size]
            idx4 = np.frombuffer(d, dt, n * 4, v + off).reshape(n, 4).astype(np.int64)
            wsize, woff = d[fvf + 0xD0 + 16], self.u32(fvf + 64)
            if wsize == 4 and woff + n * 4 <= g['blen']:
                w = np.frombuffer(d, 'u1', n * 4, v + woff).reshape(n, 4)
                dom = np.argmax(w, axis=1)
                mode = f"4 indices u{size * 2} + pesos"
            else:
                dom = np.zeros(n, np.int64)
                mode = f"4 indices u{size * 2} sem pesos"
            return np.minimum(idx4[np.arange(n), dom], nb - 1), mode
        # formato desconhecido: usa o palette por cluster
        known = cluster_bones >= 0
        if known.any():
            out = np.where(known, cluster_bones, 0)
            self.warnings.append(f"Geometria {geo_index}: formato de osso por vertice desconhecido "
                                 f"(slot 20: tamanho {size}, formato {fmt}); usando o palette por cluster "
                                 f"({int(known.sum())}/{n} vertices resolvidos, o resto vai para o osso 0).")
            return out.astype(np.int64), f"PALETTE por cluster (formato {size}/{fmt} desconhecido)"
        self.warnings.append(f"Geometria {geo_index}: formato de osso por vertice desconhecido "
                             f"(slot 20: tamanho {size}, formato {fmt}) e sem palette; as pecas ficam no osso 0. "
                             f"Envie este arquivo para analise.")
        return np.zeros(n, np.int64), f"NAO DECODIFICADO (formato {size}/{fmt})"

    def _find_system_size(self, g, max_end):
        cand = len(self.d) - max_end
        if cand < 0:
            raise ZftError("Segmento grafico maior que o arquivo.")
        for s in range(cand, 15, -16):
            try:
                v = s + g['vg']
                if v + g['blen'] > len(self.d):
                    continue
                want = 0x42 if (g['psize'], g['fmt']) == (8, 16) else 0x63 if (g['psize'], g['fmt']) == (12, 6) else -1
                if self.u32(v) & 127 != want:
                    continue
                P = self._positions(s, g)
                if (np.abs(P.min(0) - g['bmin']).max() < .05 and np.abs(P.max(0) - g['bmax']).max() < .05):
                    return s
            except (ZftError, ValueError, struct.error):
                continue
        raise ZftError("Nao foi possivel localizar o inicio do segmento grafico.")

    def _decode(self, g, geo_index):
        base = self.system_size
        pos = self._positions(base, g)
        ib = base + g['ig']
        d = self.d
        cf = self.u32(ib)
        palette, constant = bool(cf & 0x40000000), bool(cf & 0x20000000)
        cc = cf & (0xFFFF if palette else 0x7FFFFFFF)
        tris, refs = self.u32(ib + 4), self.u32(ib + 8)
        rs = 2 if cf & 0x80000000 else 4
        if not (0 < cc <= 2048 and tris > 0 and refs > 0):
            raise ZftError("cabecalho de indices invalido")
        tat = ib + 12 + cc * 16
        rat = tat + tris * 4
        if rat + refs * rs > ib + g['ilen']:
            raise ZftError("buffer de indices curto")
        ref = np.frombuffer(d, '<u2' if rs == 2 else '<u4', refs, rat).astype(np.int64)
        if ref.max() >= len(pos):
            raise ZftError("referencia de vertice fora do intervalo")
        words = np.frombuffer(d, '<u4', tris, tat)
        cl = np.frombuffer(d, '<u4', cc * 4, ib + 12).reshape(cc, 4)
        idx = np.zeros((tris, 3), np.int64)
        for c in range(cc):
            packed, offs = int(cl[c, 0]), int(cl[c, 1])
            count = ((packed >> 7) & 127) + 1
            vs = (offs & 65535) | (((packed >> 14) & 1) << 16)
            ts = (offs >> 16) | (((packed >> 15) & 1) << 16)
            if ts + count > tris:
                raise ZftError("cluster fora do intervalo")
            w = words[ts:ts + count].astype(np.int64)
            for k in range(3):
                idx[ts:ts + count, k] = ref[vs + ((w >> (7 * k)) & 127)]

        nb = len(self.bones)
        # palette por cluster (u16 por cluster, logo apos as referencias): osso do cluster inteiro ou 0xFFFF
        cluster_bones = np.full(len(pos), -1, np.int64)
        pat = rat + refs * rs
        if palette and pat + cc * 2 <= ib + g['ilen']:
            pal = np.frombuffer(d, '<u2', cc, pat)
            for c in range(cc):
                p_ = int(pal[c])
                if p_ < nb:
                    packed, offs = int(cl[c, 0]), int(cl[c, 1])
                    vs_ = (offs & 65535) | (((packed >> 14) & 1) << 16)
                    cluster_bones[ref[vs_:vs_ + (packed & 127) + 1]] = p_
        vb, mode = self._vertex_bones(g, base, len(pos), cf, constant, nb, geo_index, cluster_bones)
        known = cluster_bones >= 0
        agree = float((vb[known] == cluster_bones[known]).mean()) if known.any() else None
        top = np.bincount(vb, minlength=nb).argmax()
        self.diagnostics.append(dict(geometry=geo_index, material=g['mat'], vertices=len(pos), triangles=tris,
                                     mode=mode, slot20=(int(d[g['fvf'] + 0xD0 + 20]), int(d[g['fvf'] + 0x104 + 20])),
                                     bones=int(len(np.unique(vb))), top_bone=self.bones[top].name,
                                     top_share=float((vb == top).mean()), palette_agree=agree))
        if agree is not None and agree < 0.9 and mode.startswith(("1 ", "4 ")):
            self.warnings.append(f"Geometria {geo_index}: o osso por vertice concorda com o palette dos clusters em "
                                 f"apenas {agree:.0%}; o vinculo pode estar mal decodificado.")
        uv_all = self._uv(base, g, len(pos))
        self.geo_data.append(GeoData(geo_index, g['mat'], pos.astype(np.float32),
                                     idx.astype(np.int32), vb.astype(np.int32), uv_all))
        b3 = vb[idx]
        owner = np.where(b3[:, 1] == b3[:, 2], b3[:, 1], b3[:, 0])   # osso da maioria dos vertices
        for bone in np.unique(owner):
            T = idx[owner == bone]
            u, inv = np.unique(T, return_inverse=True)
            W = np.linalg.inv(self.bones[bone].world)
            local = pos[u] @ W[:3, :3].T + W[:3, 3]
            nm = self.bones[bone].name.lower()
            self.submeshes.append(SubMesh(
                id=len(self.submeshes), geometry=geo_index, model=g['model'], bone=int(bone), material=g['mat'],
                is_glass=any(k in nm for k in ('glass', 'window', 'windscreen')),
                pos=local.astype(np.float32), idx=inv.reshape(-1, 3).astype(np.int32),
                uv=None if uv_all is None else uv_all[u]))
        return pos.min(0), pos.max(0)


# ---------- nomes de hashes (texturas/parametros) ----------
HASH_NAMES: dict = {}
# nomes de parametros identificados por forca bruta (joaat) neste formato de shader
for _n in ("DiffuseTex", "BumpTex", "SpecularTex", "SpecularTex2", "EmissiveTex", "DirtDiffuseTex",
           "DustTexture", "ScratchTexture"):
    HASH_NAMES[joaat(_n)] = _n


def load_names(path: str) -> int:
    """Le um .txt (um nome por linha) e registra o joaat de cada nome."""
    n = 0
    with open(path, encoding='utf-8', errors='ignore') as f:
        for line in f:
            t = line.strip()
            if t and not t.startswith('#'):
                HASH_NAMES[joaat(t)] = t
                n += 1
    return n


def hname(h: int) -> str:
    n = HASH_NAMES.get(h)
    return f"{n} (0x{h:08x})" if n else f"0x{h:08x}"
