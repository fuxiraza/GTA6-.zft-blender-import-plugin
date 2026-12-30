"""Importador .zft para o Blender.

Estrutura identica ao zft2glb.py (mesmo zft_core.py, sem alteracoes):

  1. ZftModel le o arquivo  ->  ossos, submeshes (ja no espaco local de cada osso), materiais
  2. build_plan()           ->  "planta" da cena (nos + malhas + materiais), SEM depender do Blender
                                (espelha zft2glb.convert(): mesma hierarquia, mesmos nomes, mesmas malhas)
  3. realize()              ->  cria os objetos do Blender a partir da planta

Regras que mantem a hierarquia igual a do .glb correto:
  - cada osso vira UM objeto, com o nome do osso e o pai do osso;
  - osso com geometria vira o proprio objeto de malha (nunca um filho "_mesh");
  - osso sem geometria vira Empty;
  - translacao / rotacao / escala do osso sao a transformacao LOCAL do objeto (sem parent-inverse),
    e os vertices ja estao no espaco local do pivo -> girar a porta gira na dobradica,
    e vidro / retrovisor / macaneta continuam filhos da porta.
"""
from __future__ import annotations

import colorsys
import os
from dataclasses import dataclass, field

import numpy as np

from . import zft_core as zc
from .zft_core import ZftError, ZftModel, hname

GLASS_WORDS = ("glass", "window", "windscreen")
EMPTY_SIZE = 0.05


# ------------------------------------------------------------------ opcoes
@dataclass
class ImportOptions:
    mode: str = "pieces"        # "pieces" (hierarquia dos ossos) | "flat" (uma malha por geometria)
    use_uv: bool = True
    shading: str = "AUTO"       # FLAT (igual ao .glb) | SMOOTH | AUTO (suave por angulo)
    smooth_angle: float = 0.5235988  # 30 graus, usado em AUTO
    root_empty: bool = True     # Empty raiz com o nome do arquivo (como no .glb de referencia)
    new_collection: bool = True


# ------------------------------------------------------------------ planta da cena (sem bpy)
@dataclass
class PlanMaterial:
    name: str
    color: tuple
    metallic: float
    roughness: float
    glass: bool
    extras: dict = field(default_factory=dict)


@dataclass
class PlanMesh:
    name: str
    pos: np.ndarray             # (N,3) float32
    tris: np.ndarray            # (T,3) int32
    uv: object                  # (N,2) float32 ou None  (convencao glTF, V para baixo)
    tri_mat: np.ndarray         # (T,) int32 -> indice em Plan.materials


@dataclass
class PlanNode:
    name: str
    bone: int                   # indice do osso (-1 se nao for osso)
    parent: int                 # indice do no pai em Plan.nodes (-1 = raiz)
    t: tuple
    q: tuple                    # x, y, z, w
    s: tuple
    mesh: object = None         # PlanMesh ou None


@dataclass
class Plan:
    name: str
    nodes: list
    materials: list


def is_glass_bone(name):
    n = name.lower()
    return any(k in n for k in GLASS_WORDS)


def _linear(rgb):
    return tuple(float(c) ** 2.2 for c in rgb)


def _hash_color(key):
    h = ((key * 2654435761) & 0xFFFFFFFF) / 0xFFFFFFFF
    return colorsys.hls_to_rgb(h, 0.6, 0.5)


class _Materials:
    """Mesma logica de zft2glb.Materials (nomes, cores, vidro)."""

    def __init__(self, model):
        self.model, self.items, self.lookup = model, [], {}

    def get(self, index, glass):
        key = (index, bool(glass))
        if key in self.lookup:
            return self.lookup[key]
        m = self.model.materials[index] if index < len(self.model.materials) else None
        if glass:
            color = [0.25, 0.45, 0.75]
        elif m is not None:
            color = _hash_color(next((t.texture_hash for t in m.textures if t.slot == 0), m.shader_hash))
        else:
            color = [0.8, 0.8, 0.8]
        extras = {}
        if m is not None:
            extras = {"zft_shader_hash": f"0x{m.shader_hash:08x}", "zft_render_bucket": int(m.bucket),
                      "zft_textures": [{"slot": t.slot, "param": hname(t.param_hash),
                                        "texture": f"0x{t.texture_hash:08x}"} for t in m.textures]}
        self.items.append(PlanMaterial(
            name=f"mat{index}" + ("_glass" if glass else ""),
            color=tuple(_linear(color)) + (0.4 if glass else 1.0,),
            metallic=0.0 if glass else 0.1, roughness=0.15 if glass else 0.6,
            glass=bool(glass), extras=extras))
        self.lookup[key] = len(self.items) - 1
        return self.lookup[key]


def _merge(name, parts, use_uv):
    """Junta varias partes (submeshes) de um mesmo osso numa unica malha com varios materiais."""
    pos, tris, tri_mat, uvs = [], [], [], []
    off = 0
    any_uv = use_uv and any(p[2] is not None for p in parts)
    for p_pos, p_idx, p_uv, p_mat in parts:
        pos.append(p_pos)
        tris.append(p_idx + off)
        tri_mat.append(np.full(len(p_idx), p_mat, np.int32))
        if any_uv:
            uvs.append(p_uv if p_uv is not None else np.zeros((len(p_pos), 2), np.float32))
        off += len(p_pos)
    return PlanMesh(name, np.concatenate(pos).astype(np.float32), np.concatenate(tris).astype(np.int32),
                    np.concatenate(uvs).astype(np.float32) if any_uv else None, np.concatenate(tri_mat))


def build_plan(model: ZftModel, mode="pieces", use_uv=True) -> Plan:
    mats = _Materials(model)
    nodes = []
    if mode == "flat":
        bone_glass = np.array([is_glass_bone(b.name) for b in model.bones])
        for g in model.geo_data:
            b3 = g.vbone[g.idx]
            owner = np.where(b3[:, 1] == b3[:, 2], b3[:, 1], b3[:, 0])
            glass = bone_glass[owner]
            parts = []
            for flag in (False, True):
                sel = glass == flag
                if not sel.any():
                    continue
                u, inv = np.unique(g.idx[sel], return_inverse=True)
                parts.append((g.pos[u], inv.reshape(-1, 3).astype(np.int32),
                              g.uv[u] if g.uv is not None else None, mats.get(g.material, flag)))
            nm = f"geometry_{g.geometry}"
            nodes.append(PlanNode(nm, -1, -1, (0, 0, 0), (0, 0, 0, 1), (1, 1, 1), _merge(nm, parts, use_uv)))
        return Plan(model.name, nodes, mats.items)

    by_bone = {}
    for s in model.submeshes:
        by_bone.setdefault(s.bone, []).append(s)
    for b in model.bones:
        mesh = None
        if b.index in by_bone:
            parts = [(s.pos, s.idx, s.uv, mats.get(s.material, s.is_glass)) for s in by_bone[b.index]]
            mesh = _merge(b.name, parts, use_uv)
        nodes.append(PlanNode(b.name, b.index, b.parent,
                              tuple(float(x) for x in b.t), tuple(float(x) for x in b.q),
                              tuple(float(x) for x in b.s), mesh))
    return Plan(model.name, nodes, mats.items)


# ------------------------------------------------------------------ Blender
def _blender_name(name):
    """Nomes de objeto do Blender tem no maximo 63 bytes."""
    return name.encode("utf-8")[:63].decode("utf-8", "ignore") or "unnamed"


def _make_material(bpy, pm: PlanMaterial):
    mat = bpy.data.materials.new(pm.name)
    try:
        mat.use_nodes = True
    except Exception:
        pass
    bsdf = mat.node_tree.nodes.get("Principled BSDF") if mat.node_tree else None
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = pm.color[:3] + (1.0,)
        bsdf.inputs["Metallic"].default_value = pm.metallic
        bsdf.inputs["Roughness"].default_value = pm.roughness
        bsdf.inputs["Alpha"].default_value = pm.color[3]
    mat.diffuse_color = pm.color
    mat.use_backface_culling = False            # doubleSided do .glb
    if pm.glass:
        if hasattr(mat, "surface_render_method"):       # Blender 4.2+
            mat.surface_render_method = "BLENDED"
        elif hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
    for k, v in pm.extras.items():
        mat[k] = v if not isinstance(v, (list, dict)) else __import__("json").dumps(v, ensure_ascii=False)
    return mat


def _make_mesh(bpy, pm: PlanMesh, materials, shading, angle, report=None):
    pos, tris, uv, tri_mat = pm.pos, pm.tris, pm.uv, pm.tri_mat
    # triangulos degenerados (vertice repetido) sao descartados pelo Blender: filtra ja aqui para manter tudo alinhado
    ok = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
    if not ok.all():
        if report:
            report(f"{pm.name}: {int((~ok).sum())} triangulos degenerados ignorados")
        tris, tri_mat = tris[ok], tri_mat[ok]
    me = bpy.data.meshes.new(pm.name)
    me.from_pydata(pos.tolist(), [], tris.tolist())
    if len(me.polygons) != len(tris):                       # seguranca: nunca deveria acontecer
        raise ZftError(f"{pm.name}: o Blender recusou {len(tris) - len(me.polygons)} triangulos")
    # slots de material, na ordem em que aparecem na malha
    used = list(dict.fromkeys(tri_mat.tolist()))
    slot_of = {m: i for i, m in enumerate(used)}
    for m in used:
        me.materials.append(materials[m])
    me.polygons.foreach_set("material_index", np.array([slot_of[m] for m in tri_mat.tolist()], np.int32))
    if uv is not None:
        layer = me.uv_layers.new(name="UVMap")
        loop_uv = uv[tris.reshape(-1)].astype(np.float32).copy()
        loop_uv[:, 1] = 1.0 - loop_uv[:, 1]                 # glTF (V para baixo) -> Blender (V para cima)
        layer.data.foreach_set("uv", loop_uv.reshape(-1))
    if shading != "FLAT":
        me.polygons.foreach_set("use_smooth", np.ones(len(tris), bool))
    me.update()
    if shading == "AUTO":
        if hasattr(me, "set_sharp_from_angle"):             # Blender 4.1+
            me.set_sharp_from_angle(angle=angle)
        elif hasattr(me, "use_auto_smooth"):                # Blender 3.x / 4.0
            me.use_auto_smooth = True
            me.auto_smooth_angle = angle
    return me


def realize(context, plan: Plan, source_path: str, opts: ImportOptions, warn=None):
    import bpy
    base = os.path.basename(source_path)
    if opts.new_collection:
        coll = bpy.data.collections.new(_blender_name(base))
        context.scene.collection.children.link(coll)
    else:
        coll = context.collection

    used_mats = sorted({int(m) for n in plan.nodes if n.mesh is not None for m in np.unique(n.mesh.tri_mat)})
    materials = {i: _make_material(bpy, plan.materials[i]) for i in used_mats}

    root = None
    if opts.root_empty:
        root = bpy.data.objects.new(_blender_name(base), None)
        root.empty_display_type = "PLAIN_AXES"
        root.empty_display_size = EMPTY_SIZE * 4
        coll.objects.link(root)

    objs = []
    n_tris = 0
    for node in plan.nodes:
        data = None
        if node.mesh is not None:
            data = _make_mesh(bpy, node.mesh, materials, opts.shading, opts.smooth_angle, warn)
            n_tris += len(data.polygons)
        ob = bpy.data.objects.new(_blender_name(node.name), data)
        if data is None:
            ob.empty_display_type = "PLAIN_AXES"
            ob.empty_display_size = EMPTY_SIZE
        ob.rotation_mode = "QUATERNION"
        ob.location = node.t
        x, y, z, w = node.q
        ob.rotation_quaternion = (w, x, y, z)
        ob.scale = node.s
        ob["zft_bone_name"] = node.name
        if node.bone >= 0:
            ob["zft_bone_index"] = int(node.bone)
        coll.objects.link(ob)
        objs.append(ob)

    # parentesco em uma segunda passagem (qualquer ordem de ossos); sem parent-inverse
    for node, ob in zip(plan.nodes, objs):
        if node.parent >= 0:
            ob.parent = objs[node.parent]
        elif root is not None:
            ob.parent = root

    try:
        bpy.ops.object.select_all(action="DESELECT")
    except Exception:
        pass
    for ob in ([root] if root else []) + objs:
        ob.select_set(True)
    context.view_layer.objects.active = root or (objs[0] if objs else None)
    return dict(objects=len(objs), meshes=sum(1 for n in plan.nodes if n.mesh is not None),
                materials=len(materials), triangles=n_tris)


def import_file(context, path, opts: ImportOptions):
    """Le o arquivo e cria a cena. Retorna (estatisticas, avisos)."""
    model = ZftModel(path)
    plan = build_plan(model, opts.mode, opts.use_uv)
    notes = list(model.warnings)
    on_root = sum(len(s.idx) for s in model.submeshes if s.bone == 0)
    total = sum(len(s.idx) for s in model.submeshes)
    if opts.mode == "pieces" and total and on_root / total > 0.5:
        notes.append(f"{on_root / total:.0%} dos triangulos ficaram no osso 0 ('{model.bones[0].name}'). "
                     "Se partes moveis (portas, rodas) estao fundidas, o vinculo de ossos pode nao ter sido decodificado.")
    stats = realize(context, plan, path, opts, warn=notes.append)
    stats.update(bones=len(model.bones), total_triangles=total)
    return stats, notes
