bl_info = {
    "name": "RAGE Fragment (.zft) Importer",
    "author": "zft2glb",
    "version": (1, 2, 0),
    "blender": (3, 0, 0),
    "location": "File > Import > RAGE Fragment (.zft)",
    "description": "Importa fragments RAGE de 64 bits (.zft) mantendo a hierarquia de ossos do zft2glb",
    "category": "Import-Export",
}

import os

import bpy
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, FloatProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

if "importer" in locals():                      # recarregar o add-on (F3 > Reload Scripts)
    import importlib
    importlib.reload(zft_core)
    importlib.reload(importer)
else:
    from . import zft_core
    from . import importer

from .zft_core import ZftError


class IMPORT_SCENE_OT_zft(bpy.types.Operator, ImportHelper):
    """Importa um fragment RAGE (.zft) com a mesma hierarquia do conversor zft2glb"""
    bl_idname = "import_scene.zft"
    bl_label = "Importar RAGE Fragment"
    bl_options = {"REGISTER", "UNDO", "PRESET"}

    filename_ext = ".zft"
    filter_glob: StringProperty(default="*.zft", options={"HIDDEN"})
    files: CollectionProperty(type=bpy.types.OperatorFileListElement, options={"HIDDEN", "SKIP_SAVE"})
    directory: StringProperty(subtype="DIR_PATH", options={"HIDDEN"})

    mode: EnumProperty(
        name="Modo",
        items=(("pieces", "Pecas (hierarquia)", "Um objeto por osso, com pai, pivo, rotacao e escala do osso"),
               ("flat", "Plano", "Uma malha por geometria, no espaco do modelo, sem hierarquia")),
        default="pieces")
    use_uv: BoolProperty(name="UVs", description="Importa o canal UV 0", default=True)
    shading: EnumProperty(
        name="Sombreamento",
        items=(("AUTO", "Suave por angulo", "Suaviza as faces e mantem as quinas vivas acima do angulo"),
               ("SMOOTH", "Suave", "Todas as faces suaves"),
               ("FLAT", "Plano", "Facetado, igual ao .glb do conversor")),
        default="AUTO")
    smooth_angle: FloatProperty(name="Angulo", subtype="ANGLE", default=0.5235988, min=0.0, max=3.14159,
                                description="Angulo maximo para suavizar (so em Suave por angulo)")
    root_empty: BoolProperty(name="Empty raiz",
                             description="Cria um Empty com o nome do arquivo como pai de tudo (igual ao .glb)",
                             default=True)
    new_collection: BoolProperty(name="Nova colecao", description="Coloca tudo numa colecao com o nome do arquivo",
                                 default=True)
    names_file: StringProperty(name="Lista de nomes (.txt)", subtype="FILE_PATH", default="",
                               description="Um nome por linha, para resolver hashes de texturas nos materiais")

    def execute(self, context):
        if self.files:
            paths = [os.path.join(self.directory, f.name) for f in self.files]
        else:
            paths = [self.filepath]
        paths = [p for p in paths if p and os.path.isfile(p)]
        if not paths:
            self.report({"ERROR"}, "Nenhum arquivo .zft selecionado")
            return {"CANCELLED"}
        if self.names_file:
            try:
                zft_core.load_names(bpy.path.abspath(self.names_file))
            except OSError as e:
                self.report({"WARNING"}, f"Nao foi possivel ler a lista de nomes: {e}")
        opts = importer.ImportOptions(self.mode, self.use_uv, self.shading, self.smooth_angle, self.root_empty, self.new_collection)
        done = 0
        for p in paths:
            name = os.path.basename(p)
            try:
                stats, notes = importer.import_file(context, p, opts)
            except ZftError as e:
                self.report({"ERROR"}, f"{name}: {e}")
                continue
            for n in notes[:8]:
                self.report({"WARNING"}, f"{name}: {n}")
            self.report({"INFO"}, f"{name}: {stats['objects']} objetos ({stats['meshes']} malhas), "
                                  f"{stats['materials']} materiais, {stats['triangles']:,} triangulos")
            done += 1
        return {"FINISHED"} if done else {"CANCELLED"}


class IO_FH_zft(bpy.types.FileHandler):
    bl_idname = "IO_FH_zft"
    bl_label = "RAGE Fragment"
    bl_import_operator = "import_scene.zft"
    bl_file_extensions = ".zft"

    @classmethod
    def poll_drop(cls, context):
        from bpy_extras.io_utils import poll_file_object_drop
        return poll_file_object_drop(context)


def menu_func_import(self, context):
    self.layout.operator(IMPORT_SCENE_OT_zft.bl_idname, text="RAGE Fragment (.zft)")


_classes = [IMPORT_SCENE_OT_zft]
if hasattr(bpy.types, "FileHandler"):           # Blender 4.1+: arrastar e soltar
    _classes.append(IO_FH_zft)


def register():
    for c in _classes:
        bpy.utils.register_class(c)
    bpy.types.TOPBAR_MT_file_import.append(menu_func_import)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu_func_import)
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
