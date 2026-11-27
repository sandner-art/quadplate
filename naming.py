# SPDX-License-Identifier: GPL-3.0-or-later
"""ONE place for the add-on's public names (a rename = edit this file + rebuild; the build script writes
blender_manifest.toml from these constants). Internal data names (object/scene property attribute, operator prefix)
are kept here too so a rename does not need code edits elsewhere."""
ADDON_ID = "quadplate"          # extensions.blender.org id = zip name = bl_ext module name (snake_case, unique)
ADDON_NAME = "QuadPlate"        # manifest 'name' (listing title)
UI_LABEL = "QuadPlate"                    # sidebar panel title + menu entries
UI_CATEGORY = "QuadPlate"                 # View3D sidebar tab
VERSION = "0.12.0"
TAGLINE = "Parametric quad-clean panels and plating on any surface"
AUTHOR = "Dan Sandner"
MAINTAINER = "Dan Sandner <https://github.com/sandner-art>"
WEBSITE = "https://github.com/sandner-art/quadplate"
LICENSE = "SPDX:GPL-3.0-or-later"
BLENDER_MIN = "5.2.0"
OP_PREFIX = "quadplate"                    # operator idnames: mesh.<OP_PREFIX>_add, object.<OP_PREFIX>_merge_hull, ...
PROP = "quad_panel"                        # Object/Scene settings attribute. Kept from 0.1-0.5 on purpose: panels saved by
                                           # older versions keep their stored parameters (they live under this ID-property name)
PROP_PATTERN = PROP + "_pattern"           # bpy.types.Object attribute for pattern controllers
LOG = "[" + ADDON_ID + "]"
