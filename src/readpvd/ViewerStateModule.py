"""Viewport-overlay legend for readPVD::1.0.

The overlay bar is drawn with a hou.GeometryDrawable whose geometry is built
directly in viewport-pixel coordinates, with ``screen_space`` set to the whole
viewport (0, 0, width, height). This is the same convention Houdini's own
selection-region drawable uses (resourceutils.SelectionRegionDrawable), so the
bar lands exactly where the pixel-positioned tick/title text is drawn.
"""

from html import escape
import json

import hou
import viewerstate.utils as su


# pixel gaps that tie the labels to the bar (kept in one place so the bar,
# ticks, and title stay visually consistent)
_TICK_LEN = 6
_LABEL_GAP = 8
_TITLE_GAP = 10


def _overlay_rect(view_width, view_height, corner, margin, bar_width, bar_height):
    """Fit the overlay inside the viewport without editing the user's dimensions.

    Leave the top-left state prompt, top-right camera menu and bottom-left
    axis tripod usable. Include the title above the bar in the top inset.
    """
    left_side = corner in (0, 2)
    upper = corner in (0, 1)
    top = 84 if left_side else 56
    bottom = 96 if left_side else 40
    # Even oversized settings should stay on the selected side, opposite
    # the probe. Leave space between the bar and the center for tick text.
    available = max(1, view_width // 2 - min(98, view_width // 4))
    width = min(max(8, bar_width), max(1, available - 10))
    height = min(max(40, bar_height), max(1, view_height - top - bottom))
    x = min(max(10, margin), available - width)
    if not left_side:
        x = view_width - width - x
    lo = min(bottom, max(0, view_height - height))
    hi = max(lo, view_height - top - height)
    mid = (lo + hi) // 2
    y = (min(hi, max(mid, view_height - height - margin)) if upper else
         min(mid, max(lo, margin)))
    return x, y, width, height


def _probe_anchor(view_width, legend_corner):
    # Use the opposite side of the screen from the overlay. The bottoms of
    # the two sides carry different Houdini decorations.
    if legend_corner in (0, 2):
        return max(0, view_width - 18), 40, hou.drawableTextOrigin.BottomRight
    if view_width < 560:
        return 14, 96, hou.drawableTextOrigin.BottomLeft
    return 96, 18, hou.drawableTextOrigin.BottomLeft


def _layer_key_rects(view_width, view_height, corner, rect, count):
    """Fit the whole key on the legend side, clear of the probe and HUD."""
    x, y, width, height = rect
    right = corner in (1, 3)
    edge = x + width if right else x
    room = (edge - view_width // 2 if right else view_width // 2 - edge) - 12
    if not count or room < 200:
        return []
    bar_width = min(168, room)
    left = edge - bar_width if right else edge
    if corner < 2:
        first, step = y - 42, -36
    else:
        first, step = y + height + 36, 36
    rows = [(left, first + i * step, bar_width, room) for i in range(count)]
    if (min(row[1] for row in rows) < (40 if right else 96)
            or max(row[1] for row in rows) + 26 > view_height - (30 if right else 58)):
        return []
    return rows


def _layer_bars(rows, ramps, collapsed):
    geo = hou.Geometry()
    geo.addAttrib(hou.attribType.Point, "Cd", (1., 1., 1.),
                  create_local_variable=False)
    for (left, bottom, width, _), ramp, flat in zip(rows, ramps, collapsed):
        previous = None
        for i in range(25):
            color = ramp.lookup(.5 if flat else i / 24) if ramp is not None else (1., 1., 1.)
            x = left + width * i / 24
            bottom_pt, top_pt = geo.createPoints([(x, bottom, 0), (x, bottom + 6, 0)])
            for point in (bottom_pt, top_pt):
                point.setAttribValue("Cd", color)
            if previous:
                face = geo.createPolygon()
                for point in (previous[0], bottom_pt, top_pt, previous[1]):
                    face.addVertex(point)
            previous = bottom_pt, top_pt
    return geo


def _bar_geometry(node, left, bottom, width, height, segments=48):
    """Colored bar as filled quads in viewport-pixel coordinates."""
    geo = hou.Geometry()
    geo.addAttrib(hou.attribType.Point, "Cd", (1.0, 1.0, 1.0),
                  create_local_variable=False)
    ramp = node.parm("color_ramp").evalAsRamp()
    flat = node.hdaModule().legend_is_flat(node)
    for index in range(segments):
        y0 = bottom + height * (index / segments)
        y1 = bottom + height * ((index + 1) / segments)
        color0 = ramp.lookup(.5 if flat else index / segments)
        color1 = ramp.lookup(.5 if flat else (index + 1) / segments)
        polygon = geo.createPolygon()
        for position, color in (
                ((left, y0, 0), color0), ((left + width, y0, 0), color0),
                ((left + width, y1, 0), color1), ((left, y1, 0), color1)):
            point = geo.createPoint()
            point.setPosition(hou.Vector3(position))
            point.setAttribValue("Cd", tuple(float(c) for c in color))
            polygon.addVertex(point)
    return geo


def _tick_geometry(node, left, bottom, width, height, labels_on_left=False):
    """Tick marks as open polylines (drawn by the Line drawable)."""
    geo = hou.Geometry()
    geo.addAttrib(hou.attribType.Point, "Cd", (1.0, 1.0, 1.0),
                  create_local_variable=False)
    tick_color = tuple(float(c) for c in node.evalParmTuple(
        "legend_text_color"))
    flat = node.hdaModule().legend_is_flat(node)
    n_ticks = 1 if flat else max(2, int(node.evalParm("legend_ticks")))
    x0, x1 = ((left, left - _TICK_LEN) if labels_on_left
              else (left + width, left + width + _TICK_LEN))
    for index in range(n_ticks):
        y = bottom + height * (.5 if flat else index / (n_ticks - 1))
        polyline = geo.createPolygon(is_closed=False)
        for position in ((x0, y, 0), (x1, y, 0)):
            point = geo.createPoint()
            point.setPosition(hou.Vector3(position))
            point.setAttribValue("Cd", tick_color)
            polyline.addVertex(point)
    return geo


def _bar_cache_key(node, left, bottom, width, height):
    """Cheap signature of everything _bar_geometry depends on."""
    ramp = node.parm("color_ramp").evalAsRamp()
    return (left, bottom, width, height, node.hdaModule().legend_is_flat(node),
            ramp.keys(), ramp.values(), tuple(str(b) for b in ramp.basis()))


def _tick_cache_key(node, left, bottom, width, height, labels_on_left):
    """Cheap signature of everything _tick_geometry depends on."""
    tick_color = tuple(float(c) for c in node.evalParmTuple(
        "legend_text_color"))
    n_ticks = max(2, int(node.evalParm("legend_ticks")))
    return (left, bottom, width, height, bool(labels_on_left),
            n_ticks, tick_color, node.hdaModule().legend_is_flat(node))


class State:
    """Draw a screen-fixed legend while this node's viewer state is active."""

    def __init__(self, state_name, scene_viewer):
        self.state_name = state_name
        self.scene_viewer = scene_viewer
        self.node = None
        self._bar_cache_key = None
        self._tick_cache_key = None
        self._probe_marker_pos = None
        self._layers_key = None
        self.layers = hou.GeometryDrawable(
            scene_viewer, hou.drawableGeometryType.Face, "readpvd_marker_keys")
        self.bar = hou.GeometryDrawable(
            scene_viewer, hou.drawableGeometryType.Face,
            "readpvd_overlay_legend_bar")
        self.ticks = hou.GeometryDrawable(
            scene_viewer, hou.drawableGeometryType.Line,
            "readpvd_overlay_legend_ticks")
        self.text = hou.TextDrawable(scene_viewer, "readpvd_overlay_legend_text")
        self.probe_text = hou.TextDrawable(
            scene_viewer, "readpvd_probe_readout")
        self.probe_marker = hou.GeometryDrawable(
            scene_viewer, hou.drawableGeometryType.Point,
            "readpvd_probe_marker",
            params={"color1": hou.Vector4(1, 1, 0, 1), "radius": 8.0,
                    "fade_factor": 0.6})

    def onEnter(self, kwargs):
        self.node = kwargs["node"]
        self._bar_cache_key = None
        self._tick_cache_key = None
        self._probe_marker_pos = None
        self._layers_key = None
        for drawable in (self.bar, self.ticks, self.text, self.layers,
                         self.probe_text, self.probe_marker):
            drawable.show(True)

    def onExit(self, kwargs):
        for drawable in (self.bar, self.ticks, self.text, self.layers,
                         self.probe_text, self.probe_marker):
            drawable.show(False)

    def onMouseEvent(self, kwargs):
        if self.node is None or not self.node.evalParm("probe_enabled"):
            return False
        ui_event = kwargs["ui_event"]
        if ui_event.reason() != hou.uiEventReason.Picked:
            return False
        # The section is the first stream in the output. Its point numbers
        # are unchanged there, including real cut vertices and filled caps.
        output = self.node.node("section_switch")
        if output is None:
            return False
        geo = output.geometry()
        if geo is None or not geo.intrinsicValue("primitivecount"):
            return False
        origin, direction = ui_event.ray()
        inv = self.node.worldTransform().inverted()
        local_origin = origin * inv
        local_direction = (
            (origin + direction) * inv - local_origin).normalized()
        # Keep the exclusions on mixed streams as well. In particular,
        # readpvd_interior is a model group and must stay pickable.
        intersector = su.GeometryIntersector(
            geo, scene_viewer=self.scene_viewer,
            pattern="* ^readpvd_legend ^readpvd_gnomon ^readpvd_glyphs "
                    "^readpvd_fibers ^readpvd_block_*")
        intersector.intersect(local_origin, local_direction)
        if not intersector.intersected or intersector.prim_num < 0:
            return False
        # Snap to the nearest corner of the hit primitive: a real model vertex
        # with field values, not whatever point happens to be closest in space.
        prim = geo.prim(intersector.prim_num)
        hit = intersector.position
        point = min(prim.points(),
                    key=lambda candidate: (candidate.position() - hit).length())
        # Store the vertex (its id survives clipping); onDraw redraws the
        # marker from the live geometry each frame so it follows the vertex
        # as the mesh deforms.
        self.node.hdaModule().probe_pick(self.node, point.number())
        return True

    def _layout(self):
        viewport = self.scene_viewer.curViewport()
        _, _, viewport_width, viewport_height = viewport.size()
        margin = max(0, int(self.node.evalParm("overlay_margin")))
        bar_width = max(8, int(self.node.evalParm("overlay_width")))
        bar_height = max(40, int(self.node.evalParm("overlay_height")))
        corner = self.node.evalParm("overlay_corner")

        rect = _overlay_rect(viewport_width, viewport_height, corner,
                             margin, bar_width, bar_height)
        return (viewport_width, viewport_height, *rect)

    def _draw_layers(self, handle, viewport, rect, color):
        if not self.node.evalParm("show_multi_blocks") or not self.node.evalParm("multi_layer_keys"):
            return
        # Read only successfully drawn layers. No file reads or scene
        # geometry edits are needed while orbiting or moving the probe.
        geo = self.node.node("multi_block_display").geometry()
        if geo is None or not geo.findGlobalAttrib("readpvd_layer_keys"):
            return
        keys = json.loads(geo.attribValue("readpvd_layer_keys"))
        corner = self.node.evalParm("overlay_corner")
        rows = _layer_key_rects(viewport[2], viewport[3], corner, rect, len(keys))
        if not rows:
            return
        ramps = [self.node.parm(f"multi_{name.lower()}_ramp").evalAsRamp()
                 if label != "white" else None for name, _, label, _ in keys]
        collapsed = [flat for _, _, _, flat in keys]
        signature = (rows, collapsed, [(r.keys(), r.values(), tuple(map(str, r.basis())))
                            if r is not None else None for r in ramps])
        if signature != self._layers_key:
            self.layers.setGeometry(_layer_bars(rows, ramps, collapsed))
            self._layers_key = signature
        self.layers.draw(handle, {"screen_space": viewport, "fade_factor": 1.,
                                 "use_cd": True, "backface_culling": False})
        right = corner in (1, 3)
        for (left, y, width, room), (name, symbol, label, _) in zip(rows, keys):
            caption = f"{name} {symbol} - {label}"
            if len(caption) * 8 > room:
                # A compact role key is preferable to a truncated range.
                caption = f"{name} {symbol}"
            self.text.draw(handle, {
                "text": escape(caption, quote=False),
                "translate": hou.Vector3(left + width if right else left, y + 8, 0),
                "origin": (hou.drawableTextOrigin.BottomRight if right else
                           hou.drawableTextOrigin.BottomLeft),
                "color1": color,
            })

    def onDraw(self, kwargs):
        if self.node is None:
            return

        handle = kwargs["draw_handle"]
        overlay = self.node.evalParm("legend_mode") in (2, 3)
        if self.node.evalParm("probe_enabled") and self.node.evalParm(
                "probe_point") >= 0:
            # Re-read the probed point from the live geometry so the marker and
            # readout track it as the frame (and the deformation) changes.
            position, readout = self.node.hdaModule().probe_readout(
                self.node, int(self.node.evalParm("probe_point")))
            if position is not None:
                pos_key = tuple(position)
                if pos_key != self._probe_marker_pos:
                    marker_geo = hou.Geometry()
                    marker_geo.createPoint().setPosition(position)
                    self.probe_marker.setGeometry(marker_geo)
                    self._probe_marker_pos = pos_key
                self.probe_marker.setTransform(self.node.worldTransform())
                self.probe_marker.draw(handle)
                x, y, origin = _probe_anchor(
                    self.scene_viewer.curViewport().size()[2],
                    self.node.evalParm("overlay_corner") if overlay else None)
                self.probe_text.draw(handle, {
                    "text": escape(readout, quote=False).replace("\n", "<br>"),
                    "multi_line": True,
                    "translate": hou.Vector3(x, y, 0),
                    "origin": origin,
                    "color1": hou.Color(1, 1, 0.75),
                })
        if not overlay:
            return

        (viewport_width, viewport_height,
         left, bottom, width, height) = self._layout()
        labels_on_left = self.node.evalParm("overlay_corner") in (1, 3)
        # Screen-space geometry still uses Houdini's depth buffer by
        # default. A model passing behind the legend must not erase it.
        full_viewport = (0, 0, viewport_width, viewport_height, 0, 0)
        bar_key = _bar_cache_key(self.node, left, bottom, width, height)
        if bar_key != self._bar_cache_key:
            self.bar.setGeometry(
                _bar_geometry(self.node, left, bottom, width, height))
            self._bar_cache_key = bar_key
        self.bar.draw(handle, {
            "screen_space": full_viewport,
            "fade_factor": 1.0,
            "use_cd": True,
            "backface_culling": False,
        })
        tick_key = _tick_cache_key(
            self.node, left, bottom, width, height, labels_on_left)
        if tick_key != self._tick_cache_key:
            self.ticks.setGeometry(
                _tick_geometry(self.node, left, bottom, width, height,
                               labels_on_left=labels_on_left))
            self._tick_cache_key = tick_key
        self.ticks.draw(handle, {
            "screen_space": full_viewport,
            "fade_factor": 1.0,
            "use_cd": True,
        })

        module = self.node.hdaModule()
        values = module.legend_values(self.node)
        digits = int(self.node.evalParm("legend_digits"))
        notation = self.node.parm("legend_number_format").evalAsString()
        color = hou.Color(self.node.evalParmTuple("legend_text_color"))
        # legend_values runs high -> low; the bar runs low (bottom) -> high.
        if labels_on_left:
            text_x = left - _TICK_LEN - _LABEL_GAP
            tick_origin = hou.drawableTextOrigin.RightCenter
            title_x = left + width
            title_origin = hou.drawableTextOrigin.BottomRight
        else:
            text_x = left + width + _TICK_LEN + _LABEL_GAP
            tick_origin = hou.drawableTextOrigin.LeftCenter
            title_x = left
            title_origin = hou.drawableTextOrigin.BottomLeft
        n = len(values)
        # Keep both limits and thin only the labels in a short viewport.
        stride = max(1, (max(0, n - 1) * 16 + height - 1) // height)
        for index, value in enumerate(values):
            if index not in (0, n - 1) and (
                    index % stride or (n - 1 - index) * height < 16 * (n - 1)):
                continue
            fraction = .5 if n == 1 else index / (n - 1)
            y = bottom + height * (1.0 - fraction)
            self.text.draw(handle, {
                "text": module._format_number(value, digits, notation),
                "translate": hou.Vector3(text_x, y, 0),
                "origin": tick_origin,
                "color1": color,
            })

        title = module.legend_title_text(self.node)
        # A large user margin can place a right-aligned title directly on
        # top of the left state prompt. Keep the caption inside its half.
        room = (title_x - viewport_width // 2 if labels_on_left else
                viewport_width // 2 - title_x)
        if len(title) * 7 > room:
            title_x = viewport_width - 14 if labels_on_left else 14
            room = viewport_width // 2 - 14
            if len(title) * 7 > room:
                title = title[:max(1, room // 7 - 1)] + "…"
        self.text.draw(handle, {
            "text": f"<b>{escape(title, quote=False)}</b>",
            "translate": hou.Vector3(title_x, bottom + height + _TITLE_GAP, 0),
            "origin": title_origin,
            "color1": color,
        })
        self._draw_layers(handle, full_viewport, (left, bottom, width, height), color)


def createViewerStateTemplate():
    state_name = kwargs["type"].definition().sections()["DefaultState"].contents()
    template = hou.ViewerStateTemplate(
        state_name, "Read PVD Viewport Legend", hou.objNodeTypeCategory())
    template.bindFactory(State)
    template.bindIcon(kwargs["type"].icon())
    return template
