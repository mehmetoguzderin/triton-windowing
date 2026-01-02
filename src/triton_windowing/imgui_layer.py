# SPDX-License-Identifier: CC0-1.0
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .renderer import Renderer


def handle_input(r: Renderer) -> bool:
    """Handle mouse and keyboard input. Returns True if quit requested."""
    from imgui_bundle import imgui

    io = imgui.get_io()
    quit_requested = False

    # Don't process input if imgui wants it (e.g., typing in a text field)
    if io.want_capture_mouse or io.want_capture_keyboard:
        return quit_requested

    # Mouse drag to rotate camera (left button)
    if imgui.is_mouse_dragging(imgui.MouseButton_.left):
        delta = imgui.get_mouse_drag_delta(imgui.MouseButton_.left)
        r.cam_yaw += delta.x * 0.005
        r.cam_pitch += delta.y * 0.005
        # Clamp pitch to avoid gimbal lock
        r.cam_pitch = max(-1.5, min(1.5, r.cam_pitch))
        imgui.reset_mouse_drag_delta(imgui.MouseButton_.left)

    # Mouse scroll to zoom
    if io.mouse_wheel != 0:
        r.cam_dist -= io.mouse_wheel * 0.3
        r.cam_dist = max(1.0, min(10.0, r.cam_dist))

    # Keyboard controls
    if imgui.is_key_pressed(imgui.Key.escape):
        quit_requested = True

    if imgui.is_key_pressed(imgui.Key.space):
        r.animate = not r.animate

    if imgui.is_key_pressed(imgui.Key.r):
        # Reset camera
        r.cam_yaw = 0.0
        r.cam_pitch = 0.3
        r.cam_dist = 3.0

    # Arrow keys / WASD for camera rotation
    rotation_speed = 0.03
    if imgui.is_key_down(imgui.Key.left_arrow) or imgui.is_key_down(imgui.Key.a):
        r.cam_yaw -= rotation_speed
    if imgui.is_key_down(imgui.Key.right_arrow) or imgui.is_key_down(imgui.Key.d):
        r.cam_yaw += rotation_speed
    if imgui.is_key_down(imgui.Key.up_arrow) or imgui.is_key_down(imgui.Key.w):
        r.cam_pitch -= rotation_speed
        r.cam_pitch = max(-1.5, r.cam_pitch)
    if imgui.is_key_down(imgui.Key.down_arrow) or imgui.is_key_down(imgui.Key.s):
        r.cam_pitch += rotation_speed
        r.cam_pitch = min(1.5, r.cam_pitch)

    # +/- or Q/E for zoom
    if imgui.is_key_down(imgui.Key.minus) or imgui.is_key_down(imgui.Key.q):
        r.cam_dist += 0.05
        r.cam_dist = min(10.0, r.cam_dist)
    if imgui.is_key_down(imgui.Key.equal) or imgui.is_key_down(imgui.Key.e):
        r.cam_dist -= 0.05
        r.cam_dist = max(1.0, r.cam_dist)

    return quit_requested


def draw_imgui_panel(r: Renderer) -> bool:
    from imgui_bundle import imgui

    quit_requested = False
    imgui.begin("Controls", None, imgui.WindowFlags_.always_auto_resize)

    if imgui.collapsing_header("Info", imgui.TreeNodeFlags_.default_open):
        io = imgui.get_io()
        imgui.text(f"FPS: {io.framerate:.1f}")
        imgui.text(f"Resolution: {r.width}x{r.height}")
        imgui.text(f"Mode: {r.mode}")
        imgui.text(f"GL CUDA device: {r.gl_device if r.gl_device is not None else 'n/a'}")
        imgui.text(f"Compute device: {r.compute_device if r.compute_device is not None else 'n/a'}")

    if imgui.collapsing_header("Background", imgui.TreeNodeFlags_.default_open):
        _, bg_color = imgui.color_edit3("Color##bg", list(r.background_color))
        r.background_color = (bg_color[0], bg_color[1], bg_color[2])

    if imgui.collapsing_header("Sphere", imgui.TreeNodeFlags_.default_open):
        _, r.sphere_enabled = imgui.checkbox("Enabled", r.sphere_enabled)
        _, center = imgui.drag_float3("Center", list(r.sphere_center), 0.01)
        r.sphere_center = (center[0], center[1], center[2])
        _, r.sphere_radius = imgui.slider_float("Radius", r.sphere_radius, 0.1, 2.0)
        _, color = imgui.color_edit3("Color##sphere", list(r.sphere_color))
        r.sphere_color = (color[0], color[1], color[2])

    if imgui.collapsing_header("Camera", imgui.TreeNodeFlags_.default_open):
        _, r.cam_yaw = imgui.slider_float("Yaw", r.cam_yaw, -3.14159, 3.14159)
        _, r.cam_pitch = imgui.slider_float("Pitch", r.cam_pitch, -1.5, 1.5)
        _, r.cam_dist = imgui.slider_float("Distance", r.cam_dist, 1.0, 10.0)
        _, r.cam_fov = imgui.slider_float("FOV", r.cam_fov, 30.0, 120.0)

    if imgui.collapsing_header("Lighting", imgui.TreeNodeFlags_.default_open):
        _, light = imgui.drag_float3("Light Dir", list(r.light_dir), 0.01)
        r.light_dir = (light[0], light[1], light[2])
        _, r.ambient = imgui.slider_float("Ambient", r.ambient, 0.0, 1.0)
        _, r.spec_pow = imgui.slider_float("Spec Power", r.spec_pow, 1.0, 128.0)

    if imgui.collapsing_header("Animation", imgui.TreeNodeFlags_.default_open):
        _, r.animate = imgui.checkbox("Animate", r.animate)

    if imgui.collapsing_header("Controls", imgui.TreeNodeFlags_.none):
        imgui.text("Mouse:")
        imgui.bullet_text("Drag: Rotate camera")
        imgui.bullet_text("Scroll: Zoom")
        imgui.text("Keyboard:")
        imgui.bullet_text("WASD/Arrows: Rotate")
        imgui.bullet_text("Q/E or -/+: Zoom")
        imgui.bullet_text("Space: Toggle animation")
        imgui.bullet_text("R: Reset camera")
        imgui.bullet_text("Escape: Quit")

    imgui.separator()
    if imgui.button("Quit"):
        quit_requested = True

    imgui.end()
    return quit_requested
