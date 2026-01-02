# SPDX-License-Identifier: CC0-1.0
from __future__ import annotations

import argparse
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .renderer import Renderer


_renderer: Renderer | None = None
_quit_requested: bool = False


def _gui_function() -> None:
    global _quit_requested
    if _renderer is not None:
        from .imgui_layer import draw_imgui_panel, handle_input

        if handle_input(_renderer):
            _quit_requested = True
        if draw_imgui_panel(_renderer):
            _quit_requested = True


def main() -> int:
    global _renderer, _quit_requested

    parser = argparse.ArgumentParser(description="Triton windowing demo")
    parser.add_argument("--width", type=int, default=1280, help="Window width")
    parser.add_argument("--height", type=int, default=720, help="Window height")
    parser.add_argument("--buffering", type=int, default=1, help="Buffering (0 or 1)")
    parser.add_argument(
        "--compute-device",
        type=int,
        default=-1,
        help="Torch/Triton CUDA device ordinal (-1 = auto)",
    )
    parser.add_argument(
        "--gl-device",
        type=int,
        default=-1,
        help="CUDA device ordinal to try for OpenGL interop (-1 = auto)",
    )
    parser.add_argument(
        "--enable-wip",
        action="store_true",
        help="Enable experimental CUDA-GL interop modes (zero_copy, device_copy, peer_copy)",
    )
    args = parser.parse_args()

    from imgui_bundle import hello_imgui  # type: ignore[import-not-found]
    from rich import print as rprint

    from .renderer import Renderer

    rprint(f"[bold green]Starting triton-windowing[/] ({args.width}x{args.height})")

    runner_params = hello_imgui.RunnerParams()
    runner_params.app_window_params.window_title = "triton-windowing"
    runner_params.app_window_params.window_geometry.size = (args.width, args.height)
    runner_params.fps_idling.enable_idling = False
    runner_params.imgui_window_params.default_imgui_window_type = (
        hello_imgui.DefaultImGuiWindowType.no_default_window
    )

    _renderer = Renderer(width=args.width, height=args.height)

    def post_init() -> None:
        if _renderer is None:
            return
        _renderer.init_gl()
        try:
            import glfw  # type: ignore

            glfw.swap_interval(int(args.buffering))
        except Exception:
            pass
        _renderer.init_cuda(
            prefer_gl_device=None if args.gl_device < 0 else int(args.gl_device),
            compute_device=None if args.compute_device < 0 else int(args.compute_device),
            enable_wip=args.enable_wip,
        )

    def custom_background() -> None:
        if _renderer is None:
            return
        if _quit_requested:
            hello_imgui.get_runner_params().app_shall_exit = True
            return

        # Handle window resize - get framebuffer size from imgui
        from imgui_bundle import imgui

        io = imgui.get_io()
        fb_width = int(io.display_size.x * io.display_framebuffer_scale.x)
        fb_height = int(io.display_size.y * io.display_framebuffer_scale.y)
        if fb_width > 0 and fb_height > 0:
            _renderer.resize(fb_width, fb_height)

        _renderer.render_frame(io.delta_time)

    def before_exit() -> None:
        if _renderer is not None:
            _renderer.close()

    runner_params.callbacks.post_init = post_init
    runner_params.callbacks.custom_background = custom_background
    runner_params.callbacks.before_exit = before_exit
    runner_params.callbacks.show_gui = _gui_function

    hello_imgui.run(runner_params)

    rprint("[bold green]Done[/]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
