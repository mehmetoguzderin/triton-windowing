# SPDX-License-Identifier: CC0-1.0
from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from typing import Any

from OpenGL import GL
from OpenGL.GL import shaders

from .glsl import FRAG_SRC, VERT_SRC
from .interop import (
    CudaGLBuffer,
    cuda_memcpy_d2d_async,
    cuda_memcpy_peer_async,
    enable_peer_access,
    pick_cuda_device_for_current_gl_context,
)
from .kernels import RayParams, SphereParams, launch_background, launch_sphere


def _gl_info() -> str:
    def s(x: Any) -> str:
        v = GL.glGetString(x)
        return v.decode("utf-8", errors="replace") if v else ""

    return f"Vendor: {s(GL.GL_VENDOR)}\nRenderer: {s(GL.GL_RENDERER)}\nVersion: {s(GL.GL_VERSION)}"


def _create_shader_program() -> int:
    vs = shaders.compileShader(VERT_SRC, GL.GL_VERTEX_SHADER)
    fs = shaders.compileShader(FRAG_SRC, GL.GL_FRAGMENT_SHADER)
    return int(shaders.compileProgram(vs, fs))


def _create_ssbo(nbytes: int) -> int:
    ssbo = GL.glGenBuffers(1)
    GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, ssbo)
    GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, nbytes, None, GL.GL_DYNAMIC_DRAW)
    GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
    return int(ssbo)


@dataclass
class Renderer:
    width: int
    height: int

    program: int = 0
    vao: int = 0
    ssbo: tuple[int, int] = (0, 0)
    u_size_loc: int = -1

    front: int = 0
    t: float = 0.0
    frame_ready: bool = False

    mode: str = "uninitialized"
    gl_device: int | None = None
    compute_device: int | None = None

    cuda_buf: tuple[CudaGLBuffer | None, CudaGLBuffer | None] = (None, None)
    compute_buf: tuple[Any | None, Any | None] = (None, None)
    host_buf: tuple[Any | None, Any | None] = (None, None)

    compute_stream: Any | None = None
    gl_stream: Any | None = None
    compute_event: Any | None = None
    pending_upload: int = -1  # Buffer index waiting for GPU->host copy to complete

    sphere_center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    sphere_radius: float = 0.5
    sphere_color: tuple[float, float, float] = (1.0, 0.2, 0.1)
    sphere_enabled: bool = True

    background_color: tuple[float, float, float] = (0.5, 0.6, 0.95)

    light_dir: tuple[float, float, float] = (0.57735, 0.57735, 0.57735)
    ambient: float = 0.25
    spec_pow: float = 32.0

    cam_yaw: float = 0.0
    cam_pitch: float = 0.3
    cam_dist: float = 3.0
    cam_fov: float = 60.0

    animate: bool = True

    def init_gl(self) -> None:
        from rich import print as rprint

        rprint(f"[bold cyan]OpenGL Info:[/]\n{_gl_info()}")

        self.program = _create_shader_program()
        self.u_size_loc = GL.glGetUniformLocation(self.program, "uSize")
        self.vao = int(GL.glGenVertexArrays(1))

        nbytes = self.width * self.height * 4
        self.ssbo = (_create_ssbo(nbytes), _create_ssbo(nbytes))

    def init_cuda(
        self,
        prefer_gl_device: int | None = None,
        compute_device: int | None = None,
        enable_wip: bool = False,
    ) -> None:
        from rich import print as rprint

        try:
            import torch
        except Exception as e:
            rprint(f"[bold red]Torch not available:[/] {e!r}")
            self.mode = "no_torch"
            return

        if not torch.cuda.is_available():
            rprint("[bold red]Torch CUDA not available[/]")
            self.mode = "no_cuda"
            return

        # Only attempt CUDA-GL interop if --enable-wip is set
        gl_dev = pick_cuda_device_for_current_gl_context(prefer_gl_device) if enable_wip else None
        self.gl_device = gl_dev

        if compute_device is None:
            self.compute_device = gl_dev if gl_dev is not None else int(torch.cuda.current_device())
        else:
            self.compute_device = int(compute_device)

        torch.cuda.set_device(int(self.compute_device))

        with torch.cuda.device(int(self.compute_device)):
            self.compute_stream = torch.cuda.Stream()
            self.compute_event = torch.cuda.Event(enable_timing=False, blocking=False)

        interop_ok = False
        if gl_dev is not None:
            try:
                nbytes = self.width * self.height * 4
                self.cuda_buf = (
                    CudaGLBuffer(self.ssbo[0], nbytes, device=int(gl_dev)),
                    CudaGLBuffer(self.ssbo[1], nbytes, device=int(gl_dev)),
                )
                for b in self.cuda_buf:
                    b.register()
                interop_ok = True
            except Exception as e:
                rprint(f"[yellow]CUDA-OpenGL interop disabled:[/] {e!r}")
                self.cuda_buf = (None, None)
                interop_ok = False

        if interop_ok and gl_dev is not None:
            if int(self.compute_device) == int(gl_dev):
                self.gl_stream = self.compute_stream
                try:
                    import cupy  # type: ignore  # noqa: F401

                    self.mode = "zero_copy"
                except Exception:
                    self.mode = "device_copy"
            else:
                with torch.cuda.device(int(gl_dev)):
                    self.gl_stream = torch.cuda.Stream()
                peer_ok = enable_peer_access(int(self.compute_device), int(gl_dev))
                self.mode = "peer_copy" if peer_ok else "host_copy"
        else:
            self.mode = "host_copy"

        n = int(self.width) * int(self.height)
        with torch.cuda.device(int(self.compute_device)):
            self.compute_buf = (
                torch.empty((n,), dtype=torch.int32, device="cuda"),
                torch.empty((n,), dtype=torch.int32, device="cuda"),
            )

        if self.mode == "host_copy":
            self._ensure_host_buffers()

        rprint(
            f"[bold green]Mode:[/] {self.mode} "
            f"| GL CUDA: {self.gl_device} | Compute: {self.compute_device}"
        )

    def _ensure_host_buffers(self) -> None:
        if self.host_buf[0] is not None:
            return
        import torch

        n = int(self.width) * int(self.height)
        self.host_buf = (
            torch.empty((n,), dtype=torch.int32, device="cpu", pin_memory=True),
            torch.empty((n,), dtype=torch.int32, device="cpu", pin_memory=True),
        )

    def _fallback_host_copy(self, err: Exception) -> None:
        from rich import print as rprint

        if self.mode != "host_copy":
            rprint(f"[yellow]Falling back to host_copy:[/] {err!r}")
        self.mode = "host_copy"
        self._ensure_host_buffers()

    def _camera_rays(self) -> RayParams:
        yaw = self.cam_yaw
        pitch = self.cam_pitch
        dist = self.cam_dist
        fov_deg = self.cam_fov

        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)

        ro_x = dist * sy * cp
        ro_y = dist * sp
        ro_z = dist * cy * cp

        tgt = self.sphere_center
        fw_x = tgt[0] - ro_x
        fw_y = tgt[1] - ro_y
        fw_z = tgt[2] - ro_z
        inv = 1.0 / math.sqrt(fw_x * fw_x + fw_y * fw_y + fw_z * fw_z + 1e-20)
        fw_x *= inv
        fw_y *= inv
        fw_z *= inv

        rt_x = -fw_z
        rt_y = 0.0
        rt_z = fw_x
        inv = 1.0 / math.sqrt(rt_x * rt_x + rt_y * rt_y + rt_z * rt_z + 1e-20)
        rt_x *= inv
        rt_y *= inv
        rt_z *= inv

        up_x = rt_y * fw_z - rt_z * fw_y
        up_y = rt_z * fw_x - rt_x * fw_z
        up_z = rt_x * fw_y - rt_y * fw_x

        aspect = self.width / self.height
        tan_half_fov = math.tan(math.radians(fov_deg) / 2.0)

        return RayParams(
            width=self.width,
            height=self.height,
            inv_w=1.0 / self.width,
            inv_h=1.0 / self.height,
            aspect=aspect,
            tan_half_fov=tan_half_fov,
            ro_x=ro_x,
            ro_y=ro_y,
            ro_z=ro_z,
            fw_x=fw_x,
            fw_y=fw_y,
            fw_z=fw_z,
            rt_x=rt_x,
            rt_y=rt_y,
            rt_z=rt_z,
            up_x=up_x,
            up_y=up_y,
            up_z=up_z,
        )

    def _sphere_params(self) -> SphereParams:
        lx, ly, lz = self.light_dir
        inv = 1.0 / math.sqrt(lx * lx + ly * ly + lz * lz + 1e-20)
        return SphereParams(
            cx=self.sphere_center[0],
            cy=self.sphere_center[1],
            cz=self.sphere_center[2],
            radius=self.sphere_radius,
            r=self.sphere_color[0],
            g=self.sphere_color[1],
            b=self.sphere_color[2],
            light_x=lx * inv,
            light_y=ly * inv,
            light_z=lz * inv,
            ambient=self.ambient,
            spec_pow=self.spec_pow,
            enabled=self.sphere_enabled,
        )

    def _draw(self, idx: int) -> None:
        GL.glViewport(0, 0, self.width, self.height)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT)
        GL.glUseProgram(self.program)
        GL.glUniform2i(self.u_size_loc, self.width, self.height)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, int(self.ssbo[idx]))
        GL.glBindVertexArray(self.vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
        GL.glBindVertexArray(0)

    def _gl_stream_handle(self) -> int:
        if self.gl_stream is None:
            return 0
        try:
            return int(self.gl_stream.cuda_stream)
        except Exception:
            return 0

    def _produce(self, idx: int) -> None:
        if self.mode in {"no_torch", "no_cuda"}:
            return

        import torch

        ray = self._camera_rays()
        sph = self._sphere_params()
        nelems = int(self.width) * int(self.height)
        nbytes = nelems * 4
        stream = self._gl_stream_handle()

        try:
            if self.mode == "zero_copy":
                buf = self.cuda_buf[idx]
                if buf is None or self.gl_device is None or self.gl_stream is None:
                    raise RuntimeError("zero_copy unavailable")
                buf.map(stream)
                try:
                    try:
                        out = buf.torch_view_int32_1d(nelems)
                    except Exception as e:
                        self.mode = "device_copy"
                        raise e
                    with torch.cuda.device(int(self.gl_device)), torch.cuda.stream(self.gl_stream):
                        launch_background(
                            out, self.width, self.height, self.t, self.background_color
                        )
                        launch_sphere(out, ray, sph)
                finally:
                    buf.unmap(stream)
                return

            if self.mode in {"device_copy", "peer_copy"}:
                out = self.compute_buf[idx]
                buf = self.cuda_buf[idx]
                if out is None or self.compute_stream is None or self.compute_event is None:
                    raise RuntimeError("compute buffers not initialized")
                assert self.compute_device is not None
                with (
                    torch.cuda.device(self.compute_device),
                    torch.cuda.stream(self.compute_stream),
                ):
                    launch_background(out, self.width, self.height, self.t, self.background_color)
                    launch_sphere(out, ray, sph)
                    self.compute_event.record(self.compute_stream)

                if buf is None or self.gl_stream is None:
                    raise RuntimeError("CUDA-OpenGL interop not available")

                buf.map(stream)
                try:
                    if self.compute_device != self.gl_device:
                        self.compute_event.wait(self.gl_stream)
                    src_ptr = int(out.data_ptr())
                    dst_ptr = int(buf.mapped_ptr)
                    assert self.gl_device is not None
                    if self.compute_device == self.gl_device:
                        cuda_memcpy_d2d_async(
                            dst_ptr, src_ptr, nbytes, stream, device=self.gl_device
                        )
                    else:
                        cuda_memcpy_peer_async(
                            dst_ptr,
                            self.gl_device,
                            src_ptr,
                            self.compute_device,
                            nbytes,
                            stream,
                        )
                finally:
                    buf.unmap(stream)
                return

            if self.mode == "host_copy":
                out = self.compute_buf[idx]
                host = self.host_buf[idx]
                if out is None or self.compute_stream is None or self.compute_event is None:
                    raise RuntimeError("compute buffers not initialized")
                if host is None:
                    self._ensure_host_buffers()
                    host = self.host_buf[idx]
                if host is None:
                    raise RuntimeError("host buffers not initialized")
                assert self.compute_device is not None

                with (
                    torch.cuda.device(self.compute_device),
                    torch.cuda.stream(self.compute_stream),
                ):
                    launch_background(out, self.width, self.height, self.t, self.background_color)
                    launch_sphere(out, ray, sph)
                    host.copy_(out, non_blocking=True)
                    self.compute_event.record(self.compute_stream)

                # Mark this buffer as pending upload - don't block here
                self.pending_upload = idx
                return

        except Exception as e:
            if self.mode != "host_copy":
                self._fallback_host_copy(e)
                self._produce(idx)

    def _complete_pending_upload(self) -> None:
        """Complete any pending host_copy upload by syncing and uploading to GL."""
        if self.pending_upload < 0:
            return
        if self.mode != "host_copy":
            self.pending_upload = -1
            return

        idx = self.pending_upload
        host = self.host_buf[idx]
        if host is None or self.compute_event is None:
            self.pending_upload = -1
            return

        nbytes = int(self.width) * int(self.height) * 4

        # Wait for GPU->host copy to complete (only if not already done)
        if not self.compute_event.query():
            self.compute_event.synchronize()

        # Upload to OpenGL
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, int(self.ssbo[idx]))
        GL.glBufferSubData(
            GL.GL_SHADER_STORAGE_BUFFER,
            0,
            int(nbytes),
            ctypes.c_void_p(int(host.data_ptr())),
        )
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)

        self.pending_upload = -1

    def render_frame(self, dt: float) -> None:
        if self.animate:
            self.t += dt

        # Bootstrap: produce both buffers synchronously so we have valid data to draw
        if not self.frame_ready:
            self._produce(0)
            self._complete_pending_upload()
            self._produce(1)
            self._complete_pending_upload()
            self.front = 0
            self.frame_ready = True

        # Draw the front buffer (already computed and uploaded)
        self._draw(self.front)

        # Swap buffers - new front is what was back
        back = 1 - self.front
        self.front = back

        # Complete any pending upload for the now-front buffer (which we'll draw next frame)
        if self.pending_upload == self.front:
            self._complete_pending_upload()

        # Start producing the new back buffer asynchronously
        # This overlaps with the GL draw that's happening
        self._produce(1 - self.front)

    def resize(self, width: int, height: int) -> None:
        if width == self.width and height == self.height:
            return
        if width <= 0 or height <= 0:
            return

        self.width = width
        self.height = height
        self.frame_ready = False

        # Recreate SSBOs
        for ssbo in self.ssbo:
            if ssbo:
                GL.glDeleteBuffers(1, [ssbo])
        nbytes = self.width * self.height * 4
        self.ssbo = (_create_ssbo(nbytes), _create_ssbo(nbytes))

        # Close old CUDA-GL interop buffers
        for buf in self.cuda_buf:
            if buf is not None:
                try:
                    buf.close()
                except Exception:
                    pass
        self.cuda_buf = (None, None)

        # Recreate CUDA-GL interop buffers if we have a GL device
        if self.gl_device is not None and self.mode in {"zero_copy", "device_copy", "peer_copy"}:
            try:
                nbytes = self.width * self.height * 4
                self.cuda_buf = (
                    CudaGLBuffer(self.ssbo[0], nbytes, device=self.gl_device),
                    CudaGLBuffer(self.ssbo[1], nbytes, device=self.gl_device),
                )
                for b in self.cuda_buf:
                    b.register()
            except Exception:
                self.cuda_buf = (None, None)

        # Recreate compute buffers
        if self.compute_device is not None:
            import torch

            n = self.width * self.height
            self.compute_buf = (
                torch.empty((n,), dtype=torch.int32, device=f"cuda:{self.compute_device}"),
                torch.empty((n,), dtype=torch.int32, device=f"cuda:{self.compute_device}"),
            )

        # Recreate host buffers
        self.host_buf = (None, None)
        if self.mode == "host_copy":
            self._ensure_host_buffers()

    def close(self) -> None:
        for buf in self.cuda_buf:
            if buf is not None:
                try:
                    buf.close()
                except Exception:
                    pass
        for ssbo in self.ssbo:
            if ssbo:
                GL.glDeleteBuffers(1, [ssbo])
        if self.vao:
            GL.glDeleteVertexArrays(1, [self.vao])
        if self.program:
            GL.glDeleteProgram(self.program)
