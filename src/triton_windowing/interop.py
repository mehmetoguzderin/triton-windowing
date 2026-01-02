# SPDX-License-Identifier: CC0-1.0
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any


class CUDARuntimeError(RuntimeError):
    pass


def _as_int(x: Any) -> int:
    try:
        return int(x)
    except Exception:
        v = getattr(x, "value", None)
        return int(v) if v is not None else int(str(x))


def _check_cudart(result: Any, *, msg: str | None = None) -> Any:
    if isinstance(result, tuple):
        err = result[0]
        rest = result[1:]
    else:
        err = result
        rest = ()
    if _as_int(err) != 0:
        raise CUDARuntimeError(f"{msg or 'CUDA Runtime error'}: {err!r}")
    if not rest:
        return None
    if len(rest) == 1:
        return rest[0]
    return rest


def pick_cuda_device_for_current_gl_context(prefer: int | None = None) -> int | None:
    if prefer is not None:
        return int(prefer)
    try:
        from cuda.bindings import runtime as cudart  # type: ignore
    except Exception:
        return None

    try:
        max_count = 16
        out = cudart.cudaGLGetDevices(max_count, cudart.cudaGLDeviceList.cudaGLDeviceListAll)
        res = _check_cudart(out, msg="cudaGLGetDevices failed")
        if res is None:
            return None
        if isinstance(res, tuple) and len(res) == 2:
            a, b = res
            if isinstance(a, (list, tuple)):
                devs, count = a, b
            else:
                count, devs = a, b
        else:
            return None
        count_i = int(count)
        if count_i <= 0:
            return None
        try:
            return int(devs[0])
        except Exception:
            return None
    except Exception:
        return None


def enable_peer_access(a: int, b: int) -> bool:
    try:
        from cuda.bindings import runtime as cudart  # type: ignore
    except Exception:
        return False

    def can(src: int, dst: int) -> bool:
        _check_cudart(cudart.cudaSetDevice(int(src)))
        v = _check_cudart(cudart.cudaDeviceCanAccessPeer(int(src), int(dst)))
        return bool(int(v))

    def enable(src: int, dst: int) -> bool:
        _check_cudart(cudart.cudaSetDevice(int(src)))
        out = cudart.cudaDeviceEnablePeerAccess(int(dst), 0)
        try:
            _check_cudart(out)
            return True
        except CUDARuntimeError as e:
            return "cudaErrorPeerAccessAlreadyEnabled" in str(e)

    try:
        if not (can(a, b) and can(b, a)):
            return False
        ok1 = enable(a, b)
        ok2 = enable(b, a)
        return ok1 and ok2
    except Exception:
        return False


def cuda_memcpy_d2d_async(
    dst_ptr: int, src_ptr: int, nbytes: int, stream: int, device: int | None = None
) -> None:
    from cuda.bindings import runtime as cudart  # type: ignore

    if device is not None:
        _check_cudart(cudart.cudaSetDevice(int(device)))
    _check_cudart(
        cudart.cudaMemcpyAsync(
            ctypes.c_void_p(int(dst_ptr)),
            ctypes.c_void_p(int(src_ptr)),
            int(nbytes),
            cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice,
            int(stream),
        )
    )


def cuda_memcpy_peer_async(
    dst_ptr: int,
    dst_dev: int,
    src_ptr: int,
    src_dev: int,
    nbytes: int,
    stream: int,
) -> None:
    from cuda.bindings import runtime as cudart  # type: ignore

    _check_cudart(cudart.cudaSetDevice(int(dst_dev)))
    if hasattr(cudart, "cudaMemcpyPeerAsync"):
        _check_cudart(
            cudart.cudaMemcpyPeerAsync(
                ctypes.c_void_p(int(dst_ptr)),
                int(dst_dev),
                ctypes.c_void_p(int(src_ptr)),
                int(src_dev),
                int(nbytes),
                int(stream),
            )
        )
        return
    _check_cudart(
        cudart.cudaMemcpyAsync(
            ctypes.c_void_p(int(dst_ptr)),
            ctypes.c_void_p(int(src_ptr)),
            int(nbytes),
            cudart.cudaMemcpyKind.cudaMemcpyDefault,
            int(stream),
        )
    )


@dataclass
class CudaGLBuffer:
    gl_buffer: int
    nbytes: int
    device: int
    write_discard: bool = True

    _resource: Any = None
    _mapped_ptr: int = 0
    _mapped_size: int = 0
    _mapped: bool = False

    def register(self) -> None:
        from cuda.bindings import runtime as cudart  # type: ignore

        _check_cudart(cudart.cudaSetDevice(int(self.device)))
        flags = (
            cudart.cudaGraphicsRegisterFlags.cudaGraphicsRegisterFlagsWriteDiscard
            if self.write_discard
            else cudart.cudaGraphicsRegisterFlags.cudaGraphicsRegisterFlagsNone
        )
        self._resource = _check_cudart(
            cudart.cudaGraphicsGLRegisterBuffer(int(self.gl_buffer), flags),
            msg="cudaGraphicsGLRegisterBuffer failed",
        )

    def map(self, stream: int = 0) -> None:
        from cuda.bindings import runtime as cudart  # type: ignore

        if self._resource is None:
            self.register()
        if self._mapped:
            return
        _check_cudart(cudart.cudaSetDevice(int(self.device)))
        _check_cudart(cudart.cudaGraphicsMapResources(1, [self._resource], int(stream)))
        ptr, size = _check_cudart(cudart.cudaGraphicsResourceGetMappedPointer(self._resource))
        self._mapped_ptr = int(ptr)
        self._mapped_size = int(size)
        self._mapped = True

    def unmap(self, stream: int = 0) -> None:
        from cuda.bindings import runtime as cudart  # type: ignore

        if not self._mapped:
            return
        _check_cudart(cudart.cudaSetDevice(int(self.device)))
        _check_cudart(cudart.cudaGraphicsUnmapResources(1, [self._resource], int(stream)))
        self._mapped_ptr = 0
        self._mapped_size = 0
        self._mapped = False

    def close(self) -> None:
        from cuda.bindings import runtime as cudart  # type: ignore

        try:
            if self._mapped:
                self.unmap(0)
        finally:
            if self._resource is not None:
                _check_cudart(cudart.cudaSetDevice(int(self.device)))
                _check_cudart(cudart.cudaGraphicsUnregisterResource(self._resource))
                self._resource = None

    @property
    def mapped_ptr(self) -> int:
        if not self._mapped:
            raise RuntimeError("CudaGLBuffer is not mapped")
        return int(self._mapped_ptr)

    @property
    def mapped_size(self) -> int:
        if not self._mapped:
            raise RuntimeError("CudaGLBuffer is not mapped")
        return int(self._mapped_size)

    def torch_view_int32_1d(self, nelems: int):
        if not self._mapped:
            raise RuntimeError("CudaGLBuffer is not mapped")
        import cupy as cp  # type: ignore
        import torch

        nbytes_needed = int(nelems) * int(cp.dtype(cp.int32).itemsize)
        if self._mapped_size < nbytes_needed:
            raise RuntimeError(
                f"Mapped size too small: mapped={self._mapped_size} need={nbytes_needed}"
            )

        with cp.cuda.Device(int(self.device)):
            mem = cp.cuda.UnownedMemory(int(self._mapped_ptr), nbytes_needed, owner=self)
            mp = cp.cuda.MemoryPointer(mem, 0)
            arr = cp.ndarray(shape=(int(nelems),), dtype=cp.int32, memptr=mp)
            return torch.from_dlpack(arr)  # type: ignore[attr-defined]
