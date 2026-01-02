# SPDX-License-Identifier: CC0-1.0
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass
class RayParams:
    width: int
    height: int
    inv_w: float
    inv_h: float
    aspect: float
    tan_half_fov: float
    ro_x: float
    ro_y: float
    ro_z: float
    fw_x: float
    fw_y: float
    fw_z: float
    rt_x: float
    rt_y: float
    rt_z: float
    up_x: float
    up_y: float
    up_z: float


@dataclass
class SphereParams:
    cx: float
    cy: float
    cz: float
    radius: float
    r: float
    g: float
    b: float
    light_x: float
    light_y: float
    light_z: float
    ambient: float
    spec_pow: float
    enabled: bool


@lru_cache(maxsize=1)
def _get_kernels():
    import triton
    import triton.language as tl

    @triton.jit  # type: ignore[misc]
    def bg_kernel(
        out_ptr,
        t,  # tl.float32
        inv_w,  # tl.float32
        inv_h,  # tl.float32
        bg_r,  # tl.float32
        bg_g,  # tl.float32
        bg_b,  # tl.float32
        W: tl.constexpr,
        N: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N

        x = offs % W
        y = offs // W
        xf = (x.to(tl.float32) + 0.5) * inv_w
        yf = (y.to(tl.float32) + 0.5) * inv_h

        u = xf * 2.0 - 1.0
        v = 1.0 - (yf * 2.0)

        # Animated gradient from bottom to top
        sky = 0.5 * (v + 1.0)
        grad = 0.7 + 0.3 * sky
        r = bg_r * grad
        g = bg_g * grad
        b = bg_b * grad

        # Animated wave bands
        band = 0.5 + 0.5 * tl.sin((u * 3.0 + t * 0.5) * 6.2831853)
        r = r + 0.03 * band
        g = g + 0.02 * band
        b = b + 0.01 * band

        r8 = tl.minimum(tl.maximum(r * 255.0, 0.0), 255.0).to(tl.int32)
        g8 = tl.minimum(tl.maximum(g * 255.0, 0.0), 255.0).to(tl.int32)
        b8 = tl.minimum(tl.maximum(b * 255.0, 0.0), 255.0).to(tl.int32)
        a8 = tl.full([BLOCK], 255, tl.int32)
        packed = r8 | (g8 << 8) | (b8 << 16) | (a8 << 24)
        tl.store(out_ptr + offs, packed, mask=mask)

    @triton.jit  # type: ignore[misc]
    def sphere_kernel(
        out_ptr,
        inv_w,  # tl.float32
        inv_h,  # tl.float32
        aspect,  # tl.float32
        tan_half_fov,  # tl.float32
        ro_x,  # tl.float32
        ro_y,  # tl.float32
        ro_z,  # tl.float32
        fw_x,  # tl.float32
        fw_y,  # tl.float32
        fw_z,  # tl.float32
        rt_x,  # tl.float32
        rt_y,  # tl.float32
        rt_z,  # tl.float32
        up_x,  # tl.float32
        up_y,  # tl.float32
        up_z,  # tl.float32
        sph_x,  # tl.float32
        sph_y,  # tl.float32
        sph_z,  # tl.float32
        sph_r,  # tl.float32
        col_r,  # tl.float32
        col_g,  # tl.float32
        col_b,  # tl.float32
        lx,  # tl.float32
        ly,  # tl.float32
        lz,  # tl.float32
        ambient,  # tl.float32
        spec_pow,  # tl.float32
        W: tl.constexpr,
        N: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N

        x = offs % W
        y = offs // W
        xf = (x.to(tl.float32) + 0.5) * inv_w
        yf = (y.to(tl.float32) + 0.5) * inv_h

        ndc_x = xf * 2.0 - 1.0
        ndc_y = 1.0 - (yf * 2.0)

        u = ndc_x * aspect * tan_half_fov
        v = ndc_y * tan_half_fov

        rd_x = fw_x + u * rt_x + v * up_x
        rd_y = fw_y + u * rt_y + v * up_y
        rd_z = fw_z + u * rt_z + v * up_z
        inv_len = tl.math.rsqrt(rd_x * rd_x + rd_y * rd_y + rd_z * rd_z + 1e-20)
        rd_x *= inv_len
        rd_y *= inv_len
        rd_z *= inv_len

        oc_x = ro_x - sph_x
        oc_y = ro_y - sph_y
        oc_z = ro_z - sph_z

        b = oc_x * rd_x + oc_y * rd_y + oc_z * rd_z
        c = oc_x * oc_x + oc_y * oc_y + oc_z * oc_z - sph_r * sph_r
        disc = b * b - c

        hit = disc > 0.0
        sqrt_disc = tl.math.sqrt(tl.maximum(disc, 0.0))
        t0 = -b - sqrt_disc
        hit = hit & (t0 > 0.0)

        p_x = ro_x + t0 * rd_x
        p_y = ro_y + t0 * rd_y
        p_z = ro_z + t0 * rd_z

        n_x = p_x - sph_x
        n_y = p_y - sph_y
        n_z = p_z - sph_z
        inv_n = tl.math.rsqrt(n_x * n_x + n_y * n_y + n_z * n_z + 1e-20)
        n_x *= inv_n
        n_y *= inv_n
        n_z *= inv_n

        ndotl = tl.maximum(n_x * lx + n_y * ly + n_z * lz, 0.0)

        h_x = lx - rd_x
        h_y = ly - rd_y
        h_z = lz - rd_z
        inv_h = tl.math.rsqrt(h_x * h_x + h_y * h_y + h_z * h_z + 1e-20)
        h_x *= inv_h
        h_y *= inv_h
        h_z *= inv_h
        ndoth = tl.maximum(n_x * h_x + n_y * h_y + n_z * h_z, 0.0)
        ndoth_safe = tl.maximum(ndoth, 1e-10)
        spec = tl.math.exp2(tl.math.log2(ndoth_safe) * spec_pow)

        # Better lighting: higher ambient, diffuse adds on top
        diffuse = ambient + (1.0 - ambient) * ndotl
        rr = tl.minimum(col_r * diffuse + spec * 0.5, 1.0)
        gg = tl.minimum(col_g * diffuse + spec * 0.5, 1.0)
        bb = tl.minimum(col_b * diffuse + spec * 0.5, 1.0)

        r8 = tl.minimum(tl.maximum(rr * 255.0, 0.0), 255.0).to(tl.int32)
        g8 = tl.minimum(tl.maximum(gg * 255.0, 0.0), 255.0).to(tl.int32)
        b8 = tl.minimum(tl.maximum(bb * 255.0, 0.0), 255.0).to(tl.int32)
        a8 = tl.full([BLOCK], 255, tl.int32)
        packed = r8 | (g8 << 8) | (b8 << 16) | (a8 << 24)
        tl.store(out_ptr + offs, packed, mask=mask & hit)

    return bg_kernel, sphere_kernel


def launch_background(
    out_i32,
    width: int,
    height: int,
    t: float,
    bg_color: tuple[float, float, float] = (0.4, 0.5, 0.8),
    block: int = 1024,
) -> None:
    import triton

    bg_kernel, _ = _get_kernels()
    out_i32 = out_i32.view(-1)
    n = int(width) * int(height)
    grid = (triton.cdiv(n, block),)
    bg_kernel[grid](
        out_i32,
        t=float(t),
        inv_w=1.0 / float(width),
        inv_h=1.0 / float(height),
        bg_r=float(bg_color[0]),
        bg_g=float(bg_color[1]),
        bg_b=float(bg_color[2]),
        W=int(width),
        N=int(n),
        BLOCK=block,
        num_warps=4,  # type: ignore[call-arg]
    )


def launch_sphere(out_i32, ray: RayParams, sph: SphereParams, block: int = 1024) -> None:
    if not sph.enabled:
        return
    import triton

    _, sphere_kernel = _get_kernels()
    out_i32 = out_i32.view(-1)
    n = int(ray.width) * int(ray.height)
    grid = (triton.cdiv(n, block),)
    sphere_kernel[grid](
        out_i32,
        inv_w=float(ray.inv_w),
        inv_h=float(ray.inv_h),
        aspect=float(ray.aspect),
        tan_half_fov=float(ray.tan_half_fov),
        ro_x=float(ray.ro_x),
        ro_y=float(ray.ro_y),
        ro_z=float(ray.ro_z),
        fw_x=float(ray.fw_x),
        fw_y=float(ray.fw_y),
        fw_z=float(ray.fw_z),
        rt_x=float(ray.rt_x),
        rt_y=float(ray.rt_y),
        rt_z=float(ray.rt_z),
        up_x=float(ray.up_x),
        up_y=float(ray.up_y),
        up_z=float(ray.up_z),
        sph_x=float(sph.cx),
        sph_y=float(sph.cy),
        sph_z=float(sph.cz),
        sph_r=float(sph.radius),
        col_r=float(sph.r),
        col_g=float(sph.g),
        col_b=float(sph.b),
        lx=float(sph.light_x),
        ly=float(sph.light_y),
        lz=float(sph.light_z),
        ambient=float(sph.ambient),
        spec_pow=float(sph.spec_pow),
        W=int(ray.width),
        N=int(n),
        BLOCK=block,
        num_warps=4,  # type: ignore[call-arg]
    )
