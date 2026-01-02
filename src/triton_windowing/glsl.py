# SPDX-License-Identifier: CC0-1.0
from __future__ import annotations

VERT_SRC = r"""
#version 430 core

const vec2 V[3] = vec2[](
    vec2(-1.0, -1.0),
    vec2( 3.0, -1.0),
    vec2(-1.0,  3.0)
);

void main() {
    gl_Position = vec4(V[gl_VertexID], 0.0, 1.0);
}
"""

FRAG_SRC = r"""
#version 430 core

layout(location=0) out vec4 outColor;

uniform ivec2 uSize;

layout(std430, binding=0) buffer Pixels {
    uint pix[];
};

void main() {
    int x = int(gl_FragCoord.x);
    int y = int(gl_FragCoord.y);
    if (x < 0 || y < 0 || x >= uSize.x || y >= uSize.y) {
        outColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    int idx = y * uSize.x + x;
    outColor = unpackUnorm4x8(pix[idx]);
}
"""
