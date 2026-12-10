#vertex
#version 410 core

layout(location = 0) in vec2 pos;

void main()
{
    gl_Position = vec4(pos, 0.0, 1.0);
}

#fragment
#version 410 core

// fragment-shader version of se_compute_kernel_filter.glsl, for contexts without compute shaders (macOS, GL 4.1).
// Render a full-screen quad into a framebuffer the size of src: one separable 1D pass per call.
const int M = 16;
const int N = 2 * M + 1;

uniform sampler2D src;
uniform float weights[N];
uniform int direction;

out vec4 fragmentColor;

void main()
{
    ivec2 pc = ivec2(gl_FragCoord.xy);
    ivec2 size = textureSize(src, 0);
    vec4 pxv = vec4(0.0);
    for (int i = 0; i < N; i++)
    {
        ivec2 q = (direction == 0) ? ivec2(pc.x - M + i, pc.y) : ivec2(pc.x, pc.y - M + i);
        if (q.x < 0 || q.y < 0 || q.x >= size.x || q.y >= size.y)
        {
            continue;   // outside the image reads as zero, as imageLoad does
        }
        pxv += weights[i] * texelFetch(src, q, 0);
    }
    fragmentColor = pxv;
}
