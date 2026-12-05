#vertex
#version 410 core

layout(location = 0) in vec2 pos;

void main()
{
    gl_Position = vec4(pos, 0.0, 1.0);
}

#fragment
#version 410 core

// fragment-shader version of se_compute_mix.glsl, for contexts without compute shaders (macOS, GL 4.1).
// original and filtered are read; the result goes to a third framebuffer.
uniform sampler2D original;
uniform sampler2D filtered;
uniform float strength;

out vec4 fragmentColor;

void main()
{
    float original_weight = min(1.0 - strength, 1.0);
    float filtered_weight = strength;
    if (strength == 2)
    {
        original_weight = 1;
        filtered_weight = 1;
    }
    if (strength == -2)
    {
        original_weight = 1;
        filtered_weight = -1;
    }
    ivec2 pc = ivec2(gl_FragCoord.xy);
    fragmentColor = texelFetch(original, pc, 0) * original_weight + texelFetch(filtered, pc, 0) * filtered_weight;
}
