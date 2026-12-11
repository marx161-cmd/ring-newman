void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord / iResolution.xy;
    vec3 acc = vec3(0.0); float wsum = 0.0;
    for (int i = -BLOOM_TAPS; i <= BLOOM_TAPS; i++) {
        float fi = float(i);
        float w1 = exp(-0.5 * fi * fi / (BLOOM_SIGMA * BLOOM_SIGMA)), w2 = BLOOM_WIDE * exp(-0.5 * fi * fi / (BLOOM_SIGMA2 * BLOOM_SIGMA2));
        vec2 src = fragCoord * BLOOM_SRC_SCALE;
        vec3 c1 = texelFetch(iChannel0, ivec2(clamp(src + vec2(fi * BLOOM_STEP * BLOOM_SRC_SCALE, 0.0), vec2(0.0), vec2(iChannelResolution[0].xy) - 1.0)), 0).rgb;
        vec3 c2 = texelFetch(iChannel0, ivec2(clamp(src + vec2(fi * BLOOM_STEP2 * BLOOM_SRC_SCALE, 0.0), vec2(0.0), vec2(iChannelResolution[0].xy) - 1.0)), 0).rgb;
        acc += w1 * max(c1 - BLOOM_THRESH, 0.0) + w2 * max(c2 - BLOOM_THRESH, 0.0); wsum += w1 + w2;
    }
    fragColor = vec4(acc / wsum, 1.0);
}
