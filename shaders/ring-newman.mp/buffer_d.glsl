void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord / iResolution.xy;
    vec3 acc = vec3(0.0); float wsum = 0.0;
    for (int i = -BLOOM_TAPS; i <= BLOOM_TAPS; i++) {
        float fi = float(i);
        float w1 = exp(-0.5 * fi * fi / (BLOOM_SIGMA * BLOOM_SIGMA)), w2 = BLOOM_WIDE * exp(-0.5 * fi * fi / (BLOOM_SIGMA2 * BLOOM_SIGMA2));
        acc += w1 * texelFetch(iChannel0, ivec2(clamp(fragCoord + vec2(0.0, fi * BLOOM_STEP), vec2(0.0), vec2(iChannelResolution[0].xy) - 1.0)), 0).rgb
             + w2 * texelFetch(iChannel0, ivec2(clamp(fragCoord + vec2(0.0, fi * BLOOM_STEP2), vec2(0.0), vec2(iChannelResolution[0].xy) - 1.0)), 0).rgb;
        wsum += w1 + w2;
    }
    fragColor = vec4(acc / wsum, 1.0);
}
