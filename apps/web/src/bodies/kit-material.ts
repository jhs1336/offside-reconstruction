/**
 * The paint on a dressed body: shirt, shorts, socks, boots, hair, brows and
 * eyes, by each point's place on the rest body (`dress.ts`), so that every
 * edge is as sharp as the screen.
 *
 * Only the shirt's colour comes from the video. The rest is the same for
 * everyone and says nothing about the real player: shorts are a darker shade
 * of the shirt, socks match it, and skin and hair are one plain tone each.
 */
import { Color, MeshStandardMaterial } from 'three';

const SKIN = '#b98f76';
const HAIR = '#2b2522';
const BOOTS = '#1b1c1f';

export interface Kit {
  readonly shirt: string;
  readonly shorts: string;
  readonly socks: string;
}

/** The kit for a shirt's colour. */
export function kitOf(shirt: string): Kit {
  const c = new Color(shirt);
  return { shirt, shorts: `#${c.clone().lerp(new Color('#15171c'), 0.62).getHexString()}`, socks: shirt };
}

// Places on the rest body, metres: x to its left, y up, z forward, mirrored in x.
const PAINT = /* glsl */ `
float edge(float d) { float w = fwidth(d) + 1e-6; return smoothstep(-w, w, d); }
float along(vec3 p, vec3 a, vec3 b) { return dot(p - a, b - a) / dot(b - a, b - a); }
float spot(vec2 p, vec2 at, vec2 size) { vec2 q = (p - at) / size; return edge(1.0 - length(q)); }
vec3 paintBody(vec3 rest) {
  vec3 p = vec3(abs(rest.x), rest.yz);
  vec3 c = uSkin;
  float arm = along(p, vec3(0.172, 1.435, -0.033), vec3(0.369, 1.216, -0.005));
  float leg = along(p, vec3(0.078, 0.906, 0.005), vec3(0.124, 0.523, -0.016));
  float shin = along(p, vec3(0.124, 0.523, -0.016), vec3(0.168, 0.151, -0.055));
  float isLeg = step(p.y, 1.0) * step(p.x, 0.30);

  float sock = isLeg * edge(shin - 0.16);
  c = mix(c, uSocks, sock);
  c = mix(c, uSocks * 0.72, sock * edge(0.22 - shin));
  c = mix(c, uBoots, isLeg * edge(0.158 - p.y - 0.12 * max(p.z + 0.02, 0.0)));

  c = mix(c, uShorts, isLeg * edge(0.74 - leg));

  // A round neck: an ellipsoid about the neck, lower in front.
  float neck = length((p - vec3(0.0, 1.535, 0.030)) / vec3(0.092, 0.085, 0.098)) - 1.0;
  float collar = min(neck * 0.09, 1.525 - p.y);
  float sleeve = (0.70 - arm) * 0.3;
  float onArm = smoothstep(0.24, 0.26, p.x);
  float shirt = edge(p.y - 0.895) * edge(collar) * mix(1.0, edge(sleeve), onArm);
  c = mix(c, uShirt, shirt);
  float trim = max(edge(0.011 - collar), onArm * edge(0.018 - sleeve));
  c = mix(c, uShirt * 0.7, shirt * trim);

  // Hair: high over the forehead, down in front of the ear, round it, to the nape.
  float line = mix(1.645, 1.726 - 6.0 * p.x * p.x, smoothstep(0.035, 0.100, p.z));
  line = mix(line, 1.668, smoothstep(0.050, 0.032, p.z));
  line = mix(line, 1.575, smoothstep(0.018, -0.020, p.z));
  float hair = smoothstep(-0.006, 0.006, p.y - line) * step(1.5, p.y);
  c = mix(c, uHair, hair);
  if (p.y > 1.6 && p.z > 0.08) {
    c = mix(c, uHair, 0.7 * spot(p.xy, vec2(0.034, 1.680), vec2(0.018, 0.0034)));
    float eye = spot(p.xy, vec2(0.031, 1.661), vec2(0.0110, 0.0036));
    c = mix(c, vec3(0.52, 0.50, 0.48), eye);
    c = mix(c, vec3(0.035, 0.025, 0.02), eye * spot(p.xy, vec2(0.031, 1.661), vec2(0.0056)));
    c = mix(c, c * vec3(0.80, 0.62, 0.60), spot(p.xy, vec2(0.0, 1.5905), vec2(0.023, 0.0075)));
  }
  return c;
}
`;

const linear = (colour: string) => ({ value: new Color(colour) });

/** A material that paints `kit` on a mesh with a `rest` attribute. */
export function kitMaterial(kit: Kit): MeshStandardMaterial {
  const material = new MeshStandardMaterial({ roughness: 0.78 });
  const uniforms = {
    uShirt: linear(kit.shirt), uShorts: linear(kit.shorts), uSocks: linear(kit.socks),
    uSkin: linear(SKIN), uHair: linear(HAIR), uBoots: linear(BOOTS),
  };
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nattribute vec3 rest;\nvarying vec3 vRest;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvRest = rest;');
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>\nvarying vec3 vRest;\nuniform vec3 ${Object.keys(uniforms).join(', ')};\n${PAINT}`)
      .replace('#include <color_fragment>', '#include <color_fragment>\ndiffuseColor.rgb = paintBody(vRest);');
  };
  // One program for every kit: only the uniforms differ.
  material.customProgramCacheKey = () => 'kit';
  return material;
}
