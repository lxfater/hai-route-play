const {BATTLE_FLEET,ZHENHAI_SKIN,ZHENHAI_HEM,ZHENHAI_ALBEDO,ORNAMENT_B64,SHIP_B64,ORNAMENT_SOCKETS,FLEET_FINISH,HAI_ROUTE_BATTLE_BGM,BOARDING_PORTRAITS,DIALOGUE_PORTRAITS,REEF_MONSTER,TREASURE_REEF_MODELS}=globalThis.__haiRouteWebAssets;
// js/wgsl/common.js
// Shared constants and WGSL snippets.
const N = 256;          // FFT resolution per cascade
const LOGN = 8;
const CASCADES = 6;
const SKY_W = 256;      // sky-view LUT size
const SKY_H = 144;
const ENV_SIZE = 256;   // environment cube face size
const ENV_MIPS = 9;

// Per-frame uniform block shared by every render / sky shader.
// Layout must match the Float32Array offsets in main.js (FR_* constants).
const FRAME_WGSL = /* wgsl */ `
struct Frame {
  viewProj: mat4x4f,   // camera-relative view-projection (reverse-Z, infinite)
  camPos:   vec4f,     // xyz metres, w = time (s)
  camRight: vec4f,     // xyz * tan(fovX/2)
  camUp:    vec4f,     // xyz * tan(fovY/2), w = reef night fill (+2 in film mode)
  camFwd:   vec4f,     // xyz
  sunDir:   vec4f,     // xyz towards sun, w = solar illuminance scale
  screen:   vec4f,     // w, h, 1/w, 1/h
  cascL:    array<vec4f, 2>,  // cascade patch sizes (m), index [c>>2][c&3]
  cascInvL: array<vec4f, 2>,
  windP:    array<vec4f, 2>,  // [0].xy = wind direction (unit), [0].z = wind speed
  lodP:     vec4f,     // CDLOD base range, grid quads per node, -, -
  post:     vec4f,     // exposure, bloom strength, frame index, -
  atmo:     vec4f,     // haze (mie multiplier), camera altitude km, -, -
  waterCol: vec4f,     // body scatter colour rgb, unresolved slope variance
  sssCol:   vec4f,     // sss colour rgb, sss strength
  foamP:    vec4f,     // J threshold, J gain, foam intensity, lace sharpness
  fogExt:   vec4f,     // rgb extinction per metre near sea level
  cloudP:   vec4f,     // altitude km, coverage, optical density, wind time
};
`;

const ATMO_CORE_WGSL = /* wgsl */ `
const PI: f32 = 3.14159265358979;
const RG: f32 = 6360.0;
const RT: f32 = 6460.0;
const RAY_S: vec3f = vec3f(5.802e-3, 13.558e-3, 33.1e-3);
const MIE_S: f32 = 3.996e-3;
const MIE_E: f32 = 4.40e-3;
const OZO_A: vec3f = vec3f(0.650e-3, 1.881e-3, 0.085e-3);
const SUN_ANG_R: f32 = 0.004675;
const TRANS_W: f32 = 256.0;
const TRANS_H: f32 = 64.0;
const MS_SIZE: f32 = 32.0;

struct Medium { ext: vec3f, rayS: vec3f, mieS: f32 };

fn medium(h: f32, haze: f32) -> Medium {
  let hh = max(h, 0.0);
  let dR = exp(-hh / 8.0);
  // aerosols: regular 1.2 km layer plus a dense marine boundary layer
  let dM = exp(-hh / 1.2);
  let dO = max(0.0, 1.0 - abs(hh - 25.0) / 15.0);
  var m: Medium;
  m.rayS = RAY_S * dR;
  m.mieS = MIE_S * dM * haze;
  m.ext = m.rayS + vec3f(MIE_E * dM * haze) + OZO_A * dO;
  return m;
}

fn raySphere(ro: vec3f, rd: vec3f, R: f32) -> vec2f {
  let l = length(ro);
  let b = dot(ro, rd);
  let c = (l - R) * (l + R);
  let d = b * b - c;
  if (d < 0.0) { return vec2f(-1.0, -1.0); }
  let s = sqrt(d);
  return vec2f(-b - s, -b + s);
}

fn rhoOf(r: f32) -> f32 { return sqrt(max(0.0, (r - RG) * (r + RG))); }

fn transRMuToUV(r: f32, mu: f32) -> vec2f {
  let H = sqrt(RT * RT - RG * RG);
  let rho = rhoOf(r);
  let disc = r * r * (mu * mu - 1.0) + RT * RT;
  let d = max(0.0, -r * mu + sqrt(max(disc, 0.0)));
  let dMin = RT - r;
  let dMax = rho + H;
  let x = (d - dMin) / (dMax - dMin);
  let y = rho / H;
  return vec2f(x, y);
}

fn transUVToRMu(uv: vec2f) -> vec2f {
  let H = sqrt(RT * RT - RG * RG);
  let rho = H * uv.y;
  let r = sqrt(rho * rho + RG * RG);
  let dMin = RT - r;
  let dMax = rho + H;
  let d = dMin + uv.x * (dMax - dMin);
  var mu = 1.0;
  if (d > 0.0) { mu = (H * H - rho * rho - d * d) / (2.0 * r * d); }
  return vec2f(r, clamp(mu, -1.0, 1.0));
}

fn fromUnitToSubUvs(u: f32, res: f32) -> f32 { return (u + 0.5 / res) * (res / (res + 1.0)); }
fn fromSubUvsToUnit(u: f32, res: f32) -> f32 { return (u - 0.5 / res) * (res / (res - 1.0)); }

fn phaseRayleigh(c: f32) -> f32 { return 3.0 / (16.0 * PI) * (1.0 + c * c); }
fn phaseMie(c: f32, g: f32) -> f32 {
  let g2 = g * g;
  return 3.0 / (8.0 * PI) * ((1.0 - g2) * (1.0 + c * c)) / ((2.0 + g2) * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}
fn phaseHG(c: f32, g: f32) -> f32 {
  let g2 = g * g;
  return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}

// true when the sun is below the geometric horizon of a point at radius r
fn sunBelowHorizon(r: f32, mu: f32) -> bool {
  return mu < -rhoOf(r) / r;
}
`;

// Hashing helpers used by the procedural texture generators.
const NOISE_WGSL = /* wgsl */ `
fn pcgHash(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn hashGrad(i: vec2i) -> vec2f {
  let h = pcgHash(u32(i.x) * 1664525u + pcgHash(u32(i.y) + 1013904223u));
  let a = f32(h) * (6.28318530718 / 4294967296.0);
  return vec2f(cos(a), sin(a));
}
fn gnoise(p: vec2f) -> f32 {
  let i = vec2i(floor(p));
  let f = p - floor(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let a = dot(hashGrad(i), f);
  let b = dot(hashGrad(i + vec2i(1, 0)), f - vec2f(1.0, 0.0));
  let c = dot(hashGrad(i + vec2i(0, 1)), f - vec2f(0.0, 1.0));
  let d = dot(hashGrad(i + vec2i(1, 1)), f - vec2f(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
`;

// Periodic (tileable) noise for procedural textures. Requires NOISE_WGSL.
const PERIODIC_WGSL = /* wgsl */ `
fn pnoise(p: vec2f, period: i32) -> f32 {
  let i = vec2i(floor(p));
  let f = p - floor(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let i00 = (i % period + period) % period;
  let i10 = ((i + vec2i(1, 0)) % period + period) % period;
  let i01 = ((i + vec2i(0, 1)) % period + period) % period;
  let i11 = ((i + vec2i(1, 1)) % period + period) % period;
  let a = dot(hashGrad(i00), f);
  let b = dot(hashGrad(i10), f - vec2f(1.0, 0.0));
  let c = dot(hashGrad(i01), f - vec2f(0.0, 1.0));
  let d = dot(hashGrad(i11), f - vec2f(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
fn pfbm(p: vec2f, period: i32, oct: i32) -> f32 {
  var s = 0.0; var a = 0.5; var q = p; var per = period;
  for (var o = 0; o < oct; o++) {
    s += a * pnoise(q, per);
    q *= 2.0; per *= 2; a *= 0.5;
  }
  return s;
}
`;


// js/wgsl/sky.js
// Physically based atmosphere (Hillaire 2020 style LUTs) + procedural cloud deck.

const ATMO_UNIFORM = /* wgsl */ `
struct AtmoP { haze: vec4f };   // x = mie multiplier
@group(0) @binding(0) var<uniform> A: AtmoP;
`;

const TRANS_LUT = ATMO_CORE_WGSL + ATMO_UNIFORM + /* wgsl */ `
@group(0) @binding(1) var dst: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= TRANS_W || f32(id.y) >= TRANS_H) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(TRANS_W, TRANS_H);
  let rm = transUVToRMu(uv);
  let ro = vec3f(0.0, rm.x, 0.0);
  let rd = vec3f(sqrt(max(0.0, 1.0 - rm.y * rm.y)), rm.y, 0.0);
  let tMax = raySphere(ro, rd, RT).y;
  var od = vec3f(0.0);
  let STEPS = 64u;
  let dt = tMax / f32(STEPS);
  for (var i = 0u; i < STEPS; i++) {
    let p = ro + rd * ((f32(i) + 0.5) * dt);
    od += medium(length(p) - RG, A.haze.x).ext * dt;
  }
  textureStore(dst, id.xy, vec4f(exp(-od), 1.0));
}
`;

const MS_LUT = ATMO_CORE_WGSL + ATMO_UNIFORM + /* wgsl */ `
@group(0) @binding(1) var transLUT: texture_2d<f32>;
@group(0) @binding(2) var sampC: sampler;
@group(0) @binding(3) var dst: texture_storage_2d<rgba16float, write>;

fn sampleTrans(r: f32, mu: f32) -> vec3f {
  return textureSampleLevel(transLUT, sampC, transRMuToUV(r, mu), 0.0).rgb;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= MS_SIZE || f32(id.y) >= MS_SIZE) { return; }
  var uv = (vec2f(id.xy) + 0.5) / MS_SIZE;
  uv = vec2f(fromSubUvsToUnit(uv.x, MS_SIZE), fromSubUvsToUnit(uv.y, MS_SIZE));
  let cosSun = uv.x * 2.0 - 1.0;
  let h = max(uv.y * (RT - RG), 0.01);
  let r = RG + h;
  let ro = vec3f(0.0, r, 0.0);
  let sun = vec3f(sqrt(max(0.0, 1.0 - cosSun * cosSun)), cosSun, 0.0);
  var Lsum = vec3f(0.0);
  var Fsum = vec3f(0.0);
  let SQ = 8u;
  let STEPS = 20u;
  for (var a = 0u; a < SQ; a++) {
    for (var b = 0u; b < SQ; b++) {
      let th = acos(1.0 - 2.0 * (f32(b) + 0.5) / f32(SQ));
      let ph = 2.0 * PI * (f32(a) + 0.5) / f32(SQ);
      let rd = vec3f(sin(th) * cos(ph), cos(th), sin(th) * sin(ph));
      let tTop = raySphere(ro, rd, RT);
      let tGr = raySphere(ro, rd, RG);
      var tMax = tTop.y;
      let hitG = tGr.x > 0.0;
      if (hitG) { tMax = tGr.x; }
      let dt = tMax / f32(STEPS);
      var T = vec3f(1.0);
      var L = vec3f(0.0);
      var Fms = vec3f(0.0);
      for (var s = 0u; s < STEPS; s++) {
        let p = ro + rd * ((f32(s) + 0.5) * dt);
        let pr = length(p);
        let m = medium(pr - RG, A.haze.x);
        let scat = m.rayS + vec3f(m.mieS);
        let Ts = exp(-m.ext * dt);
        let smu = dot(p, sun) / pr;
        var sunT = sampleTrans(pr, smu);
        if (sunBelowHorizon(pr, smu)) { sunT = vec3f(0.0); }
        let ext = max(m.ext, vec3f(1e-9));
        let S = scat * sunT / (4.0 * PI);
        L += T * (S - S * Ts) / ext;
        Fms += T * (scat - scat * Ts) / ext;
        T *= Ts;
      }
      if (hitG) {
        let pg = ro + rd * tMax;
        let ng = normalize(pg);
        let smu = dot(ng, sun);
        L += T * sampleTrans(RG, smu) * max(smu, 0.0) * 0.06 / PI;
      }
      Lsum += L;
      Fsum += Fms;
    }
  }
  let invN = 1.0 / f32(SQ * SQ);
  let L2 = Lsum * invN;
  let fms = Fsum * invN;
  textureStore(dst, id.xy, vec4f(L2 / (1.0 - fms), 1.0));
}
`;

// Sky-view LUT, recomputed every frame (sun / camera altitude may change).
const SKYVIEW_LUT = FRAME_WGSL + ATMO_CORE_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var transLUT: texture_2d<f32>;
@group(0) @binding(2) var msLUT: texture_2d<f32>;
@group(0) @binding(3) var sampC: sampler;
@group(0) @binding(4) var dst: texture_storage_2d<rgba16float, write>;
const SKY_W: f32 = ${SKY_W}.0;
const SKY_H: f32 = ${SKY_H}.0;

fn sampleTrans(r: f32, mu: f32) -> vec3f {
  return textureSampleLevel(transLUT, sampC, transRMuToUV(r, mu), 0.0).rgb;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= SKY_W || f32(id.y) >= SKY_H) { return; }
  var uv = (vec2f(id.xy) + 0.5) / vec2f(SKY_W, SKY_H);
  uv = vec2f(fromSubUvsToUnit(uv.x, SKY_W), fromSubUvsToUnit(uv.y, SKY_H));
  let haze = F.atmo.x;
  let r = RG + F.atmo.y;
  let vHorizon = rhoOf(r);
  let cosBeta = vHorizon / r;
  let beta = acos(clamp(cosBeta, -1.0, 1.0));
  let zha = PI - beta;
  var vza: f32;
  if (uv.y < 0.5) {
    var coord = 2.0 * uv.y;
    coord = 1.0 - coord;
    coord *= coord;
    coord = 1.0 - coord;
    vza = zha * coord;
  } else {
    var coord = uv.y * 2.0 - 1.0;
    coord *= coord;
    vza = zha + beta * coord;
  }
  let vzc = cos(vza);
  let vzs = sin(vza);
  let cx = uv.x * uv.x;
  let lvc = -(cx * 2.0 - 1.0);
  let lvs = sqrt(max(0.0, 1.0 - lvc * lvc));
  let rd = vec3f(vzs * lvc, vzc, vzs * lvs);
  let smu = F.sunDir.y;
  let sun = vec3f(sqrt(max(0.0, 1.0 - smu * smu)), smu, 0.0);
  let ro = vec3f(0.0, r, 0.0);

  let tTop = raySphere(ro, rd, RT);
  let tGr = raySphere(ro, rd, RG);
  var tMax = tTop.y;
  if (tGr.x > 0.0) { tMax = tGr.x; }
  let cosT = dot(rd, sun);
  let pR = phaseRayleigh(cosT);
  let pM = phaseMie(cosT, 0.84);
  var L = vec3f(0.0);
  var T = vec3f(1.0);
  let STEPS = 48u;
  var tPrev = 0.0;
  for (var i = 0u; i < STEPS; i++) {
    let fa = (f32(i) + 1.0) / f32(STEPS);
    let tn = tMax * fa * fa;
    let dt = tn - tPrev;
    let t = tPrev + dt * 0.3;
    tPrev = tn;
    let p = ro + rd * t;
    let pr = length(p);
    let h = pr - RG;
    let m = medium(h, haze);
    let pmu = dot(p, sun) / pr;
    var sunT = sampleTrans(pr, pmu);
    if (sunBelowHorizon(pr, pmu)) { sunT = vec3f(0.0); }
    let msuv = vec2f(fromUnitToSubUvs(pmu * 0.5 + 0.5, MS_SIZE), fromUnitToSubUvs(clamp(h / (RT - RG), 0.0, 1.0), MS_SIZE));
    let ms = textureSampleLevel(msLUT, sampC, msuv, 0.0).rgb;
    let S = sunT * (m.rayS * pR + vec3f(m.mieS * pM)) + ms * (m.rayS + vec3f(m.mieS));
    let Ts = exp(-m.ext * dt);
    let ext = max(m.ext, vec3f(1e-9));
    L += T * (S - S * Ts) / ext;
    T *= Ts;
  }
  textureStore(dst, id.xy, vec4f(L, 1.0));
}
`;

// Functions for rendering the sky (background, env cube, ocean fog).
// Requires: F (Frame), transLUT, skyLUT, sampC declared by the including module.
const SKY_RENDER_FUNCS = NOISE_WGSL + /* wgsl */ `
const SKY_W: f32 = ${SKY_W}.0;
const SKY_H: f32 = ${SKY_H}.0;

fn camR() -> f32 { return RG + F.atmo.y; }

fn sampleTrans(r: f32, mu: f32) -> vec3f {
  return textureSampleLevel(transLUT, sampC, transRMuToUV(r, mu), 0.0).rgb;
}

fn sunIlluminance() -> vec3f {
  return sampleTrans(camR(), F.sunDir.y) * F.sunDir.w;
}

fn skyViewUV(dir: vec3f) -> vec2f {
  let r = camR();
  let vHorizon = rhoOf(r);
  let cosBeta = vHorizon / r;
  let beta = acos(clamp(cosBeta, -1.0, 1.0));
  let zha = PI - beta;
  let vzc = clamp(dir.y, -1.0, 1.0);
  var uv: vec2f;
  if (vzc >= -cosBeta) {
    var coord = acos(vzc) / zha;
    coord = 1.0 - coord;
    coord = sqrt(max(coord, 0.0));
    coord = 1.0 - coord;
    uv.y = coord * 0.5;
  } else {
    var coord = (acos(vzc) - zha) / beta;
    coord = sqrt(max(coord, 0.0));
    uv.y = coord * 0.5 + 0.5;
  }
  let dl = length(dir.xz);
  let sl = length(F.sunDir.xz);
  var lvc = 1.0;
  if (dl > 1e-6 && sl > 1e-6) { lvc = clamp(dot(dir.xz, F.sunDir.xz) / (dl * sl), -1.0, 1.0); }
  uv.x = sqrt(max(-lvc * 0.5 + 0.5, 0.0));
  return vec2f(fromUnitToSubUvs(uv.x, SKY_W), fromUnitToSubUvs(uv.y, SKY_H));
}

fn skyAtmo(dir: vec3f) -> vec3f {
  return textureSampleLevel(skyLUT, sampC, skyViewUV(dir), 0.0).rgb * F.sunDir.w;
}
`;

// Clouds + full sky radiance (needs the same bindings as SKY_RENDER_FUNCS).
const SKY_CLOUD_FUNCS = /* wgsl */ `

// ---- clouds -------------------------------------------------------------
// Two thin, light-aware layers: broken low cumulus with cauliflower edges (2 km) and
// high cirrus wisps (7 km). Each is shaded with self-shadowing towards the sun, bright
// sun-facing rims, silver linings on thin back-lit parts and warm multiple scattering.
const CLOUD_ROT: mat2x2f = mat2x2f(0.8, 0.6, -0.6, 0.8);
// fbm whose octaves fade once smaller than the pixel footprint fp (noise units);
// 'billow' turns the small octaves into bulgy |noise| for cauliflower-like edges
fn cloudFbm(p: vec2f, fp: f32, oct: i32, billow: f32) -> f32 {
  var s = 0.0;
  var a = 0.5;
  var q = p;
  var f = 1.0;
  for (var i = 0; i < oct; i++) {
    // fade octaves well before they reach pixel size (half-res buffer) -> no shimmer in motion
    let w = 1.0 - smoothstep(0.08, 0.28, fp * f);
    var n = gnoise(q);
    if (i >= 2) { n = mix(n, abs(n) * 2.0 - 0.38, billow); }
    s += a * n * w;
    q = CLOUD_ROT * q * 2.03 + vec2f(13.1, 7.7);
    f *= 2.03;
    a *= 0.5;
  }
  return s;
}
// Signed "edge" functions (cloud where > 0) and their density ramps. The edge value is
// what the sky pass differentiates (fwidth) to anti-alias the cloud silhouettes analytically.
fn lowEdge(q: vec2f, fp: f32, oct: i32) -> f32 {
  let t = F.cloudP.w;
  var p = q * 0.38 + vec2f(t * 0.004, t * 0.0012);
  let w = vec2f(gnoise(p * 0.3 + vec2f(1.7, 9.2)), gnoise(p * 0.3 + vec2f(8.3, 2.8)));
  p += w * 1.4;
  // slightly elongated cells (cloud streets), mildly billowy small scales for ragged edges
  let base = cloudFbm(p * vec2f(1.0, 1.7), fp * 0.65, oct, 0.35) * 1.3 + 0.5;
  let large = gnoise(q * 0.05 + vec2f(3.1, 1.3)) * 0.7;
  return base + large - (1.0 - F.cloudP.y);
}
fn lowSoft(fp: f32) -> f32 { return 0.38 + min(fp * 0.65, 1.0) * 0.3; }
fn lowDensity(q: vec2f, fp: f32, oct: i32) -> f32 {
  return clamp(lowEdge(q, fp, oct) / lowSoft(fp), 0.0, 1.0);
}
fn highEdge(q: vec2f, fp: f32, oct: i32) -> f32 {
  let t = F.cloudP.w;
  // altostratus deck: smooth, slightly fibrous
  let p = CLOUD_ROT * (q * vec2f(0.09, 0.20)) + vec2f(t * 0.0015, 0.0);
  let n = cloudFbm(p, fp * 0.2, oct, 0.0) * 1.25 + 0.5;
  let big = gnoise(q * 0.012 + vec2f(7.0, 3.0)) * 0.6;
  return n + big - (1.0 - F.atmo.z);
}
fn highSoft(fp: f32) -> f32 { return 0.85 + min(fp * 0.2, 1.0) * 0.3; }
fn highDensity(q: vec2f, fp: f32, oct: i32) -> f32 {
  return clamp(highEdge(q, fp, oct) / highSoft(fp), 0.0, 1.0);
}

struct CloudHit { t: f32, q: vec2f, mu: f32, up: vec3f };
fn hitLayer(dir: vec3f, hc: f32) -> CloudHit {
  var h: CloudHit;
  let ro = vec3f(0.0, camR(), 0.0);
  h.t = raySphere(ro, dir, RG + hc).y;
  let p = ro + dir * h.t;
  h.up = p / length(p);
  h.q = p.xz + F.camPos.xz * 0.001;
  h.mu = max(dot(h.up, dir), 0.03);
  return h;
}

// d: density at the hit; s1..s3: densities 80 m / 250 m / 600 m towards the sun
fn shadeLayer(dir: vec3f, h: CloudHit, hc: f32, d: f32, s1: f32, s2: f32, s3: f32, sigma: f32, g: f32) -> vec4f {
  let tau = d * sigma / h.mu;
  let alpha = 1.0 - exp(-tau);
  let tauS = (d * 0.5 + s1 * 0.6 + s2 + s3 * 0.7) * sigma * 0.55;
  let Ts = exp(-tauS);
  let sunC = sampleTrans(RG + hc, dot(h.up, F.sunDir.xyz)) * F.sunDir.w;
  let cosT = dot(dir, F.sunDir.xyz);
  let ph = mix(phaseHG(cosT, g), phaseHG(cosT, -0.2), 0.25);
  let fwd = smoothstep(-0.2, 0.7, cosT);
  // single scattering: reflected when front-lit, transmitted through thin parts when back-lit
  let single = sunC * Ts * ph * mix(alpha * 0.55, tau * exp(-tau) * 2.2, fwd) * 3.0;
  // edges where density falls off towards the sun catch direct light
  let rim = clamp((d - s1) * 2.5, 0.0, 1.0);
  // multiple scattering: a low sun lights cloud tops and sun-facing flanks, not the bases we
  // see from below, so diffused sunlight shows mostly when looking towards the sun
  let toward = smoothstep(-0.3, 0.9, cosT);
  let ms = sunC * (0.025 + 0.22 * rim) * mix(1.0, Ts, 0.5) * alpha * (0.25 + 0.75 * toward);
  // bases are lit by the sky from the sides/below (horizon band + sea), cooler than the tops
  let amb = (skyAtmo(normalize(vec3f(dir.x, 0.03, dir.z))) * 0.26 + skyAtmo(vec3f(0.0, 1.0, 0.0)) * 0.42)
            * alpha * (1.0 - 0.35 * d);
  return vec4f(single + ms + amb, alpha);
}

// returns (premultiplied radiance, fraction of the background sky hidden)
// aa: per-layer edge change per pixel (fwidth of the edge function); negative = estimate it
// from the pixel footprint (compute passes, which have no derivatives)
fn cloudLayers(dir: vec3f, pixAng: f32, aa: vec2f, sunT: ptr<function, f32>) -> vec4f {
  *sunT = 1.0;
  if (dir.y <= 0.0) { return vec4f(0.0); }
  let sxz = F.sunDir.xz / max(length(F.sunDir.xz), 1e-4);
  var lo = vec4f(0.0);
  var loVis = 1.0;
  if (F.cloudP.y > 0.001) {
    let hc = F.cloudP.x;
    let h = hitLayer(dir, hc);
    // clear band near the horizon, where the low sun shines under the clouds
    let far = 1.0 - smoothstep(18.0, 36.0, h.t);
    if (far > 0.0) {
      let fp = h.t * pixAng / h.mu;
      let e = lowEdge(h.q, fp, 7);
      let d = clamp(e / lowSoft(fp), 0.0, 1.0) * far;
      if (d > 0.002) {
        let s1 = lowDensity(h.q + sxz * 0.08, fp, 5) * far;
        let s2 = lowDensity(h.q + sxz * 0.25, fp, 4) * far;
        let s3 = lowDensity(h.q + sxz * 0.6, fp, 3) * far;
        lo = shadeLayer(dir, h, hc, d, s1, s2, s3, F.cloudP.z, 0.75);
        // opacity saturates within a sliver of the density ramp, making a hard silhouette:
        // spread it over ~1.5 pixels
        let aw = select(fp * 0.38 * 2.5, aa.x, aa.x >= 0.0);
        lo *= smoothstep(0.0, aw * 1.5 + 1e-6, e);
        loVis = exp(-h.t * 0.02 * (0.6 + 0.4 * F.atmo.x));
      }
    }
  }
  var hi = vec4f(0.0);
  var hiVis = 1.0;
  if (F.atmo.z > 0.001) {
    let hc = 4.5;
    let h = hitLayer(dir, hc);
    let far = 1.0 - smoothstep(30.0, 70.0, h.t);
    if (far > 0.0) {
      let fp = h.t * pixAng / h.mu;
      let e = highEdge(h.q, fp, 6);
      let d = clamp(e / highSoft(fp), 0.0, 1.0) * far;
      if (d > 0.002) {
        let s1 = highDensity(h.q + sxz * 0.15, fp, 4) * far;
        let s2 = highDensity(h.q + sxz * 0.5, fp, 3) * far;
        hi = shadeLayer(dir, h, hc, d, s1, s2, s2, F.atmo.w, 0.80);
        let aw = select(fp * 0.2 * 2.5, aa.y, aa.y >= 0.0);
        hi *= smoothstep(0.0, aw * 1.5 + 1e-6, e);
        hiVis = exp(-h.t * 0.010 * (0.6 + 0.4 * F.atmo.x));
      }
    }
  }
  *sunT = (1.0 - lo.a) * (1.0 - hi.a);
  // low layer in front; aerial perspective fades each layer into the haze without making
  // it transparent to the layer behind
  let col = lo.rgb * loVis + hi.rgb * hiVis * (1.0 - lo.a);
  let hidden = lo.a * loVis + hi.a * hiVis * (1.0 - lo.a);
  return vec4f(col, hidden);
}

fn sunDisk(dir: vec3f) -> vec3f {
  let c = dot(dir, F.sunDir.xyz);
  let ang = sqrt(max(2.0 * (1.0 - c), 0.0));
  let pix = F.screen.w * 2.0 * length(F.camUp.xyz) * 0.75;
  let edge = 1.0 - smoothstep(SUN_ANG_R - pix, SUN_ANG_R + pix, ang);
  if (edge <= 0.0) { return vec3f(0.0); }
  let x = min(ang / SUN_ANG_R, 1.0);
  let mu = sqrt(max(1.0 - x * x, 0.0));
  let limb = vec3f(1.0) - vec3f(0.397, 0.503, 0.652) * (1.0 - mu);
  let rad = F.sunDir.w / (PI * SUN_ANG_R * SUN_ANG_R);
  return rad * limb * edge * sampleTrans(camR(), max(dir.y, -0.01));
}

fn skyRadiance(dirIn: vec3f, withSun: bool, pixAng: f32) -> vec3f {
  var dir = dirIn;
  dir.y = max(dir.y, 0.0005);
  dir = normalize(dir);
  var L = skyAtmo(dir);
  var sunT = 1.0;
  let cl = cloudLayers(dir, pixAng, vec2f(-1.0), &sunT);
  L = L * (1.0 - cl.a) + cl.rgb;
  if (withSun) { L += sunDisk(dir) * sunT; }
  return L;
}
`;

const ENV_CUBE = FRAME_WGSL + ATMO_CORE_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var transLUT: texture_2d<f32>;
@group(0) @binding(2) var skyLUT: texture_2d<f32>;
@group(0) @binding(3) var sampC: sampler;
@group(0) @binding(4) var dst: texture_storage_2d_array<rgba16float, write>;
` + SKY_RENDER_FUNCS + SKY_CLOUD_FUNCS + /* wgsl */ `
const ENV: f32 = ${ENV_SIZE}.0;
fn faceDir(face: u32, uv: vec2f) -> vec3f {
  let u = uv.x * 2.0 - 1.0;
  let v = uv.y * 2.0 - 1.0;
  switch (face) {
    case 0u: { return vec3f(1.0, -v, -u); }
    case 1u: { return vec3f(-1.0, -v, u); }
    case 2u: { return vec3f(u, 1.0, v); }
    case 3u: { return vec3f(u, -1.0, -v); }
    case 4u: { return vec3f(u, -v, 1.0); }
    default: { return vec3f(-u, -v, -1.0); }
  }
}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= ENV || f32(id.y) >= ENV) { return; }
  // faces are refreshed round-robin: face = (frame + z) % 6
  let face = (u32(F.post.z) + id.z) % 6u;
  let dir = normalize(faceDir(face, (vec2f(id.xy) + 0.5) / ENV));
  var L: vec3f;
  if (dir.y >= 0.0) {
    L = skyRadiance(dir, false, 1.5708 / ENV * 1.5);
  } else {
    // below the horizon: what a reflected ray would see -> far, hazy ocean
    let hz = skyRadiance(normalize(vec3f(dir.x, 0.004, dir.z)), false, 1.5708 / ENV * 1.5);
    let body = F.waterCol.rgb * (sunIlluminance() * max(F.sunDir.y, 0.0) + skyAtmo(vec3f(0.0, 1.0, 0.0)) * 2.0);
    L = mix(hz * 0.75, body, clamp(-dir.y * 6.0, 0.0, 1.0));
  }
  textureStore(dst, id.xy, face, vec4f(L, 1.0));
}
`;

const CUBE_MIPS = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d_array<f32>;
@group(0) @binding(1) var dst: texture_storage_2d_array<rgba16float, write>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(dst);
  if (id.x >= size.x || id.y >= size.y) { return; }
  let srcSize = vec2i(textureDimensions(src));
  let p = vec2i(id.xy) * 2;
  // 4x4 tent-ish filter for smoother roughness blur
  var acc = vec4f(0.0);
  var wsum = 0.0;
  for (var j = -1; j <= 2; j++) {
    for (var i = -1; i <= 2; i++) {
      let q = clamp(p + vec2i(i, j), vec2i(0), srcSize - 1);
      let w = select(1.0, 3.0, i == 0 || i == 1) * select(1.0, 3.0, j == 0 || j == 1);
      acc += textureLoad(src, q, id.z, 0) * w;
      wsum += w;
    }
  }
  textureStore(dst, id.xy, id.z, acc / wsum);
}
`;

// Cloud transmittance towards the sun (averaged over the solar disc), used to dim
// direct sunlight on the water when the sun is behind clouds.
const SUN_VIS = FRAME_WGSL + ATMO_CORE_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var transLUT: texture_2d<f32>;
@group(0) @binding(2) var skyLUT: texture_2d<f32>;
@group(0) @binding(3) var sampC: sampler;
@group(0) @binding(4) var<storage, read_write> sunVis: array<f32, 4>;
` + SKY_RENDER_FUNCS + SKY_CLOUD_FUNCS + /* wgsl */ `
var<workgroup> part: array<f32, 8>;
// one ray per thread (7 rays across the disc), then a tiny reduction
@compute @workgroup_size(8)
fn main(@builtin(local_invocation_index) k: u32) {
  let sd = F.sunDir.xyz;
  let tx = normalize(cross(sd, vec3f(0.0, 1.0, 0.0)));
  let ty = cross(tx, sd);
  var t = 1.0;
  if (k < 7u) {
    let a = f32(k) * 0.8975979;
    let o = select(vec2f(cos(a), sin(a)) * 0.65, vec2f(0.0), k == 0u);
    let dir = normalize(sd + (tx * o.x + ty * o.y) * SUN_ANG_R);
    let cl = cloudLayers(dir, 0.0, vec2f(-1.0), &t);
  }
  part[k] = t;
  workgroupBarrier();
  if (k == 0u) {
    var acc = 0.0;
    for (var i = 0u; i < 7u; i++) { acc += part[i]; }
    sunVis[0] = acc / 7.0;
  }
}
`;


// js/wgsl/ship.js
// Pirate ship: lit mesh, sun shadow map, and the multi-point water height probe that
// drives its buoyancy.


const SHIP_PROBES = 16;
const SHADOW_RES = 2048;
const MAX_LANTERNS = 4;

// Ship uniform block, shared by the ship, shadow, ocean and foam shaders.
// Layout must match the Float32Array offsets in ship.js (writeUniforms).
const SHIP_WGSL = /* wgsl */ `
struct Ship {
  model:    mat4x4f,   // ship local -> camera-relative world
  shadowVP: mat4x4f,   // camera-relative world -> sun shadow clip space
  p0:       vec4f,     // time, sail flutter or negative sail damage, lantern flicker, 1 / shadow resolution
  p1:       vec4f,     // ship world x, z, forward x, z
  p2:       vec4f,     // speed (m/s), hull half length, hull half beam, hull centre z (local)
  lant:     array<vec4f, ${MAX_LANTERNS}>,  // camera-relative lantern position, w = intensity
  p3:       vec4f,     // reflection plane height relative to the camera, sail set (0..1), hide head, neck height (local y)
  wheel:    vec4f,     // wheel axle centre (local xyz), wheel angle (rad)
  crew:     vec4f,     // helmsman foot pivot (local xyz), counter-roll (rad)
  wind:     vec4f,     // helmsman counter-pitch, sail fill, gust, fleet surface finish enabled
  duel:     vec4f,     // pennant: 0 untouched, 1 player, 2 rival; hit flash; signed recoil; eye glow
  livery:   vec4f,     // one-based fleet artwork cell, zero for an undecorated vessel
};
`;

// Hull half-width at the waterline, sampled along the hull (ship local z).
const HULL_STATIONS = 64;
const HULL_WGSL = /* wgsl */ `
// hull: ${HULL_STATIONS} half-widths, then the local z of the first and last station
fn hullHalfWidth(lz: f32) -> f32 {
  let z0 = hull[${HULL_STATIONS}];
  let z1 = hull[${HULL_STATIONS + 1}];
  let t = (lz - z0) / (z1 - z0) * ${HULL_STATIONS - 1}.0;
  if (t < 0.0 || t > ${HULL_STATIONS - 1}.0) { return 0.0; }
  let i = u32(floor(t));
  let j = min(i + 1u, ${HULL_STATIONS - 1}u);
  return mix(hull[i], hull[j], fract(t));
}
`;

const SHIP_BINDINGS = /* wgsl */ `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var transLUT: texture_2d<f32>;
@group(0) @binding(2) var skyLUT: texture_2d<f32>;
@group(0) @binding(3) var sampC: sampler;
@group(0) @binding(4) var<uniform> S: Ship;
@group(0) @binding(5) var envCube: texture_cube<f32>;
@group(0) @binding(6) var shadowMap: texture_depth_2d;
@group(0) @binding(7) var shadowSamp: sampler_comparison;
@group(0) @binding(8) var<storage, read> sunVis: array<f32, 4>;
@group(0) @binding(9) var paintedHem: texture_2d<f32>;
@group(0) @binding(10) var dragonAlbedo: texture_2d<f32>;
@group(0) @binding(11) var fleetTimber: texture_2d<f32>;
@group(0) @binding(12) var fleetLinen: texture_2d<f32>;
@group(0) @binding(13) var deckGrain: texture_2d<f32>;
@group(0) @binding(14) var sailLivery: texture_2d<f32>;
`;

// Shared sun shadow lookup (needs S, shadowMap, shadowSamp). 12-tap Poisson PCF.
const SHADOW_FUNCS = /* wgsl */ `
const POISSON = array<vec2f, 12>(
  vec2f(-0.326, -0.406), vec2f(-0.840, -0.074), vec2f(-0.696, 0.457), vec2f(-0.203, 0.621),
  vec2f(0.962, -0.195), vec2f(0.473, -0.480), vec2f(0.519, 0.767), vec2f(0.185, -0.893),
  vec2f(0.507, 0.064), vec2f(0.896, 0.412), vec2f(-0.322, -0.933), vec2f(-0.792, -0.598));
fn sunShadow(rel: vec3f, radius: f32) -> f32 {
  let c = S.shadowVP * vec4f(rel, 1.0);
  let uv = vec2f(c.x * 0.5 + 0.5, 0.5 - c.y * 0.5);
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || c.z > 1.0) { return 1.0; }
  var s = 0.0;
  let r = radius * S.p0.w;
  for (var i = 0; i < 12; i++) {
    s += textureSampleCompareLevel(shadowMap, shadowSamp, uv + POISSON[i] * r, c.z);
  }
  return s / 12.0;
}
`;

const VERTEX_IN = /* wgsl */ `
struct VI {
  @location(0) pos: vec3f,
  @location(1) nrm: vec4f,
  @location(2) uv: vec2f,
  @location(3) col: vec4f,
  @location(4) mat: vec4f,
  @location(5) panel: vec3f,
};
const MAT_SAIL: u32 = 2u;
const MAT_FLAG: u32 = 8u;
fn matId(m: vec4f) -> u32 { return u32(m.x * 255.0 + 0.5); }
const W_ROTATE: u32 = 255u;   // material.w: part of the turning wheel
const W_CREW: u32 = 200u;     // material.w: the helmsman
// direction the canvas bellies out to (downwind of the modelled sails)
const BATTEN: u32 = 11u;   // solid bamboo rib follows the canvas deformation

fn rotX(p: vec3f, a: f32) -> vec3f { let c = cos(a); let s = sin(a); return vec3f(p.x, c * p.y - s * p.z, s * p.y + c * p.z); }
fn rotZ(p: vec3f, a: f32) -> vec3f { let c = cos(a); let s = sin(a); return vec3f(c * p.x - s * p.y, s * p.x + c * p.y, p.z); }

struct Posed { pos: vec3f, nrm: vec3f };

// Local-space animation: wind in the sails, the flag, the turning wheel and the helmsman.
fn pose(v: VI) -> Posed {
  let id = matId(v.mat);
  let tag = u32(v.mat.w * 255.0 + 0.5);
  let k = v.mat.z;
  let t = S.p0.x;
  var o: Posed;
  o.pos = v.pos;
  o.nrm = v.nrm.xyz;
  if (tag == 63u) {
    // The fitted clew keeps a connected line between the fixed deck and gathering cloth.
    o.pos.y += v.uv.y * (1.0 - S.p3.y) * 0.85;
    return o;
  }
  if (id == MAT_SAIL || id == BATTEN) {
    // Both sides of the intact sail and its ribs move along the same direction.
    // The European fore-and-aft sheets flex across their own normal; the junk ribs keep their original pose.
    let baseNormal = select(vec3f(0.0,0.0,-1.0),vec3f(1.0,0.0,0.0),tag == 62u);
    let n = select(baseNormal, v.nrm.xyz * select(1.0,-1.0,v.nrm.z>.01 || (abs(v.nrm.z)<.01 && v.nrm.x<0.0)), tag == 50u);
    let fill = S.wind.y;
    let gust = S.wind.z;
    // full sails: the modelled belly, swelling with the gusts and rippling a little
    let ripple = sin(t * 3.1 + v.uv.x * 0.8 - v.uv.y * 0.5) * 0.04 + sin(t * 5.3 - v.uv.y * 1.7) * 0.02;
    var d = (fill * (gust - 1.0) * 0.9 - (1.0 - fill) * 0.85) * k + ripple * k * fill;
    // luffing: wind from ahead makes the slack canvas shake
    let luff = (1.0 - fill) * (sin(t * 8.5 - v.uv.y * 1.3 + v.uv.x * 0.9) * 0.55 + sin(t * 13.0 + v.uv.x * 2.1) * 0.25);
    d += luff * k * 0.45;
    // shortened sail: the canvas is gathered up towards its head (the yard)
    let damage = max(0.0,-S.p0.y);
    let furl = min(.97,(1.0-S.p3.y)*.85+damage*.77);
    let flutter = (0.4 + .6*S.p3.y)*(1.0-.56*damage);
    o.pos += n * (d * flutter + sin(t*4.1-v.uv.x*2.7)*damage*k*.22) + vec3f(0.0, v.uv.y * furl, 0.0);
    return o;
  }
  if (id == MAT_FLAG) {
    let ph = t * (5.0 + 3.0 * S.wind.z) - v.uv.x * 2.2;
    o.pos += vec3f(0.0, sin(ph * 0.7 + v.uv.y) * 0.08, 0.0) * k + v.nrm.xyz * (sin(ph) * 0.22 * k);
    return o;
  }
  if (id == 12u && sign(v.pos.x) == sign(S.duel.z)) {
    o.pos.x -= S.duel.z * 0.28;
  }
  if (tag == 31u) {
    let pivot = vec3f(0.0, 0.0, 14.48);
    let angle = S.wheel.w * 0.072;
    let axis = mat3x3f(vec3f(cos(angle),0.0,-sin(angle)),vec3f(0,1,0),vec3f(sin(angle),0.0,cos(angle)));
    o.pos = pivot + axis * (v.pos - pivot);
    o.nrm = axis * v.nrm.xyz;
  }
  if (tag == W_ROTATE) {
    o.pos = S.wheel.xyz + rotZ(v.pos - S.wheel.xyz, S.wheel.w);
    o.nrm = rotZ(v.nrm.xyz, S.wheel.w);
    return o;
  }
  if (tag == W_CREW) {
    // arms: turn with the wheel about its axle (material.z = how much a vertex follows),
    // up to about 50 degrees, as a helmsman moves his hands before he re-grips
    let ga = clamp(S.wheel.w, -0.87, 0.87) * k;
    let ap = S.wheel.xyz + rotZ(v.pos - S.wheel.xyz, ga);
    let an = rotZ(v.nrm.xyz, ga);
    // body: stands upright against the roll and pitch of the deck, and breathes;
    // the hands stay on the wheel
    let q = ap - S.crew.xyz;
    let breathe = 1.0 + 0.012 * sin(t * 1.7) * smoothstep(1.0, 1.4, q.y) * (1.0 - smoothstep(1.4, 1.6, q.y));
    let a = (S.crew.w + 0.03 * sin(t * 0.9)) * (1.0 - k);
    let b = S.wind.x * (1.0 - k);
    o.pos = S.crew.xyz + rotX(rotZ(q * vec3f(breathe, 1.0, breathe), a), b);
    o.nrm = rotX(rotZ(an, a), b);
    return o;
  }
  return o;
}

`;

const SHIP_SHADOW = FRAME_WGSL + SHIP_WGSL + NOISE_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> S: Ship;
` + VERTEX_IN + /* wgsl */ `
struct SO { @builtin(position) pos: vec4f, @location(0) lp: vec3f, @location(1) @interpolate(flat) mat: vec4f };
@vertex fn vs(v: VI) -> SO {
  var o: SO;
  o.pos = S.shadowVP * (S.model * vec4f(pose(v).pos, 1.0));
  o.lp = v.pos;
  o.mat = v.mat;
  return o;
}
@fragment fn fs(in: SO) {}
`;

const SHIP = FRAME_WGSL + ATMO_CORE_WGSL + SHIP_WGSL + SHIP_BINDINGS + SKY_RENDER_FUNCS + SHADOW_FUNCS + VERTEX_IN + /* wgsl */ `
const ENV_MAXMIP: f32 = ${ENV_MIPS - 1}.0;

struct VO {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,
  @location(1) nrm: vec3f,
  @location(2) uv: vec2f,
  @location(3) col: vec4f,
  @location(4) @interpolate(flat) mat: vec4f,
  @location(5) ly: f32,          // local height above the design waterline
  @location(7) panel: vec3f,
  @location(6) lp: vec3f,        // rest position in ship space (hole pattern)
};

@vertex fn vs(v: VI) -> VO {
  var o = transform(v);
  // first-person view from the helmsman's eyes: leave out his head, hat and beard
  if (S.p3.z > 0.5 && u32(v.mat.w * 255.0 + 0.5) == W_CREW && v.pos.y > S.p3.w) { o.pos = vec4f(0.0, 0.0, 0.0, 0.0); }
  return o;
}

fn transform(v: VI) -> VO {
  let ps = pose(v);
  var o: VO;
  let w = S.model * vec4f(ps.pos, 1.0);
  o.rel = w.xyz;
  o.pos = F.viewProj * w;
  o.nrm = (S.model * vec4f(ps.nrm, 0.0)).xyz;
  o.lp = v.pos;
  o.uv = v.uv;
  o.panel = v.panel;
  o.col = v.col;
  o.mat = v.mat;
  o.ly = v.pos.y;
  return o;
}

fn h21(p: vec2f) -> f32 {
  return f32(pcgHash(u32(i32(p.x) + 4096) * 1664525u + pcgHash(u32(i32(p.y) + 4096)))) / 4294967296.0;
}
fn srgbToLin(c: vec3f) -> vec3f { return pow(c, vec3f(2.2)); }
// anti-aliased thin line at the edges of a unit cell (x and w in cell units, aa = pixel
// footprint in cell units; derivatives are taken up front, outside the material branches)
fn cellLine(x: f32, w: f32, aa: f32) -> f32 {
  let f = fract(x);
  let d = min(f, 1.0 - f);
  return (1.0 - smoothstep(w - aa, w + aa, d)) * (1.0 - smoothstep(0.15, 0.5, aa));
}
fn ggx(NdH: f32, a: f32) -> f32 {
  let a2 = a * a;
  let d = NdH * NdH * (a2 - 1.0) + 1.0;
  return a2 / (PI * d * d);
}
fn smithG(NdV: f32, NdL: f32, a: f32) -> f32 {
  let k = a * 0.5;
  return (NdV / (NdV * (1.0 - k) + k)) * (NdL / (NdL * (1.0 - k) + k));
}
// Texture-space relief in world units. Derivatives are taken by the caller before branching.
fn fleetRelief(N: vec3f, dx: vec3f, dy: vec3f, hx: f32, hy: f32) -> vec3f {
  let a = cross(dy,N);
  let b = cross(N,dx);
  let d = dot(dx,a);
  let correction = (a*hx+b*hy)*sign(d);
  return normalize(N - correction / max(abs(d),0.00001));
}

// Mirror image of the ship in the sea plane, for the water reflection: placed mirrored,
// but shaded at its real position as seen from the mirrored eye.
@vertex fn vsRefl(v: VI) -> VO {
  var o = transform(v);
  let m = S.p3.x;
  o.pos = F.viewProj * vec4f(o.rel.x, 2.0 * m - o.rel.y, o.rel.z, 1.0);
  return o;
}

@fragment fn fs(in: VO, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  let dist = length(in.rel);
  return vec4f(shade(in, front, -in.rel / dist, dist), 1.0);
}

@fragment fn fsRefl(in: VO, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  let eye = vec3f(0.0, 2.0 * S.p3.x, 0.0);
  let d = eye - in.rel;
  let dist = length(d);
  let c = shade(in, !front, d / dist, dist);
  // only what stands above the water is mirrored; the higher a point, the more the
  // rough sea scatters its reflection, so tall rigging fades out
  let h = in.rel.y - S.p3.x;
  if (h < 0.0) { discard; }
  return vec4f(c, exp(-max(h - 2.5, 0.0) / 7.0));
}

fn shade(in: VO, front: bool, V: vec3f, dist: f32) -> vec3f {
  let id = matId(in.mat);
  var N = normalize(in.nrm);
  if (!front) { N = -N; }
  let L = F.sunDir.xyz;
  let uv = in.uv;
  let fu = fwidth(uv.x);
  let fv = fwidth(uv.y);

  let panelDx=dpdx(in.panel.xy);
  let panelDy=dpdy(in.panel.xy);
  let uvDx=dpdx(uv);
  let uvDy=dpdy(uv);
  let pDx=dpdx(in.rel);
  let pDy=dpdy(in.rel);
  // Derivatives must be evaluated before branching on the per-triangle material id.
  let woodBend = in.lp.y - 0.0037 * in.lp.z * in.lp.z;
  let woodV = woodBend / 0.29;
  let woodAV = fwidth(woodV);
  let fleetWoodUV = vec2f(uv.x / 8.8, select(uv.y,woodBend,id==16u) / 1.44);
  let course=floor(uv.y/.2);
  let grainUV=vec2f(uv.x/2.9+.317*course,uv.y/1.2+.217*course);
  let grainMap=textureSampleGrad(deckGrain,sampC,fract(grainUV),uvDx*vec2f(1./2.9,1./1.2),uvDy*vec2f(1./2.9,1./1.2)).rgb;
  let fleetClothUV = vec2f(uv.x / 2.55, uv.y / 2.68);
  let woodFinish = textureSampleGrad(fleetTimber,sampC,fract(fleetWoodUV),dpdx(fleetWoodUV),dpdy(fleetWoodUV));
  let linenFinish = textureSampleGrad(fleetLinen,sampC,fract(fleetClothUV),dpdx(fleetClothUV),dpdy(fleetClothUV));
  let foldMask=sin(PI*in.panel.x)*sin(PI*in.panel.y);
  let clothFold=foldMask*(.12*sin(in.panel.y*15.0+in.panel.x*3.0)+.08*sin(in.panel.x*11.0-in.panel.y*2.0));
  let relief = select(woodFinish.g*.019,linenFinish.g*.012+clothFold*select(0.,1.,in.panel.z>.01),id==2u||id==8u);
  let reliefX=dpdx(relief);
  let reliefY=dpdy(relief);
  var alb = srgbToLin(in.col.rgb);
  if (id==15u) {
    alb=srgbToLin(textureSampleGrad(dragonAlbedo,sampC,uv,uvDx,uvDy).rgb);
    // V7's authored mask brings back red wood through worn broad gilding on the nose.
    // The protected lip, horns and eyes keep the original atlas. V6 carries zero here.
    let patina=in.mat.z;
    let oldWood=vec3f(.83,.52,.45);
    let grain=gnoise(vec2f((in.lp.z+.22*in.lp.y)*13.0,(in.lp.y+.09*in.lp.z)*92.0));
    let grainAmount=1.0-smoothstep(.07,.35,max(length(pDx),length(pDy)));
    alb *= mix(vec3f(1.0),oldWood*(.91+.13*mix(.5,grain,grainAmount)),patina);
  }
  var rough = max(in.mat.y, 0.05);
  var metal = 0.0;
  var ao = in.col.a;
  var emis = vec3f(0.0);
  var trans = 0.0;
  var wet = 0.0;

  if (id == 13u) { emis += vec3f(1.0, 0.34, 0.045) * (0.35 + 3.0 * S.duel.w); }
  emis += vec3f(0.72, 0.17, 0.045) * S.duel.y * S.duel.y;
  if (id == 16u) {
    // V4 only: gently swept courses, staggered narrow butt joints, and restrained exposed lips.
    let bend = woodBend;
    let v = woodV;
    let row = floor(v);
    let gap = (0.22 + h21(vec2f(row,17.0))*0.64) * 3.7;
    let u = (uv.x + gap) / 3.7;
    let seg = floor(u);
    let av = woodAV;
    let detail = 1.0 - smoothstep(0.20, 0.76, av);
    let caulk = max(cellLine(v,0.020,av),cellLine(u,0.0028,fu/3.7));
    let fibre = gnoise(vec2f((uv.x+gap)*1.26,bend*47.0+row*3.0));
    let board = 0.79 + 0.39*h21(vec2f(row,seg));
    let chipped = smoothstep(.68,.93,gnoise(vec2f(uv.x*4.6,row*.43)));
    let lip = max(0.0,cellLine(v,0.087,av)-caulk) * (.135 + .50*chipped);
    let pigment = mix(1.0,board*(.92+.23*fibre),detail);
    alb *= pigment * (1.0-.67*caulk*detail);
    alb += srgbToLin(vec3f(.40,.265,.175)) * lip * detail * smoothstep(.25,1.15,in.ly);
    rough = clamp(rough + .075*(fibre-.5) + caulk*.12, .55, .98);
  } else if (id == 0u || id == 1u || id == 6u || id == 10u) {
    // planking: rows across v, butt joints along u, per-plank tint, grain, caulked seams
    let pw = select(select(0.24, 0.2, id == 1u), 0.4, id == 10u);
    let pl = select(5.5, 1.2, id == 10u);
    let row = floor(uv.y / pw);
    let off = h21(vec2f(row, 7.0)) * pl;
    let seg = floor((uv.x + off) / pl);
    let tint = 0.78 + 0.4 * h21(vec2f(row, seg));
    let grain = gnoise(vec2f((uv.x + off) * 1.3, uv.y * 38.0 + row * 3.1)) * 0.5
              + gnoise(vec2f((uv.x + off) * 7.0, uv.y * 90.0)) * 0.25;
    let detail = 1.0 - smoothstep(0.2, 1.0, fv / pw);
    let seam = max(cellLine(uv.y / pw, 0.035, fv / pw), cellLine((uv.x + off) / pl, 0.004, fu / pl));
    var k = mix(1.0, tint * (1.0 + grain * 0.35), detail);
    if (id == 6u) { k = mix(1.0, 0.92 + 0.16 * h21(vec2f(row, seg)) + grain * 0.1, detail); }
    alb *= k * (1.0 - 0.65 * seam * detail);
    rough = clamp(rough + grain * 0.15, 0.05, 1.0);
    if (id == 10u) { metal = 0.35; }
  } else if (id == 2u || id == 8u) {
    let sailTag = u32(in.mat.w * 255.0 + .5);
    if (id == 2u && sailTag >= 21u && sailTag <= 23u && S.livery.x < 0.5) {
      let height = array<f32,3>(10.2,19.05,10.6)[sailTag-21u];
      let hemUV = vec2f(fract(uv.x / 3.75),clamp((uv.y/height-.78)/.22,0.002,0.998));
      var color = textureSampleGrad(paintedHem,sampC,hemUV,uvDx*vec2f(1/3.75,1/(height*.22)),uvDy*vec2f(1/3.75,1/(height*.22))).rgb;
      if (S.duel.x > 1.5 && color.g > color.r+.025) {
        color = vec3f(color.g*.98, color.r*.90, color.r*.80);
      }
      alb = srgbToLin(color);
    }
    // canvas: sewn cloths, weave, weather stains; light passes through
    let cloths = cellLine(uv.x / 0.62, 0.02, fu / 0.62) * 0.5;
    let weave = gnoise(uv * vec2f(160.0, 160.0)) * (1.0 - smoothstep(0.004, 0.02, fu));
    let stain = gnoise(uv * 0.35) * 0.5 + gnoise(uv * 1.3 + 5.0) * 0.25;
    alb *= (1.0 - cloths * 0.25) * (0.92 + weave * 0.08) * (0.9 + stain * 0.35);
    if (id == 8u && S.duel.x > 0.5) {
      let flagColor = select(vec3f(0.025, 0.43, 0.58), vec3f(0.76, 0.075, 0.026), S.duel.x > 1.5);
      var dyed=flagColor;
      if(S.livery.x>.5){
        dyed=select(vec3f(.015,.16,.26),vec3f(.55,.034,.016),S.duel.x>1.5);
        let binding=1.-smoothstep(.025,.063,abs(uv.y-.075));
        dyed=mix(dyed,vec3f(.66,.35,.085),binding*.74);
      }
      alb = dyed * (0.92 + weave * 0.08 + stain * 0.20);
      emis += dyed * select(.2,.035,S.livery.x>.5);
    }
    trans = select(0.3, 0.12, id == 8u);
  } else if (id == 3u) {
    let tw = sin((uv.x * 40.0 + uv.y * 25.0) * 6.2832);
    if(S.wind.w<0.5) { alb *= 0.85 + 0.15 * tw * (1.0 - smoothstep(0.05, 0.2, fu * 40.0)); }
  } else if (id == 4u) {
    rough = max(rough, 0.35);
    metal = 0.6;
  } else if (id == 5u) {
    metal = 1.0;
  } else if (id == 7u) {
    let fl = 0.85 + 0.15 * S.p0.z;
    if (S.wind.w > 0.5) {
      // Rich honey-amber candlelight for recessed cabin windows & glowing lanterns;
      // keeps warm chroma below AgX highlight-whitening instead of washing to cream cardboard.
      let isLantern = smoothstep(0.072, 0.092, in.mat.z);
      let paneGrad = 0.72 + 0.36 * fract(in.lp.y * 0.85 + 0.35);
      let amber = mix(vec3f(1.0, 0.31, 0.032), vec3f(1.0, 0.35, 0.042), isLantern);
      let power = mix(in.mat.z * 21.0 * paneGrad, in.mat.z * 15.5, isLantern);
      emis += amber * (power * fl);
      alb *= 0.05;
      rough = 0.92;
    } else {
      emis += vec3f(1.0, 0.52, 0.18) * (in.mat.z * 26.0 * fl);
      alb *= 0.2;
    }
  } else if (id == 9u) {
    let grain = gnoise(vec2f(uv.x * 1.6, uv.y * 30.0)) * (1.0 - smoothstep(0.02, 0.1, fv));
    alb *= 0.9 + grain * 0.25;
  }

  if (S.wind.w > 0.5) {
    if (id==0u || id==1u || id==3u || id==6u || id==16u) {
      let paint = id==3u;
      let plank = id==0u || id==16u;
      let finish = select(.36+woodFinish.r*.91,.63+woodFinish.r*.64,paint);
      let streak = 1.0 - woodFinish.b * select(.15,.30,plank);
      alb *= finish * streak * vec3f(1.055,1.002,.93);
      if(id==1u){
        let fiber=srgbToLin(grainMap);
        // Authored deck color already contains the plank courses and caulk.
        alb *= mix(vec3f(1.0),clamp(fiber / vec3f(.24,.16,.10),vec3f(.28),vec3f(1.75)),.78);
      }
      rough = clamp(rough + .18*woodFinish.b - .07*woodFinish.r,.44,.98);
      if(paint){
        let value=dot(alb,vec3f(.2126,.7152,.0722));
        alb=max(vec3f(.002),vec3f(.88*value)+(alb-vec3f(value))*1.20);
        rough=clamp(rough*.70,.27,.56);
      }
      N = fleetRelief(N,pDx,pDy,reliefX,reliefY);
    } else if(id==4u){
      let wear=gnoise(in.lp.xz*3.2+in.lp.xy*1.8);
      alb*=vec3f(.99,.79,.51)*(.86+.17*wear);
      metal=.77;
      rough=clamp(rough*.65+.09*wear,.25,.52);
    } else if (id==2u || id==8u) {
      if(id==2u && S.livery.x>.5 && in.panel.z>.01){
        let cell=u32(S.livery.x)-1u;
        let isMain=in.panel.z>.75;
        let size=vec2f(6.,5.);
        let q=clamp(in.panel.xy,vec2f(.004),vec2f(.996));
        let colIdx=f32(cell%3u)+select(3.,0.,isMain);
        let tile=(vec2f(colIdx,f32(cell/3u))+q)/size;
        let design=textureSampleGrad(sailLivery,sampC,tile,panelDx/size,panelDy/size).rgb;
        let painted=srgbToLin(design);
        // Apply tactile cloth texture, stitched seams & fold trough darkening ON TOP of livery
        let seam=cellLine(uv.x / 0.62, 0.02, fu / 0.62);
        let battenShade=0.90 + 0.14 * sin(in.panel.y * PI * 7.0);
        let foldShade=0.92 + 0.22 * clothFold;
        let clothTex=(0.76 + 0.36 * linenFinish.r) * (1.0 - 0.15 * linenFinish.b) * (1.0 - 0.14 * seam) * battenShade * foldShade;
        // Calibrate painted cloth into physical matte fabric albedo (prevents AgX highlight washout)
        alb=mix(alb, painted * clothTex * 0.72, 0.96);
        rough=max(rough, 0.92);
      } else {
        let warmed = vec3f(1.08,.954,.77);
        alb *= (.56 + linenFinish.r*.65) * mix(vec3f(1.0),warmed,select(.7,.2,id==8u));
      }
      N = fleetRelief(N,pDx,pDy,reliefX,reliefY);
      trans *= select(0.75, 1.45, id == 2u && S.livery.x > .5);
    } else if (id==17u && S.livery.x>=10.0){
      let cell=S.livery.x-10.;
      let tile=(vec2f(cell,4.)+clamp(vec2f(uv.x,1.-uv.y),vec2f(.004),vec2f(.996)))/vec2f(6.,5.);
      let badge=textureSampleGrad(sailLivery,sampC,tile,uvDx*vec2f(1./6.,-.2),uvDy*vec2f(1./6.,-.2)).rgb;
      let gilt=smoothstep(.12,.46,max(badge.r,badge.g));
      alb=mix(vec3f(.038,.023,.013),srgbToLin(badge),gilt);
      metal=.12+.62*gilt;
      rough=.48-.14*gilt;
    } else if (id==15u) {
      // Preserve the full imported relief texture. Warm the highlight rather than painting it flat.
      alb *= vec3f(.67,.56,.50);
      rough = mix(.67,.82,clamp(1.0 - alb.g * 3.2,0.0,1.0));
      metal = clamp((alb.r-alb.b)*.38,0.0,.23);
    }
  }

  // weather: rain and spray streaks run down the timber
  if (id == 0u || id == 6u || id == 9u || id == 1u) {
    let streak = gnoise(vec2f((in.lp.x + in.lp.z) * 2.2, in.lp.y * 0.22)) + 0.4 * gnoise(vec2f((in.lp.x - in.lp.z) * 7.0, in.lp.y * 0.9));
    alb *= 1.0 - 0.32 * smoothstep(0.05, 0.55, streak);
  }
  // the hull is dark and glossy where the sea washes over it
  wet = 1.0 - smoothstep(0.2, 1.4, in.ly);
  alb *= mix(1.0, 0.55, wet);
  rough = mix(rough, 0.18, wet);

  // ---- lighting ----
  let sunE = sunIlluminance() * sunVis[0];
  let NdL = dot(N, L);
  let sh = sunShadow(in.rel + L * 0.06 + N * 0.03, 1.6);
  let a = rough * rough;
  let H = normalize(V + L);
  let NdV = max(dot(N, V), 1e-3);
  let NdH = max(dot(N, H), 0.0);
  let f0 = mix(vec3f(0.04), alb, metal);
  let Fs = f0 + (vec3f(1.0) - f0) * pow(1.0 - max(dot(V, H), 0.0), 5.0);
  let nl = max(NdL, 0.0);
  let specSun = Fs * ggx(NdH, a) * smithG(NdV, nl, a) / (4.0 * NdV + 1e-3) * nl;
  let diff = alb * (1.0 - metal) / PI;
  var col = (diff * nl + specSun) * sunE * sh;
  // light through the canvas when the sun is behind it
  let isFleetSail = (id == 2u && S.wind.w > 0.5 && S.livery.x > 0.5);
  let transSh = select(sh, mix(0.45, 1.0, sh), isFleetSail);
  col += alb * sunE * (trans * max(-NdL, 0.0) * transSh / PI) * vec3f(1.0, 0.86, 0.68);

  // sky light (diffuse irradiance from the blurred environment) + bounce from the sea
  let skyIrr = textureSampleLevel(envCube, sampC, normalize(N + vec3f(0.0, 0.25, 0.0)), ENV_MAXMIP).rgb;
  let seaIrr = textureSampleLevel(envCube, sampC, vec3f(0.0, 1.0, 0.0), ENV_MAXMIP).rgb * 0.12;
  // Matte woven sailcloth absorbs grazing sky glare and keeps indigo/emerald/crimson pure without cyan washout.
  let skyLum = dot(skyIrr, vec3f(0.2126, 0.7152, 0.0722));
  let sailSky = mix(skyIrr, vec3f(skyLum) * vec3f(1.01, 1.00, 0.96), 0.35);
  let irrBase = mix(seaIrr, select(skyIrr * 1.6, sailSky * 0.96, isFleetSail), smoothstep(-0.6, 0.4, N.y));
  let shelteredFill=select(1.,mix(.60,.90,sh),S.livery.x>.5);
  let sailFillBoost = select(1.0 + trans * 0.4, 1.0, isFleetSail);
  col += diff * PI * irrBase * ao * shelteredFill * sailFillBoost;
  // environment reflection
  var R = reflect(-V, N);
  let below = R.y < 0.0;
  R.y = abs(R.y);
  let envLod = clamp(rough * ENV_MAXMIP, 0.0, ENV_MAXMIP);
  var env = textureSampleLevel(envCube, sampC, normalize(R), envLod).rgb;
  if (below) { env *= 0.18; }
  let Fe = f0 + (max(vec3f(1.0 - rough), f0) - f0) * pow(1.0 - NdV, 5.0);
  // Coarse cloth and glowing amber glass do not reflect bright blue sky sheets like glossy lacquer.
  let envScale = select(1.0, 0.08, isFleetSail || (id == 7u && S.wind.w > 0.5));
  col += env * Fe * ao * ao * envScale;

  // stern lanterns: warm point lights on nearby planks and sails
  for (var i = 0; i < ${MAX_LANTERNS}; i++) {
    let lp = S.lant[i];
    if (lp.w <= 0.0) { continue; }
    let d = lp.xyz - in.rel;
    let d2 = dot(d, d);
    let ld = d * inverseSqrt(d2);
    let wrap = max(dot(N, ld) * 0.8 + 0.2, 0.0);
    col += diff * PI * vec3f(1.0, 0.5, 0.17) * (lp.w * S.p0.z * wrap / (d2 + 0.4));
  }
  // Cold fill on wet wood and cloth during the reef squall. Warm lamps remain emissive.
  let moon = (F.camUp.w - select(0.0,2.0,F.camUp.w>=3.0));
  let sideKey = max(0.0,dot(N,normalize(vec3f(-.62,.74,.25))));
  col += alb * vec3f(.135,.225,.38) * (.70+sideKey*.85) * moon * mix(.50,1.0,ao);
  col += emis;

  // aerial perspective, same as the sea
  let T = exp(-max(F.fogExt.rgb, vec3f(F.fogExt.w)) * dist);
  let hz = normalize(vec3f(-V.x, max(-V.y, 0.002), -V.z));
  col = col * T + skyAtmo(hz) * (1.0 - T);
  return col;
}
`;

// Water height at up to 16 points (world xz in P), inverting the horizontal displacement.
const SHIP_PROBE = FRAME_WGSL + /* wgsl */ `
struct Pts { p: array<vec4f, ${SHIP_PROBES / 2}> };
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<uniform> P: Pts;
@group(0) @binding(2) var dispTex: texture_2d_array<f32>;
@group(0) @binding(3) var samp: sampler;
@group(0) @binding(4) var<storage, read_write> outH: array<f32, ${SHIP_PROBES}>;
fn dispAt(xz: vec2f) -> vec3f {
  var d = vec3f(0.0);
  for (var c = 0u; c < ${CASCADES}u; c++) {
    d += textureSampleLevel(dispTex, samp, xz * F.cascInvL[c >> 2u][c & 3u], c, 0.0).xyz;
  }
  return d;
}
@compute @workgroup_size(${SHIP_PROBES})
fn main(@builtin(local_invocation_index) k: u32) {
  let q = P.p[k >> 1u];
  let goal = select(q.xy, q.zw, (k & 1u) == 1u);
  var x0 = goal;
  for (var i = 0; i < 4; i++) {
    let d = dispAt(x0);
    x0 = goal - d.xz;
  }
  outH[k] = dispAt(x0).y;
}
`;


// js/wgsl/sim.js
// FFT ocean simulation (Tessendorf) — 4 cascades of 256^2.


const SIM_STRUCT = /* wgsl */ `
const N: u32 = ${N}u;
const LOGN: u32 = ${LOGN}u;
const PI: f32 = 3.14159265358979;
const GRAV: f32 = 9.81;
const SURF: f32 = 7.4e-5;   // surface tension / density

struct Sim {
  L:          array<vec4f, 2>,  // patch size per cascade ([c>>2][c&3])
  kMin:       array<vec4f, 2>,
  kMax:       array<vec4f, 2>,
  foamDecay:  array<vec4f, 2>,  // 1/s per cascade
  foamThresh: array<vec4f, 2>,  // Jacobian threshold per cascade
  wind:       vec4f,  // U10 m/s, direction rad, fetch m, gamma
  swell:      vec4f,  // Hs m, direction rad, peak omega, spreading exponent
  misc:       vec4f,  // choppiness, short wave cut (m), loop period s, seed
  timeP:      vec4f,  // time (looped), dt, foam gain, spectrum gain
};
@group(0) @binding(0) var<uniform> S: Sim;

fn waveVec(x: u32, y: u32, L: f32) -> vec2f {
  let nx = select(i32(x), i32(x) - i32(N), x >= N / 2u);
  let ny = select(i32(y), i32(y) - i32(N), y >= N / 2u);
  return vec2f(f32(nx), f32(ny)) * (2.0 * PI / L);
}
fn omegaOf(k: f32) -> f32 { return sqrt(GRAV * k + SURF * k * k * k); }
fn dOmegaOf(k: f32) -> f32 { return (GRAV + 3.0 * SURF * k * k) / (2.0 * omegaOf(k)); }
fn cmul(a: vec2f, b: vec2f) -> vec2f { return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
fn mulI(a: vec2f) -> vec2f { return vec2f(-a.y, a.x); }
`;

const SIM_INIT = SIM_STRUCT + NOISE_WGSL + /* wgsl */ `
@group(0) @binding(1) var<storage, read_write> h0: array<vec4f>;

fn rand01(s: u32) -> f32 { return (f32(pcgHash(s) >> 8u) + 0.5) / 16777216.0; }
fn gauss2(seed: u32) -> vec2f {
  let u1 = rand01(seed * 2u + 17u);
  let u2 = rand01(seed * 2u + 18u + pcgHash(seed));
  let r = sqrt(-2.0 * log(u1));
  let a = 2.0 * PI * u2;
  return r * vec2f(cos(a), sin(a));
}
fn wrapAngle(a: f32) -> f32 {
  var x = a;
  x = x - 2.0 * PI * floor((x + PI) / (2.0 * PI));
  return x;
}
fn jonswap(w: f32, wp: f32, alpha: f32, gamma: f32) -> f32 {
  let sigma = select(0.09, 0.07, w <= wp);
  let d = (w - wp) / (sigma * wp);
  let r = exp(-0.5 * d * d);
  let q = wp / w;
  let q2 = q * q;
  return alpha * GRAV * GRAV / (w * w * w * w * w) * exp(-1.25 * q2 * q2) * pow(gamma, r);
}
// Donelan-Banner directional spreading (normalised over [-pi, pi])
fn donelanBanner(theta: f32, w: f32, wp: f32) -> f32 {
  let ratio = w / wp;
  var beta: f32;
  if (ratio < 0.95) {
    beta = 2.61 * pow(ratio, 1.3);
  } else if (ratio < 1.6) {
    beta = 2.28 * pow(ratio, -1.3);
  } else {
    let eps = -0.4 + 0.8393 * exp(-0.567 * log(ratio * ratio));
    beta = pow(10.0, eps);
  }
  let sh = 1.0 / cosh(clamp(beta * theta, -20.0, 20.0));
  return beta / (2.0 * tanh(beta * PI)) * sh * sh;
}
// cos^2s(theta/2) spreading, normalised
fn cosSpread(theta: f32, s: f32) -> f32 {
  let q = sqrt(s + 0.25) / (2.0 * sqrt(PI));
  return q * pow(abs(cos(theta * 0.5)), 2.0 * s);
}

fn spectrum(k: vec2f) -> f32 {
  let kl = length(k);
  let w = omegaOf(kl);
  let theta = atan2(k.y, k.x);
  // fetch-limited wind sea (JONSWAP)
  let U = S.wind.x;
  let F = S.wind.z;
  var Sw = 0.0;
  if (U > 0.1) {
    let alpha = 0.076 * pow(U * U / (F * GRAV), 0.22);
    let wp = 22.0 * pow(GRAV * GRAV / (U * F), 1.0 / 3.0);
    Sw = jonswap(w, wp, alpha, S.wind.w) * donelanBanner(wrapAngle(theta - S.wind.y), w, wp);
  }
  // swell: narrow, long-crested JONSWAP
  if (S.swell.x > 0.001) {
    let ws = S.swell.z;
    let gs = 6.0;
    let hs4 = S.swell.x * 0.25;
    let alphaS = hs4 * hs4 * 5.0 * ws * ws * ws * ws / (GRAV * GRAV) * (1.0 - 0.287 * log(gs));
    Sw += jonswap(w, ws, alphaS, gs) * cosSpread(wrapAngle(theta - S.swell.y), S.swell.w);
  }
  // damp the very shortest waves
  let sc = S.misc.y;
  Sw *= exp(-kl * kl * sc * sc);
  return Sw * dOmegaOf(kl) / kl * S.timeP.w;
}

fn amplitude(k: vec2f, c: u32) -> f32 {
  let kl = length(k);
  if (kl < 1e-5 || kl < S.kMin[c >> 2u][c & 3u] || kl >= S.kMax[c >> 2u][c & 3u]) { return 0.0; }
  let dk = 2.0 * PI / S.L[c >> 2u][c & 3u];
  // the finest cascades are toned down (they otherwise read as crumpled foil)
  let g = select(1.0, select(0.85, 0.6, c == 5u), c >= 4u);
  return sqrt(max(spectrum(k), 0.0)) * dk * 0.5 * g;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let c = id.z;
  let L = S.L[c >> 2u][c & 3u];
  let k = waveVec(id.x, id.y, L);
  let mx = (N - id.x) % N;
  let my = (N - id.y) % N;
  let seed = u32(S.misc.w) * 7919u + c * 1000003u;
  let a = gauss2(seed + (id.y * N + id.x)) * amplitude(k, c);
  let b = gauss2(seed + (my * N + mx)) * amplitude(-k, c);
  h0[(c * N + id.y) * N + id.x] = vec4f(a, b.x, -b.y);
}
`;

const SIM_EVOLVE = SIM_STRUCT + /* wgsl */ `
@group(0) @binding(1) var<storage, read> h0: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> specA: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> specB: array<vec4f>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let c = id.z;
  let idx = (c * N + id.y) * N + id.x;
  let k = waveVec(id.x, id.y, S.L[c >> 2u][c & 3u]);
  let kl = length(k);
  if (kl < 1e-5) {
    specA[idx] = vec4f(0.0);
    specB[idx] = vec4f(0.0);
    return;
  }
  let w0 = 2.0 * PI / S.misc.z;
  let w = floor(omegaOf(kl) / w0) * w0;
  let ph = w * S.timeP.x;
  let e = vec2f(cos(ph), sin(ph));
  let H0 = h0[idx];
  // h0(k) travels along +k: h(k,t) = h0(k) e^{-iwt} + conj(h0(-k)) e^{iwt}
  let h = cmul(H0.xy, vec2f(e.x, -e.y)) + cmul(H0.zw, e);
  let ih = mulI(h);
  let lam = S.misc.x;
  let ik = 1.0 / kl;
  let Dx = ih * (lam * k.x * ik);
  let Dz = ih * (lam * k.y * ik);
  let jxz = h * (-lam * k.x * k.y * ik);
  let sx = ih * k.x;
  let sz = ih * k.y;
  let jxx = h * (-lam * k.x * k.x * ik);
  let jzz = h * (-lam * k.y * k.y * ik);
  specA[idx] = vec4f(Dx + mulI(Dz), h + mulI(jxz));
  specB[idx] = vec4f(sx + mulI(sz), jxx + mulI(jzz));
}
`;

const FFT_CORE = /* wgsl */ `
const N: u32 = ${N}u;
const LOGN: u32 = ${LOGN}u;
const PI: f32 = 3.14159265358979;
var<workgroup> wa: array<vec4f, ${N}>;
var<workgroup> wb: array<vec4f, ${N}>;
fn cmul(a: vec2f, b: vec2f) -> vec2f { return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
fn bitrev(i: u32) -> u32 { return reverseBits(i) >> (32u - LOGN); }
// In-place radix-2 inverse FFT over shared memory (input already bit-reversed).
fn butterflies(t: u32) {
  for (var s = 0u; s < LOGN; s++) {
    let half = 1u << s;
    let pos = t & (half - 1u);
    let i0 = ((t >> s) << (s + 1u)) + pos;
    let i1 = i0 + half;
    let ang = PI * f32(pos) / f32(half);
    let w = vec2f(cos(ang), sin(ang));
    let a0 = wa[i0]; let a1 = wa[i1];
    let b0 = wb[i0]; let b1 = wb[i1];
    let ta = vec4f(cmul(a1.xy, w), cmul(a1.zw, w));
    let tb = vec4f(cmul(b1.xy, w), cmul(b1.zw, w));
    wa[i0] = a0 + ta; wa[i1] = a0 - ta;
    wb[i0] = b0 + tb; wb[i1] = b0 - tb;
    workgroupBarrier();
  }
}
`;

const FFT_ROWS = FFT_CORE + /* wgsl */ `
@group(0) @binding(0) var<storage, read> inA: array<vec4f>;
@group(0) @binding(1) var<storage, read> inB: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> outA: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> outB: array<vec4f>;

@compute @workgroup_size(${N / 2})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let base = (wg.z * N + wg.x) * N;
  let e0 = t;
  let e1 = t + N / 2u;
  wa[bitrev(e0)] = inA[base + e0];
  wa[bitrev(e1)] = inA[base + e1];
  wb[bitrev(e0)] = inB[base + e0];
  wb[bitrev(e1)] = inB[base + e1];
  workgroupBarrier();
  butterflies(t);
  outA[base + e0] = wa[e0];
  outA[base + e1] = wa[e1];
  outB[base + e0] = wb[e0];
  outB[base + e1] = wb[e1];
}
`;

// Column pass + final assembly (displacement / derivative / slope-moment textures).
const FFT_COLS = FFT_CORE + /* wgsl */ `
@group(0) @binding(0) var<storage, read> inA: array<vec4f>;
@group(0) @binding(1) var<storage, read> inB: array<vec4f>;
@group(0) @binding(2) var dispOut: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(3) var derivOut: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(4) var momOut: texture_storage_2d_array<rgba16float, write>;

fn emit(x: u32, y: u32, c: u32, a: vec4f, b: vec4f) {
  // a = (Dx, Dz, Dy, jxz), b = (sx, sz, jxx, jzz)
  let p = vec2u(x, y);
  textureStore(dispOut, p, c, vec4f(a.x, a.z, a.y, a.w));
  textureStore(derivOut, p, c, b);
  textureStore(momOut, p, c, vec4f(b.x * b.x, b.y * b.y, b.x * b.y, 0.0));
}

@compute @workgroup_size(${N / 2})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let x = wg.x;
  let c = wg.z;
  let e0 = t;
  let e1 = t + N / 2u;
  let i0 = (c * N + e0) * N + x;
  let i1 = (c * N + e1) * N + x;
  wa[bitrev(e0)] = inA[i0];
  wa[bitrev(e1)] = inA[i1];
  wb[bitrev(e0)] = inB[i0];
  wb[bitrev(e1)] = inB[i1];
  workgroupBarrier();
  butterflies(t);
  emit(x, e0, c, wa[e0], wb[e0]);
  emit(x, e1, c, wa[e1], wb[e1]);
}
`;

// Box-filter mip generation for the three simulation textures (array of cascades).
const SIM_MIPS = /* wgsl */ `
@group(0) @binding(0) var srcA: texture_2d_array<f32>;
@group(0) @binding(1) var srcB: texture_2d_array<f32>;
@group(0) @binding(2) var srcC: texture_2d_array<f32>;
@group(0) @binding(3) var dstA: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(4) var dstB: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(5) var dstC: texture_storage_2d_array<rgba16float, write>;

fn box(t: texture_2d_array<f32>, p: vec2i, l: u32) -> vec4f {
  return 0.25 * (textureLoad(t, p, l, 0) + textureLoad(t, p + vec2i(1, 0), l, 0) +
                 textureLoad(t, p + vec2i(0, 1), l, 0) + textureLoad(t, p + vec2i(1, 1), l, 0));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(dstA);
  if (id.x >= size.x || id.y >= size.y) { return; }
  let p = vec2i(id.xy) * 2;
  textureStore(dstA, id.xy, id.z, box(srcA, p, id.z));
  textureStore(dstB, id.xy, id.z, box(srcB, p, id.z));
  textureStore(dstC, id.xy, id.z, box(srcC, p, id.z));
}
`;

// Tileable foam micro-structure: R = bubble lace (multi-scale Worley edges),
// G = finer lace, B = soft fbm density, A = streak noise.
const FOAM_TEX = NOISE_WGSL + PERIODIC_WGSL + /* wgsl */ `
@group(0) @binding(0) var dst: texture_storage_2d<rgba8unorm, write>;
const SIZE: f32 = 512.0;

fn h2(i: vec2i, salt: u32) -> vec2f {
  let h = pcgHash((u32(i.x) * 73856093u) ^ pcgHash(u32(i.y) * 19349663u + salt));
  let h2v = pcgHash(h + 0x9e3779b9u);
  return vec2f(f32(h >> 8u), f32(h2v >> 8u)) / 16777216.0;
}
// "swiss cheese" foam: 1 in foam material, 0 inside bubbles; per-bubble radius
fn bubbles(uv: vec2f, period: i32, salt: u32, rmin: f32, rmax: f32) -> f32 {
  let w = vec2f(pfbm(uv * f32(period) * 0.5, period / 2, 3), pfbm(uv * f32(period) * 0.5 + 17.0, period / 2, 3));
  let p = uv * f32(period) + w * 0.9;
  let ip = vec2i(floor(p));
  let fp = p - floor(p);
  var v = 9.0;
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      let o = vec2i(i, j);
      let cell = ((ip + o) % period + period) % period;
      let hh = h2(cell, salt);
      let r = vec2f(o) + hh * 0.9 + 0.05 - fp;
      let rad = mix(rmin, rmax, h2(cell, salt + 7u).x);
      v = min(v, length(r) / rad);
    }
  }
  return smoothstep(0.8, 1.25, v);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let uv = (vec2f(id.xy) + 0.5) / SIZE;
  // irregular holes from warped fbm (big sheets with ragged openings) ...
  let w1 = vec2f(pfbm(uv * 5.0, 5, 3), pfbm(uv * 5.0 + vec2f(3.7, 9.1), 5, 3));
  let m1 = smoothstep(-0.14, 0.06, pfbm(uv * 10.0 + w1 * 1.4, 10, 5));
  let w2 = vec2f(pfbm(uv * 12.0 + 1.3, 12, 2), pfbm(uv * 12.0 + 7.9, 12, 2));
  let m2 = smoothstep(-0.16, 0.04, pfbm(uv * 27.0 + w2 * 0.9, 27, 4));
  // ... plus small round bubbles
  let b3 = bubbles(uv, 29, 37u, 0.06, 0.45);
  let b4 = bubbles(uv, 61, 53u, 0.05, 0.42);
  let dens = pfbm(uv * 4.0, 4, 5) * 0.5 + 0.5;
  let fineD = pfbm(uv * 16.0, 16, 3) * 0.5 + 0.5;
  let big = m1 * (0.55 + 0.45 * m2) * (0.75 + 0.25 * b3);
  let fine = 0.45 + 0.55 * b3 * (0.7 + 0.3 * b4);
  let streak = pfbm(uv * vec2f(4.0, 16.0), 4, 5) * 0.5 + 0.5;
  textureStore(dst, id.xy, vec4f(clamp(big * 0.6 + dens * 0.4, 0.0, 1.0), clamp(fine * 0.8 + fineD * 0.2, 0.0, 1.0), dens, streak));
}
`;

const RGBA8_MIPS = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(dst);
  if (id.x >= size.x || id.y >= size.y) { return; }
  let p = vec2i(id.xy) * 2;
  let v = 0.25 * (textureLoad(src, p, 0) + textureLoad(src, p + vec2i(1, 0), 0) +
                  textureLoad(src, p + vec2i(0, 1), 0) + textureLoad(src, p + vec2i(1, 1), 0));
  textureStore(dst, id.xy, v);
}
`;

// World-space foam clipmaps (toroidally addressed, centred on the camera).
// Foam is injected where the TOTAL surface Jacobian (all cascades) folds, then decays.
const FOAM_RES = 1024;
const FOAM_UPDATE = NOISE_WGSL + /* wgsl */ `
const RES: i32 = ${FOAM_RES};
struct FoamU {
  snap: array<vec4i, 2>,     // per level: current camera texel (x, z), previous (x, z)
  p0: vec4f,                 // texel size level 0, level 1, dt, decay rate
  p1: vec4f,                 // J threshold, gain, growth, -
  cascL: array<vec4f, 2>,
  cascInvL: array<vec4f, 2>,
  drift: vec4f,              // foam drift velocity (m/s) xz
  ship0: vec4f,              // ship position xz, forward direction xz
  ship1: vec4f,              // ship speed (m/s), waterline half length, half beam, waterline centre (local z)
};
@group(0) @binding(0) var<uniform> U: FoamU;
@group(0) @binding(1) var prevTex: texture_2d_array<f32>;
@group(0) @binding(2) var dst: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(3) var dispTex: texture_2d_array<f32>;
@group(0) @binding(4) var derivTex: texture_2d_array<f32>;
@group(0) @binding(5) var samp: sampler;
@group(0) @binding(6) var sampPrev: sampler;
@group(0) @binding(7) var<storage, read> hull: array<f32>;
` + HULL_WGSL + /* wgsl */ `

// Foam the ship churns up: a band along the hull, the bow wave, the two Kelvin wake arms
// (19.5 degrees) and the turbulent wake behind the stern. Stationary relative to the ship;
// the foam left behind decays and drifts like any other foam.
fn shipFoam(p: vec2f) -> f32 {
  let d = p - U.ship0.xy;
  let fw = U.ship0.zw;
  let lx = dot(d, vec2f(-fw.y, fw.x));
  let lz = -dot(d, fw);
  let ax = abs(lx);
  if (ax > 160.0 || lz < U.ship1.w - U.ship1.y - 8.0 || lz > U.ship1.w + 260.0) { return 0.0; }
  let sp = clamp(U.ship1.x / 6.0, 0.0, 1.0);
  let bowZ = U.ship1.w - U.ship1.y;
  let sternZ = U.ship1.w + U.ship1.y;
  let hw = hullHalfWidth(lz);
  var f = 0.0;
  if (hw > 0.05) {
    let e = ax - hw;
    let ring = (1.0 - smoothstep(0.0, 0.5 + 0.6 * sp, e)) * step(-0.25, e);
    let bow = exp(-max(lz - bowZ, 0.0) / (3.0 + 4.0 * sp));
    f = ring * (0.1 + 0.28 * sp + bow * (0.2 + 0.8 * sp));
  }
  let s = lz - bowZ;
  if (s > 0.0) {
    let arm = U.ship1.z * 0.8 + 0.36 * s;
    let w = 0.35 + 0.035 * s;
    let k = exp(-abs(ax - arm) / w) * exp(-s / 60.0) * sp * 0.5;
    f = max(f, k * smoothstep(2.0, 10.0, s));
  }
  let s2 = lz - sternZ;
  if (s2 > -1.0) {
    // churned water: a turbulent core that widens, bends slightly with rudder deflection, and tears into patches
    let rud = clamp(U.p1.w, -1.0, 1.0);
    let rudShift = rud * min(max(s2, 0.0), 20.0) * 0.11;
    let axWake = abs(lx - rudShift);
    let half = U.ship1.z * (0.7 + 0.05 * max(s2, 0.0) + abs(rud) * 0.14);
    let core = 1.0 - smoothstep(half * 0.3, half, axWake);
    let tear = smoothstep(-0.25, 0.45, gnoise(p * 0.32) + 0.6 * gnoise(p * 1.05 + 17.0) - max(s2, 0.0) * 0.006);
    let edge = exp(-abs(axWake - half * 0.8) / 0.6) * 0.5;
    let rudBoost = 1.0 + abs(rud) * 0.36 * exp(-max(s2, 0.0) / 16.0);
    f = max(f, max(core * tear, edge) * exp(-max(s2, 0.0) / 38.0) * sp * 0.85 * rudBoost);
  }
  // a little texture everywhere so the shapes never read as flat bands
  return f * (0.75 + 0.25 * gnoise(p * 2.3 + 3.0));
}

fn wrapIdx(i: i32, lo: i32) -> i32 { return lo + (((i - lo) % RES) + RES) % RES; }

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let lvl = id.z;
  let sn = U.snap[lvl];
  let ts = select(U.p0.x, U.p0.y, lvl == 1u);
  let lo = sn.xy - vec2i(RES / 2);
  let g = vec2i(wrapIdx(i32(id.x), lo.x), wrapIdx(i32(id.y), lo.y));
  let plo = sn.zw - vec2i(RES / 2);
  let inPrev = all(g >= plo) && all(g < plo + vec2i(RES));
  let p = (vec2f(g) + 0.5) * ts;
  var jxx = 0.0; var jzz = 0.0; var jxz = 0.0;
  for (var c = 0u; c < ${CASCADES}u; c++) {
    let texel = U.cascL[c >> 2u][c & 3u] / ${N}.0;
    let lod = log2(max(ts / texel, 1.0));
    if (lod < 7.5) {
      let uv = p * U.cascInvL[c >> 2u][c & 3u];
      let d = textureSampleLevel(derivTex, samp, uv, c, lod);
      let a = textureSampleLevel(dispTex, samp, uv, c, lod);
      jxx += d.z; jzz += d.w; jxz += a.w;
    }
  }
  let J = (1.0 + jxx) * (1.0 + jzz) - jxz * jxz;
  var prev = vec4f(0.0);
  if (inPrev) {
    // semi-Lagrangian advection: foam slowly drifts downwind (and spreads a little)
    let back = (vec2f(id.xy) + 0.5 - U.drift.xy * U.p0.z / ts) / f32(RES);
    prev = textureSampleLevel(prevTex, sampPrev, back, lvl, 0.0);
  }
  let dt = U.p0.z;
  let sf = shipFoam(p);
  let inject = max(clamp((U.p1.x - J) * U.p1.y, 0.0, 1.0), sf);
  var f = prev.r * exp(-dt * U.p0.w);
  f = max(f, inject);
  f = min(f + inject * dt * U.p1.z, 1.6);
  // g: freshness (recently injected) used for brighter, denser crest foam
  let fresh = max(prev.g * exp(-dt * 1.6), max(inject - sf, sf * 0.55));
  textureStore(dst, id.xy, lvl, vec4f(f, fresh, J, 1.0));
}
`;

const ARRAY16_MIPS = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d_array<f32>;
@group(0) @binding(1) var dst: texture_storage_2d_array<rgba16float, write>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(dst);
  if (id.x >= size.x || id.y >= size.y) { return; }
  let p = vec2i(id.xy) * 2;
  let v = 0.25 * (textureLoad(src, p, id.z, 0) + textureLoad(src, p + vec2i(1, 0), id.z, 0) +
                  textureLoad(src, p + vec2i(0, 1), id.z, 0) + textureLoad(src, p + vec2i(1, 1), id.z, 0));
  textureStore(dst, id.xy, id.z, v);
}
`;


// js/wgsl/ocean.js
// Ocean surface + sky background rendering.



const RENDER_BINDINGS = /* wgsl */ `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var transLUT: texture_2d<f32>;
@group(0) @binding(2) var skyLUT: texture_2d<f32>;
@group(0) @binding(3) var sampC: sampler;
`;

// Full-resolution sky + clouds. Cloud silhouettes are anti-aliased analytically: the
// screen-space derivative of each layer's edge function sets the width of its opacity edge.
const SKY_BG = FRAME_WGSL + ATMO_CORE_WGSL + RENDER_BINDINGS + SKY_RENDER_FUNCS + SKY_CLOUD_FUNCS + /* wgsl */ `
struct VO { @builtin(position) pos: vec4f, @location(0) ndc: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  var o: VO;
  o.pos = vec4f(p, 0.0, 1.0);
  o.ndc = p;
  return o;
}
fn skyHash(p: vec2f) -> f32 {
  return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453);
}
fn skyNoise(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(skyHash(i), skyHash(i + vec2f(1.0, 0.0)), u.x),
    mix(skyHash(i + vec2f(0.0, 1.0)), skyHash(i + vec2f(1.0, 1.0)), u.x),
    u.y
  );
}
fn skyFbm(p0: vec2f) -> f32 {
  var p = p0;
  var v = 0.0;
  var a = 0.5;
  for (var i = 0; i < 5; i++) {
    v += a * skyNoise(p);
    p = p * 2.03 + vec2f(17.0, 9.0);
    a *= 0.5;
  }
  return v;
}
@fragment fn fs(in: VO) -> @location(0) vec4f {
  let dir = normalize(F.camFwd.xyz + in.ndc.x * F.camRight.xyz + in.ndc.y * F.camUp.xyz);
  let pixAng = 2.0 * length(F.camUp.xyz) * F.screen.w;
  var d2 = dir;
  d2.y = max(d2.y, 0.0005);
  d2 = normalize(d2);
  // edge functions at this pixel (uniform control flow, so fwidth is valid)
  let hl = hitLayer(d2, F.cloudP.x);
  let el = lowEdge(hl.q, hl.t * pixAng / hl.mu, 7);
  let hh = hitLayer(d2, 4.5);
  let eh = highEdge(hh.q, hh.t * pixAng / hh.mu, 6);
  let aa = vec2f(fwidth(el), fwidth(eh));
  var sunT = 1.0;
  let cl = cloudLayers(d2, pixAng, aa, &sunT);
  let L = skyAtmo(d2) * (1.0 - cl.a) + cl.rgb + sunDisk(dir) * sunT;
  let stormFlash = max(F.camUp.w - 3.0, 0.0);
  // Kimi celestial_sky.gdshader inspired night-storm sky:
  // rich midnight zenith -> misty blue-slate horizon, moon behind drifting fBM storm clouds with silver linings!
  var stormL = vec3f(0.0);
  if (F.camUp.w >= 0.5) {
    let hGrad = pow(clamp(max(dir.y, 0.0), 0.0, 1.0), 0.45);
    let topCol = vec3f(0.012, 0.032, 0.088);
    let horCol = vec3f(0.068, 0.125, 0.215);
    var sky = mix(horCol, topCol, hGrad);
    let above = smoothstep(-0.01, 0.025, dir.y);

    // Subtle crisp stars in upper clear breaks
    let starCell = floor(dir.xz / max(dir.y + 0.15, 0.15) * 140.0);
    let starRnd = skyHash(starCell);
    let starVis = step(0.994, starRnd) * smoothstep(0.10, 0.38, dir.y);
    sky += vec3f(0.55, 0.72, 1.0) * starVis * (0.35 + 0.65 * fract(starRnd * 73.1));

    // Full Moon with Kimi maria + crater rim + atmospheric corona
    let moonDir = normalize(vec3f(-0.08, 0.245, -0.966));
    let mRight = normalize(cross(vec3f(0.0, 1.0, 0.0), moonDir));
    let mUp = cross(moonDir, mRight);
    let muv = vec2f(dot(dir, mRight), dot(dir, mUp)) / 0.026;
    let r2 = dot(muv, muv);
    let disc = (1.0 - smoothstep(0.88, 1.0, r2)) * step(0.0, dot(dir, moonDir));
    let s1 = 1.0 - smoothstep(0.39 * 0.7, 0.39, length(muv - vec2f(-0.30, 0.22)));
    let s2 = 1.0 - smoothstep(0.25 * 0.7, 0.25, length(muv - vec2f(0.27, 0.37)));
    let s3 = 1.0 - smoothstep(0.22 * 0.7, 0.22, length(muv - vec2f(-0.10, -0.24)));
    let maria = s1 * 0.32 + s2 * 0.26 + s3 * 0.20;
    let crater = abs(length(muv - vec2f(0.35, -0.38)) - 0.14);
    let rim = (1.0 - smoothstep(0.012, 0.045, crater)) * 0.18;
    let face = (0.64 + 0.36 * sqrt(max(0.0, 1.0 - r2))) * (1.0 - maria) + rim;
    let moonAng = acos(clamp(dot(dir, moonDir), -1.0, 1.0));
    let moonCol = vec3f(0.84, 0.91, 1.05);
    let halo = (exp(-moonAng * 12.0) * 0.32 + exp(-moonAng * 3.8) * 0.095) * above;
    sky += moonCol * halo;
    sky = mix(sky, moonCol * face * 1.45, disc * above);

    // Kimi-style drifting multi-octave fBM storm cloud deck IN FRONT of the moon with silver-lined edges
    if (dir.y > -0.02) {
      let drift = F.camPos.w * 0.018;
      let plane = dir.xz / (max(dir.y, 0.0) + 0.14) * 1.35 + vec2f(drift, drift * 0.32);
      let shape = skyFbm(plane) * 0.72 + skyFbm(plane * 2.9 + vec2f(5.2, 3.1)) * 0.28;
      // Carve a soft dramatic break right around the moon so it glows through wispy cloud edges
      let moonClear = exp(-moonAng * 6.5) * 0.18;
      let cover = 0.38 + moonClear;
      let mass = smoothstep(cover, cover + 0.26, shape);
      let thickness = smoothstep(cover, cover + 0.52, shape);
      let silverEdge = (1.0 - thickness) * exp(-moonAng * 2.6) * 0.65;
      let cloudLit = vec3f(0.14, 0.21, 0.34) + moonCol * silverEdge;
      let cloudDark = vec3f(0.018, 0.032, 0.062);
      let cloudCol = mix(cloudLit, cloudDark, thickness);
      let horizonFade = smoothstep(-0.015, 0.085, dir.y);
      sky = mix(sky, cloudCol, mass * horizonFade * 0.86);
    }

    // Lightning sheet illumination across upper storm clouds
    stormL = sky + vec3f(0.55, 0.72, 1.05) * stormFlash * (0.14 + 0.26 * above);
  }
  return vec4f(mix(L,stormL,clamp(F.camUp.w,0.0,1.0)), 1.0);
}
`;

const OCEAN = FRAME_WGSL + ATMO_CORE_WGSL + SHIP_WGSL + RENDER_BINDINGS + /* wgsl */ `
@group(0) @binding(4) var dispTex: texture_2d_array<f32>;
@group(0) @binding(5) var derivTex: texture_2d_array<f32>;
@group(0) @binding(6) var momTex: texture_2d_array<f32>;
@group(0) @binding(7) var foamTex: texture_2d<f32>;
@group(0) @binding(8) var envCube: texture_cube<f32>;
@group(0) @binding(9) var sampR: sampler;
@group(0) @binding(10) var foamWorld: texture_2d_array<f32>;
@group(0) @binding(11) var<storage, read> sunVis: array<f32, 4>;
@group(0) @binding(12) var<uniform> S: Ship;
@group(0) @binding(13) var shadowMap: texture_depth_2d;
@group(0) @binding(14) var shadowSamp: sampler_comparison;
@group(0) @binding(15) var shipRefl: texture_2d<f32>;
` + SKY_RENDER_FUNCS + SHADOW_FUNCS + /* wgsl */ `
const ENV_MAXMIP: f32 = ${ENV_MIPS - 1}.0;
const ENV_TEXELS_PER_RAD: f32 = ${ENV_SIZE}.0 / 1.5708;
const TEX_N: f32 = ${N}.0;

struct VSOut {
  @builtin(position) pos: vec4f,   // fragment stage: framebuffer coordinates
  @location(0) rel: vec3f,     // displaced position relative to the camera
  @location(1) xz: vec2f,      // undisplaced (lagrangian) coordinates
  @location(2) height: f32,
};

@vertex fn vs(@builtin(vertex_index) vi: u32, @location(0) inst: vec4f) -> VSOut {
  let n = u32(F.lodP.y);
  let g = vec2f(f32(vi % (n + 1u)), f32(vi / (n + 1u)));
  let spacing = inst.z / f32(n);
  var xz = inst.xy + g * spacing;
  // CDLOD morph towards the next coarser level
  let R = F.lodP.x * exp2(inst.w);
  let d = distance(vec3f(xz.x, 0.0, xz.y), F.camPos.xyz);
  let mk = clamp((d - 0.8 * R) / (0.2 * R), 0.0, 1.0);
  xz -= fract(g * 0.5) * 2.0 * spacing * mk;
  let eff = spacing * (1.0 + mk);
  var disp = vec3f(0.0);
  for (var c = 0u; c < ${CASCADES}u; c++) {
    let texel = F.cascL[c >> 2u][c & 3u] / TEX_N;
    let lod = log2(max(eff / texel, 1.0)) + 0.5;
    if (lod < 8.0) {
      disp += textureSampleLevel(dispTex, sampR, xz * F.cascInvL[c >> 2u][c & 3u], c, lod).xyz;
    }
  }
  var o: VSOut;
  let world = vec3f(xz.x + disp.x, disp.y, xz.y + disp.z);
  o.rel = world - F.camPos.xyz;
  o.pos = F.viewProj * vec4f(o.rel, 1.0);
  o.xz = xz;
  o.height = disp.y;
  return o;
}

fn fresnelWater(c: f32) -> f32 {
  // Schlick with F0 for n = 1.333
  let x = 1.0 - clamp(c, 0.0, 1.0);
  let x2 = x * x;
  return 0.02 + 0.98 * x2 * x2 * x;
}

fn lambdaSmith(w: vec3f, cov: vec3f) -> f32 {
  let xz2 = max(dot(w.xz, w.xz), 1e-8);
  let il = inverseSqrt(xz2);
  let az = w.xz * il;
  let sig2 = az.x * az.x * cov.x + az.y * az.y * cov.y + 2.0 * az.x * az.y * cov.z;
  let cotT = w.y * il;
  let a = max(cotT, 1e-3) / sqrt(2.0 * max(sig2, 1e-7));
  if (a >= 1.6) { return 0.0; }
  return (1.0 - 1.259 * a + 0.396 * a * a) / (3.535 * a + 2.181 * a * a);
}

fn foamPattern(xz: vec2f, t: f32) -> f32 {
  let a = textureSample(foamTex, sampR, xz * 0.23 + vec2f(0.013, 0.0) * t).r;
  let b = textureSample(foamTex, sampR, xz * 0.71 + vec2f(0.37, 0.71)).g;
  return a * 0.78 + b * 0.22;
}

@fragment fn fs(in: VSOut) -> @location(0) vec4f {
  let xz = in.xz;
  var s = vec2f(0.0);
  var jxx = 0.0;
  var jzz = 0.0;
  var jxz = 0.0;
  var cov = vec3f(0.0);
  // wind gusts ("cat's paws"): patches where the short ripples are stronger or calmer
  let gustN = textureSample(foamTex, sampR, xz * 0.011 + F.windP[0].xy * (F.camPos.w * 0.0004)).b;
  let gust = mix(0.35, 1.2, smoothstep(0.3, 0.72, gustN));
  for (var c = 0u; c < ${CASCADES}u; c++) {
    let uv = xz * F.cascInvL[c >> 2u][c & 3u];
    let gk = mix(1.0, gust, select(0.0, select(0.5, 1.0, c >= 4u), c >= 3u));
    let dv = textureSample(derivTex, sampR, uv, c) * gk;
    let mv = textureSample(momTex, sampR, uv, c) * (gk * gk);
    let av = textureSample(dispTex, sampR, uv, c) * gk;
    s += dv.xy;
    jxx += dv.z;
    jzz += dv.w;
    jxz += av.w;
    cov += vec3f(max(mv.x - dv.x * dv.x, 0.0), max(mv.y - dv.y * dv.y, 0.0), mv.z - dv.x * dv.y);
  }
  let dist = length(in.rel);
  let V = -in.rel / dist;
  let Ld = F.sunDir.xyz;

  // slope statistics (LEAN): add unresolved capillary roughness + sun disk size
  // unresolved roughness; grows with distance to reach Cox-Munk-like totals in the far sheen
  let unres = F.waterCol.w + 0.0035 * smoothstep(30.0, 500.0, dist);
  cov.x += unres;
  cov.y += unres;
  let jx = max(1.0 + jxx, 0.15);
  let jz = max(1.0 + jzz, 0.15);
  let sl = vec2f(s.x / jx, s.y / jz);
  let nrm = normalize(vec3f(-sl.x, 1.0, -sl.y));
  // specular anti-aliasing: slope variation across the pixel widens the lobe
  let dsx = dpdx(sl);
  let dsy = dpdy(sl);
  let aa = vec3f(dsx.x * dsx.x + dsy.x * dsy.x, dsx.y * dsx.y + dsy.y * dsy.y, dsx.x * dsx.y + dsy.x * dsy.y) * 0.5;
  cov += aa * min(1.0, 0.03 / max(max(aa.x, aa.y), 1e-8));
  let J = (1.0 + jxx) * (1.0 + jzz) - jxz * jxz;

  // the ship's shadow falls on the water (and hides the glitter behind it)
  let sunE = sunIlluminance() * sunVis[0] * sunShadow(in.rel, 2.5);
  let skyUp = textureSampleLevel(envCube, sampC, vec3f(0.0, 1.0, 0.0), ENV_MAXMIP).rgb;
  // average radiance of the whole upper hemisphere (incl. the bright horizon band)
  let skyHemi = skyUp * 0.4 + 0.15 * (
      textureSampleLevel(envCube, sampC, vec3f(0.94, 0.34, 0.0), ENV_MAXMIP - 1.0).rgb +
      textureSampleLevel(envCube, sampC, vec3f(-0.94, 0.34, 0.0), ENV_MAXMIP - 1.0).rgb +
      textureSampleLevel(envCube, sampC, vec3f(0.0, 0.34, 0.94), ENV_MAXMIP - 1.0).rgb +
      textureSampleLevel(envCube, sampC, vec3f(0.0, 0.34, -0.94), ENV_MAXMIP - 1.0).rgb);
  let skyN = textureSampleLevel(envCube, sampC, nrm, ENV_MAXMIP - 1.0).rgb;

  // ---- sun glitter: anisotropic Gaussian slope distribution ----
  let Hv = normalize(V + Ld);
  let hs = -Hv.xz / max(Hv.y, 1e-3);
  let dsl = hs - sl;
  let det = max(cov.x * cov.y - cov.z * cov.z, 1e-10);
  let e = (dsl.x * dsl.x * cov.y + dsl.y * dsl.y * cov.x - 2.0 * dsl.x * dsl.y * cov.z) / det;
  let pdf = exp(-0.5 * e) / (2.0 * PI * sqrt(det));
  let hy2 = Hv.y * Hv.y;
  let Dm = pdf / max(hy2 * hy2, 1e-6);
  let G = 1.0 / (1.0 + lambdaSmith(V, cov) + lambdaSmith(Ld, cov));
  let Fh = fresnelWater(dot(V, Hv));
  let spec = sunE * (Fh * Dm * G / (4.0 * max(V.y, 0.02))) * step(0.0, Ld.y);

  // ---- sky reflection ----
  // At grazing angles the *visible* facets are biased towards the viewer (projected-area
  // weighting + masking), so the effective reflector tilts up and sees higher, greyer sky.
  let sig = sqrt(max(cov.x + cov.y, 1e-6) * 0.5);
  let vh = normalize(vec3f(V.x, 0.0, V.z) + vec3f(1e-5, 0.0, 0.0));
  let sigV = sqrt(max(vh.x * vh.x * cov.x + vh.z * vh.z * cov.y + 2.0 * vh.x * vh.z * cov.z, 1e-6));
  let aV = max(V.y, 1e-3) / max(sqrt(1.0 - V.y * V.y), 1e-3) / (1.4142 * sigV);
  let tilt = 0.32 * sigV * (1.0 - smoothstep(0.0, 2.5, aV));
  let nV = normalize(nrm + vh * tilt);
  var R = reflect(-V, nV);
  R.y = abs(R.y) * 0.4 + max(R.y, 0.0) * 0.6;
  R = normalize(R);
  let envLod = clamp(log2(max(2.0 * sig * ENV_TEXELS_PER_RAD, 1.0)), 0.0, ENV_MAXMIP);
  var refl = textureSampleLevel(envCube, sampC, R, envLod).rgb;
  // the ship's mirror image, wobbled by the wave slopes
  // (three taps along the slope smear it the way a rough sea stretches reflections)
  let suv = in.pos.xy * F.screen.zw;
  let sk = vec2f(sl.x * 0.5, -sl.y) * clamp(22.0 / dist, 0.03, 0.18);
  let sr = (textureSampleLevel(shipRefl, sampC, suv - sk * 0.5, 0.0) +
            textureSampleLevel(shipRefl, sampC, suv + sk * 0.5, 0.0) +
            textureSampleLevel(shipRefl, sampC, suv + sk * 1.5, 0.0)) / 3.0;
  refl = mix(refl, sr.rgb, sr.a * 0.9);
  let NdV = max(dot(nV, V), 0.0);
  // Fresnel from a partially smoothed normal: the long-wave facet plus the grazing-angle
  // statistics of everything finer (visible facets at grazing incidence stay highly reflective)
  let nF = normalize(mix(nrm, vec3f(0.0, 1.0, 0.0), 0.45));
  let Fr = fresnelWater(max(dot(nF, V), 0.0));

  // ---- water body: upwelling scatter + backlit subsurface glow ----
  let ambient = skyUp * 1.3 + skyN * 0.5;
  let NdL = max(dot(nrm, Ld), 0.0);
  // upwelling light is diffuse: light it with smooth terms only (no per-pixel normal noise)
  var body = F.waterCol.rgb * (skyHemi * 1.6 + sunE * max(Ld.y, 0.0) * 0.8);
  // light transmitted through the thin upper part of backlit crests
  let crest = clamp((in.height - 0.05) / 0.9, 0.0, 1.0);
  let toSun = max(dot(Ld, -V), 0.0);
  let thin = pow(clamp(0.5 - 0.5 * dot(Ld, nrm), 0.0, 1.0), 3.0);
  let k1 = F.sssCol.w * crest * crest * pow(toSun, 4.0) * thin * exp(-dist / 600.0);
  body += F.sssCol.rgb * sunE * k1;

  // ---- foam ----
  // persistent foam from the world-space clipmaps (near: fine, far: coarse), plus
  // instantaneous crest foam from the per-pixel Jacobian for anything beyond them
  let dc = abs(xz - F.camPos.xz);
  let cheb = max(dc.x, dc.y);
  let w0 = 1.0 - smoothstep(0.30 * F.lodP.z, 0.45 * F.lodP.z, cheb);
  let w1 = 1.0 - smoothstep(0.30 * F.lodP.w, 0.45 * F.lodP.w, cheb);
  let fw0 = textureSample(foamWorld, sampR, xz / F.lodP.z, 0u);
  let fw1 = textureSample(foamWorld, sampR, xz / F.lodP.w, 1u);
  let fwl = mix(fw1, fw0, w0) * w1;
  let fresh = clamp((F.foamP.x - J) * F.foamP.y, 0.0, 1.0);
  var cover = clamp((max(fwl.r, fresh * (1.0 - w1 * 0.7)) + fwl.g * 0.6) * F.foamP.z, 0.0, 1.5);
  // aged foam breaks into wind-aligned streaks; fresh crest foam stays dense
  let wd = F.windP[0].xy;
  let ws = vec2f(dot(xz, wd), dot(xz, vec2f(-wd.y, wd.x)));
  let streak = textureSample(foamTex, sampR, ws * vec2f(0.035, 0.11)).a;
  let freshK = clamp(fwl.g * 2.0 + fresh, 0.0, 1.0);
  cover *= mix(smoothstep(0.25, 0.75, streak) * 1.5, 1.0, freshK);
  let pat = foamPattern(xz, F.camPos.w);
  let fw = fwidth(pat) + 0.03;
  // soft threshold: thin foam is a translucent film, dense foam is opaque white
  // dense foam has crisp edges, thin decaying foam a soft translucent margin
  let soft = 0.04 + 0.14 * (1.0 - clamp(cover, 0.0, 1.0));
  let fm = smoothstep(1.0 - cover - fw - soft, 1.0 - cover + fw + soft, pat);
  var foamMask = clamp(fm * smoothstep(0.0, 0.5, cover), 0.0, 1.0) * (0.68 + 0.32 * smoothstep(0.3, 0.9, cover));
  // freshly broken crests: dense, almost opaque core
  foamMask = max(foamMask, smoothstep(0.35, 0.9, fwl.g) * smoothstep(0.25, 0.6, pat + 0.25) * 0.95);
  // Reef film keeps minimal crisp crests so water stays glossy dark-blue liquid instead of chalky white.
  let isStormSea = clamp(F.camUp.w, 0.0, 1.0);
  if (F.camUp.w >= 0.5) {
    foamMask = smoothstep(0.62, 0.97, foamMask) * (0.20 + 0.08 * clamp(F.camUp.w - 3.0, 0.0, 1.0));
  }
  // submerged bubbles brighten and tint the water just beneath foam
  body += F.sssCol.rgb * (sunE * 0.05 + ambient * 0.35) * clamp(cover, 0.0, 1.0);
  body += vec3f(0.10, 0.32, 0.30) * skyUp * fwl.g * 0.35;
  // In reef storm mode, shift water body toward Kimi deep ocean navy (liquid dark indigo-blue)
  let deepStormBody = vec3f(0.0025, 0.019, 0.058) * (0.65 + 0.55 * clamp(in.height * 0.35 + 0.5, 0.0, 1.0));
  body = mix(body, deepStormBody + vec3f(0.003, 0.018, 0.036) * clamp(cover, 0.0, 1.0), isStormSea * 0.92);
  // bubbly brightness variation inside the foam
  let bub = textureSample(foamTex, sampR, xz * 1.9 + vec2f(0.21, 0.53)).g;
  let foamAlb = vec3f(0.82, 0.87, 0.92) * (0.78 + 0.3 * bub);
  // diffuse: albedo * (sky irradiance / pi + sun * cos / pi); sky dominates at sunset
  // foam scatters light from the whole hemisphere (incl. the cool zenith): use a less saturated ambient
  let foamAmb = skyHemi * 1.0 + skyN * 0.3;
  let foamAmbN = mix(foamAmb, vec3f(dot(foamAmb, vec3f(0.2126, 0.7152, 0.0722))), 0.85);
  // grazing sun is largely self-shadowed by the foam's lumpy micro-structure
  let foamLit = foamAlb * (sunE * max(dot(nrm, Ld), 0.0) * 0.318 * 0.5 + foamAmbN * 1.55);

  if (F.post.w > 0.5) {
    // debug: r = foam cover, g = clamp(J), b = world foam level-0 weight
    if (F.post.w < 1.5) { return vec4f(cover, clamp(J * 0.5, 0.0, 1.0), w0 * 0.3, 1.0) * 0.2; }
    if (F.post.w > 2.5 && F.post.w < 3.5) { return vec4f(refl, 1.0); }
    if (F.post.w > 3.5 && F.post.w < 4.5) { return vec4f(vec3f(Fr), 1.0) * 0.5; }
    if (F.post.w > 4.5 && F.post.w < 5.5) { return vec4f(body * (1.0 - Fr), 1.0); }
    if (F.post.w > 5.5 && F.post.w < 6.5) { return vec4f(foamLit, 1.0); }
    if (F.post.w > 6.5 && F.post.w < 7.5) { return vec4f(skyUp, 1.0); }
    return vec4f(fwl.r, fwl.g, fresh, 1.0) * 0.2;
  }
  var col = body * (1.0 - Fr) + refl * Fr + spec;
  col = mix(col, foamLit, foamMask * 0.95);

  // ---- aerial perspective ----
  // aerial perspective: atmosphere extinction plus a marine haze floor
  let T = exp(-max(F.fogExt.rgb, vec3f(F.fogExt.w)) * dist);
  let hz = normalize(vec3f(-V.x, 0.002, -V.z));
  let fogCol = skyAtmo(hz);
  col = col * T + fogCol * (1.0 - T);
  // Deep-blue Kimi storm grade + rich shimmering silver-white moonlight path on liquid waves!
  let stormFlash = max(F.camUp.w - 3.0, 0.0);
  let deepNavy = vec3f(col.r * 0.22, col.g * 0.50, col.b * 1.06);
  let moonDir = normalize(vec3f(-0.08, 0.245, -0.966));
  let Hm = normalize(V + moonDir);
  let mNdotH = max(dot(nrm, Hm), 0.0);
  let moonGlint = (pow(mNdotH, 128.0) * 0.95 + pow(mNdotH, 28.0) * 0.16) * (0.30 + 0.70 * Fr);
  let moonLight = vec3f(0.72, 0.86, 1.10) * moonGlint * exp(-dist / 480.0);
  let stormCol = mix(deepNavy, col * 0.54, foamMask * 0.60) + moonLight + stormFlash * vec3f(0.012, 0.026, 0.052);
  return vec4f(mix(col, stormCol, isStormSea), 1.0);
}
`;

// Samples the displaced surface height under the camera (inverting the horizontal
// displacement with a few fixed-point iterations).
const HEIGHT_PROBE = FRAME_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var dispTex: texture_2d_array<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<storage, read_write> outH: array<f32, 4>;
fn dispAt(xz: vec2f) -> vec3f {
  var d = vec3f(0.0);
  for (var c = 0u; c < ${CASCADES}u; c++) {
    d += textureSampleLevel(dispTex, samp, xz * F.cascInvL[c >> 2u][c & 3u], c, 0.0).xyz;
  }
  return d;
}
@compute @workgroup_size(1)
fn main() {
  let goal = F.camPos.xz;
  var x0 = goal;
  for (var i = 0; i < 4; i++) {
    let d = dispAt(x0);
    x0 = goal - d.xz;
  }
  outH[0] = dispAt(x0).y;
}
`;


// js/wgsl/post.js
// Bloom (dual-filter chain) and final composite with AgX tonemapping.
const FS_TRI = /* wgsl */ `
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: VO;
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2f(p.x, 1.0 - p.y);
  return o;
}
`;

const BLOOM_DOWN = FS_TRI + /* wgsl */ `
struct P { texel: vec4f };   // xy = 1/src size, z = first pass (karis + threshold)
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> U: P;
fn luma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn tap(uv: vec2f) -> vec3f { return textureSampleLevel(src, samp, uv, 0.0).rgb; }
fn karis(c: vec3f) -> f32 { return 1.0 / (1.0 + luma(c) * 0.25); }
@fragment fn fs(in: VO) -> @location(0) vec4f {
  let t = U.texel.xy;
  let uv = in.uv;
  let a = tap(uv + t * vec2f(-2.0, -2.0));
  let b = tap(uv + t * vec2f(0.0, -2.0));
  let c = tap(uv + t * vec2f(2.0, -2.0));
  let d = tap(uv + t * vec2f(-2.0, 0.0));
  let e = tap(uv);
  let f = tap(uv + t * vec2f(2.0, 0.0));
  let g = tap(uv + t * vec2f(-2.0, 2.0));
  let h = tap(uv + t * vec2f(0.0, 2.0));
  let i = tap(uv + t * vec2f(2.0, 2.0));
  let j = tap(uv + t * vec2f(-1.0, -1.0));
  let k = tap(uv + t * vec2f(1.0, -1.0));
  let l = tap(uv + t * vec2f(-1.0, 1.0));
  let m = tap(uv + t * vec2f(1.0, 1.0));
  var o: vec3f;
  if (U.texel.z > 0.5) {
    // Karis average on the first downsample to tame fireflies from sun glints
    let g0 = (a + b + d + e) * 0.25;
    let g1 = (b + c + e + f) * 0.25;
    let g2 = (d + e + g + h) * 0.25;
    let g3 = (e + f + h + i) * 0.25;
    let g4 = (j + k + l + m) * 0.25;
    let w0 = karis(g0) * 0.125; let w1 = karis(g1) * 0.125; let w2 = karis(g2) * 0.125;
    let w3 = karis(g3) * 0.125; let w4 = karis(g4) * 0.5;
    o = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / (w0 + w1 + w2 + w3 + w4);
  } else {
    o = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
  }
  return vec4f(min(o, vec3f(6.0e4)), 1.0);
}
`;

const BLOOM_UP = FS_TRI + /* wgsl */ `
struct P { texel: vec4f };   // xy = 1/src size, z = radius, w = weight
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> U: P;
fn tap(uv: vec2f) -> vec3f { return textureSampleLevel(src, samp, uv, 0.0).rgb; }
@fragment fn fs(in: VO) -> @location(0) vec4f {
  let t = U.texel.xy * U.texel.z;
  let uv = in.uv;
  var o = tap(uv) * 4.0;
  o += (tap(uv + vec2f(-t.x, 0.0)) + tap(uv + vec2f(t.x, 0.0)) + tap(uv + vec2f(0.0, -t.y)) + tap(uv + vec2f(0.0, t.y))) * 2.0;
  o += tap(uv + vec2f(-t.x, -t.y)) + tap(uv + vec2f(t.x, -t.y)) + tap(uv + vec2f(-t.x, t.y)) + tap(uv + vec2f(t.x, t.y));
  return vec4f(o * (U.texel.w / 16.0), 1.0);
}
`;

const COMPOSITE = FS_TRI + /* wgsl */ `
struct P { p: vec4f, q: vec4f };  // p: exposure, bloom, frame, vignette; q: saturation, contrast, warmth, grain
@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var bloom: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> U: P;

fn agxContrast(x: vec3f) -> vec3f {
  let x2 = x * x;
  let x4 = x2 * x2;
  return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}
fn agx(v: vec3f) -> vec3f {
  let m = mat3x3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                  0.0784335999999992, 0.878468636469772, 0.0784336,
                  0.0792237451477643, 0.0791661274605434, 0.879142973793104);
  let minEv = -12.47393;
  let maxEv = 4.026069;
  var x = m * max(v, vec3f(1e-10));
  x = clamp(log2(x), vec3f(minEv), vec3f(maxEv));
  x = (x - minEv) / (maxEv - minEv);
  return agxContrast(x);
}
fn agxEotf(v: vec3f) -> vec3f {
  let mi = mat3x3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                   -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                   -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
  return mi * v;
}
fn agxLook(v: vec3f, sat: f32, power: f32) -> vec3f {
  let l = dot(v, vec3f(0.2126, 0.7152, 0.0722));
  let p = pow(max(v, vec3f(0.0)), vec3f(power));
  return l + sat * (p - l);
}
fn ign(p: vec2f) -> f32 { return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715)))); }

@fragment fn fs(in: VO) -> @location(0) vec4f {
  let dims = vec2f(textureDimensions(hdr));
  let pc = vec2i(in.pos.xy);
  var c = textureLoad(hdr, pc, 0).rgb;
  // the up-chain accumulates 8 blur levels
  let b = textureSampleLevel(bloom, samp, in.uv, 0.0).rgb * (1.0 / 8.0);
  c = mix(c, b, U.p.y);
  c *= U.p.x;
  // subtle vignette
  let d = (in.uv - 0.5) * vec2f(dims.x / dims.y, 1.0);
  c *= 1.0 - U.p.w * dot(d, d);
  c *= vec3f(1.0 + U.q.z, 1.0, 1.0 - U.q.z);
  // film/sensor-like highlight desaturation: very bright glints and the sun go towards white
  let lum = dot(c, vec3f(0.2126, 0.7152, 0.0722));
  c = mix(c, vec3f(lum), smoothstep(0.7, 6.0, lum) * 0.55);
  var o = agx(c);
  o = agxLook(o, U.q.x, U.q.y);
  o = agxEotf(o);
  // triangular dither against banding in the sky gradients
  let n = ign(in.pos.xy + U.p.z * 5.588238) + ign(in.pos.xy * 1.37 + 17.0 + U.p.z * 3.1) - 1.0;
  o += n / 255.0;
  return vec4f(clamp(o, vec3f(0.0), vec3f(1.0)), 1.0);
}
`;


// js/voyage.js
// Fuchuan V2 handling model. Pure simulation, in metres and seconds.
// The renderer supplies wind travelling in world X/Z and the latest water heights.
// No DOM, WebGPU or URL state lives here.
const VOYAGE_STEP = 1 / 120;
const VOYAGE_RAD = Math.PI / 180;
const VOYAGE_POLAR = [[38, 0], [53, .42], [72, .82], [98, 1], [125, .95], [155, .81], [180, .70]];
const voyageClamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const voyageFinite = (x, fallback = 0) => Number.isFinite(x) ? x : fallback;

function sailDrive(fromBow) {
  const degrees = Math.abs(fromBow) / VOYAGE_RAD;
  if (degrees <= VOYAGE_POLAR[0][0]) return 0;
  for (let i = 1; i < VOYAGE_POLAR.length; i++) {
    const [hi, y1] = VOYAGE_POLAR[i];
    if (degrees <= hi) {
      const [lo, y0] = VOYAGE_POLAR[i - 1];
      const p = (degrees - lo) / (hi - lo);
      return y0 + (y1 - y0) * p * p * (3 - 2 * p);
    }
  }
  return VOYAGE_POLAR.at(-1)[1];
}

function waterplaneSampler(probes, centreZ) {
  const extent = Math.max(1, ...probes.map(p => Math.abs(p[1] - centreZ)));
  const points = probes.map(([x, z]) => ({ x, z: z - centreZ, w: 1 - .33 * Math.abs(z - centreZ) / extent }));
  const fit = { height: 0, across: 0, foreAft: 0 };
  const weight = points.reduce((sum, p) => sum + p.w, 0);
  if (!weight) return () => fit;
  const cx = points.reduce((sum, p) => sum + p.x * p.w, 0) / weight;
  const cz = points.reduce((sum, p) => sum + p.z * p.w, 0) / weight;
  let xx = 0, xz = 0, zz = 0;
  for (const p of points) {
    p.dx = p.x - cx; p.dz = p.z - cz;
    xx += p.w * p.dx * p.dx; xz += p.w * p.dx * p.dz; zz += p.w * p.dz * p.dz;
  }
  const det = xx * zz - xz * xz;
  return heights => {
    // Keep the last estimate across a missing/invalid GPU readback.
    if (!heights || heights.length < points.length || det < 1e-5) return fit;
    let h = 0, xh = 0, zh = 0;
    for (let i = 0; i < points.length; i++) {
      const sample = heights[i];
      if (!Number.isFinite(sample)) return fit;
      const p = points[i], v = p.w * sample;
      h += v; xh += p.dx * v; zh += p.dz * v;
    }
    fit.across = (zz * xh - xz * zh) / det;
    fit.foreAft = (xx * zh - xz * xh) / det;
    fit.height = voyageClamp(h / weight - cx * fit.across - cz * fit.foreAft, -8, 8);
    return fit;
  };
}

function restoringVelocity(v, rest, value, hz, damping) {
  const rate = Math.PI * 2 * hz;
  return v + (rate * rate * (rest - value) - 2 * damping * rate * v) * VOYAGE_STEP;
}

/**
 * Controls: trim and helm in [-1, 1]. Wind: heading of flow (+X=0°, +Z=90°).
 * Probes are [ship-local X, ship-local Z] pairs in the same order as the heights.
 * advance() owns state. Callers can read it but must not mutate voyage fields.
 * This is a tuned sailing-game model, not a reconstruction of historical vessel physics.
 */
function createVoyage({ spawn = {}, probes = [], centreZ = 0, halfLen = 14.5 } = {}) {
  const state = {};
  const sizeRatio = voyageClamp(14.5 / Math.max(5.5, voyageFinite(halfLen, 14.5)), .72, 1.48);
  let sample, vx, vz, yawRate, heaveRate, pitchRate, rollRate, bank, carry;

  function reset() {
    const yaw = voyageFinite(spawn.headingDeg) * VOYAGE_RAD;
    const sail = voyageClamp(voyageFinite(spawn.sail, .9), 0, 1);
    const initialSpeed = voyageClamp(voyageFinite(spawn.speed, 3.2 * sail), 0, 8);
    Object.assign(state, {
      x: voyageFinite(spawn.x), z: voyageFinite(spawn.z), yaw, speed: initialSpeed, sail, rudder: 0,
      yawRate: 0, course: yaw, leeway: 0, windMode: 'calm', windFrom: 0, apparentSpeed: 0,
      heave: 0, pitch: 0, roll: 0, tiltX: 0, tiltZ: 0,
      fill: 1, gust: 1, time: 0,
    });
    sample = waterplaneSampler(probes, centreZ);
    vx = Math.sin(yaw) * initialSpeed;
    vz = -Math.cos(yaw) * initialSpeed;
    yawRate = heaveRate = pitchRate = rollRate = bank = carry = 0;
  }
  reset();

  function offset(dx, dz) {
    state.x += dx;
    state.z += dz;
  }

  function advance(dt, command, wind, heights) {
    carry += voyageClamp(voyageFinite(dt), 0, .1);
    if (carry + 1e-10 < VOYAGE_STEP) return;
    const surface = sample(heights);
    const trim = voyageClamp(voyageFinite(command.trim), -1, 1);
    const steer = voyageClamp(voyageFinite(command.helm), -1, 1);
    const w = voyageFinite(wind.directionDeg) * VOYAGE_RAD;
    const windSpeed = voyageClamp(voyageFinite(wind.speed), 0, 30);
    const wx = Math.cos(w) * windSpeed, wz = Math.sin(w) * windSpeed;

    while (carry + 1e-10 >= VOYAGE_STEP) {
      const h = VOYAGE_STEP;
      carry -= h;
      state.time += h;
      state.sail = voyageClamp(state.sail + trim * .50 * h, 0, 1);
      const reversing = steer !== 0 && steer * state.rudder < 0;
      const rudderRate = (reversing ? 9.2 : steer === 0 ? 7.0 : 5.6) * (.78 + .22 * sizeRatio);
      state.rudder += (steer - state.rudder) * (1 - Math.exp(-rudderRate * h));
      if (steer === 0 && Math.abs(state.rudder) < .002) state.rudder = 0;

      const sin = Math.sin(state.yaw), cos = Math.cos(state.yaw);
      const ahead = sin * vx - cos * vz;
      const aside = cos * vx + sin * vz;
      const t = state.time;
      state.gust = 1 + Math.min(windSpeed / 8, 1.5) * (.068 * Math.sin(.81 * t) + .042 * Math.sin(2.19 * t + .7));
      const ax = wx * state.gust - vx, az = wz * state.gust - vz;
      const aForward = sin * ax - cos * az, aRight = cos * ax + sin * az;
      const relativeSpeed = Math.hypot(aForward, aRight);
      const fromBow = Math.atan2(-aRight, -aForward);
      const drive = sailDrive(fromBow);
      const power = voyageClamp(.082 * relativeSpeed * relativeSpeed * drive * state.sail, 0, 2.6);
      const bowDrag = (.13 + .044 * Math.abs(ahead) + .10 * state.rudder ** 2) * ahead;
      const sideLoad = .014 * aRight * Math.abs(aRight) * (.06 + state.sail * (.15 + .85 * drive));
      const sideDrag = (2.35 + .7 * Math.abs(aside)) * aside;
      const surge = voyageClamp(ahead + (power - bowDrag) * h, 0, 8);
      const sway = voyageClamp(aside + (sideLoad - sideDrag) * h, -1.5, 1.5);

      // Turn rate builds with waterflow and hull agility. A small game assist lets a stalled ship fall off the wind.
      const lowSpeedAssist = .044 * sizeRatio;
      const flowAuthority = .195 * Math.pow(sizeRatio, .85) * surge / (surge + 2.1);
      const turn = state.rudder * (lowSpeedAssist + flowAuthority);
      const checkingYaw = steer === 0 || turn * yawRate <= 0;
      const yawResponse = (checkingYaw ? 4.4 : 2.9) * (.82 + .18 * sizeRatio);
      yawRate += (turn - yawRate) * (1 - Math.exp(-yawResponse * h));
      if(command.moored)yawRate=0;
      state.yawRate = yawRate;
      state.yaw += yawRate * h;

      // Move using the old basis so the velocity does not teleport to the new heading.
      vx = sin * surge + cos * sway;
      vz = -cos * surge + sin * sway;
      if(command.moored){vx=0;vz=0;}
      state.x += vx * h; state.z += vz * h;
      state.speed = Math.hypot(vx, vz);
      state.course = state.speed > .12 ? Math.atan2(vx, -vz) : state.yaw;
      state.leeway = Math.cos(state.yaw) * vx + Math.sin(state.yaw) * vz;

      const fromDegrees = Math.abs(fromBow) / VOYAGE_RAD;
      state.apparentSpeed = relativeSpeed;
      state.windFrom = fromBow;
      state.windMode = windSpeed < .15 || relativeSpeed < .25 ? 'calm'
        : fromDegrees < 42 ? 'head' : fromDegrees < 66 ? 'close'
        : fromDegrees < 120 ? 'beam' : fromDegrees < 152 ? 'broad' : 'tail';
      const clothPressure = voyageClamp((relativeSpeed - .5) / 3.0, 0, 1) * voyageClamp(drive * 1.7, 0, 1);
      state.fill += (clothPressure - state.fill) * (1 - Math.exp(-3.2 * h));

      const windBank = voyageClamp(-.0055 * aRight * Math.abs(aRight) * state.sail * drive, -.26, .26);
      bank += (windBank + .16 * yawRate * surge - bank) * (1 - Math.exp(-2.3 * h));
      const pitchAt = voyageClamp(Math.atan(surface.foreAft), -.38, .38);
      const rollAt = voyageClamp(Math.atan(surface.across) + bank, -.56, .56);
      heaveRate = restoringVelocity(heaveRate, surface.height, state.heave, .46, .71);
      pitchRate = restoringVelocity(pitchRate, pitchAt, state.pitch, .37, .64);
      rollRate = restoringVelocity(rollRate, rollAt, state.roll, .32, .49);
      state.heave += heaveRate * h;
      state.pitch += pitchRate * h;
      state.roll += rollRate * h;
      state.tiltX = state.pitch;
      state.tiltZ = state.roll;
    }
  }

  return { state, advance, reset, offset };
}


// js/fleet-sail-panels.js
// Paint coordinates belong to a complete sail. The metre-based UV used for furling
// and the small stitched canvas panels remains intact in the original vertex buffer.
function fleetSailPanels(mesh, report) {
  const {dv, verts, vCount, iCount} = mesh;
  const result = new Float32Array(vCount * 3);
  const vertexPoint = new Int32Array(vCount).fill(-1);
  const uvBuckets = new Map();
  const points = [];
  // Split SHP1 normals/paint colours can give adjacent triangles distinct indices.
  // Match the paired cloth skins (up to 24 mm apart) by both authored UV and rest
  // position. A coincident corner alone will not join sails in the edge pass below.
  function pointFor(vertex) {
    if (vertexPoint[vertex] >= 0) return vertexPoint[vertex];
    const off = 64 + vertex * 28;
    const x = dv.getFloat32(off, true), y = dv.getFloat32(off + 4, true), z = dv.getFloat32(off + 8, true);
    const uv = dv.getUint32(off + 16, true);
    const key = uv + verts[vertex * 28 + 27] * 0x100000000;
    let bucket = uvBuckets.get(key);
    if (!bucket) uvBuckets.set(key, bucket = []);
    let id = -1;
    for (const candidate of bucket) {
      const q = points[candidate];
      if ((q.x - x)**2 + (q.y - y)**2 + (q.z - z)**2 < .026**2) {
        id = candidate;
        q.loX = Math.min(q.loX,x); q.hiX = Math.max(q.hiX,x);
        q.loY = Math.min(q.loY,y); q.hiY = Math.max(q.hiY,y);
        q.loZ = Math.min(q.loZ,z); q.hiZ = Math.max(q.hiZ,z);
        break;
      }
    }
    if (id < 0) {
      id = points.length;
      // UV.x is non-negative on every fleet sail; these bits preserve its order.
      const depthBits=uv>>>16, exponent=(depthBits>>>10)&31, fraction=depthBits&1023;
      const depth=exponent ? (1024+fraction)*2**(exponent-25) : fraction*2**-24;
      points.push({x,y,z,loX:x,hiX:x,loY:y,hiY:y,loZ:z,hiZ:z,
        uBits:uv & 65535, depth, tag:verts[vertex*28+27]});
      bucket.push(id);
    }
    vertexPoint[vertex] = id;
    return id;
  }
  const indices = new Uint32Array(dv.buffer,dv.byteOffset + 64 + vCount*28,iCount);
  const faces = [], parent = [], edges = new Map();
  function root(i) {
    while (parent[i] !== i) { parent[i] = parent[parent[i]]; i = parent[i]; }
    return i;
  }
  for (let i = 0; i < iCount; i += 3) {
    const a = indices[i], b = indices[i+1], c = indices[i+2];
    if (verts[a*28+24] !== 2 || verts[b*28+24] !== 2 || verts[c*28+24] !== 2) continue;
    const ids = [pointFor(a),pointFor(b),pointFor(c)];
    const face = faces.length;
    parent.push(face);
    faces.push({vertices:[a,b,c],ids});
    for (let j = 0; j < 3; j++) {
      const x = ids[j], y = ids[(j+1)%3];
      if (x === y) continue;
      const edge = Math.min(x,y)*vCount + Math.max(x,y);
      const neighbour = edges.get(edge);
      if (neighbour === undefined) edges.set(edge, face);
      else parent[root(face)] = root(neighbour);
    }
  }
  if (!faces.length) return result;
  for (const q of points) {
    q.x = (q.loX+q.hiX)*.5; q.y = (q.loY+q.hiY)*.5; q.z = (q.loZ+q.hiZ)*.5;
  }
  const groups = new Map();
  for (let i = 0; i < faces.length; i++) {
    const key = root(i);
    let group = groups.get(key);
    if (!group) groups.set(key, group = {points:new Set(),faces:[],area:0,cx:0,cy:0,cz:0});
    const face = faces[i];
    group.faces.push(face);
    for (const id of face.ids) group.points.add(id);
    const [a,b,c] = face.ids.map(id=>points[id]);
    const bx=b.x-a.x, by=b.y-a.y, bz=b.z-a.z, cx=c.x-a.x, cy=c.y-a.y, cz=c.z-a.z;
    const area = .5*Math.hypot(by*cz-bz*cy,bz*cx-bx*cz,bx*cy-by*cx);
    group.area += area;
    group.cx += area*(a.x+b.x+c.x)/3;
    group.cy += area*(a.y+b.y+c.y)/3;
    group.cz += area*(a.z+b.z+c.z)/3;
  }
  const sorted = [...groups.values()].filter(g=>g.area>1e-8).sort((a,b)=>b.area-a.area);
  // Two course sails on the fluyt have the same cut. Tiny floating-point
  // differences in the foremast translation must not displace the main device.
  const largest = sorted[0];
  if (!largest) return result;
  const main = sorted.filter(g=>g.area >= largest.area*.9999).reduce((chosen,g)=>
    Math.abs(g.cz/g.area) < Math.abs(chosen.cz/chosen.area) ? g : chosen, largest);
  // Put the area centroid at the centre of the artwork. On a lateen or crab-claw
  // sail the bounding-box midpoint can fall on an edge or completely outside it.
  function coordinate(value,low,center,high) {
    if (value <= center) return .5*(value-low)/Math.max(1e-8,center-low);
    return .5+.5*(value-center)/Math.max(1e-8,high-center);
  }
  for (const group of sorted) {
    const centerX=group.cx/group.area, centerY=group.cy/group.area, centerZ=group.cz/group.area;
    let xx=0, xz=0, zz=0, covU=0, covV=0, meanU=0;
    for (const id of group.points) meanU += points[id].uBits;
    meanU /= group.points.size;
    for (const id of group.points) {
      const q=points[id], x=q.x-centerX, z=q.z-centerZ;
      xx+=x*x; xz+=x*z; zz+=z*z; covU+=(q.uBits-meanU)*x; covV+=(q.uBits-meanU)*z;
    }
    const phi=.5*Math.atan2(2*xz,xx-zz);
    let axisX=Math.cos(phi), axisZ=Math.sin(phi);
    if (covU*axisX+covV*axisZ < 0) { axisX=-axisX; axisZ=-axisZ; }
    const centerU=centerX*axisX+centerZ*axisZ;
    let left=Infinity,right=-Infinity,foot=Infinity,head=-Infinity;
    const columns=new Map();
    for (const id of group.points) {
      const q=points[id], s=q.x*axisX+q.z*axisZ;
      left=Math.min(left,s); right=Math.max(right,s); foot=Math.min(foot,q.y); head=Math.max(head,q.y);
      // The three Zhenhai sail tags use a distance from the yard shared by
      // the entire row; on the other rigs this distance is column-specific.
      const columnKey=(q.tag>=21 && q.tag<=23)?-1:q.uBits;
      let column=columns.get(columnKey);
      if (!column) columns.set(columnKey,column={depth:0,top:-Infinity});
      column.depth=Math.max(column.depth,q.depth); column.top=Math.max(column.top,q.y);
      q.column=column;
    }
    const role=group===main?1:.5;
    for (const face of group.faces) for (let j=0; j<3; j++) {
      const q=points[face.ids[j]], off=face.vertices[j]*3;
      result[off]=coordinate(q.x*axisX+q.z*axisZ,left,centerU,right);
      const column=q.column;
      if (column.depth>1e-5) {
        const anchor=Math.max(.23*column.depth,Math.min(.77*column.depth,column.top-centerY));
        result[off+1]=coordinate(q.depth,0,anchor,column.depth);
      } else result[off+1]=1-coordinate(q.y,foot,centerY,head);
      result[off+2]=role;
    }
    if (report) report.push({role,triangles:group.faces.length,area:group.area,
      center:[centerX,centerY,centerZ],normalXZ:[-axisZ,axisX],width:right-left,height:head-foot});
  }
  return result;
}


// js/ship.js
// Fuchuan prototype, adapted from martinpam/web-ocean: SHP1 mesh loading and GPU passes. The V2 navigation model is in voyage.js.
// Mesh format (assets/ship.bin, little-endian): 64-byte header 'SHP1', vertexCount,
// indexCount, -, bbox min xyz, bbox max xyz, helmsman eye xyz, neck y, -, -; then
// 28-byte vertices (pos f32x3, normal snorm8x4, uv f16x2 in metres, albedo sRGB + AO
// unorm8x4, material id / roughness / extra / tag unorm8x4) and u32 indices. Tags:
// 255 = turning wheel, 200 = helmsman (extra = how much the vertex follows the wheel).
// Space: metres, Y up, bow towards -Z, waterline at y = 0.



const BUF = GPUBufferUsage;
const TEX = GPUTextureUsage;
const STRIDE = 28;
const MAT_LANTERN = 7;
const HULL_MATS = new Set([0, 6, 10]);
const fleetFinishCache = new WeakMap();
const SHADOW_FAR = 3000;        // m behind the ship (long sunset shadows on the water)

const artURL=(payload,mime)=>payload.startsWith('./')||payload.startsWith('blob:')?payload:'data:'+mime+';base64,'+payload;

async function loadMesh(url, embedded) {
  // The hosted build passes decoded binary; the self-contained bundle embeds base64.
  if(embedded instanceof ArrayBuffer)return embedded;
  if (embedded) {
    const s = atob(embedded);
    const u = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
    return u.buffer;
  }
  const r = await fetch(url);
  if (!r.ok) throw new Error('ship mesh missing: ' + url);
  return r.arrayBuffer();
}

function parseMesh(buf) {
  const dv = new DataView(buf);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== 'SHP1') throw new Error('bad ship mesh header');
  const vCount = dv.getUint32(4, true), iCount = dv.getUint32(8, true);
  const bbox = new Float32Array(buf, 16, 6).slice();
  // helmsman eye position and neck height (zero in meshes without a helmsman)
  const eyeHdr = new Float32Array(buf, 40, 4).slice();
  const verts = new Uint8Array(buf, 64, vCount * STRIDE);
  const idxOff = 64 + vCount * STRIDE;
  const indices = new Uint32Array(buf.slice(idxOff, idxOff + iCount * 4));
  return { vCount, iCount, bbox, eyeHdr, verts, dv };
}

// The three battened sails are exported with flat-shaded rows. Average only
// matching corners on one face of one sail, keeping the bamboo and hems crisp.
function zhenhaiCanvasVertices(mesh) {
  const {verts, vCount, dv, iCount} = mesh;
  const points = new Float32Array(verts.buffer, verts.byteOffset, vCount * 7);
  const normals = new Int8Array(verts.buffer, verts.byteOffset, verts.byteLength);
  const groups = new Map();
  const atVertex = new Array(vCount);
  for (let i = 0; i < vCount; i++) {
    const offset = i * STRIDE, tag = verts[offset + 27];
    if (verts[offset + 24] !== 2 || tag < 21 || tag > 23) continue;
    const p = i * 7;
    // The three yards have a 29-degree yaw. Use their cloth-plane normal
    // to keep coincident front/back corners independent even along a hem.
    const side = Math.sign(normals[offset + 12] * .485 + normals[offset + 14] * .875);
    const key = [tag, side, points[p], points[p + 1], points[p + 2]].join('/');
    if (!groups.has(key)) groups.set(key, [0, 0, 0]);
    atVertex[i] = groups.get(key);
  }
  if (!groups.size) return verts;
  const indices = new Uint32Array(dv.buffer, dv.byteOffset + 64 + vCount * STRIDE, iCount);
  for (let i = 0; i < iCount; i += 3) {
    const a = indices[i], b = indices[i + 1], c = indices[i + 2];
    if (!atVertex[a] || !atVertex[b] || !atVertex[c]) continue;
    const p = a * 7, q = b * 7, r = c * 7;
    const ux = points[q] - points[p], uy = points[q + 1] - points[p + 1], uz = points[q + 2] - points[p + 2];
    const vx = points[r] - points[p], vy = points[r + 1] - points[p + 1], vz = points[r + 2] - points[p + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const area = Math.hypot(nx, ny, nz);
    for (const vertex of [a, b, c]) {
      const n = vertex * STRIDE + 12, sum = atVertex[vertex];
      sum[0] += area * normals[n];
      sum[1] += area * normals[n + 1];
      sum[2] += area * normals[n + 2];
    }
  }
  const result = new Uint8Array(verts);
  const output = new Int8Array(result.buffer);
  for (let i = 0; i < vCount; i++) {
    if (!atVertex[i]) continue;
    const [nx, ny, nz] = atVertex[i];
    // Three mesh rows per batten exaggerate each fold at grazing angles.
    // Retain the broad horizontal belly and a softer vertical cloth fold.
    const y = ny * .4, length = Math.hypot(nx, y, nz);
    if (!length) continue;
    const n = i * STRIDE + 12;
    output[n] = Math.round(nx / length * 127);
    output[n + 1] = Math.round(y / length * 127);
    output[n + 2] = Math.round(nz / length * 127);
    // At the curled tips, snorm8 rounding can cross the sheet plane by a
    // fraction of one step. Round toward the original side in that case.
    const side = Math.sign(nx * .485 + nz * .875);
    if (side * (output[n] * .485 + output[n + 2] * .875) < 0) output[n + 2] += side;
  }
  return result;
}

// Half-width of the hull at the waterline per station, plus lantern positions.
function analyseMesh(m) {
  const { vCount, bbox, dv } = m;
  const z0 = bbox[2], z1 = bbox[5];
  const hw = new Float32Array(HULL_STATIONS + 2);
  const has = new Uint8Array(HULL_STATIONS);
  const lantern = [];
  // bounding boxes of the tagged parts: turning wheel (w = 255) and helmsman (w = 200)
  const wheelBox = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  const crewBox = wheelBox.slice();
  const grow = (b, x, y, z) => {
    b[0] = Math.min(b[0], x); b[1] = Math.min(b[1], y); b[2] = Math.min(b[2], z);
    b[3] = Math.max(b[3], x); b[4] = Math.max(b[4], y); b[5] = Math.max(b[5], z);
  };
  for (let i = 0; i < vCount; i++) {
    const o = 64 + i * STRIDE;
    const x = dv.getFloat32(o, true), y = dv.getFloat32(o + 4, true), z = dv.getFloat32(o + 8, true);
    const mat = dv.getUint8(o + 24);
    if (HULL_MATS.has(mat) && Math.abs(y) < 0.6) {
      const s = Math.round((z - z0) / (z1 - z0) * (HULL_STATIONS - 1));
      hw[s] = Math.max(hw[s], Math.abs(x));
      has[s] = 1;
    }
    // lanterns glow at full strength; the dimmer stern windows get no point light
    if (mat === MAT_LANTERN && dv.getUint8(o + 26) > 250) lantern.push(x, y, z);
    const tag = dv.getUint8(o + 27);
    if (tag === 255 && mat !== 2 && mat !== 8) grow(wheelBox, x, y, z);
    if (tag === 200) grow(crewBox, x, y, z);
  }
  // fill empty stations between occupied ones
  for (let s = 0; s < HULL_STATIONS; s++) {
    if (has[s]) continue;
    let a = s - 1, b = s + 1;
    while (a >= 0 && !has[a]) a--;
    while (b < HULL_STATIONS && !has[b]) b++;
    if (a >= 0 && b < HULL_STATIONS) hw[s] = hw[a] + (hw[b] - hw[a]) * (s - a) / (b - a);
  }
  hw[HULL_STATIONS] = z0; hw[HULL_STATIONS + 1] = z1;
  let wlMin = Infinity, wlMax = -Infinity, beam = 0;
  for (let s = 0; s < HULL_STATIONS; s++) {
    if (hw[s] <= 0.05) continue;
    const z = z0 + (z1 - z0) * s / (HULL_STATIONS - 1);
    wlMin = Math.min(wlMin, z); wlMax = Math.max(wlMax, z); beam = Math.max(beam, hw[s]);
  }
  // greedy 1 m clusters of lantern glass -> point lights
  const lights = [];
  for (let i = 0; i < lantern.length; i += 3) {
    let c = lights.find((l) => Math.hypot(l.x / l.n - lantern[i], l.y / l.n - lantern[i + 1], l.z / l.n - lantern[i + 2]) < 1.0);
    if (!c) { c = { x: 0, y: 0, z: 0, n: 0 }; lights.push(c); }
    c.x += lantern[i]; c.y += lantern[i + 1]; c.z += lantern[i + 2]; c.n++;
  }
  lights.sort((a, b) => b.n - a.n);
  const lanterns = lights.slice(0, MAX_LANTERNS).map((l) => [l.x / l.n, l.y / l.n, l.z / l.n]);
  if (!isFinite(wlMin)) { wlMin = z0 * 0.8; wlMax = z1 * 0.8; beam = (bbox[3] - bbox[0]) * 0.4; }
  const centreOf = (b) => (isFinite(b[0]) ? [(b[0] + b[3]) / 2, (b[1] + b[4]) / 2, (b[2] + b[5]) / 2] : [0, 0, 0]);
  const wheel = centreOf(wheelBox);
  const crew = centreOf(crewBox);
  crew[1] = isFinite(crewBox[1]) ? crewBox[1] : 0;   // pivot at the feet
  // eyes: below the hat crown, at the front half of the head; the neck a bit lower
  const top = isFinite(crewBox[4]) ? crewBox[4] : 2;
  const hasEye = m.eyeHdr[1] !== 0;
  const eye = hasEye ? [m.eyeHdr[0], m.eyeHdr[1], m.eyeHdr[2]] : [crew[0], top - 0.32, crew[2] - 0.08];
  const neck = hasEye ? m.eyeHdr[3] : top - 0.48;
  return { hw, wlMin, wlMax, beam, lanterns, wheel, crew, eye, neck };
}

async function createShipAssets(device, R, url, ornaments, embedded, pipelineSource) {
  const mesh = parseMesh(await loadMesh(url, embedded ?? (typeof SHIP_B64 === 'undefined' ? null : SHIP_B64)));
  const hull = analyseMesh(mesh);
  const halfLen = (hull.wlMax - hull.wlMin) * 0.5;
  const midZ = (hull.wlMax + hull.wlMin) * 0.5;
  const bb = mesh.bbox;
  const radius = 0.5 * Math.hypot(bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2]) + 0.5;
  const centre = [(bb[0] + bb[3]) / 2, (bb[1] + bb[4]) / 2, (bb[2] + bb[5]) / 2];

  function uploadMesh(part, vertices = part.verts) {
    const vbuf = device.createBuffer({ size: part.verts.byteLength, usage: BUF.VERTEX | BUF.COPY_DST, label: 'ship vertices' });
    device.queue.writeBuffer(vbuf, 0, vertices);
    const iBytes = part.iCount * 4;
    const ibuf = device.createBuffer({ size: iBytes, usage: BUF.INDEX | BUF.COPY_DST, label: 'ship indices' });
    device.queue.writeBuffer(ibuf, 0, new Uint8Array(part.dv.buffer, 64 + part.vCount * STRIDE, iBytes));
    const panels=R.finishArt?.livery?fleetSailPanels(part):new Float32Array(part.vCount*3);
    const panelBuffer=device.createBuffer({label:'individual sail artwork UVs',size:panels.byteLength,usage:BUF.VERTEX|BUF.COPY_DST});
    device.queue.writeBuffer(panelBuffer,0,panels);
    return { vbuf, ibuf, panelBuffer, count: part.iCount };
  }
  const hasLivery = ornaments && typeof ZHENHAI_SKIN !== 'undefined';
  const visibleMesh = hasLivery ? parseMesh(await loadMesh(null, ZHENHAI_SKIN)) : mesh;
  const drawParts = [uploadMesh(visibleMesh, hasLivery && R.finishArt ? zhenhaiCanvasVertices(visibleMesh) : visibleMesh.verts)];
  async function paintTexture(label, uri) {
    const image = uri ? await (await fetch(uri)).blob() : null;
    const bitmap = image ? await createImageBitmap(image,{colorSpaceConversion:'none'}) : null;
    const w=bitmap?.width || 1, h=bitmap?.height || 1;
    const levels=1+Math.floor(Math.log2(Math.max(w,h)));
    const texture=device.createTexture({label,format:'rgba8unorm',size:[w,h],mipLevelCount:levels,
      usage:TEX.TEXTURE_BINDING | TEX.RENDER_ATTACHMENT | TEX.COPY_DST});
    if (bitmap) {
      for (let level=0;level<levels;level++) {
        const width=Math.max(1,w>>level),height=Math.max(1,h>>level);
        const scaled=level ? await createImageBitmap(bitmap,{resizeWidth:width,resizeHeight:height,resizeQuality:'high'}) : bitmap;
        device.queue.copyExternalImageToTexture({source:scaled},{texture,mipLevel:level},[width,height]);
        if (level) scaled.close();
      }
      bitmap.close();
    }
    return texture.createView();
  }
  const [hemView,albedoView] = await Promise.all([
    paintTexture('painted sail hem',hasLivery ? artURL(ZHENHAI_HEM,'image/png') : null),
    paintTexture('carved dragon albedo',hasLivery ? artURL(ZHENHAI_ALBEDO,'image/jpeg') : null),
  ]);
  if(!fleetFinishCache.has(R))fleetFinishCache.set(R,Promise.all([
    paintTexture('fleet wood tone, relief, wear',R.finishArt?.timber?artURL(R.finishArt.timber,'image/png'):null),
    paintTexture('fleet linen tone, relief, wear',R.finishArt?.linen?artURL(R.finishArt.linen,'image/png'):null),
    paintTexture('fleet sail heraldry',R.finishArt?.livery?artURL(R.finishArt.livery,'image/webp'):null),
    paintTexture('weathered deck planks',R.finishArt?.deck?artURL(R.finishArt.deck,'image/webp'):null),
  ]));
  const [timberView,linenView,liveryView,plankView]=await fleetFinishCache.get(R);
  if (ornaments) {
    const layer = await loadMesh('assets/zhenhai/ornaments.bin', typeof ORNAMENT_B64 === 'undefined' ? null : ORNAMENT_B64);
    drawParts.push(uploadMesh(parseMesh(layer)));
  }
  const hullBuf = device.createBuffer({ size: hull.hw.byteLength, usage: BUF.STORAGE | BUF.COPY_DST, label: 'hull widths' });
  device.queue.writeBuffer(hullBuf, 0, hull.hw);

  const vertexBuffers = [{
    arrayStride: STRIDE,
    attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' },
      { shaderLocation: 1, offset: 12, format: 'snorm8x4' },
      { shaderLocation: 2, offset: 16, format: 'float16x2' },
      { shaderLocation: 3, offset: 20, format: 'unorm8x4' },
      { shaderLocation: 4, offset: 24, format: 'unorm8x4' },
    ],
  },{arrayStride:12,attributes:[{shaderLocation:5,offset:0,format:'float32x3'}]}];
  async function pipelines(){
    if(pipelineSource)return [pipelineSource.pipe,pipelineSource.reflPipe,pipelineSource.shadowPipe,pipelineSource.probePipe];
    const [shipMod, shadowMod] = await Promise.all([R.shader(SHIP, 'ship'), R.shader(SHIP_SHADOW, 'ship shadow')]);
    return Promise.all([
    device.createRenderPipelineAsync({
      label: 'ship', layout: 'auto',
      vertex: { module: shipMod, entryPoint: 'vs', buffers: vertexBuffers },
      fragment: { module: shipMod, entryPoint: 'fs', targets: [{ format: R.HDR }] },
      // sails and flags are two opposite-facing sheets, so back faces are culled
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
      multisample: { count: R.MSAA },
    }),
    device.createRenderPipelineAsync({
      label: 'ship reflection', layout: 'auto',
      vertex: { module: shipMod, entryPoint: 'vsRefl', buffers: vertexBuffers },
      fragment: { module: shipMod, entryPoint: 'fsRefl', targets: [{ format: R.HDR }] },
      primitive: { topology: 'triangle-list', cullMode: 'front' },  // mirroring flips the winding
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
    }),
    device.createRenderPipelineAsync({
      label: 'ship shadow', layout: 'auto',
      vertex: { module: shadowMod, entryPoint: 'vs', buffers: vertexBuffers },
      fragment: { module: shadowMod, entryPoint: 'fs', targets: [] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    }),
    R.computePipe(SHIP_PROBE, 'ship probe'),
    ]);
  }
  const [pipe,reflPipe,shadowPipe,probePipe]=await pipelines();
  return { mesh, hull, halfLen, midZ, radius, centre, drawParts, hemView, albedoView,timberView,linenView,plankView,liveryView, hullBuf, pipe, reflPipe, shadowPipe, probePipe };
}

async function createShip(device, R, { assets, spawn, team = 0, sailLivery = 0, ornaments = false, embedded, pipelineSource } = {}) {
  const qs = new URLSearchParams(location.search);
  assets ??= await createShipAssets(device, R, qs.get('shipmesh') || 'assets/fuchuan.bin', ornaments, embedded, pipelineSource);
  const { mesh, hull, halfLen, midZ, radius, centre, drawParts, hemView, albedoView,timberView,linenView,plankView,liveryView, hullBuf, pipe, reflPipe, shadowPipe, probePipe } = assets;
  const ubo = device.createBuffer({ size: 336, usage: BUF.UNIFORM | BUF.COPY_DST, label: 'ship ubo' });
  const U = new Float32Array(84);
  const shadowTex = device.createTexture({
    label: 'ship shadow', size: [SHADOW_RES, SHADOW_RES], format: 'depth32float',
    usage: TEX.RENDER_ATTACHMENT | TEX.TEXTURE_BINDING,
  });
  const shadowView = shadowTex.createView();
  const shadowSamp = device.createSampler({ compare: 'less', magFilter: 'linear', minFilter: 'linear' });

  const bgOf = (p, entries) => device.createBindGroup({
    layout: p.getBindGroupLayout(0), entries: entries.map((r, i) => ({ binding: i, resource: r })),
  });
  const bg = bgOf(pipe, [{ buffer: R.frameUBO }, R.transView, R.skyView, R.sampClamp, { buffer: ubo },
    R.envCubeView, shadowView, shadowSamp, { buffer: R.sunVisBuf }, hemView, albedoView,timberView,linenView,plankView,liveryView]);
  const bgRefl = bgOf(reflPipe, [{ buffer: R.frameUBO }, R.transView, R.skyView, R.sampClamp, { buffer: ubo },
    R.envCubeView, shadowView, shadowSamp, { buffer: R.sunVisBuf }, hemView, albedoView,timberView,linenView,plankView,liveryView]);
  const bgShadow = bgOf(shadowPipe, [{ buffer: ubo }]);
  // mirrored ship at half resolution; alpha marks where it covers the sea
  let reflTex = null, reflDepth = null;
  const reflPass = {
    colorAttachments: [{ view: null, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: null, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'discard' },
  };
  function resize(w, h) {
    for (const t of [reflTex, reflDepth]) t && t.destroy();
    const rw = Math.max(1, w >> 1), rh = Math.max(1, h >> 1);
    reflTex = device.createTexture({ label: 'ship refl', size: [rw, rh], format: R.HDR, usage: TEX.RENDER_ATTACHMENT | TEX.TEXTURE_BINDING });
    reflDepth = device.createTexture({ label: 'ship refl depth', size: [rw, rh], format: 'depth32float', usage: TEX.RENDER_ATTACHMENT });
    reflPass.colorAttachments[0].view = reflTex.createView();
    reflPass.depthStencilAttachment.view = reflDepth.createView();
    return reflPass.colorAttachments[0].view;
  }
  const shadowPass = {
    colorAttachments: [],
    depthStencilAttachment: { view: shadowView, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
  };

  // Place probes in the measured waterline footprints of this SHP1 hull.
  const waterline = [];
  const probeLocal = new Float32Array(SHIP_PROBES * 2);
  const hullZ0 = hull.hw[HULL_STATIONS], hullZ1 = hull.hw[HULL_STATIONS + 1];
  for (const station of [-.82, -.42, 0, .42, .82]) {
    const z = midZ + station * halfLen;
    const u = Math.max(0, Math.min(HULL_STATIONS - 1, (z - hullZ0) / (hullZ1 - hullZ0) * (HULL_STATIONS - 1)));
    const i = Math.floor(u), j = Math.min(i + 1, HULL_STATIONS - 1);
    const width = hull.hw[i] + (hull.hw[j] - hull.hw[i]) * (u - i);
    const x = .74 * (width > .2 ? width : hull.beam * .55);
    waterline.push([-x, z], [x, z]);
  }
  for (let k = 0; k < SHIP_PROBES; k++) {
    const [x, z] = waterline[k] || [0, midZ];
    probeLocal[2*k] = x; probeLocal[2*k+1] = z;
  }
  const probeUBO = device.createBuffer({ size: SHIP_PROBES * 8, usage: BUF.UNIFORM | BUF.COPY_DST, label: 'ship probe pts' });
  const probeF = new Float32Array(SHIP_PROBES * 2);
  const probeOut = device.createBuffer({ size: SHIP_PROBES * 4, usage: BUF.STORAGE | BUF.COPY_SRC, label: 'ship probe out' });
  const probeRead = device.createBuffer({ size: SHIP_PROBES * 4, usage: BUF.MAP_READ | BUF.COPY_DST, label: 'ship probe read' });
  const bgProbe = bgOf(probePipe, [{ buffer: R.frameUBO }, { buffer: probeUBO }, R.dispView, R.samplerSim, { buffer: probeOut }]);
  const heights = new Float32Array(SHIP_PROBES);
  let probePending = false, probeCopied = false, haveHeights = false;
  let generation = 0, probeGeneration = 0, sinking = 0;
  const onProbe = () => {
    if (generation === probeGeneration) {
      heights.set(new Float32Array(probeRead.getMappedRange()));
      haveHeights = true;
    }
    probeRead.unmap();
    probePending = false;
  };
  const onProbeFail = () => { probePending = false; };

  const [spawnX, spawnZ, spawnHeading] = (qs.get('ship') || '0,0,10').split(',').map(Number);
  const voyage = createVoyage({
    spawn: spawn ?? { x: spawnX, z: spawnZ, headingDeg: spawnHeading,
      sail: qs.has('sail') ? Number(qs.get('sail')) : undefined },
    probes: waterline, centreZ: midZ, halfLen,
  });
  const st = Object.assign(voyage.state, { halfLen, beam: hull.beam, midZ, radius, centre });
  const B = { r: [1, 0, 0], u: [0, 1, 0], b: [0, 0, 1], f: [0, 0, -1] };
  const command = { trim: 0, helm: 0 }, wind = { directionDeg: 0, speed: 0 };
  const holdHelm = !spawn && qs.has('helm') ? Number(qs.get('helm')) : null;
  function reset() {
    voyage.reset();
    haveHeights = false;
    generation++;
    setSinking(0);
  }
  function setSinking(progress) {
    sinking = progress;
    pose();
  }

  function update(dt, keys, windDirDeg, windSpeed, pilot) {
    const up = Boolean(keys.KeyW || keys.ArrowUp), down = Boolean(keys.KeyS || keys.ArrowDown);
    const left = Boolean(keys.KeyA || keys.ArrowLeft), right = Boolean(keys.KeyD || keys.ArrowRight);
    const keyTrim = up && down ? (keys._trim || 0) : Number(up) - Number(down);
    const keyHelm = left && right ? (keys._helm || 0) : Number(right) - Number(left);
    command.trim = pilot?.trim ?? keyTrim;
    command.helm = pilot?.helm ?? holdHelm ?? keyHelm;
    command.moored=Boolean(pilot?.moored);
    wind.directionDeg = windDirDeg; wind.speed = windSpeed;
    if (!sinking) voyage.advance(dt, command, wind, haveHeights ? heights : null);
    pose();

    const sin = Math.sin(st.yaw), cos = Math.cos(st.yaw);
    for (let i = 0; i < SHIP_PROBES; i++) {
      const lx = probeLocal[i * 2], lz = probeLocal[i * 2 + 1];
      probeF[i * 2] = st.x + cos * lx - sin * lz;
      probeF[i * 2 + 1] = st.z + sin * lx + cos * lz;
    }
    device.queue.writeBuffer(probeUBO, 0, probeF);
  }

  function pose() {
    // Turn the measured roll and pitch into the renderer's right/up/back basis.
    const sin = Math.sin(st.yaw), cos = Math.cos(st.yaw);
    const heel=1.11*Math.sin(Math.PI*.52*sinking)**.82;
    const across = Math.tan(Math.min(1.34,st.roll+heel)), longitudinal = Math.tan(st.pitch+.31*sinking);
    const nx = -(across * cos - longitudinal * sin), nz = -(across * sin + longitudinal * cos);
    const invN = 1 / Math.hypot(nx, 1, nz);
    const ux = nx * invN, uy = invN, uz = nz * invN;
    const dot = -sin * ux + cos * uz;
    const bx = -sin - dot*ux, by = -dot*uy, bz = cos - dot*uz;
    const invB = 1 / Math.hypot(bx, by, bz);
    B.u[0] = ux; B.u[1] = uy; B.u[2] = uz;
    B.b[0] = bx * invB; B.b[1] = by * invB; B.b[2] = bz * invB;
    B.r[0] = uy*B.b[2] - uz*B.b[1];
    B.r[1] = uz*B.b[0] - ux*B.b[2];
    B.r[2] = ux*B.b[1] - uy*B.b[0];
    for (let i = 0; i < 3; i++) B.f[i] = -B.b[i];

  }

  const visualHeave = () => st.heave - 35 * sinking ** 1.17;
  // world position of a ship-local point
  function toWorld(lx, ly, lz, out) {
    out[0] = st.x + B.r[0] * lx + B.u[0] * ly + B.b[0] * lz;
    out[1] = visualHeave() + B.r[1] * lx + B.u[1] * ly + B.b[1] * lz;
    out[2] = st.z + B.r[2] * lx + B.u[2] * ly + B.b[2] * lz;
    return out;
  }

  const tmp = [0, 0, 0];
  function writeUniforms(cam, sunDir, time, hideHead, hit = 0, recoil = 0, eyeGlow = 0, sailDamage = 0) {
    // model: columns r, u, b, translation (camera-relative)
    U.fill(0);
    U.set([B.r[0], B.r[1], B.r[2], 0, B.u[0], B.u[1], B.u[2], 0, B.b[0], B.b[1], B.b[2], 0,
      st.x - cam.x, visualHeave() - cam.y, st.z - cam.z, 1], 0);
    // shadow: orthographic along the sun direction around the ship's bounding sphere
    toWorld(centre[0], centre[1], centre[2], tmp);
    const cx = tmp[0] - cam.x, cy = tmp[1] - cam.y, cz = tmp[2] - cam.z;
    const L = sunDir;
    let ex = [L[2], 0, -L[0]];
    let l = Math.hypot(ex[0], ex[2]) || 1; ex = [ex[0] / l, 0, ex[2] / l];
    const ey = [L[1] * ex[2] - L[2] * ex[1], L[2] * ex[0] - L[0] * ex[2], L[0] * ex[1] - L[1] * ex[0]];
    const rr = radius, depth = radius + SHADOW_FAR;
    const cL = cx * L[0] + cy * L[1] + cz * L[2];
    const s = 16;
    U[s + 0] = ex[0] / rr; U[s + 4] = ex[1] / rr; U[s + 8] = ex[2] / rr; U[s + 12] = -(cx * ex[0] + cy * ex[1] + cz * ex[2]) / rr;
    U[s + 1] = ey[0] / rr; U[s + 5] = ey[1] / rr; U[s + 9] = ey[2] / rr; U[s + 13] = -(cx * ey[0] + cy * ey[1] + cz * ey[2]) / rr;
    U[s + 2] = -L[0] / depth; U[s + 6] = -L[1] / depth; U[s + 10] = -L[2] / depth; U[s + 14] = (rr + cL) / depth;
    U[s + 15] = 1;
    const flick = Math.sin(time * 9.1) * 0.5 + Math.sin(time * 23.7 + 1.3) * 0.3 + Math.sin(time * 3.3) * 0.2;
    U[32] = time; U[33] = Math.max(sailDamage,sinking)>0 ? -Math.max(sailDamage,sinking) : 0.4 + 0.6 * st.sail; U[34] = 1 + 0.12 * flick; U[35] = 1 / SHADOW_RES;
    U[36] = st.x; U[37] = st.z; U[38] = Math.sin(st.yaw); U[39] = -Math.cos(st.yaw);
    U[40] = sinking ? 0 : st.speed; U[41] = halfLen; U[42] = hull.beam; U[43] = midZ;
    hull.lanterns.forEach((p, i) => {
      toWorld(p[0], p[1], p[2], tmp);
      U[44 + i * 4] = tmp[0] - cam.x; U[45 + i * 4] = tmp[1] - cam.y; U[46 + i * 4] = tmp[2] - cam.z; U[47 + i * 4] = 2.2;
    });
    U[60] = st.heave - cam.y; U[61] = st.sail; U[62] = hideHead ? 1 : 0; U[63] = hull.neck;
    U[64] = hull.wheel[0]; U[65] = hull.wheel[1]; U[66] = hull.wheel[2]; U[67] = -st.rudder * 2.5 * Math.PI;
    U[68] = hull.crew[0]; U[69] = hull.crew[1]; U[70] = hull.crew[2]; U[71] = -st.tiltZ * 0.75;
    U[72] = st.tiltX * 0.75; U[73] = st.fill; U[74] = st.gust; U[75] = Number(Boolean(R.finishArt));
    U[80] = sailLivery;
    U[76] = team; U[77] = hit / .32; U[78] = recoil; U[79] = eyeGlow;
    device.queue.writeBuffer(ubo, 0, U);
  }

  function encodeCompute(cp) {
    cp.setPipeline(probePipe);
    cp.setBindGroup(0, bgProbe);
    cp.dispatchWorkgroups(1);
  }
  function encodeShadow(enc,castDeckShadow) {
    const p = enc.beginRenderPass(shadowPass);
    if (sinking < 1) {drawModel(p, shadowPipe, bgShadow);castDeckShadow?.(p);}
    p.end();
  }
  function encodeProbeReadback(enc) {
    probeCopied = !probePending;
    if (probeCopied) {
      enc.copyBufferToBuffer(probeOut, 0, probeRead, 0, SHIP_PROBES * 4);
      probeGeneration = generation;
    }
  }
  function encodeReflection(enc, companion, extraShips=[]) {
    const p = enc.beginRenderPass(reflPass);
    drawReflection(p);
    companion?.drawReflection(p);
    for (const extra of extraShips) extra.drawReflection(p);
    p.end();
  }
  function drawModel(rp, pipeline, bindGroup) {
    rp.setPipeline(pipeline);
    rp.setBindGroup(0, bindGroup);
    for (const part of drawParts) {
      rp.setVertexBuffer(0, part.vbuf);
      rp.setVertexBuffer(1, part.panelBuffer);
      rp.setIndexBuffer(part.ibuf, 'uint32');
      rp.drawIndexed(part.count);
    }
  }
  function draw(rp) { drawModel(rp, pipe, bg); }
  function drawReflection(rp) { if (sinking < 1) drawModel(rp, reflPipe, bgRefl); }
  function afterSubmit() {
    if (probeCopied) { probePending = true; probeRead.mapAsync(GPUMapMode.READ).then(onProbe, onProbeFail); }
  }

  return {
    st, B, ubo, hullBuf, assets, crewEye: hull.eye, mastHeight: mesh.bbox[4], shadowView, shadowSamp, resize, update, toWorld, writeUniforms,
    reset, setSinking, offset: voyage.offset,
    encodeCompute, encodeShadow, encodeProbeReadback, encodeReflection, draw, drawReflection, afterSubmit,
  };
}


// js/hai-route-armory.js
// Shared balance contract for the port and the visual arcade battle.
const cannonProfiles=Object.freeze({
  standard:Object.freeze({id:'standard',seal:'衡',name:'常备炮',role:'均衡 · 航线护航',reload:3.3,impact:10,rig:24,slots:0,price:0,detail:'装填和重击两头都顾得到。'}),
  rapid:Object.freeze({id:'rapid',seal:'疾',name:'速装炮组',role:'制帆 · 接舷开路',reload:2.3,impact:7,rig:24,slots:2,price:125,detail:'缩短装填，持续牵制敌帆。破舷伤害较低。'}),
  heavy:Object.freeze({id:'heavy',seal:'沉',name:'重击炮组',role:'破舷 · 正面交锋',reload:4.6,impact:15,rig:21,slots:4,price:180,detail:'一轮重击更强，等下一轮更久。占用更多货舱。'}),
});
const cannonProfile=id=>Object.hasOwn(cannonProfiles,id)?cannonProfiles[id]:cannonProfiles.standard;


// js/hai-route-boarding.js
// An arcade encounter measured in game-world meters and fixed tactical phases.
const boardingSailLimit=52;
const boardingResolveTime=.78;
const boardingInstructions={
  distance:['贴近敌舰','收拢两舰之间的距离。'], alignment:['让两舰并行','跟着敌舰同一航向，别从船尾或船首顶过去。'],
  speed:['放慢并匹配速度','收帆减速，两舰速度差太大。'], sail:['先破坏敌舰帆装','按 2 切制帆，击中对方后再贴近。'],
  cooldown:['拉开后重新接舷','等水手重新集结，再寻找下一次机会。'],
  ready:['已并舷 · 可接舷','按 E 或点「抛缆接舷」。'], inactive:['接舷不可用','本局已结束或正在接舷。'],
};
const boardingOrders=Object.freeze([
  Object.freeze({id:'charge',title:'赤旗准备冲阵',lead:'正面迎击要付出代价，守阵可以反击。',strike:24,hit:28,guard:36,block:5}),
  Object.freeze({id:'brace',title:'赤旗缩回阵线',lead:'对手收住攻势，出击可压低他们的士气。',strike:25,hit:8,guard:8,block:0}),
  Object.freeze({id:'feint',title:'赤旗侧翼露空',lead:'对手正换阵，出击收效最大。',strike:40,hit:16,guard:16,block:4}),
]);
const boardingOrder=beat=>boardingOrders[(beat-1)%boardingOrders.length];
const boardClamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const boardAngle=x=>Math.atan2(Math.sin(x),Math.cos(x));
const boardCenter=s=>[s.x-Math.sin(s.yaw)*(s.midZ||0),s.z+Math.cos(s.yaw)*(s.midZ||0)];
function boardingCheck(state,poses) {
  if(!poses?.[0]||!poses[1]||!state.boardingEnabled||state.winner!==null||state.boarding)return {code:'inactive'};
  const [a,b]=poses,[ax,az]=boardCenter(a),[bx,bz]=boardCenter(b);
  const dx=bx-ax,dz=bz-az,range=Math.hypot(dx,dz),forward=dx*Math.sin(a.yaw)-dz*Math.cos(a.yaw),lateral=dx*Math.cos(a.yaw)+dz*Math.sin(a.yaw);
  const beamGap=Math.max(0,Math.abs(lateral)-a.beam-b.beam);
  const data={range,beamGap,forward,side:lateral<0?-1:1,speedGap:Math.abs((a.speed||0)-(b.speed||0))};
  if(state.boardingAgain>state.time)return {...data,code:'cooldown'};
  if(range>31||beamGap>8.8)return {...data,code:'distance'};
  if(Math.abs(boardAngle(b.yaw-a.yaw))>.61||Math.abs(forward)>Math.min(9,(a.halfLen+b.halfLen)*.37)||Math.abs(lateral)<a.beam+b.beam-.3)return {...data,code:'alignment'};
  if(data.speedGap>2.15||Math.max(a.speed||0,b.speed||0)>4.6)return {...data,code:'speed'};
  if(state.ships[1].sailCondition>boardingSailLimit)return {...data,code:'sail'};
  return {...data,code:'ready'};
}
function boardingStart(state,poses) {
  const gate=boardingCheck(state,poses);
  if(gate.code!=='ready')return false;
  state.shots.length=0;
  state.boarding={side:gate.side,phase:'command',left:0,enemy:100,our:state.crewMorale,
    acted:false,answer:'',beat:1,serial:1,note:'缆索已系紧。选择本回合的指令。',log:[]};
  return true;
}
function boardingFinish(state,reason) {
  state.crewMorale=reason==='retreat'?Math.max(24,state.boarding.our-12):24;
  state.boarding=null;state.boardingAgain=state.time+5;
  state.feedback={code:reason==='retreat'?'board-retreat':'board-repelled',from:0,until:state.time+3};
}
function boardingAct(state,action) {
  const a=state.boarding;
  if(!a||state.winner!==null)return false;
  if(action==='withdraw'){boardingFinish(state,'retreat');return true;}
  if(a.phase==='flag'&&action==='claim'){
    state.winner=0;state.finish='capture';state.crewMorale=a.our;
    a.answer='claim';a.serial++;a.capturedAt=state.time;a.note='赤旗降下 · 拿捕成功';
    return true;
  }
  if(a.phase!=='command'||!['guard','press'].includes(action))return false;
  const order=boardingOrder(a.beat), guard=action==='guard';
  const enemyLoss=Math.min(a.enemy,guard?order.guard:order.strike);
  const ourLoss=Math.min(a.our,guard?order.block:order.hit);
  a.enemy=boardClamp(a.enemy-enemyLoss,0,100);
  a.our=boardClamp(a.our-ourLoss,0,100);
  a.answer=action;a.answerAt=state.time;a.phase='resolve';a.acted=true;a.left=boardingResolveTime;a.serial++;
  const foe=order.id==='charge'?'赤旗冲阵':order.id==='brace'?'赤旗守阵':'赤旗变阵';
  a.note=guard?(order.id==='charge'?'守住舷口，反击奏效。':'守阵稳住阵线。'):'出击压低赤旗士气。';
  a.log.push({turn:a.beat,player:guard?'守阵':'出击',foe,ourLoss,enemyLoss});
  return true;
}
function boardingTick(state,dt) {
  const a=state.boarding;
  if(!a||state.winner!==null||a.phase!=='resolve')return;
  a.left=Math.max(0,a.left-dt);
  if(a.left>0)return;
  if(a.our===0){boardingFinish(state,'repelled');return;}
  a.acted=false;a.answer='';a.serial++;
  if(a.enemy===0){a.phase='flag';a.note='敌阵已溃退，可以夺旗。';}
  else{a.phase='command';a.beat++;a.note='交换结束，选择下一回合的指令。';}
}


// js/hai-route-boarding-view.js

const boardingPortrait=enemy=>typeof BOARDING_PORTRAITS==='undefined'
  ?'assets/ui/boarding/crew-'+(enemy?'pirate':'watch')+'.webp':BOARDING_PORTRAITS[enemy?'pirate':'watch'];
const combatPortrait=enemy=>`<figure class="turn-portrait"><img alt="" src="${boardingPortrait(enemy)}">${boardEmblem(enemy)}</figure>`;
const boardEmblem=(enemy=false)=>`<svg viewBox="0 0 140 150" aria-hidden="true">
 <path d="M70 2 132 24v64c0 24-26 45-62 59C34 133 8 112 8 88V24Z" fill="var(--banner)" stroke="#d3ad6d" stroke-width="2"/>
 <path d="M70 12 121 31v57c0 17-21 36-51 48-30-12-51-31-51-48V31Z" fill="none" stroke="#e5c084" stroke-opacity=".45"/>
 ${enemy?'<path d="m41 59 23 19-23 23 12 10 21-26 23 21 10-10-26-22 20-22-10-9-18 24-23-19z" fill="#efc398"/>':'<path d="M38 80h64l-11 14H50Zm32-37 25 32H71zm-6 11v21H48zm-28 48c10 5 17 5 27 0 12 5 21 5 31 0 5 2 8 3 11 2" fill="none" stroke="#efd49e" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>'}
 </svg>`;
function createBoardingHud({request,act,finish,restart,standalone,practice,view=true}) {
  if(!view)return {sync:()=>{}};
  const h=document.createElement('section');
  h.id='boarding-hud';
  h.setAttribute('aria-label','并舷与甲板战');
  h.innerHTML=`
    <div class="boarding-signal" hidden>
      <div class="boarding-signal-mark" aria-hidden="true"><span>舷</span></div>
      <div class="boarding-signal-text"><small>赤旗接战 <b></b></small><strong></strong><p></p></div>
      <button type="button" class="boarding-launch"><kbd>E</kbd> 抛缆接舷</button>
    </div>
    <section class="boarding-stage boarding-turn-screen" aria-labelledby="boarding-turn-title" hidden>
      <header class="turn-heading"><p>海路 · 接舷战</p><h1 id="boarding-turn-title" tabindex="-1">甲板交锋</h1><small>回合制白兵战</small></header>
      <div class="turn-field">
        <div class="turn-token friendly" aria-label="镇海号水手">
          ${combatPortrait(false)}<span>青旗阵线</span><b>镇海号</b>
          <div class="battle-flag friendly"><small>士气</small><b>100</b><i></i></div>
        </div>
        <div class="turn-center" aria-live="polite">
          <small class="boarding-round"></small><span class="turn-divider" aria-hidden="true">◇</span><i class="turn-impact" aria-hidden="true"></i>
          <h2 class="turn-cue"></h2><p class="turn-detail"></p>
          <p class="turn-exchange" hidden></p>
        </div>
        <div class="turn-token adverse" aria-label="赤旗船水手">
          ${combatPortrait(true)}<span>敌方阵线</span><b>赤旗船</b>
          <div class="battle-flag adverse"><small>士气</small><b>100</b><i></i></div>
        </div>
      </div>
      <section class="turn-orders" aria-label="白兵指令">
        <div class="boarding-actions">
          <button type="button" data-board-action="guard"><kbd>J</kbd><b>守阵</b><small>卸去冲势 · 等隙反击</small></button>
          <button type="button" data-board-action="press"><kbd>K</kbd><b>出击</b><small>压低敌方士气</small></button>
          <button type="button" data-board-action="claim"><kbd>L</kbd><b>夺旗</b><small>敌方士气归零后可用</small></button>
        </div>
        <footer><span class="boarding-note"></span><button type="button" data-board-action="withdraw"><kbd>Esc</kbd> 撤回海战</button></footer>
      </section>
    </section>
    <section class="boarding-capture" hidden aria-label="拿捕结果">
      <div class="boarding-result-seal" aria-hidden="true">俘</div>
      <small>甲板战报 · 赤旗降下</small><h2>拿捕成功</h2>
      <p>敌船尚未沉没。决定带走什么。</p>
      <div>
        <button type="button" data-board-loot="cargo"><b>保全货箱</b><small>135 金 · 1 经验</small></button>
        <button type="button" data-board-loot="intel"><b>缴获航图</b><small>白礁线索 · 2 经验</small></button>
      </div>
      <footer><span class="boarding-capture-note">${standalone?'试航不改变存档。':'战利品仅首次结算，随后回到原航段。'}</span>
      ${standalone?'<button type="button" data-board-restart hidden>再来一局 <kbd>R</kbd></button>':''}</footer>
    </section>`;
  document.body.append(h);
  h.addEventListener('click',ev=>{
    const b=ev.target.closest('button');
    if(!b)return;
    if(b.classList.contains('boarding-launch'))request();
    else if(b.dataset.boardAction)act(b.dataset.boardAction);
    else if(b.dataset.boardLoot)finish(b.dataset.boardLoot);
    else if(b.hasAttribute('data-board-restart'))restart();
  });
  const $=s=>h.querySelector(s), set=(n,t)=>{if(n.textContent!==String(t))n.textContent=t;};
  const signal=$('.boarding-signal'), status=$('.boarding-signal-text strong'), desc=$('.boarding-signal-text p'),
    track=$('.boarding-signal-text small b'), launch=$('.boarding-launch'), stage=$('.boarding-stage'), capture=$('.boarding-capture');
  const ours=$('.battle-flag.friendly'), theirs=$('.battle-flag.adverse'), heading=$('#boarding-turn-title'),
    cue=$('.turn-cue'), detail=$('.turn-detail'), round=$('.boarding-round'), note=$('.boarding-note'),
    exchange=$('.turn-exchange'), actions=Array.from(h.querySelectorAll('.boarding-actions button'));
  let serial=-1, prev='', lastOur=100, lastEnemy=100;
  const touch=matchMedia('(pointer:coarse)');
  function spawnMoraleDelta(flagEl, delta) {
    flagEl.classList.remove('is-morale-hit');
    void flagEl.offsetWidth;
    flagEl.classList.add('is-morale-hit');
    const tag = document.createElement('span');
    tag.className = 'boarding-delta';
    tag.textContent = (delta > 0 ? '+' : '') + delta;
    tag.addEventListener('animationend', () => tag.remove(), { once: true });
    setTimeout(() => tag.remove(), 900);
    flagEl.append(tag);
  }
  function flashAction(action) {
    const b = h.querySelector(`[data-board-action="${action}"]`);
    if (!b) return;
    b.classList.remove('is-pressed');
    void b.offsetWidth;
    b.classList.add('is-pressed');
    setTimeout(() => b.classList.remove('is-pressed'), 180);
  }
  function sync(battle,gate,free,compact=false) {
    const a=battle.boarding;
    const captured=battle.finish==='capture', mode=captured&&battle.time-a.capturedAt>=.72?'capture':a?'deck':'';
    if(mode!==prev){
      document.documentElement.dataset.boarding=mode;
      stage.hidden=!mode;stage.inert=mode==='capture';capture.hidden=mode!=='capture';
      if(mode==='deck'&&a){lastOur=a.our;lastEnemy=a.enemy;heading.focus({preventScroll:true});}
      if(mode==='capture')capture.querySelector('button').focus({preventScroll:true});
      if(!mode){serial=-1;if(prev==='deck'&&gate?.code==='ready')launch.focus({preventScroll:true});}
      prev=mode;
    }
    signal.hidden=!!mode||!gate||battle.winner!==null||free;
    if(!signal.hidden){
      signal.dataset.signal=gate.code;
      signal.dataset.compact=String(compact&&gate.code==='ready');
      const instruction=boardingInstructions[gate.code]??boardingInstructions.inactive;
      set(status,instruction[0]);
      const rest=Math.max(0,Math.ceil(battle.boardingAgain-battle.time));
      const advice=gate.code==='cooldown'?'水手士气 '+battle.crewMorale+' · '+rest+' 秒后可再次并舷':
        touch.matches&&gate.code==='ready'?'点「抛缆接舷」。':
        touch.matches&&gate.code==='sail'?'选「制帆」再齐射，击中后继续贴近。':instruction[1];
      set(desc,advice);
      set(track,practice?'接舷操练':gate.beamGap===undefined?'观测中':('两舷相距 '+Math.round(gate.beamGap)+' m'));
      launch.disabled=gate.code!=='ready';
    }
    if(mode!=='deck'||serial===a.serial)return;
    if(a.our!==lastOur){spawnMoraleDelta(ours,a.our-lastOur);lastOur=a.our;}
    if(a.enemy!==lastEnemy){spawnMoraleDelta(theirs,a.enemy-lastEnemy);lastEnemy=a.enemy;}
    set(ours.querySelector('b'),a.our);set(theirs.querySelector('b'),a.enemy);
    ours.style.setProperty('--morale',a.our/100);theirs.style.setProperty('--morale',a.enemy/100);
    serial=a.serial;stage.dataset.beat=a.phase;stage.dataset.acted=String(a.acted);stage.dataset.answer=a.answer;
    const order=boardingOrder(a.beat), last=a.log.at(-1);
    set(round,`第 ${a.beat} 回合 · ${captured?'胜利':a.phase==='resolve'?'双方交锋':a.phase==='flag'?'夺旗时机':'我方指令'}`);
    set(cue,captured?'赤旗降下':a.phase==='resolve'?last.foe:a.phase==='flag'?'敌阵溃退':order.title);
    set(detail,captured?'拿捕成功。':a.phase==='resolve'?a.note:a.phase==='flag'?'拿捕赤旗，或撤回海战。':order.lead);
    exchange.hidden=!last;
    if(last)set(exchange,`${last.player} · 青旗 −${last.ourLoss} / 赤旗 −${last.enemyLoss}`);
    set(note,a.note);
    for(const b of actions){
      b.disabled=b.dataset.boardAction==='claim'?a.phase!=='flag'||captured:a.phase!=='command';
      b.dataset.suggested=String((a.phase==='flag'&&b.dataset.boardAction==='claim')||
        (a.phase==='command'&&b.dataset.boardAction===(order.id==='charge'?'guard':'press')));
    }
  }
  return {sync,flashAction};
}


// js/hai-route-combat-sfx.js
// Original, short arcade combat cues. Deterministic sample generation so offline tests
// and recordings stay bit-exact; runtime playback routes through a dB master/limiter bus
// with shared mute/volume preferences, micro-variation, anti-spam cooldown, and optional
// standalone battle BGM (disabled when embedded in hai-route.html to prevent double music).
const combatCueRate=24000;
const AUDIO_PREFS_KEY='hai-route-audio-prefs-v1';
const cueRecipes={
  fire:[.49,110,35,.33,.50,620], hull:[.27,125,47,.35,.47,910],
  sail:[.22,270,105,.11,.54,3200], board:[.32,104,65,.33,.50,790],
  guard:[.16,560,330,.30,.39,3700], press:[.23,295,121,.32,.47,1700],
  miss:[.29,218,88,.28,.27,860], retreat:[.32,183,81,.23,.48,590],
  sink:[.69,75,27,.36,.48,490], claim:[.58,330,328,.40,.16,2300],
  splash:[.28,196,82,.14,.46,1950], ammo:[.11,720,540,.26,.22,3400],
  blocked:[.13,185,126,.30,.18,920],
  'reef-thunder':[5.5,69,26,.30,1.08,365],
  'reef-thunder-near':[5.5,69,26,.30,1.08,365],
  'reef-thunder-far':[6.2,52,24,.24,1.0,220],
};
const cueCooldowns={
  fire:110, hull:80, sail:80, splash:100, board:240, guard:100,
  press:100, miss:110, retreat:240, sink:400, claim:400, ammo:90, blocked:170,
};

function combatSliderToGain(v){
  const n=Math.max(0,Math.min(1,Number.isFinite(Number(v))?Number(v):0.85));
  if(n<=0.0001)return 0;
  return Math.pow(10,(-42*(1-Math.pow(n,0.55)))/20);
}
function readCombatPrefs(){
  try{
    const raw=globalThis.localStorage?.getItem(AUDIO_PREFS_KEY);
    if(raw){
      const p=JSON.parse(raw);
      return {muted:Boolean(p.muted),master:Number.isFinite(p.master)?p.master:.82,music:Number.isFinite(p.music)?p.music:.72,sfx:Number.isFinite(p.sfx)?p.sfx:.86};
    }
  }catch{}
  return {muted:false,master:.82,music:.72,sfx:.86};
}

function combatCueSample(name) {
  if(!Object.hasOwn(cueRecipes,name))return null;
  if (name === 'reef-thunder' || name === 'reef-thunder-near' || name === 'reef-thunder-far') {
    // Kimi v4 multi-layer procedural thunder: near = broadband crack + 3 delayed rolling echoes + sub-bass;
    // far = slow-attack rolling low-frequency rumble with long tail. Deterministic seeded PRNG.
    const near = name !== 'reef-thunder-far';
    const dur = near ? 5.5 : 6.2;
    const len = Math.ceil(dur * combatCueRate);
    const wave = new Float32Array(len);
    let seed = near ? 103004 : 103009;
    let lpSub = 0, lpMid = 0, lpCrack = 0, hpCrack = 0;
    const aSub = 1 - Math.exp(-2 * Math.PI * (near ? 185 : 135) / combatCueRate);
    const aMid = 1 - Math.exp(-2 * Math.PI * (near ? 780 : 420) / combatCueRate);
    const aCrack = 1 - Math.exp(-2 * Math.PI * 3800 / combatCueRate);
    const aHp = 1 - Math.exp(-2 * Math.PI * 110 / combatCueRate);
    for (let i = 0; i < len; i++) {
      const t = i / combatCueRate;
      seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
      const n = seed / 2147483648 - 1;
      lpSub += aSub * (n - lpSub);
      lpMid += aMid * (n - lpMid);
      lpCrack += aCrack * (n - lpCrack);
      hpCrack += aHp * (lpCrack - hpCrack);
      const bandCrack = lpCrack - hpCrack;
      const tailFade = Math.min(1, (dur - t) / 1.4);
      const env = (1 - Math.exp(-t / (near ? 0.14 : 0.24))) * Math.exp(-t / (near ? 2.1 : 2.5)) * tailFade;
      const rollMod = 1 + 0.28 * Math.sin(t * 7.8) + 0.18 * Math.sin(t * 18.4);
      let s = (lpSub * (near ? 1.55 : 1.75) + lpMid * (near ? 0.42 : 0.28)) * env * rollMod;
      if (near) {
        // Sharp initial crack (3ms attack, 185ms decay, zero digital click)
        s += bandCrack * 0.92 * (1 - Math.exp(-t / 0.003)) * Math.exp(-t / 0.185);
        // 3 delayed rolling echoes matching Kimi v4 (+0.26s, +0.52s, +0.91s)
        for (const [at, amp] of [[0.26, 0.48], [0.52, 0.30], [0.91, 0.19]]) {
          if (t >= at) {
            const dt = t - at;
            s += (lpMid * 0.65 + bandCrack * 0.35) * amp * (1 - Math.exp(-dt / 0.008)) * Math.exp(-dt / 0.24);
          }
        }
      }
      wave[i] = Math.tanh(s * 1.15) * 0.94;
    }
    return wave;
  }
  const recipe=cueRecipes[name];
  const [duration,hi,lo,tone,noise,cutoff]=recipe, wave=new Float32Array(Math.ceil(duration*combatCueRate));
  let seed=379553,phase=0,filtered=0;
  const smoothing=1-Math.exp(-2*Math.PI*cutoff/combatCueRate);
  for(let i=0;i<wave.length;i++){
    const t=i/combatCueRate,p=t/duration;
    seed=(Math.imul(1664525,seed)+1013904223)>>>0;
    filtered+=smoothing*(seed/2147483648-1-filtered);
    phase+=2*Math.PI*(lo+(hi-lo)*Math.exp(-7*p))/combatCueRate;
    const chord=name==='claim'&&(t>.1)?Math.sin(2*Math.PI*494*t)*.32:0;
    wave[i]=(tone*(Math.sin(phase)+chord)*Math.exp(-4.6*p)+noise*filtered*Math.exp(-7.5*p))
      *Math.min(1,t/(name==='claim'?.033:.004),(1-p)*12);
  }
  return wave;
}

function createCombatSfx(log=null,options={}) {
  const standaloneMusic=Boolean(options.standaloneMusic);
  let ctx,master,bus,musicBus,limiter,bgmSource=null,bgmLoading=false;
  let prefs=readCombatPrefs();
  let hidden=Boolean(globalThis.document?.hidden);
  const sounds=new Map(), lastCueAt=new Map();

  function applyGains(){
    if(!ctx||!master||!bus)return;
    const now=ctx.currentTime;
    const m=prefs.muted||hidden?0:combatSliderToGain(prefs.master);
    master.gain.setTargetAtTime(m,now,.025);
    bus.gain.setTargetAtTime(combatSliderToGain(prefs.sfx)*.66,now,.025);
    if(musicBus)musicBus.gain.setTargetAtTime(combatSliderToGain(prefs.music)*.58,now,.04);
  }

  async function startStandaloneBgm(){
    if(!standaloneMusic||!ctx||!musicBus||bgmSource||bgmLoading)return;
    const embedded=typeof HAI_ROUTE_BATTLE_BGM!=='undefined'?HAI_ROUTE_BATTLE_BGM:null;
    if(!embedded&&typeof globalThis.fetch!=='function')return;
    bgmLoading=true;
    try{
      let arr=null;
      if(embedded&&!embedded.startsWith('./')){
        const b64=embedded.includes(',')?embedded.slice(embedded.indexOf(',')+1):embedded;
        const bin=atob(b64), bytes=new Uint8Array(bin.length);
        for(let i=0;i<bin.length;i++)bytes[i]=bin.charCodeAt(i);
        arr=bytes.buffer;
      }else{
        const res=await fetch(embedded||'assets/audio/bgm-combat-battle.mp3');
        if(res.ok)arr=await res.arrayBuffer();
      }
      if(!arr||!ctx||bgmSource)return;
      const decoded=await ctx.decodeAudioData(arr.slice(0));
      if(!ctx||bgmSource)return;
      const src=ctx.createBufferSource();
      src.buffer=decoded;src.loop=true;
      src.connect(musicBus);src.start();
      bgmSource=src;
    }catch{}
    finally{bgmLoading=false;}
  }

  function arm() {
    const Audio=globalThis.AudioContext||globalThis.webkitAudioContext;
    if(!Audio)return;
    try{
      if(!ctx){
        ctx=new Audio();
        master=ctx.createGain();
        limiter=ctx.createDynamicsCompressor();
        limiter.threshold.value=-3;limiter.ratio.value=12;limiter.attack.value=.003;limiter.release.value=.14;
        bus=ctx.createGain();
        musicBus=ctx.createGain();
        bus.connect(master);musicBus.connect(master);
        master.connect(limiter);limiter.connect(ctx.destination);
        applyGains();
      }
      if(ctx.state==='suspended'&&!hidden)void ctx.resume().then(()=>{applyGains();void startStandaloneBgm();}).catch(()=>{});
      else void startStandaloneBgm();
    }catch{}
  }

  function setPrefs(next){
    if(!next||typeof next!=='object')return;
    prefs={
      muted:Boolean(next.muted),
      master:Number.isFinite(next.master)?next.master:prefs.master,
      music:Number.isFinite(next.music)?next.music:prefs.music,
      sfx:Number.isFinite(next.sfx)?next.sfx:prefs.sfx,
    };
    applyGains();
  }

  function cue(name,level=1){
    const nowMs=globalThis.performance?.now?.()??Date.now();
    const minGap=cueCooldowns[name]??70;
    if(nowMs-(lastCueAt.get(name)??-Infinity)<minGap)return;
    lastCueAt.set(name,nowMs);
    if(log)log(name,level);
    if(!bus||prefs.muted||hidden)return;
    let buffer=sounds.get(name);
    if(!buffer){
      const wave=combatCueSample(name);
      if(!wave)return;
      buffer=ctx.createBuffer(1,wave.length,combatCueRate);
      buffer.getChannelData(0).set(wave);sounds.set(name,buffer);
    }
    const s=ctx.createBufferSource(),g=ctx.createGain();
    s.buffer=buffer;
    s.playbackRate.value=name==='claim'?1:(.96+Math.random()*.08);
    g.gain.value=Math.max(.1,Math.min(1.1,level));
    s.connect(g);g.connect(bus);s.start();
  }

  if(typeof globalThis.addEventListener==='function'){
    globalThis.addEventListener('message',ev=>{
      if(ev.data?.type==='hai-route-audio-prefs')setPrefs(ev.data.prefs);
    });
    globalThis.addEventListener('storage',ev=>{
      if(ev.key===AUDIO_PREFS_KEY)setPrefs(readCombatPrefs());
    });
  }
  if(typeof globalThis.document?.addEventListener==='function'){
    globalThis.document.addEventListener('visibilitychange',()=>{
      hidden=Boolean(document.hidden);
      applyGains();
      if(ctx){
        if(hidden&&ctx.state==='running')void ctx.suspend().catch(()=>{});
        else if(!hidden&&ctx.state==='suspended')void ctx.resume().catch(()=>{});
      }
    });
  }

  return {arm,cue,setPrefs,getPrefs:()=>({...prefs})};
}


// js/hai-route-traffic-data.js
// Fleet composition is shared by the 2D lookout and the actual WebGPU encounter.
const vessel=(hull,name,rig,scale,hp,cannon='standard',role='护航')=>({hull,name,rig,scale,hp,cannon,role});
const skiff=()=>vessel('sampan','舢板','batten',.50,22,'rapid');
const caravel=()=>vessel('caravel','卡拉维尔','lateen',.62,30,'rapid');
const dhow=()=>vessel('dhow','达乌','lateen',.79,44,'rapid');
const junk=()=>vessel('jong','戎克','batten',1,60,'standard','货船');
const galleon=()=>vessel('galleon','盖伦','square',1.03,70,'heavy','主舰');
const trading=(name,formation,ships)=>({kind:'merchant',name,formation,ships});
const raiding=(name,formation,ships,bounty)=>({kind:'pirate',name,formation,ships,bounty});
const trafficProfiles={
  'jade-convoy':trading('青帆商队','纵列',[junk(),skiff()]),
  'island-tenders':trading('岛链小商队','并行',[vessel('outrigger','蟹爪帆外架船','crab',.67,34,'rapid','货船'),skiff(),skiff()]),
  'shoal-scouts':raiding('浅礁快船','单船',[vessel('sampan','沙舢板','batten',.58,48,'rapid','快船')],62),
  'black-mast':raiding('黑桅掠夺队','双翼',[vessel('sand-junk','沙船','batten',.94,60,'standard','主舰'),skiff(),skiff()],116),
  'monsoon-carriers':trading('季风驮货队','纵列',[vessel('dhow','大达乌','lateen',.95,56,'standard','货船'),dhow()]),
  'spice-guard':trading('香路护商队','双翼',[junk(),dhow(),caravel()]),
  'dust-sails':raiding('尘帆海盗','并行',[vessel('dhow','快达乌','lateen',.84,58,'rapid','主舰'),dhow()],96),
  'cape-cutters':raiding('岬口劫船','纵列',[galleon(),caravel()],110),
  'deepwater-brokers':trading('远洋商行','纵列',[vessel('fluyt','福禄特','square',1,62,'standard','货船')]),
  'silver-sails':trading('银帆船队','双翼',[vessel('carrack','卡拉克','square',1.05,68,'standard','货船'),caravel(),caravel()]),
  'red-corsairs':raiding('赤礁私掠队','双翼',[galleon(),caravel(),caravel()],126),
  'west-cutters':raiding('晚潮劫船','并行',[caravel(),caravel()],88),
};
const trafficByOcean={
  pacific:[['jade-convoy','island-tenders'],['shoal-scouts','black-mast']],
  indian:[['monsoon-carriers','spice-guard'],['dust-sails','cape-cutters']],
  atlantic:[['deepwater-brokers','silver-sails'],['red-corsairs','west-cutters']],
};
const trafficProfile=id=>Object.hasOwn(trafficProfiles,id)?trafficProfiles[id]:null;
// Offsets in formation units, reused for lookout drawings and combat spawn spacing.
function trafficOffsets(formation,count){
  if(count===1)return [[0,0]];
  if(formation==='纵列')return [[0,0],[-1.55,0],[-3.1,0]].slice(0,count);
  if(formation==='并行')return [[0,0],[-.24,1.5],[-.24,-1.5]].slice(0,count);
  return [[0,0],[-1.23,-1.23],[-1.23,1.23]].slice(0,count);
}


// js/hai-route-combat-assets.js
// One ship selection for the renderer and the web loader's per-encounter downloads.
function combatFleetPlan(qs,{reefTrial,duelDefault,campaignEdition,framed,fleetInfo,lookupTraffic}){
  const duelEnabled=!reefTrial&&(qs.has('duel')?qs.get('duel')==='1':duelDefault);
  const campaign=!reefTrial&&campaignEdition&&framed?qs.get('encounter'):null;
  const convoyTake=fleetInfo&&!duelEnabled&&!reefTrial&&qs.get('formation')==='convoy';
  const duo=fleetInfo&&(duelEnabled||reefTrial)&&qs.get('formation')==='duo';
  const pick=(id,fallback)=>fleetInfo&&Object.hasOwn(fleetInfo,id)?id:fallback;
  const foeCandidate=campaign&&duelEnabled&&fleetInfo?lookupTraffic(qs.get('fleet')):null;
  const foeFleet=foeCandidate?.kind==='pirate'?foeCandidate:null;
  const playerType=pick(!campaign||duo?qs.get('player'):null,'zhenhai');
  const enemyType=pick(foeFleet?.ships[0].hull??(!campaign||duo?qs.get('enemy'):null),'galleon');
  const escortType=duo?pick(qs.get('ally'),'sampan'):null;
  const companionPlan=duo?[[escortType,16,duelEnabled?20:24]]:convoyTake?[
    ['sampan',17,14],['caravel',-24,4],['dhow',39,-24],['carrack',-45,-31],
    ['fluyt',55,-65],['atakebune',-60,-72],['galleon',17,-95],
  ]:[];
  const hasPlayerModel=reefTrial||duelEnabled||convoyTake||qs.has('player');
  return {duelEnabled,campaign,convoyTake,duo,foeCandidate,foeFleet,playerType,enemyType,escortType,companionPlan,hasPlayerModel};
}

function requiredCombatModels(plan,reefId){
  const ships=new Set([
    ...(plan.hasPlayerModel?[plan.playerType]:[]),
    ...(plan.duelEnabled?[plan.enemyType]:[]),
    ...plan.companionPlan.map(([type])=>type),
    ...(plan.foeFleet?.ships.map(({hull})=>hull)??[]),
  ]);
  const needsBase=!plan.hasPlayerModel||ships.has('zhenhai');
  return {ships:[...ships].filter(id=>id!=='zhenhai'),zhenhai:ships.has('zhenhai'),needsBase,reefId};
}


// js/duel.js
// Fictional arcade rules in scene coordinates. Ships both use this one ruleset;
// no instantaneous damage, physical weapon model, or dependency on the renderer.


const DUEL_HP = 80;
const DUEL_COOLDOWN = 3.3;
const DUEL_RANGE = 78;
const DUEL_SPAWN = [
  { x: 0, z: 0, headingDeg: 10 },
  { x: 55, z: -20, headingDeg: -68 },
];
const duelClamp = (x, a, b) => Math.max(a, Math.min(b, x));
const duelAngle = a => Math.atan2(Math.sin(a), Math.cos(a));
const broadsideLimit = .72;
const flightLength = 91, flightSeconds = 1.65;
const hitDamage = 10;

function duelCenter(s) {
  return [s.x - Math.sin(s.yaw) * (s.midZ || 0), s.z + Math.cos(s.yaw) * (s.midZ || 0)];
}

function duelAim(ship, other) {
  const [x, z] = duelCenter(ship), [tx, tz] = duelCenter(other);
  const bearing = Math.atan2(tx - x, z - tz);
  const range = Math.hypot(tx - x, tz - z);
  const relative = duelAngle(bearing - ship.yaw);
  return {
    range, relative, side: relative < 0 ? -1 : 1,
    status: range > DUEL_RANGE ? 'range' : Math.abs(Math.sin(relative)) < broadsideLimit ? 'arc' : 'ready',
  };
}
function duelEnemyAim(state,poses,shooter=poses[0]){
  let best=null;
  for(let i=1;i<state.ships.length;i++){
    if(!state.ships[i].hp)continue;
    const aim=duelAim(shooter,poses[i]), ready=aim.status==='ready';
    if(!best||ready&&best.status!=='ready'||ready===(best.status==='ready')&&aim.range<best.range)best={...aim,id:i};
  }
  return best;
}

// NPC manages the very same sail and helm inputs as the player. It closes at an
// angle, then turns to keep a side facing the player while making a loose pass.
function duelPilot(enemy, player, impaired=false) {
  const {range, relative} = duelAim(enemy, player);
  if(impaired&&range<25){
    const yawError=duelAngle(player.yaw-enemy.yaw);
    return {trim:duelClamp((.20-enemy.sail)*2.5,-1,1),helm:duelClamp(yawError*2.15,-1,1)};
  }
  const side = relative < 0 ? -1 : 1;
  const offset = range < 34 ? 1.95 : range < 52 ? 1.55 : range < 73 ? 1.11 : .37;
  const helm = duelClamp(duelAngle(relative - side * offset) * 2.3, -1, 1);
  const targetSail = range < 38 ? .16 : range < 56 ? .62 : 1;
  return {trim: duelClamp((targetSail - enemy.sail) * 3, -1, 1), helm};
}

function hullInterval(ship, x, z, nextX, nextZ) {
  const [cx, cz] = duelCenter(ship);
  const sin = Math.sin(ship.yaw), cos = Math.cos(ship.yaw);
  const beam = ship.beam * 1.12, length = ship.halfLen * .95;
  // Ellipse around the mesh waterline, with segment sweep so skipped frames do not skip hits.
  const ax = ((x - cx) * cos + (z - cz) * sin) / beam;
  const az = ((cx - x) * sin + (z - cz) * cos) / length;
  const dx = ((nextX - x) * cos + (nextZ - z) * sin) / beam;
  const dz = ((x - nextX) * sin + (nextZ - z) * cos) / length;
  const a = dx * dx + dz * dz, b = 2 * (ax * dx + az * dz), c = ax * ax + az * az - 1;
  if (a < 1e-9) return c <= 0 ? [0, 1] : null;
  const disc = b * b - 4 * a * c;
  if (disc < 0) return null;
  const root = Math.sqrt(disc), enter = Math.max(0, (-b - root) / (2 * a)), exit = Math.min(1, (-b + root) / (2 * a));
  return exit >= enter ? [enter, exit] : null;
}

// Light contact correction for two oversized arcade collision hulls. Steering,
// momentum, and wind remain owned by the original sailing model.
function duelSeparation(a, b) {
  const [ax, az] = duelCenter(a), [bx, bz] = duelCenter(b);
  const dx = bx - ax, dz = bz - az, d = Math.hypot(dx, dz);
  const ux = d > 1e-6 ? dx / d : 1, uz = d > 1e-6 ? dz / d : 0;
  const span = s => Math.hypot((ux * Math.cos(s.yaw) + uz * Math.sin(s.yaw)) * s.beam,
    (ux * Math.sin(s.yaw) - uz * Math.cos(s.yaw)) * s.halfLen);
  const penetration = span(a) + span(b) + 1.8 - d;
  return penetration > 0 ? [.5 * penetration * ux, .5 * penetration * uz] : null;
}

function createDuel({rigging=false,boardingEnabled=false,loadouts=[],practice=false,escort=false,enemyFleet=null}={}) {
  const state = {time: 0, ships: [], shots: [], effects: [], winner: null, stats: null, feedback: null, rigging};
  function reset() {
    state.time = 0;
    state.ships = [{hp:DUEL_HP,cannon:loadouts[0]},...(enemyFleet??[{hp:DUEL_HP,cannon:loadouts[1]}])]
      .map(({hp,cannon})=>({ hp,maxHp:hp,reload:0,hit:0,sink:0,sailCondition:100,cannon:cannonProfile(cannon).id }));
    if(practice)state.ships[1].sailCondition=boardingSailLimit-4;
    state.boardingEnabled=boardingEnabled&&!enemyFleet;
    state.boarding=null;state.boardingAgain=0;state.crewMorale=100;state.finish=null;state.lastSunk=null;
    state.shots = [];
    state.effects = [];
    state.winner = null;
    const tally=()=>state.ships.map(()=>0);
    state.stats = { salvos: tally(), hit: tally(), splash: tally() };
    state.feedback = null;
    if (escort) state.escort = { reload: 0, salvos: 0, hits: 0 };
  }
  reset();

  function effect(kind, x, y, z, from) {
    state.effects.push({ kind, x, y, z, from, age: 0,
      life: { muzzle: .84, hit: .78, 'rig-hit':.68, splash: 1.05, sink: 4.65 }[kind] });
  }
  function feedback(code, from, side = 0) {
    state.feedback = { code, from, side, until: state.time + 1.65 };
  }

  function fire(from, poses, toWorld, mode='hull', escortShip=null) {
    const firing = escortShip ? state.escort : state.ships[from], ship = escortShip ?? poses[from];
    if (!firing||!ship||!escortShip&&!firing.hp) return 'finished';
    if (state.winner !== null) return 'finished';
    if(state.boarding)return 'boarding';
    if (firing.reload > 0) {
      if (from === 0 && !escortShip) feedback('reload', from);
      return 'reload';
    }
    const aim = from===0?duelEnemyAim(state,poses,ship):{...duelAim(ship,poses[0]),id:0};
    if(!aim)return 'finished';
    const other=poses[aim.id];
    if (aim.status !== 'ready') {
      if (from === 0 && !escortShip) feedback(aim.status, from);
      return aim.status;
    }
    const profile=cannonProfile(firing.cannon);
    if (escortShip) {
      firing.reload = profile.reload * 1.25;
      firing.salvos++;
    } else {
      firing.reload = profile.reload;
      state.stats.salvos[from]++;
    }
    const rigShot=rigging&&mode==='sail';
    if (from === 0 && !escortShip) feedback(rigShot?'sail-fire':'fire', from, aim.side);
    const [cx, cz] = duelCenter(ship), [tx, tz] = duelCenter(other);
    const bearing = Math.atan2(tx - cx, cz - tz);
    for (const i of escortShip ? [0] : [-1, 0, 1]) {
      const localX = aim.side * (ship.beam + .30), localZ = ship.midZ + i * ship.halfLen * .43;
      const [x, y, z] = toWorld ? toWorld(from, localX, 3.8, localZ, i) : [
        ship.x + Math.cos(ship.yaw) * localX - Math.sin(ship.yaw) * localZ,
        3.8 + (ship.heave || 0),
        ship.z + Math.sin(ship.yaw) * localX + Math.cos(ship.yaw) * localZ,
      ];
      // Fan the three glows across the target's present position. Moving hulls
      // can sail out of this pattern; missed glows continue into the water.
      const offset = i * (2.5 + .115 * aim.range);
      const angle = Math.atan2(tx + Math.cos(bearing) * offset - x, z - tz - Math.sin(bearing) * offset);
      state.shots.push({from, x, y, z, startY: y, dx: Math.sin(angle), dz: -Math.cos(angle), age: 0, rigShot, damage:profile.impact, rigDamage:profile.rig, escort:Boolean(escortShip)});
      effect('muzzle', x, y, z, from);
    }
    return 'fire';
  }

  function advance(dt, poses) {
    state.time += dt;
    if (state.escort) state.escort.reload = Math.max(0, state.escort.reload - dt);
    boardingTick(state,dt);
    if (state.feedback?.until <= state.time) state.feedback = null;
    for (const s of state.ships) {
      s.reload = Math.max(0, s.reload - dt);
      s.hit = Math.max(0, s.hit - dt);
      if (!s.hp) s.sink = Math.min(1, s.sink + dt / 4.8);
    }
    for (const fx of state.effects) fx.age += dt;
    state.effects = state.effects.filter(fx => fx.age < fx.life);
    for (let i = state.shots.length - 1; i >= 0; i--) {
      const p = state.shots[i];
      const old = p.age;
      p.age = Math.min(flightSeconds, old + dt);
      const t = p.age / flightSeconds, travel = (p.age - old) * flightLength / flightSeconds;
      const x = p.x + p.dx * travel, z = p.z + p.dz * travel;
      const y = p.startY * (1 - t) + 9.5 * t * (1 - t);
      let impact=null;
      for(let j=p.from?0:1;state.winner===null&&j<(p.from?1:poses.length);j++){
        if(!state.ships[j].hp)continue;
        const target=poses[j],hit=hullInterval(target,p.x,p.z,x,z);
        if(!hit)continue;
        const base = (target.heave || 0) + .15, top = base + 6.5;
        const dy = y - p.y;
        let t0 = hit[0], t1 = hit[1];
        if (Math.abs(dy) < 1e-6) {
          if (p.y < base || p.y > top) t1 = -1;
        } else {
          const near = (base - p.y) / dy, far = (top - p.y) / dy;
          t0 = Math.max(t0, Math.min(near, far));
          t1 = Math.min(t1, Math.max(near, far));
        }
        if(t0<=t1&&(!impact||t0<impact.t))impact={j,t:t0};
      }
      if (impact) {
          const {j,t:hitAt}=impact, opponent=state.ships[j],target=poses[j];
          const hx = p.x + (x-p.x)*hitAt, hy = p.y+(y-p.y)*hitAt, hz = p.z+(z-p.z)*hitAt;
          opponent.hp = Math.max(0, opponent.hp - (p.rigShot?2:p.damage??hitDamage));
          if(p.rigShot)opponent.sailCondition=Math.max(0,opponent.sailCondition-p.rigDamage);
          opponent.hit = .32;
          if (p.escort) state.escort.hits++;
          else state.stats.hit[p.from]++;
          effect(p.rigShot?'rig-hit':'hit', hx, hy, hz, p.from);
          feedback(p.rigShot?'sail-hit':'hit', p.from);
          if (!opponent.hp) {
            state.lastSunk=j;
            if(j===0||state.ships.slice(1).every(s=>!s.hp)){
              state.winner=j===0?1:0;state.finish='sink';
            }
            const [sx, sz] = duelCenter(target);
            effect('sink', sx, target.heave || 0, sz, p.from);
          }
          state.shots.splice(i, 1);
          continue;
      }
      if (p.age >= flightSeconds) {
        if (!p.escort) state.stats.splash[p.from]++;
        effect('splash', x, .48, z, p.from);
        if (!state.feedback || !['hit','sail-hit'].includes(state.feedback.code)) feedback('splash', p.from);
        state.shots.splice(i, 1);
        continue;
      }
      p.x = x; p.y = y; p.z = z;
    }
  }
  return {state, fire, fireEscort:(poses,ship,toWorld)=>fire(0,poses,toWorld,'hull',ship), advance, reset, canBoard:poses=>boardingCheck(state,poses),
    board:poses=>boardingStart(state,poses), boardAction:action=>boardingAct(state,action)};
}


// js/duel-view.js


function createDuelView(ships, restart, visible, returnToMap, returnLabel='海图', enemyLabel=null, playerLabel=null, dragon=false, cannonLabel=null, escort=null, fleet=null) {
  const byId = id => document.getElementById('duel-' + id);
  document.documentElement.dataset.mode = 'duel';
  document.title = '福船对决 · 1v1';
  document.querySelector('#hud > div:first-child').textContent = '明代福船 · 对战小样';
  if (document.documentElement.dataset.ship === 'zhenhai') {
    document.title = '镇海福船 · 青赤对决';
    document.querySelector('#hud > div:first-child').textContent = '镇海福船 · 青赤对决';
    if(dragon)byId('help').querySelector('.duel-key-help').append(' · X 龙息');
  }
  if(enemyLabel) {
    document.title=(playerLabel||'镇海福船')+' · '+enemyLabel;
    byId('you-name').textContent='青旗 · '+(playerLabel||'镇海福船');
    byId('ai-name').textContent='赤旗 · '+enemyLabel;
    byId('title').firstChild.textContent=returnToMap?'东海遭遇战':'船录试航';
  }
  document.getElementById('duel').hidden = !visible;
  if(cannonLabel){
    const tag=document.createElement('span');tag.className='duel-loadout';
    tag.textContent=cannonLabel;byId('title').append(tag);
  }
  if(returnToMap)byId('restart').textContent='结算并返回'+returnLabel;
  const escortPin=escort ? document.createElement('div') : null;
  if(escortPin){
    escortPin.className='duel-pin duel-team';
    escortPin.hidden=true;
    escortPin.dataset.marker='◇';
    escortPin.textContent='护航 · '+escort.name;
    document.body.append(escortPin);
    byId('title').firstChild.textContent='赤旗拦截';
  }
  if(fleet){
    document.title=fleet.name+' · 船队海战';
    document.querySelector('#hud > div:first-child').textContent='《海路》· 船队海战';
    byId('title').firstChild.textContent=fleet.name+' · '+fleet.formation;
  }
  byId('restart').addEventListener('click', () => { byId('restart').blur(); (returnToMap??restart)(); });
  const info = [0, 1].map(i => {
    const side = i ? 'ai' : 'you';
    const hpEl = byId(side + '-hp');
    return {team: hpEl?.closest('.duel-team'), hp: hpEl, bar: byId(side + '-bar'), pin: byId(side + '-pin'), sail:byId(side+'-sail'), sailBar:byId(side+'-sail-bar'), lastHp: DUEL_HP, lastSail: 100};
  });
  const enemyPins=ships.slice(2).map(()=>{
    const pin=document.createElement('div');
    pin.className='duel-pin duel-team rival';
    pin.hidden=true;pin.setAttribute('aria-hidden','true');
    document.body.append(pin);
    return pin;
  });
  const pins=[info[0].pin,info[1].pin,...enemyPins], shipPoses=ships.map(s=>s.st);
  if(fleet)info[1].lastHp=fleet.ships.reduce((total,s)=>total+s.hp,0);
  let lastStatus = '', lastFeedbackRef = null;
  function pulseClass(el, cls) {
    if (!el) return;
    el.classList.remove(cls);
    void el.offsetWidth;
    el.classList.add(cls);
  }
  function spawnDelta(teamEl, text, isSail = false) {
    if (!teamEl) return;
    const tag = document.createElement('span');
    tag.className = 'duel-delta' + (isSail ? ' is-sail' : '');
    tag.textContent = text;
    tag.addEventListener('animationend', () => tag.remove(), { once: true });
    setTimeout(() => tag.remove(), 950);
    teamEl.append(tag);
  }
  const range = byId('range'), status = byId('status'), feedback = byId('feedback'), result = byId('result');
  const resultTitle = byId('result-title'), resultDetail = byId('result-detail');
  const tally=byId('result-tally'),seal=result.querySelector('.duel-report-seal'),root=document.documentElement;
  const touch=matchMedia('(pointer:coarse)');
  const inView = ships.map(()=>false), p = [0, 0, 0];
  const set = (node, value) => { if (node.textContent !== value) node.textContent = value; };
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const sideName = s => s < 0 ? '左舷' : '右舷';
  const note = f => {
    if (!f) return '';
    switch (f.code) {
      case 'fire': return sideName(f.side) + '齐射';
      case 'sail-fire': return sideName(f.side) + '制帆齐射';
      case 'sail-hit': return f.from ? '己方帆装受损，速度下降' : '敌方帆装受损，速度下降';
      case 'board-retreat': return '舷口已撤，回到炮战';
      case 'board-repelled': return '赤旗守住旗座，回到炮战';
      case 'reload': return '再等一下，正在装填';
      case 'range': return '距离太远，尚未齐射';
      case 'arc': return touch.matches?'让对手进入左右舷射界':'让对手到你的侧面，再按空格';
      case 'hit': return f.from ? '青旗中弹！' : '命中赤旗！';
      case 'splash': return f.from ? '赤旗炮弹落水' : '青旗炮弹落水';
      default: return '';
    }
  };
  function update(battle, orbit, cam, vp, canvas) {
    const target=duelEnemyAim(battle,shipPoses);
    const aim=target??duelAim(ships[0].st,ships[1].st);
    const ongoing = battle.winner === null;
    const sunk=ongoing||battle.finish==='capture'?null:battle.ships[battle.lastSunk??1-battle.winner];
    const report=Boolean(sunk&&(!root.hasAttribute('data-campaign')||sunk.sink>=.29));
    if(Boolean(root.dataset.duelReport)!==report)root.dataset.duelReport=report?'open':'';
    if (visible) {
      if(fleet)set(byId('ai-name'),fleet.name+' · '+battle.ships.slice(1).filter(s=>s.hp).length+'/'+fleet.ships.length+' 艘');
      for (let i = 0; i < info.length; i++) {
        const team=fleet&&i?battle.ships.slice(1):[battle.ships[i]];
        const hp=team.reduce((total,s)=>total+s.hp,0),maxHp=team.reduce((total,s)=>total+s.maxHp,0);
        if (hp < info[i].lastHp) {
          pulseClass(info[i].team, 'is-hit');
          spawnDelta(info[i].team, '-' + (info[i].lastHp - hp), false);
        }
        info[i].lastHp = hp;
        set(info[i].hp, String(hp)); info[i].bar.style.transform = 'scaleX(' + hp / maxHp + ')';
        if(battle.rigging){
          const sail=i&&fleet?battle.ships[target?.id??1].sailCondition:battle.ships[i].sailCondition;
          if (sail < info[i].lastSail) {
            pulseClass(info[i].team, 'is-hit');
            spawnDelta(info[i].team, '帆 -' + (info[i].lastSail - sail) + '%', true);
          }
          info[i].lastSail = sail;
          set(info[i].sail,sail+'%');
          info[i].sailBar.style.transform='scaleX(' + sail/100 + ')';
        }
      }
      set(range, Math.round(aim.range) + ' m');
      const reload = battle.ships[0].reload;
      const state = !ongoing ? 'finished' : orbit.freeCam ? 'free' : reload > 0 ? 'reload' : aim.status;
      status.dataset.status = state;
      if (state === 'ready' && lastStatus && lastStatus !== 'ready') pulseClass(status, 'is-ready-pop');
      lastStatus = state;
      set(status, {
        finished: returnToMap?'对决结束 · 返回'+returnLabel:touch.matches?'对决结束 · 可再来一局':'对决结束 · R 重开',
        free: touch.matches?'自由镜头 · 点「视角」返回驾驶':'自由镜头 · 按 F 返回驾驶',
        reload: '装填 · ' + reload.toFixed(1) + ' 秒',
        ready: sideName(aim.side) + (touch.matches?'就绪 · 可齐射':'就绪 · 按空格齐射'),
        arc: '转舵让对手进入左右舷射界', range: '超出射程 · 驾船接近',
      }[state]);
      const fbText = ongoing ? note(battle.feedback) : '';
      set(feedback, fbText);
      if (ongoing && battle.feedback && battle.feedback !== lastFeedbackRef) {
        lastFeedbackRef = battle.feedback;
        const blocked = ['reload', 'range', 'arc'].includes(battle.feedback.code);
        feedback.classList.remove('is-pop', 'is-blocked');
        void feedback.offsetWidth;
        feedback.classList.add(blocked ? 'is-blocked' : 'is-pop');
      } else if (!ongoing || !battle.feedback) {
        lastFeedbackRef = null;
      }
      result.hidden = !report;
      if (report) {
        set(resultTitle, battle.winner === 0 ? '青旗胜出' : '赤旗胜出');
        set(resultDetail,battle.winner===0&&fleet?fleet.name+' · '+fleet.ships.length+' 艘均已失去作战能力':
          (battle.winner === 0 ? (enemyLabel||'赤旗福船') : (playerLabel||'镇海号'))+(sunk.sink<1?'正在沉没':'已沉没'));
        set(seal,battle.winner===0?'捷':'退');
        set(tally,(cannonLabel?cannonLabel+'　·　':'')+'齐射 '+battle.stats.salvos[0]+' 次　·　命中 '+battle.stats.hit[0]+' 发'
          +(battle.escort?'　·　护航命中 '+battle.escort.hits+' 发':''));
      }
    }

    const w = canvas.clientWidth, h = canvas.clientHeight;
    if(escortPin){
      const s=escort.ship;
      s.toWorld(0,s.mastHeight+1.7,s.st.midZ,p);
      const x=p[0]-cam.x,y=p[1]-cam.y,z=p[2]-cam.z;
      const depth=vp[3]*x+vp[7]*y+vp[11]*z;
      const rawX=(vp[0]*x+vp[4]*y+vp[8]*z)/Math.max(.05,depth);
      const rawY=(vp[1]*x+vp[5]*y+vp[9]*z)/Math.max(.05,depth);
      escortPin.hidden=!visible||!ongoing||Boolean(battle.boarding)||depth<=0||Math.abs(rawX)>.92||Math.abs(rawY)>1;
      if(!escortPin.hidden){
        const sx=Math.round(w*(.5+.5*rawX)), sy=Math.round(clamp(h*(.5-.5*rawY),113,h-105));
        escortPin.style.transform=`translate(${sx}px, ${sy}px) translate(-50%,-100%)`;
      }
    }
    for (let i = 0; i < ships.length; i++) {
      const s=ships[i],pin=pins[i];
      const pinHeight = s.mastHeight + 1.7;
      s.toWorld(0, pinHeight, s.st.midZ, p);
      const x = p[0]-cam.x, y = p[1]-cam.y, z = p[2]-cam.z;
      const depth = vp[3]*x + vp[7]*y + vp[11]*z;
      const rawX = (vp[0]*x + vp[4]*y + vp[8]*z) / Math.max(.05, depth);
      const rawY = (vp[1]*x + vp[5]*y + vp[9]*z) / Math.max(.05, depth);
      inView[i] = depth > 0 && Math.abs(rawX) < 1 && Math.abs(rawY) < 1;
      const edge = !inView[i];
      pin.hidden = !visible || !ongoing || battle.ships[i].sink > .17 || (i === 0 && (edge || (!orbit.freeCam && orbit.view !== 0)))||
        Boolean(fleet&&i&&edge&&target?.id!==i);
      if (pin.hidden) continue;
      let sx = w * (.5 + .5 * rawX), sy = h * (.5 - .5 * rawY);
      if (edge && depth < 0) {
        sx = rawX < 0 ? 27 : w - 27;
        sy = h * .46;
      }
      const arrow = sx < w * .16 ? '◀' : sx > w * .84 ? '▶' : sy < h * .5 ? '▲' : '▼';
      const marker = edge ? arrow : '◆';
      if (pin.dataset.marker !== marker) pin.dataset.marker = marker;
      const name=i?(fleet?fleet.ships[i-1].role+' · '+fleet.ships[i-1].name:enemyLabel||'赤旗'):(playerLabel==='镇海福船'?'镇海号':playerLabel||'青旗');
      set(pin,edge&&!fleet?'赤旗':name);
      pin.dataset.edge = edge;
      const left = `clamp(4px, calc(${Math.round(sx)}px - 50%), calc(${w - 4}px - 100%))`;
      pin.style.transform = `translate(${left}, ${Math.round(clamp(sy, 113, h - 105))}px) translateY(-100%)`;
    }
  }
  return {update, inView};
}

const DUEL_FX_WGSL = FRAME_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> F: Frame;
struct FxOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) rgba: vec4f,
  @location(2) plume: f32,
};
@vertex fn vs(@builtin(vertex_index) vi: u32, @location(0) p: vec4f, @location(1) c: vec4f) -> FxOut {
  let corners = array<vec2f,6>(vec2f(-1,-1),vec2f(1,-1),vec2f(1,1),vec2f(-1,-1),vec2f(1,1),vec2f(-1,1));
  let uv = corners[vi];
  let d = p.xyz - F.camPos.xyz;
  let offset = abs(p.w) * (normalize(F.camRight.xyz)*uv.x + normalize(F.camUp.xyz)*uv.y);
  var o: FxOut;
  o.pos = F.viewProj * vec4f(d + offset, 1.0);
  o.uv = uv; o.rgba = c;
  o.plume = select(0.0,1.0,p.w<0.0);
  return o;
}
@fragment fn fs(f: FxOut) -> @location(0) vec4f {
  if(f.plume>.5) {
    let q=vec2f(f.uv.x*(.90+.34*f.uv.y),f.uv.y*.78);
    let folds=sin(q.x*9.2+q.y*4.8)*.14+cos(q.x*15.5-q.y*11.2)*.09+sin(q.x*23.0+q.y*19.0)*.05;
    let grain=sin(f.uv.x*18.0+f.uv.y*14.0)*sin(f.uv.y*21.0-f.uv.x*9.0);
    let opacity=1.0-smoothstep(.12,1.0,dot(q,q)+folds+grain*.06);
    return vec4f(f.rgba.rgb*(.92+.22*folds),f.rgba.a*opacity*opacity*(.84+.16*grain));
  }
  // Solid cast-iron cannonball core when rgba.r < 0.0 (encoded flag): crisp dark metallic sphere with fiery rim!
  if(f.rgba.r < 0.0) {
    let r2 = dot(f.uv, f.uv);
    let mask = 1.0 - smoothstep(0.68, 0.92, r2);
    let nz = sqrt(max(0.0, 1.0 - r2));
    let n = normalize(vec3f(f.uv.x, f.uv.y, nz));
    let spec = pow(max(dot(n, normalize(vec3f(-0.35, 0.55, 0.75))), 0.0), 18.0);
    let rim = pow(1.0 - nz, 2.2);
    let iron = vec3f(0.045, 0.042, 0.045) + vec3f(0.28, 0.25, 0.22) * spec + vec3f(3.4, 1.15, 0.22) * rim * 0.85;
    return vec4f(iron, mask * f.rgba.a);
  }
  let r2 = dot(f.uv, f.uv);
  let glow = 1.0 - smoothstep(.04, 1.0, r2);
  return vec4f(f.rgba.rgb, f.rgba.a * glow * glow);
}
`;

// All feedback is depth-tested in world space, including the water spray. The
// glow colors tie the volley to the pennant colors without obscuring the sails.
async function createDuelEffects(device, R) {
  const mod = await R.shader(DUEL_FX_WGSL, 'duel effects');
  const blendColor = {srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add'};
  const blendAlpha = {srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add'};
  const pipe = await device.createRenderPipelineAsync({
    label: 'duel effects', layout: 'auto',
    vertex: {module: mod, entryPoint: 'vs', buffers: [{arrayStride: 32, stepMode: 'instance', attributes: [
      {shaderLocation: 0, offset: 0, format: 'float32x4'}, {shaderLocation: 1, offset: 16, format: 'float32x4'},
    ]}]},
    fragment: {module: mod, entryPoint: 'fs', targets: [{format: R.HDR, blend: {color: blendColor, alpha: blendAlpha}}]},
    depthStencil: {format: 'depth32float', depthWriteEnabled: false, depthCompare: 'greater'},
    multisample: {count: R.MSAA},
  });
  const bind = device.createBindGroup({layout: pipe.getBindGroupLayout(0), entries: [{binding: 0, resource: {buffer: R.frameUBO}}]});
  const pixels = new Float32Array(768 * 8);
  const buffer = device.createBuffer({size: pixels.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST, label: 'duel sprites'});
  let count = 0;
  function sprite(x, y, z, size, r, g, b, opacity) {
    if (opacity <= 0 || count * 8 >= pixels.length) return;
    const i = count++ * 8;
    pixels[i] = x; pixels[i+1] = y; pixels[i+2] = z; pixels[i+3] = size;
    pixels[i+4] = r; pixels[i+5] = g; pixels[i+6] = b; pixels[i+7] = opacity;
  }
  const breathPoint = [0, 0, 0];
  function drawBreath(ship, mouth, remaining) {
    const age = .85 - remaining;
    const grow = Math.min(1, (age + .015) * 5);
    const fade = Math.min(1, remaining * 5);
    // A solid hot root splits into three rolling silk-like tongues and isolated embers.
    // All points share the actual carved mouth and its current ship transform.
    const lengths = [8.1, 7.05, 8.85];
    const colors = [[4.4,.26,.034], [5.75,1.28,.075], [3.25,.37,.045]];
    for (let strand = 0; strand < 3; strand++) {
      const length = lengths[strand] * grow;
      for (let i = 48; i >= 0; i--) {
        const t = i / 48, distance = length * t;
        const wave = t * 14 - age * 14 + strand * 2.13;
        const spread = Math.sin(Math.PI*t*.80) * t;
        const lateral = (strand-1)*spread*.81 + Math.sin(wave)*spread*.49;
        const lift = distance*.115 + t*t*(.54 + .36*strand) + Math.cos(wave) * spread * .46;
        const [x,y,z] = ship.toWorld(mouth[0]+lateral, mouth[1]+lift, mouth[2]-distance, breathPoint);
        const profile = .11*(1-t) + Math.pow(Math.sin(Math.PI*t),.82)*(.42+.21*t);
        const color = colors[strand];
        sprite(x,y,z,profile * (1.05+.16*Math.sin(wave)), ...color, fade * (.76-.29*t));
        if (strand===1 && t<.68)
          sprite(x,y,z,profile*.49,5.6,2.6,.42,fade*.70*(1-t));
      }
    }
    for (let j=0;j<22;j++) {
      const t=(j*.618+age*.90)%1, a=j*2.4, drift=t*t;
      const [x,y,z]=ship.toWorld(mouth[0]+Math.sin(a)*drift*1.15,
        mouth[1]+1.1*t+drift*(.42+1.85*(.5+.5*Math.cos(a))),mouth[2]-t*8.95*grow,breathPoint);
      sprite(x,y,z,.028+.065*(1-t),4.6,1.35,.15,fade*Math.sin(Math.PI*t));
    }
  }
  function update(state, breath, ship, mouth) {
    count = 0;
    for (const f of state.effects) {
      const a = f.age, t = a / f.life, fade = 1-t;
      if (f.kind === 'muzzle' || f.kind === 'hit') {
        const smokeCount = f.kind === 'hit' ? 7 : 6;
        for (let i = 0; i < smokeCount; i++) {
          const yaw = i * 2.38;
          sprite(f.x + Math.cos(yaw)*t*1.9, f.y + t*(2.7+i*.32), f.z + Math.sin(yaw)*t*1.9, -(1.0 + 2.5*t),
            .36, .32, .27, fade*.34);
        }
        // Crisp hot flash core
        sprite(f.x, f.y + t * .8, f.z, 2.5 + 3.1*t, 6.4, 2.1, .52, Math.max(0, 1-4.2*t));
        sprite(f.x, f.y + t * .4, f.z, 1.35 + 1.4*t, 7.5, 5.2, 2.6, Math.max(0, 1-6.5*t));
        if (f.kind === 'hit') {
          for (let i = 0; i < 16; i++) {
            const yaw = i * 2.4, reach = a * (4.6 + (i%5)*.9);
            const isSplinter = i % 3 === 0;
            sprite(f.x + Math.cos(yaw)*reach, f.y+5.2*t*(1-t)+1.5*t, f.z + Math.sin(yaw)*reach,
              isSplinter ? (.22 + fade*.14) : (.30 + fade*.18),
              isSplinter ? 1.85 : 5.2, isSplinter ? 1.05 : 1.55, isSplinter ? .45 : .32, fade);
          }
        }
      } else if(f.kind==='rig-hit'){
        sprite(f.x, f.y + .4, f.z, 1.7 + 1.4*t, 3.8, 3.0, 1.4, Math.max(0, 1-4.8*t));
        for(let i=0;i<15;i++){
          const yaw=i*2.39, spread=(1.4+i*.22)*t;
          sprite(f.x+Math.cos(yaw)*spread, f.y+.75+Math.sin(Math.PI*t)*3.2-t*t*2.4,
            f.z+Math.sin(yaw)*spread,.16+.18*fade,1.72,1.52,.92,fade*.88);
        }
      } else if(f.kind==='sink'){
        for(let i=0;i<17;i++){
          const p=i/16, spread=2.0+t*2.2;
          const lift=Math.sin(Math.PI*Math.min(1,t*1.55))*(.62+p*3.9);
          sprite(f.x+Math.sin(i*2.38)*p*spread,.31+lift,f.z+(p-.5)*5.7,-(.55+p*.88+t*.36),
            .90,1.25,1.43,fade*fade*.68);
          sprite(f.x+Math.cos(i*2.61)*spread*.65+t*5.3,1.08+p*5.9+t*7.1,f.z+(p-.5)*6.4,
            -(1.10+p*.77+t*1.20),.21,.19,.16,Math.sin(Math.PI*t)*(.36-p*.17));
        }
      } else {
        const scale=1.12;
        // Tall central water geyser column so sea misses read unmistakably from chase cam.
        for (let k = 0; k < 6; k++) {
          const frac = k / 5;
          const geyserY = .35 + Math.sin(Math.PI * Math.min(1, t * 1.15)) * (1.4 + frac * 5.2) - t * t * .9;
          sprite(f.x + Math.sin(k * 2.1) * .35 * t, Math.max(.32, geyserY), f.z + Math.cos(k * 2.1) * .35 * t,
            -(.62 + (1 - frac * .4) * (.5 + t * .75)), 1.05, 1.45, 1.65, fade * .86);
        }
        for (let i = 0; i < 14; i++) {
          const yaw = i * 2.4, reach = scale * t * (2.5 + (i%4)*1.35);
          const lift = Math.sin(Math.PI*t) * ((i%5)*.42 + 1.05) * scale;
          sprite(f.x + Math.cos(yaw)*reach, Math.max(.35, f.y + lift), f.z + Math.sin(yaw)*reach, scale*(.58 + t*.72),
            .96, 1.38, 1.62, fade*.86);
        }
        for (let i = 0; i < 16; i++) {
          const yaw = i / 16 * Math.PI * 2, r = scale * (.8 + 6.6*t);
          sprite(f.x + Math.cos(yaw)*r, .58, f.z + Math.sin(yaw)*r, scale*(.35 + t*.44), .74, 1.08, 1.18, fade*.78);
        }
      }
    }
    for (const p of state.shots) {
      // Real cast-iron cannonball with tight comet-tail of blazing orange fire & billowing black-powder smoke!
      for (let j = 10; j >= 1; j--) {
        const d = j * .58;
        if (p.age * 51 < d) continue;
        const tTrail = j / 10;
        const bx = p.x - p.dx * d, by = p.y - p.dy * d * 0.35, bz = p.z - p.dz * d;
        // Trailing dark gunpowder smoke puffs
        if (j >= 2) {
          sprite(bx, by + .15 * tTrail, bz, -(0.36 + tTrail * 0.58), 0.17, 0.16, 0.15, 0.44 * (1 - tTrail));
        }
        // Tapered flickering orange-red fire tail behind the iron ball
        if (j <= 6) {
          const fl = 1 - j / 6;
          sprite(bx, by, bz, -(0.34 + fl * 0.38), 3.9 * fl + 1.5, 1.35 * fl + 0.30, 0.20 * fl + 0.04, 0.85 * fl);
        }
      }
      // Tight fiery ignition glow directly behind the ball (comet shape, not round eyeball)
      sprite(p.x - p.dx * 0.42, p.y, p.z - p.dz * 0.42, -0.68, 4.4, 1.75, 0.32, 0.88);
      sprite(p.x - p.dx * 0.20, p.y, p.z - p.dz * 0.20, 0.52, 4.5, 2.45, 0.65, 0.80);
      // Solid dark cast-iron cannonball sphere leading the flame trail
      sprite(p.x, p.y, p.z, 0.42, -1.0, 0.0, 0.0, 1.0);
    }
    if (breath > 0 && mouth) drawBreath(ship, mouth, breath);
    if (count) device.queue.writeBuffer(buffer, 0, pixels, 0, count * 8);
  }
  function updateSharkWake(x,y,z,heading,t,signal,guardian=0,ink=0,impact=null) {
    count=0;
    const surfacing=Math.max(0,Math.min(1,(y+5.2)*.23));
    if(surfacing&&guardian===2){
      // The octopus displaces water all around the mantle, not along a shark spine.
      for(let i=0;i<36;i++){
        const p=(i*.618034+t*.84)%1, a=i*2.39996+t*.44;
        const r=5+p*10.5, foam=Math.sin(Math.PI*p)*surfacing;
        sprite(x+Math.cos(a)*r,.13+p*.22,z+Math.sin(a)*r,-(1.1+p*1.07),
          .78,.99,1.19,foam*.21);
      }
    }else if(surfacing){
      const tailX=Math.sin(heading),tailZ=Math.cos(heading);
      // 1) Low turbulent waterline foam sheets hugging both flanks (shows dorsal fin & back cleanly!)
      for(let i=0;i<32;i++){
        const phase=(i*.618034+t*1.2)%1, half=i%2?1:-1;
        const along=-8.0+phase*23.5;
        const spread=(2.1+phase*4.0+Math.sin(i*7.3+t*2.1)*.65)*half;
        const lift=.15+Math.sin(Math.PI*phase)*(0.45+(i%4)*.14);
        const sz=-(0.85+phase*1.15+(i%3)*.22);
        const alpha=surfacing*Math.sin(Math.PI*phase)*.28;
        sprite(x+tailX*along+tailZ*spread,lift,z+tailZ*along-tailX*spread,
          sz,0.88,1.08,1.24,alpha);
      }
      // 2) Crisp bow & flank breaking-wave spray plumes arcing outward from waterline
      for(let i=0;i<18;i++){
        const phase=(i*.381966+t*1.65)%1, half=i%2?1:-1;
        const along=-7.5+phase*10.5;
        const spread=(1.8+phase*3.1)*half;
        const arc=Math.sin(Math.PI*phase)*(0.85+(i%3)*.28);
        const sz=-(0.65+phase*0.85);
        const alpha=surfacing*(1-phase)*(0.26+0.20*Math.sin(Math.PI*phase));
        sprite(x+tailX*along+tailZ*spread,.28+arc,z+tailZ*along-tailX*spread,
          sz,0.94,1.14,1.30,alpha);
      }
      // 3) Tail-whip churning whitewater burst at rear fin
      const tailSway=Math.sin(t*6.0-2.1)*2.4;
      for(let i=0;i<14;i++){
        const phase=(i*.71+t*1.85)%1;
        const ang=i*2.39996+t*1.2;
        const rad=0.9+phase*2.9;
        const tx=x+tailX*11.8+tailZ*(tailSway+Math.cos(ang)*rad);
        const tz=z+tailZ*11.8-tailX*(tailSway+Math.cos(ang)*rad);
        const ty=.25+Math.sin(Math.PI*phase)*(1.05+(i%3)*.30);
        sprite(tx,ty,tz,-(0.68+phase*0.85),0.96,1.16,1.32,surfacing*(1-phase)*.34);
      }
    }
    if(ink>.015){
      // Squid ink comes from behind the eye and rolls over the nearby surface.
      const jetX=Math.sin(heading),jetZ=-Math.cos(heading);
      for(let i=0;i<34;i++){
        const p=(i*.618034+t*.48)%1, phase=i*2.39996+t*1.8;
        const along=1.4+p*11.3, wide=(1.2+p*3.2)*Math.sin(phase);
        sprite(x+jetX*along+jetZ*wide,.65+1.48*Math.sin(Math.PI*p),
          z+jetZ*along-jetX*wide,-(1.9+p*3.3),.045,.028,.069,
          ink*Math.sin(Math.PI*p)*.38);
      }
    }
    if(impact){
      const [ix,iz,age]=impact, p=Math.min(1,age/.80), fade=(1-p)**1.4;
      for(let i=0;i<35;i++){
        const a=i*2.39996, r=p*(4+(i%7)*.88);
        const lifted=guardian===2?2.7:guardian===3?1.55:1.8;
        const lift=Math.sin(Math.PI*p)*lifted*(.56+(i%4)*.14);
        sprite(ix+Math.cos(a)*r,.13+lift,iz+Math.sin(a)*r,-(.40+p*.76),
          .89,1.14,1.30,fade*.67);
      }
    }
    if(signal){
      const [shipX,shipZ,age]=signal, radius=4+age*34, opacity=1-age/.85;
      for(let j=0;j<48;j++){
        const a=j*Math.PI/24;
        sprite(shipX+radius*Math.cos(a),.78,shipZ+radius*Math.sin(a),.55+age*.42,
          1.36,1.81,1.83,opacity*.65);
      }
    }
    if(count)device.queue.writeBuffer(buffer,0,pixels,0,count*8);
  }
  function draw(pass) {
    if (!count) return;
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bind);
    pass.setVertexBuffer(0, buffer);
    pass.draw(6, count);
  }
  return {update, updateSharkWake, draw, count: () => count};
}


// js/hai-route-treasure-reef.js
// Three independent, stationary encounters. Coordinates are longitude and negative latitude.

const treasureReef = {name:'沉宝湾', position:[123.9,-22.82]};
const reefGuardians = [
  {id:'eel', name:'千鳞海鳗', site:'青灯裂礁', ocean:'pacific', departurePort:'ryu', point:[124.38,-28.56], radius:.20, treasure:'蛟鳞玉匣', value:160,
    clue:'裂礁水面有一道细长的青光。', tactic:'海鳗扑咬时收帆转舵，等它贴水转身再齐射。'},
  {id:'octopus', name:'八腕章鱼', site:'沉钟外礁', ocean:'atlantic', departurePort:'recife', point:[-30.81,9.24], radius:.21, treasure:'沉船金印', value:220,
    clue:'旧沉船旁，不时有腕足拍破水面。', tactic:'腕足伸向船舷时保持前进，等腕足张开再炮击露水的头部。'},
  {id:'squid', name:'深潮巨乌贼', site:'墨潮深沟', ocean:'indian', departurePort:'calicut', point:[71.22,-8.88], radius:.20, treasure:'黑潮明珠', value:185,
    clue:'古里西南的浪间漂着一片不散的墨色。', tactic:'墨雾遮住射界时不要浪费装填，等乌贼喷射后显形。'},
];
const reefGuardian=id=>reefGuardians.find(guardian=>guardian.id===id);
const reefTreasureClaimed=(game,id)=>Number.isFinite(game.reefTreasures?.[id]);

// Local course plotting never teleports the ship or points it through land across an ocean.
function reefApproachBearing(sea,guardian){
  if(!sea)return null;
  const dx=wrapLongitude(guardian.point[0]-sea.x),dy=guardian.point[1]-sea.y;
  const distance=Math.hypot(dx,dy);
  if(distance<=guardian.radius||distance>7)return null;
  const steps=Math.ceil(distance/.016);
  for(let i=1;i<=steps;i++){
    if(!isOpenSea(sea.x+dx*i/steps,sea.y+dy*i/steps))return null;
  }
  return Math.atan2(dy,dx);
}

function reefCrossing(from,to,game){
  let first;
  for(const guardian of reefGuardians){
    if(reefTreasureClaimed(game,guardian.id))continue;
    const entry=seaZoneCrossing(from,to,guardian);
    if(entry&&(!first||entry.fraction<first.fraction))first={...entry,guardian};
  }
  return first;
}
const reefEntry=(from,to,game)=>reefCrossing(from,to,game)?.guardian;


// js/hai-route-reef-encounter.js




const REEF_MESH_WGSL = FRAME_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> scene: Frame;
struct ReefPose { position: vec4f, direction: vec4f, light: vec4f, action: vec4f }
@group(0) @binding(1) var<uniform> model: ReefPose;
@group(0) @binding(2) var surface: texture_2d<f32>;
@group(0) @binding(3) var textureFilter: sampler;
struct ReefVertex {
  @builtin(position) position: vec4f, @location(0) uv: vec2f,
  @location(1) normal: vec3f, @location(2) eye: vec3f,
  @location(3) worldY: f32,
};
@vertex fn vs(@location(0) pos:vec3f,@location(1) normal:vec3f,@location(2) uv:vec2f) -> ReefVertex {
  let turn = model.direction.xy;
  let pitch = model.direction.zw;
  let kind = model.light.z;
  let thrust = model.light.w;
  let tail = smoothstep(-.10,.50,pos.z);
  let sway = sin(model.position.w - pos.z * 5.1) * tail * tail * .155;
  let clock = model.position.w;
  let windup = model.action.x;
  let follow = model.action.y;
  let dive = model.action.z;
  let motion = model.action.w;
  var shape = vec3f(pos.x + sway,pos.y,pos.z);
  var unitNormal = normal;
  var scale = 25.0;
  if(kind>.5 && kind<1.5) {
    // The head leads; a travelling S wave propagates down the continuous spine.
    let s = smoothstep(-.36,.50,pos.z);
    let wave = clock - pos.z * (8.9 + windup*1.3);
    let stroke = (.095 + windup*.040 + follow*.075 - thrust*.052)*motion;
    let bend = sin(wave)*s*s*stroke;
    let slope = cos(wave)*s*s*stroke*(-8.9-windup*1.3);
    let jaw = smoothstep(.33,.48,-pos.z)*(1.0-smoothstep(-.028,.001,pos.y))*
      (windup*.063 + thrust*.035)*motion;
    shape = vec3f(pos.x+bend,pos.y+cos(wave*.82)*s*s*.034*motion-jaw,pos.z*(1.0+thrust*.10));
    unitNormal = normalize(vec3f(normal.x,normal.y,normal.z-slope*normal.x));
    scale = 38.0;
  } else if(kind>=1.5 && kind<2.5) {
    // Eight independently timed arms, sampled from the Kimi model's radial bind pose.
    let radial = length(pos.xz);
    let a = floor((atan2(pos.z,pos.x+1e-6)+.3926991)*1.27323954)*.7853982;
    let axis = vec2f(cos(a),sin(a));
    let across = vec2f(-axis.y,axis.x);
    let u = dot(pos.xz,axis);
    let attached = (1.0-smoothstep(.035,.125,pos.y))*smoothstep(.109,.185,radial);
    let extension = clamp((u-.11)/.39,0.0,1.0);
    let bend = extension*extension;
    let nearShip = smoothstep(.38,.96,-axis.y);
    let individual = sin(clock*1.22 + a*3.0 - extension*4.4);
    let c = (.104+individual*.084)*motion + nearShip*(windup*.17-thrust*.175+follow*.112)
      + (1.0-nearShip)*(windup*.026+thrust*.055) - dive*.065;
    let brace = (1.0-nearShip)*(.028+.055*windup+.025*thrust);
    let stretch = nearShip*(thrust*.065-windup*.058-follow*.10) - brace - dive*.075;
    let turnArm = (.052*individual + nearShip*(windup*.04 - thrust*.025))*bend*motion;
    let xz = pos.xz + (axis*stretch*bend + across*turnArm)*attached;
    let mantle = (1.0-attached)*(.035*sin(clock*.56)+.05*windup-.04*thrust)*motion;
    // Shoulders stay up while the tips hit the water so the arc remains legible.
    let bridge = (1.0-smoothstep(.30,.86,extension))*thrust*.056;
    shape = vec3f(xz.x,pos.y*(1.0+mantle)+(c*bend+bridge)*attached,xz.y);
    // Approximate the normal pullback for the bent arm, not painted-on lighting.
    let lean = attached*extension*5.13*c;
    let n = normal.xz-axis*normal.y*lean;
    unitNormal = normalize(vec3f(n.x,normal.y,n.y));
    scale = 44.0;
  } else if(kind>=2.5) {
    // Pull the trailing arms into a cone at each jet, then flare to brake.
    let arm = smoothstep(.065,.49,-pos.z);
    let squeeze = (.17*windup+.62*thrust-.32*follow)*arm;
    let ripple = sin(clock-pos.z*15.0)*arm*motion;
    let lateral = smoothstep(.076,.19,abs(pos.x))*smoothstep(.10,.32,pos.z);
    let fin = sin(clock*1.13-pos.z*9.0)*lateral*(.061+.022*follow)*motion;
    let mantle = smoothstep(.03,.42,pos.z);
    let width = 1.0 - squeeze - mantle*(.10*thrust-.12*windup);
    shape = vec3f(pos.x*width+ripple*.028,pos.y*width+ripple*.023+fin,
      pos.z*(1.0+.14*thrust-.055*windup)-.059*arm*thrust);
    let nx = normal.x - normal.y*fin*5.5*sign(pos.x);
    unitNormal = normalize(vec3f(nx,normal.y,normal.z));
    scale = 34.0;
  }
  let p = vec3f(shape.x,shape.y*pitch.x-shape.z*pitch.y,shape.y*pitch.y+shape.z*pitch.x);
  let n = vec3f(unitNormal.x,unitNormal.y*pitch.x-unitNormal.z*pitch.y,unitNormal.y*pitch.y+unitNormal.z*pitch.x);
  let world = vec3f(p.x*turn.x-p.z*turn.y,p.y,p.x*turn.y+p.z*turn.x)*scale + model.position.xyz;
  let rel = world-scene.camPos.xyz;
  var o:ReefVertex;
  o.position=scene.viewProj*vec4f(rel,1);
  o.normal=vec3f(n.x*turn.x-n.z*turn.y,n.y,n.x*turn.y+n.z*turn.x);
  o.eye=-rel;
  o.uv=uv;
  o.worldY=world.y;
  return o;
}
@fragment fn fs(in:ReefVertex) -> @location(0) vec4f {
  let N=normalize(in.normal);
  let V=normalize(in.eye);
  let L=scene.sunDir.xyz;
  let diffuse=max(dot(N,L),0.0);
  let wet=pow(max(dot(N,normalize(L+V)),0.0),38.0);
  let sky=mix(vec3f(.10,.16,.28),vec3f(.34,.52,.78),clamp(.5+.5*N.y,0,1));
  let albedo=textureSample(surface,textureFilter,in.uv).rgb;
  let rim=pow(1.0-max(dot(N,V),0.0),3.0);
  let glint=vec3f(.14,.30,.54)*rim*.30;
  let flash=model.light.x * vec3f(.85,1.13,1.65);
  let hit=model.light.y * vec3f(.35,.11,.045);
  let lit=albedo*(sky+diffuse*vec3f(.42,.56,.82)+flash) + wet*.26 + glint + hit;
  // Physical waterline & underwater depth absorption into Kimi deep storm navy
  let submerge=1.0 - smoothstep(-1.4, 1.35, in.worldY);
  let deepWaterCol=vec3f(0.005, 0.030, 0.082) + model.light.x * vec3f(0.012, 0.025, 0.052);
  let col=mix(lit, deepWaterCol, submerge * 0.82);
  return vec4f(col, 1.0);
}
`;

const treasureFights = {
  eel:{kind:1,hp:22,halfLen:14.5,beam:4.1,beat:9.2,open:3.7,close:8.1,attack:3.28,damage:33,
    approach:'浪下青影 · 留意船首',warning:'海鳗蓄力 · 收帆或转舵',impact:'海鳗贴浪掠过',
    opening:'海鳗弓身抬头，准备从船首掠过。',exposed:'海鳗转身露出长躯。',retreat:'海鳗潜回浪下。',
    guard:st=>st.sail<.42||Math.abs(st.rudder??0)>.35},
  octopus:{kind:2,hp:33,halfLen:7.8,beam:6.7,beat:10.8,open:4.6,close:9.5,attack:4.25,damage:33,
    approach:'腕足探出水面',warning:'扬起腕足 · 扬帆避开',impact:'腕足拍向船舷',
    opening:'近舷腕足举起，继续前进，别让它缠住。',exposed:'腕足回收，瞄准露出的头部。',retreat:'章鱼收腕下潜。',
    guard:st=>st.speed>4.7},
  squid:{kind:3,hp:25,halfLen:13,beam:4.2,beat:8.9,open:4.18,close:7.95,attack:3.78,damage:29,
    approach:'深处有乌贼摆鳍',warning:'腕足收拢 · 转舵或加速',impact:'乌贼喷墨急退',
    opening:'墨雾正逼近，先避开，别急着开炮。',exposed:'乌贼蹬退，墨散后齐射。',retreat:'乌贼淡入深水。',
    guard:st=>Math.abs(st.rudder??0)>.31||st.speed>6.1},
};
const reefEase=x=>x*x*(3-2*x);
const reefClamp=x=>Math.min(1,Math.max(0,x));
const reefRamp=(lo,hi,t)=>reefEase(reefClamp((t-lo)/(hi-lo)));
function treasureReefMotion(id,elapsed){
  const spec=treasureFights[id],cycle=Math.floor(elapsed/spec.beat),t=elapsed-cycle*spec.beat;
  const a=spec.attack, near=t-a;
  const rise=reefRamp(.05,a-.70,t);
  const windup=reefRamp(-1.34,-.52,near)*(1-reefRamp(-.44,.055,near));
  const thrust=reefRamp(-.44,-.015,near)*(1-reefRamp(.035,.57,near));
  const follow=reefRamp(.045,.24,near)*(1-reefRamp(.5,1.28,near));
  const exit=reefRamp(spec.close,spec.beat-.04,t);
  const broadside=reefRamp(-.01,id==='octopus'?.66:.59,near);
  const phase=t>=spec.open&&t<spec.close;
  const stage=phase?'exposed':t>=spec.close?'retreat':near>=-.20?'strike':near>=-1.32?'windup':'approach';
  const progress=reefRamp(spec.open,spec.close,t);
  const ink=id==='squid'?reefRamp(-1.24,-.67,near)*(1-reefRamp(.06,.40,near)):0;
  const pose={cycle,t,ink,phase,stage,windup,thrust,follow,exit};
  if(id==='eel')return {...pose,
    side:-45+19*rise+2.8*windup+6.9*thrust-19*exit,
    forward:-1+6*rise+14*reefRamp(-.46,.14,near)-9*broadside+10*progress-19*exit,
    y:-7.3+8.2*rise+1.95*windup+2.8*thrust-8.2*exit,
    pitch:-.074-.22*windup+.29*thrust+.11*follow,
    heading:1.79+windup*.33-thrust*.59-broadside*.23+.43*exit};
  if(id==='octopus')return {...pose,
    side:-39+12*rise+2.1*thrust-12*exit,
    forward:-2+4*rise+3.55*thrust-2.35*follow+3.6*progress-7.6*exit,
    y:-8.4+10.55*rise+.92*windup-.29*thrust+1.15*follow-10.55*exit,
    pitch:-.042+.082*windup-.073*thrust-.055*follow,
    heading:1.52+windup*.08-thrust*.13+follow*.15-.06*progress};
  return {...pose,
    side:-48+20*rise+5*windup+6.1*thrust-5.5*broadside-14.5*exit,
    forward:-5+5*rise+7.1*thrust-6.4*broadside+17.4*progress-11*exit,
    y:-8.25+9.2*rise+.95*windup+3.4*thrust+2.15*follow-9.2*exit,
    pitch:-.075-.15*windup+.33*thrust+.17*follow,
    heading:-.65+.52*windup+.36*thrust+1.1*broadside-.53*exit};
}

async function createReefEncounter(device, resources, data, {hold, report, trauma, campaign, film, loadout, mounts, guardian}) {
  const decode=payload=>payload instanceof ArrayBuffer?new Uint8Array(payload):Uint8Array.from(atob(payload),c=>c.charCodeAt(0));
  const spec=guardian?treasureFights[guardian.id]:null;
  const title=guardian?guardian.name:'白礁外海';
  const bytes=decode(data.mesh), head=new DataView(bytes.buffer);
  const vertices=head.getUint32(4,true), indices=head.getUint32(8,true), split=12+vertices*32;
  if(head.getUint32(0,true)!==0x314d5352 || split+indices*4!==bytes.length)throw Error('Invalid reef guardian mesh');
  const usage=GPUBufferUsage;
  function upload(start,size,format) {
    const buffer=device.createBuffer({size,usage:format|usage.COPY_DST});
    device.queue.writeBuffer(buffer,0,bytes,start,size);
    return buffer;
  }
  const vertex=upload(12,vertices*32,usage.VERTEX), index=upload(split,indices*4,usage.INDEX);
  const pose=device.createBuffer({size:64,usage:usage.UNIFORM|usage.COPY_DST});
  const image=typeof data.color==='string'&&data.color.startsWith('./')?await (await fetch(data.color)).blob():new Blob([decode(data.color)],{type:'image/webp'});
  const bitmap=await createImageBitmap(image);
  const texture=device.createTexture({size:[bitmap.width,bitmap.height],format:'rgba8unorm-srgb',
    usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_DST});
  device.queue.copyExternalImageToTexture({source:bitmap},{texture},[bitmap.width,bitmap.height]);
  bitmap.close();
  const sampler=device.createSampler({minFilter:'linear',magFilter:'linear'});
  const shader=await resources.shader(REEF_MESH_WGSL,title);
  const pipeline=await device.createRenderPipelineAsync({layout:'auto',label:title,
    vertex:{module:shader,entryPoint:'vs',buffers:[{arrayStride:32,attributes:[
      {shaderLocation:0,offset:0,format:'float32x3'},
      {shaderLocation:1,offset:12,format:'float32x3'},
      {shaderLocation:2,offset:24,format:'float32x2'},
    ]}]},
    fragment:{module:shader,entryPoint:'fs',targets:[{format:resources.HDR}]},
    depthStencil:{format:'depth32float',depthCompare:'greater',depthWriteEnabled:true},
    multisample:{count:resources.MSAA},
  });
  const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
    {binding:0,resource:{buffer:resources.frameUBO}},{binding:1,resource:{buffer:pose}},
    {binding:2,resource:texture.createView()},{binding:3,resource:sampler},
  ]});
  const wake=await createDuelEffects(device, resources);
  const barrage=await createDuelEffects(device, resources);
  const sound=createCombatSfx(globalThis.location.search.includes('debug') ?
    (cue,level)=>console.debug('hai-reef-cue',cue,level) : null);
  const fight=createDuel({loadouts:[loadout]});
  const state=fight.state;
  const target=state.ships[1];
  target.hp=spec?.hp??18;
  state.ships[0].reload=0;
  const enemy={x:0,z:0,yaw:0,heave:0,halfLen:spec?.halfLen??11.4,beam:spec?.beam??3.95,midZ:0};
  const poses=[null,enemy], muzzle=[0,0,0];
  const storm=document.createElement('div');
  storm.className=film?'reef-storm reef-storm-film':'reef-storm';
  storm.setAttribute('aria-hidden','true');
  // Kimi-style atmospheric sheet lightning (sky/ocean shader illumination + soft upper-sky cloud glow overlay, no fake SVG zig-zag).
  storm.innerHTML=`<canvas></canvas><div class="reef-sheet-flash" style="position:fixed;inset:0;pointer-events:none;opacity:0;background:radial-gradient(ellipse 85% 55% at 58% 12%, rgba(226,240,255,0.88) 0%, rgba(190,218,248,0.44) 46%, rgba(168,200,235,0.22) 100%);mix-blend-mode:screen;"></div>`;
  document.body.append(storm);
  const rain=storm.querySelector('canvas'), rainCtx=rain.getContext('2d');
  const sheetFlash=storm.querySelector('.reef-sheet-flash');
  const inkVeil=document.createElement('div');
  if(spec?.kind===3){inkVeil.className='reef-ink-veil';storm.append(inkVeil);}
  const rainDrops=Array.from({length:film?203:100},(_,i)=>({
    x:((i*.61803398875)%1),y:((i*.754877666)%1),speed:.72+((i*.193)%1)*.89,
    stretch:.010+((i*.417)%1)*(film?.062:.036),depth: i%3,
  }));
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  // Paired lightning events with physical speed-of-sound thunder delay (nearby: 0.42s, far: 1.15s).
  const strikes=film
    ? [{at:3.68,nearby:true,delay:0.42},{at:7.04,nearby:false,delay:1.15}]
    : [{at:.65,nearby:false,delay:1.10},{at:3.25,nearby:true,delay:0.42},{at:7.10,nearby:true,delay:0.48},{at:9.90,nearby:false,delay:1.20}];
  let flash=0, cueIndex=0;
  function weather(t){
    const current=strikes.findLast(s=>s.at<=t);
    if(!current || reduced.matches){
      flash=0;
    }else{
      const dt=t-current.at;
      const peak=current.nearby?1.0:0.65;
      // Primary sheet flash decaying at Kimi rate (~3.2/s) + subtle secondary cloud flicker at +0.13s.
      const primary=Math.max(0,1-dt*3.2)**1.6;
      const flicker=dt>=0.11?Math.max(0,1-(dt-0.11)*5.4)**1.8*0.52:0;
      flash=Math.min(1.0,Math.max(primary,flicker)*peak);
    }
    sheetFlash.style.opacity=String(flash*0.30);
    sheetFlash.style.background=current&&!current.nearby
      ? 'radial-gradient(ellipse 90% 50% at 34% 14%, rgba(212,230,252,0.78) 0%, rgba(168,200,238,0.34) 50%, rgba(145,180,224,0.14) 100%)'
      : 'radial-gradient(ellipse 85% 55% at 62% 10%, rgba(232,244,255,0.92) 0%, rgba(194,222,250,0.46) 46%, rgba(168,200,235,0.22) 100%)';
    if(cueIndex<strikes.length && t>=strikes[cueIndex].at+strikes[cueIndex].delay){
      const s=strikes[cueIndex];
      sound.cue(s.nearby?'reef-thunder-near':'reef-thunder-far',s.nearby?0.96:0.78);
      cueIndex++;
    }
    const w=innerWidth,h=innerHeight;
    if(rain.width!==w || rain.height!==h){rain.width=w;rain.height=h;}
    rainCtx.clearRect(0,0,w,h);
    rainCtx.lineCap='round';
    for(let depth=0;depth<3;depth++){
      rainCtx.strokeStyle='rgba(185,219,255,'+((film?.14:.17)+depth*.075+flash*.33)+')';
      rainCtx.lineWidth=(film?.60:.85)+depth*.47;
      rainCtx.beginPath();
      const gust=film?.21+.085*Math.sin(t*.9):.16;
      for(const drop of rainDrops){
        if(drop.depth!==depth)continue;
        const movement=reduced.matches?0:t;
        const x=(drop.x+movement*drop.speed*gust)%1*w;
        const y=(drop.y+movement*drop.speed)%1*h;
        const length=drop.stretch*h;
        rainCtx.moveTo(x,y);rainCtx.lineTo(x+length*(film?.65+.11*depth:.35),y+length);
      }
      rainCtx.stroke();
    }
  }

  const hud=document.createElement('section');
  hud.id='reef-encounter';
  hud.dataset.screen=film?'film':campaign?'voyage':'standalone';
  hud.hidden=film;
  hud.setAttribute('aria-label',title);
  if(guardian)hud.dataset.guardian=guardian.id;
  hud.innerHTML=`<div class="reef-panel"><strong>${title}</strong><output aria-live="polite">风浪骤起</output><p>左舷下方有东西在靠近。</p>${spec?`<div class="reef-battle-hp"><label>船况 <meter min="0" max="100" value="100" data-reef-hull></meter></label><label>海怪 <meter min="0" max="${spec.hp}" value="${spec.hp}" data-reef-hp></meter></label></div>`:''}</div>
    <div class="reef-controls">${spec?'<button type="button" data-reef-left data-reef-move="KeyA">左舵</button>':''}<button type="button" data-reef-helm data-reef-move="KeyD">右舵</button>${spec?'<button type="button" data-reef-lower data-reef-move="KeyS">收帆</button><button type="button" data-reef-raise data-reef-move="KeyW">扬帆</button>':''}<button type="button" data-reef-fire disabled>齐射 <kbd>空格</kbd></button>
    <button type="button" data-reef-retry hidden>再战</button>${campaign||film?'':'<a href="hai-route.html">返航</a>'}</div>`;
  document.body.append(hud);
  const status=hud.querySelector('output'), tip=hud.querySelector('p');
  const retry=hud.querySelector('[data-reef-retry]');
  const fire=hud.querySelector('[data-reef-fire]');
  const moveButtons=[...hud.querySelectorAll('[data-reef-move]')];
  const activeMoves=new Map();
  const touch=matchMedia('(pointer:coarse)');
  const hullMeter=hud.querySelector('[data-reef-hull]'),monsterMeter=hud.querySelector('[data-reef-hp]');
  for(const event of ['pointerdown','keydown'])addEventListener(event,input=>{
    if(input.isTrusted)sound.arm();
  },{capture:true});
  function releaseMove(source){
    const control=activeMoves.get(source);
    if(!control)return;
    activeMoves.delete(source);
    hold(source,null);
    if(![...activeMoves.values()].includes(control))control.classList.remove('is-held');
  }
  function clearMoves(){
    for(const source of activeMoves.keys())releaseMove(source);
  }
  for(const control of moveButtons){
    const key=control.dataset.reefMove;
    const start=source=>{
      activeMoves.set(source,control);
      hold(source,key);
      control.classList.add('is-held');
    };
    control.addEventListener('pointerdown', event=>{
      event.preventDefault();
      if(control.disabled||event.button!==0)return;
      try{control.setPointerCapture(event.pointerId);}catch{}
      start('reef-pointer-'+event.pointerId);
    });
    for(const event of ['pointerup','pointercancel','lostpointercapture'])
      control.addEventListener(event,ev=>releaseMove('reef-pointer-'+ev.pointerId));
    control.addEventListener('keydown', event=>{
      if(event.key!==' '&&event.key!=='Enter')return;
      event.preventDefault();
      if(!event.repeat)start('reef-key-'+key);
    });
    for(const event of ['keyup','blur'])control.addEventListener(event,()=>releaseMove('reef-key-'+key));
  }
  window.addEventListener('blur',clearMoves);
  document.addEventListener('visibilitychange',()=>{if(document.hidden)clearMoves();});
  retry.addEventListener('click',()=>location.reload());
  const uniform=new Float32Array(16);
  let elapsed=0,startYaw,result='',settleTime=0,lastFeedback=null,drawn=true;
  let activePhase=null,fleetHull=100,attackCycle=-1,hitUntil=0;
  let impactX=0,impactZ=0,impactAt=-10;
  const open=5.85, close=9.75;
  const clamp01=x=>Math.min(1,Math.max(0,x));
  const ease=x=>x*x*(3-2*x);
  function show(next, command) {
    if(status.textContent!==next)status.textContent=next;
    if(tip.textContent!==command)tip.textContent=command;
  }
  function shoot(){
    const vulnerable=spec?activePhase?.phase:elapsed>=open&&elapsed<close;
    if(result||!poses[0]||!vulnerable)return;
    const fired=fight.fire(0,poses,(_id,x,y,z,index)=>{
      const nozzle=mounts?.[(x>0?3:0)+1-index];
      return shipTransform.toWorld(...(nozzle||[x,y,z]),muzzle);
    });
    if(fired==='fire'){
      sound.cue('fire',1);
      trauma(.38);
    }else if(fired==='reload'||fired==='range'||fired==='arc')sound.cue('blocked',.66);
  }
  let shipTransform;
  fire.addEventListener('click',shoot);
  window.addEventListener('keydown',event=>{
    if(event.code!=='Space'||event.repeat||event.target?.closest?.('button,a'))return;
    event.preventDefault();
    shoot();
  });
  function settle(outcome){
    if(result)return;
    result=outcome;
    settleTime=elapsed;
    hud.dataset.result=result;
    fire.hidden=true;
    for(const button of moveButtons)button.hidden=true;
    clearMoves();
    if(outcome==='win'){
      show('击退海怪',guardian?'守宝海怪沉入水中。':'船队继续驶向琉球。');
    }else{
      show('海怪冲破船阵',guardian?'未能保住射界，船队撤回险区。':'侧舷错过了开炮时机。');
      sound.cue('hull',1);
      trauma(.58);
    }
    if(!campaign&&!film)retry.hidden=false;
  }
  let sent=false;
  function updateTreasure(dt,ship){
    const st=ship.st;
    const phase=activePhase=treasureReefMotion(guardian.id,elapsed);
    const leave=result?reefRamp(0,1.7,elapsed-settleTime):0;
    const side=phase.side-leave*18,forward=phase.forward-leave*11;
    const fx=Math.sin(startYaw),fz=-Math.cos(startYaw);
    const rx=Math.cos(startYaw),rz=Math.sin(startYaw);
    const x=st.x+rx*side+fx*forward,z=st.z+rz*side+fz*forward;
    const swell=reduced.matches?0:.20*Math.sin(elapsed*2.25);
    const y=(result==='win'?Math.max(phase.y,1.25):phase.y)-9.5*leave+st.heave*.28+swell;
    const yaw=startYaw+phase.heading,pitch=phase.pitch-leave*.24;
    if(!result&&phase.t>=spec.attack&&attackCycle!==phase.cycle){
      attackCycle=phase.cycle;
      impactAt=elapsed;
      // A world-space spray, not attached to the camera or to the player.
      const nearShip=[0,.72,.52,.24][spec.kind], alongside=[0,7.0,4.5,5.0][spec.kind];
      impactX=x+(st.x-x)*nearShip+fx*alongside;
      impactZ=z+(st.z-z)*nearShip+fz*alongside;
      if(!spec.guard(st)){
        fleetHull=Math.max(0,fleetHull-spec.damage);
        hitUntil=elapsed+.95;
        sound.cue('hull',.92);trauma(reduced.matches?.12:.48);
      }else{
        sound.cue('splash',.72);trauma(reduced.matches?0:.13);
      }
    }
    Object.assign(enemy,{x,z,yaw,heave:phase.phase?Math.min(2.1,y+.1):y-2.3});
    fight.advance(dt,poses);
    if(state.feedback!==lastFeedback && state.feedback?.code==='hit'){
      sound.cue('splash',.86);sound.cue('hull',.72);trauma(.30);
    }
    lastFeedback=state.feedback;
    if(state.winner===0)settle('win');
    else if(fleetHull<=0||phase.cycle>=5)settle('loss');
    if(hullMeter.value!==fleetHull)hullMeter.value=fleetHull;
    if(monsterMeter.value!==target.hp)monsterMeter.value=target.hp;
    if(spec.kind===3)inkVeil.style.opacity=String(phase.ink*(1-leave)*.52);
    if(hud.dataset.phase!==phase.stage)hud.dataset.phase=phase.stage;
    if(!result){
      const aim=duelAim(st,enemy),reload=state.ships[0].reload;
      fire.disabled=!phase.phase||aim.status!=='ready'||reload>0;
      if(elapsed<hitUntil)show('旗舰中招 · 船况 '+fleetHull+'%',spec.opening);
      else if(phase.phase&&reload>0)show('火炮装填中',spec.exposed);
      else if(phase.phase)show(fire.disabled?'调整船位':(aim.side<0?'左舷':'右舷')+'射界 · 开炮',spec.exposed);
      else if(phase.stage==='strike')show(spec.impact,spec.opening);
      else if(phase.stage==='windup')show(spec.warning,spec.opening);
      else if(phase.stage==='retreat')show('海怪下潜 · 稳住船位',spec.retreat);
      else show(spec.approach,spec.opening);
    }else if(campaign){
      if(elapsed-settleTime>.72)hud.classList.add('reef-cleared');
      if(!sent&&elapsed-settleTime>=2.1){sent=true;report(result);}
    }
    if(result==='win'&&leave>.995)drawn=false;
    const motionGain=reduced.matches?.48:1, actionGain=(1-leave)*motionGain;
    uniform.set([x,y,z,elapsed*(spec.kind===3?8.8:6),Math.cos(yaw),Math.sin(yaw),Math.cos(pitch),Math.sin(pitch),
      flash,clamp01(target.hit*2.6),spec.kind,phase.thrust*actionGain,
      phase.windup*actionGain,phase.follow*actionGain,Math.max(phase.exit,leave)*motionGain,motionGain]);
    device.queue.writeBuffer(pose,0,uniform);
    const age=elapsed-impactAt;
    wake.updateSharkWake(x,drawn?y:-100,z,yaw,elapsed,null,spec.kind,
      drawn?phase.ink*(1-leave):0,drawn&&age<.80?[impactX,impactZ,age]:null);
    barrage.update(state,0,ship,null);
  }
  function update(dt,ship) {
    elapsed+=dt;
    const st=ship.st;
    startYaw??=st.yaw;
    poses[0]=st;
    shipTransform=ship;
    weather(elapsed);
    if(spec){updateTreasure(dt,ship);return;}
    const rise=ease(clamp01((elapsed-1.85)/2.75));
    const cross=ease(clamp01((elapsed-3.55)/6.55));
    const leave=result==='win'?ease(clamp01((elapsed-settleTime)/1.9)):0;
    const strike=result==='loss'?ease(clamp01((elapsed-settleTime)/.9)):0;
    const side=-50+32*cross-34*leave+17*strike;
    const distance=-12 + rise*13 + cross*5 - leave*10 + strike*3;
    // Keep the shark submerged IN the deep-blue storm sea: lurks hidden beneath the waves,
    // then cruises through the waterline with belly/pectorals underwater and dorsal fin/upper back cutting the swell.
    const waveRide=film ? st.heave*.36+.38*Math.sin(elapsed*1.5-.7) : 0;
    const diveWave=-0.55*Math.sin(elapsed*1.15);
    const y=-7.2 + 6.55*rise - 8.8*leave - .7*strike + .24*Math.sin(elapsed*2.6) + diveWave + waveRide;
    const forwardX=Math.sin(startYaw),forwardZ=-Math.cos(startYaw);
    const rightX=Math.cos(startYaw),rightZ=Math.sin(startYaw);
    const x=st.x+rightX*side+forwardX*distance,z=st.z+rightZ*side+forwardZ*distance;
    const sharkYaw=startYaw+1.50-.20*(1-rise)-leave*3.25;
    const pitch=.10*Math.sin(elapsed*1.8)-leave*.27;
    Object.assign(enemy,{x,z,yaw:sharkYaw,heave:y+1.2});
    fight.advance(dt,poses);
    if(state.feedback!==lastFeedback && state.feedback?.code==='hit'){
      sound.cue('splash',.86);
      sound.cue('hull',.72);
      trauma(.33);
    }
    lastFeedback=state.feedback;
    if(state.winner===0)settle('win');
    else if(elapsed>=close)settle('loss');

    if(!result && !film) {
      if(elapsed>=open){
        const aim=duelAim(st,enemy);
        const reload=state.ships[0].reload;
        const ready=aim.status==='ready' && reload===0;
        fire.disabled=!ready;
        if(ready)show((aim.side<0?'左舷':'右舷')+'射界 · 开炮',touch.matches?'海怪浮出水面，点「齐射」。':'海怪浮出水面，按空格齐射。');
        else if(reload>0)show('火炮装填中','稳住船身，避开下一道浪。');
        else show('调整船位','转舵让海怪出现在侧舷。');
      }else if(elapsed>2.8)show('海怪跃出浪头','保持航向，让侧舷对着海怪。');
    }else if(result&&(campaign||film)){
      if(elapsed-settleTime>.72)hud.classList.add('reef-cleared');
      if(!sent&&elapsed-settleTime>=2.1){sent=true;report(result);}
    }
    if(result==='win' && leave>.995)drawn=false;
    uniform.set([x,y,z,elapsed*6,Math.cos(sharkYaw),Math.sin(sharkYaw),Math.cos(pitch),Math.sin(pitch),
      flash,clamp01(target.hit*2.6),0,0,0,0,0,1]);
    device.queue.writeBuffer(pose,0,uniform);
    wake.updateSharkWake(x,drawn?y:-100,z,sharkYaw,elapsed,null);
    barrage.update(state,0,ship,null);
  }
  return {
    update,
    get flash(){return flash;},
    get elapsed(){return elapsed;},
    debug:()=>({elapsed,result,enemy:{...enemy},enemyHp:target.hp,stats:state.stats,
      ...(guardian?{guardian:guardian.id,meshVertices:vertices,fleetHull,phase:activePhase}:{})}),
    drawSpray(pass){barrage.draw(pass);wake.draw(pass);},
    draw(pass) {
      if(!drawn)return;
      pass.setPipeline(pipeline);
      pass.setBindGroup(0,group);
      pass.setVertexBuffer(0,vertex);
      pass.setIndexBuffer(index,'uint32');
      pass.drawIndexed(indices);
    },
  };
}


// js/hai-route-dialogue.js
// Unified Ming-dynasty Encounter HUD & Character Portrait Dialogue controller.
// Single unified dialogue dimensions across all 9 scenes.
function createDialogueController(portraits = {}) {
  let hudEl = null;
  let stageEl = null;
  let queue = [];
  let index = 0;
  let active = false;
  let onComplete = null;
  let autoTimer = null;
  let audioEl = null;
  let keyBound = false;

  const CORNER_SVG = (pos) =>
    `<svg class="hai-corner is-${pos}" viewBox="0 0 18 18" fill="none" aria-hidden="true">`
    + `<path d="M1 17V1H17M1 11H6V6H11V1M5 17V13H9" stroke="currentColor" stroke-width="1.4" stroke-linecap="square"/>`
    + `</svg>`;

  const CORNERS_HTML = CORNER_SVG('tl') + CORNER_SVG('tr') + CORNER_SVG('bl') + CORNER_SVG('br');

  const COMPASS_SVG =
    `<svg class="hai-compass-icon" viewBox="0 0 24 24" fill="none" aria-hidden="true">`
    + `<circle cx="12" cy="12" r="9.5" stroke="currentColor" stroke-width="1.4" opacity="0.8"/>`
    + `<path d="M12 3L14.2 9.8L21 12L14.2 14.2L12 21L9.8 14.2L3 12L9.8 9.8Z" fill="currentColor" opacity="0.9"/>`
    + `<circle cx="12" cy="12" r="2" fill="#0b1822"/>`
    + `</svg>`;

  const SWORDS_SVG =
    `<svg class="hai-hud-swords" viewBox="0 0 24 24" fill="none" aria-hidden="true">`
    + `<path d="M4 4L18 18M15 19L19 15M18 18L20.5 20.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>`
    + `<path d="M20 4L6 18M9 19L5 15M6 18L3.5 20.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>`
    + `<path d="M4 4L7.5 4.8L4.8 7.5Z" fill="currentColor"/>`
    + `<path d="M20 4L16.5 4.8L19.2 7.5Z" fill="currentColor"/>`
    + `</svg>`;

  const DIAMOND_SVG =
    `<svg class="hai-hud-bar-sep" viewBox="0 0 16 16" fill="none" aria-hidden="true">`
    + `<path d="M8 2L14 8L8 14L2 8Z" stroke="currentColor" stroke-width="1.4"/>`
    + `<circle cx="8" cy="8" r="2" fill="currentColor"/>`
    + `</svg>`;

  function ensureDom() {
    if (!hudEl) {
      hudEl = document.createElement('div');
      hudEl.className = 'hai-encounter-hud';
      hudEl.hidden = true;
      hudEl.innerHTML = `
        ${CORNERS_HTML}
        <span class="hai-encounter-badge"><span class="warn-tri" aria-hidden="true">⚠</span><span class="hai-enc-tag">右舷遇敌</span></span>
        <div class="hai-encounter-center">
          <div class="hai-encounter-title"></div>
          <div class="hai-encounter-bars" hidden></div>
        </div>
        <span class="hai-encounter-meta" hidden></span>
      `;
      document.body.append(hudEl);
    }
    if (!stageEl) {
      stageEl = document.createElement('div');
      stageEl.className = 'hai-dialogue-stage';
      stageEl.hidden = true;
      stageEl.innerHTML = `
        <div class="hai-dialogue-shell">
          <div class="hai-dialogue-portrait">
            <div class="hai-dialogue-portrait-inner"><img alt=""></div>
          </div>
          <div class="hai-dialogue-box">
            ${CORNERS_HTML}
            <div class="hai-dialogue-nameplate-wrap">
              <div class="hai-dialogue-nameplate">
                <span class="hai-dialogue-speaker"></span>
                <span class="hai-dialogue-role" hidden></span>
              </div>
            </div>
            <span class="hai-dialogue-step"></span>
            <div class="hai-dialogue-body">
              <p class="hai-dialogue-text"></p>
              <div class="hai-dialogue-foot">
                <span class="hai-dialogue-next-wrap">
                  <button type="button" class="hai-dialogue-next">下一步 ▸</button>
                </span>
              </div>
            </div>
          </div>
        </div>
      `;
      document.body.append(stageEl);
      stageEl.querySelector('.hai-dialogue-next').addEventListener('click', (ev) => {
        ev.stopPropagation();
        next();
      });
    }
    if (!keyBound) {
      keyBound = true;
      window.addEventListener('keydown', (ev) => {
        if (!active) return;
        if (ev.code === 'Enter' || ev.code === 'Space') {
          const tag = document.activeElement?.tagName;
          if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
          ev.preventDefault();
          ev.stopPropagation();
          next();
        }
      }, true);
    }
  }

  function showHud(cfg = {}) {
    ensureDom();
    const {
      variant = '',
      badge = '',
      title = '',
      titleHtml = '',
      meta = '',
      compass = false,
      storm = false,
      enemy = false,
      duelHeader = false,
      leftName = '',
      rightName = '',
      leftHp = null,
      rightHp = null,
      singleHp = null,
    } = cfg;

    hudEl.className = 'hai-encounter-hud'
      + (variant ? ' is-' + variant : '')
      + (storm ? ' is-storm' : '')
      + (enemy ? ' is-enemy' : '')
      + (duelHeader ? ' is-duel-header' : '');

    const badgeEl = hudEl.querySelector('.hai-encounter-badge');
    badgeEl.classList.toggle('is-storm', Boolean(storm));
    if (badge) {
      hudEl.querySelector('.hai-enc-tag').textContent = badge;
      badgeEl.hidden = false;
    } else {
      badgeEl.hidden = true;
    }

    const titleEl = hudEl.querySelector('.hai-encounter-title');
    if (titleHtml) titleEl.innerHTML = titleHtml;
    else titleEl.textContent = title;

    const barsEl = hudEl.querySelector('.hai-encounter-bars');
    if (leftHp !== null && rightHp !== null) {
      const lPct = Math.max(0, Math.min(100, Number(leftHp)));
      const rPct = Math.max(0, Math.min(100, Number(rightHp)));
      if (duelHeader) {
        barsEl.innerHTML = `
          <div class="hai-hud-bar-stack">
            ${leftName ? `<span class="hai-hud-bar-label">${leftName}</span>` : ''}
            <span class="hai-hud-bar"><i style="width:${lPct}%"></i></span>
          </div>
          ${SWORDS_SVG}
          <div class="hai-hud-bar-stack is-right">
            ${rightName ? `<span class="hai-hud-bar-label is-enemy">${rightName}</span>` : ''}
            <span class="hai-hud-bar is-enemy"><i style="width:${rPct}%"></i></span>
          </div>
        `;
      } else {
        barsEl.innerHTML = `
          <span class="hai-hud-bar"><i style="width:${lPct}%"></i></span>
          ${DIAMOND_SVG}
          <span class="hai-hud-bar is-enemy"><i style="width:${rPct}%"></i></span>
        `;
      }
      barsEl.hidden = false;
    } else if (singleHp !== null) {
      const pct = Math.max(0, Math.min(100, Number(singleHp)));
      barsEl.innerHTML = `<span class="hai-hud-bar${storm ? ' is-storm' : ''}"><i style="width:${pct}%"></i></span>`;
      barsEl.hidden = false;
    } else {
      barsEl.innerHTML = '';
      barsEl.hidden = true;
    }

    const metaEl = hudEl.querySelector('.hai-encounter-meta');
    if (meta) {
      metaEl.innerHTML = (compass ? COMPASS_SVG : '') + `<span>${meta}</span>`;
      metaEl.hidden = false;
    } else {
      metaEl.innerHTML = '';
      metaEl.hidden = true;
    }

    hudEl.hidden = false;
  }

  function hideHud() {
    if (hudEl) hudEl.hidden = true;
  }

  function stopAudio() {
    if (audioEl) {
      try { audioEl.pause(); } catch {}
      audioEl = null;
    }
  }

  function renderCurrent() {
    ensureDom();
    clearTimeout(autoTimer);
    stopAudio();
    const item = queue[index];
    if (!item) {
      close();
      return;
    }

    if (item.hud) showHud(item.hud);
    else if (item.hideHud) hideHud();

    const side = item.side || 'left';
    const isEnemy = Boolean(item.enemy);
    const isStorm = Boolean(item.storm);
    const isPort = Boolean(item.port);

    stageEl.className = 'hai-dialogue-stage' + (isPort ? ' is-port' : '');

    const shell = stageEl.querySelector('.hai-dialogue-shell');
    const portraitWrap = stageEl.querySelector('.hai-dialogue-portrait');
    const img = portraitWrap.querySelector('img');

    shell.className = 'hai-dialogue-shell'
      + (side === 'right' ? ' is-right' : '')
      + (isEnemy ? ' is-enemy' : '')
      + (isStorm ? ' is-storm' : '');
    portraitWrap.className = 'hai-dialogue-portrait'
      + (isEnemy ? ' is-enemy' : '')
      + (isStorm ? ' is-storm' : '');

    const src = item.portraitSrc || portraits[item.portrait] || '';
    if (src) {
      img.src = src;
      img.alt = item.speaker || '';
      portraitWrap.hidden = false;
    } else {
      portraitWrap.hidden = true;
    }

    stageEl.querySelector('.hai-dialogue-speaker').textContent = item.speaker || '';
    const roleEl = stageEl.querySelector('.hai-dialogue-role');
    roleEl.textContent = item.role || '';
    roleEl.hidden = !item.role;

    const stepEl = stageEl.querySelector('.hai-dialogue-step');
    stepEl.textContent = item.showStep && queue.length > 1 ? `${index + 1} / ${queue.length}` : '';

    stageEl.querySelector('.hai-dialogue-text').textContent = item.text || '';
    const btnWrap = stageEl.querySelector('.hai-dialogue-next-wrap');
    const btn = stageEl.querySelector('.hai-dialogue-next');
    btnWrap.classList.toggle('is-ember', Boolean(item.ember));
    btn.classList.remove('is-pressed');
    btn.textContent = item.nextLabel || '下一步 ▸';

    stageEl.hidden = false;
    active = true;
    document.documentElement.classList.add('hai-dialogue-active');

    if (item.audioSrc) {
      try {
        audioEl = new Audio(item.audioSrc);
        audioEl.play().catch(() => {});
      } catch {}
    }
    if (item.autoAdvanceMs > 0) {
      autoTimer = setTimeout(() => {
        btn.classList.add('is-pressed');
        setTimeout(() => next(), 160);
      }, item.autoAdvanceMs);
    }
  }

  function start(lines, options = {}) {
    queue = Array.isArray(lines) ? lines : [lines];
    index = 0;
    onComplete = options.onComplete || null;
    if (options.hud) showHud(options.hud);
    renderCurrent();
  }

  function next() {
    if (!active) return false;
    clearTimeout(autoTimer);
    stopAudio();
    index += 1;
    if (index >= queue.length) {
      close();
      return false;
    }
    renderCurrent();
    return true;
  }

  function close() {
    clearTimeout(autoTimer);
    stopAudio();
    active = false;
    document.documentElement.classList.remove('hai-dialogue-active');
    if (stageEl) stageEl.hidden = true;
    if (hudEl) hudEl.hidden = true;
    const cb = onComplete;
    onComplete = null;
    if (cb) cb();
  }

  return {
    start,
    next,
    close,
    showHud,
    hideHud,
    get active() { return active; },
    get index() { return index; },
    get queueLength() { return queue.length; },
  };
}


// js/hai-route-voices.js
// Original silent dialogue. Advice uses the existing port specialties and routes.
const dockVoice=(id,speaker,role,arrival,trade)=>Object.freeze({
  portrait:'dock-'+id,speaker,role,lines:Object.freeze([arrival,trade]),
});
const seaVoice=(id,speaker,role,line,challenge)=>Object.freeze({
  portrait:id==='fixed-patrol'?'pirate':'raider-'+id,speaker,role,line,challenge,
});

const harborVoices=Object.freeze({
  quan:dockVoice('quan','许守成','瓷行理货','先别掀箱盖。青白瓷刚出窑，还带着一点暖。','往福州去？他们那边缺瓷。装箱时每层隔好草纸。'),
  fu:dockVoice('fu','林正言','闽江茶商','你正赶上卸货。沿跳板慢走，茶箱怕潮。','琉球那边茶货常紧俏。船还有空位，不妨带几箱。'),
  guang:dockVoice('guang','梁海珠','香料行掌柜','闻见那股椒香了？今天又拆了一批新包。','你船上若有生丝，就先去交易所问价。香料倒不难买。'),
  ryu:dockVoice('ryu','真鹤','珊瑚岸引水人','浪都折在珊瑚石外边了。船再往里摆一点。','岸上茶和瓷器都缺。若下趟去北边，黑糖可以问问福州。'),
  nagasaki:dockVoice('nagasaki','中村弥七','长崎验货人','请把货单压在石桌上，坡口的风会刮走纸。','细瓷和生丝都好问价。若想带回货，铜锭往釜山有销路。'),
  busan:dockVoice('busan','金有礼','海峡货栈管事','小渡船在等转潮。把你们的缆留松一点。','参盒别和湿货堆一块。隔海去长崎就有人收。'),
  manila:dockVoice('manila','玛丽亚·德拉克鲁斯','港湾货栈主','货先交给湾里的小艇，大船不急着抢泊位。','这儿丝瓷进出多。返琉球时，捎一点吕宋蜂蜡正合适。'),
  hoian:dockVoice('hoian','阮秋莲','河口丝行掌柜','沿木梯上来。你要找的生丝，刚从上游送到。','装丝别压太重。若是从马六甲来，本地也有人收锡。'),
  london:dockVoice('london','艾格尼丝·韦伯','河口呢绒商','听见岸上的起重架没有？晨潮一到就开始卸货。','呢绒可以带去里斯本。上船前记得多裹一层防水布。'),
  seville:dockVoice('seville','马特奥·鲁伊斯','内河货单官','货单先给我，别把随潮下河的船堵在后面。','安达卢西亚橄榄油有新货。去里斯本时可以试试它的行情。'),
  lisbon:dockVoice('lisbon','伊内斯·科斯塔','塔霍河口盐商','这批海盐刚晾干。你船若卸茶，先叫伙计来报。','回塞维利亚可带点塔霍海盐。路上把盐袋放在干处。'),
  cidade:dockVoice('cidade','莱奥诺尔·塔瓦雷斯','岛港染料商','先去补淡水吧。穿岛谷的风干得能把嘴唇吹裂。','紫衣染料量不大，却容易装船。里斯本有人专收它。'),
  havana:dockVoice('havana','托马斯·德莱昂','湾内皮货商','从瞭望塔那里转进来，你的舵走得不错。','仓里缺细瓷和生丝。若船还空着，鞣牛皮可带去佛得角。'),
  recife:dockVoice('recife','若昂·里贝罗','礁口引水人','白浪是挡在礁外的。顺着水上标记走就是。','苏木已装好。顺路回佛得角时，可以把这批木料带上。'),
  malacca:dockVoice('malacca','莎丽雅','海峡锡货商','不同帆装的船挤在一处，先听岸上给的泊位。','这里有成批锡锭。往会安去的船常进一票货。'),
  calicut:dockVoice('calicut','拉维·奈尔','马拉巴尔香料商','刚收完晒场的货，背风处是豆蔻，日头下是胡椒。','豆蔻去马六甲能问到好价。若带茶进港，也不妨先询价。'),
  hormuz:dockVoice('hormuz','莎琳','海岛珍珠经纪','淡水得等短驳船。来我棚里，先避一避热风。','岛上的珍珠可带往古里。这里要是见到好瓷，很快就有人来问。'),
  mozambique:dockVoice('mozambique','哈桑·纳赛尔','跨洋补给管事','绕角前别省那块帆布，珊瑚墙边就能找人修。','带回货可以选乌木。走古里这条线，比空舱回航更划算。'),
  surat:dockVoice('surat','米拉·梅塔','河口棉布商','刚按批次分完布。你若要近看，别踩到织好的那卷。','苏拉特棉布往古里销得快，去霍尔木兹也有人打听。'),
  aden:dockVoice('aden','优素福·萨利赫','海湾咖啡商','把袋子抬到阴处。早上清点的那批咖啡还留着。','若准备往古里去，就带点也门咖啡。舱里给它留个干角落。'),
});

const pirateVoices=Object.freeze({
  'shoal-scouts':seaVoice('shoal-scouts','沈小舟','浅礁快船舵手','你们带得够沉呀。敢跟着我的沙舢板进浅水吗？','莫把你的炮口对着浪花。我这条小船可不等人。'),
  'black-mast':seaVoice('black-mast','严三桅','黑桅掠夺队旗主','看见两边的舢板了？别只盯着我这根黑桅。','旗一落，两边的小船就上来。你还有时间收帆。'),
  'dust-sails':seaVoice('dust-sails','阿卜杜拉·塔里克','尘帆海盗领航员','我那两面斜帆一动，就不等你转舵了。','现在才看风向？来，我让你见识达乌怎么抢上风。'),
  'cape-cutters':seaVoice('cape-cutters','巴卡里·朱马','岬口劫船首领','前船挡你的去路，后船收你的退路。两边都看清。','我走过这道岬口几十回。等你追上船尾，再来谈价。'),
  'red-corsairs':seaVoice('red-corsairs','伊萨贝尔·罗哈斯','赤礁私掠队船长','红礁后面不是退路。我的两翼已经出列，你来选。','你朝左摆，我的右船就会过来。还要试吗？'),
  'west-cutters':seaVoice('west-cutters','莱昂·杜阿尔特','晚潮劫船船主','两艘船并航，你得挑一舷。别等我的炮替你挑。','浪头就要盖过船灯。下一个看见你的人，多半是我。'),
  'fixed-patrol':seaVoice('fixed-patrol','裴赤旗','赤旗盖伦首领','这片水归赤旗看守。你若再靠过来，我们就列炮。'),
});

function harborVoice(id){
  return Object.hasOwn(harborVoices,id)?harborVoices[id]:null;
}
function pirateVoice(id){
  return Object.hasOwn(pirateVoices,id)?pirateVoices[id]:null;
}
const encounterPortraitIds=Object.freeze([...new Set(
  [...Object.values(harborVoices),...Object.values(pirateVoices)]
    .map(voice=>voice.portrait).filter(id=>id!=='pirate')
)]);


// js/main.js
// WebGPU ocean — custom renderer.
// FFT ocean (5 cascades) + CDLOD surface mesh + physically based sky + HDR post.
// All per-frame data lives in preallocated typed arrays / descriptors (no per-frame garbage
// apart from the unavoidable swap-chain view and command buffer objects).


















const qs = new URLSearchParams(location.search);
const reefTrial = typeof REEF_MONSTER !== 'undefined';
const trialGuardian=reefTrial&&typeof TREASURE_REEF_MODELS!=='undefined'?reefGuardian(qs.get('guardian')):null;
const reefFilm=reefTrial && !trialGuardian && qs.get('film')==='1';
const campaignEdition = document.documentElement.dataset.campaign==='true';
const reefEncounterToken = reefTrial && parent!==window ? qs.get('encounter') : null;
const tellReefParent = (type,extra={})=>{
  if(reefEncounterToken)parent.postMessage({type,encounter:reefEncounterToken,...extra},'*');
};
const availableHulls = campaignEdition && typeof BATTLE_FLEET !== 'undefined' ? BATTLE_FLEET : null;
const {duelEnabled,campaign,duo,foeCandidate,foeFleet,playerType,enemyType,escortType,companionPlan,hasPlayerModel} =
  combatFleetPlan(qs,{reefTrial,duelDefault:document.documentElement.dataset.mode==='duel',campaignEdition,
    framed:parent!==window,fleetInfo:availableHulls,lookupTraffic:trafficProfile});
const zhenhai = duelEnabled && document.documentElement.dataset.ship === 'zhenhai' && playerType==='zhenhai';
const boardingPractice = duelEnabled && campaignEdition && !campaign && qs.get('rules')==='boarding'&&zhenhai;
const boardingEnabled = Boolean(campaign&&!foeFleet||boardingPractice);
const riggingTrial = duelEnabled && campaignEdition && (Boolean(campaign)||boardingPractice||qs.get('rules')==='rigging');
const trialLoadout=cannonProfile(campaign||boardingPractice?qs.get('loadout'):null);
const boardSpawns=[{x:0,z:0,headingDeg:10,sail:.23,speed:1.35},
  {x:13.4,z:2.7,headingDeg:19,sail:.19,speed:1.20}];
const campaignPost=(type,extra={})=>{ if(campaign)parent.postMessage({type,encounter:campaign,...extra},'*'); };
const DBG = Number(qs.get('dbg')) || 0;
const D2R = Math.PI / 180;
const GU = globalThis.GPUBufferUsage;
const TU = globalThis.GPUTextureUsage;

// ----------------------------------------------------------------------------------------
// Tunable parameters (UI panel edits these)
// ----------------------------------------------------------------------------------------
const P = {
  windSpeed: 7.0,      // m/s at 10 m
  windDir: 235,        // deg, direction waves travel (90 = towards +Z); 235 = fair wind towards the sun
  fetchKm: 90,
  swellHs: 1.8,        // m significant height
  swellDir: 215,
  swellLength: 120,    // m peak wavelength
  swellSpread: 48,     // cos^2s exponent
  choppy: 1.25,
  turbidity: 1.6,     // water body brightness (coastal sediment / plankton)
  foam: 1.0,
  sunElev: 2.6,        // deg
  sunAzim: 4,          // deg (0 = straight ahead of the start view)
  exposure: 1.35,
  haze: 3.0,
  clouds: 0.40,
  veil: 0.36,
  bloom: 0.10,
};
const CASC_L = [1103.0, 211.3, 39.7, 7.43, 1.393, 0.2617];

function fail(msg) {
  const el = document.getElementById('err');
  el.style.display = 'block';
  el.textContent = msg;
  log('FATAL ' + msg);
  throw new Error(msg);
}
function log(msg) {
  console.log(msg);
}

// ----------------------------------------------------------------------------------------
// Small math helpers writing into preallocated arrays
// ----------------------------------------------------------------------------------------
function mat4Mul(out, a, b) {
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4], b1 = b[c * 4 + 1], b2 = b[c * 4 + 2], b3 = b[c * 4 + 3];
    out[c * 4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
}

async function main() {
  if(campaignEdition){
    Object.assign(P,{sunElev:36,sunAzim:-98,exposure:1.08,clouds:.24,haze:1.55,turbidity:.72,swellHs:1.35,swellLength:98});
  }
  if(duo && duelEnabled && qs.get('sky')==='squall'){
    Object.assign(P,{sunElev:17,sunAzim:-41,exposure:1.08,clouds:.42,veil:.46,haze:2.3,turbidity:.9,swellHs:1.7});
  }
  if(reefTrial)Object.assign(P,{sunElev:2.7,sunAzim:-124,exposure:.78,clouds:.94,veil:.71,haze:3.8,windDir:260,windSpeed:13.5,swellHs:3.6,swellLength:66,swellDir:224,choppy:1.47,foam:.72,turbidity:.42});
  if(trialGuardian)Object.assign(P,{sunElev:14.2,sunAzim:-116,exposure:1.03,veil:.44,haze:2.4,windSpeed:11.4,swellHs:2.25,choppy:1.24});
  if(reefFilm)Object.assign(P,{sunElev:1.35,sunAzim:-132,exposure:.96,clouds:.98,veil:.86,haze:3.2,windSpeed:15.5,fetchKm:48,swellHs:5.2,swellLength:57,swellDir:144,swellSpread:34,choppy:1.26,foam:.38,turbidity:.34});
  if (!navigator.gpu) fail('当前浏览器不支持 WebGPU，请用支持 WebGPU 的 Chrome 打开。');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) fail('No WebGPU adapter found.');
  const hasTS = adapter.features.has('timestamp-query');
  const device = await adapter.requestDevice({
    requiredFeatures: hasTS ? ['timestamp-query'] : [],
  });
  device.lost.then((i) => {log('device lost: ' + i.message);campaignPost('battle-error');tellReefParent('battle-error');});
  device.onuncapturederror = (e) => log('GPU error: ' + e.error.message);

  const canvas = document.getElementById('c');
  const ctx = canvas.getContext('webgpu');
  const swapFormat = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format: swapFormat, alphaMode: 'opaque', usage: TU.RENDER_ATTACHMENT | TU.COPY_SRC });

  async function shader(code, label) {
    const m = device.createShaderModule({ code, label });
    const info = await m.getCompilationInfo();
    let bad = false;
    for (const msg of info.messages) {
      if (msg.type === 'error') bad = true;
      if (msg.type !== 'info') {
        const line = code.split('\n')[msg.lineNum - 1];
        log(`[${label}] ${msg.type} ${msg.lineNum}:${msg.linePos} ${msg.message}\n    ${line}`);
      }
    }
    if (bad) fail('Shader compile error in ' + label + ' (see console)');
    return m;
  }
  async function computePipe(code, label) {
    const module = await shader(code, label);
    return device.createComputePipelineAsync({ label, layout: 'auto', compute: { module, entryPoint: 'main' } });
  }

  // --------------------------------------------------------------------------------------
  // Simulation resources
  // --------------------------------------------------------------------------------------
  const C = CASCADES;
  const SIM_MIP_COUNT = Math.log2(N) + 1;
  const specBytes = N * N * C * 16;
  const mkBuf = (size, usage, label) => device.createBuffer({ size, usage, label });
  const simUBO = mkBuf(224, GU.UNIFORM | GU.COPY_DST, 'sim ubo');
  const h0Buf = mkBuf(specBytes, GU.STORAGE, 'h0');
  const specA = mkBuf(specBytes, GU.STORAGE, 'specA');
  const specB = mkBuf(specBytes, GU.STORAGE, 'specB');
  const tmpA = mkBuf(specBytes, GU.STORAGE, 'tmpA');
  const tmpB = mkBuf(specBytes, GU.STORAGE, 'tmpB');

  const mkSimTex = (label) => device.createTexture({
    label, size: [N, N, C], format: 'rgba16float', mipLevelCount: SIM_MIP_COUNT,
    usage: TU.TEXTURE_BINDING | TU.STORAGE_BINDING,
  });
  const dispTex = mkSimTex('disp');
  const derivTex = mkSimTex('deriv');
  const momTex = mkSimTex('moments');
  const lvl = (t, m, dim = '2d-array') => t.createView({ dimension: dim, baseMipLevel: m, mipLevelCount: 1 });
  const fullArr = (t) => t.createView({ dimension: '2d-array' });

  const [initPipe, evolvePipe, rowsPipe, colsPipe, simMipPipe, foamGenPipe, rgba8MipPipe,
    transPipe, msPipe, skyViewPipe, envPipe, cubeMipPipe, foamUpdPipe, arr16MipPipe, sunVisPipe] = await Promise.all([
    computePipe(SIM_INIT, 'sim init'),
    computePipe(SIM_EVOLVE, 'sim evolve'),
    computePipe(FFT_ROWS, 'fft rows'),
    computePipe(FFT_COLS, 'fft cols'),
    computePipe(SIM_MIPS, 'sim mips'),
    computePipe(FOAM_TEX, 'foam tex'),
    computePipe(RGBA8_MIPS, 'rgba8 mips'),
    computePipe(TRANS_LUT, 'transmittance'),
    computePipe(MS_LUT, 'multiscatter'),
    computePipe(SKYVIEW_LUT, 'skyview'),
    computePipe(ENV_CUBE, 'env cube'),
    computePipe(CUBE_MIPS, 'cube mips'),
    computePipe(FOAM_UPDATE, 'foam update'),
    computePipe(ARRAY16_MIPS, 'array16 mips'),
    computePipe(SUN_VIS, 'sun visibility'),
  ]);

  const bg = (pipe, entries, label) => device.createBindGroup({
    label, layout: pipe.getBindGroupLayout(0),
    entries: entries.map((r, i) => ({ binding: i, resource: r })),
  });
  const bgInit = bg(initPipe, [{ buffer: simUBO }, { buffer: h0Buf }], 'init');
  const bgEvolve = bg(evolvePipe, [{ buffer: simUBO }, { buffer: h0Buf }, { buffer: specA }, { buffer: specB }], 'evolve');
  const bgRows = bg(rowsPipe, [{ buffer: specA }, { buffer: specB }, { buffer: tmpA }, { buffer: tmpB }], 'rows');
  const bgCols = bg(colsPipe, [{ buffer: tmpA }, { buffer: tmpB },
    lvl(dispTex, 0), lvl(derivTex, 0), lvl(momTex, 0)], 'cols');
  const bgSimMips = [];
  for (let m = 1; m < SIM_MIP_COUNT; m++) {
    bgSimMips.push(bg(simMipPipe, [lvl(dispTex, m - 1), lvl(derivTex, m - 1), lvl(momTex, m - 1),
      lvl(dispTex, m), lvl(derivTex, m), lvl(momTex, m)], 'simmip' + m));
  }

  // Foam micro-structure texture (generated once)
  const FOAM_SIZE = 512, FOAM_MIPS = 10;
  const foamTex = device.createTexture({
    label: 'foam detail', size: [FOAM_SIZE, FOAM_SIZE], format: 'rgba8unorm', mipLevelCount: FOAM_MIPS,
    usage: TU.TEXTURE_BINDING | TU.STORAGE_BINDING,
  });
  {
    const enc = device.createCommandEncoder();
    const cp = enc.beginComputePass();
    cp.setPipeline(foamGenPipe);
    cp.setBindGroup(0, bg(foamGenPipe, [lvl(foamTex, 0, '2d')]));
    cp.dispatchWorkgroups(FOAM_SIZE / 8, FOAM_SIZE / 8);
    cp.setPipeline(rgba8MipPipe);
    for (let m = 1; m < FOAM_MIPS; m++) {
      const s = FOAM_SIZE >> m;
      cp.setBindGroup(0, bg(rgba8MipPipe, [lvl(foamTex, m - 1, '2d'), lvl(foamTex, m, '2d')]));
      cp.dispatchWorkgroups(Math.ceil(s / 8), Math.ceil(s / 8));
    }
    cp.end();
    device.queue.submit([enc.finish()]);
  }

  // World-space foam clipmaps (ping-pong)
  const FOAM_LEVEL_SIZE = [128.0, 1024.0];
  const FOAMW_MIPS = Math.log2(FOAM_RES) + 1;
  const foamW = [0, 1].map((i) => device.createTexture({
    label: 'foam world ' + i, size: [FOAM_RES, FOAM_RES, 2], format: 'rgba16float', mipLevelCount: FOAMW_MIPS,
    usage: TU.TEXTURE_BINDING | TU.STORAGE_BINDING,
  }));
  const foamUBO = mkBuf(176, GU.UNIFORM | GU.COPY_DST, 'foam ubo');
  const foamUArr = new ArrayBuffer(176);
  const foamUI = new Int32Array(foamUArr);
  const foamUF = new Float32Array(foamUArr);
  const foamSnap = new Int32Array(4);  // previous camera texel per level
  let foamFirst = true;
  let foamCur = 0;
  const samplerSim = device.createSampler({
    magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat',
  });
  const bgFoamMips = [0, 1].map((i) => {
    const out = [];
    for (let m = 1; m < FOAMW_MIPS; m++) out.push(bg(arr16MipPipe, [lvl(foamW[i], m - 1), lvl(foamW[i], m)]));
    return out;
  });

  // --------------------------------------------------------------------------------------
  // Atmosphere resources
  // --------------------------------------------------------------------------------------
  const atmoUBO = mkBuf(16, GU.UNIFORM | GU.COPY_DST, 'atmo ubo');
  const mkLut = (w, h, label) => device.createTexture({
    label, size: [w, h], format: 'rgba16float', usage: TU.TEXTURE_BINDING | TU.STORAGE_BINDING,
  });
  const transLUT = mkLut(256, 64, 'transmittance');
  const msLUT = mkLut(32, 32, 'multiscatter');
  const skyLUT = mkLut(SKY_W, SKY_H, 'skyview');
  const envTex = device.createTexture({
    label: 'env cube', size: [ENV_SIZE, ENV_SIZE, 6], format: 'rgba16float', mipLevelCount: ENV_MIPS,
    usage: TU.TEXTURE_BINDING | TU.STORAGE_BINDING,
  });
  const envCubeView = envTex.createView({ dimension: 'cube' });
  const sampClamp = device.createSampler({
    magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear',
    addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge',
  });
  const sampRepeat = device.createSampler({
    magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear',
    addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: 16,
  });
  const frameUBO = mkBuf(384, GU.UNIFORM | GU.COPY_DST, 'frame ubo');
  const sunVisBuf = mkBuf(16, GU.STORAGE, 'sun visibility');
  const transView = transLUT.createView();
  const msView = msLUT.createView();
  const skyView = skyLUT.createView();

  const bgTrans = bg(transPipe, [{ buffer: atmoUBO }, transView], 'trans');
  const bgMS = bg(msPipe, [{ buffer: atmoUBO }, transView, sampClamp, msView], 'ms');
  const bgSkyView = bg(skyViewPipe, [{ buffer: frameUBO }, transView, msView, sampClamp, skyView], 'skyview');
  const bgEnv = bg(envPipe, [{ buffer: frameUBO }, transView, skyView, sampClamp, lvl(envTex, 0)], 'env');
  const bgSunVis = bg(sunVisPipe, [{ buffer: frameUBO }, transView, skyView, sampClamp, { buffer: sunVisBuf }], 'sunvis');
  const bgCubeMips = [];
  for (let m = 1; m < ENV_MIPS; m++) bgCubeMips.push(bg(cubeMipPipe, [lvl(envTex, m - 1), lvl(envTex, m)], 'cubemip' + m));

  // --------------------------------------------------------------------------------------
  // Render pipelines
  // --------------------------------------------------------------------------------------
  const MSAA = 4;
  const HDR = 'rgba16float';
  const [oceanMod, skyMod, downMod, upMod, compMod] = await Promise.all([
    shader(OCEAN, 'ocean'), shader(SKY_BG, 'sky'), shader(BLOOM_DOWN, 'bloom down'),
    shader(BLOOM_UP, 'bloom up'), shader(COMPOSITE, 'composite'),
  ]);
  const oceanPipe = await device.createRenderPipelineAsync({
    label: 'ocean', layout: 'auto',
    vertex: {
      module: oceanMod, entryPoint: 'vs',
      buffers: [{ arrayStride: 16, stepMode: 'instance', attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] }],
    },
    fragment: { module: oceanMod, entryPoint: 'fs', targets: [{ format: HDR }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
    multisample: { count: MSAA },
  });
  const skyPipe = await device.createRenderPipelineAsync({
    label: 'sky', layout: 'auto',
    vertex: { module: skyMod, entryPoint: 'vs' },
    fragment: { module: skyMod, entryPoint: 'fs', targets: [{ format: HDR }] },
    primitive: { topology: 'triangle-list' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'equal' },
    multisample: { count: MSAA },
  });
  const downPipe = await device.createRenderPipelineAsync({
    label: 'bloom down', layout: 'auto',
    vertex: { module: downMod, entryPoint: 'vs' },
    fragment: { module: downMod, entryPoint: 'fs', targets: [{ format: HDR }] },
  });
  const upPipe = await device.createRenderPipelineAsync({
    label: 'bloom up', layout: 'auto',
    vertex: { module: upMod, entryPoint: 'vs' },
    fragment: {
      module: upMod, entryPoint: 'fs',
      targets: [{ format: HDR, blend: { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } } }],
    },
  });
  const compPipe = await device.createRenderPipelineAsync({
    label: 'composite', layout: 'auto',
    vertex: { module: compMod, entryPoint: 'vs' },
    fragment: { module: compMod, entryPoint: 'fs', targets: [{ format: swapFormat }] },
  });

  const shipResources = {
    shader, computePipe, HDR, MSAA, frameUBO, transView, skyView, sampClamp, envCubeView, sunVisBuf,
    dispView: fullArr(dispTex), samplerSim,
    finishArt: campaignEdition&&typeof FLEET_FINISH!=='undefined'? FLEET_FINISH : null,
  };
  const playerSpec=availableHulls?.[playerType],enemySpec=availableHulls?.[enemyType];
  const starts=duo?[{x:0,z:0,headingDeg:0,sail:.93,speed:3.9},
    {x:53,z:-5,headingDeg:-91,sail:.72,speed:3.5}]:boardingPractice?boardSpawns:DUEL_SPAWN;
  const playerModel=hasPlayerModel?playerSpec:null;
  const ship = await createShip(device, shipResources, {
    spawn: reefTrial ? {x:0,z:0,headingDeg:0,sail:.85,speed:4} : duelEnabled ? starts[0] : undefined,
    team: duelEnabled ? 1 : 0,
    ornaments: zhenhai || Boolean(playerModel && playerType === 'zhenhai'),
    embedded: playerModel?.mesh,
    sailLivery: playerModel?.sailLivery,
  });
  const rival = duelEnabled ? await createShip(device, shipResources, {
    spawn: starts[1],team:2,sailLivery:enemySpec?.sailLivery??playerSpec?.sailLivery,...(!enemySpec||enemyType===playerType?{assets:ship.assets}:
      {embedded:enemySpec.mesh,ornaments:enemyType==='zhenhai',pipelineSource:ship.assets})
  }) : null;
  const rivalShips=rival?[rival]:[];
  if(foeFleet){
    const origin=starts[1],yaw=origin.headingDeg*D2R,cos=Math.cos(yaw),sin=Math.sin(yaw);
    const shared=new Map([[playerType,ship.assets],[enemyType,rival.assets]]);
    const formation=trafficOffsets(foeFleet.formation,foeFleet.ships.length);
    for(const [i,{hull}] of foeFleet.ships.entries()){
      if(!i)continue;
      const model=availableHulls[hull],[ahead,right]=formation[i];
      const escort=await createShip(device,shipResources,{
        spawn:{x:origin.x+sin*ahead*17+cos*right*33,z:origin.z-cos*ahead*17+sin*right*33,
          headingDeg:origin.headingDeg+(i%2?10:-8),sail:.68,speed:2.1},
        team:2,sailLivery:model.sailLivery,embedded:model.mesh,assets:shared.get(hull),
        ornaments:hull==='zhenhai',pipelineSource:ship.assets,
      });
      shared.set(hull,escort.assets);
      rivalShips.push(escort);
    }
    document.documentElement.dataset.enemyFleet=String(rivalShips.length);
  }
  const companions = await Promise.all(companionPlan.map(async ([type,right,aft])=>{
    const model = availableHulls[type];
    const yaw = ship.st.yaw, cos = Math.cos(yaw), sin = Math.sin(yaw);
    const vessel = await createShip(device, shipResources, {
      spawn:{x:ship.st.x+cos*right-sin*aft,z:ship.st.z+sin*right+cos*aft,headingDeg:yaw/D2R,sail:.86,speed:ship.st.speed},
      team:duelEnabled?1:0,sailLivery:model.sailLivery,embedded:model.mesh,ornaments:type==='zhenhai',pipelineSource:ship.assets
    });
    return {vessel, type, right, aft};
  }));
  if (companions.length) document.documentElement.dataset.formation = duo ? 'duo' : 'convoy';
  const companionShips=companions.map(({vessel})=>vessel);
  const reflectedShips=[...companionShips,...rivalShips.slice(1)];
  const duel = duelEnabled ? createDuel({rigging:riggingTrial,boardingEnabled,loadouts:[trialLoadout.id],practice:boardingPractice,escort:companions.length>0,enemyFleet:foeFleet?.ships}) : null;
  if(riggingTrial)document.documentElement.dataset.rules='rigging';
  const duelEffects = duelEnabled ? await createDuelEffects(device, shipResources) : null;
  const deckHud=boardingEnabled?createBoardingHud({
    request:requestBoarding,act:playBoarding,finish:settleBoarding,restart:restartDuel,
    standalone:!campaign,practice:boardingPractice,view:qs.get('ui')!=='0'
  }):null;
  const sockets = zhenhai ? (typeof ORNAMENT_SOCKETS === 'undefined'
    ? await (await fetch('assets/zhenhai/sockets.json')).json() : ORNAMENT_SOCKETS) : null;
  const combatShips=[ship,...rivalShips];
  const poses = rival ? combatShips.map(vessel=>vessel.st) : null;
  const duelView = duelEnabled ? createDuelView(combatShips, restartDuel, qs.get('ui') !== '0',
    campaign ? () => {if(duel.state.winner!==null&&duel.state.finish!=='capture')campaignPost('battle-result',{outcome:duel.state.winner===0?'win':'loss'});} : null,
    qs.get('return')==='sea'?'海上':'海图',enemySpec?.name,playerSpec?.name,zhenhai,boardingEnabled?trialLoadout.name:null,
    companions.length ? {ship:companionShips[0],name:availableHulls[escortType].name} : null,foeFleet) : null;
  const reef=reefTrial ? await createReefEncounter(device,shipResources,trialGuardian?TREASURE_REEF_MODELS[trialGuardian.id]:REEF_MONSTER,{
    hold: (source,key)=>updateInput(source,key),
    report: outcome=>tellReefParent('battle-result',{outcome}),
    trauma: amount=>addTrauma(amount),
    campaign: Boolean(reefEncounterToken)||qs.get('promo')==='cargo',
    film: reefFilm,
    guardian: trialGuardian,
    loadout:qs.get('loadout'),
    mounts:playerType==='zhenhai'&&typeof ORNAMENT_SOCKETS!=='undefined'?ORNAMENT_SOCKETS?.salvo:null,
  }) : null;
  if(availableHulls){
    document.documentElement.dataset.player=playerType;
    if(duelEnabled)document.documentElement.dataset.enemy=enemyType;
  }
  if (!duelEnabled && document.documentElement.dataset.mode === 'duel') {
    delete document.documentElement.dataset.mode;
    if(!reefTrial)document.title = '明代福船 · 试航 V2';
  }
  if (qs.has('debug')) window.ship = ship;  // console access for tuning
  const bgFoamUpd = [0, 1].map((i) => bg(foamUpdPipe, [{ buffer: foamUBO }, lvl(foamW[1 - i], 0), lvl(foamW[i], 0),
    fullArr(dispTex), fullArr(derivTex), samplerSim, samplerSim, { buffer: ship.hullBuf }], 'foamupd' + i));
  // rebuilt on resize, because the ship reflection target follows the screen size
  let bgOcean = [];
  const makeOceanBG = (reflView) => {
    bgOcean = [0, 1].map((i) => bg(oceanPipe, [{ buffer: frameUBO }, transView, skyView, sampClamp,
      fullArr(dispTex), fullArr(derivTex), fullArr(momTex), foamTex.createView(), envCubeView, sampRepeat,
      fullArr(foamW[i]), { buffer: sunVisBuf }, { buffer: ship.ubo }, ship.shadowView, ship.shadowSamp, reflView], 'ocean' + i));
  };
  const bgSky = bg(skyPipe, [{ buffer: frameUBO }, transView, skyView, sampClamp], 'sky');

  // Water height under the camera (async readback, a few frames of latency) so the
  // floating camera rides above passing crests instead of clipping into them.
  const probePipe = await computePipe(HEIGHT_PROBE, 'height probe');
  const probeOut = mkBuf(16, GU.STORAGE | GU.COPY_SRC, 'probe out');
  const probeRead = mkBuf(16, GU.MAP_READ | GU.COPY_DST, 'probe read');
  const bgProbe = bg(probePipe, [{ buffer: frameUBO }, fullArr(dispTex), samplerSim, { buffer: probeOut }], 'probe');
  let probePending = false, waterH = 0;
  const onProbe = () => {
    waterH = new Float32Array(probeRead.getMappedRange(0, 16))[0];
    probeRead.unmap();
    probePending = false;
  };
  const onProbeFail = () => { probePending = false; };

  // CDLOD grid mesh
  const GRID = 32;
  const LEAF = 2.0;           // finest node size (m) -> 6.25 cm vertex spacing
  const R0 = 8 * LEAF;        // LOD 0 range
  const LODS = 17;
  const MAX_DIST = 160000;
  const MAX_NODES = 8192;
  const idx = new Uint16Array(GRID * GRID * 6);
  {
    let k = 0;
    for (let j = 0; j < GRID; j++) {
      for (let i = 0; i < GRID; i++) {
        const a = i + j * (GRID + 1), b = a + 1, c = a + GRID + 1, d = c + 1;
        idx[k++] = a; idx[k++] = c; idx[k++] = d;
        idx[k++] = a; idx[k++] = d; idx[k++] = b;
      }
    }
  }
  const idxBuf = mkBuf(idx.byteLength, GU.INDEX | GU.COPY_DST, 'grid idx');
  device.queue.writeBuffer(idxBuf, 0, idx);
  const instData = new Float32Array(MAX_NODES * 4);
  const instBuf = mkBuf(instData.byteLength, GU.VERTEX | GU.COPY_DST, 'instances');

  // --------------------------------------------------------------------------------------
  // Screen-size dependent targets
  // --------------------------------------------------------------------------------------
  const BLOOM_LEVELS = 8;
  const linSamp = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
  const compUBO = mkBuf(32, GU.UNIFORM | GU.COPY_DST, 'composite ubo');
  const compData = new Float32Array(8);
  const bloomUBOs = [];
  for (let i = 0; i < BLOOM_LEVELS * 2; i++) bloomUBOs.push(mkBuf(16, GU.UNIFORM | GU.COPY_DST, 'bloom ubo'));

  let W = 0, H = 0;
  let colorMS, depthMS, hdrTex, bloomTex;
  const mainPass = {
    colorAttachments: [{ view: null, resolveTarget: null, clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'discard' }],
    depthStencilAttachment: { view: null, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'discard' },
  };
  const compPass = {
    colorAttachments: [{ view: null, clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
    timestampWrites: undefined,
  };
  let downPasses = [], upPasses = [], downBGs = [], upBGs = [], bgComp = null;

  // Render scale: fraction of the native (device pixel) resolution. It adapts to keep the
  // frame rate up (see adaptScale); ?scale= fixes it. The browser stretches the canvas.
  const fixedScale = Number(qs.get('scale')) || 0;
  let renderScale = fixedScale || Math.min(1, 1.5 / (window.devicePixelRatio || 1));
  function resize() {
    const fw = Number(qs.get('w')) || 0, fh = Number(qs.get('h')) || 0;
    const k = (window.devicePixelRatio || 1) * renderScale;
    const w = fw || Math.max(1, Math.round(canvas.clientWidth * k));
    const h = fh || Math.max(1, Math.round(canvas.clientHeight * k));
    if (w === W && h === H) return;
    W = w; H = h;
    canvas.width = W; canvas.height = H;
    for (const t of [colorMS, depthMS, hdrTex, bloomTex]) t && t.destroy();
    colorMS = device.createTexture({ size: [W, H], format: HDR, sampleCount: MSAA, usage: TU.RENDER_ATTACHMENT });
    depthMS = device.createTexture({ size: [W, H], format: 'depth32float', sampleCount: MSAA, usage: TU.RENDER_ATTACHMENT });
    hdrTex = device.createTexture({ size: [W, H], format: HDR, usage: TU.RENDER_ATTACHMENT | TU.TEXTURE_BINDING });
    const bw = Math.max(1, W >> 1), bh = Math.max(1, H >> 1);
    bloomTex = device.createTexture({ size: [bw, bh], format: HDR, mipLevelCount: BLOOM_LEVELS, usage: TU.RENDER_ATTACHMENT | TU.TEXTURE_BINDING });
    mainPass.colorAttachments[0].view = colorMS.createView();
    mainPass.colorAttachments[0].resolveTarget = hdrTex.createView();
    mainPass.depthStencilAttachment.view = depthMS.createView();
    const hdrView = hdrTex.createView();
    const bv = [];
    for (let m = 0; m < BLOOM_LEVELS; m++) bv.push(bloomTex.createView({ baseMipLevel: m, mipLevelCount: 1 }));
    downPasses = []; upPasses = []; downBGs = []; upBGs = [];
    const tmp = new Float32Array(4);
    for (let m = 0; m < BLOOM_LEVELS; m++) {
      const srcW = m === 0 ? W : Math.max(1, bw >> (m - 1));
      const srcH = m === 0 ? H : Math.max(1, bh >> (m - 1));
      tmp[0] = 1 / srcW; tmp[1] = 1 / srcH; tmp[2] = m === 0 ? 1 : 0; tmp[3] = 0;
      device.queue.writeBuffer(bloomUBOs[m], 0, tmp);
      downBGs.push(bg(downPipe, [m === 0 ? hdrView : bv[m - 1], linSamp, { buffer: bloomUBOs[m] }]));
      downPasses.push({ colorAttachments: [{ view: bv[m], clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }] });
    }
    for (let m = BLOOM_LEVELS - 1; m > 0; m--) {
      const sw = Math.max(1, bw >> m), sh = Math.max(1, bh >> m);
      tmp[0] = 1 / sw; tmp[1] = 1 / sh; tmp[2] = 1.0; tmp[3] = 1.0;
      const ubo = bloomUBOs[BLOOM_LEVELS + m];
      device.queue.writeBuffer(ubo, 0, tmp);
      upBGs.push(bg(upPipe, [bv[m], linSamp, { buffer: ubo }]));
      upPasses.push({ colorAttachments: [{ view: bv[m - 1], loadOp: 'load', storeOp: 'store' }] });
    }
    bgComp = bg(compPipe, [hdrView, bv[0], linSamp, { buffer: compUBO }]);
    makeOceanBG(ship.resize(W, H));
  }

  // --------------------------------------------------------------------------------------
  // GPU timing
  // --------------------------------------------------------------------------------------
  let tsQuery = null, tsResolve = null, tsRead = null, tsPending = false, gpuMs = 0;
  let firstPassTS = undefined;
  if (hasTS) {
    tsQuery = device.createQuerySet({ type: 'timestamp', count: 2 });
    tsResolve = mkBuf(16, GU.QUERY_RESOLVE | GU.COPY_SRC, 'ts resolve');
    tsRead = mkBuf(16, GU.MAP_READ | GU.COPY_DST, 'ts read');
    firstPassTS = { querySet: tsQuery, beginningOfPassWriteIndex: 0 };
    compPass.timestampWrites = { querySet: tsQuery, endOfPassWriteIndex: 1 };
  }
  const computeDesc = { timestampWrites: firstPassTS };
  const onTsMapped = () => {
    const t = new BigUint64Array(tsRead.getMappedRange());
    const ms = Number(t[1] - t[0]) / 1e6;
    if (ms > 0 && ms < 1000) gpuMs = gpuMs ? gpuMs * 0.8 + ms * 0.2 : ms;
    tsRead.unmap();
    tsPending = false;
  };
  const onTsFail = () => { tsPending = false; };

  // --------------------------------------------------------------------------------------
  // Uniform data
  // --------------------------------------------------------------------------------------
  const simF = new Float32Array(56);
  const frameF = new Float32Array(96);
  const atmoF = new Float32Array(4);
  const proj = new Float32Array(16), view = new Float32Array(16), viewProj = new Float32Array(16);
  const LOOP = 600.0;  // s, spectrum time loop (frequencies quantised to it)
  let needSpectrum = true, needLUT = true, envFull = 2;

  function writeSimStatic() {
    for (let c = 0; c < C; c++) {
      const L = CASC_L[c];
      simF[c] = L;
      simF[8 + c] = c === 0 ? Math.PI / L : (2 * Math.PI * 6) / L;            // kMin
      simF[16 + c] = c < C - 1 ? (2 * Math.PI * 6) / CASC_L[c + 1] : (Math.PI * N / L) * 0.98; // kMax
    }
    for (let c = 1; c < C; c++) simF[8 + c] = simF[16 + c - 1];
    simF[40] = P.windSpeed; simF[41] = P.windDir * D2R; simF[42] = P.fetchKm * 1000; simF[43] = 3.3;
    const ks = 2 * Math.PI / P.swellLength;
    simF[44] = P.swellHs; simF[45] = P.swellDir * D2R; simF[46] = Math.sqrt(9.81 * ks); simF[47] = P.swellSpread;
    simF[48] = P.choppy; simF[49] = 0.0012; simF[50] = LOOP; simF[51] = 1;
    simF[54] = 2.2; simF[55] = 1.0;
  }

  // --------------------------------------------------------------------------------------
  // Camera & input
  // --------------------------------------------------------------------------------------
  const cam = { x: 0, y: 2.4, z: 0, yaw: 0, pitch: -5.5 * D2R, fovY: 58 * D2R, speed: 6 };
  // ship camera: orbits the ship; yaw is relative to the ship's heading so it turns with it
  const fleetOverview=foeFleet&&rivalShips.length>1;
  const orbit = { yaw: (fleetOverview?16:duel?26:-81)*D2R, pitch: (fleetOverview?-40:campaignEdition?-29:duel?-15:-11)*D2R,
    dist: fleetOverview?106:campaignEdition||duel?82:47, freeCam:false, view:0 };
  if(duo&&duelEnabled){
    Object.assign(orbit,{yaw:-13*D2R,pitch:-21*D2R,dist:110});
    cam.fovY=43*D2R;
  }
  if(reefTrial)Object.assign(orbit,{yaw:44*D2R,pitch:-18*D2R,dist:69});
  const duelOrbit = duel ? { ...orbit } : null;
  // V cycles the ship views: 0 = chase (orbit), 1 = behind the helmsman, 2 = his eyes
  const VIEWS = ['chase', 'helm', 'eyes'];
  const duelViewLabels = ['追尾', '舵位', '船头'];
  const cameraButton = document.querySelector('[data-duel-camera]');
  const dragonButton = document.querySelector('#duel-dragon');
  const touchOrbitPoints = new Map();
  const viewLook = { yaw: 0, pitch: 0 };
  if (qs.has('view')) orbit.view = Number(qs.get('view')) || 0;
  if (qs.get('orbit')) {
    const v = qs.get('orbit').split(',').map(Number);
    orbit.yaw = (v[0] || 0) * D2R; orbit.pitch = (v[1] || 0) * D2R; orbit.dist = v[2] || orbit.dist;
  }
  if (qs.get('cam')) {
    const v = qs.get('cam').split(',').map(Number);
    cam.x = v[0]; cam.y = v[1]; cam.z = v[2]; cam.yaw = (v[3] || 0) * D2R; cam.pitch = (v[4] || 0) * D2R;
    orbit.freeCam = true;
  }
  if(reefTrial)cam.fovY=(reefFilm?55:51)*D2R;
  if (qs.get('fov')) cam.fovY = Number(qs.get('fov')) * D2R;
  const horizonFov=cam.fovY;
  const keys = Object.create(null);
  // Map insertion order preserves the most recent still-held keyboard or pointer input.
  const heldInputs = new Map();
  const helmDirections = { KeyA: -1, ArrowLeft: -1, KeyD: 1, ArrowRight: 1 };
  const trimDirections = { KeyW: 1, ArrowUp: 1, KeyS: -1, ArrowDown: -1 };
  function updateInput(source, code) {
    const previous = heldInputs.get(source);
    if (previous === code) return;
    if (code) heldInputs.set(source, code);
    else heldInputs.delete(source);
    if (previous) keys[previous] = false;
    keys._helm = keys._trim = 0;
    for (const held of heldInputs.values()) {
      keys[held] = true;
      if (helmDirections[held]) keys._helm = helmDirections[held];
      if (trimDirections[held]) keys._trim = trimDirections[held];
    }
    syncTouchButtons();
  }
  let requestedShot = false, breathUntil = -1;
  let broadsideAssist=false, sentBoardLoot=false, trauma=0, traumaTime=0;
  const duelFlashEl = document.getElementById('duel-flash');
  let duelFlashTimer = 0;
  function addTrauma(amount) {
    if (reduceDeckMotion.matches) return;
    trauma = Math.min(1, trauma + amount);
  }
  function triggerDuelFlash(kind) {
    if (!duelFlashEl) return;
    duelFlashEl.dataset.kind = kind;
    duelFlashEl.classList.remove('is-active');
    void duelFlashEl.offsetWidth;
    duelFlashEl.classList.add('is-active');
    clearTimeout(duelFlashTimer);
    duelFlashTimer = setTimeout(() => duelFlashEl.classList.remove('is-active'), 360);
  }
  function syncTouchButtons() {
    document.querySelectorAll('#duel-touch button[data-key]').forEach(btn => {
      const k = btn.dataset.key;
      const held = k !== 'Space' && Boolean(keys[k]);
      btn.classList.toggle('is-held', held);
    });
  }
  function clearAllInputs() {
    for (const k in keys) keys[k] = false;
    keys._helm = 0;
    keys._trim = 0;
    heldInputs.clear();
    touchOrbitPoints.clear();
    requestedShot = false;
    syncTouchButtons();
  }
  const combatSfx=duelEnabled?createCombatSfx(qs.has('debug')?((name,level)=>console.debug('hai-combat-cue',name,level)):null,{standaloneMusic:campaignEdition&&!campaign}):null;
  if(combatSfx){
    globalThis.haiRouteBattleAudio=combatSfx;
    for(const input of ['pointerdown','keydown'])addEventListener(input,e=>{if(e.isTrusted)combatSfx.arm();},{capture:true});
  }
  function requestBoarding() {
    if(!boardingEnabled||orbit.freeCam||!duel.board(poses))return;
    combatSfx?.cue('board');
    addTrauma(.32);
    clearAllInputs();
    breathUntil=-1;
    if(document.pointerLockElement===canvas)document.exitPointerLock();
    document.activeElement?.blur();
  }
  function playBoarding(action) {
    deckHud?.flashAction?.(action);
    if(!duel?.boardAction(action))return;
    const answer=action==='withdraw'?'retreat':duel.state.boarding?.answer;
    if(answer)combatSfx?.cue(answer);
  }
  function settleBoarding(loot) {
    if(sentBoardLoot||duel?.state.finish!=='capture'||document.documentElement.dataset.boarding!=='capture'||!['cargo','intel'].includes(loot))return;
    sentBoardLoot=true;
    if(campaign)campaignPost('battle-result',{outcome:'capture-'+loot});
    else {
      const note=document.querySelector('.boarding-capture-note');
      if(note)note.textContent='已选择'+(loot==='cargo'?'保全货箱':'缴获航图')+'。练习不发奖。';
      document.querySelectorAll('[data-board-loot]').forEach(b=>b.disabled=true);
      const again=document.querySelector('[data-board-restart]');
      if(again){again.hidden=false;again.focus({preventScroll:true});}
    }
  }
  let shotMode='hull';
  const reduceDeckMotion=matchMedia('(prefers-reduced-motion: reduce)');
  function pickShotMode(mode){
    const changed=shotMode!==mode;
    shotMode=mode;
    document.querySelectorAll('#duel-ammo [data-mode]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mode===shotMode)));
    if(changed)combatSfx?.cue('ammo',.8);
  }
  if(riggingTrial){
    document.querySelector('#duel-ammo').hidden=false;
    document.querySelectorAll('#duel-ammo [data-mode]').forEach(b=>b.addEventListener('click',()=>{pickShotMode(b.dataset.mode);b.blur();}));
  }
  if(campaignEdition&&duel){
    const b=document.querySelector('#duel-assist');
    b.hidden=false;
    b.addEventListener('click',()=>{
      broadsideAssist=!broadsideAssist;b.setAttribute('aria-pressed',String(broadsideAssist));combatSfx?.cue('ammo',.75);b.blur();
    });
  }
  const recoils = combatShips.map(()=>({side:0,end:-1}));
  let escortVolleyAt=Infinity, escortKickUntil=-1;
  function fireBroadside(id) {
    const mode=id?(riggingTrial&&duel.state.stats.salvos[id]===0?'sail':'hull'):shotMode;
    const result = duel.fire(id, poses, launchFrom,mode);
    if(!id&&result==='fire'&&duel.state.escort&&escortVolleyAt===Infinity)escortVolleyAt=duel.state.time+.55;
    if(result==='fire')combatSfx?.cue('fire',id ? .58 : 1);
    else if(!id&&(result==='reload'||result==='range'||result==='arc'))combatSfx?.cue('blocked',.8);
    if(!id&&result==='fire')addTrauma(.28);
    if (zhenhai && result === 'fire') {
      recoils[id].side = (id?duelAim(poses[id],poses[0]):duelEnemyAim(duel.state,poses))?.side??0;
      recoils[id].end = duel.state.time + .32;
    }
  }
  const recoilAt = id => recoils[id].side * Math.sin(Math.min(1, Math.max(0, (recoils[id].end - duel.state.time) / .32)) * Math.PI);
  function restartDuel() {
    duel.reset(); ship.reset();
    for(const vessel of rivalShips)vessel.reset();
    for (const vessel of companionShips) vessel.reset();
    escortVolleyAt=Infinity;escortKickUntil=-1;
    if(riggingTrial)pickShotMode('hull');
    breathUntil = -1;
    trauma = 0;
    for (const recoil of recoils) recoil.end = -1;
    sentBoardLoot=false;
    document.querySelectorAll('[data-board-loot]').forEach(b=>b.disabled=false);
    if(boardingPractice){
      const again=document.querySelector('[data-board-restart]');
      if(again)again.hidden=true;
      const note=document.querySelector('.boarding-capture-note');
      if(note)note.textContent='试航不改变存档。';
    }
    clearAllInputs();
    Object.assign(orbit, duelOrbit);
    syncCameraButton();
    camFollowYaw = ship.st.yaw;
    viewLook.yaw = viewLook.pitch = camLift = 0;
    foamFirst = true;
  }
  function requestShot(){
    if(duel&&duel.state.winner===null&&!duel.state.boarding&&!orbit.freeCam)requestedShot=true;
  }
  function requestDragonBreath(){
    if(zhenhai&&duel.state.winner===null&&!duel.state.boarding&&duel.state.time>breathUntil)breathUntil=duel.state.time+.85;
  }
  function syncCameraButton(){
    cameraButton?.setAttribute('aria-label','切换视角，当前视角：'+duelViewLabels[orbit.view]);
  }
  function cycleCamera(exitFree=false){
    if(orbit.freeCam){
      if(exitFree)toggleFreeCam();
      return;
    }
    orbit.view=(orbit.view+1)%VIEWS.length;
    viewLook.yaw=viewLook.pitch=0;
    syncCameraButton();
  }
  if(duelEnabled&&qs.get('ui')!=='0'){
    const pad=document.querySelector('#duel-touch');
    pad.hidden=false;
    syncCameraButton();
    cameraButton.addEventListener('click',()=>cycleCamera(true));
    if(zhenhai){
      dragonButton.hidden=false;
      dragonButton.addEventListener('click',requestDragonBreath);
    }
    const shotButton=pad.querySelector('[data-key=Space]');
    shotButton.addEventListener('click',()=>{
      requestShot();
      shotButton.classList.add('is-held');
      setTimeout(()=>shotButton.classList.remove('is-held'),120);
    });
    pad.addEventListener('contextmenu',e=>e.preventDefault());
    for(const key of pad.querySelectorAll('button[data-key]:not([data-key=Space])')){
      key.addEventListener('pointerdown',e=>{
        e.preventDefault();
        if(e.button!==0)return;
        try{key.setPointerCapture(e.pointerId);}catch{}
        updateInput(e.pointerId,key.dataset.key);
      });
      for(const evName of ['pointerup','pointercancel','lostpointercapture'])
        key.addEventListener(evName,e=>updateInput(e.pointerId, undefined));
    }
  }
  addEventListener('keydown', (e) => {
    if(dialogueCtrl.active&&!reefFilm)return;
    if(boardingEnabled&&!e.repeat){
      if(e.code==='KeyE'&&!duel.state.boarding&&duel.state.winner===null){e.preventDefault();requestBoarding();return;}
      if(duel.state.boarding&&duel.state.winner===null){
        const orders={KeyJ:'guard',KeyK:'press',KeyL:'claim',Escape:'withdraw'};
        if(orders[e.code]){e.preventDefault();playBoarding(orders[e.code]);}
        if(e.code!=='Tab'&&e.code!=='Enter'&&e.code!=='Space')return;
        if(e.code==='Space'&&!(e.target instanceof HTMLButtonElement)){e.preventDefault();return;}
      } else if(duel.state.finish==='capture'&&(e.code==='KeyJ'||e.code==='KeyK')){
        e.preventDefault();settleBoarding(e.code==='KeyJ'?'cargo':'intel');return;
      }
    }
    if(boardingEnabled&&duel.state.boarding&&duel.state.winner===null&&e.repeat)return;
    if (e.target instanceof HTMLButtonElement && e.code === 'Space') return;
    updateInput(e.code, e.code);
    if (duel && e.code === 'Space' && !e.repeat) requestShot();
    if (riggingTrial && !e.repeat && (e.code==='Digit1'||e.code==='Digit2')) pickShotMode(e.code==='Digit1'?'hull':'sail');
    if (e.code === 'KeyX' && !e.repeat) requestDragonBreath();
    if (duel && !campaign && e.code === 'KeyR' && !e.repeat) restartDuel();
    if (e.code === 'KeyH') togglePanel();
    if (e.code === 'KeyF') toggleFreeCam();
    if (e.code === 'KeyG' && !e.repeat) storm.target = 1 - storm.target;
    if (e.code === 'KeyV' && !e.repeat) cycleCamera();
    if (e.code.startsWith('Arrow') || e.code === 'Space') e.preventDefault();
  });
  addEventListener('keyup', e => updateInput(e.code, undefined));
  addEventListener('blur', clearAllInputs);
  addEventListener('pagehide', clearAllInputs);
  document.addEventListener('visibilitychange', () => { if (document.hidden) clearAllInputs(); });
  canvas.addEventListener('click', e => {
    if((e.pointerType&&e.pointerType!=='mouse')||e.sourceCapabilities?.firesTouchEvents)return;
    if(!duel?.state.boarding&&document.pointerLockElement!==canvas)canvas.requestPointerLock?.()?.catch(()=>{});
  });
  let dragging = false;
  canvas.addEventListener('mousedown', (e) => { if (e.button === 2) dragging = true; });
  addEventListener('mouseup', () => { dragging = false; });
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  function adjustView(dx,dy,sensitivity){
    if(orbit.freeCam){
      cam.yaw+=dx*sensitivity;
      cam.pitch=Math.max(-1.5,Math.min(1.5,cam.pitch-dy*sensitivity));
    }else if(orbit.view===0){
      orbit.yaw+=dx*sensitivity;
      orbit.pitch=Math.max(-1.2,Math.min(.5,orbit.pitch-dy*sensitivity));
    }else{
      viewLook.yaw=Math.max(-2.2,Math.min(2.2,viewLook.yaw+dx*sensitivity));
      viewLook.pitch=Math.max(-1.2,Math.min(1.2,viewLook.pitch-dy*sensitivity));
    }
  }
  addEventListener('mousemove', e => {
    if(document.pointerLockElement===canvas||dragging)adjustView(e.movementX,e.movementY,.0022);
  });
  canvas.addEventListener('pointerdown',e=>{
    if(e.pointerType!=='touch'||duel?.state.boarding||dialogueCtrl.active||reefFilm)return;
    touchOrbitPoints.set(e.pointerId,{x:e.clientX,y:e.clientY});
    try{canvas.setPointerCapture(e.pointerId);}catch{}
  });
  canvas.addEventListener('pointermove',e=>{
    const from=touchOrbitPoints.get(e.pointerId);
    if(!from)return;
    const to={x:e.clientX,y:e.clientY};
    if(touchOrbitPoints.size===1){
      adjustView(to.x-from.x,to.y-from.y,.006);
    }else if(touchOrbitPoints.size===2&&!orbit.freeCam&&orbit.view===0){
      const other=[...touchOrbitPoints.entries()].find(([pointer])=>pointer!==e.pointerId)[1];
      const before=Math.hypot(from.x-other.x,from.y-other.y);
      const after=Math.hypot(to.x-other.x,to.y-other.y);
      if(before>12&&after>12)orbit.dist=Math.max(14,Math.min(400,orbit.dist*before/after));
    }
    touchOrbitPoints.set(e.pointerId,to);
  });
  for(const ev of ['pointerup','pointercancel','lostpointercapture'])
    canvas.addEventListener(ev,e=>touchOrbitPoints.delete(e.pointerId));
  addEventListener('wheel', (e) => {
    if (orbit.freeCam) cam.speed = Math.max(0.5, Math.min(400, cam.speed * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
    else if (orbit.view === 0) orbit.dist = Math.max(14, Math.min(400, orbit.dist * (e.deltaY < 0 ? 1 / 1.1 : 1.1)));
  }, { passive: true });
  function toggleFreeCam() {
    orbit.freeCam = !orbit.freeCam;
    if (!orbit.freeCam) return;
    requestedShot = false;
    // keep the current view when leaving the chase camera
    cam.speed = 12;
  }
  // ---- weather: G blends the evening sea into a storm and back ----
  const STORM = { windSpeed: 14, swellHs: 3.6, swellLength: 170, choppy: 1.35, foam: 1.25, clouds: 0.85, veil: 0.75, haze: 5.5, exposure: 1.55 };
  const CALM = {};   // filled on the first frame, after URL parameters were applied
  const convoySquall = Boolean(duelEnabled && duo && qs.get('sky')==='squall');
  const storm = { t: 0, target: qs.get('storm') === '1' ? 1 : convoySquall ? .74 : 0 };
  if (qs.get('storm')==='1') storm.t = 1;
  const dialogueCtrl = createDialogueController(typeof DIALOGUE_PORTRAITS !== 'undefined' ? DIALOGUE_PORTRAITS : {});
  const autoNextMs = qs.get('autoNext') === '1' ? 2600 : 0;
  const raiderVoice=foeCandidate?.kind==='pirate'?pirateVoice(qs.get('fleet')):null;
  const encounterRival=raiderVoice?foeCandidate.name:'赤旗舰';
  const encounterDialogueLines = () => [
    {
      speaker: '瞭望手',
      portrait: 'watch',
      side: 'left',
      text: '有敌袭！右舷发现敌船！',
      nextLabel: '下一步 ▸',
      autoAdvanceMs: autoNextMs,
      hud: {
        variant: 'encounter',
        badge: '右舷遇敌',
        titleHtml: `镇海号 <span class="vs">VS</span> <span class="rival-txt">${encounterRival}</span>`,
        leftHp: 100,
        rightHp: 100,
        meta: '东南风 · 12 节',
        compass: true,
      },
    },
    {
      speaker: raiderVoice?.speaker||'海盗头目',
      portrait: raiderVoice?.portrait||'pirate',
      side: 'right',
      enemy: true,
      text: raiderVoice?.challenge||'想从这儿过？先把买路财留下！',
      nextLabel: '下一步 ▸',
      autoAdvanceMs: autoNextMs,
      hud: {
        duelHeader: true,
        enemy: true,
        title: raiderVoice?'海上遭遇战 · '+encounterRival:'东海遭遇战 · 赤旗拦截',
        leftName: '镇海号',
        rightName: encounterRival,
        leftHp: 100,
        rightHp: 100,
      },
    },
  ];
  const reefDialogueLines = () => [
    {
      speaker: '瞭望手',
      portrait: 'watch',
      side: 'left',
      storm: true,
      text: '船侧有东西。是鲨鱼！',
      nextLabel: '下一步 ▸',
      autoAdvanceMs: autoNextMs,
      hud: {
        variant: 'storm-watch',
        badge: '白礁暗夜',
        storm: true,
        title: '舷侧不明巨影 · 巨浪雷雨',
        singleHp: 100,
      },
    },
    {
      speaker: '船长',
      portrait: 'captain',
      side: 'left',
      storm: true,
      ember: true,
      text: '稳住！……开火！',
      nextLabel: '开火迎战 ▸',
      autoAdvanceMs: autoNextMs,
      hud: {
        variant: 'storm-fire',
        badge: '雷雨迎鲨 · 镇海号',
        storm: true,
        singleHp: 100,
        meta: '狂风 · 巨浪',
      },
    },
  ];

  const duelDebug = duel && qs.has('debug') ? { state: duel.state, rival: rival.st, fleet:foeFleet?.ships.map(s=>s.hull),
    poses,render: null, get boardingGate(){return duel.canBoard(poses);},
    meshes:combatShips.map(s=>({vertices:s.assets.mesh.vCount,parts:s.assets.drawParts.length,bounds:Array.from(s.assets.mesh.bbox)})) } : null;
  if (qs.has('debug')) window.fuchuan = { ship: ship.st, orbit, storm, cam, weather: P, duel: duelDebug, reef:reef?.debug,
    companions:companions.map(({vessel,type})=>({type,state:vessel.st})), dialogue: dialogueCtrl };
  else {
    window.fuchuan = window.fuchuan || {};
    window.fuchuan.dialogue = dialogueCtrl;
  }

  const dialogueParam = qs.get('dialogue');
  if (dialogueParam === 'encounter' || (campaign && (!foeFleet || raiderVoice) && dialogueParam !== '0')) {
    dialogueCtrl.start(encounterDialogueLines());
  } else if (!trialGuardian&&(dialogueParam === 'reef' || (reefEncounterToken && dialogueParam !== '0'))) {
    dialogueCtrl.start(reefDialogueLines());
  }
  const launchFrom = (id,x,y,z,index) => {
    const vessel=combatShips[id];
    const hull=id?(foeFleet?.ships[id-1].hull??enemyType):playerType;
    const mounts=campaignEdition&&hull==='zhenhai'&&typeof ORNAMENT_SOCKETS!=='undefined'?ORNAMENT_SOCKETS?.salvo:null;
    const nozzle=mounts?.[(x>0?3:0)+1-index];
    return vessel.toWorld(...(nozzle||[x,y,z]),[0,0,0]);
  };
  function updateWeather(dt) {
    if (!('windSpeed' in CALM)) for (const k in STORM) CALM[k] = P[k];
    const before = storm.t;
    storm.t += Math.sign(storm.target - storm.t) * Math.min(Math.abs(storm.target - storm.t), dt / 8);
    if (storm.t === before && !(storm.t === 1 && frameIndex <= 1)) return;
    const e = storm.t * storm.t * (3 - 2 * storm.t);
    for (const k in STORM) P[k] = CALM[k] + (STORM[k] - CALM[k]) * e;
    needSpectrum = true;
    needLUT = true;
    envFull = 1;
  }

  const camTarget = [0, 0, 0];
  let camFollowYaw = ship.st.yaw;
  function stepTrauma(dt) {
    if (reduceDeckMotion.matches) { trauma = 0; return [0, 0]; }
    if (trauma <= 0) return [0, 0];
    trauma = Math.max(0, trauma - dt * 1.48);
    traumaTime += dt * 32;
    const s = trauma * trauma;
    const ny = 0.6 * Math.sin(traumaTime * 1.13) + 0.4 * Math.sin(traumaTime * 2.27 + 1.4);
    const np = 0.6 * Math.sin(traumaTime * 1.41 + 0.7) + 0.4 * Math.sin(traumaTime * 2.71 + 2.3);
    return [ny * s, np * s];
  }
  let camLift = 0;
  const eyeW = [0, 0, 0];
  function updateHelmCamera(dt) {
    const st = ship.st, e = ship.crewEye;
    // eyes: just in front of his face; helm: over his shoulder, a little above and behind
    // (eyes a little higher than his, so the top spoke of the wheel is not right in the face)
    if (orbit.view === 2) ship.toWorld(e[0], e[1] + 0.25, e[2] + 0.3, eyeW);
    else ship.toWorld(e[0] + 0.55, e[1] + 0.55, e[2] + 2.3, eyeW);
    cam.x = eyeW[0]; cam.y = eyeW[1]; cam.z = eyeW[2];
    const [sy, sp] = stepTrauma(dt);
    cam.yaw = st.yaw + viewLook.yaw + sy * 0.015;
    cam.pitch = viewLook.pitch + (orbit.view === 2 ? -0.32 : -0.16) + st.tiltX * 0.6 + sp * 0.016;
  }
  const reefEye=[0,0,0], reefLook=[0,0,0];
  function updateReefFilmCamera(dt) {
    const st=ship.st,t=reef.elapsed,swelling=Math.max(0,Math.min(1,(t-1.1)/3.05));
    const reveal=swelling*swelling*(3-2*swelling);
    // Begin close to the stern, then slide out over the encounter side to reveal both subjects.
    // Camera height is kept relative to the probed water surface instead of a fixed sky-high orbit.
    const shoulder=-7-20*reveal, aft=16+17*reveal, goalHeight=4.7-.95*reveal;
    const sideFollow=-4-8.4*reveal, lookLead=-6+3*reveal;
    const c=Math.cos(st.yaw),d=Math.sin(st.yaw);
    reefEye[0]=st.x+shoulder*c-aft*d;
    reefEye[1]=Math.max(waterH+1.10,goalHeight+st.heave*.28);
    reefEye[2]=st.z+shoulder*d+aft*c;
    reefLook[0]=st.x+sideFollow*c-lookLead*d;
    reefLook[1]=2.8+1.05*reveal+st.heave*.44;
    reefLook[2]=st.z+sideFollow*d+lookLead*c;
    const blend=t<.12?1:1-Math.exp(-5.8*dt);
    cam.x+=(reefEye[0]-cam.x)*blend;cam.y+=(reefEye[1]-cam.y)*blend;cam.z+=(reefEye[2]-cam.z)*blend;
    cam.y=Math.max(cam.y,waterH+.93);
    const dx=reefLook[0]-cam.x,dy=reefLook[1]-cam.y,dz=reefLook[2]-cam.z;
    const [sy,sp]=stepTrauma(dt);
    cam.yaw=Math.atan2(dx,-dz)+sy*.012;cam.pitch=Math.atan2(dy,Math.hypot(dx,dz))+sp*.013;
  }
  function updateChaseCamera(dt) {
    if (orbit.view !== 0) { updateHelmCamera(dt); return; }
    const st = ship.st;
    const battle=duel?.state, wreck=battle?.finish==='sink'?battle.ships[battle.lastSunk??1-battle.winner]:null;
    const settlement=campaignEdition&&wreck&&!reduceDeckMotion.matches?Math.min(1,wreck.sink*2.25):0;
    const sweep=settlement*settlement*(3-2*settlement);
    // Smooth critically-damped yaw follow so turning visibly carves the bow without shaking on keypresses.
    if (reduceDeckMotion.matches) {
      camFollowYaw = st.yaw;
    } else {
      const yawErr = Math.atan2(Math.sin(st.yaw - camFollowYaw), Math.cos(st.yaw - camFollowYaw));
      camFollowYaw += yawErr * (1 - Math.exp(-4.6 * dt));
      const clampedErr = Math.atan2(Math.sin(st.yaw - camFollowYaw), Math.cos(st.yaw - camFollowYaw));
      if (Math.abs(clampedErr) > 0.148) camFollowYaw = st.yaw - Math.sign(clampedErr) * 0.148;
    }
    const [syTrauma, spTrauma] = stepTrauma(dt);
    // Leave horizontal room for the monster on a phone, without reframing the
    // original White Reef shark, desktop fights, or authored camera overrides.
    const portraitReef=trialGuardian&&!qs.has('orbit') ? Math.max(0,.95-W/H) : 0;
    cam.yaw = camFollowYaw + orbit.yaw - .24*sweep + syTrauma * 0.022;
    cam.pitch = orbit.pitch*(1-.48*sweep) - .13*portraitReef + spTrauma * 0.024;
    // look at a point above the deck; follow the heave only partly so the view stays calm
    ship.toWorld(reef ? -9.5-17*portraitReef : 0, 0, st.midZ, camTarget);
    if (duo && duelEnabled) {
      const escort=companionShips[0].st;
      camTarget[0]=(camTarget[0]*3+escort.x+rival.st.x)/5;
      camTarget[2]=(camTarget[2]*3+escort.z+rival.st.z)/5;
    }
    if(foeFleet&&battle.winner===null&&battle.time<10){
      const mix=.37*Math.min(1,(10-battle.time)/3);
      let x=0,z=0,n=0;
      for(const [i,vessel] of rivalShips.entries())if(battle.ships[i+1].hp){x+=vessel.st.x;z+=vessel.st.z;n++;}
      if(n){camTarget[0]+=(x/n-camTarget[0])*mix;camTarget[2]+=(z/n-camTarget[2])*mix;}
    }
    if(sweep&&battle.winner===0){
      const sunk=combatShips[battle.lastSunk??1].st;
      camTarget[0]+=(sunk.x-camTarget[0])*.58*sweep;
      camTarget[2]+=(sunk.z-camTarget[2])*.58*sweep;
    }
    camLift += (camTarget[1] * 0.5 - camLift) * Math.min(1, dt * 2);
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const ty = (duel ? 10-5*sweep : 13) + camLift;
    const speedPull = reduceDeckMotion.matches ? 0 : Math.min(1, st.speed / 6) * 2.2;
    const distance = orbit.dist*(1-.22*sweep) + speedPull + portraitReef*78 + (duel ? Math.max(0, 1.15 - W/H) * 49 : 0);
    cam.x = camTarget[0] - cp * sy * distance;
    cam.y = ty - sp * distance;
    cam.z = camTarget[2] + cp * cy * distance;
    if (cam.y < waterH + 1.2) {
      // camera pushed up by the sea: tilt down so the ship stays in frame
      cam.y = waterH + 1.2;
      cam.pitch = Math.atan2(ty - cam.y, Math.hypot(cam.x - camTarget[0], cam.z - camTarget[2]));
    }
  }

  function updateCamera(dt) {
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    let mx = 0, my = 0, mz = 0;
    const fwd = (keys.KeyW ? 1 : 0) - (keys.KeyS ? 1 : 0);
    const str = (keys.KeyD ? 1 : 0) - (keys.KeyA ? 1 : 0);
    const up = (keys.KeyE || keys.Space ? 1 : 0) - (keys.KeyQ || keys.KeyC ? 1 : 0);
    mx += fwd * cp * sy + str * cy;
    my += fwd * sp + up;
    mz += -fwd * cp * cy + str * sy;
    const boost = keys.ShiftLeft || keys.ShiftRight ? 5 : 1;
    const v = cam.speed * boost * dt;
    cam.x += mx * v; cam.y += my * v; cam.z += mz * v;
    cam.y = Math.max(1.0, Math.min(3000, cam.y));
    // keep clear of the actual (displaced) water surface under the camera
    if (cam.y < waterH + 0.9) cam.y += (waterH + 0.9 - cam.y) * Math.min(1, dt * 12);
  }

  // --------------------------------------------------------------------------------------
  // CDLOD node selection (CPU, allocation free)
  // --------------------------------------------------------------------------------------
  const ranges = new Float64Array(LODS);
  for (let l = 0; l < LODS; l++) ranges[l] = R0 * Math.pow(2, l);
  const planes = new Float64Array(16);
  const HB = reefFilm ? 9 : 4.0;   // vertical bound of displaced surface
  const XB = 4.0;   // horizontal displacement margin for culling
  let nodeCount = 0, ccx = 0, ccy = 0, ccz = 0;

  function sphereHit(x0, z0, size, r) {
    const dx = Math.max(x0 - ccx, 0, ccx - (x0 + size));
    const dz = Math.max(z0 - ccz, 0, ccz - (z0 + size));
    const dy = Math.max(-HB - ccy, 0, ccy - HB);
    return dx * dx + dy * dy + dz * dz <= r * r;
  }
  function inFrustum(x0, z0, size) {
    const minx = x0 - XB - ccx, maxx = x0 + size + XB - ccx;
    const minz = z0 - XB - ccz, maxz = z0 + size + XB - ccz;
    const miny = -HB - ccy, maxy = HB - ccy;
    for (let p = 0; p < 16; p += 4) {
      const a = planes[p], b = planes[p + 1], c = planes[p + 2], d = planes[p + 3];
      const px = a > 0 ? maxx : minx, py = b > 0 ? maxy : miny, pz = c > 0 ? maxz : minz;
      if (a * px + b * py + c * pz + d < 0) return false;
    }
    return true;
  }
  function addNode(x0, z0, size, lod) {
    if (nodeCount >= MAX_NODES) return;
    const o = nodeCount * 4;
    instData[o] = x0; instData[o + 1] = z0; instData[o + 2] = size; instData[o + 3] = lod;
    nodeCount++;
  }
  function selectNode(x0, z0, size, lod) {
    if (!sphereHit(x0, z0, size, ranges[lod])) return false;
    if (!sphereHit(x0, z0, size, MAX_DIST) || !inFrustum(x0, z0, size)) return true;
    if (lod === 0 || !sphereHit(x0, z0, size, ranges[lod - 1])) { addNode(x0, z0, size, lod); return true; }
    const h = size * 0.5;
    for (let i = 0; i < 4; i++) {
      const nx = x0 + (i & 1) * h, nz = z0 + (i >> 1) * h;
      if (!selectNode(nx, nz, h, lod - 1)) {
        if (sphereHit(nx, nz, h, MAX_DIST) && inFrustum(nx, nz, h)) addNode(nx, nz, h, lod - 1);
      }
    }
    return true;
  }
  function selectAll() {
    nodeCount = 0;
    ccx = cam.x; ccy = cam.y; ccz = cam.z;
    // side planes from the camera-relative view-projection (rows 3±0, 3±1)
    const m = viewProj;
    for (let i = 0; i < 4; i++) {
      const r = i >> 1, s = (i & 1) ? -1 : 1;
      planes[i * 4] = m[3] + s * m[r];
      planes[i * 4 + 1] = m[7] + s * m[4 + r];
      planes[i * 4 + 2] = m[11] + s * m[8 + r];
      planes[i * 4 + 3] = m[15] + s * m[12 + r];
    }
    const top = LODS - 1;
    const ts = LEAF * Math.pow(2, top);
    const x0 = Math.floor((ccx - MAX_DIST) / ts), x1 = Math.floor((ccx + MAX_DIST) / ts);
    const z0 = Math.floor((ccz - MAX_DIST) / ts), z1 = Math.floor((ccz + MAX_DIST) / ts);
    for (let zi = z0; zi <= z1; zi++) {
      for (let xi = x0; xi <= x1; xi++) selectNode(xi * ts, zi * ts, ts, top);
    }
  }

  // --------------------------------------------------------------------------------------
  // Per-frame uniforms
  // --------------------------------------------------------------------------------------
  let simTime = Number(qs.get('t')) || 0;
  let frameIndex = 0;

  function writeFrame(time) {
    const aspect = W / H;
    const tanY = Math.tan(cam.fovY * 0.5), tanX = tanY * aspect;
    const near = 0.05;
    proj.fill(0);
    proj[0] = 1 / tanX; proj[5] = 1 / tanY; proj[11] = -1; proj[14] = near;
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const fx = cp * sy, fy = sp, fz = -cp * cy;            // forward
    const rx = cy, ry = 0, rz = sy;                          // right
    const ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx; // up = right x fwd
    view.fill(0);
    view[0] = rx; view[4] = ry; view[8] = rz;
    view[1] = ux; view[5] = uy; view[9] = uz;
    view[2] = -fx; view[6] = -fy; view[10] = -fz;
    view[15] = 1;
    mat4Mul(viewProj, proj, view);
    const f = frameF;
    f.set(viewProj, 0);
    f[16] = cam.x; f[17] = cam.y; f[18] = cam.z; f[19] = time;
    f[20] = rx * tanX; f[21] = ry * tanX; f[22] = rz * tanX; f[23] = 0;
    f[24] = ux * tanY; f[25] = uy * tanY; f[26] = uz * tanY; f[27] = reef ? (reefFilm?3:1)+reef.flash : 0;
    f[28] = fx; f[29] = fy; f[30] = fz; f[31] = 0;
    const se = P.sunElev * D2R, sa = P.sunAzim * D2R;
    f[32] = Math.sin(sa) * Math.cos(se); f[33] = Math.sin(se); f[34] = -Math.cos(sa) * Math.cos(se); f[35] = 14.0;
    f[36] = W; f[37] = H; f[38] = 1 / W; f[39] = 1 / H;
    for (let c = 0; c < C; c++) { f[40 + c] = CASC_L[c]; f[48 + c] = 1 / CASC_L[c]; }
    f[56] = Math.cos(P.windDir * D2R); f[57] = Math.sin(P.windDir * D2R); f[58] = P.windSpeed;
    f[64] = R0; f[65] = GRID; f[66] = FOAM_LEVEL_SIZE[0]; f[67] = FOAM_LEVEL_SIZE[1];
    f[68] = P.exposure; f[69] = P.bloom; f[70] = frameIndex; f[71] = DBG;
    f[72] = P.haze; f[73] = Math.max(cam.y, 10) * 0.001; f[74] = P.veil; f[75] = 0.9;
    // deep water body scatter colour (greenish coastal water), unresolved slope variance
    f[76] = 0.016 * P.turbidity; f[77] = 0.080 * P.turbidity; f[78] = 0.096 * P.turbidity; f[79] = 0.0024;
    f[80] = 0.035; f[81] = 0.120; f[82] = 0.085; f[83] = 2.6;
    f[84] = 0.36 + 0.12 * P.foam; f[85] = 2.5; f[86] = 1.0; f[87] = 1.0;
    f[88] = (5.802e-3 + 4.40e-3 * P.haze) * 1e-3;
    f[89] = (13.558e-3 + 4.40e-3 * P.haze) * 1e-3;
    f[90] = (33.1e-3 + 4.40e-3 * P.haze) * 1e-3;
    f[91] = 1.1e-4;
    f[92] = 1.5; f[93] = P.clouds; f[94] = 2.2; f[95] = time;
    device.queue.writeBuffer(frameUBO, 0, f);
  }

  // --------------------------------------------------------------------------------------
  // UI
  // --------------------------------------------------------------------------------------
  const panel = document.getElementById('panel');
  function togglePanel() { panel.classList.toggle('hidden'); }
  const head = document.createElement('div');
  head.className = 'panel-head';
  head.textContent = '海况设置';
  panel.appendChild(head);
  const SLIDERS = [
    ['windSpeed', '风速 (m/s)', 2, 20, 0.1, 'spec', '风况'],
    ['windDir', '风向 (deg)', 0, 360, 1, 'spec'],
    ['fetchKm', '风区 (km)', 5, 800, 1, 'spec'],
    ['swellHs', '浪高 (m)', 0, 4, 0.05, 'spec', '海浪'],
    ['swellLength', '波长 (m)', 30, 300, 1, 'spec'],
    ['swellDir', '浪向 (deg)', 0, 360, 1, 'spec'],
    ['choppy', '碎波度', 0, 1.6, 0.01, 'spec'],
    ['turbidity', '水体浑浊', 0.2, 3, 0.01, ''],
    ['foam', '泡沫', 0, 3, 0.01, ''],
    ['sunElev', '日高度 (deg)', -2, 60, 0.1, '', '天空'],
    ['sunAzim', '日方位 (deg)', -180, 180, 0.5, ''],
    ['haze', '雾霾', 0.5, 15, 0.1, 'lut'],
    ['clouds', '云量', 0, 1, 0.01, ''],
    ['veil', '云幕', 0, 1, 0.01, ''],
    ['exposure', '曝光', 0.1, 4, 0.01, ''],
    ['bloom', '云光晕', 0, 0.3, 0.001, ''],
  ];
  for (const [key, label, min, max, step, kind, group] of SLIDERS) {
    if (group) {
      const g = document.createElement('div');
      g.className = 'panel-group';
      g.textContent = group;
      panel.appendChild(g);
    }
    const row = document.createElement('label');
    const name = document.createElement('span'); name.textContent = label;
    const val = document.createElement('output'); val.textContent = String(P[key]);
    const inp = document.createElement('input');
    Object.assign(inp, { type: 'range', min, max, step, value: P[key] });
    inp.addEventListener('input', () => {
      P[key] = Number(inp.value); val.textContent = inp.value;
      if (kind === 'spec') needSpectrum = true;
      if (kind === 'lut') needLUT = true;
      envFull = 2;
    });
    row.append(name, inp, val);
    panel.appendChild(row);
  }
  if (reefTrial || qs.get('ui') === '0') {
    document.getElementById('hud').style.display = 'none';
    document.getElementById('nav').style.display = 'none';
    panel.classList.add('hidden');
  }
  for (const k of Object.keys(P)) if (qs.has(k)) P[k] = Number(qs.get(k));

  const hudFps = document.getElementById('fps');
  const hudNav = document.getElementById('nav');
  const hudSpeed = hudNav.querySelector('.spd');
  const hudHeading = hudNav.querySelector('.hdg');
  const hudWind = hudNav.querySelector('.wind');
  const hudWindMode = hudWind.querySelector('.wind-mode');
  const windLabels = { calm: '微风', head: '迎风失速', close: '斜迎风', beam: '侧风', broad: '斜顺风', tail: '顺风' };
  const noShipKeys = Object.freeze({});
  const sailBar = document.getElementById('sailbar');
  const rudderBar = document.getElementById('rudderbar');
  let lastHudSpd = '', lastHudHdg = '', lastHudSail = '', lastHudRud = '', lastHudWindMode = '', lastHudWindDeg = '';

  // --------------------------------------------------------------------------------------
  // Frame
  // --------------------------------------------------------------------------------------
  const submitList = [null];
  const shotName = qs.get('shot');
  const shotFrames = Number(qs.get('frames')) || 240;
  const shotSeq = Number(qs.get('seq')) || 1;
  let shotIdx = 0;
  const fixedDt = shotName ? 1 / 60 : 0;
  let last = performance.now();
  let fpsAcc = 0, fpsN = 0, fpsT = 0;
  let shooting = false;

  // Lower the resolution while the GPU cannot keep ~60 fps; raise it again when there is
  // clear headroom. Steps are coarse and rare, since every change reallocates targets.
  let scaleCalm = 0, scaleBusy = 0;
  function adaptScale(fps) {
    if (fixedScale || shotName || Number(qs.get('w'))) return;
    const busy = hasTS ? gpuMs : 1000 / fps;
    const max = 1;
    if ((fps < 52 || busy > 15.5) && renderScale > 0.4) {
      // two slow half-second windows in a row, so a single hiccup does not count
      if (++scaleBusy >= 2) { renderScale = Math.max(0.4, renderScale * 0.85); scaleBusy = 0; }
      scaleCalm = 0;
    } else if (busy < 9.5 && fps > 57 && renderScale < max) {
      if (++scaleCalm >= 4) { renderScale = Math.min(max, renderScale * 1.12); scaleCalm = 0; }
      scaleBusy = 0;
    } else { scaleCalm = 0; scaleBusy = 0; }
  }

  function encodeSim(cp) {
    cp.setPipeline(evolvePipe);
    cp.setBindGroup(0, bgEvolve);
    cp.dispatchWorkgroups(N / 16, N / 16, C);
    cp.setPipeline(rowsPipe);
    cp.setBindGroup(0, bgRows);
    cp.dispatchWorkgroups(N, 1, C);
    cp.setPipeline(colsPipe);
    cp.setBindGroup(0, bgCols);
    cp.dispatchWorkgroups(N, 1, C);
    cp.setPipeline(simMipPipe);
    for (let m = 1; m < SIM_MIP_COUNT; m++) {
      const s = N >> m;
      cp.setBindGroup(0, bgSimMips[m - 1]);
      cp.dispatchWorkgroups(Math.ceil(s / 8), Math.ceil(s / 8), C);
    }
    // foam clipmaps
    foamCur = 1 - foamCur;
    cp.setPipeline(foamUpdPipe);
    cp.setBindGroup(0, bgFoamUpd[foamCur]);
    cp.dispatchWorkgroups(FOAM_RES / 8, FOAM_RES / 8, 2);
    cp.setPipeline(arr16MipPipe);
    const fm = bgFoamMips[foamCur];
    for (let m = 1; m < FOAMW_MIPS; m++) {
      const s = Math.max(1, FOAM_RES >> m);
      cp.setBindGroup(0, fm[m - 1]);
      cp.dispatchWorkgroups(Math.ceil(s / 8), Math.ceil(s / 8), 2);
    }
  }

  function writeFoamUniforms(dt) {
    for (let l = 0; l < 2; l++) {
      const ts = FOAM_LEVEL_SIZE[l] / FOAM_RES;
      const cx = Math.floor(cam.x / ts), cz = Math.floor(cam.z / ts);
      foamUI[l * 4] = cx; foamUI[l * 4 + 1] = cz;
      // first frame: pretend the previous window was far away so everything is reset
      foamUI[l * 4 + 2] = foamFirst ? cx + 100000 : foamSnap[l * 2];
      foamUI[l * 4 + 3] = foamFirst ? cz + 100000 : foamSnap[l * 2 + 1];
      foamSnap[l * 2] = cx; foamSnap[l * 2 + 1] = cz;
      foamUF[8 + l] = ts;
    }
    foamFirst = false;
    foamUF[10] = dt; foamUF[11] = 0.22;          // decay 1/s
    const st = ship.st;
    foamUF[12] = 0.52 + 0.16 * P.foam; foamUF[13] = 2.0; foamUF[14] = 1.0; foamUF[15] = duel?.state.ships[0].sink ? 0 : st.rudder;
    for (let c = 0; c < C; c++) { foamUF[16 + c] = CASC_L[c]; foamUF[24 + c] = 1 / CASC_L[c]; }
    const drift = 0.03 * P.windSpeed;
    foamUF[32] = Math.cos(P.windDir * D2R) * drift; foamUF[33] = Math.sin(P.windDir * D2R) * drift;
    foamUF[36] = st.x; foamUF[37] = st.z; foamUF[38] = Math.sin(st.yaw); foamUF[39] = -Math.cos(st.yaw);
    foamUF[40] = duel?.state.ships[0].sink ? 0 : st.speed;
    foamUF[41] = st.halfLen; foamUF[42] = st.beam; foamUF[43] = st.midZ;
    device.queue.writeBuffer(foamUBO, 0, foamUArr);
  }

  const windFor = i => riggingTrial ? P.windSpeed*(.42+.58*duel.state.ships[i].sailCondition/100) : P.windSpeed;
  function frame(now) {
    if (shooting) return;  // paused while a screenshot is read back
    requestAnimationFrame(frame);
    resize();
    let dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    fpsAcc += dt; fpsN++; fpsT += dt;
    if (fpsT > 0.5) {
      const fps = fpsN / fpsAcc;
      hudFps.textContent = `${fps.toFixed(0)} fps  ${(1000 / fps).toFixed(2)} ms` +
        (hasTS ? `  |  GPU ${gpuMs.toFixed(2)} ms` : '') + `  |  ${nodeCount} nodes  ${W}x${H}`;
      adaptScale(fps);
      fpsAcc = 0; fpsN = 0; fpsT = 0;
    }
    if (fixedDt) dt = fixedDt;
    updateWeather(dt);
    // A player reading the intro cannot operate the HUD; keep combat and exposure timers still.
    const playDt=dialogueCtrl.active&&!reefFilm?0:dt;
    const moored=Boolean(duel?.state.boarding);
    if (playDt && duel && duel.state.winner === null && !moored) {
      for(let i=0;i<combatShips.length;i++)for(let j=i+1;j<combatShips.length;j++){
        if(!duel.state.ships[i].hp||!duel.state.ships[j].hp)continue;
        const separation=duelSeparation(poses[i],poses[j]);
        if(separation){combatShips[i].offset(-separation[0],-separation[1]);combatShips[j].offset(...separation);}
      }
    }
    ship.update(playDt, orbit.freeCam || duel?.state.winner != null || moored ? noShipKeys : keys, P.windDir, windFor(0),
      moored?{trim:-1,helm:0,moored:true}:null);
    for (const {vessel,right,aft} of companions) {
      const lead=ship.st, follower=vessel.st;
      const cos=Math.cos(lead.yaw),sin=Math.sin(lead.yaw);
      const targetX=lead.x+cos*right-sin*aft,targetZ=lead.z+sin*right+cos*aft;
      const headingError=Math.atan2(Math.sin(lead.yaw-follower.yaw),Math.cos(lead.yaw-follower.yaw));
      const response=1-Math.exp(-1.35*playDt);
      vessel.offset((targetX-follower.x)*response,(targetZ-follower.z)*response);
      vessel.update(playDt,noShipKeys,P.windDir,P.windSpeed,{trim:Math.max(-1,Math.min(1,2*(lead.sail-follower.sail))),helm:Math.max(-1,Math.min(1,3*headingError))});
    }
    reef?.update(playDt,ship);
    if (duel && playDt) {
      const battle = duel.state;
      for(let i=1;i<combatShips.length;i++){
        const foe=combatShips[i],state=battle.ships[i];
        const weakened=boardingEnabled&&state.sailCondition<=boardingSailLimit;
        const ai=moored?{trim:-1,helm:0,moored:true}:state.hp&&battle.winner===null?
          duelPilot(foe.st,ship.st,weakened):{trim:-1,helm:0};
        foe.update(dt,noShipKeys,P.windDir,windFor(i),ai);
        if(state.hp&&battle.winner===null&&battle.time>2.6+(i-1)*1.65&&!boardingPractice&&
          !(weakened&&duelAim(foe.st,ship.st).range<22)&&state.reload===0)fireBroadside(i);
      }
      if (requestedShot && !orbit.freeCam) fireBroadside(0);
      requestedShot = false;
      if (battle.winner === null && !orbit.freeCam && broadsideAssist && battle.ships[0].reload===0&&duelEnemyAim(battle,poses)?.status==='ready')fireBroadside(0);
      if (battle.escort && battle.stats.salvos[0]>0 && battle.time>escortVolleyAt && battle.escort.reload===0 && !moored) {
        const escort=companions[0].vessel;
        if (duel.fireEscort(poses,escort.st,(_id,x,y,z)=>escort.toWorld(x,y,z,[0,0,0]))==='fire') {
          combatSfx?.cue('fire',.72);
          escortKickUntil=battle.time+.36;
          escortVolleyAt=battle.time+1.2;
        }
      }
      const previousFeedback=battle.feedback, previousFinish=battle.finish;
      duel.advance(dt, poses);
      if(battle.feedback!==previousFeedback){
        const hit=battle.feedback?.code;
        if(hit==='hit'||hit==='sail-hit'){
          combatSfx?.cue(hit==='hit'?'hull':'sail',battle.feedback.from ? .66 : 1);
          if(battle.feedback.from>0){addTrauma(hit==='hit'?.46:.28);triggerDuelFlash('damage');}
          else addTrauma(hit==='hit'?.22:.18);
        }
        if(hit==='splash')combatSfx?.cue('splash',battle.feedback.from ? .52 : .85);
        if(hit==='board-repelled'){combatSfx?.cue('retreat');addTrauma(.32);triggerDuelFlash('damage');}
      }
      if(previousFinish!==battle.finish&&battle.finish==='sink'){combatSfx?.cue('sink');addTrauma(.72);}
      for(const [i,vessel] of combatShips.entries())if(battle.ships[i].sink)vessel.setSinking(battle.ships[i].sink);
    }
    cam.fovY=horizonFov;
    if(orbit.freeCam)updateCamera(dt);
    else if(reefFilm&&!qs.has('orbit')&&orbit.view===0)updateReefFilmCamera(dt);
    else updateChaseCamera(dt);
    {
      const st = ship.st;
      const deg = Math.round(st.yaw / D2R);
      const spdStr = (st.speed * 1.944).toFixed(1);
      const hdgStr = String(((deg % 360) + 360) % 360).padStart(3, '0') + '°';
      const sailStr = (st.sail * 100).toFixed(0) + '%';
      const windDegStr = Math.round(st.windFrom / D2R) + 'deg';
      if (spdStr !== lastHudSpd) { hudSpeed.textContent = spdStr; lastHudSpd = spdStr; }
      if (hdgStr !== lastHudHdg) { hudHeading.textContent = hdgStr; lastHudHdg = hdgStr; }
      if (sailStr !== lastHudSail) { sailBar.style.width = sailStr; lastHudSail = sailStr; }
      if (rudderBar) {
        const rudPct = Math.round(Math.abs(st.rudder) * 50);
        const rudKey = (st.rudder < 0 ? 'L' : 'R') + rudPct;
        if (rudKey !== lastHudRud) {
          rudderBar.style.width = rudPct + '%';
          rudderBar.style.left = st.rudder < 0 ? (50 - rudPct) + '%' : '50%';
          lastHudRud = rudKey;
        }
      }
      if (st.windMode !== lastHudWindMode) {
        hudWind.dataset.mode = st.windMode;
        hudWindMode.textContent = windLabels[st.windMode];
        lastHudWindMode = st.windMode;
      }
      if (windDegStr !== lastHudWindDeg) {
        hudWind.style.setProperty('--wind-from', windDegStr);
        lastHudWindDeg = windDegStr;
      }
    }
    simTime += dt;
    if (simTime > LOOP) simTime -= LOOP;
    frameIndex++;

    writeFrame(simTime);
    const sunDir = frameF.subarray(32, 35);
    const breath = zhenhai ? Math.max(0, breathUntil - duel.state.time) : 0;
    ship.writeUniforms(cam, sunDir, simTime, !orbit.freeCam && orbit.view === 2, duel?.state.ships[0].hit, zhenhai ? recoilAt(0) : 0, Math.min(1, breath * 5),riggingTrial?1-duel.state.ships[0].sailCondition/100:0);
    for (const {vessel} of companions) {
      const kick=duel?Math.max(0,escortKickUntil-duel.state.time)/.36:0;
      vessel.writeUniforms(cam,sunDir,simTime,false,0,Math.sin(kick*Math.PI)*.72);
    }
    if (duel) {
      for(const [index,vessel] of rivalShips.entries()){
        const i=index+1,state=duel.state.ships[i];
        vessel.writeUniforms(cam,sunDir,simTime,false,state.hit,zhenhai?recoilAt(i):0,0,riggingTrial?1-state.sailCondition/100:0);
      }
      duelEffects.update(duel.state, breath, ship, sockets?.mouth);
      deckHud?.sync(duel.state,duel.canBoard(poses),orbit.freeCam,broadsideAssist&&shotMode==='hull');
      duelView.update(duel.state, orbit, cam, viewProj, canvas);
    }
    writeSimStatic();
    simF[52] = simTime; simF[53] = dt;
    device.queue.writeBuffer(simUBO, 0, simF);
    writeFoamUniforms(dt);
    selectAll();
    if (nodeCount) device.queue.writeBuffer(instBuf, 0, instData, 0, nodeCount * 4);

    const enc = device.createCommandEncoder();
    const cp = enc.beginComputePass(computeDesc);
    if (needSpectrum) {
      cp.setPipeline(initPipe);
      cp.setBindGroup(0, bgInit);
      cp.dispatchWorkgroups(N / 16, N / 16, C);
      needSpectrum = false;
    }
    if (needLUT) {
      atmoF[0] = P.haze;
      device.queue.writeBuffer(atmoUBO, 0, atmoF);
      cp.setPipeline(transPipe);
      cp.setBindGroup(0, bgTrans);
      cp.dispatchWorkgroups(256 / 8, 64 / 8);
      cp.setPipeline(msPipe);
      cp.setBindGroup(0, bgMS);
      cp.dispatchWorkgroups(32 / 8, 32 / 8);
      needLUT = false;
    }
    encodeSim(cp);
    ship.encodeCompute(cp);
    for(const vessel of rivalShips)vessel.encodeCompute(cp);
    for (const {vessel} of companions) vessel.encodeCompute(cp);
    cp.setPipeline(probePipe);
    cp.setBindGroup(0, bgProbe);
    cp.dispatchWorkgroups(1);
    cp.setPipeline(skyViewPipe);
    cp.setBindGroup(0, bgSkyView);
    cp.dispatchWorkgroups(Math.ceil(SKY_W / 8), Math.ceil(SKY_H / 8));
    cp.setPipeline(sunVisPipe);
    cp.setBindGroup(0, bgSunVis);
    cp.dispatchWorkgroups(1);
    cp.setPipeline(envPipe);
    cp.setBindGroup(0, bgEnv);
    // one cube face per frame (all six on start-up / after parameter changes)
    cp.dispatchWorkgroups(ENV_SIZE / 8, ENV_SIZE / 8, envFull > 0 ? 6 : 1);
    if (envFull > 0) envFull--;
    cp.setPipeline(cubeMipPipe);
    for (let m = 1; m < ENV_MIPS; m++) {
      const s = Math.max(1, ENV_SIZE >> m);
      cp.setBindGroup(0, bgCubeMips[m - 1]);
      cp.dispatchWorkgroups(Math.ceil(s / 8), Math.ceil(s / 8), 6);
    }
    cp.end();
    ship.encodeShadow(enc);
    ship.encodeProbeReadback(enc);
    for(const vessel of rivalShips){vessel.encodeShadow(enc);vessel.encodeProbeReadback(enc);}
    for (const {vessel} of companions) {
      vessel.encodeShadow(enc);
      vessel.encodeProbeReadback(enc);
    }
    ship.encodeReflection(enc, rival, reflectedShips);

    const rp = enc.beginRenderPass(mainPass);
    if (!duel || duel.state.ships[0].sink < 1) ship.draw(rp);
    for(const [index,vessel] of rivalShips.entries())if(duel.state.ships[index+1].sink<1)vessel.draw(rp);
    for (const {vessel} of companions) vessel.draw(rp);
    reef?.draw(rp);
    if (nodeCount) {
      rp.setPipeline(oceanPipe);
      rp.setBindGroup(0, bgOcean[foamCur]);
      rp.setVertexBuffer(0, instBuf);
      rp.setIndexBuffer(idxBuf, 'uint16');
      rp.drawIndexed(GRID * GRID * 6, nodeCount);
    }
    rp.setPipeline(skyPipe);
    rp.setBindGroup(0, bgSky);
    rp.draw(3);
    duelEffects?.draw(rp);
    reef?.drawSpray(rp);
    rp.end();
    if (duelDebug) duelDebug.render = {
      frame: frameIndex, texturedCrew:false, models: duel.state.ships.filter(s => s.sink < 1).length,
      effects: duelEffects.count(), recoil: zhenhai ? [recoilAt(0), recoilAt(1)] : null, breath, mouth: breath ? ship.toWorld(...sockets.mouth, [0, 0, 0]) : null, inView: duelView.inView.slice(),
    };

    for (let m = 0; m < BLOOM_LEVELS; m++) {
      const p = enc.beginRenderPass(downPasses[m]);
      p.setPipeline(downPipe);
      p.setBindGroup(0, downBGs[m]);
      p.draw(3);
      p.end();
    }
    for (let i = 0; i < upPasses.length; i++) {
      const p = enc.beginRenderPass(upPasses[i]);
      p.setPipeline(upPipe);
      p.setBindGroup(0, upBGs[i]);
      p.draw(3);
      p.end();
    }

    compData[0] = reef ? P.exposure*(1+reef.flash*1.4) : P.exposure; compData[1] = P.bloom; compData[2] = frameIndex % 64; compData[3] = 0.10;
    compData[4] = 1.05; compData[5] = 1.06; compData[6] = -0.19; compData[7] = 0;
    device.queue.writeBuffer(compUBO, 0, compData);
    const swapTex = ctx.getCurrentTexture();
    compPass.colorAttachments[0].view = swapTex.createView();
    const pc = enc.beginRenderPass(compPass);
    pc.setPipeline(compPipe);
    pc.setBindGroup(0, bgComp);
    pc.draw(3);
    pc.end();

    let doProbe = false;
    if (!probePending && (frameIndex & 7) === 0) {
      enc.copyBufferToBuffer(probeOut, 0, probeRead, 0, 16);
      doProbe = true;
    }
    let doTs = false;
    if (hasTS && !tsPending && (frameIndex & 7) === 0) {
      enc.resolveQuerySet(tsQuery, 0, 2, tsResolve, 0);
      enc.copyBufferToBuffer(tsResolve, 0, tsRead, 0, 16);
      doTs = true;
    }
    let readBuf = null;
    if (shotName && shotIdx < shotSeq && frameIndex >= shotFrames + shotIdx) {
      shooting = true;
      const bpr = Math.ceil(W * 4 / 256) * 256;
      readBuf = device.createBuffer({ size: bpr * H, usage: GU.MAP_READ | GU.COPY_DST });
      enc.copyTextureToBuffer({ texture: swapTex }, { buffer: readBuf, bytesPerRow: bpr }, [W, H]);
      saveShot(readBuf, bpr);
    }
    submitList[0] = enc.finish();
    device.queue.submit(submitList);
    ship.afterSubmit();
    for(const vessel of rivalShips)vessel.afterSubmit();
    for (const {vessel} of companions) vessel.afterSubmit();
    if (doProbe) { probePending = true; probeRead.mapAsync(GPUMapMode.READ).then(onProbe, onProbeFail); }
    if (doTs) { tsPending = true; tsRead.mapAsync(GPUMapMode.READ).then(onTsMapped, onTsFail); }
    if (readBuf) saveShot(readBuf, Math.ceil(W * 4 / 256) * 256, true);
  }

  async function saveShot(buf, bpr, go) {
    if (!go) return;
    await buf.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(buf.getMappedRange());
    const img = new ImageData(W, H);
    const bgra = swapFormat === 'bgra8unorm';
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const s = y * bpr + x * 4, d = (y * W + x) * 4;
        img.data[d] = src[s + (bgra ? 2 : 0)];
        img.data[d + 1] = src[s + 1];
        img.data[d + 2] = src[s + (bgra ? 0 : 2)];
        img.data[d + 3] = 255;
      }
    }
    buf.unmap();
    const oc = new OffscreenCanvas(W, H);
    oc.getContext('2d').putImageData(img, 0, 0);
    const blob = await oc.convertToBlob({ type: 'image/png' });
    const nm = shotSeq > 1 ? shotName.replace('.png', `_${shotIdx}.png`) : shotName;
    await fetch('/__shot?name=' + encodeURIComponent(nm), { method: 'POST', body: blob });
    log('shot saved ' + nm + ' gpu ' + gpuMs.toFixed(2) + 'ms nodes ' + nodeCount);
    shotIdx++;
    shooting = false;
    if (shotIdx < shotSeq) { requestAnimationFrame(frame); return; }
    if (shotSeq > 1) await fetch('/__shot?name=' + encodeURIComponent(shotName), { method: 'POST', body: blob });
    document.title = 'SHOT DONE';
    if (qs.get('keep') === '1') requestAnimationFrame(frame);
  }

  resize();
  addEventListener('resize', resize);
  requestAnimationFrame(t=>{
    frame(t);
    campaignPost('battle-ready');tellReefParent('battle-ready');
    window.dispatchEvent(new Event('hai-route-graphics-ready'));
  });
}

main().catch((e) => {
  window.dispatchEvent(new Event('hai-route-graphics-error'));
  campaignPost('battle-error');tellReefParent('battle-error');
  log('init failed: ' + (e && e.stack || e));
  // show it instead of hanging on "starting…" (fail() has already filled the panel)
  const el = document.getElementById('err');
  if (el.style.display !== 'block') { el.style.display = 'block'; el.textContent = 'Could not start: ' + (e && e.message || e); }
});
