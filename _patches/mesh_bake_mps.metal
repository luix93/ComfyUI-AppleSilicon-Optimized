#include <metal_stdlib>
using namespace metal;
// Every expression below mirrors one PyTorch MPS op of ComfyUI's torch BVH code:
// products and sums are rounded separately (no FMA) and 3-element sums add left to right.
#pragma clang fp contract(off)

inline float3 ld3(device const float* p, uint i) { return float3(p[3 * i], p[3 * i + 1], p[3 * i + 2]); }
inline float sum3(float3 p) { return (p.x + p.y) + p.z; }
inline float3 cross3(float3 a, float3 b) {
  return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
inline float amax3(float3 v) { return max(max(v.x, v.y), v.z); }
inline float amin3(float3 v) { return min(min(v.x, v.y), v.z); }

// _any_hit_rays_bvh: slab cull + double-sided Moller-Trumbore, early out on the first hit.
// The wavefront version pops one node per ray per pass with the same LIFO stack, so the
// per-ray visit sequence, the stack clamp at max_stack and the result are identical.
kernel void any_hit(
    device const float* orig, device const float* dirs, device const float* tri,
    device const float* nmin, device const float* nmax,
    device const int* left, device const int* right, device const int* order,
    device const float* tmax_ray, device bool* hit,
    constant uint& N, constant int& LEAF, constant float& tmin, constant float& tmax_all,
    constant uint& per_ray, constant int& max_stack,
    uint gid [[thread_position_in_grid]]) {
  if (gid >= N) return;
  const float3 o = ld3(orig, gid), d = ld3(dirs, gid);
  const float3 inv = float3(1.0f) / select(d, float3(1e-20f), abs(d) < float3(1e-20f));
  const float tmx = per_ray != 0u ? tmax_ray[gid] : tmax_all;
  int stack[64];
  int sp = 1;
  stack[0] = 0;
  bool h = false;
  while (sp > 0 && !h) {
    const int node = stack[sp - 1];
    sp -= 1;
    const float3 t1 = (ld3(nmin, node) - o) * inv;
    const float3 t2 = (ld3(nmax, node) - o) * inv;
    const float tnear = amax3(min(t1, t2));
    const float tfar = amin3(max(t1, t2));
    if (!((tfar >= max(tnear, tmin)) && (tnear <= tmx) && (tfar >= tmin))) continue;
    if (node >= LEAF) {
      const uint f = uint(order[node - LEAF]);
      const float3 a = ld3(tri, 3 * f), b = ld3(tri, 3 * f + 1), c = ld3(tri, 3 * f + 2);
      const float3 e1 = b - a, e2 = c - a;
      const float3 p = cross3(d, e2);
      const float det = sum3(e1 * p);
      const float idet = 1.0f / (abs(det) < 1e-20f ? 1e-20f : det);
      const float3 tvec = o - a;
      const float u = sum3(tvec * p) * idet;
      const float3 q = cross3(tvec, e1);
      const float v = sum3(d * q) * idet;
      const float t = sum3(e2 * q) * idet;
      h = (abs(det) > 1e-20f) && (u >= 0.0f) && (v >= 0.0f) && (u + v <= 1.0f) && (t > tmin) && (t < tmx);
    } else {
      const int s0 = sp;
      stack[min(s0, max_stack - 1)] = left[node];
      sp = min(s0 + 1, max_stack);
      const int s1 = sp;
      stack[min(s1, max_stack - 1)] = right[node];
      sp = min(s1 + 1, max_stack);
    }
  }
  hit[gid] = h;
}

// _closest_hit_rays_bvh: nearest intersection in (tmin, tmax), pruning nodes past best_t.
kernel void closest_hit(
    device const float* orig, device const float* dirs, device const float* tri,
    device const float* nmin, device const float* nmax,
    device const int* left, device const int* right, device const int* order,
    device float* out_t, device int* out_face,
    constant uint& N, constant int& LEAF, constant float& tmin, constant float& tmax,
    constant uint& cull, constant int& max_stack,
    uint gid [[thread_position_in_grid]]) {
  if (gid >= N) return;
  const float3 o = ld3(orig, gid), d = ld3(dirs, gid);
  const float3 inv = float3(1.0f) / select(d, float3(1e-20f), abs(d) < float3(1e-20f));
  float best_t = tmax;
  int best_f = -1;
  int stack[64];
  int sp = 1;
  stack[0] = 0;
  while (sp > 0) {
    const int node = stack[sp - 1];
    sp -= 1;
    const float3 t1 = (ld3(nmin, node) - o) * inv;
    const float3 t2 = (ld3(nmax, node) - o) * inv;
    const float tnear = amax3(min(t1, t2));
    const float tfar = amin3(max(t1, t2));
    if (!((tfar >= max(tnear, tmin)) && (tfar >= tmin) && (tnear < best_t))) continue;
    if (node >= LEAF) {
      const int f = order[node - LEAF];
      const float3 a = ld3(tri, 3 * uint(f)), b = ld3(tri, 3 * uint(f) + 1), c = ld3(tri, 3 * uint(f) + 2);
      const float3 e1 = b - a, e2 = c - a;
      const float3 p = cross3(d, e2);
      const float det = sum3(e1 * p);
      const float idet = 1.0f / (abs(det) < 1e-20f ? 1e-20f : det);
      const float3 tvec = o - a;
      const float u = sum3(tvec * p) * idet;
      const float3 q = cross3(tvec, e1);
      const float v = sum3(d * q) * idet;
      const float t = sum3(e2 * q) * idet;
      bool h = (abs(det) > 1e-20f) && (u >= 0.0f) && (v >= 0.0f) && (u + v <= 1.0f) && (t > tmin) && (t < tmax);
      if (cull != 0u) h = h && (sum3(cross3(e1, e2) * d) < 0.0f);
      if (h && t < best_t) { best_t = t; best_f = f; }
    } else {
      const int s0 = sp;
      stack[min(s0, max_stack - 1)] = left[node];
      sp = min(s0 + 1, max_stack);
      const int s1 = sp;
      stack[min(s1, max_stack - 1)] = right[node];
      sp = min(s1 + 1, max_stack);
    }
  }
  out_t[gid] = best_t;
  out_face[gid] = best_f;
}

inline float aabb_d2(device const float* nmin, device const float* nmax, int node, float3 q) {
  const float3 d = max(ld3(nmin, node) - q, float3(0.0f)) + max(q - ld3(nmax, node), float3(0.0f));
  return sum3(d * d);
}

// _closest_points_on_mesh_bvh with remesh._point_tri_closest (Ericson's region test):
// nearest child first, far child pushed first, strict d2 < best updates.
kernel void closest_point(
    device const float* query, device const float* tri,
    device const float* nmin, device const float* nmax,
    device const int* left, device const int* right, device const int* order,
    device float* out_p, device int* out_face,
    constant uint& N, constant int& LEAF, constant int& max_stack,
    uint gid [[thread_position_in_grid]]) {
  if (gid >= N) return;
  const float3 pt = ld3(query, gid);
  float best = 1e30f;
  float3 bestp = pt;
  int bestf = -1;
  int stack[64];
  int sp = 1;
  stack[0] = 0;
  while (sp > 0) {
    const int node = stack[sp - 1];
    sp -= 1;
    if (!(aabb_d2(nmin, nmax, node, pt) < best)) continue;
    if (node >= LEAF) {
      const int f = order[node - LEAF];
      const float3 a = ld3(tri, 3 * uint(f)), b = ld3(tri, 3 * uint(f) + 1), c = ld3(tri, 3 * uint(f) + 2);
      const float3 ab = b - a, ac = c - a, ap = pt - a;
      const float d1 = sum3(ab * ap), d2 = sum3(ac * ap);
      const bool region_A = (d1 <= 0.0f) && (d2 <= 0.0f);
      const float3 bp = pt - b;
      const float d3 = sum3(ab * bp), d4 = sum3(ac * bp);
      const bool region_B = (d3 >= 0.0f) && (d4 <= d3);
      const float3 cp = pt - c;
      const float d5 = sum3(ab * cp), d6 = sum3(ac * cp);
      const bool region_C = (d6 >= 0.0f) && (d5 <= d6);
      const float vc = d1 * d4 - d3 * d2;
      const bool region_AB = (vc <= 0.0f) && (d1 >= 0.0f) && (d3 <= 0.0f);
      const float v_ab = d1 / (d1 - d3 + 1e-20f);
      const float3 closest_AB = a + v_ab * ab;
      const float vb = d5 * d2 - d1 * d6;
      const bool region_AC = (vb <= 0.0f) && (d2 >= 0.0f) && (d6 <= 0.0f);
      const float v_ac = d2 / (d2 - d6 + 1e-20f);
      const float3 closest_AC = a + v_ac * ac;
      const float va = d3 * d6 - d5 * d4;
      const bool region_BC = (va <= 0.0f) && ((d4 - d3) >= 0.0f) && ((d5 - d6) >= 0.0f);
      const float v_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6) + 1e-20f);
      const float3 closest_BC = b + v_bc * (c - b);
      const float denom = va + vb + vc + 1e-20f;
      const float v_face = vb / denom, w_face = vc / denom;
      float3 closest = a + v_face * ab + w_face * ac;
      if (region_BC) closest = closest_BC;
      if (region_AC) closest = closest_AC;
      if (region_AB) closest = closest_AB;
      if (region_C) closest = c;
      if (region_B) closest = b;
      if (region_A) closest = a;
      const float3 diff = pt - closest;
      const float dd = sum3(diff * diff);
      if (dd < best) { best = dd; bestp = closest; bestf = f; }
    } else {
      const int lc = left[node], rc = right[node];
      const float dl = aabb_d2(nmin, nmax, lc, pt), dr = aabb_d2(nmin, nmax, rc, pt);
      const int near = dl <= dr ? lc : rc, far = dl <= dr ? rc : lc;
      const int s0 = sp;
      stack[min(s0, max_stack - 1)] = far;
      sp = min(s0 + 1, max_stack);
      const int s1 = sp;
      stack[min(s1, max_stack - 1)] = near;
      sp = min(s1 + 1, max_stack);
    }
  }
  out_p[3 * gid] = bestp.x; out_p[3 * gid + 1] = bestp.y; out_p[3 * gid + 2] = bestp.z;
  out_face[gid] = bestf;
}

// _rasterize_uv_barycentric. Stock keeps, per texel, the lowest-index non-degenerate triangle
// whose barycentrics pass b >= -1e-6 among the triangles whose bbox overlaps the texel's
// 64x64 tile. Pass 1 (one thread per triangle) takes an atomic minimum of the face index over
// the triangle's bbox widened by one texel and clipped to those tiles; a texel passing the
// test lies within ~0.006 texel of the triangle, so the widened box holds every such texel.
struct RasterTri { float x0, y0, x1, y1, x2, y2, den; };
inline RasterTri raster_tri(device const float* tu, device const float* den, uint f) {
  RasterTri t;
  t.x0 = tu[6 * f]; t.y0 = tu[6 * f + 1]; t.x1 = tu[6 * f + 2]; t.y1 = tu[6 * f + 3];
  t.x2 = tu[6 * f + 4]; t.y2 = tu[6 * f + 5]; t.den = den[f];
  return t;
}
inline float3 raster_bary(RasterTri t, float xx, float yy) {
  const float b0 = ((t.y1 - t.y2) * (xx - t.x2) + (t.x2 - t.x1) * (yy - t.y2)) / t.den;
  const float b1 = ((t.y2 - t.y0) * (xx - t.x2) + (t.x0 - t.x2) * (yy - t.y2)) / t.den;
  return float3(b0, b1, 1.0f - b0 - b1);
}
kernel void raster_winner(
    device const float* tri_uv, device const float* denom, device const int* bbox,
    device const bool* nondegen, device atomic_uint* winner,
    constant uint& F, constant int& W, constant int& H,
    uint gid [[thread_position_in_grid]]) {
  if (gid >= F || !nondegen[gid]) return;
  const int xmin = bbox[4 * gid], xmax = bbox[4 * gid + 1], ymin = bbox[4 * gid + 2], ymax = bbox[4 * gid + 3];
  // tiles the stock mask selects: xmin < tx_end && xmax >= tx (64-texel tiles)
  const int tx_lo = (xmin / 64) * 64, tx_hi = min(W, (xmax / 64) * 64 + 64);
  const int ty_lo = (ymin / 64) * 64, ty_hi = min(H, (ymax / 64) * 64 + 64);
  const int xa = max(tx_lo, xmin - 1), xb = min(tx_hi, xmax + 2);
  const int ya = max(ty_lo, ymin - 1), yb = min(ty_hi, ymax + 2);
  const RasterTri t = raster_tri(tri_uv, denom, gid);
  for (int y = ya; y < yb; y++) {
    const float yy = float(y) + 0.5f;
    for (int x = xa; x < xb; x++) {
      const float3 b = raster_bary(t, float(x) + 0.5f, yy);
      if (b.x >= -1e-6f && b.y >= -1e-6f && b.z >= -1e-6f)
        atomic_fetch_min_explicit(&winner[y * W + x], gid, memory_order_relaxed);
    }
  }
}
kernel void raster_resolve(
    device const float* tri_uv, device const float* denom, device const uint* winner,
    device int* face_idx, device float* bary, device bool* cov,
    constant int& W, constant uint& NPIX,
    uint gid [[thread_position_in_grid]]) {
  if (gid >= NPIX) return;
  const uint f = winner[gid];
  if (f == 0xFFFFFFFFu) { face_idx[gid] = 0; bary[3 * gid] = 0.0f; bary[3 * gid + 1] = 0.0f; bary[3 * gid + 2] = 0.0f; cov[gid] = false; return; }
  const float3 b = raster_bary(raster_tri(tri_uv, denom, f), float(int(gid) % W) + 0.5f, float(int(gid) / W) + 0.5f);
  face_idx[gid] = int(f); bary[3 * gid] = b.x; bary[3 * gid + 1] = b.y; bary[3 * gid + 2] = b.z; cov[gid] = true;
}

// _nearest_voxel_sample_gpu._search: nearest occupied voxel within +-radius cells of the
// query's cell, scanning (dx, dy, dz) in ascending order with strict dd < best updates and a
// leftmost binary search over the sorted voxel keys, like torch.searchsorted.
kernel void nearest_voxel(
    device const float* pos, device const long* skey, device const int* order,
    device int* best_index, device bool* found,
    constant uint& K, constant int& M, constant int& R, constant int& radius,
    uint gid [[thread_position_in_grid]]) {
  if (gid >= K) return;
  const float3 p = ld3(pos, gid);
  const float fr = float(R);
  const int3 rc = int3(rint((p + 0.5f) * fr - 0.5f));
  float bd = 1e30f;
  int bi = 0;
  bool fnd = false;
  for (int dx = -radius; dx <= radius; dx++)
    for (int dy = -radius; dy <= radius; dy++)
      for (int dz = -radius; dz <= radius; dz++) {
        const int3 cc = rc + int3(dx, dy, dz);
        if (any(cc < 0) || any(cc >= R)) continue;
        const long qk = (long(cc.x) * long(R) + long(cc.y)) * long(R) + long(cc.z);
        int lo = 0, hi = M;
        while (lo < hi) {
          const int mid = (lo + hi) >> 1;
          if (skey[mid] < qk) lo = mid + 1; else hi = mid;
        }
        const int ins = min(lo, M - 1);
        if (skey[ins] != qk) continue;
        const float3 d = (float3(cc) + 0.5f) / fr - 0.5f - p;
        const float dd = sum3(d * d);
        if (dd < bd) { bd = dd; bi = order[ins]; }
        fnd = true;
      }
  best_index[gid] = bi;
  found[gid] = fnd;
}

// _nearest_voxel_sample_gpu._brute_nearest: exact nearest voxel centre for the few stragglers.
// Stock takes dd.min(1) per voxel chunk (first occurrence on ties) and keeps a chunk's result
// only when strictly smaller, i.e. the first voxel index attaining the global minimum. Pass 1
// finds that per (query, block of voxels); pass 2 reduces the blocks in order.
kernel void brute_block_min(
    device const float* pos, device const float* vox, device float* block_d, device int* block_j,
    constant uint& K, constant uint& M, constant uint& BLOCK, constant uint& NBLOCK,
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= NBLOCK || gid.y >= K) return;
  const float3 p = ld3(pos, gid.y);
  const uint start = gid.x * BLOCK, stop = min(M, start + BLOCK);
  float bd = 1e30f;
  int bj = 0;
  for (uint j = start; j < stop; j++) {
    const float3 d = p - ld3(vox, j);
    const float dd = sum3(d * d);
    if (dd < bd) { bd = dd; bj = int(j); }
  }
  block_d[gid.y * NBLOCK + gid.x] = bd;
  block_j[gid.y * NBLOCK + gid.x] = bj;
}
kernel void brute_reduce(
    device const float* block_d, device const int* block_j, device int* best_j,
    constant uint& K, constant uint& NBLOCK,
    uint gid [[thread_position_in_grid]]) {
  if (gid >= K) return;
  float bd = 1e30f;
  int bj = 0;
  for (uint c = 0; c < NBLOCK; c++) {
    const float dd = block_d[gid * NBLOCK + c];
    if (dd < bd) { bd = dd; bj = block_j[gid * NBLOCK + c]; }
  }
  best_j[gid] = bj;
}
