// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
// Included after the shared cubemap samplers in splitspace_kernels.cu.
#pragma once
namespace spatialrt_mesh {
struct View {
    int width, height, pixels, cols, rows, tiles, capacity, side;
    float focal, cx, cy, tx, ty, limit;
};

__device__ __forceinline__ float3 sub(float3 a, float3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ __forceinline__ float3 cross3(float3 a, float3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__device__ __forceinline__ float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float3 rot(float3 a, const float *p, float sign) {
    float3 q = {p[4], p[5], p[6]}, b = cross3(q, a), c = cross3(q, b);
    return {a.x + 2 * (sign * p[3] * b.x + c.x), a.y + 2 * (sign * p[3] * b.y + c.y),
            a.z + 2 * (sign * p[3] * b.z + c.z)};
}
__device__ __forceinline__ float3 ray(View view, int x, int y) {
    return {(x - view.cx) / view.focal, (y - view.cy) / view.focal, 1.f};
}
struct Job {
    float3 e0, e1, n;
    float det;
    int x, y, w, h;
};
__device__ __forceinline__ void draw(View view, const Job &j, int a, float *dst) {
    int y = a / j.w, x = j.x + a - y * j.w;
    y += j.y;
    float3 r = ray(view, x, y);
    float den = dot3(j.n, r), u = dot3(j.e0, r), v = dot3(j.e1, r);
    if ((den > 0.f && u >= 0.f && v >= 0.f && u + v <= den) ||
        (den < 0.f && u <= 0.f && v <= 0.f && u + v >= den)) {
        float depth = j.det / den;
        if (depth > 0.0001f)
            atomicMin((unsigned int *)(dst + y * view.width + x), __float_as_uint(depth));
    }
}
__device__ __forceinline__ float min3(float a, float b, float c) { return fminf(a, fminf(b, c)); }
__device__ __forceinline__ float max3(float a, float b, float c) { return fmaxf(a, fmaxf(b, c)); }
constexpr int FIRST = 512; // 128 faces per meshlet, largest faces first
struct Box {
    float3 center, extent;
};
__device__ __forceinline__ float3 camera(float3 v, const float *pose) {
    float3 a = rot(sub(v, {pose[0], pose[1], pose[2]}), pose, -1.f);
    return {a.x, -a.y, -a.z};
}
__device__ __forceinline__ void triangle(View view, int i, const float *pose, const float3 *vertices,
                                         const int3 *faces, int cam, float *depth, Job *jobs, int *count) {
    int3 idx = faces[i];
    float3 a = camera(vertices[idx.x], pose), b = camera(vertices[idx.y], pose),
           c = camera(vertices[idx.z], pose);
    if (max3(a.z, b.z, c.z) <= 0.f)
        return;
    if (min3(a.x - view.tx * a.z, b.x - view.tx * b.z, c.x - view.tx * c.z) > 0.f ||
        max3(a.x + view.tx * a.z, b.x + view.tx * b.z, c.x + view.tx * c.z) < 0.f ||
        min3(a.y - view.ty * a.z, b.y - view.ty * b.z, c.y - view.ty * c.z) > 0.f ||
        max3(a.y + view.ty * a.z, b.y + view.ty * b.z, c.y + view.ty * c.z) < 0.f)
        return;
    int x = 0, y = 0, x1 = view.width - 1, y1 = view.height - 1;
    if (min3(a.z, b.z, c.z) > 0.00001f) {
        float ra = view.focal / a.z, rb = view.focal / b.z, rc = view.focal / c.z;
        x = max(0, __float2int_ru(view.cx - .001f + min3(a.x * ra, b.x * rb, c.x * rc)));
        x1 = min(view.width - 1, __float2int_rd(view.cx + .001f + max3(a.x * ra, b.x * rb, c.x * rc)));
        y = max(0, __float2int_ru(view.cy - .001f + min3(a.y * ra, b.y * rb, c.y * rc)));
        y1 = min(view.height - 1, __float2int_rd(view.cy + .001f + max3(a.y * ra, b.y * rb, c.y * rc)));
    }
    if (x1 < x || y1 < y)
        return;
    float3 n = cross3(sub(b, a), sub(c, a));
    Job j = {cross3(sub(c, a), a), cross3(a, sub(b, a)), n, dot3(a, n), x, y, x1 - x + 1, y1 - y + 1};
    int area = j.w * j.h;
    if (area > 64) {
        int slot = atomicAdd(count + cam, 1);
        if (slot < view.capacity) {
            jobs[cam * view.capacity + slot] = j;
            return;
        }
    }
    for (int k = 0; k < area; ++k)
        draw(view, j, k, depth + cam * view.pixels);
}
// For a positive hit, det and the three ray barycentric numerators have
// the same sign. Intersect those half-spaces along each scanline. Keep a
// conservative FP32 margin, then apply the original exact per-pixel test.
__device__ __forceinline__ void bound(View view, float3 e, float y, float sign, float eps, float &left,
                                      float &right) {
    float a = e.x * sign;
    float b = (e.y * y + e.z) * sign + eps;
    if (a == 0.f) {
        if (b < 0.f)
            right = -1.f;
        return;
    }
    float edge = view.cx - view.focal * b / a;
    if (a > 0.f)
        left = fmaxf(left, edge - .01f);
    else
        right = fminf(right, edge + .01f);
}
__device__ __forceinline__ float mag(float3 e) { return fabsf(e.x) + fabsf(e.y) + fabsf(e.z); }
__device__ __forceinline__ void rows(View view, const Job &j, float *dst) {
    float sign = copysignf(1.f, j.det);
    float eps = 4.e-6f * (mag(j.n) + mag(j.e0) + mag(j.e1));
    for (int r = threadIdx.x / 8; r < j.h; r += blockDim.x / 8) {
        float y = (j.y + r - view.cy) / view.focal;
        float left = j.x, right = j.x + j.w - 1;
        bound(view, j.e0, y, sign, eps, left, right);
        bound(view, j.e1, y, sign, eps, left, right);
        bound(view, sub(sub(j.n, j.e0), j.e1), y, sign, eps, left, right);
        if (left <= right) {
            int end = __float2int_rd(right) - j.x;
            for (int x = __float2int_ru(left) - j.x + threadIdx.x % 8; x <= end; x += 8)
                draw(view, j, r * j.w + x, dst);
        }
    }
}
__global__ void large_jobs(View view, const Job *jobs, const int *count, float *depth) {
    int cam = blockIdx.y;
    for (int i = blockIdx.x; i < min(view.capacity, count[cam]); i += gridDim.x) {
        Job j = jobs[cam * view.capacity + i];
        if (j.w * j.h > 4096) {
            rows(view, j, depth + cam * view.pixels);
            continue;
        }
        for (int k = threadIdx.x; k < j.w * j.h; k += blockDim.x)
            draw(view, j, k, depth + cam * view.pixels);
    }
}
// First rasterize the largest triangles. Each depth tile stores its farthest pixel.
__global__ void tiles(View view, const float *depth, float *coarse) {
    int t = blockIdx.x, cam = blockIdx.y, l = threadIdx.x;
    int x = (t % view.cols) * 8 + l % 8, y = (t / view.cols) * 8 + l / 8;
    int idx = cam * view.pixels + y * view.width + x;
    float z = x < view.width && y < view.height ? depth[idx] : 0.f;
    if (x < view.width && y + 4 < view.height)
        z = fmaxf(z, depth[idx + 4 * view.width]);
    for (int k = 16; k; k /= 2)
        z = fmaxf(z, __shfl_down_sync(0xffffffff, z, k));
    if (!l)
        coarse[cam * view.tiles + t] = z;
}
__device__ __forceinline__ float3 abs3(float3 a) { return {fabsf(a.x), fabsf(a.y), fabsf(a.z)}; }
__device__ __forceinline__ bool visible(View view, Box b, const float *pose, const float *coarse) {
    float3 a = camera(b.center, pose), e = b.extent;
    float3 u = abs3(rot({e.x, 0, 0}, pose, -1)), v = abs3(rot({0, e.y, 0}, pose, -1)),
           w = abs3(rot({0, 0, e.z}, pose, -1));
    float dx = u.x + v.x + w.x, dy = u.y + v.y + w.y, dz = u.z + v.z + w.z;
    float farz = a.z + dz, z = a.z - dz;
    if (farz <= 0 || fabsf(a.x) > dx + view.tx * farz || fabsf(a.y) > dy + view.ty * farz)
        return false;
    if (z <= .001f)
        return true;
    float l = a.x - dx, r = a.x + dx, t = a.y - dy, h = a.y + dy;
    int x0 = max(0, (int)((view.cx - .25f) / 8 + (view.focal / 8) * l / (l < 0 ? z : farz)));
    int x1 = min(view.cols - 1, (int)((view.cx + .25f) / 8 + (view.focal / 8) * r / (r > 0 ? z : farz)));
    int y0 = max(0, (int)((view.cy - .25f) / 8 + (view.focal / 8) * t / (t < 0 ? z : farz)));
    int y1 = min(view.rows - 1, (int)((view.cy + .25f) / 8 + (view.focal / 8) * h / (h > 0 ? z : farz)));
    if ((x1 - x0 + 1) * (y1 - y0 + 1) > 64)
        return true;
    for (int y = y0; y <= y1; y++)
        for (int x = x0; x <= x1; x++)
            if (coarse[y * view.cols + x] + .002f >= z)
                return true;
    return false;
}
__global__ void cull(View view, const float *poses, const Box *boxes, int n, const float *coarse, int *list,
                     int *num) {
    int i = FIRST + blockIdx.x * blockDim.x + threadIdx.x, cam = blockIdx.y;
    if (i < n && visible(view, boxes[i], poses + cam * 7, coarse + cam * view.tiles))
        list[cam * n + atomicAdd(num + cam, 1)] = i;
}
template <bool early>
__global__ void raster(View view, const float *poses, const float3 *vertices, const int3 *faces, int nf,
                       float *depth, Job *jobs, int *count, const int *list, const int *num) {
    int cam = blockIdx.y, n = (nf + 127) / 128;
    int end = early ? min(FIRST, n) : num[cam];
    for (int k = blockIdx.x; k < end; k += gridDim.x) {
        int i = 128 * (early ? k : list[cam * n + k]) + threadIdx.x;
        if (i < nf)
            triangle(view, i, poses + 7 * cam, vertices, faces, cam, depth, jobs, count);
    }
}
struct Pick {
    float3 delta;
    float weight;
    int id;
};
__global__ void select_probes(View view, const float *poses, const float3 *pos, const float *rad, int P,
                              Pick *picks) {
    int cam = blockIdx.x, i = threadIdx.x;
    __shared__ float scores[4096];
    const float *p = poses + cam * 7;
    float3 eye = {100 * p[0], -100 * p[1], 100 * p[2]};
    for (int j = i; j < P; j += blockDim.x) {
        float3 d = sub(eye, pos[j]);
        float d2 = dot3(d, d);
        float t = sqrtf(d2);
        scores[j] = d2 + ((t > 8.f && t > sample_probe_depth_nn(rad, j, view.side, d) + 12.f) ? 1e9f : 0.f);
    }
    __syncthreads();
    if (i == 0) {
        int ids[3] = {0, 0, 0};
        float best[3] = {1e30f, 1e30f, 1e30f};
        for (int j = 0; j < P; ++j) {
            float a = scores[j];
            if (a >= best[2])
                continue;
            int k = a < best[0] ? 0 : (a < best[1] ? 1 : 2);
            for (int t = 2; t > k; --t) {
                best[t] = best[t - 1];
                ids[t] = ids[t - 1];
            }
            best[k] = a;
            ids[k] = j;
        }
        float sum = 0.f;
        for (int k = 0; k < 3; ++k) {
            float3 d = sub(eye, pos[ids[k]]);
            float w = 1.f / (6.f + .035f * dot3(d, d));
            if (best[k] >= 1e9f && k > 0)
                w *= 1e-4f;
            if (k == 2)
                w *= .25f;
            if (k >= P)
                w = 0.f;
            picks[cam * 3 + k] = {d, w, ids[k]};
            sum += w;
        }
        for (int k = 0; k < 3; ++k)
            picks[cam * 3 + k].weight /= sum;
    }
}
__global__ void shade(View view, const float *poses, const float *depth, const Pick *picks, const float *rad,
                      const uint8_t *rgb, __half *out) {
    int cam = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= view.pixels)
        return;
    int j = cam * view.pixels + i;
    float3 r = ray(view, i % view.width, i / view.width);
    float l = sqrtf(dot3(r, r));
    float t = depth[j], range = fminf(t * l, view.limit);
    float3 dir = rot({r.x, -r.y, -1.f}, poses + cam * 7, 1.f);
    float s = range * 100.f / l;
    float3 hit = {dir.x * s, -dir.y * s, dir.z * s};
    float total = 0.f;
    float3 color = {0, 0, 0};
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        Pick pick = picks[cam * 3 + k];
        float3 a = {pick.delta.x + hit.x, pick.delta.y + hit.y, pick.delta.z + hit.z}, c;
        float pr;
        size_t off = size_t(pick.id) * 6 * view.side * view.side;
        sample_probe_rgbd_bilin(rgb + off * 3, rad + off, 0, pick.id, 0, view.side, a, c, pr);
        float e = (pr - sqrtf(dot3(a, a))) * .25f;
        float w = pick.weight / (1.f + e * e);
        color.x += w * c.x;
        color.y += w * c.y;
        color.z += w * c.z;
        total += w;
    }
    float scale = 1.f / fmaxf(total, 1.e-30f);
    out[4 * j] = __float2half(color.x * scale);
    out[4 * j + 1] = __float2half(color.y * scale);
    out[4 * j + 2] = __float2half(color.z * scale);
    out[4 * j + 3] = __float2half(range >= view.limit ? 0.f : t);
}

// Pointers are contiguous device arrays owned by StaticMeshSensor.
// One stream owns the scratch buffers until the returned frame is consumed.
SPATIALRT_API int spatialrt_cuda_render_static_mesh(cudaStream_t stream, int batch, int width, int height,
                                                    float focal, float limit, int side, int P, int nf,
                                                    int capacity, const float *pose, const float3 *verts,
                                                    const int3 *faces, const Box *boxes, const float3 *pos,
                                                    const float *rad, const uint8_t *rgb, float *depth,
                                                    Job *jobs, int *count, float *coarse, int *list, int *num,
                                                    Pick *picks, __half *out) {
    static_assert(sizeof(Job) <= 64 && sizeof(Pick) <= 32, "scratch layout");
    int n = (nf + 127) / 128, cols = (width + 7) / 8, rows = (height + 7) / 8;
    View view{width,
              height,
              width * height,
              cols,
              rows,
              cols * rows,
              capacity,
              side,
              focal,
              (width - 1) * .5f,
              (height - 1) * .5f,
              width * .5f / focal,
              height * .5f / focal,
              limit};
    cudaError_t err = cudaMemsetAsync(depth, 0x7e, size_t(view.pixels) * batch * sizeof(float), stream);
    if (err != cudaSuccess)
        return int(err);
    err = cudaMemsetAsync(count, 0, batch * sizeof(int), stream);
    if (err != cudaSuccess)
        return int(err);
    raster<true><<<dim3(min(n, FIRST), batch), 128, 0, stream>>>(view, pose, verts, faces, nf, depth, jobs,
                                                                 count, list, num);
    large_jobs<<<dim3(min(2048, capacity), batch), 128, 0, stream>>>(view, jobs, count, depth);
    if (n > FIRST) {
        tiles<<<dim3(view.tiles, batch), 32, 0, stream>>>(view, depth, coarse);
        err = cudaMemsetAsync(num, 0, batch * sizeof(int), stream);
        if (err != cudaSuccess)
            return int(err);
        cull<<<dim3((n - FIRST + 127) / 128, batch), 128, 0, stream>>>(view, pose, boxes, n, coarse, list,
                                                                       num);
        err = cudaMemsetAsync(count, 0, batch * sizeof(int), stream);
        if (err != cudaSuccess)
            return int(err);
        raster<false><<<dim3(min(4096, n - FIRST), batch), 128, 0, stream>>>(view, pose, verts, faces, nf,
                                                                             depth, jobs, count, list, num);
        large_jobs<<<dim3(min(2048, capacity), batch), 128, 0, stream>>>(view, jobs, count, depth);
    }
    select_probes<<<batch, 256, 0, stream>>>(view, pose, pos, rad, P, picks);
    shade<<<dim3((view.pixels + 127) / 128, batch), 128, 0, stream>>>(view, pose, depth, picks, rad, rgb,
                                                                      out);
    return int(cudaGetLastError());
}
} // namespace spatialrt_mesh
