struct T_PARAMS {
    SIZE: vec2u,
    INV_SIZE: vec2f,
    SIZE4x4: vec2u, // ceil(W / 4), ceil(H / 4)
    SIZE8x4: vec2u, // ceil(W / 8), ceil(H / 4)
    SIZE2x2: vec2u, // SIZE8x4 << vec2u(2u, 1u)
    CONFIG: vec2u, // x分量是左右镜像标志和图层数量，y是单张2x2块数量
}

const UMAX = 0xFFFFFFFFu;

@group(0) @binding(0) var<uniform> params: T_PARAMS; // python侧传入

// 通道打包
@group(0) @binding(1) var TEX_STAG: texture_2d_array<f32>; // r8unorm
@group(0) @binding(2) var TEXW_RGBA: texture_storage_2d_array<rgba8unorm, write>;

// 去畸变
@group(0) @binding(3) var TEX_RGBA: texture_2d_array<f32>; // 指向同名texture
@group(0) @binding(4) var TEX_UNDISTMAP: texture_2d<f32>; // rg32float // 映射表来自cv2.CV_32FC2
@group(0) @binding(5) var smp: sampler;
@group(0) @binding(6) var TEXW_UNDIST: texture_storage_2d_array<rgba8unorm, write>;

// 自适应阈值
// 4x4分块极值
@group(0) @binding(7) var TEX_UNDIST: texture_2d_array<f32>; // 如果不执行去畸变，将此纹理设为copy_buffer_to_texture对象
@group(0) @binding(8) var TEXW_MINMAX: texture_storage_2d_array<rgba16uint, write>; // 4x4tile，写入暂未使用的TEX_2x2META

// 二值化
@group(0) @binding(9) var TEX_MINMAX: texture_2d_array<u32>; // 指向同名texture
@group(0) @binding(10) var TEXW_PACKS: texture_storage_2d_array<rgba32uint, write>;

@group(0) @binding(11) var<storage, read_write> BATCHBASE: u32; // 用于8_SAVE_TAGS.wgsl
//@group(0) @binding(11) var<storage, read_write> DEBUG: array<u32>;


// 函数声明开始
// 单通道纹理数组 -> 4通道纹理数组
// dispatch_workgroups = (ceil(W / 8), ceil(H / 8), RGBA_CNT)，RGBA_CNT = GRAY_CNT / 4
// WG_WH
@compute @workgroup_size(8, 8, 1)
fn PACK_UNDIST(@builtin(global_invocation_id) gid: vec3u) {
    if all(gid == vec3u(0u)) {
        BATCHBASE = (
            u32(round(textureLoad(TEX_STAG, vec2u(0u, 0u), 0u, 0u).r * 255f)) |
            (u32(round(textureLoad(TEX_STAG, vec2u(1u, 0u), 0u, 0u).r * 255f)) << 8u) |
            (u32(round(textureLoad(TEX_STAG, vec2u(2u, 0u), 0u, 0u).r * 255f)) << 16u) |
            (u32(round(textureLoad(TEX_STAG, vec2u(3u, 0u), 0u, 0u).r * 255f)) << 24u)
        );
    }

    if (any(gid.xy >= params.SIZE)) {
        return;
    }

    let RGBA_IDX = gid.z;
    let GRAY_BASE = RGBA_IDX << 2u;

    // 此处假设GRAY纹理层数必须能被4整除
    let PIX_VEC = vec4f(
        textureLoad(TEX_STAG, gid.xy, GRAY_BASE, 0u).r,
        textureLoad(TEX_STAG, gid.xy, GRAY_BASE + 1u, 0u).r,
        textureLoad(TEX_STAG, gid.xy, GRAY_BASE + 2u, 0u).r,
        textureLoad(TEX_STAG, gid.xy, GRAY_BASE + 3u, 0u).r,
    );

    textureStore(TEXW_RGBA, gid.xy, gid.z, PIX_VEC);
}

// 若不需要去畸变，执行此路径
// WG_WH
@compute @workgroup_size(8, 8, 1)
fn PACK_BYPASS(@builtin(global_invocation_id) gid: vec3u) {
    if all(gid == vec3u(0u)) {
        BATCHBASE = (
            u32(round(textureLoad(TEX_STAG, vec2u(0u, 0u), 0u, 0u).r * 255f)) |
            (u32(round(textureLoad(TEX_STAG, vec2u(1u, 0u), 0u, 0u).r * 255f)) << 8u) |
            (u32(round(textureLoad(TEX_STAG, vec2u(2u, 0u), 0u, 0u).r * 255f)) << 16u) |
            (u32(round(textureLoad(TEX_STAG, vec2u(3u, 0u), 0u, 0u).r * 255f)) << 24u)
        );
    }

    if (any(gid.xy >= params.SIZE)) {
        return;
    }
    let RGBA_IDX = gid.z;
    let GRAY_BASE = RGBA_IDX << 2u;

    // 此处假设GRAY纹理层数必须能被4整除
    let PIX_VEC = vec4f(
        textureLoad(TEX_STAG, gid.xy, GRAY_BASE, 0u).r,
        textureLoad(TEX_STAG, gid.xy, GRAY_BASE + 1u, 0u).r,
        textureLoad(TEX_STAG, gid.xy, GRAY_BASE + 2u, 0u).r,
        textureLoad(TEX_STAG, gid.xy, GRAY_BASE + 3u, 0u).r,
    );

    // 检查是否应用镜像
    let X = select(
        gid.x,
        params.SIZE.x - 1u - gid.x,
        bool(extractBits(params.CONFIG.x, 31u, 1u))
    );

    textureStore(TEXW_UNDIST, vec2u(X, gid.y), gid.z, PIX_VEC); // 直接将原始图像作为去畸变图像，可以省去TEX_RGBA
}


// 去畸变
// dispatch_workgroups = (ceil(W / 8), ceil(H / 8), RGBA_CNT)
// WG_WH
@compute @workgroup_size(8, 8, 1)
fn UNDIST(@builtin(global_invocation_id) gid: vec3u) {
    if (any(gid.xy >= params.SIZE)) {
        return;
    }

    let SRC_XY = textureLoad(TEX_UNDISTMAP, gid.xy, 0i).rg;
    let UV = (SRC_XY + vec2f(0.5f)) * params.INV_SIZE;
    let PIX_VEC = textureSampleLevel(TEX_RGBA, smp, UV, gid.z, 0f);

    textureStore(TEXW_UNDIST, vec2i(gid.xy), gid.z, PIX_VEC);
}


// 自适应阈值
// dispatch_workgroups =  (ceil(MINMAX_W / 8), ceil(MINMAX_H / 8), RGBA_CNT)
// WG_MINMAX
@compute @workgroup_size(8, 8, 1)
fn MINMAX_4x4 (@builtin(global_invocation_id) gid: vec3u) {
    if (any(gid.xy >= params.SIZE4x4)) {
        return;
    }
    let PIX_BASE = gid.xy << vec2u(2u);

    var TILE_MIN = vec4f(1f);
    var TILE_MAX = vec4f(0f);
    for (var dy = 0u; dy < 4u; dy = dy + 1u) {
        for (var dx = 0u; dx < 4u; dx = dx + 1u) {
            let PIX_XY = PIX_BASE + vec2u(dx, dy);
            let IS_OOB = any(PIX_XY >= params.SIZE);

            let PIX_VEC = textureLoad(
                TEX_UNDIST,
                select(PIX_XY, PIX_BASE, IS_OOB),
                gid.z,
                0i
            );

            TILE_MIN = select(
                min(PIX_VEC, TILE_MIN),
                TILE_MIN,
                IS_OOB
            );

            TILE_MAX = select(
                max(PIX_VEC, TILE_MAX),
                TILE_MAX,
                IS_OOB
            );
        }
    }

    // 高8位存max
    let MINMAX = insertBits(
        vec4u(round(TILE_MIN * vec4f(255f))),
        vec4u(round(TILE_MAX * vec4f(255f))),
        8u,
        8u
    );
    textureStore(TEXW_MINMAX, vec2i(gid.xy), gid.z, MINMAX);
}

const HALF_NORM = vec4f(1f / 510f);
const LOW_CONTRAST_THR = 15u;

// 4行8列位图打包进一个u32
// dispatch_workgroups = (ceil(PACK_W / 8), ceil(PACK_H / 8), RGBA_CNT)
// WG_PACK
@compute @workgroup_size(8, 8, 1)
fn PACK_U32 (@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid.xy >= params.SIZE8x4)) {
        return;
    }
    let PIX_BASE = gid.xy << vec2u(3u, 2u);
    let THR_XY = gid.xy << vec2u(1u, 0u);
    
    var MIN1 = vec4u(255u);
    var MAX1 = vec4u(0u);
    var MIN2 = vec4u(255u);
    var MAX2 = vec4u(0u);
    {
        var PIX = TEX_FALLBACK(TEX_MINMAX, params.SIZE4x4, THR_XY - vec2u(0u, 1u), gid.z);
        MIN1 = min(PIX & vec4u(0xFFu), MIN1);
        MAX1 = max(PIX, MAX1);

        PIX = textureLoad(TEX_MINMAX, THR_XY, gid.z, 0i);
        MIN1 = min(PIX & vec4u(0xFFu), MIN1);
        MAX1 = max(PIX, MAX1);

        PIX = TEX_FALLBACK(TEX_MINMAX, params.SIZE4x4, THR_XY + vec2u(0u, 1u), gid.z);
        MIN1 = min(PIX & vec4u(0xFFu), MIN1);
        MAX1 = max(PIX, MAX1);

        PIX = TEX_FALLBACK(TEX_MINMAX, params.SIZE4x4, THR_XY + vec2u(1u, 1u), gid.z);
        MIN1 = min(PIX & vec4u(0xFFu), MIN1);
        MAX1 = max(PIX, MAX1);

        PIX = TEX_FALLBACK(TEX_MINMAX, params.SIZE4x4, THR_XY + vec2u(1u, 0u), gid.z);
        MIN1 = min(PIX & vec4u(0xFFu), MIN1);
        MAX1 = max(PIX, MAX1);

        PIX = TEX_FALLBACK(TEX_MINMAX, params.SIZE4x4, THR_XY + vec2u(1u, UMAX), gid.z);
        MIN1 = min(PIX & vec4u(0xFFu), MIN1);
        MAX1 = max(PIX, MAX1);

        MIN2 = MIN1;
        MAX2 = MAX1;

        PIX = TEX_FALLBACK(TEX_MINMAX, params.SIZE4x4, THR_XY - vec2u(1u, 1u), gid.z);
        MIN1 = min(PIX & vec4u(0xFFu), MIN1);
        MAX1 = max(PIX, MAX1);

        PIX = TEX_FALLBACK(TEX_MINMAX, params.SIZE4x4, THR_XY - vec2u(1u, 0u), gid.z);
        MIN1 = min(PIX & vec4u(0xFFu), MIN1);
        MAX1 = max(PIX, MAX1);

        PIX = TEX_FALLBACK(TEX_MINMAX, params.SIZE4x4, THR_XY + vec2u(UMAX, 1u), gid.z);
        MIN1 = min(PIX & vec4u(0xFFu), MIN1);
        MAX1 = max(PIX, MAX1);

        PIX = TEX_FALLBACK(TEX_MINMAX, params.SIZE4x4, THR_XY + vec2u(2u, UMAX), gid.z);
        MIN2 = min(PIX & vec4u(0xFFu), MIN2);
        MAX2 = max(PIX, MAX2);

        PIX = TEX_FALLBACK(TEX_MINMAX, params.SIZE4x4, THR_XY + vec2u(2u, 0u), gid.z);
        MIN2 = min(PIX & vec4u(0xFFu), MIN2);
        MAX2 = max(PIX, MAX2);

        PIX = TEX_FALLBACK(TEX_MINMAX, params.SIZE4x4, THR_XY + vec2u(2u, 1u), gid.z);
        MIN2 = min(PIX & vec4u(0xFFu), MIN2);
        MAX2 = max(PIX, MAX2);
    }

    // HALF_NORM(val / 2 / 255)
    MAX1 = extractBits(MAX1, 8u, 8u);
    let THR1 = vec4f(MIN1 + MAX1) * HALF_NORM;
    MAX2 = extractBits(MAX2, 8u, 8u);
    let THR2 = vec4f(MIN2 + MAX2) * HALF_NORM;

    let FLAG1 = (MAX1 - MIN1) < vec4u(LOW_CONTRAST_THR);
    let FLAG2 = (MAX2 - MIN2) < vec4u(LOW_CONTRAST_THR);

    let LAYER = gid.z << 2u;
    // 低对比度直接输出无效值
    let LOW_CONTRAST = FLAG1 & FLAG2;
    if (all(LOW_CONTRAST)) {
        textureStore(TEXW_PACKS, gid.xy, gid.z, vec4u(0u));

        return;
    }

    // 左4x4
    var PACK_REG = vec4u(0u);
    for (var dy = 0u; dy < 4u; dy = dy + 1u) {
        for (var dx = 0u; dx < 4u; dx = dx + 1u) {
            let PIX_XY = PIX_BASE + vec2u(dx, dy);
            let IS_OOB = any(PIX_XY >= params.SIZE);
            let PIX_VEC = textureLoad(
                TEX_UNDIST,
                select(PIX_XY, PIX_BASE, IS_OOB),
                gid.z,
                0i
            );

            let BOOL_VEC = (PIX_VEC < THR1) & vec4<bool>(!IS_OOB); // 约定1为有效值，因此对于apriltag检测应该取反阈值
            PACK_REG = insertBits(PACK_REG, vec4u(BOOL_VEC), (dy << 3u) + dx, 1u);
        }
    }

    // 右4x4
    for (var dy = 0u; dy < 4u; dy = dy + 1u) {
        for (var dx = 4u; dx < 8u; dx = dx + 1u) {
            let PIX_XY = PIX_BASE + vec2u(dx, dy);
            let IS_OOB = any(PIX_XY >= params.SIZE);
            let PIX_VEC = textureLoad(
                TEX_UNDIST,
                select(PIX_XY, PIX_BASE, IS_OOB),
                gid.z,
                0i
            );

            let BOOL_VEC = (PIX_VEC < THR2) & vec4<bool>(!IS_OOB);
            PACK_REG = insertBits(PACK_REG, vec4u(BOOL_VEC), (dy << 3u) + dx, 1u);
        }
    }

    // 逐分量置零
    let OUT = select(
        PACK_REG,
        vec4u(0u),
        LOW_CONTRAST
    );

    // let PACK_IDX = (gid.y * params.SIZE8x4.x) + gid.x;
    // DEBUG[PACK_IDX] = OUT.g;
    textureStore(TEXW_PACKS, gid.xy, gid.z, OUT);
}

fn TEX_FALLBACK(
    TEX: texture_2d_array<u32>,
    IMG_SIZE: vec2u,
    XY: vec2u,
    Z: u32
) -> vec4u {
    if (any(XY >= IMG_SIZE)) {
        // 低8位为255，对min无影响；高8位为0，对max无影响。
        return vec4u(0xFFu);
    }

    return textureLoad(
        TEX,
        XY,
        Z,
        0i
    );
}