struct T_BBOX {
    IMGIDX: vec2u,
    MEM: vec2u,  // SEG_BASE, SEG_LEN
    BOX_MIN: vec2u,
    CONFIG: vec2u, // 复用BOX_Y作CONFIG，(WINDOW, SAMP_LEVEL)，window在排序部分被复用写入真实候选数
    PT_A: vec2f,
    PT_B: vec2f,
    PT_C: vec2f,
    PT_D: vec2f,
}

struct T_PARAMS {
    SIZE: vec2u,
    INV_SIZE: vec2f,
    SIZE4x4: vec2u, // ceil(W / 4), ceil(H / 4)
    SIZE8x4: vec2u, // ceil(W / 8), ceil(H / 4)
    SIZE2x2: vec2u, // SIZE8x4 << vec2u(2u, 1u)
    CONFIG: vec2u, // x分量是左右镜像标志，y是单张2x2块数量
}

@group(0) @binding(0) var<uniform> params: T_PARAMS;
@group(0) @binding(1) var<storage, read_write> NUM_SLOTS: u32;
@group(0) @binding(2) var<storage, read_write> BUF_SLOT_2_BBOX: array<u32>;
@group(0) @binding(3) var<storage, read_write> BUF_BBOX_METADATA: array<T_BBOX>;

@group(0) @binding(5) var<storage, read_write> BUF_PREFIX: array<vec2u>;
@group(0) @binding(7) var<storage, read_write> DEBUG: array<vec4u>;
@group(0) @binding(8) var<storage, read_write> BUF_CORNER_DEBUG: array<f32>;


// fn HUE_2_RGB(H: f32) -> vec4f {
//     let RGB = vec4f(
//         abs(H * 6f - 3f) - 1f,
//         2f - abs(H * 6f - 2f),
//         2f - abs(H * 6f - 4f),
//         1f
//     );

//     return clamp(RGB, vec4f(0f), vec4f(1f));
// }

fn HUE_2_RGB(H: f32) -> vec4f {
    // 将 H∈[0,1] 映射到色相 [0, 5/6]，使最小值=红色，最大值=品红色，不再循环回红色
    let h = H * (5f / 6f);

    let RGB = vec4f(
        abs(h * 6f - 3f) - 1f,
        2f - abs(h * 6f - 2f),
        2f - abs(h * 6f - 4f),
        1f
    );

    return clamp(RGB, vec4f(0f), vec4f(1f));
}

fn GET_XY(SLOT_IDX: u32) -> vec2u {
    let M = BUF_PREFIX[SLOT_IDX];
    if (SLOT_IDX > 0u) {
        return M - BUF_PREFIX[SLOT_IDX - 1u];
    }

    return M;
}

@compute @workgroup_size(256)
fn SHOW(
    @builtin(global_invocation_id) gid: vec3u
) {
    let SLOT_IDX = gid.x;
    if (SLOT_IDX >= NUM_SLOTS) {
        return;
    }

    let BBOX_ID = BUF_SLOT_2_BBOX[SLOT_IDX];
    let META = BUF_BBOX_METADATA[BBOX_ID];

    let IMGIDX = META.IMGIDX.x;
    
    if (!bool(extractBits(IMGIDX, 31u, 1u))) {
        return;
    }

    let LAYER = extractBits(IMGIDX, 0u, 31u);
    if (LAYER != 0u) {
        return;
    }
    
    let SEG_BASE = META.MEM.x;
    let SEG_LEN = META.MEM.y;

    let LOCAL_ID = SLOT_IDX - SEG_BASE;

    let XY = (GET_XY(SLOT_IDX) + META.BOX_MIN) >> vec2u(1u);

    let IDX = (XY.y * params.SIZE.x) + XY.x;

    let SCORE = BUF_CORNER_DEBUG[SLOT_IDX];
    let RGBA = vec4u(HUE_2_RGB(SCORE) * 255f);
    DEBUG[IDX] = RGBA;

    //DEBUG[IDX] = vec4u(128u, 128u, 128u, 255u);

    // 复用META字段
    if (SEG_BASE == SLOT_IDX) {
        DRAW_POINT(META.PT_A, vec4u(0u, 255u, 0u, 255u));
        DRAW_POINT(META.PT_B, vec4u(0u, 255u, 255u, 255u));
        DRAW_POINT(META.PT_C, vec4u(255u, 0u, 255u, 255u));
        DRAW_POINT(META.PT_D, vec4u(255u, 0u, 0u, 255u));
    }
}

fn DRAW_POINT(XY: vec2f, UINT8: vec4u) {
    let IDX = (u32(XY.y) * params.SIZE.x) + u32(XY.x);
    DEBUG[IDX] = UINT8;
    DEBUG[IDX + 1u] = UINT8;
    DEBUG[IDX - 1u] = UINT8;
    DEBUG[IDX + params.SIZE.x] = UINT8;
    DEBUG[IDX + params.SIZE.x + 1u] = UINT8;
    DEBUG[IDX + params.SIZE.x - 1u] = UINT8;
    DEBUG[IDX - params.SIZE.x] = UINT8;
    DEBUG[IDX - params.SIZE.x + 1u] = UINT8;
    DEBUG[IDX - params.SIZE.x - 1u] = UINT8;
}