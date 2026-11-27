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
@group(0) @binding(1) var<storage, read_write> NUM_BBOXS: u32;
@group(0) @binding(2) var<storage, read_write> BUF_BBOX_META: array<T_BBOX>;
@group(0) @binding(3) var<storage, read_write> DEBUG: array<vec4u>;

// DISPATCH_C
@compute @workgroup_size(64)
fn SHOW(
    @builtin(global_invocation_id) gid: vec3u
) {
    let BBOX_ID = gid.x;
    if (BBOX_ID >= NUM_BBOXS) {
        return;
    }

    let META = BUF_BBOX_META[BBOX_ID];

    let IMGIDX = META.IMGIDX.x;
    
    if (!bool(extractBits(IMGIDX, 31u, 1u))) {
        return;
    }

    let LAYER = extractBits(IMGIDX, 0u, 31u);
    if (LAYER != 0u) {
        return;
    }

    DRAW_POINT(META.PT_A, vec4u(0u, 255u, 0u, 255u));
    DRAW_POINT(META.PT_B, vec4u(0u, 255u, 255u, 255u));
    DRAW_POINT(META.PT_C, vec4u(255u, 0u, 255u, 255u));
    DRAW_POINT(META.PT_D, vec4u(255u, 0u, 0u, 255u));
    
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