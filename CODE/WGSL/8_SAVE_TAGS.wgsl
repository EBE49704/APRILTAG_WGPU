struct T_PARAMS {
    SIZE: vec2u,
    INV_SIZE: vec2f,
    SIZE4x4: vec2u, // ceil(W / 4), ceil(H / 4)
    SIZE8x4: vec2u, // ceil(W / 8), ceil(H / 4)
    SIZE2x2: vec2u, // SIZE8x4 << vec2u(2u, 1u)
    CONFIG: vec2u, // x分量是左右镜像标志和图层数量，y是单张2x2块数量
}

struct T_BBOX {
    IMGIDX: vec2u,
    _1: vec2u,
    _2: vec2u,
    _3: vec2u,
    PT_A: vec2f,
    PT_B: vec2f,
    PT_C: vec2f,
    PT_D: vec2f,
}

struct T_TAG {
    IMGIDX: vec2u,
    PT_A: vec2f,
    PT_B: vec2f,
    PT_C: vec2f,
    PT_D: vec2f,
}

@group(0) @binding(0) var<uniform> params: T_PARAMS;
@group(0) @binding(1) var<storage, read_write> CT_TAGS: atomic<u32>;
@group(0) @binding(2) var<storage, read_write> CT_TASKS: u32; // 主机侧执行了多少次循环, 更新在4_GEN_CAND_CORNER.wgsl，使用前先减1
@group(0) @binding(3) var<storage, read_write> NUM_BBOXS: u32;
@group(0) @binding(4) var<storage, read_write> BUF_BBOX_META: array<T_BBOX>;
@group(0) @binding(5) var<storage, read_write> BUF_DETECTED_TAGS: array<T_TAG>;

// indirect dispatch
// DISPATCH_C
@compute @workgroup_size(64)
fn SAVE_TAGS(
    @builtin(global_invocation_id) gid: vec3u
) {
    let BBOX_ID = gid.x;
    if (BBOX_ID >= NUM_BBOXS) {
        return;
    }

    let META = BUF_BBOX_META[BBOX_ID];
    if (!bool(extractBits(META.IMGIDX.x, 31u, 1u))) {
        return;
    }

    let NUM_STAG_LAYERS = extractBits(params.CONFIG.x, 0u, 31u);
    let IMGIDX = ((CT_TASKS - 1u) * NUM_STAG_LAYERS) + extractBits(META.IMGIDX.x, 0u, 31u);

    BUF_DETECTED_TAGS[atomicAdd(&CT_TAGS, 1u)] = T_TAG(
        vec2u(IMGIDX, META.IMGIDX.y),
        META.PT_A,
        META.PT_B,
        META.PT_C,
        META.PT_D,
    );
}