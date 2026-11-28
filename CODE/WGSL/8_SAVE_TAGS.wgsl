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

@group(0) @binding(1) var<storage, read_write> CT_TAGS: atomic<u32>;
@group(0) @binding(2) var<storage, read_write> BATCHBASE: u32;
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

    let IMGIDX = BATCHBASE + extractBits(META.IMGIDX.x, 0u, 31u);

    BUF_DETECTED_TAGS[atomicAdd(&CT_TAGS, 1u)] = T_TAG(
        vec2u(IMGIDX, META.IMGIDX.y),
        META.PT_A,
        META.PT_B,
        META.PT_C,
        META.PT_D,
    );
}