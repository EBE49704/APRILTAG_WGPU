struct T_PARAMS {
    SIZE: vec2u,
    INV_SIZE: vec2f,
    SIZE4x4: vec2u, // ceil(W / 4), ceil(H / 4)
    SIZE8x4: vec2u, // ceil(W / 8), ceil(H / 4)
    SIZE2x2: vec2u, // SIZE8x4 << vec2u(2u, 1u)
    CONFIG: vec2u,
}

struct T_BBOX {
    IMGIDX: vec2u,
    MEM: vec2u,  // SEG_BASE, SEG_LEN
    BOX_MIN: vec2u,
    CONFIG: vec2u, // x分量是真实候选数
    PT_A: vec2f,
    PT_B: vec2f,
    PT_C: vec2f,
    PT_D: vec2f,
}

// CAND_QUADS = sorted(itertools.combinations(range(10), 4), key=lambda x: x[::-1])  # 查找表1
// BUCKET = {}
// for QUAD in CAND_QUADS:
//     A, B, C, D = QUAD
//     EDGES = (
//         (A, B),
//         (B, C),
//         (C, D),
//         (D, A)
//     )
    
//     for EDGE in EDGES:
//         if EDGE not in BUCKET:
//             BUCKET[EDGE] = len(BUCKET)

// CAND_EDGES = list(BUCKET.keys())  # 查找表2

// EDGE_2_EDGEID = [255] * 100  # 查找表3
// for EDGE, EDGE_ID in BUCKET.items():
//     i, j = EDGE
//     EDGE_2_EDGEID[i * 10 + j] = EDGE_ID

// x=4: CAND_QUADS[:1],   CAND_EDGES[:4],  边数=4
// x=5: CAND_QUADS[:5],   CAND_EDGES[:10], 边数=10
// x=6: CAND_QUADS[:15],  CAND_EDGES[:18], 边数=18
// x=7: CAND_QUADS[:35],  CAND_EDGES[:28], 边数=28
// x=8: CAND_QUADS[:70],  CAND_EDGES[:40], 边数=40
// x=9: CAND_QUADS[:126], CAND_EDGES[:54], 边数=54
// x=10: CAND_QUADS[:210], CAND_EDGES[:70], 边数=70

// struct T_QUAD_LUT {
//     CAND_QUADS: array<vec4u, 27>, // 每个四边形4元组占16bit
//     CAND_EDGES: array<vec4u, 5>, // 每个有向边2元组占8bit
//     EDGE_2_ID: array<vec4u, 7> // 每个ID占8bit
// }

// 三个uniform查找表，参考上面的python代码
@group(0) @binding(0) var<uniform> UNI_CAND_QUADS: array<vec4u, 27>;
//@group(0) @binding(1) var<uniform> params: T_PARAMS;

@group(0) @binding(2) var<storage, read_write> BUF_BBOX_META: array<T_BBOX>;
@group(0) @binding(3) var<storage, read_write> BUF_PREFIX: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> BUF_TOP10_CAND: array<u32>; // 已按点索引升序
//@group(0) @binding(5) var<storage, read_write> DEBUG: array<vec4u>;

var<workgroup> SHM_CAND: array<u32, 10>;
var<workgroup> SHM_CAND_XY: array<vec2f, 10>;
var<workgroup> SHM_QUAD_LEN: array<u32, 256>;

var<workgroup> SHM_NUM_CANDS: u32;
var<workgroup> SHM_META_MEM: vec2u;
var<workgroup> SHM_BOX_MIN: vec2f;

@compute @workgroup_size(256)
// dispatch_size = NUM_BBOXS
// DISPATCH_B
fn MAX_QUAD(
    @builtin(global_invocation_id) gid: vec3u,
    @builtin(workgroup_id) wid: vec3u,
    @builtin(local_invocation_index) lid: u32
) {
    if (lid == 0u) {
        let META = BUF_BBOX_META[wid.x];
        SHM_META_MEM = META.MEM;
        SHM_BOX_MIN = vec2f(META.BOX_MIN) * 0.5f;
        SHM_NUM_CANDS = META.CONFIG.x;

        if (META.CONFIG.x < 4u) {
            BUF_BBOX_META[wid.x].IMGIDX.x &= 0x7FFFFFFFu; // 置为无效
        }
    }

    workgroupBarrier();

    let NUM_CANDS = SHM_NUM_CANDS;
    if (NUM_CANDS < 4u) {
        return;
    }

    if (lid < NUM_CANDS) {
        let CAND_BASE = wid.x << 7u;
        let SEG_LOCAL_ID = BUF_TOP10_CAND[CAND_BASE + lid];
        SHM_CAND[lid] = SEG_LOCAL_ID;

        let SLOT_IDX = SEG_LOCAL_ID + SHM_META_MEM.x;
        SHM_CAND_XY[lid] = vec2f(GET_XY(SLOT_IDX)) * 0.5f;
    }

    workgroupBarrier();

    // 枚举轮廓上的候选顶点组合
    let LUT_QUAD_END = (
        select(0u, 1u, NUM_CANDS == 4u) |
        select(0u, 5u, NUM_CANDS == 5u) |
        select(0u, 15u, NUM_CANDS == 6u) |
        select(0u, 35u, NUM_CANDS == 7u) |
        select(0u, 70u, NUM_CANDS == 8u) |
        select(0u, 126u, NUM_CANDS == 9u) |
        select(0u, 210u, NUM_CANDS == 10u)
    );

    var KEY = 0u;
    if (lid < LUT_QUAD_END) {
        let PACK_VEC = UNI_CAND_QUADS[lid >> 3u];
        let PACK_U32 = PACK_VEC[(lid >> 1u) & 3u];
        let BIT_OFFSET = (lid & 1u) << 4u;

        let A_ID = extractBits(PACK_U32, BIT_OFFSET, 4u);
        let B_ID = extractBits(PACK_U32, BIT_OFFSET + 4u, 4u);
        let C_ID = extractBits(PACK_U32, BIT_OFFSET + 8u, 4u);
        let D_ID = extractBits(PACK_U32, BIT_OFFSET + 12u, 4u);

        let A = SHM_CAND_XY[A_ID];
        let B = SHM_CAND_XY[B_ID];
        let C = SHM_CAND_XY[C_ID];
        let D = SHM_CAND_XY[D_ID];

        // // 自交，关闭过滤不影响结果。
        // let NG = (
        //     SEGMENTS_INTERSECT(A, B, C, D) ||
        //     SEGMENTS_INTERSECT(B, C, D, A)
        // );

        // if (!NG) {
            // 最大周长
            let LEN_SUM = (
                length(B - A) + 
                length(C - B) +
                length(D - C) +
                length(A - D)
            );

            // 省略符号位，占用低8位，误差约为0.001526%
            // 规约平局时，点索引较大的组合会被丢弃（colex排序的特性）
            KEY = insertBits(
                bitcast<u32>(LEN_SUM) << 1u,
                lid + 1u,
                0u,
                8u
            );
        //}
    }
    
    SHM_QUAD_LEN[lid] = KEY;
    workgroupBarrier();

    // 规约求最大周长
    for (var ACTIVE = 128u; ACTIVE > 0u; ACTIVE >>= 1u) {
        if (lid < ACTIVE) {
            SHM_QUAD_LEN[lid] = max(SHM_QUAD_LEN[lid], SHM_QUAD_LEN[lid + ACTIVE]); // 结果在 SHM[0]
        }
        workgroupBarrier();
    }

    // 输出
    if (lid == 0u) {
        let BEST_PACK = SHM_QUAD_LEN[0];

        // 没有候选，提前退出
        if (BEST_PACK == 0u) {
            BUF_BBOX_META[wid.x].IMGIDX.x &= 0x7FFFFFFFu; // 置为无效
            return;
        }

        let BEST_QUAD = extractBits(BEST_PACK, 0u, 8u) - 1u;

        let PACK_VEC = UNI_CAND_QUADS[BEST_QUAD >> 3u];
        let PACK_U32 = PACK_VEC[(BEST_QUAD >> 1u) & 3u];
        let BIT_OFFSET = (BEST_QUAD & 1u) << 4u;

        let A_ID = extractBits(PACK_U32, BIT_OFFSET, 4u);
        let B_ID = extractBits(PACK_U32, BIT_OFFSET + 4u, 4u);
        let C_ID = extractBits(PACK_U32, BIT_OFFSET + 8u, 4u);
        let D_ID = extractBits(PACK_U32, BIT_OFFSET + 12u, 4u);

        let PT_A = SHM_CAND_XY[A_ID];
        let PT_B = SHM_CAND_XY[B_ID];
        let PT_C = SHM_CAND_XY[C_ID];
        let PT_D = SHM_CAND_XY[D_ID];

        let AB = (PT_B - PT_A);
        let BC = (PT_C - PT_B);
        let CD = (PT_D - PT_C);
        let DA = (PT_A - PT_D);

        let CENT_AB = AB * 0.5f;
        let CENT_BC = BC * 0.5f;
        let CENT_CD = CD * 0.5f;
        let CENT_DA = DA * 0.5f;

        let DIFF_H = CENT_BC - CENT_DA;
        let DIFF_V = CENT_CD - CENT_AB;

        let LEN_H_SQR = dot(DIFF_H, DIFF_H);
        let LEN_V_SQR = dot(DIFF_V, DIFF_V);

        let MAX = max(LEN_H_SQR, LEN_V_SQR);
        let MIN = min(LEN_H_SQR, LEN_V_SQR);

        let RATIO = MAX / MIN;

        // 0.86f 当相邻向量的夹角小于 30.7d 或大于 149.3d 时
        let MAX_DOT = 0.9f; // 25.84d

        if (
            abs(dot(normalize(DA), normalize(AB))) > MAX_DOT ||
            abs(dot(normalize(AB), normalize(BC))) > MAX_DOT ||
            abs(dot(normalize(BC), normalize(CD))) > MAX_DOT ||
            abs(dot(normalize(CD), normalize(DA))) > MAX_DOT ||
            RATIO > 4f ||
            MIN < 1024f // 最小32像素
        ) {
            BUF_BBOX_META[wid.x].IMGIDX.x &= 0x7FFFFFFFu; // 置为无效
            return;
        }

        let BOX_MIN = SHM_BOX_MIN;
        BUF_BBOX_META[wid.x].PT_A = PT_A + BOX_MIN;
        BUF_BBOX_META[wid.x].PT_B = PT_B + BOX_MIN;
        BUF_BBOX_META[wid.x].PT_C = PT_C + BOX_MIN;
        BUF_BBOX_META[wid.x].PT_D = PT_D + BOX_MIN;
    }
}

fn GET_XY(SLOT_IDX: u32) -> vec2u {
    let M = BUF_PREFIX[SLOT_IDX];
    if (SLOT_IDX > 0u) {
        return M - BUF_PREFIX[SLOT_IDX - 1u];
    }

    return M;
}

// fn CROSS2(A: vec2f, B: vec2f, C: vec2f) -> f32 {
//     let AB = B - A;
//     let AC = C - A;
//     return AB.x * AC.y - AB.y * AC.x;
// }

// fn SEGMENTS_INTERSECT(A: vec2f, B: vec2f, C: vec2f, D: vec2f) -> bool {
//     let C1 = CROSS2(A, B, C);
//     let C2 = CROSS2(A, B, D);
//     let C3 = CROSS2(C, D, A);
//     let C4 = CROSS2(C, D, B);

//     return (C1 * C2 < 0.0) && (C3 * C4 < 0.0);
// }