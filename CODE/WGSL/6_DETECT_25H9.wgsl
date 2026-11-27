// 注意，已从双倍坐标系恢复到普通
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

@group(0) @binding(0) var<uniform> UNI_25H9_ROT4: array<vec4u, 35>;
@group(0) @binding(1) var<uniform> params: T_PARAMS;
@group(0) @binding(2) var<storage, read_write> BUF_BBOX_META: array<T_BBOX>;
@group(0) @binding(3) var TEX_UNDIST: texture_2d_array<f32>;
@group(0) @binding(4) var smp: sampler;
// @group(0) @binding(7) var<storage, read_write> DEBUG: array<vec4u>;

// TAG_25H9
// 外圈白色，9x9, 9+8+8+7=32格
// 内圈黑色，7x7, 7+6+6+5=24格
// 数据区域，5x5 = 25格
var<workgroup> SHM_HOMO: mat3x3<f32>;
var<workgroup> SHM_CELL: array<f32, 81>;
var<workgroup> SHM_PAYLOAD: atomic<u32>;

var<workgroup> SHM_HAMMING: array<u32, 128>;

var<workgroup> SHM_VALID: u32;
var<workgroup> SHM_IMGIDX: u32;

@compute @workgroup_size(81)
// dispatch_size = NUM_BBOXS
// DISPATCH_B
fn TAG_DETECT(
    @builtin(global_invocation_id) gid: vec3u,
    @builtin(workgroup_id) wid: vec3u,
    @builtin(local_invocation_index) lid: u32
) {
    let BBOX_ID = wid.x;    
    if (lid == 0u) {
        let META = BUF_BBOX_META[BBOX_ID];
        SHM_VALID = extractBits(META.IMGIDX.x, 31u, 1u);
        SHM_IMGIDX = extractBits(META.IMGIDX.x, 0u, 31u);

        SHM_HOMO = CALC_HOMO(
            META.PT_A,
            META.PT_B,
            META.PT_C,
            META.PT_D,
        );

        atomicStore(&SHM_PAYLOAD, 0u);
        // SHM_HAMMING[0u] = 0xFFFFFFFFu; // 若触发跳过无效内容，返回此默认值
    }

    workgroupBarrier();

    if (SHM_VALID == 0u) {
        return;
    }

    // 单点采样
    if (lid < 81u) {
        let XY = vec2u(
            lid % 9u,
            lid / 9u
        );

        let UV = (vec2f(XY) - vec2f(0.5f)) / 7f;
        let IMG_XY = TAG_TO_IMG(SHM_HOMO, UV);

        // IMG_XY 是像素索引坐标，而texel中心位于 (i + 0.5)，故采样前统一加半个像素
        let TEX_XY = IMG_XY + vec2f(0.5f);
        
        // 尚未确认多次采样是否有助于鲁棒性，可能损失性能。
        let LAYER = SHM_IMGIDX >> 2u;
        let LANE_IDX = SHM_IMGIDX & 3u;

        // var DATA = textureSampleLevel(TEX_UNDIST, smp, (TEX_XY - vec2f(1f, 0f)) * params.INV_SIZE, LAYER, 0f);
        // DATA += textureSampleLevel(TEX_UNDIST, smp, (TEX_XY + vec2f(1f, 0f)) * params.INV_SIZE, LAYER, 0f);
        // DATA += textureSampleLevel(TEX_UNDIST, smp, (TEX_XY - vec2f(0f, 1f)) * params.INV_SIZE, LAYER, 0f);
        // DATA += textureSampleLevel(TEX_UNDIST, smp, (TEX_XY + vec2f(0f, 1f)) * params.INV_SIZE, LAYER, 0f);
        //let PIX_VAL = DATA[LANE_IDX] * 0.25f;
        
        let PIX_VAL = textureSampleLevel(TEX_UNDIST, smp, TEX_XY * params.INV_SIZE, LAYER, 0f)[LANE_IDX];
        

        // 分类处理
        // 数据区域：TYPE <= 2；内圈黑色：TYPE == 3；外圈白色：TYPE == 4
        let DIFF = abs(vec2i(XY) - vec2i(4i));
        let TYPE = max(DIFF.x, DIFF.y);

        let CONF = (
            select(vec2u(0u), vec2u(7u, 25u), TYPE == 3i) |
            select(vec2u(0u), vec2u(9u, 49u), TYPE == 4i)
        );

        let RING_IDX = CALC_RING(XY - vec2u(u32(TYPE == 3i)), CONF.x);

        let DATA_XY = XY - vec2u(2u);
        let DATA_IDX = DATA_XY.y * 5u + DATA_XY.x;

        let WRITE_IDX = select(DATA_IDX, RING_IDX, TYPE > 2i) + CONF.y;
        SHM_CELL[WRITE_IDX] = PIX_VAL;
    }

    workgroupBarrier();

    // 中值滤波
    var MED = 0f;
    var CELL_IDX = 0u;
    if (lid < 56u) {
        let IS_OUTER = lid >= 24u;
        let BASE = select(25u, 49u, IS_OUTER);
        let N = select(24u, 32u, IS_OUTER);
        let R = lid - select(0u, 24u, IS_OUTER); // 环内序号

        CELL_IDX = BASE + R;

        let PREV = SHM_CELL[BASE + ((R + N - 1u) % N)];
        let CUR  = SHM_CELL[CELL_IDX];
        let NEXT = SHM_CELL[BASE + ((R + 1u) % N)];

        MED = max(min(PREV, CUR), min(max(PREV, CUR), NEXT));
    }

    workgroupBarrier();

    if (lid < 56u) {
        SHM_CELL[CELL_IDX] = MED;
    }

    workgroupBarrier();

    // 计算中灰阈值
    if (lid < 25u) {
        let XY = vec2u(
            lid % 5u,
            lid / 5u
        );

        let B_TOP = SHM_CELL[
            CALC_RING(vec2u(XY.x + 1u, 0u), 7u) + 25u
        ];

        let B_BOTTOM = SHM_CELL[
            CALC_RING(vec2u(XY.x + 1u, 6u), 7u) + 25u
        ];

        let B_LEFT = SHM_CELL[
            CALC_RING(vec2u(0u, XY.y + 1u), 7u) + 25u
        ];

        let B_RIGHT = SHM_CELL[
            CALC_RING(vec2u(6u, XY.y + 1u), 7u) + 25u
        ];

        let W_TOP = SHM_CELL[
            CALC_RING(vec2u(XY.x + 2u, 0u), 9u) + 49u
        ];

        let W_BOTTOM = SHM_CELL[
            CALC_RING(vec2u(XY.x + 2u, 8u), 9u) + 49u
        ];

        let W_LEFT = SHM_CELL[
            CALC_RING(vec2u(0u, XY.y + 2u), 9u) + 49u
        ];

        let W_RIGHT = SHM_CELL[
            CALC_RING(vec2u(8u, XY.y + 2u), 9u) + 49u
        ];

        let B_MIX_H = mix(B_LEFT, B_RIGHT, f32(XY.x + 1u) / 6f);
        let B_MIX_V = mix(B_TOP, B_BOTTOM, f32(XY.y + 1u) / 6f);

        let W_MIX_H = mix(W_LEFT, W_RIGHT, f32(XY.x + 2u) * 0.125f); //除8
        let W_MIX_V = mix(W_TOP, W_BOTTOM, f32(XY.y + 2u) * 0.125f);

        let GRAY_THR = (B_MIX_H + B_MIX_V + W_MIX_H + W_MIX_V) * 0.25f;

        let VAL = SHM_CELL[lid];
        let BIT = u32(VAL > GRAY_THR);
        atomicOr(&SHM_PAYLOAD, BIT << lid);

        // // DEBUG
        // if (SHM_IMGIDX == 0u) {
        //     let UV = ((vec2f(XY) + vec2f(2f)) - vec2f(0.5f)) / 7f;
        //     let IMG_XY = TAG_TO_IMG(SHM_HOMO, UV);

        //     let UINT8 = select(
        //         vec4u(0u, 0u, 255u, 255u),
        //         vec4u(255u, 255u, 0u, 255u),
        //         VAL > GRAY_THR
        //     );

        //     DRAW_POINT(IMG_XY, UINT8);
        // }
    }

    workgroupBarrier();

    // 穷举匹配（81线程版本）
    let PAYLOAD = atomicLoad(&SHM_PAYLOAD);

    // // 跳过无效内容
    // // MIN0, MIN1, MAX0, MAX1
    // // 9, 9, 16, 16
    // let CNT_BIT1 = countOneBits(PAYLOAD);
    // let CNT_BIT0 = countOneBits(~PAYLOAD & 0x1FFFFFFu);

    // // 允许1bit误差
    // if (
    //     CNT_BIT0 >= 8u &&
    //     CNT_BIT0 <= 17u &&
    //     CNT_BIT1 >= 8u &&
    //     CNT_BIT1 <= 17u
    // ) {
    let TAGID = lid >> 2u;
    let LANE_IDX = lid & 3u;

    let CASE = UNI_25H9_ROT4[TAGID][LANE_IDX];

    let HAMMING = countOneBits(CASE ^ PAYLOAD); 
    let KEY_A = (
        (HAMMING << 27u) |  // 最大25，高5bit
        (LANE_IDX << 25u) | // 旋转，2bit
        TAGID // 最大35，6bit
    );

    SHM_HAMMING[lid] = KEY_A;

    if (lid < 59u) {
        let OFFSET = lid + 81u;
        let TAGID = OFFSET >> 2u;
        let LANE_IDX = OFFSET & 3u;

        let CASE = UNI_25H9_ROT4[TAGID][LANE_IDX];

        let HAMMING = countOneBits(CASE ^ PAYLOAD); 
        let KEY_B = (
            (HAMMING << 27u) |  // 最大25，高5bit
            (LANE_IDX << 25u) | // 旋转，2bit
            TAGID // 最大35，6bit
        );

        let TARGET = select(lid + 69u, lid, lid < 12u);
        SHM_HAMMING[TARGET] = select(KEY_B, min(KEY_A, KEY_B), lid < 12u);
    }

    workgroupBarrier();

    // 规约求最小汉明距离（128数组版本）
    for (var ACTIVE = 64u; ACTIVE > 0u; ACTIVE >>= 1u) {
        if (lid < ACTIVE) {
            SHM_HAMMING[lid] = min(SHM_HAMMING[lid], SHM_HAMMING[lid + ACTIVE]); // 结果在 SHM[0]
        }
        workgroupBarrier();
    }
    //}

    
    // 输出
    if (lid == 0u) {
        let PACK = SHM_HAMMING[0];
        let MIN_HAMMING = extractBits(PACK, 27u, 5u);
        if (MIN_HAMMING > 2u) {
            BUF_BBOX_META[BBOX_ID].IMGIDX.x &= 0x7FFFFFFFu; // 置为无效
            return;
        }

        let ROT = extractBits(PACK, 25u, 2u);
        let TAG_ID = extractBits(PACK, 0u, 6u);
        let META = BUF_BBOX_META[BBOX_ID];

        // case0时，图像左上角为点A，点序顺时针，旋转顺时针
        switch ROT {
            case 1u: {
                BUF_BBOX_META[BBOX_ID].PT_A = META.PT_D;
                BUF_BBOX_META[BBOX_ID].PT_B = META.PT_A;
                BUF_BBOX_META[BBOX_ID].PT_C = META.PT_B;
                BUF_BBOX_META[BBOX_ID].PT_D = META.PT_C;
            }

            case 2u: {
                BUF_BBOX_META[BBOX_ID].PT_A = META.PT_C;
                BUF_BBOX_META[BBOX_ID].PT_B = META.PT_D;
                BUF_BBOX_META[BBOX_ID].PT_C = META.PT_A;
                BUF_BBOX_META[BBOX_ID].PT_D = META.PT_B;
            }

            case 3u: {
                BUF_BBOX_META[BBOX_ID].PT_A = META.PT_B;
                BUF_BBOX_META[BBOX_ID].PT_B = META.PT_C;
                BUF_BBOX_META[BBOX_ID].PT_C = META.PT_D;
                BUF_BBOX_META[BBOX_ID].PT_D = META.PT_A;
            }

            default: {}
        }

        BUF_BBOX_META[BBOX_ID].IMGIDX.y = TAG_ID;
    }
}

// fn DRAW_POINT(XY: vec2f, UINT8: vec4u) {
//     let UINT_XY = vec2u(round(XY));
//     let IDX = (UINT_XY.y * params.SIZE.x) + UINT_XY.x;
//     DEBUG[IDX] = UINT8;
//     DEBUG[IDX + 1u] = UINT8;
//     DEBUG[IDX - 1u] = UINT8;
//     DEBUG[IDX + params.SIZE.x] = UINT8;
//     DEBUG[IDX + params.SIZE.x + 1u] = UINT8;
//     DEBUG[IDX + params.SIZE.x - 1u] = UINT8;
//     DEBUG[IDX - params.SIZE.x] = UINT8;
//     DEBUG[IDX - params.SIZE.x + 1u] = UINT8;
//     DEBUG[IDX - params.SIZE.x - 1u] = UINT8;
// }

fn CALC_RING(XY: vec2u, N: u32) -> u32 {
    let M = N - 1u;
    return select(
        select(
            select(4u * M - XY.y, 3u * M - XY.x, XY.y == M),
            M + XY.y,
            XY.x == M
        ),
        XY.x,
        XY.y == 0u
    );
}

// 直接使用 mat3x3f 代替自定义结构体（列主序）
fn CALC_HOMO(
    P0: vec2f,
    P1: vec2f,
    P2: vec2f,
    P3: vec2f,
) -> mat3x3<f32> {
    let DX1 = P1.x - P2.x;
    let DX2 = P3.x - P2.x;
    let DX3 = P0.x - P1.x + P2.x - P3.x;
    let DY1 = P1.y - P2.y;
    let DY2 = P3.y - P2.y;
    let DY3 = P0.y - P1.y + P2.y - P3.y;

    let DENOM = DX1 * DY2 - DX2 * DY1;
    let G = (DX3 * DY2 - DX2 * DY3) / DENOM;
    let H = (DX1 * DY3 - DX3 * DY1) / DENOM;

    let A = P1.x - P0.x + G * P1.x;
    let B = P3.x - P0.x + H * P3.x;
    let D = P1.y - P0.y + G * P1.y;
    let E = P3.y - P0.y + H * P3.y;

    // 按列构造 mat3x3f
    return mat3x3<f32>(
        vec3f(A, D, G),   // 第 0 列
        vec3f(B, E, H),   // 第 1 列
        vec3f(P0.x, P0.y, 1.0)  // 第 2 列
    );
}

fn TAG_TO_IMG(H: mat3x3<f32>, UV: vec2f) -> vec2f {
    // 矩阵 × 向量（齐次坐标）
    let P = H * vec3f(UV, 1.0);
    return P.xy / P.z;
}


