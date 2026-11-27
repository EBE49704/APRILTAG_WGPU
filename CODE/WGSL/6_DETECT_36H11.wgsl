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

@group(0) @binding(0) var<uniform> UNI_36H11_NONROT: array<vec4u, 294>;
@group(0) @binding(1) var<uniform> params: T_PARAMS;
@group(0) @binding(2) var<storage, read_write> BUF_BBOX_META: array<T_BBOX>;
@group(0) @binding(3) var TEX_UNDIST: texture_2d_array<f32>;
@group(0) @binding(4) var smp: sampler;
//@group(0) @binding(7) var<storage, read_write> DEBUG: array<vec4u>;

// TAG_36h11
// 外圈白色，10x10, 10+9+9+8=36格
// 内圈黑色，8x8, 8+7+7+6=28格
// 数据区域，6x6 = 36格
var<workgroup> SHM_HOMO: mat3x3<f32>;
var<workgroup> SHM_CELL: array<f32, 100>;

var<workgroup> SHM_PAYLOAD_LO: atomic<u32>;
var<workgroup> SHM_PAYLOAD_HI: atomic<u32>;

var<workgroup> SHM_R0: vec2u;
var<workgroup> SHM_R90: vec2u;
var<workgroup> SHM_R180: vec2u;
var<workgroup> SHM_R270: vec2u;

var<workgroup> SHM_HAMMING: array<u32, 128>;

var<workgroup> SHM_IMGIDX: u32;
var<workgroup> SHM_VALID: u32;

@compute @workgroup_size(128)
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

        atomicStore(&SHM_PAYLOAD_LO, 0u);
        atomicStore(&SHM_PAYLOAD_HI, 0u);
    }

    workgroupBarrier();

    if (SHM_VALID == 0u) {
        return;
    }

    // 单点采样
    if (lid < 100u) {
        let XY = vec2u(
            lid % 10u,
            lid / 10u
        );

        let UV = (vec2f(XY) - vec2f(0.5f)) * 0.125f; // 除8f

        let IMG_XY = TAG_TO_IMG(SHM_HOMO, UV);

        // IMG_XY 是像素索引坐标，而texel中心位于 (i + 0.5)，故采样前统一加半个像素
        let TEX_XY = IMG_XY + vec2f(0.5f);

        let LANE_IDX = SHM_IMGIDX & 3u;
        let PIX_VAL = textureSampleLevel(TEX_UNDIST, smp, TEX_XY * params.INV_SIZE, SHM_IMGIDX >> 2u, 0f)[LANE_IDX];

        // 分类处理
        // 数据区域：TYPE <= 2；内圈黑色：TYPE == 3；外圈白色：TYPE == 4
        let p = vec2i(XY);
        let layer = min(
            min(p.x, p.y),
            min(9i - p.x, 9i - p.y)
        );
        let TYPE = 4i - layer;

        let CONF = (
            select(vec2u(0u), vec2u(8u, 36u), TYPE == 3i) |
            select(vec2u(0u), vec2u(10u, 64u), TYPE == 4i)
        );

        let RING_IDX = CALC_RING(XY - vec2u(u32(TYPE == 3i)), CONF.x);

        let DATA_XY = XY - vec2u(2u);
        let DATA_IDX = DATA_XY.y * 6u + DATA_XY.x;

        let WRITE_IDX = select(DATA_IDX, RING_IDX, TYPE > 2i) + CONF.y;
        SHM_CELL[WRITE_IDX] = PIX_VAL;
    }

    workgroupBarrier();

    // 中值滤波
    var MED = 0f;
    var CELL_IDX = 0u;
    if (lid < 64u) {
        let IS_OUTER = lid >= 28u;
        let BASE = select(36u, 64u, IS_OUTER);
        let N = select(28u, 36u, IS_OUTER);
        let R = lid - select(0u, 28u, IS_OUTER); // 环内序号

        CELL_IDX = BASE + R;

        let PREV = SHM_CELL[BASE + ((R + N - 1u) % N)];
        let CUR  = SHM_CELL[CELL_IDX];
        let NEXT = SHM_CELL[BASE + ((R + 1u) % N)];

        MED = max(min(PREV, CUR), min(max(PREV, CUR), NEXT));
    }

    workgroupBarrier();

    if (lid < 64u) {
        SHM_CELL[CELL_IDX] = MED;
    }

    workgroupBarrier();

    // 计算中灰阈值
    if (lid < 36u) {
        let XY = vec2u(
            lid % 6u,
            lid / 6u
        );

        let B_TOP = SHM_CELL[
            CALC_RING(vec2u(XY.x + 1u, 0u), 8u) + 36u
        ];

        let B_BOTTOM = SHM_CELL[
            CALC_RING(vec2u(XY.x + 1u, 7u), 8u) + 36u
        ];

        let B_LEFT = SHM_CELL[
            CALC_RING(vec2u(0u, XY.y + 1u), 8u) + 36u
        ];

        let B_RIGHT = SHM_CELL[
            CALC_RING(vec2u(7u, XY.y + 1u), 8u) + 36u
        ];

        let W_TOP = SHM_CELL[
            CALC_RING(vec2u(XY.x + 2u, 0u), 10u) + 64u
        ];

        let W_BOTTOM = SHM_CELL[
            CALC_RING(vec2u(XY.x + 2u, 9u), 10u) + 64u
        ];

        let W_LEFT = SHM_CELL[
            CALC_RING(vec2u(0u, XY.y + 2u), 10u) + 64u
        ];

        let W_RIGHT = SHM_CELL[
            CALC_RING(vec2u(9u, XY.y + 2u), 10u) + 64u
        ];

        let B_MIX_H = mix(B_LEFT, B_RIGHT, f32(XY.x + 1u) / 7f);
        let B_MIX_V = mix(B_TOP, B_BOTTOM, f32(XY.y + 1u) / 7f);

        let W_MIX_H = mix(W_LEFT, W_RIGHT, f32(XY.x + 2u) / 9f);
        let W_MIX_V = mix(W_TOP, W_BOTTOM, f32(XY.y + 2u) / 9f);

        let GRAY_THR = (B_MIX_H + B_MIX_V + W_MIX_H + W_MIX_V) * 0.25f;

        let VAL = SHM_CELL[lid];
        let BIT = u32(VAL > GRAY_THR);

        let IS_HI = lid > 31u;
        atomicOr(&SHM_PAYLOAD_LO, (BIT & u32(!IS_HI)) << lid);
        atomicOr(&SHM_PAYLOAD_HI, (BIT & u32(IS_HI)) << select(0u, lid - 32u, IS_HI));

        // // DEBUG
        // if (SHM_IMGIDX == 15u) {
        //     let UV = ((vec2f(XY) + vec2f(2f)) - vec2f(0.5f)) * 0.125f; // 除8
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

    if (lid == 0u) {
        let LO = atomicLoad(&SHM_PAYLOAD_LO);
        let HI = atomicLoad(&SHM_PAYLOAD_HI);

        let R0 = vec2u(LO, HI);
        let R90 = rot90CW(R0);

        SHM_R180 = rot180(R0);
        SHM_R270 = rot180(R90);
        SHM_R0 = R0;
        SHM_R90 = R90;
    }

    workgroupBarrier();

    // 穷举匹配（128线程版本）
    // 共587个ID
    var KEY = 0xFFFFFFFFu;
    for (var i = 0u; i < 4u; i += 1u) {
        let OFFSET = i << 7u;
        let TAGID = lid + OFFSET;
        let PACK_IDX = TAGID >> 1u;
        let LANE_IDX = (TAGID & 1u) << 1u;

        let PACK_VEC = UNI_36H11_NONROT[PACK_IDX];
        let TAG = vec2u(
            PACK_VEC[LANE_IDX],
            PACK_VEC[LANE_IDX + 1u]
        );

        let H0 = countOneBits(TAG ^ SHM_R0);
        let H90 = countOneBits(TAG ^ SHM_R90);
        let H180 = countOneBits(TAG ^ SHM_R180);
        let H270 = countOneBits(TAG ^ SHM_R270);

        let K0 = ((H0.x + H0.y) << 26u); // 6bit

        let K90 = (
            ((H90.x + H90.y) << 26u) |
            (1u << 24u)
        );

        let K180 = (
            ((H180.x + H180.y) << 26u) |
            (2u << 24u)
        );

        let K270 = (
            ((H270.x + H270.y) << 26u) |
            (3u << 24u)
        );

        let MIN = min(
            min(K0, K90),
            min(K180, K270)
        );

        KEY = min(
            KEY,
            MIN | TAGID // 10bit
        );
    }

    if (lid < 75u) {
        let TAGID = lid + 512u;
        let PACK_IDX = TAGID >> 1u;
        let LANE_IDX = (TAGID & 1u) << 1u;

        let PACK_VEC = UNI_36H11_NONROT[PACK_IDX];
        let TAG = vec2u(
            PACK_VEC[LANE_IDX],
            PACK_VEC[LANE_IDX + 1u]
        );

        let H0 = countOneBits(TAG ^ SHM_R0);
        let H90 = countOneBits(TAG ^ SHM_R90);
        let H180 = countOneBits(TAG ^ SHM_R180);
        let H270 = countOneBits(TAG ^ SHM_R270);

        let K0 = ((H0.x + H0.y) << 26u); // 6bit

        let K90 = (
            ((H90.x + H90.y) << 26u) |
            (1u << 24u)
        );

        let K180 = (
            ((H180.x + H180.y) << 26u) |
            (2u << 24u)
        );

        let K270 = (
            ((H270.x + H270.y) << 26u) |
            (3u << 24u)
        );

        let MIN = min(
            min(K0, K90),
            min(K180, K270)
        );

        KEY = min(
            KEY,
            MIN | TAGID // 10bit
        );
    }

    SHM_HAMMING[lid] = KEY;

    workgroupBarrier();

    // 规约求最小汉明距离（128数组版本）
    for (var ACTIVE = 64u; ACTIVE > 0u; ACTIVE >>= 1u) {
        if (lid < ACTIVE) {
            SHM_HAMMING[lid] = min(SHM_HAMMING[lid], SHM_HAMMING[lid + ACTIVE]); // 结果在 SHM[0]
        }
        workgroupBarrier();
    }

    // 输出
    if (lid == 0u) {
        let PACK = SHM_HAMMING[0];
        let MIN_HAMMING = extractBits(PACK, 26u, 6u);
        if (MIN_HAMMING > 2u) {
            BUF_BBOX_META[BBOX_ID].IMGIDX.x &= 0x7FFFFFFFu;  // 置为无效
            return;
        }

        let ROT = extractBits(PACK, 24u, 2u);
        let TAG_ID = extractBits(PACK, 0u, 10u);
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

fn rot180(v: vec2<u32>) -> vec2<u32> {
    // 分别逆序两个 32 位字
    let r = reverseBits(v);

    // 相当于 64 位逆序后再右移 28 位，只保留有效的 36 位
    return vec2<u32>(
        (r.y >> 28u) | (r.x << 4u),
        r.x >> 28u
    );
}

// 输入只保留 bit 0、6、12、18、24、30，
// 输出将它们依次压缩到 bit 0～5。
fn gather6(x: u32) -> u32 {
    return (((x & 0x41041041u) * 0x02108421u) >> 25u) & 0x3fu;
}

fn rot90CW(v: vec2<u32>) -> vec2<u32> {
    // 原图的 6 个行组
    let r0 =  v.x         & 0x3fu;
    let r1 = (v.x >>  6u) & 0x3fu;
    let r2 = (v.x >> 12u) & 0x3fu;
    let r3 = (v.x >> 18u) & 0x3fu;
    let r4 = (v.x >> 24u) & 0x3fu;
    let r5 = (v.x >> 30u) | ((v.y & 0x0fu) << 2u);

    // w：原图上下翻转，但每行内部的 bit 顺序不变。
    // w 的第 0～5 行依次为 r5、r4、r3、r2、r1、r0。
    let wlo = r5
            | (r4 << 6u)
            | (r3 << 12u)
            | (r2 << 18u)
            | (r1 << 24u)
            | ((r0 & 3u) << 30u);

    let whi = r0 >> 2u;

    // 转置：逐列读取并压缩。
    // whi 的移位用于补上跨越 v.x/v.y 边界的最后一个 bit。
    let c0 = gather6(wlo);
    let c1 = gather6(wlo >> 1u);
    let c2 = gather6((wlo >> 2u) | (whi << 30u));
    let c3 = gather6((wlo >> 3u) | (whi << 29u));
    let c4 = gather6((wlo >> 4u) | (whi << 28u));
    let c5 = gather6((wlo >> 5u) | (whi << 27u));

    let lo = c0
           | (c1 << 6u)
           | (c2 << 12u)
           | (c3 << 18u)
           | (c4 << 24u)
           | ((c5 & 3u) << 30u);

    let hi = (c5 >> 2u) & 0x0fu;

    return vec2<u32>(lo, hi);
}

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