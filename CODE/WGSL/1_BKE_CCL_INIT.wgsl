struct T_PARAMS {
    SIZE: vec2u,
    INV_SIZE: vec2f,
    SIZE4x4: vec2u, // ceil(W / 4), ceil(H / 4)
    SIZE8x4: vec2u, // ceil(W / 8), ceil(H / 4)
    SIZE2x2: vec2u, // SIZE8x4 << vec2u(2u, 1u)
    CONFIG: vec2u,
}

const UMAX = 0xFFFFFFFFu;

@group(0) @binding(0) var<uniform> params: T_PARAMS; // python侧传入
@group(0) @binding(1) var TEX_PACKS: texture_2d_array<u32>;
@group(0) @binding(2) var<storage, read_write> BUF_LABEL: array<vec4u>; // 以soa形式存储每个layer
@group(0) @binding(3) var TEXW_2x2META: texture_storage_2d_array<rgba16uint, write>;

// dispatch_workgroups = (ceil(PACK_W / 8), ceil(PACK_H / 8), NUM_RGBA_LAYER)
// WG_PACK
@compute @workgroup_size(8, 8, 1)
fn INIT_LABEL(
    @builtin(global_invocation_id) gid: vec3u
) {
    if (any(gid.xy >= params.SIZE8x4)) {
        return;
    }

    let PACK_TL = READ_TEX_v4(TEX_PACKS, params.SIZE8x4, gid.xy - vec2u(1u), gid.z, gid.xy);
    let PACK_T = READ_TEX_v4(TEX_PACKS, params.SIZE8x4, gid.xy - vec2u(0u, 1u), gid.z, gid.xy);
    let PACK_TR = READ_TEX_v4(TEX_PACKS, params.SIZE8x4, gid.xy + vec2u(1u, UMAX), gid.z, gid.xy);
    let PACK_L = READ_TEX_v4(TEX_PACKS, params.SIZE8x4, gid.xy - vec2u(1u, 0u), gid.z, gid.xy);
    let PACK_C = textureLoad(TEX_PACKS, gid.xy, gid.z, 0i);
    let PACK_R = READ_TEX_v4(TEX_PACKS, params.SIZE8x4, gid.xy + vec2u(1u, 0u), gid.z, gid.xy);
    let PACK_B = READ_TEX_v4(TEX_PACKS, params.SIZE8x4, gid.xy + vec2u(0u, 1u), gid.z, gid.xy);
    
    // 对应方向是否有邻居
    let NB_T = (
        (PACK_T >> vec4u(24u)) |
        (PACK_C << vec4u(8u))
    );

    let NB_L = (
        ((PACK_L & vec4u(0x80808080u)) >> vec4u(7u)) |
        ((PACK_C & vec4u(0x7F7F7F7Fu)) << vec4u(1u))
    );

    let NB_R = (
        ((PACK_R & vec4u(0x01010101u)) << vec4u(7u)) |
        ((PACK_C & vec4u(0xFEFEFEFEu)) >> vec4u(1u))
    );

    let NB_B = (
        (PACK_B << vec4u(24u)) |
        (PACK_C >> vec4u(8u))
    );

    // 仅当当前像素为真时才检测邻居
    let T = NB_T & PACK_C;
    let L = NB_L & PACK_C;
    let TL = (
        ((NB_T & vec4u(0x7F7F7F7Fu)) << vec4u(1u)) |
        (NB_L << vec4u(8u)) |
        ((PACK_TL & vec4u(0x80000000u)) >> vec4u(31u))
    ) & PACK_C;

    let TR = (
        ((NB_T & vec4u(0xFEFEFEFEu)) >> vec4u(1u)) |
        (NB_R << vec4u(8u)) |
        ((PACK_TR & vec4u(0x01000000u)) >> vec4u(17u))
    ) & PACK_C;

    // 合并状态，每个2x2tile的结果在bit 0，2，4，6，16，18，20，22
    let CD_OR_AB = (PACK_C >> vec4u(8u)) | PACK_C;
    let ANY_ABCD = (CD_OR_AB >> vec4u(1u)) | CD_OR_AB; // tile中任意一个bit为1，结果输出1

    // // 4连通的写法
    // let ANY_T = T | (T >> vec4u(1u));
    // let ANY_L = L | (L >> vec4u(8u));

    // 8连通的写法
    let ANY_T = (PACK_C | (PACK_C >> vec4u(1u))) & (NB_T | (NB_T >> vec4u(1u))); // 若当前tile的AB任意为前景，上邻TILE的CD任意为前景，结果输出1
    let ANY_L = CD_OR_AB & (NB_L | (NB_L >> vec4u(8u))); // 若当前tile的AC任意为前景，左邻TILE的BD任意为前景，结果输出1

    let TILE_XY = gid.xy << vec2u(2u, 1u); // 8x4分块转2x2分块
    let LAYER_OFF = (gid.z * params.CONFIG.y) << 2u; // u32视图下的索引，每个layer有rgba4张图像，CONFIG.y是单张块数
    
    // 选择父节点，参考BKE算法
    let PARENT_0 = select(
        select(
            select(
                select(
                    select(
                        vec4u(UMAX), // 无效值
                        CALC_ID(TILE_XY, 0u, 3u, LAYER_OFF) + 1u, // 自身tile id
                        HAS_BIT(ANY_ABCD, 0u),
                    ),
                    CALC_ID(TILE_XY, 0u, 3u, LAYER_OFF), // 左邻tile id
                    HAS_BIT(ANY_L, 0u)
                ),
                CALC_ID(TILE_XY, 0u, 2u, LAYER_OFF),
                HAS_BIT(TR, 1u) // 此处偏移量不同
            ),
            CALC_ID(TILE_XY, 0u, 1u, LAYER_OFF),
            HAS_BIT(ANY_T, 0u)
        ),
        CALC_ID(TILE_XY, 0u, 0u, LAYER_OFF),
        HAS_BIT(TL, 0u)
    );

    let PARENT_1 = select(
        select(
            select(
                select(
                    select(
                        vec4u(UMAX),
                        CALC_ID(TILE_XY, 1u, 3u, LAYER_OFF) + 1u,
                        HAS_BIT(ANY_ABCD, 2u),
                    ),
                    PARENT_0, // ANY_L确保PARENT_0有效
                    HAS_BIT(ANY_L, 2u)
                ),
                CALC_ID(TILE_XY, 1u, 2u, LAYER_OFF),
                HAS_BIT(TR, 3u)
            ),
            CALC_ID(TILE_XY, 1u, 1u, LAYER_OFF),
            HAS_BIT(ANY_T, 2u)
        ),
        CALC_ID(TILE_XY, 1u, 0u, LAYER_OFF),
        HAS_BIT(TL, 2u)
    );

    let PARENT_2 = select(
        select(
            select(
                select(
                    select(
                        vec4u(UMAX),
                        CALC_ID(TILE_XY, 2u, 3u, LAYER_OFF) + 1u,
                        HAS_BIT(ANY_ABCD, 4u),
                    ),
                    PARENT_1,
                    HAS_BIT(ANY_L, 4u)
                ),
                CALC_ID(TILE_XY, 2u, 2u, LAYER_OFF),
                HAS_BIT(TR, 5u)
            ),
            CALC_ID(TILE_XY, 2u, 1u, LAYER_OFF),
            HAS_BIT(ANY_T, 4u)
        ),
        CALC_ID(TILE_XY, 2u, 0u, LAYER_OFF),
        HAS_BIT(TL, 4u)
    );

    let PARENT_3 = select(
        select(
            select(
                select(
                    select(
                        vec4u(UMAX),
                        CALC_ID(TILE_XY, 3u, 3u, LAYER_OFF) + 1u,
                        HAS_BIT(ANY_ABCD, 6u),
                    ),
                    PARENT_2,
                    HAS_BIT(ANY_L, 6u)
                ),
                CALC_ID(TILE_XY, 3u, 2u, LAYER_OFF),
                HAS_BIT(TR, 7u)
            ),
            CALC_ID(TILE_XY, 3u, 1u, LAYER_OFF),
            HAS_BIT(ANY_T, 6u)
        ),
        CALC_ID(TILE_XY, 3u, 0u, LAYER_OFF),
        HAS_BIT(TL, 6u)
    );

    let PARENT_4 = select(
        select(
            select(
                select(
                    select(
                        vec4u(UMAX),
                        CALC_ID(TILE_XY, 4u, 3u, LAYER_OFF) + 1u,
                        HAS_BIT(ANY_ABCD, 16u),
                    ),
                    CALC_ID(TILE_XY, 4u, 3u, LAYER_OFF),
                    HAS_BIT(ANY_L, 16u)
                ),
                PARENT_1,
                HAS_BIT(TR, 17u)
            ),
            PARENT_0,
            HAS_BIT(ANY_T, 16u)
        ),
        CALC_ID(TILE_XY, 4u, 0u, LAYER_OFF),
        HAS_BIT(TL, 16u)
    );

    let PARENT_5 = select(
        select(
            select(
                select(
                    select(
                        vec4u(UMAX),
                        CALC_ID(TILE_XY, 5u, 3u, LAYER_OFF) + 1u,
                        HAS_BIT(ANY_ABCD, 18u),
                    ),
                    PARENT_4,
                    HAS_BIT(ANY_L, 18u)
                ),
                PARENT_2,
                HAS_BIT(TR, 19u)
            ),
            PARENT_1,
            HAS_BIT(ANY_T, 18u)
        ),
        PARENT_0,
        HAS_BIT(TL, 18u)
    );

    let PARENT_6 = select(
        select(
            select(
                select(
                    select(
                        vec4u(UMAX),
                        CALC_ID(TILE_XY, 6u, 3u, LAYER_OFF) + 1u,
                        HAS_BIT(ANY_ABCD, 20u),
                    ),
                    PARENT_5,
                    HAS_BIT(ANY_L, 20u)
                ),
                PARENT_3,
                HAS_BIT(TR, 21u)
            ),
            PARENT_2,
            HAS_BIT(ANY_T, 20u)
        ),
        PARENT_1,
        HAS_BIT(TL, 20u)
    );

    let PARENT_7 = select(
        select(
            select(
                select(
                    select(
                        vec4u(UMAX),
                        CALC_ID(TILE_XY, 7u, 3u, LAYER_OFF) + 1u,
                        HAS_BIT(ANY_ABCD, 22u),
                    ),
                    PARENT_6,
                    HAS_BIT(ANY_L, 22u)
                ),
                CALC_ID(TILE_XY, 7u, 2u, LAYER_OFF),
                HAS_BIT(TR, 23u)
            ),
            PARENT_3,
            HAS_BIT(ANY_T, 22u)
        ),
        PARENT_2,
        HAS_BIT(TL, 22u)
    );

    // 写入标签
    //let LAYER_OFF = (gid.z * params.CONFIG.y) << 2u; // u32视图下的索引，每个layer有rgba4张图像，CONFIG.y是SIZE2x2块数

    // 数组索引是0base，parent指针是1base
    // 此处比较复杂，写入时BUF_LABEL声明为vec4u,一个元素代表一行tile，读取时声明为u32
    // 注意，params.SIZE2x2的尺寸应该从SIZE8x4计算，否则此处会污染相邻行。

    // 计算vec4u视图下的索引
    let OFF_4TILE = (gid.z * params.CONFIG.y);
    let LEN_LANE = params.CONFIG.y >> 2u; // 每通道的vec4u数
    let BASE_4TILE = (gid.xy << vec2u(0u, 1u)); // gid基于SIZE8x4
    let BUF_IDX = (BASE_4TILE.y * params.SIZE8x4.x + BASE_4TILE.x) + OFF_4TILE;
    
    // 每个图像通道被重组为soa，写入r通道图像
    BUF_LABEL[BUF_IDX] = vec4u(PARENT_0.r, PARENT_1.r, PARENT_2.r, PARENT_3.r);
    BUF_LABEL[BUF_IDX + params.SIZE8x4.x] = vec4u(PARENT_4.r, PARENT_5.r, PARENT_6.r, PARENT_7.r);

    // g
    BUF_LABEL[BUF_IDX + LEN_LANE] = vec4u(PARENT_0.g, PARENT_1.g, PARENT_2.g, PARENT_3.g);
    BUF_LABEL[BUF_IDX + params.SIZE8x4.x + LEN_LANE] = vec4u(PARENT_4.g, PARENT_5.g, PARENT_6.g, PARENT_7.g);

    // b
    BUF_LABEL[BUF_IDX + (2u * LEN_LANE)] = vec4u(PARENT_0.b, PARENT_1.b, PARENT_2.b, PARENT_3.b);
    BUF_LABEL[BUF_IDX + params.SIZE8x4.x + (2u * LEN_LANE)] = vec4u(PARENT_4.b, PARENT_5.b, PARENT_6.b, PARENT_7.b);

    // a
    BUF_LABEL[BUF_IDX + (3u * LEN_LANE)] = vec4u(PARENT_0.a, PARENT_1.a, PARENT_2.a, PARENT_3.a);
    BUF_LABEL[BUF_IDX + params.SIZE8x4.x + (3u * LEN_LANE)] = vec4u(PARENT_4.a, PARENT_5.a, PARENT_6.a, PARENT_7.a);

    // 当前像素的对应方向是否是背景
    let E_T = ~NB_T & PACK_C;
    let E_L = ~NB_L & PACK_C;
    let E_R = ~NB_R & PACK_C;
    let E_B = ~NB_B & PACK_C;

    // 写入元数据
    // 0..3位存merge数据（3留空），4...7存ABCD像素数据，8...15顺序存边tt、ll、rr、bb，每条边占1bit，“边”指像素的对应方向是背景
    textureStore(TEXW_2x2META, TILE_XY, gid.z,
        CALC_MERGE(0u, TL, ANY_T, TR, ANY_L) |
        (GET_TILE(PACK_C, 0u) << vec4u(4u)) |
        (CALC_EDGE(GET_TILE(E_T, 0u)) << vec4u(8u)) |
        (CALC_EDGE(TRAN(GET_TILE(E_L, 0u))) << vec4u(10u)) |
        (CALC_EDGE(TRAN(GET_TILE(E_R, 0u))) << vec4u(12u)) |
        (CALC_EDGE(GET_TILE(E_B, 0u)) << vec4u(14u))
    );

    textureStore(TEXW_2x2META, TILE_XY + vec2u(1u, 0u), gid.z,
        CALC_MERGE(1u, TL, ANY_T, TR, ANY_L) |
        (GET_TILE(PACK_C, 1u) << vec4u(4u)) |
        (CALC_EDGE(GET_TILE(E_T, 1u)) << vec4u(8u)) |
        (CALC_EDGE(TRAN(GET_TILE(E_L, 1u))) << vec4u(10u)) |
        (CALC_EDGE(TRAN(GET_TILE(E_R, 1u))) << vec4u(12u)) |
        (CALC_EDGE(GET_TILE(E_B, 1u)) << vec4u(14u))
    );

    textureStore(TEXW_2x2META, TILE_XY + vec2u(2u, 0u), gid.z,
        CALC_MERGE(2u, TL, ANY_T, TR, ANY_L) |
        (GET_TILE(PACK_C, 2u) << vec4u(4u)) |
        (CALC_EDGE(GET_TILE(E_T, 2u)) << vec4u(8u)) |
        (CALC_EDGE(TRAN(GET_TILE(E_L, 2u))) << vec4u(10u)) |
        (CALC_EDGE(TRAN(GET_TILE(E_R, 2u))) << vec4u(12u)) |
        (CALC_EDGE(GET_TILE(E_B, 2u)) << vec4u(14u))
    );

    textureStore(TEXW_2x2META, TILE_XY + vec2u(3u, 0u), gid.z,
        CALC_MERGE(3u, TL, ANY_T, TR, ANY_L) |
        (GET_TILE(PACK_C, 3u) << vec4u(4u)) |
        (CALC_EDGE(GET_TILE(E_T, 3u)) << vec4u(8u)) |
        (CALC_EDGE(TRAN(GET_TILE(E_L, 3u))) << vec4u(10u)) |
        (CALC_EDGE(TRAN(GET_TILE(E_R, 3u))) << vec4u(12u)) |
        (CALC_EDGE(GET_TILE(E_B, 3u)) << vec4u(14u))
    );

    textureStore(TEXW_2x2META, TILE_XY + vec2u(0u, 1u), gid.z,
        CALC_MERGE(4u, TL, ANY_T, TR, ANY_L) |
        (GET_TILE(PACK_C, 4u) << vec4u(4u)) |
        (CALC_EDGE(GET_TILE(E_T, 4u)) << vec4u(8u)) |
        (CALC_EDGE(TRAN(GET_TILE(E_L, 4u))) << vec4u(10u)) |
        (CALC_EDGE(TRAN(GET_TILE(E_R, 4u))) << vec4u(12u)) |
        (CALC_EDGE(GET_TILE(E_B, 4u)) << vec4u(14u))
    );

    textureStore(TEXW_2x2META, TILE_XY + vec2u(1u, 1u), gid.z,
        CALC_MERGE(5u, TL, ANY_T, TR, ANY_L) |
        (GET_TILE(PACK_C, 5u) << vec4u(4u)) |
        (CALC_EDGE(GET_TILE(E_T, 5u)) << vec4u(8u)) |
        (CALC_EDGE(TRAN(GET_TILE(E_L, 5u))) << vec4u(10u)) |
        (CALC_EDGE(TRAN(GET_TILE(E_R, 5u))) << vec4u(12u)) |
        (CALC_EDGE(GET_TILE(E_B, 5u)) << vec4u(14u))
    );

    textureStore(TEXW_2x2META, TILE_XY + vec2u(2u, 1u), gid.z,
        CALC_MERGE(6u, TL, ANY_T, TR, ANY_L) |
        (GET_TILE(PACK_C, 6u) << vec4u(4u)) |
        (CALC_EDGE(GET_TILE(E_T, 6u)) << vec4u(8u)) |
        (CALC_EDGE(TRAN(GET_TILE(E_L, 6u))) << vec4u(10u)) |
        (CALC_EDGE(TRAN(GET_TILE(E_R, 6u))) << vec4u(12u)) |
        (CALC_EDGE(GET_TILE(E_B, 6u)) << vec4u(14u))
    );

    textureStore(TEXW_2x2META, TILE_XY + vec2u(3u, 1u), gid.z,
        CALC_MERGE(7u, TL, ANY_T, TR, ANY_L) |
        (GET_TILE(PACK_C, 7u) << vec4u(4u)) |
        (CALC_EDGE(GET_TILE(E_T, 7u)) << vec4u(8u)) |
        (CALC_EDGE(TRAN(GET_TILE(E_L, 7u))) << vec4u(10u)) |
        (CALC_EDGE(TRAN(GET_TILE(E_R, 7u))) << vec4u(12u)) |
        (CALC_EDGE(GET_TILE(E_B, 7u)) << vec4u(14u))
    );
    
}

fn CALC_EDGE(x: vec4u) -> vec4u {
    // 有外部边时使用外部边的存在性，没有外部边时使用内部边的存在性，否则置零
    return extractBits(x ^ (x >> vec4u(2u)), 0u, 2u);
}

fn TRAN(x: vec4u) -> vec4u {
    // 转置
    let t = ((x >> vec4u(1u)) ^ x) & vec4u(0x02u);
    return x ^ t ^ (t << vec4u(1u));
}

fn CALC_MERGE(TILE_IDX: u32, TL: vec4u, ANY_T: vec4u, TR: vec4u, ANY_L: vec4u) -> vec4u {
    // 消除首个链接的tile，因为它是父节点，下游将剩余tile链接到父节点
    let OFFSET = select(0u, 16u, TILE_IDX > 3u) + ((TILE_IDX & 3u) << 1u);
    let MERGE = (
        extractBits(TL, OFFSET, 1u) |
        (extractBits(ANY_T, OFFSET, 1u) << vec4u(1u)) |
        (extractBits(TR, OFFSET + 1u, 1u) << vec4u(2u)) |
        (extractBits(ANY_L, OFFSET, 1u) << vec4u(3u))
    );

    return (MERGE & (MERGE - vec4u(1u))) >> vec4u(1u);
}

fn CALC_ID(TILE_XY: vec2u, TILE_IDX: u32, TYPE: u32, LAYER_OFF: u32) -> vec4u {
    // TILE_IDX = 0 ... 7 8x4分块内的2x2分块索引
    // TYPE 0 ... 3 TL, T, TR, L，求对应方向的2x2分块全局索引
    let X = TILE_XY.x + (TILE_IDX & 3u);
    let Y = TILE_XY.y + u32(TILE_IDX > 3u);
    let XY = select(
        vec2u(X - 1u + TYPE, Y - 1u),
        vec2u(X - 1u, Y),
        TYPE == 3u
    );

    let ID = (XY.y * params.SIZE2x2.x + XY.x) + LAYER_OFF;

    return vec4u(
        ID,
        ID + params.CONFIG.y,
        ID + 2u * (params.CONFIG.y),
        ID + 3u * (params.CONFIG.y),
    );
}

fn HAS_BIT(BITS: vec4u, OFFSET: u32) -> vec4<bool> {
    return vec4<bool>(extractBits(BITS, OFFSET, 1u));
}

fn GET_TILE(PACK: vec4u, TILE_IDX: u32) -> vec4u {
    // TILE_IDX = 0 ... 7
    let OFFSET = ((TILE_IDX & 3u) << 1u) + select(0u, 16u, TILE_IDX > 3u);
    return (
        extractBits(PACK, OFFSET, 1u) |
        (extractBits(PACK, OFFSET + 1u, 1u) << vec4u(1u)) |
        (extractBits(PACK, OFFSET + 8u, 1u) << vec4u(2u)) |
        (extractBits(PACK, OFFSET + 9u, 1u) << vec4u(3u))
    );
}

fn READ_TEX_v4(
    TEX: texture_2d_array<u32>,
    IMG_SIZE: vec2u,
    XY: vec2u,
    Z: u32,
    FALLBACK: vec2u
) -> vec4u {
    let IS_OOB = any(XY >= IMG_SIZE);

    return select(
        textureLoad(
            TEX,
            select(XY, FALLBACK, IS_OOB),
            Z,
            0i
        ),
        vec4u(0u),
        IS_OOB
    );
}