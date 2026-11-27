struct T_PARAMS {
    SIZE: vec2u,
    INV_SIZE: vec2f,
    MINMAX_SIZE: vec2u, // ceil(W / 4), ceil(W / 4)
    PACK_SIZE: vec2u, // ceil(W / 8), ceil(H / 4)
    SEAM_H_SIZE: vec2u,
    SEAM_V_SIZE: vec2u,
}

const UMAX = 0xFFFFFFFFu;

@group(0) @binding(0) var<uniform> params: T_PARAMS; // python侧传入
@group(0) @binding(1) var TEX_PACKS: texture_2d_array<u32>;
@group(0) @binding(2) var<storage, read_write> CT_EDGE: atomic<u32>;

@group(0) @binding(3) var<storage, read_write> BUF_EDGES: array<u32>;
@group(0) @binding(4) var<storage, read_write> BUF_EDGEXY: array<u32>;
@group(0) @binding(5) var<storage, read_write> BUF_EDGE_IMGIDX: array<u32>;

// TEXW代表纹理被绑定为只写
// 跨工作组，接缝纹理
@group(0) @binding(6) var TEXW_LUT_H: texture_storage_2d_array<rg32uint, write>; // BASE在g通道
@group(0) @binding(7) var TEXW_LUT_V: texture_storage_2d_array<rgba32uint, write>; // BASE在b通道

@group(0) @binding(8) var TEX_LUT_H: texture_2d_array<u32>;
@group(0) @binding(9) var TEX_LUT_V: texture_2d_array<u32>;

@group(0) @binding(10) var<storage, read_write> DISPATCH_A: vec3u;


// 16行8列pack，64x64像素
// PACK_W, PACK_H = ceil(W / 8), ceil(H / 4)
// WG_X, WG_Y = ceil(PACK_W / 8), ceil(PACK_H / 16)
var<workgroup> SHM_PACK: array<u32, 180>; // 128 + 48halo + 4padding
var<workgroup> SHM_LUT: array<vec4u, 128>;

// 连接工作组内的PACK，工作组边界的PACK需要保存，启动另外的kernel用于连接接缝
// dispatch_workgroups = (WG_X, WG_Y, 16layer)
@compute @workgroup_size(8, 16, 1)
fn ALLOC_EDGE_BUF(
    @builtin(global_invocation_id) gid: vec3u,
    @builtin(workgroup_id) wid: vec3u,
    @builtin(local_invocation_index) lidx: u32,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
	let LAYER = gid.z >> 2u;
	let COMP_IDX = gid.z & 3u;
    var PACK_C = 0u;
    if (all(gid.xy < params.PACK_SIZE)) {
        let DATA = textureLoad(TEX_PACKS, gid.xy, LAYER, 0i)[COMP_IDX];
        let MASK_H = select(0xFFFFFFFFu, 0xFFFFFF00u, gid.y == 0u);
        let MASK_V = select(0xFFFFFFFFu, 0xFEFEFEFEu, gid.x == 0u);

        // 后续流程只访问右邻和下邻，导致左边界和上边界的edge无法闭合
        // 为了控制流简洁，将首行、列像素设为背景，强制闭合edge
        PACK_C = DATA & MASK_H & MASK_V;
    }

    let SHM_IDX = (lid.y + 1u) * 10u + lid.x + 1u;
    SHM_PACK[SHM_IDX] = PACK_C;

    // 载入halo
    if (lidx < 48u) {
        let IS_T = lidx < 8u;
        let IS_B = (lidx >= 8u) && (lidx < 16u);
        let IS_L = (lidx >= 16u) && (lidx < 32u);
        let IS_R = lidx >= 32u;

        let DEPTH = select(
            select(
                select(
                    lidx - 32u,
                    lidx - 16u,
                    IS_L
                ),
                lidx - 8u,
                IS_B
            ),
            lidx,
            IS_T
        );

        // 顶/底不再含 -1 偏移，自然覆盖 x=0..7，四角不在其内
        let LOCAL_XY = select(
            select(
                select(
                    vec2u(8u, DEPTH),
                    vec2u(UMAX, DEPTH),
                    IS_L
                ),
                vec2u(DEPTH, 16u),
                IS_B
            ),
            vec2u(DEPTH, UMAX),
            IS_T
        );

        let BASE_XY = wid.xy << vec2u(3u, 4u);
        let SHM_IDX = (LOCAL_XY.y + 1u) * 10u + (LOCAL_XY.x + 1u);

        SHM_PACK[SHM_IDX] = READ_TEX_v4(TEX_PACKS, params.PACK_SIZE, BASE_XY + LOCAL_XY, LAYER, BASE_XY)[COMP_IDX];
    }

    workgroupBarrier();

    // 边缘检测
    var LUT0 = 0u;
    var LUT1 = 0u;
    var LUT2 = 0u;
    var LUT3 = 0u;
    var CNT_EDGES = 0u;        
    if (all(gid.xy < params.PACK_SIZE)) {
        let PACK_T = SHM_PACK[SHM_IDX - 10u];
        let PACK_B = SHM_PACK[SHM_IDX + 10u];
        let PACK_L = SHM_PACK[SHM_IDX - 1u];
        let PACK_R = SHM_PACK[SHM_IDX + 1u];

        let T = ~(
            (PACK_T >> 24u) |
            (PACK_C << 8u)
        ) & PACK_C;

        let B = ~(
            (PACK_B << 24u) |
            (PACK_C >> 8u)
        ) & PACK_C;

        let L = ~(
            ((PACK_L & 0x80808080u) >> 7u) |
            ((PACK_C & 0x7F7F7F7Fu) << 1u)
        ) & PACK_C;

        let R = ~(
            ((PACK_R & 0x01010101u) << 7u) |
            ((PACK_C & 0xFEFEFEFEu) >> 1u)
        ) & PACK_C;

        LUT0 = INTERLEAVE(0u, T, L, R, B);
        LUT1 = INTERLEAVE(8u, T, L, R, B);
        LUT2 = INTERLEAVE(16u, T, L, R, B);
        LUT3 = INTERLEAVE(24u, T, L, R, B);

        CNT_EDGES = countOneBits(T) + countOneBits(B) + countOneBits(L) + countOneBits(R);
    }

    SHM_LUT[lidx] = vec4u(
        LUT0,
        LUT1,
        LUT2,
        LUT3
    );
    
    workgroupBarrier();

    // SHM_LUT编码了像素信息，因此复用SHM_PACK存储全局基址
    SHM_PACK[lidx] = CNT_EDGES;

    workgroupBarrier();

    // 分配边索引
    // Blelloch up-sweep。
    for (var LEVEL = 0u; LEVEL < 7u; LEVEL += 1u) {
        let ACTIVE = 64u >> LEVEL;

        if (lidx < ACTIVE) {
            let HALF = 1u << LEVEL;
            let IDX = (lidx + 1u) * (HALF << 1u) - 1u;
            SHM_PACK[IDX] = (
                SHM_PACK[IDX] +
                SHM_PACK[IDX - HALF]
            );
        }

        workgroupBarrier();
    }

    // 申请全局地址，应用偏移
    if (lidx == 0u) {
        let CNT_WG_EDGES = SHM_PACK[127u];
        SHM_PACK[127u] = atomicAdd(&CT_EDGE, CNT_WG_EDGES);
    }

    workgroupBarrier();

    // Blelloch down-sweep
    for (var i = 7u; i > 0u; i -= 1u) {
        let LEVEL = i - 1u;
        let ACTIVE = 64u >> LEVEL;

        if (lidx < ACTIVE) {
            let HALF = 1u << LEVEL;
            let IDX = (lidx + 1u) * (HALF << 1u) - 1u;

            let LEFT = SHM_PACK[IDX - HALF];
            let PARENT = SHM_PACK[IDX];

            SHM_PACK[IDX - HALF] = PARENT;
            SHM_PACK[IDX] = (PARENT + LEFT);
        }

        workgroupBarrier();
    }

    // 开始连接edge
    if (all(gid.xy < params.PACK_SIZE)) {
        let PACK_BASE = SHM_PACK[lidx];

        // 跨越工作组时需要同步LUT信息，跳过访问邻居PACK
        let IS_CROSS_WGX = lid.x == 7u;
        let IS_CROSS_WGY = lid.y == 15u;

        // 保存数据以便后续连接跨工作组的边
        if ((lid.y == 0u) || IS_CROSS_WGY) {
            let XY = vec2u(
                gid.x,
                (wid.y << 1u) + u32(IS_CROSS_WGY)
            );

            let SEAM_LUT = select(LUT0, LUT3, IS_CROSS_WGY);

            let ROW3_PREFIX = countOneBits(LUT0) + countOneBits(LUT1) + countOneBits(LUT2);

            let SEAM_BASE = PACK_BASE + select(
                0u,
                ROW3_PREFIX,
                IS_CROSS_WGY
            );

            textureStore(
                TEXW_LUT_H,
                vec2i(XY),
                gid.z,
                vec4u(SEAM_LUT, SEAM_BASE, 0u, 0u)
            );
        }

        if ((lid.x == 0u) || IS_CROSS_WGX) {
            // 断言，一个PACK内的边ID最大为63（单像素棋盘格排列确保没有共用边，边数最大）
            let NIBBLE_OFF = select(0u, 28u, IS_CROSS_WGX);

            let ROW_BASE1 = countOneBits(LUT0);
            let ROW_BASE2 = ROW_BASE1 + countOneBits(LUT1);
            let ROW_BASE3 = ROW_BASE2 + countOneBits(LUT2);

            let H0 = max(
                GET_EDGEIDX(0u, NIBBLE_OFF, 3u, LUT0),
                GET_EDGEIDX(ROW_BASE1, NIBBLE_OFF, 0u, LUT1)
            );

            let H1 = max(
                GET_EDGEIDX(ROW_BASE1, NIBBLE_OFF, 3u, LUT1),
                GET_EDGEIDX(ROW_BASE2, NIBBLE_OFF, 0u, LUT2)
            );

            let H2 = max(
                GET_EDGEIDX(ROW_BASE2, NIBBLE_OFF, 3u, LUT2),
                GET_EDGEIDX(ROW_BASE3, NIBBLE_OFF, 0u, LUT3)
            );

            var H3 = 0u;
            var MASK3 = 0u;
            if (!IS_CROSS_WGY) {
                let NB_LUT = SHM_LUT[lidx + 8u].x;
                let H3_CUR = GET_EDGEIDX(ROW_BASE3, NIBBLE_OFF, 3u, LUT3);
                let H3_NB = GET_EDGEIDX(0u, NIBBLE_OFF, 0u, NB_LUT);

                H3 = max(H3_CUR, H3_NB);
                MASK3 = u32(H3_NB > 0u);
            }

            let DIR = select(1u, 2u, IS_CROSS_WGX);
            let V0 = GET_EDGEIDX(0u, NIBBLE_OFF, DIR, LUT0);
            let V1 = GET_EDGEIDX(ROW_BASE1, NIBBLE_OFF, DIR, LUT1);
            let V2 = GET_EDGEIDX(ROW_BASE2, NIBBLE_OFF, DIR, LUT2);
            let V3 = GET_EDGEIDX(ROW_BASE3, NIBBLE_OFF, DIR, LUT3);

            // 高位为1代表下方像素
            let MASK0 = u32(H0 > ROW_BASE1);
            let MASK1 = u32(H1 > ROW_BASE2);
            let MASK2 = u32(H2 > ROW_BASE3);

            let H_PACK = (
                insertBits(H0, MASK0, 7u, 1u) |
                (insertBits(H1, MASK1, 7u, 1u) << 8u) |
                (insertBits(H2, MASK2, 7u, 1u) << 16u) |
                (insertBits(H3, MASK3, 7u, 1u) << 24u)
            );

            let V_PACK = (
                V0 |
                (V1 << 8u) |
                (V2 << 16u) |
                (V3 << 24u)
            );

            let XY = vec2u(
                (wid.x << 1u) + u32(IS_CROSS_WGX),
                gid.y
            );
            
            textureStore(TEXW_LUT_V, vec2i(XY), gid.z, vec4u(H_PACK, V_PACK, PACK_BASE, 0u));
        }


        var LINEAR_IDX = ((gid.y << 2u) * params.SIZE.x) + (gid.x << 3u);
        var NB_LUT = vec4u(0u);
        var NB_BASE_UP = 0u;
        if (!IS_CROSS_WGX) {
            NB_LUT = SHM_LUT[lidx + 1u];
            NB_BASE_UP = SHM_PACK[lidx + 1u];
        }

        let IS_LINK_NB = !IS_CROSS_WGX;
        // 连接0，1行
        var BASE_UP = PACK_BASE;
        var BASE_DOWN = countOneBits(LUT0) + BASE_UP;
        var NB_BASE_DOWN = countOneBits(NB_LUT.x) + NB_BASE_UP;

        PROC_2ROW(
            LUT0, LUT1,
            BASE_UP, BASE_DOWN,
            NB_LUT.x, NB_LUT.y,
            NB_BASE_UP, NB_BASE_DOWN,
            IS_LINK_NB
        );

        SAVE_EDGEXY(LINEAR_IDX, LUT0, BASE_UP, gid.z); // 保存边坐标信息

        // 连接1，2行
        BASE_UP = BASE_DOWN;
        BASE_DOWN += countOneBits(LUT1);
        NB_BASE_UP = NB_BASE_DOWN;
        NB_BASE_DOWN += countOneBits(NB_LUT.y);

        PROC_2ROW(
            LUT1, LUT2,
            BASE_UP, BASE_DOWN,
            NB_LUT.y, NB_LUT.z,
            NB_BASE_UP, NB_BASE_DOWN,
            IS_LINK_NB
        );

        LINEAR_IDX += params.SIZE.x;
        SAVE_EDGEXY(LINEAR_IDX, LUT1, BASE_UP, gid.z);

        // 连接2，3行
        BASE_UP = BASE_DOWN;
        BASE_DOWN += countOneBits(LUT2);
        NB_BASE_UP = NB_BASE_DOWN;
        NB_BASE_DOWN += countOneBits(NB_LUT.z);

        PROC_2ROW(
            LUT2, LUT3,
            BASE_UP, BASE_DOWN,
            NB_LUT.z, NB_LUT.w,
            NB_BASE_UP, NB_BASE_DOWN,
            IS_LINK_NB
        );

        LINEAR_IDX += params.SIZE.x;
        SAVE_EDGEXY(LINEAR_IDX, LUT2, BASE_UP, gid.z);

        LINEAR_IDX += params.SIZE.x;
        SAVE_EDGEXY(LINEAR_IDX, LUT3, BASE_DOWN, gid.z);

        // 连接3，4行(下方pack)
        if (!IS_CROSS_WGY) {
            let LUT4 = SHM_LUT[lidx + 8u].x;
            BASE_UP = BASE_DOWN;
            BASE_DOWN = SHM_PACK[lidx + 8u];
            NB_BASE_UP = NB_BASE_DOWN;

            var NB_LUT4 = 0u;
            NB_BASE_DOWN = 0u;
            if (!IS_CROSS_WGX) {
                NB_LUT4 = SHM_LUT[lidx + 9u].x;
                NB_BASE_DOWN = SHM_PACK[lidx + 9u];
            }

            PROC_2ROW(
                LUT3, LUT4,
                BASE_UP, BASE_DOWN,
                NB_LUT.w, NB_LUT4,
                NB_BASE_UP, NB_BASE_DOWN,
                IS_LINK_NB
            );
        }
    }
}

// H纹理尺寸，(PACK_W, 2 * WG_Y)
// WG_Y = ceil(PACK_H / 16)
// dispatch_workgroups = (ceil(PACK_W / 64), floor(PACK_H / 16), 16layer)
@compute @workgroup_size(64, 1, 1)
fn LINK_SEAM_H(
    @builtin(global_invocation_id) gid: vec3u
) {
    if (gid.x >= params.PACK_SIZE.x) {
        return;
    }

    let XY_UP = vec2u(
        gid.x,
        (gid.y << 1u) + 1u
    );

    let XY_DOWN = vec2u(
        gid.x,
        (gid.y + 1u) << 1u
    );

    
    let LUT_UP = textureLoad(TEX_LUT_H, XY_UP, gid.z, 0i).rg;
    let LUT_DOWN = READ_TEX_v2(TEX_LUT_H, params.SEAM_H_SIZE, XY_DOWN, gid.z, XY_UP);
    let BASE_UP = LUT_UP.g;
    let BASE_DOWN = LUT_DOWN.g;

    let NB_LUT_UP = READ_TEX_v2(TEX_LUT_H, params.SEAM_H_SIZE, XY_UP + vec2u(1u, 0u), gid.z, XY_UP);
    let NB_LUT_DOWN = READ_TEX_v2(TEX_LUT_H, params.SEAM_H_SIZE, XY_DOWN + vec2u(1u, 0u), gid.z, XY_UP);
    let NB_BASE_UP = NB_LUT_UP.g;
    let NB_BASE_DOWN = NB_LUT_DOWN.g;

    // READ_TEX访问邻居越界时返回0，PROC_2ROW将其视作背景，正确闭合边界edge
    PROC_2ROW(
        LUT_UP.r, LUT_DOWN.r,
        BASE_UP, BASE_DOWN,
        NB_LUT_UP.r, NB_LUT_DOWN.r,
        NB_BASE_UP, NB_BASE_DOWN,
        true // IS_LINK_NB
    );
}

// V纹理尺寸(2 * WG_X, PACK_H)
// WG_X = ceil(PACK_W / 8)
// dispatch_workgroups = (floor(PACK_W / 8), ceil(PACK_H / 64), 16layer)
@compute @workgroup_size(1, 64, 1)
fn LINK_SEAM_V(
    @builtin(global_invocation_id) gid: vec3u
) {
    if (all(gid == vec3u(0u))) {
        let NUM_EDGES = atomicLoad(&CT_EDGE);
        DISPATCH_A.x  = (NUM_EDGES + 255u) >> 8u; // y和z在启动时初始化为1
    }

    if (gid.y >= params.PACK_SIZE.y) {
        return;
    }

    let XY_L = vec2u(
        (gid.x << 1u) + 1u,
        gid.y
    );

    let XY_R = vec2u(
        (gid.x + 1u) << 1u,
        gid.y
    );

    let LUT_L = textureLoad(TEX_LUT_V, XY_L, gid.z, 0i).rgb;
    let LUT_R = READ_TEX_v3(TEX_LUT_V, params.SEAM_V_SIZE, XY_R, gid.z, XY_L);
    let BASE_L = LUT_L.b;
    let BASE_R = LUT_R.b;

    //处理0，1行
    {
        let V0_L = extractBits(LUT_L.g, 0u, 8u);
        let V0_ID = max(V0_L, extractBits(LUT_R.g, 0u, 8u));
        let V0 = select(
            0u,
            V0_ID + select(BASE_R, BASE_L, bool(V0_L)),
            bool(V0_ID)
        );

        let V1_L = extractBits(LUT_L.g, 8u, 8u);
        let V1_ID = max(V1_L, extractBits(LUT_R.g, 8u, 8u));
        let V1 = select(
            0u,
            V1_ID + select(BASE_R, BASE_L, bool(V1_L)),
            bool(V1_ID)
        );

        let H0_ID = extractBits(LUT_L.r, 0u, 7u);
        let H1_ID = extractBits(LUT_R.r, 0u, 7u);

        let H0 = select(0u, H0_ID + BASE_L, bool(H0_ID));
        let H1 = select(0u, H1_ID + BASE_R, bool(H1_ID));

        let PIX_A_B = bool(H0_ID) && (!bool(extractBits(LUT_L.r, 7u, 1u))); // H0 L_PACK
        let PIX_B_L = bool(extractBits(LUT_R.g, 0u, 8u)); // V0 R_PACK
        let PIX_C_R = bool(extractBits(LUT_L.g, 8u, 8u)); // V1 L_PACK
        let PIX_D_T = bool(extractBits(LUT_R.r, 7u, 1u)); // H0 R_PACK，标志位为 1 时对应 H1_ID 必然非零

        LINK_EDGE(
            V0, V1,
            H0, H1, 
            PIX_A_B, PIX_B_L,
            PIX_C_R, PIX_D_T
        );
    }

    //处理1，2行
    {
        let V0_L = extractBits(LUT_L.g, 8u, 8u);
        let V0_ID = max(V0_L, extractBits(LUT_R.g, 8u, 8u));
        let V0 = select(
            0u,
            V0_ID + select(BASE_R, BASE_L, bool(V0_L)),
            bool(V0_ID)
        );

        let V1_L = extractBits(LUT_L.g, 16u, 8u);
        let V1_ID = max(V1_L, extractBits(LUT_R.g, 16u, 8u));
        let V1 = select(
            0u,
            V1_ID + select(BASE_R, BASE_L, bool(V1_L)),
            bool(V1_ID)
        );

        let H0_ID = extractBits(LUT_L.r, 8u, 7u);
        let H1_ID = extractBits(LUT_R.r, 8u, 7u);

        let H0 = select(0u, H0_ID + BASE_L, bool(H0_ID));
        let H1 = select(0u, H1_ID + BASE_R, bool(H1_ID));

        let PIX_A_B = bool(H0_ID) && (!bool(extractBits(LUT_L.r, 15u, 1u))); // H1 L_PACK
        let PIX_B_L = bool(extractBits(LUT_R.g, 8u, 8u)); // V1 R_PACK
        let PIX_C_R = bool(extractBits(LUT_L.g, 16u, 8u)); // V2 L_PACK
        let PIX_D_T = bool(extractBits(LUT_R.r, 15u, 1u)); // H1 R_PACK

        LINK_EDGE(
            V0, V1,
            H0, H1, 
            PIX_A_B, PIX_B_L,
            PIX_C_R, PIX_D_T
        );
    }

    //处理2，3行
    {
        let V0_L = extractBits(LUT_L.g, 16u, 8u);
        let V0_ID = max(V0_L, extractBits(LUT_R.g, 16u, 8u));
        let V0 = select(
            0u,
            V0_ID + select(BASE_R, BASE_L, bool(V0_L)),
            bool(V0_ID)
        );

        let V1_L = extractBits(LUT_L.g, 24u, 8u);
        let V1_ID = max(V1_L, extractBits(LUT_R.g, 24u, 8u));
        let V1 = select(
            0u,
            V1_ID + select(BASE_R, BASE_L, bool(V1_L)),
            bool(V1_ID)
        );

        let H0_ID = extractBits(LUT_L.r, 16u, 7u);
        let H1_ID = extractBits(LUT_R.r, 16u, 7u);

        let H0 = select(0u, H0_ID + BASE_L, bool(H0_ID));
        let H1 = select(0u, H1_ID + BASE_R, bool(H1_ID));

        let PIX_A_B = bool(H0_ID) && (!bool(extractBits(LUT_L.r, 23u, 1u))); // H2 L_PACK
        let PIX_B_L = bool(extractBits(LUT_R.g, 16u, 8u)); // V2 R_PACK
        let PIX_C_R = bool(extractBits(LUT_L.g, 24u, 8u)); // V3 L_PACK
        let PIX_D_T = bool(extractBits(LUT_R.r, 23u, 1u)); // H2 R_PACK

        LINK_EDGE(
            V0, V1,
            H0, H1, 
            PIX_A_B, PIX_B_L,
            PIX_C_R, PIX_D_T
        );
    }

    // 处理3, 4行（C、D跨pack）
    // 此处if逻辑需要参考ALLOC_EDGE_BUF的纹理写入部分
    if ((gid.y % 16u) != 15u) {
        let NB_LUT_L = READ_TEX_v3(TEX_LUT_V, params.SEAM_V_SIZE, XY_L + vec2u(0u, 1u), gid.z, XY_L);
        let NB_LUT_R = READ_TEX_v3(TEX_LUT_V, params.SEAM_V_SIZE, XY_R + vec2u(0u, 1u), gid.z, XY_L);
        let NB_BASE_L = NB_LUT_L.b;
        let NB_BASE_R = NB_LUT_R.b;

        let V0_L = extractBits(LUT_L.g, 24u, 8u);
        let V0_ID = max(V0_L, extractBits(LUT_R.g, 24u, 8u));
        let V0 = select(
            0u,
            V0_ID + select(BASE_R, BASE_L, bool(V0_L)),
            bool(V0_ID)
        );

        let V1_L = extractBits(NB_LUT_L.g, 0u, 8u);
        let V1_ID = max(V1_L, extractBits(NB_LUT_R.g, 0u, 8u));
        let V1 = select(
            0u,
            V1_ID + select(NB_BASE_R, NB_BASE_L, bool(V1_L)),
            bool(V1_ID)
        );

        let IS_H0_NB = bool(extractBits(LUT_L.r, 31u, 1u));
        let IS_H1_NB = bool(extractBits(LUT_R.r, 31u, 1u));

        let H0_ID = extractBits(LUT_L.r, 24u, 7u);
        let H1_ID = extractBits(LUT_R.r, 24u, 7u);

        let H0 = select(
            0u, 
            H0_ID + select(BASE_L, NB_BASE_L, IS_H0_NB), 
            bool(H0_ID)
        );
        let H1 = select(
            0u,
            H1_ID + select(BASE_R, NB_BASE_R, IS_H1_NB),
            bool(H1_ID)
        );

        let PIX_A_B = bool(H0_ID) && !IS_H0_NB;
        let PIX_B_L = bool(extractBits(LUT_R.g, 24u, 8u));
        let PIX_C_R = bool(extractBits(NB_LUT_L.g, 0u, 8u));
        let PIX_D_T = IS_H1_NB;

        LINK_EDGE(
            V0, V1,
            H0, H1, 
            PIX_A_B, PIX_B_L,
            PIX_C_R, PIX_D_T
        );
    }
}

fn EXPAND(x: u32) -> u32 {
    var t = x;
    t = (t | (t << 12u)) & 0x000F000Fu;
    t = (t | (t << 6u)) & 0x03030303u;
    t = (t | (t << 3u)) & 0x11111111u;
    return t;
}

fn INTERLEAVE(i: u32, T: u32, L: u32, R: u32, B: u32) -> u32 {
    return (
        EXPAND(extractBits(T, i, 8u)) |
        (EXPAND(extractBits(L, i, 8u)) << 1u) |
        (EXPAND(extractBits(R, i, 8u)) << 2u) |
        (EXPAND(extractBits(B, i, 8u)) << 3u)
    );
}

// 像素容量 32768 * 32768
// BUF_EDGEXY高2位存方向编码
fn SAVE_EDGEXY(LINEAR_IDX: u32, LUT: u32, BASE: u32, LAYER: u32) {
    var EDGE_IDX = BASE; // 位图当前行首条边的全局地址
    for (var i = 0u; i < 8u; i += 1u) {
        let PIX_IDX = LINEAR_IDX + i; // 位图当前行首个像素的全局线性索引
        let NIBBLE = i << 2u;

        {
            let BIT = extractBits(LUT, NIBBLE, 1u);
            if (bool(BIT)) {
                BUF_EDGEXY[EDGE_IDX] = PIX_IDX;
                BUF_EDGE_IMGIDX[EDGE_IDX] = LAYER;
            }

            EDGE_IDX += BIT;
        }
        {
            let BIT = extractBits(LUT, NIBBLE + 1u, 1u);
            if (bool(BIT)) {
                BUF_EDGEXY[EDGE_IDX] = insertBits(PIX_IDX, 1u, 30u, 2u);
                BUF_EDGE_IMGIDX[EDGE_IDX] = LAYER;
            }

            EDGE_IDX += BIT;
        }
        {
            let BIT = extractBits(LUT, NIBBLE + 2u, 1u);
            if (bool(BIT)) {
                BUF_EDGEXY[EDGE_IDX] = insertBits(PIX_IDX, 2u, 30u, 2u);
                BUF_EDGE_IMGIDX[EDGE_IDX] = LAYER;
            }
            
            EDGE_IDX += BIT;
        }
        {
            let BIT = extractBits(LUT, NIBBLE + 3u, 1u);
            if (bool(BIT)) {
                BUF_EDGEXY[EDGE_IDX] = insertBits(PIX_IDX, 3u, 30u, 2u);
                BUF_EDGE_IMGIDX[EDGE_IDX] = LAYER;
            }
            
            EDGE_IDX += BIT;
        }
    }
}

fn GET_EDGEIDX(LUT_BASE: u32, NIBBLE_OFFSET: u32, DIR: u32, LUT: u32) -> u32 {
    // dir = 0, 1, 2, 3
    let IS_EDGE_EXIST = bool(extractBits(LUT, NIBBLE_OFFSET + DIR, 1u));

    return select(
        0u,
        countOneBits(extractBits(LUT, 0u, NIBBLE_OFFSET + DIR)) + LUT_BASE + 1u,
        IS_EDGE_EXIST
    );
}

fn LINK_EDGE(
    V0: u32,
    V1: u32,
    H0: u32,
    H1: u32, 
    PIX_A_B: bool,
    PIX_B_L: bool,
    PIX_C_R: bool,
    PIX_D_T: bool
) {
    // 设置像素D的T边后继
    if (PIX_D_T) {
        let SRC = H1 - 1u;
        let DST = select(
            select(
                V1,
                V0,
                bool(V0)
            ),
            H0,
            bool(H0) && !PIX_A_B
        );

        BUF_EDGES[SRC] = DST - 1u;
    }

    // 设置像素C的R边后继
    if (PIX_C_R) {
        let SRC = V1 - 1u;
        let DST = select(
            select(
                H0,
                H1,
                bool(H1)
            ),
            V0,
            bool(V0) && !PIX_B_L
        );

        BUF_EDGES[SRC] = DST - 1u;
    }

    // 设置像素B的L边后继
    if (PIX_B_L) {
        let SRC = V0 - 1u;
        let DST = select(
            select(
                H1,
                H0,
                bool(H0)
            ),
            V1,
            bool(V1) && !PIX_C_R
        );

        BUF_EDGES[SRC] = DST - 1u;
    }

    // 设置像素A的B边后继
    if (PIX_A_B) {
        let SRC = H0 - 1u;
        let DST = select(
            select(
                V0,
                V1,
                bool(V1)
            ),
            H1,
            bool(H1) && !PIX_D_T
        );

        BUF_EDGES[SRC] = DST - 1u;
    }
}

fn PROC_2ROW(
    LUT_UP: u32,
    LUT_DOWN: u32,
    BASE_UP: u32,
    BASE_DOWN: u32,
    NB_LUT_UP: u32, // 右侧跨pack
    NB_LUT_DOWN: u32,
    NB_BASE_UP: u32,
    NB_BASE_DOWN: u32,
    IS_LINK_NB: bool // 跨越工作组tile时不执行跨pack逻辑
) {
    // 连接边缘链表
    // 连接对象是SQR内部的四条共用边
    var H0 = max(
        GET_EDGEIDX(BASE_UP, 0u, 3u, LUT_UP), // 像素A的B边
        GET_EDGEIDX(BASE_DOWN, 0u, 0u, LUT_DOWN) // 像素C的T边
    );
    for (var x = 0u; x < 7u; x += 1u) {
        let NIBBLE_OFF = x << 2u;
        let NEXT_NIBBLE_OFF = NIBBLE_OFF + 4u;

        let PIX_A_B = bool(extractBits(LUT_UP, NIBBLE_OFF + 3u, 1u));
        let PIX_B_L = bool(extractBits(LUT_UP, NEXT_NIBBLE_OFF + 1u, 1u));
        let PIX_C_R = bool(extractBits(LUT_DOWN, NIBBLE_OFF + 2u, 1u));
        let PIX_D_T = bool(extractBits(LUT_DOWN, NEXT_NIBBLE_OFF, 1u));

        // 共用边具有互斥性质，边不存在时返回0，使用时需要减1
        // 像素AB共用边
        let V0 = max(
            GET_EDGEIDX(BASE_UP, NIBBLE_OFF, 2u, LUT_UP), // 像素A的R边
            GET_EDGEIDX(BASE_UP, NEXT_NIBBLE_OFF, 1u, LUT_UP) // 像素B的L边
        );

        // 像素CD共用边
        let V1 = max(
            GET_EDGEIDX(BASE_DOWN, NIBBLE_OFF, 2u, LUT_DOWN), // 像素C的R边
            GET_EDGEIDX(BASE_DOWN, NEXT_NIBBLE_OFF, 1u, LUT_DOWN) // 像素D的L边
        );

        // 像素BD共用边
        let H1 = max(
            GET_EDGEIDX(BASE_UP, NEXT_NIBBLE_OFF, 3u, LUT_UP), // 像素B的B边
            GET_EDGEIDX(BASE_DOWN, NEXT_NIBBLE_OFF, 0u, LUT_DOWN) // 像素D的T边
        );

        // 连接边缘
        LINK_EDGE(
            V0, V1,
            H0, H1, 
            PIX_A_B, PIX_B_L,
            PIX_C_R, PIX_D_T
        );

        // 收尾
        H0 = H1;
    }

    // 额外连接跨界情况，即AC在当前PACK，BD在右邻PACK
    // 跨越工作组时需要同步LUT信息，因此不能执行此逻辑
    // 数据同步后IS_LINK_NB永远为真，将NB_LUT置为0相当于将邻居视为图像边界外。
    if (IS_LINK_NB) {
        let PIX_A_B = bool(extractBits(LUT_UP, 28u + 3u, 1u));
        let PIX_B_L = bool(extractBits(NB_LUT_UP, 1u, 1u));
        let PIX_C_R = bool(extractBits(LUT_DOWN, 28u + 2u, 1u));
        let PIX_D_T = bool(extractBits(NB_LUT_DOWN, 0u, 1u));

        // 像素AB共用边
        let V0 = max(
            GET_EDGEIDX(BASE_UP, 28u, 2u, LUT_UP), // 像素A的R边
            GET_EDGEIDX(NB_BASE_UP, 0u, 1u, NB_LUT_UP) // 像素B的L边
        );

        // 像素CD共用边
        let V1 = max(
            GET_EDGEIDX(BASE_DOWN, 28u, 2u, LUT_DOWN), // 像素C的R边
            GET_EDGEIDX(NB_BASE_DOWN, 0u, 1u, NB_LUT_DOWN) // 像素D的L边
        );

        // 像素BD共用边
        let H1 = max(
            GET_EDGEIDX(NB_BASE_UP, 0u, 3u, NB_LUT_UP), // 像素B的B边
            GET_EDGEIDX(NB_BASE_DOWN, 0u, 0u, NB_LUT_DOWN) // 像素D的T边
        );

        // 连接边缘
        LINK_EDGE(
            V0, V1,
            H0, H1, 
            PIX_A_B, PIX_B_L,
            PIX_C_R, PIX_D_T
        );
    }
}

fn READ_TEX(
    TEX: texture_2d_array<u32>,
    IMG_SIZE: vec2u,
    XY: vec2u,
    Z: u32,
    FALLBACK: vec2u
) -> u32 {
    let IS_OOB = any(XY >= IMG_SIZE);

    return select(
        textureLoad(
            TEX,
            select(XY, FALLBACK, IS_OOB),
            Z,
            0i
        ).r,
        0u,
        IS_OOB
    );
}

fn READ_TEX_v2(
    TEX: texture_2d_array<u32>,
    IMG_SIZE: vec2u,
    XY: vec2u,
    Z: u32,
    FALLBACK: vec2u
) -> vec2u {
    let IS_OOB = any(XY >= IMG_SIZE);

    return select(
        textureLoad(
            TEX,
            select(XY, FALLBACK, IS_OOB),
            Z,
            0i
        ).rg,
        vec2u(0u),
        IS_OOB
    );
}

fn READ_TEX_v3(
    TEX: texture_2d_array<u32>,
    IMG_SIZE: vec2u,
    XY: vec2u,
    Z: u32,
    FALLBACK: vec2u
) -> vec3u {
    let IS_OOB = any(XY >= IMG_SIZE);

    return select(
        textureLoad(
            TEX,
            select(XY, FALLBACK, IS_OOB),
            Z,
            0i
        ).rgb,
        vec3u(0u),
        IS_OOB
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