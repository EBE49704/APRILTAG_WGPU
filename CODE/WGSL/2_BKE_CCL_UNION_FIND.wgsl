struct T_PARAMS {
    SIZE: vec2u,
    INV_SIZE: vec2f,
    SIZE4x4: vec2u, // ceil(W / 4), ceil(H / 4)
    SIZE8x4: vec2u, // ceil(W / 8), ceil(H / 4)
    SIZE2x2: vec2u, // SIZE8x4 << vec2u(2u, 1u)
    CONFIG: vec2u, // x分量是左右镜像标志和图层数量，y是单张2x2块数量
}

struct T_BBOX_CAND_AT {
    IMGIDX: u32,
    ROOT: u32,
    X_MIN: atomic<u32>,
    X_MAX: atomic<u32>,
    Y_MIN: atomic<u32>,
    Y_MAX: atomic<u32>
}

struct T_BBOX_CAND {
    IMGIDX: u32,
    ROOT: u32,
    X_MIN: u32,
    X_MAX: u32,
    Y_MIN: u32,
    Y_MAX: u32
}

struct T_BBOX {
    IMGIDX: vec2u,
    MEM: vec2u,  // SEG_BASE, SEG_LEN
    BOX_X: vec2u, // X_MIN, X_MAX
    BOX_Y: vec2u, // Y_MIN, Y_MAX
    _1: vec2u,
    _2: vec2u,
    _3: vec2u,
    _4: vec2u,
}

const UMAX = 0xFFFFFFFFu;

@group(0) @binding(0) var<uniform> params: T_PARAMS;
@group(0) @binding(1) var<storage, read_write> BUF_LABEL: array<u32>;
@group(0) @binding(2) var<storage, read_write> BUF_LABEL_AT: array<atomic<u32>>; // UNION时使用此视图
@group(0) @binding(3) var TEX_2x2META: texture_2d_array<u32>;

@group(0) @binding(4) var<storage, read_write> CT_BBOX_CAND: atomic<u32>; // 分配id时使用此视图，需要清零
@group(0) @binding(5) var<storage, read_write> NUM_BBOX_CAND: u32;

@group(0) @binding(6) var<storage, read_write> CT_BBOX: atomic<u32>; // 需要清零

@group(0) @binding(7) var<storage, read_write> BUF_BBOX_CAND: array<T_BBOX_CAND>; // 复用作BUF_SLOT_2_BBOX
@group(0) @binding(8) var<storage, read_write> BUF_BBOX_CAND_AT: array<T_BBOX_CAND_AT>; // 原子求极值时使用此视图
@group(0) @binding(9) var<storage, read_write> BUF_BBOX_META: array<T_BBOX>; // 按最小尺寸过滤候选后写入

@group(0) @binding(10) var<storage, read_write> CT_SLOTS: atomic<u32>; // 需要清零
@group(0) @binding(11) var<storage, read_write> NUM_SLOTS: u32;

@group(0) @binding(12) var<storage, read_write> BUF_BBOX_SLOTS_AT: array<atomic<u32>>; // 需要清零
@group(0) @binding(13) var<storage, read_write> BUF_SLOT_2_BBOX: array<u32>;

@group(0) @binding(14) var<storage, read_write> DISPATCH_A: vec3u; // DETECT_CORNER 任务，NUM_SLOTS，工作组256
@group(0) @binding(15) var<storage, read_write> DISPATCH_B: vec3u; // SCAN任务，NUM_SLOTS，工作组256
@group(0) @binding(16) var<storage, read_write> DISPATCH_C: vec3u; // BBOX任务，NUM_BBOX，工作组64
@group(0) @binding(17) var<storage, read_write> SCAN_TASKS: array<vec2u>; // NUM_BLKS, NUM_WGS



// 执行顺序：INIT_LABEL -> COMPRESSION -> MERGE -> COMPRESSION -> ALLOC_BBOX -> COORD_EXTREME -> ALLOC_SLOTS -> ENVELOPE

// dispatch_workgroups = (ceil(TILE2x2_W / 8), ceil(TILE2x2_H / 8), NUM_STAG_LAYERS)
@compute @workgroup_size(8, 8, 1)
fn COMPRESSION(
    @builtin(global_invocation_id) gid: vec3u
) {
    if (any(gid.xy >= params.SIZE2x2)) {
        return;
    }

    let TILE_IDX = (gid.y * params.SIZE2x2.x) + gid.x + (params.CONFIG.y * gid.z); // CONFIG.y是单张块数
    var ROOT = BUF_LABEL[TILE_IDX];
    if (ROOT == UMAX) {
        return;
    }

    while (BUF_LABEL[ROOT] != ROOT) {
        ROOT = BUF_LABEL[ROOT];
        BUF_LABEL[TILE_IDX] = ROOT;
    }
}

//dispatch_workgroups = (ceil(TILE2x2_W / 8), ceil(TILE2x2_H / 8), NUM_STAG_LAYERS)
@compute @workgroup_size(8, 8, 1)
fn MERGE(
    @builtin(global_invocation_id) gid: vec3u
) {
    if (any(gid.xy >= params.SIZE2x2)) {
        return;
    }

    let LAYER = gid.z >> 2u;
    let LANE_IDX = gid.z & 3u;
    let META = textureLoad(TEX_2x2META, gid.xy, LAYER, 0i)[LANE_IDX];
    let T = bool(extractBits(META, 0u, 1u));
    let TR = bool(extractBits(META, 1u, 1u));
    let L = bool(extractBits(META, 2u, 1u));
    
    let TILE_IDX = (gid.y * params.SIZE2x2.x) + gid.x + (params.CONFIG.y * gid.z); // params.CONFIG.y = 单张图像块数
    let T_IDX = TILE_IDX - params.SIZE2x2.x;
    let TR_IDX = T_IDX + 1u;
    let L_IDX = TILE_IDX - 1u;

    if (T) {
        UNION(TILE_IDX, T_IDX);
    }

    if (TR) {
        UNION(TILE_IDX, TR_IDX);
    }

    if (L) {
        UNION(TILE_IDX, L_IDX);
    }
}

fn UNION(IDX_A: u32, IDX_B: u32) {
    var IS_LOOP = 1u;
    var IDX_A_ = IDX_A;
    var IDX_B_ = IDX_B;
    while(IS_LOOP != 0u) {
        var ROOT_A = atomicLoad(&BUF_LABEL_AT[IDX_A_]);
        while (atomicLoad(&BUF_LABEL_AT[ROOT_A]) != ROOT_A) {
            ROOT_A = atomicLoad(&BUF_LABEL_AT[ROOT_A]);
        }

        var ROOT_B = atomicLoad(&BUF_LABEL_AT[IDX_B_]);
        while (atomicLoad(&BUF_LABEL_AT[ROOT_B]) != ROOT_B) {
            ROOT_B = atomicLoad(&BUF_LABEL_AT[ROOT_B]);
        }

        if (ROOT_A != ROOT_B) {
            let IS_SWAP = select(0u, 0xFFFFFFFFu, ROOT_B < ROOT_A);

            let SWAP_ROOT = (ROOT_A ^ ROOT_B) & IS_SWAP;
            ROOT_A ^= SWAP_ROOT;
            ROOT_B ^= SWAP_ROOT;

            let SWAP_IDX = (IDX_A_ ^ IDX_B_) & IS_SWAP;
            IDX_A_ ^= SWAP_IDX;
            IDX_B_ ^= SWAP_IDX;

            let OLD = atomicMin(&BUF_LABEL_AT[ROOT_B], ROOT_A);
            IS_LOOP = OLD ^ ROOT_B;
            IDX_B_ = OLD;
        } else {
            break;
        }
    }
}

// dispatch_workgroups = (ceil(TILE2x2_W / 8), ceil(TILE2x2_H / 8), NUM_STAG_LAYERS)
@compute @workgroup_size(8, 8, 1)
fn ALLOC_BBOX (
    @builtin(global_invocation_id) gid: vec3u
) {
    if (any(gid.xy >= params.SIZE2x2)) {
        return;
    }

    let TILE_IDX = (gid.y * params.SIZE2x2.x) + gid.x + (params.CONFIG.y * gid.z);
    let ROOT = BUF_LABEL[TILE_IDX];

    if (ROOT == TILE_IDX) {
        let BBOX_ID = atomicAdd(&CT_BBOX_CAND, 1u);
        BUF_BBOX_CAND[BBOX_ID] = T_BBOX_CAND(
            gid.z,
            TILE_IDX,
            UMAX,
            0u,
            UMAX,
            0u
        );

        BUF_LABEL[TILE_IDX] = insertBits(BBOX_ID, 1u, 31u, 1u); // 最高位代表root
    }
}


// dispatch_workgroups = (ceil(TILE2x2_W / 8), ceil(TILE2x2_H / 8), NUM_RGBA_LAYERS)
@compute @workgroup_size(8, 8, 1)
fn COORD_EXTREME(
    @builtin(global_invocation_id) gid: vec3u
) {
    if (all(gid == vec3u(0u))) {
        DISPATCH_C.x = (NUM_BBOX_CAND + 63u) >> 6u;
    }

    if (any(gid.xy >= params.SIZE2x2)) {
        return;
    }

    let META = textureLoad(TEX_2x2META, gid.xy, gid.z, 0i);
    let PIX = extractBits(META, 4u, 4u);
    let EDGE = extractBits(META, 8u, 8u); // tt、ll、rr、bb
    let IS_VAILD = vec4<bool>(EDGE); // 至少有一个背景像素邻居

    let LAYER = gid.z << 2u;
    let TILE_IDX = (gid.y * params.SIZE2x2.x) + gid.x + (params.CONFIG.y * LAYER);

    if (IS_VAILD.r) {
        let ID = GET_BBOXID(TILE_IDX);
        EXTREME_EDGE(PIX.r, EDGE.r, ID, gid.xy);
    }

    if (IS_VAILD.g) {
        let ID = GET_BBOXID(TILE_IDX + params.CONFIG.y);
        EXTREME_EDGE(PIX.g, EDGE.g, ID, gid.xy);
    }

    if (IS_VAILD.b) {
        let ID = GET_BBOXID(TILE_IDX + params.CONFIG.y * 2u);
        EXTREME_EDGE(PIX.b, EDGE.b, ID, gid.xy);
    }

    if (IS_VAILD.a) {
        let ID = GET_BBOXID(TILE_IDX + params.CONFIG.y * 3u);
        EXTREME_EDGE(PIX.a, EDGE.a, ID, gid.xy);
    }

}

// indirect dispatch CT_BBOX_CAND
// DISPATCH_C
@compute @workgroup_size(64)
fn ALLOC_SLOTS(
    @builtin(global_invocation_id) gid: vec3u
) {
    if (gid.x >= NUM_BBOX_CAND) {
        return;
    }

    // 不变量：CT_SLOTS 与 CT_BBOX 必须在本函数内、同一分支里成对递增
    // （NUM_SLOTS 与 CT_SLOTS 是同一 u32 的两处绑定，见 ENVELOPE 的 DISPATCH_A/B 推导）。
    // 下游 ENVELOPE 用 NUM_SLOTS 推出 DISPATCH_A/B（SCAN_WGS），用 CT_BBOX 推出 DISPATCH_C：
    //   若两者可能不一致，零 bbox 批会让某个 indirect 计数保留上一批的旧值（例如 C=0、A/B 非 0），
    //   于是 INIT_CAND_BUF 被跳过，而 DETECT_CORNER/BITONIC_SORT 仍按旧任务数运行，读写上一批的数据。
    // 另外不要把“每批必须执行一次”的状态更新放进本 kernel，或任何由 CT_BBOX 派发计数的 kernel：
    //   dispatch 数为 0 时整个 kernel 被跳过，状态会静默少更新一次；旧版帧号计数器
    //   CT_TASKS += 1 放在 INIT_CAND_BUF 内，正是“零 bbox 批导致后续帧号整体错位”的根因。
    // 所以：尺寸过滤、atomicAdd(CT_SLOTS, LEN)、atomicAdd(CT_BBOX, 1) 必须始终留在同一 if 分支内。

    let META = BUF_BBOX_CAND[gid.x];
    let W = (META.X_MAX - META.X_MIN) >> 1u;
    let H = (META.Y_MAX - META.Y_MIN) >> 1u;

    // 极值贴边，黑连通域被画面截断，这种 bbox 的轮廓已沿边界走、角点必被钳制，直接剔除。
    let TOUCH = min(
        min(META.X_MIN, META.Y_MIN), // 左、上
        min(
            (params.SIZE.x << 1u) - META.X_MAX, // 右
            (params.SIZE.y << 1u) - META.Y_MAX // 下
        )
    );

    if (
        (W < 32u) ||
        (H < 32u) ||
        (TOUCH == 0u)
    ) {
        BUF_LABEL[META.ROOT] = UMAX;
        return;
    }

    let LEN = (W + H) << 1u;
    let SLOT_BASE = atomicAdd(&CT_SLOTS, LEN);
    let BBOX_ID = atomicAdd(&CT_BBOX, 1u);
    
    BUF_LABEL[META.ROOT] = insertBits(BBOX_ID, 1u, 31u, 1u);

    BUF_BBOX_META[BBOX_ID] = T_BBOX(
        vec2u(insertBits(META.IMGIDX, 1u, 31u, 1u), 0u), // 最高位代表bbox有效
        vec2u(SLOT_BASE, LEN),
        vec2u(META.X_MIN, META.X_MAX),
        vec2u(META.Y_MIN, META.Y_MAX),
        vec2u(0u),
        vec2u(0u),
        vec2u(0u),
        vec2u(0u)
    );
}

// dispatch_workgroups = (ceil(TILE2x2_W / 8), ceil(TILE2x2_H / 8), NUM_RGBA_LAYERS)
@compute @workgroup_size(8, 8, 1)
fn ENVELOPE(
    @builtin(global_invocation_id) gid: vec3u
) {
    if (all(gid == vec3u(0u))) {
        let SCAN_WGS = (NUM_SLOTS + 255u) >> 8u; 
        SCAN_TASKS[0] = vec2u(NUM_SLOTS, SCAN_WGS);
        DISPATCH_A.x = SCAN_WGS;
        DISPATCH_B.x = SCAN_WGS;
        DISPATCH_C.x = (atomicLoad(&CT_BBOX) + 63u) >> 6u;
    }

    if (any(gid.xy >= params.SIZE2x2)) {
        return;
    }

    let META = textureLoad(TEX_2x2META, gid.xy, gid.z, 0i);
    let PIX = extractBits(META, 4u, 4u);
    let EDGE = extractBits(META, 8u, 8u); // tt、ll、rr、bb
    let IS_VAILD = vec4<bool>(EDGE); // 至少有一个背景像素邻居

    let LAYER = gid.z << 2u;
    let TILE_IDX = (gid.y * params.SIZE2x2.x) + gid.x + (params.CONFIG.y * LAYER);

    if (IS_VAILD.r) {
        let ID = GET_BBOXID(TILE_IDX);
        if (ID != UMAX) {
            PROJECT_EDGE(PIX.r, EDGE.r, ID, gid.xy);
        }
    }

    if (IS_VAILD.g) {
        let ID = GET_BBOXID(TILE_IDX + params.CONFIG.y);
        if (ID != UMAX) {
            PROJECT_EDGE(PIX.g, EDGE.g, ID, gid.xy);
        }
    }

    if (IS_VAILD.b) {
        let ID = GET_BBOXID(TILE_IDX + params.CONFIG.y * 2u);
        if (ID != UMAX) {
            PROJECT_EDGE(PIX.b, EDGE.b, ID, gid.xy);
        }
    }

    if (IS_VAILD.a) {
        let ID = GET_BBOXID(TILE_IDX + params.CONFIG.y * 3u);
        if (ID != UMAX) {
            PROJECT_EDGE(PIX.a, EDGE.a, ID, gid.xy);
        }
    }
}

fn GET_BBOXID(TILE_IDX: u32) -> u32 {
    let ROOT = BUF_LABEL[TILE_IDX];
    if (ROOT == UMAX) {
        return UMAX;
    }

    let PTR = select(ROOT, TILE_IDX, bool(extractBits(ROOT, 31u, 1u)));
    let VAL = BUF_LABEL[PTR];
    // root 可能已被 ALLOC_SLOTS 置为无效（尺寸过滤），这里必须再判一次
    if (VAL == UMAX || !bool(extractBits(VAL, 31u, 1u))) {
        return UMAX;
    }

    return extractBits(VAL, 0u, 31u);
}

fn PROJECT_EDGE(PIX: u32, EDGES: u32, BBOX_ID: u32, TILE_XY: vec2u) {
    // T(x+0.5, y)
    // L(x, y+0.5)
    // R(x+1, y+0.5)
    // B(x+0.5, y+1)
    let EDGE_XY = TILE_XY << vec2u(2u); // tile坐标 -> *2转像素坐标 -> *2转edge坐标
    let PIX_XY = TILE_XY << vec2u(1u); // 用于计算slot id

    let A = extractBits(PIX, 0u, 1u);
    let B = extractBits(PIX, 1u, 1u);
    let C = extractBits(PIX, 2u, 1u);
    let D = extractBits(PIX, 3u, 1u);

    let META = BUF_BBOX_META[BBOX_ID];
    let BOX_X = META.BOX_X >> vec2u(1u); // 极值是edge坐标，转换为像素坐标，用于计算slot id
    let BOX_Y = META.BOX_Y >> vec2u(1u);
    let W = BOX_X.y - BOX_X.x;
    let H = BOX_Y.y - BOX_Y.x;
    let SEG_BASE = META.MEM.x;

    // bbox左上角为slot id0, 依次排列槽位：t edge从左上到右上，r edge从右上到右下，b edge从右下到左下，l edge从左下到左上
    // t0
    if (bool(extractBits(EDGES, 0u, 1u))) {
        let OFFSET = SEG_BASE; // 原点在左上点
        let SLOT_ID = PIX_XY.x - BOX_X.x;
        let EDGE = EDGE_XY.y + (u32(C > A) << 1u);

        let SLOT_IDX = SLOT_ID + OFFSET;
        let OLD = atomicMax(&BUF_BBOX_SLOTS_AT[SLOT_IDX], ~EDGE); // 原子数组初始化为0，取反使用max
        if (OLD == 0u) {
            BUF_SLOT_2_BBOX[SLOT_IDX] = BBOX_ID;
        }
    }

    // t1
    if (bool(extractBits(EDGES, 1u, 1u))) {
        let OFFSET = SEG_BASE;
        let SLOT_ID = (PIX_XY.x + 1u) - BOX_X.x;
        let EDGE = EDGE_XY.y + (u32(D > B) << 1u);

        let SLOT_IDX = SLOT_ID + OFFSET;
        let OLD = atomicMax(&BUF_BBOX_SLOTS_AT[SLOT_IDX], ~EDGE);
        if (OLD == 0u) {
            BUF_SLOT_2_BBOX[SLOT_IDX] = BBOX_ID;
        }
    }

    // l0
    if (bool(extractBits(EDGES, 2u, 1u))) {
        let OFFSET = SEG_BASE + H + (W << 1u); // 原点在左下点
        let SLOT_ID = BOX_Y.y - 1u - PIX_XY.y;
        let EDGE = EDGE_XY.x + (u32(B > A) << 1u);
        
        let SLOT_IDX = SLOT_ID + OFFSET;
        let OLD = atomicMax(&BUF_BBOX_SLOTS_AT[SLOT_IDX], ~EDGE);
        if (OLD == 0u) {
            BUF_SLOT_2_BBOX[SLOT_IDX] = BBOX_ID;
        }
    }

    // l1
    if (bool(extractBits(EDGES, 3u, 1u))) {
        let OFFSET = SEG_BASE + H + (W << 1u);
        let SLOT_ID = BOX_Y.y - 2u - PIX_XY.y;
        let EDGE = EDGE_XY.x + (u32(D > C) << 1u);
        
        let SLOT_IDX = SLOT_ID + OFFSET;
        let OLD = atomicMax(&BUF_BBOX_SLOTS_AT[SLOT_IDX], ~EDGE);
        if (OLD == 0u) {
            BUF_SLOT_2_BBOX[SLOT_IDX] = BBOX_ID;
        }
    }

    // r0
    if (bool(extractBits(EDGES, 4u, 1u))) {
        let OFFSET = SEG_BASE + W; // 原点在右上点
        let SLOT_ID = PIX_XY.y - BOX_Y.x;
        let EDGE = EDGE_XY.x + 2u + (B << 1u);
        
        let SLOT_IDX = SLOT_ID + OFFSET;
        let OLD = atomicMax(&BUF_BBOX_SLOTS_AT[SLOT_IDX], EDGE); // 不取反
        if (OLD == 0u) {
            BUF_SLOT_2_BBOX[SLOT_IDX] = BBOX_ID;
        }
    }

    // r1
    if (bool(extractBits(EDGES, 5u, 1u))) {
        let OFFSET = SEG_BASE + W; // 原点在右上点
        let SLOT_ID = (PIX_XY.y + 1u) - BOX_Y.x;
        let EDGE = EDGE_XY.x + 2u + (D << 1u);
        
        let SLOT_IDX = SLOT_ID + OFFSET;
        let OLD = atomicMax(&BUF_BBOX_SLOTS_AT[SLOT_IDX], EDGE);
        if (OLD == 0u) {
            BUF_SLOT_2_BBOX[SLOT_IDX] = BBOX_ID;
        }
    }

    // b0
    if (bool(extractBits(EDGES, 6u, 1u))) {
        let OFFSET = SEG_BASE + W + H; // 原点在右下点
        let SLOT_ID = BOX_X.y - 1u - PIX_XY.x;
        let EDGE = EDGE_XY.y + 2u + (C << 1u);
        
        let SLOT_IDX = SLOT_ID + OFFSET;
        let OLD = atomicMax(&BUF_BBOX_SLOTS_AT[SLOT_IDX], EDGE);
        if (OLD == 0u) {
            BUF_SLOT_2_BBOX[SLOT_IDX] = BBOX_ID;
        }
    }

    // b1
    if (bool(extractBits(EDGES, 7u, 1u))) {
        let OFFSET = SEG_BASE + W + H; // 原点在右下点
        let SLOT_ID = BOX_X.y - 2u - PIX_XY.x;
        let EDGE = EDGE_XY.y + 2u + (D << 1u);
        
        let SLOT_IDX = SLOT_ID + OFFSET;
        let OLD = atomicMax(&BUF_BBOX_SLOTS_AT[SLOT_IDX], EDGE);
        if (OLD == 0u) {
            BUF_SLOT_2_BBOX[SLOT_IDX] = BBOX_ID;
        }
    }
}

fn EXTREME_EDGE(PIX: u32, EDGE: u32, BBOX_ID: u32, TILE_XY: vec2u) {
    // T(x+0.5, y)
    // L(x, y+0.5)
    // R(x+1, y+0.5)
    // B(x+0.5, y+1)
    let XY = TILE_XY << vec2u(2u); // tile坐标 -> *2转像素坐标 -> *2转edge坐标

    let E_T = extractBits(EDGE, 0u, 2u);
    let E_L = extractBits(EDGE, 2u, 2u);
    let E_R = extractBits(EDGE, 4u, 2u);
    let E_B = extractBits(EDGE, 6u, 2u);

    let A = extractBits(PIX, 0u, 1u);
    let B = extractBits(PIX, 1u, 1u);
    let C = extractBits(PIX, 2u, 1u);
    let D = extractBits(PIX, 3u, 1u);

    if (bool(E_T)) {
        let T0 = select(
            UMAX,
            XY.y + (u32(C > A) << 1u),
            bool(E_T & 1u) // 若该槽位有边，只可能是A、C
        );

        let T1 = select(
            UMAX,
            XY.y + (u32(D > B) << 1u),
            bool(E_T >> 1u) // 若该槽位有边，只可能是B, D
        );

        atomicMin(&BUF_BBOX_CAND_AT[BBOX_ID].Y_MIN, min(T0, T1));
    }

    if (bool(E_L)) {
        let L0 = select(
            UMAX,
            XY.x + (u32(B > A) << 1u),
            bool(E_L & 1u) // 若该槽位有边，只可能是A、B
        );

        let L1 = select(
            UMAX,
            XY.x + (u32(D > C) << 1u),
            bool(E_L >> 1u) // 若该槽位有边，只可能是C、D
        );

        atomicMin(&BUF_BBOX_CAND_AT[BBOX_ID].X_MIN, min(L0, L1));
    }

    if (bool(E_R)) {
        let R0 = select(
            0u,
            XY.x + 2u + (B << 1u),
            bool(E_R & 1u) // 若该槽位有边，只可能是A、B
        );

        let R1 = select(
            0u,
            XY.x + 2u + (D << 1u),
            bool(E_R >> 1u) // 若该槽位有边，只可能是C、D
        );

        atomicMax(&BUF_BBOX_CAND_AT[BBOX_ID].X_MAX, max(R0, R1));
    }

    if (bool(E_B)) {
        let B0 = select(
            0u,
            XY.y + 2u + (C << 1u),
            bool(E_B & 1u) // 若该槽位有边，只可能是A、C
        );

        let B1 = select(
            0u,
            XY.y + 2u + (D << 1u),
            bool(E_B >> 1u) // 若该槽位有边，只可能是B, D
        );

        atomicMax(&BUF_BBOX_CAND_AT[BBOX_ID].Y_MAX, max(B0, B1));
    }
}