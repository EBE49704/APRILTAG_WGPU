struct T_PARAMS {
    SIZE: vec2u,
    INV_SIZE: vec2f,
    MINMAX_SIZE: vec2u, // ceil(W / 4), ceil(W / 4)
    PACK_SIZE: vec2u, // ceil(W / 8), ceil(H / 4)
    SEAM_H_SIZE: vec2u,
    SEAM_V_SIZE: vec2u,
}

struct T_STATE {
    SEED: vec2u,
    H: vec2u,
    V: vec2u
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

//
// 一个闭合轮廓要覆盖宽度 W、高度 H，至少需要：
// 水平方向走过 W 个单位，再返回，消耗 2W 条边。
// 垂直方向走过 H 个单位，再返回，消耗 2H 条边。

@group(0) @binding(0) var<uniform> params: T_PARAMS;
@group(0) @binding(1) var<storage, read_write> NUM_EDGES: u32;

@group(0) @binding(2) var<storage, read> BUF_EDGES: array<u32>;
@group(0) @binding(3) var<storage, read> BUF_EDGEXY: array<u32>;
@group(0) @binding(4) var<storage, read_write> BUF_EDGE_IMGIDX: array<u32>; // edge 来自哪个层和哪个分量

@group(0) @binding(5) var<storage, read_write> BUF_ITER_STATE_A: array<T_STATE>;
@group(0) @binding(6) var<storage, read_write> BUF_ITER_STATE_B: array<T_STATE>;

@group(0) @binding(7) var<storage, read> BUF_ITER_STATE: array<T_STATE>; // 只需在python侧根据迭代次数传入最新数据所在buffer即可
@group(0) @binding(8) var<storage, read_write> CT_BBOX: atomic<u32>; // 需要清零
@group(0) @binding(9) var<storage, read_write> CT_SLOTS: atomic<u32>; // 需要清零


// 复用旧数据所在的BUF_STATE buffer，同样需要迭代次数决定
@group(0) @binding(10) var<storage, read_write> BUF_EDGE_2_BBOX: array<u32>; // 需要清零，形状为NUM_EDGES，通过edge查找所属bbox id
@group(0) @binding(11) var<storage, read_write> BUF_BBOX_METADATA: array<T_BBOX>; // 形状为CT_BBOX
//@group(0) @binding(12) var<storage, read_write> BUF_BBOX_IMGIDX: array<u32>; // 形状为CT_BBOX 存储root edge 来自哪个层和哪个分量

@group(0) @binding(13) var<storage, read_write> BUF_BBOX_SLOTS_W: array<atomic<u32>>; // 需要清零，形状为CT_SLOTS，打包存储深度值和BBOX索引，注意：块内索引可利用gid算出，不必存储

@group(0) @binding(14) var<storage, read_write> NUM_SLOTS: u32;
@group(0) @binding(15) var<storage, read_write> BUF_BBOX_SLOTS: array<u32>;
@group(0) @binding(16) var<storage, read_write> BUF_SLOT_2_BBOX: array<u32>;
@group(0) @binding(17) var<storage, read_write> DISPATCH_SCAN: vec3u;
@group(0) @binding(18) var<storage, read_write> DISPATCH_BBOX: vec3u;
@group(0) @binding(19) var<storage, read_write> NUM_BBOXS: u32;
@group(0) @binding(20) var<storage, read_write> SCAN_TASKS: array<vec2u>; // NUM_BLKS, NUM_WGS
// @group(0) @binding(19) var<storage, read_write> DEBUG: array<u32>;


fn UNPACK_EDGEXY(DATA: u32) -> vec2u {
    // 警告，原始图像宽高不得大于32767
    // T(x+0.5, y)
    // L(x, y +0.5)
    // R(x+1, y+0.5)
    // B(x+0.5, y+1)

    let DIR = DATA >> 30u;
    let IDX = DATA & 0x3FFFFFFFu;
    let ROW = IDX / params.SIZE.x;
    let COL = IDX - ROW * params.SIZE.x;

    let Y = ROW << 1u;
    let X = COL << 1u;

    let D0 = DIR & 1u;
    let D1 = DIR >> 1u;

    return vec2u(
        X + 1u + D1 - D0,
        Y + D0 + D1
    );
}

@compute @workgroup_size(256)
fn ITER_INIT(@builtin(global_invocation_id) gid: vec3<u32>) {
    let EDGE_ID = gid.x;

    if (EDGE_ID >= NUM_EDGES) {
        return;
    }

    let P = UNPACK_EDGEXY(
        BUF_EDGEXY[EDGE_ID]
    );

    BUF_ITER_STATE_A[EDGE_ID] = T_STATE(
        vec2u(
            BUF_EDGES[EDGE_ID], // 后继边id
            EDGE_ID // 最大id初始化为自身
        ),

        vec2u(
            (P.x << 16u) | P.y, // L
            ((65535u - P.x) << 16u) | P.y // R
        ),

        vec2u(
            (P.y << 16u) | P.x, // T
            ((65535u - P.y) << 16u) | P.x // B
        )
    );
}


@compute @workgroup_size(256)
fn ITER_MAXID(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;

    if (i >= NUM_EDGES) {
        return;
    }

    let A = BUF_ITER_STATE_A[i];
    let B = BUF_ITER_STATE_A[A.SEED.x];
    let C = BUF_ITER_STATE_A[B.SEED.x];
    let D = BUF_ITER_STATE_A[C.SEED.x];

    BUF_ITER_STATE_B[i] = T_STATE(
        vec2u(
            D.SEED.x,
            max(
                max(A.SEED.y, B.SEED.y),
                max(C.SEED.y, D.SEED.y)
            )
        ),

        vec2u(
            min(
                min(A.H, B.H),
                min(C.H, D.H)
            )
        ),

        vec2u(
            min(
                min(A.V, B.V),
                min(C.V, D.V)
            )
        )
    );
}


@compute @workgroup_size(256)
fn ALLOC_BBOX(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;

    if (i >= NUM_EDGES) {
        return;
    }

    let STATE = BUF_ITER_STATE[i];
    // 自身ID是最大ID时，筛选出候选root
    if (STATE.SEED.y != i) {
        return;
    }

    BUF_EDGE_2_BBOX[i] = 0u; //代替clear_buffer的方案

    let X_MIN = STATE.H.x >> 16u;
    let X_MAX = 65535u - (STATE.H.y >> 16u);
    let Y_MIN = STATE.V.x >> 16u;
    let Y_MAX = 65535u - (STATE.V.y >> 16u);

    let W = (X_MAX - X_MIN) >> 1u;
    let H = (Y_MAX - Y_MIN) >> 1u;
    
    //剔除噪声导致的细小contour，减轻下游apriltag算法压力
    if (
        (W < 32u) ||
        (H < 32u)
    ) {
        return;
    }
    
    // 未收敛contour需要整体丢弃
    // 已确认BUF_EDGES的拓扑正确，全体节点的degree恒为2
    if (
        BUF_ITER_STATE[
            BUF_EDGES[i] // 若不收敛，root的后继必然属于另一条断链，使得最大ID发生变化
        ].SEED.y != i
    ) {
        return;
    }
    
    // 分配内存
    let LEN = (W + H) << 1u; // 槽位总量受到多方面影响，如低对比度剔除，小面积contour剔除，未收敛剔除（迭代次数足够大，更多的凹形会被分配bbox）
    let SLOT_BASE = atomicAdd(&CT_SLOTS, LEN);
    let BBOX_IDX = atomicAdd(&CT_BBOX, 1u);

    BUF_BBOX_METADATA[BBOX_IDX] = T_BBOX(
        vec2u(insertBits(BUF_EDGE_IMGIDX[i], 1u, 31u, 1u), 0u), //最高位代表bbox有效
        vec2u(SLOT_BASE, LEN),
        vec2u(X_MIN, X_MAX),
        vec2u(Y_MIN, Y_MAX),
        vec2u(0u),
        vec2u(0u),
        vec2u(0u),
        vec2u(0u)
    );

    //BUF_BBOX_IMGIDX[BBOX_IDX] = BUF_EDGE_IMGIDX[i];
    
    // 基址加一代表有效bbox，使得PROJECT_EDGE跳过未被分配bbox的contour，使用基址时应当还原。
    BUF_EDGE_2_BBOX[i] = BBOX_IDX + 1u;
}

@compute @workgroup_size(256)
fn PROJECT_EDGE(@builtin(global_invocation_id) gid: vec3<u32>) {
    // 本函数假设拍摄主体物为凸型（apriltag），通过比较深度值修补遮挡或噪声导致的凹型。
    // 函数根据“凸型的曼哈顿周长等于其包围盒周长”这一特性，将edge映射到槽位，利用空间先验对contour进行高效排序。（严格来说是排序采样点，原始contour的空间拓扑已被破坏）
    if (all(gid == vec3u(0u))) {
        // 为下游前缀和算法进行初始化
        let SCAN_WGS = (NUM_SLOTS + 255u) >> 8u; 
        let BBOX_WGS = (NUM_BBOXS + 63u) >> 6u;

        SCAN_TASKS[0] = vec2u(NUM_SLOTS, SCAN_WGS);
        DISPATCH_SCAN.x = SCAN_WGS; // BUF_B
        DISPATCH_BBOX.x = BBOX_WGS; // BUF_C
    }

    let i = gid.x;
    if (i >= NUM_EDGES) {
        return;
    }

    let LABEL = BUF_ITER_STATE[i].SEED.y;

    // 当前 LABEL 必须是自身 LABEL 等于自身 ID 的节点
    // 代替clear_buffer的方案
    if (BUF_ITER_STATE[LABEL].SEED.y != LABEL) {
        return;
    }

    // 检查当前LABEL是否被分配了bbox
    let CHK_VAL = BUF_EDGE_2_BBOX[LABEL];
    if (CHK_VAL == 0u) {
        return;
    }
    
    let EDGEXY = BUF_EDGEXY[i];
    let DIR = EDGEXY >> 30u;
    let EDGE = UNPACK_EDGEXY(EDGEXY);

    let BBOX_IDX = CHK_VAL - 1u;
    let BOX = BUF_BBOX_METADATA[BBOX_IDX];

    // EDGE的LR边x轴一定是偶数，y轴一定是奇数，TB边相反。而四个极值全是偶数，因此需要减去1解决
    let W = (BOX.BOX_X.y - BOX.BOX_X.x) >> 1u;
    let H = (BOX.BOX_Y.y - BOX.BOX_Y.x) >> 1u;

    let SLOT_ID = (
        select(
            0u,
            (EDGE.x - BOX.BOX_X.x - 1u) >> 1u,
            DIR == 0u // edge T边投影到包围盒T边槽位
        ) |

        select(
            0u,
            ((W << 1u) + H) + ((BOX.BOX_Y.y - EDGE.y - 1u) >> 1u),
            DIR == 1u // edge L到包围盒L
        ) |

        select(
            0u,
            W + ((EDGE.y - BOX.BOX_Y.x - 1u) >> 1u),
            DIR == 2u // edge R到包围盒R
        ) |

        select(
            0u,
            W + H + ((BOX.BOX_X.y - EDGE.x - 1u) >> 1u),
            DIR == 3u // edge B到包围盒B
        )
    );

    let DEPTH = (
        select(
            0u,
            0xFFFFu - EDGE.y,
            DIR == 0u
        ) |

        select(
            0u,
            0xFFFFu - EDGE.x,
            DIR == 1u
        ) |
        
        select(
            0u,
            EDGE.x,
            DIR == 2u
        ) |

        select(
            0u,
            EDGE.y,
            DIR == 3u
        )
    );

    // 一个有意思的特性，坐标的其中一个轴会被锁定（对齐）在槽位，而另一个轴则反映了真实数据的“深度”。
    // 例如bbox T、B段的“深度”由EDGE.y决定
    // 假定深度最大值为外侧edge，通过max剔除发生折返的edge。
    let IDX = BOX.MEM.x + SLOT_ID;
    let PACK = (DEPTH << 16u) | DIR; // 由于使用了特殊编码，PACK不可能为0，因此0代表空槽。同时，可从数学上证明任意槽位至少被分配一次edge，不存在空槽。

    let OLD = atomicMax(&BUF_BBOX_SLOTS_W[IDX], PACK);

    // 主机侧每次dispatch执行clear_buffer，刷写数组为0
    if (OLD == 0u) {
        BUF_SLOT_2_BBOX[IDX] = BBOX_IDX;
    }
}


// fn CALC_SLOTXY(SLOT_ID: u32, DIR: u32, DEPTH: u32, BOX_X: vec2u, BOX_Y: vec2u) -> vec2u {
//     let W = (BOX_X.y - BOX_X.x);
//     let H = (BOX_Y.y - BOX_Y.x);
//     let SLOT = SLOT_ID << 1u;


//     return (
//         select(
//             vec2u(0u),
//             vec2u(BOX_X.x + SLOT + 1u, 0xFFFFu - DEPTH),
//             DIR == 0u
//         ) |
//         select(
//             vec2u(0u),
//             vec2u(
//                 0xFFFFu - DEPTH,
//                 BOX_Y.y - (SLOT - H - (W << 1u)) - 1u
//             ),
//             DIR == 1u
//         ) |
//         select(
//             vec2u(0u),
//             vec2u(DEPTH, BOX_Y.x + (SLOT - W) + 1u),
//             DIR == 2u
//         ) |
//         select(
//             vec2u(0u),
//             vec2u(
//                 BOX_X.y - (SLOT - W - H) - 1u,
//                 DEPTH
//             ),
//             DIR == 3u
//         )
//     );
// }

// fn CALC_BOXXY(SLOT_ID: u32, DIR: u32, DEPTH: u32, BOX_X: vec2u, BOX_Y: vec2u) -> vec2u {
//     let W = (BOX_X.y - BOX_X.x);
//     let H = (BOX_Y.y - BOX_Y.x);
//     let SLOT = SLOT_ID << 1u;


//     return (
//         select(
//             vec2u(0u),
//             vec2u(BOX_X.x + SLOT + 1u, BOX_Y.x),
//             DIR == 0u
//         ) |
//         select(
//             vec2u(0u),
//             vec2u(
//                 BOX_X.x,
//                 BOX_Y.y - (SLOT - H - (W << 1u)) - 1u
//             ),
//             DIR == 1u
//         ) |
//         select(
//             vec2u(0u),
//             vec2u(BOX_X.y, BOX_Y.x + (SLOT - W) + 1u),
//             DIR == 2u
//         ) |
//         select(
//             vec2u(0u),
//             vec2u(
//                 BOX_X.y - (SLOT - W - H) - 1u,
//                 BOX_Y.y
//             ),
//             DIR == 3u
//         )
//     );
// }


// @compute @workgroup_size(256)
// fn SHOW_BBOX(@builtin(global_invocation_id) gid: vec3<u32>) {
//     let GID = gid.x;

//     if (GID >= NUM_SLOTS) {
//         return;
//     }

//     let PACK = BUF_BBOX_SLOTS[GID];
//     let DEPTH = PACK >> 16u;
//     let BBOX_IDX = BUF_SLOT_2_BBOX[GID];
//     let DIR = PACK & 0xFFFFu;

//     let LAYER = BUF_BBOX_IMGIDX[BBOX_IDX];

//     if (LAYER != 15u) {
//         return;
//     }

    

//     let META = BUF_BBOX_METADATA[BBOX_IDX];
//     let SLOT_ID = GID - META.MEM.x;
//     let XY = CALC_SLOTXY(SLOT_ID, DIR, DEPTH, META.BOX_X, META.BOX_Y) >> vec2u(1u);
//     let XY2 = CALC_BOXXY(SLOT_ID, DIR, DEPTH, META.BOX_X, META.BOX_Y) >> vec2u(1u);

    
    
//     let IDX = (XY.y * params.SIZE.x) + XY.x; 
//     let IDX2 = (XY2.y * params.SIZE.x) + XY2.x;
//     DEBUG[IDX] = 8u;
//     DEBUG[IDX2] = 3u;
    
// }