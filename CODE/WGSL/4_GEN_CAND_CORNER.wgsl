struct T_BBOX {
    IMGIDX: vec2u,
    MEM: vec2u,  // SEG_BASE, SEG_LEN
    BOX_X: vec2u, // 复用BOX_X作BOX_MIN
    BOX_Y: vec2u, // 复用BOX_Y作CONFIG，(WINDOW, SAMP_LEVEL)，window在排序部分被复用写入真实候选数
    CENTROID: vec2u,
    _2: vec2u,
    _3: vec2u,
    _4: vec2u,
}

@group(0) @binding(0) var<storage, read_write> NUM_SLOTS: u32;
@group(0) @binding(1) var<storage, read_write> NUM_BBOXS: u32;
@group(0) @binding(2) var<storage, read_write> BUF_SLOT_2_BBOX: array<u32>;
@group(0) @binding(3) var<storage, read_write> BUF_BBOX_META: array<T_BBOX>;
@group(0) @binding(4) var<storage, read_write> BUF_PREFIX: array<vec2u>; // NUM_SLOTS

@group(0) @binding(5) var<storage, read_write> BUF_TOP10_CAND: array<u32>; // NUM_BBOX * 128
@group(0) @binding(6) var<storage, read_write> BUF_TOP10_CAND_AT: array<atomic<u32>>; // 同名buffer声明为原子

@group(0) @binding(7) var<storage, read_write> DISPATCH_A: vec3u;
@group(0) @binding(8) var<storage, read_write> DISPATCH_B: vec3u;
@group(0) @binding(9) var<storage, read_write> CT_DETECT_TASK: u32; // 用于8_SAVE_TAGS.wgsl
// @group(0) @binding(9) var<storage, read_write> BUF_CORNER_DEBUG: array<f32>;

fn GET_PREFIX_PREV_XY(SLOT_IDX: u32) -> vec2u {
    if (SLOT_IDX == 0u) {
        return vec2u(0u);
    }

    return BUF_PREFIX[SLOT_IDX - 1u];
}

fn GET_XY(SLOT_IDX: u32) -> vec2u {
    let M = BUF_PREFIX[SLOT_IDX];
    if (SLOT_IDX > 0u) {
        return M - BUF_PREFIX[SLOT_IDX - 1u];
    }

    return M;
}

// 注意：全局包含性前缀和，利用模32特性避免64位运算，查询区间不得大于65535。
fn GET_RANGE_SUM_XY(
    START: u32,
    END: u32,
    SEG_BASE: u32,
    SEG_LEN: u32
) -> vec2u {
    let G_END = BUF_PREFIX[SEG_BASE + END];

    if (START <= END) {
        return G_END - GET_PREFIX_PREV_XY(SEG_BASE + START);
    }

    let TAIL = (
        BUF_PREFIX[SEG_BASE + SEG_LEN - 1u] -
        GET_PREFIX_PREV_XY(SEG_BASE + START)
    );

    let HEAD = G_END - GET_PREFIX_PREV_XY(SEG_BASE);

    
    return TAIL + HEAD;
}


fn RANGE_MEAN(
    START: u32,
    END: u32,
    SEG_BASE: u32,
    SEG_LEN: u32
) -> vec2f {
    let N = select(
        (END - START) + 1u,
        (SEG_LEN - START) + (END + 1u),
        START > END
    );

    return vec2f(GET_RANGE_SUM_XY(START, END, SEG_BASE, SEG_LEN)) / f32(N);
}


// indirect dispatch
// DISPATCH_C
@compute @workgroup_size(64)
fn INIT_CAND_BUF(@builtin(global_invocation_id) gid: vec3u) {
    // 利用前缀矩取轮廓质心，将质心写入元数据，为后续的极角规约做准备
    let BBOX_ID = gid.x;

    if (gid.x == 0u) {
        DISPATCH_B.x = NUM_BBOXS; // BUF_B
        CT_DETECT_TASK += 1u;
    }

    if (BBOX_ID >= NUM_BBOXS) {
        return;
    }

    let META = BUF_BBOX_META[BBOX_ID];
    let SEG_BASE = META.MEM.x;
    let SEG_LEN = META.MEM.y;
    let BOX_MIN = vec2u(META.BOX_X.x, META.BOX_Y.x);


    // 注意：由于64位除法太麻烦，此处只取低32位前缀矩
    // 当轮廓点坐标全为65535时，轮廓长度不能超过65535，否则质心计算错误
    // 极角计算时离质心远的轮廓点对于质心精度不敏感，且apriltag的四个角点在极坐标分布稀疏，难以发生极角槽位冲突，因此精度不影响极角规约结果。
    let CENTROID = vec2f(
        BUF_PREFIX[SEG_BASE + SEG_LEN - 1u] - 
        GET_PREFIX_PREV_XY(SEG_BASE)
    ) / vec2f(f32(SEG_LEN));

    // 若不设置钳位，当轮廓尺度增加时，角点周围的平滑渐变区域正比增加
    let WINDOW = min(16u, SEG_LEN / 12u);
    //let WINDOW = SEG_LEN / 12u;

    // 根据轮廓大小决定桶大小
    // 注意，SEG_LEN是槽位长度，不代表采样点凸包周长，目前暂不确定是否需要凸包周长
    let CASE = u32(
        (f32(SEG_LEN) / f32(WINDOW)) * 1.25f // 系数越小，到达切换阈值所需的 SEG_LEN 越大，切换大层级越晚。
    );

    let SAMP_LEVEL = (
        select(0u, 1u, CASE >= 64u && CASE < 128u) |
        select(0u, 2u, CASE >= 32u && CASE < 64u) |
        select(0u, 3u, CASE < 32u)
    );
    BUF_BBOX_META[BBOX_ID].BOX_X = BOX_MIN;
    BUF_BBOX_META[BBOX_ID].BOX_Y = vec2u(WINDOW, SAMP_LEVEL); //复用
    BUF_BBOX_META[BBOX_ID].CENTROID = vec2u(CENTROID); 
    

    // 初始化BUFFER
    //let n = 128u >> SAMP_LEVEL;
    let CAND_BASE = BBOX_ID << 7u; // 128元素
    for (var i = 0u; i < 128u; i += 1u) {
        BUF_TOP10_CAND[CAND_BASE + i] = 0u;
    }
}

// indirect dispatch 
// DISPATCH_A
@compute @workgroup_size(256)
fn DETECT_CORNER(@builtin(global_invocation_id) gid: vec3u) {
    let SLOT_IDX = gid.x;
    if (SLOT_IDX >= NUM_SLOTS) {
        return;
    }

    let BBOX_ID = BUF_SLOT_2_BBOX[SLOT_IDX];
    let META = BUF_BBOX_META[BBOX_ID];
    let SEG_BASE = META.MEM.x;
    let SEG_LEN = META.MEM.y;
    let CENTROID = META.CENTROID; //轮廓点集质心，用于计算极角
    let WINDOW = META.BOX_Y.x; // 复用字段
    let SAMP_LEVEL = META.BOX_Y.y;

    let JOIN = SLOT_IDX - SEG_BASE; // LOCAL_ID

    let START_PREV = (JOIN + SEG_LEN - WINDOW) % SEG_LEN;

    let END_NEXT = (JOIN + WINDOW) % SEG_LEN;

    // 计算前后窗口点集的质心，将坐标前缀和除以查询区间点数
    let XY_PREV = RANGE_MEAN(
        START_PREV,
        JOIN,
        SEG_BASE,
        SEG_LEN
    );

    let XY_NEXT = RANGE_MEAN(
        JOIN,
        END_NEXT,
        SEG_BASE,
        SEG_LEN
    );

    // 取当前槽位的坐标
    let XY_JOIN = GET_XY(SLOT_IDX);

    // 偏转角，若将VEC_PJ替换为VEC_JP，即为内角
    let VEC_PJ = vec2f(XY_JOIN) - XY_PREV;
    let VEC_JN = XY_NEXT - vec2f(XY_JOIN);

    // 在平方域中计算数值
    // 归一化部分乘上平方根倒数比除以length()更快
    let LEN_PJ_SQR = dot(VEC_PJ, VEC_PJ);
    let LEN_JN_SQR = dot(VEC_JN, VEC_JN);

    // 单位向量
    let U1 = VEC_PJ * inverseSqrt(
        select(
            1f,
            LEN_PJ_SQR,
            LEN_PJ_SQR > 0f
        )
    );
    
    let U2 = VEC_JN * inverseSqrt(
        select(
            1f,
            LEN_JN_SQR,
            LEN_JN_SQR > 0f
        )
    );

    // 将向量作为坐标，等效于求单位圆上两点的距离
    let DELTA = U1 - U2;
    let LEN_DELTA = dot(DELTA, DELTA);
    
    let SCORE = clamp(0.25f * LEN_DELTA, 0f, 1f);

    // 对候选角点进行操作
    // 剔除直线段上的低响应值，和线段锯齿上的极端响应值。
    // SCORE = sin2(theta / 2)
    // (SCORE >= 30d) && (SCORE < 134d)
    // var DBG_SCORE = 0f;
    // DBG_SCORE = SCORE;
    if ((SCORE >= 0.067f) && (SCORE < 0.85f)) {
        let DIFF = vec2i(XY_JOIN) - vec2i(CENTROID);
        let ABS = abs(DIFF);
        
        let L1 = ABS.x + ABS.y;
        
        let NUMER1 = select(
            L1 + ABS.x,
            ABS.y,
            DIFF.x >= 0i
        );
        
        let NUMER2 = select(
            2i * L1 + ABS.y,
            3i * L1 + ABS.x,
            DIFF.x >= 0i
        );

        let NUMER = select(
            NUMER2,
            NUMER1,
            DIFF.y >= 0i
        );

        let FRAC = clamp(0.25f * (f32(NUMER) / f32(L1)), 0f, 1f);
        let PHASED = fract(FRAC + 0.5f); // 起始相位 +180°：左上→右上→右下→左下
        let ANGLE = select(PHASED, 0f, L1 == 0i); // L1==0 定向到首个槽位，后续按质心距离 atomicMax 裁决
        let ANGLE_128 = min(
            127u,
            u32(floor(ANGLE * 128.0f))
        );

        let ANGLE_IDX = (ANGLE_128 >> SAMP_LEVEL) + (BBOX_ID << 7u); // 小层级时，只写入头部64，32，16元素

        // 坐标以0.5精度存储，最大65535，L1右移1位，小尺度轮廓不易触发L1仲裁，大尺度轮廓则对L1不敏感，因此截断是安全的。
        let PACK = (
            ((u32(L1) >> 1u) << 16u) |
            JOIN // local slot id, 不超过65535
        );

        atomicMax(
            &BUF_TOP10_CAND_AT[ANGLE_IDX], // 下游对每个段（128元素）进行双调排序，截取top10
            PACK
        );
    }

    // BUF_CORNER_DEBUG[SLOT_IDX] = DBG_SCORE;
}


var<workgroup> SHM_SORT: array<u32, 128>;
var<workgroup> SHM_ANGLE_2_SLOT: array<u32, 128>;
var<workgroup> SHM_CT_CAND: atomic<u32>;
var<workgroup> SHM_N: u32;

@compute @workgroup_size(128)
// dispatch_size = NUM_BBOXS
// DISPATCH_B
fn BITONIC_SORT(
    @builtin(global_invocation_id) gid: vec3u,
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    if (gid.x == 0u) {
        DISPATCH_A.x = NUM_BBOXS << 2u; // 给refine edges使用
    }

    let BBOX_ID = wid.x;
    let SAMP_LEVEL = BUF_BBOX_META[BBOX_ID].BOX_Y.y; // 复用字段
    let n = 128u >> SAMP_LEVEL;

    // 只加载前 n 个元素。
    // 由于n是2的幂，排序部分限制了线程号，因此不必清零
    if (lid < n) {
        let PACK = BUF_TOP10_CAND[gid.x];
        SHM_ANGLE_2_SLOT[lid] = extractBits(PACK, 0u, 16u);

        let SORT_KEY = insertBits(PACK, lid + 1u, 0u, 16u); // 0是空桶
        SHM_SORT[lid] = select(SORT_KEY, 0u, PACK == 0u);
    }

    // 不知为何，不能自动清零。
    if (lid == 0u) {
        SHM_N = n;
        atomicStore(&SHM_CT_CAND, 0u);
    }

    workgroupBarrier();

    // 按质心距离降序排列前 n 项
    // 必须始终执行128循环，否则d3d12编译器报错
    for (var k = 2u; k <= SHM_N; k = k << 1u) {
        for (var j = k >> 1u; j > 0u; j = j >> 1u) {
            if (lid < n) {
                let partner = lid ^ j;

                // 每对元素只处理一次
                if (partner > lid) {
                    // 最后一趟 k == n 时，所有分区均为降序
                    let ascending = (lid & k) != 0u;

                    let a = SHM_SORT[lid];
                    let b = SHM_SORT[partner];

                    let should_swap =
                        (ascending && a > b) ||
                        (!ascending && a < b);

                    if (should_swap) {
                        SHM_SORT[lid] = b;
                        SHM_SORT[partner] = a;
                    }
                }
            }

            workgroupBarrier();
        }
    }

    // 提取 top10，并 padding 到 16 项
    if (lid < 16u) {
        let PACK = SHM_SORT[lid];
        let NEW_PACK = select(
            extractBits(PACK, 0u, 16u), // 保留低 16 位槽位索引，丢弃质心距离
            0xFFFFFFFFu,
            PACK == 0u
        );
        
        let TOP_10 = select(
            0xFFFFFFFFu, // 升序排列时，padding使用极大值
            NEW_PACK,
            lid < 10u
        );

        atomicAdd(
            &SHM_CT_CAND,
            u32(TOP_10 != 0xFFFFFFFFu)
        );

        SHM_SORT[lid] = TOP_10;
    }

    workgroupBarrier();

    // 按angle id升序排列 top10，确保下游枚举C(10, 4)时符合拓扑。（BUG，不知为何，下游仍有可能乱序）
    // SHM_SORT[0..9] = 按槽位索引升序排列的 top10
    // SHM_SORT[10..15] = 0xFFFFFFFFu padding
    for (var k = 2u; k <= 16u; k = k << 1u) {
        for (var j = k >> 1u; j > 0u; j = j >> 1u) {
            if (lid < 16u) {
                let partner = lid ^ j;

                if (partner > lid) {
                    let ascending = (lid & k) == 0u;

                    let a = SHM_SORT[lid];
                    let b = SHM_SORT[partner];

                    let should_swap =
                        (ascending && a > b) ||
                        (!ascending && a < b);

                    if (should_swap) {
                        SHM_SORT[lid] = b;
                        SHM_SORT[partner] = a;
                    }
                }
            }

            workgroupBarrier();
        }
    }

    if (lid < 10u) {
        let ANGLE_CODE = SHM_SORT[lid];

        // 下游读取受SHM_CT_CAND限制，废弃数据不影响
        let ANGLE = select(
            ANGLE_CODE - 1u,
            0u,
            ANGLE_CODE == 0xFFFFFFFFu
        );

        BUF_TOP10_CAND[gid.x] = SHM_ANGLE_2_SLOT[ANGLE];
    }

    if (lid == 0u) {
        BUF_BBOX_META[BBOX_ID].BOX_Y.x = atomicLoad(&SHM_CT_CAND); // 复用字段
    }
}