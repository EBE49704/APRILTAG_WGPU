// 全局包含性前缀和，输入数组按所属bbox分段，分段偏移的逻辑由消费者端处理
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

@group(0) @binding(0) var<storage, read_write> CT_LEVEL: u32;
@group(0) @binding(1) var<storage, read_write> MAX_LEVEL: u32;
@group(0) @binding(2) var<storage, read_write> DISPATCH_SCAN: vec3u;
@group(0) @binding(3) var<storage, read_write> SCAN_TASKS: array<vec2u>; // 元素数为估算层级数

@group(0) @binding(4) var<storage, read_write> BUF_BBOX_SLOTS: array<u32>;
@group(0) @binding(5) var<storage, read_write> BUF_SLOT_2_BBOX: array<u32>;
@group(0) @binding(6) var<storage, read_write> BUF_BBOX_METADATA: array<T_BBOX>;

@group(0) @binding(7) var<storage, read_write> BUF_PREFIX: array<vec2u>; // NUM_SLOTS

@group(0) @binding(9) var<storage, read_write> BUF_SCAN_K: array<vec2u>;
@group(0) @binding(10) var<storage, read_write> BUF_SCAN_KPLUS: array<vec2u>;

var<workgroup> SHM_MOMENT: array<vec2u, 256>;

// 主机侧在wgpu启动前，估算理论最大SLOT数来决定应该申请多少级BUF_SCAN_K
// 命令录制时始终调用预估层数的indirect dispath。
// 实际是否执行scan取决于TASKMGR的返回值。
@compute @workgroup_size(1)
fn SCAN_TASKMGR(
    @builtin(global_invocation_id) gid: vec3u
) {
    // 在SCAN kernel之前执行，第0层不需执行，但要在上游写入indirect buf和SCAN_TASKS[0]
    // NUM_BLKS = NUM_SLOTS，NUM_WGS = ceil(NUM_SLOTS / 256)

    let LEVEL = CT_LEVEL; // TASKMGR首次执行时应为0
    let PREV = SCAN_TASKS[LEVEL];

    // 若上一层不满256，则它是最高层，跳过后续无效层
    // 若上一层大于256，说明单靠一层无法归约完，需要进入下一层
    let HAS_NEXT = PREV.x > 256u;
    let MASK = select(0u, 0xFFFFFFFFu, HAS_NEXT);
    MAX_LEVEL = select(MAX_LEVEL, MAX_LEVEL + 1u, HAS_NEXT); // 记录“运行时最高层”

    let NUM_BLKS = PREV.y & MASK;
    let NUM_WGS = ((NUM_BLKS + 255u) / 256u) & MASK;
    SCAN_TASKS[LEVEL + 1u] = vec2u(NUM_BLKS, NUM_WGS); // NUM_BLKS不再作为全局变量，在SCAN函数内基于CT_LEVEL的值索引

    DISPATCH_SCAN.x = NUM_WGS;
    CT_LEVEL += 1u; // 始终增加计数器，使其对齐“预估最高层”，OFFSET_TASKMGR依赖其实现空转
}

@compute @workgroup_size(1)
fn OFFSET_TASKMGR(
    @builtin(global_invocation_id) gid: vec3u
) {
    // 在OFFSET kernel之前执行，每层都执行
    let LEVEL = CT_LEVEL;
    let MASK = select(0u, 0xFFFFFFFFu, LEVEL < MAX_LEVEL); // “运行时最高层”不需执行OFFSET kernel，如果MAX_LEVEL是第0层，那么直接跳过整个OFFSET阶段。
    DISPATCH_SCAN.x = SCAN_TASKS[LEVEL].y & MASK; // 空转，直到跳过无效层

    // 生命周期结束后记得清零两个变量
    CT_LEVEL -= 1u;

    // 在跳过无效层后，MAX_LEVEL失去意义，将其复用作为TASK元数据索引
    MAX_LEVEL -= 1u & MASK; // MASK表达式使得当前层级始终比MAX_LEVEL小1，因此减1恰好对齐当前层级。
}


@compute @workgroup_size(256)
fn OFFSET_LEVEL_K(
    @builtin(global_invocation_id) gid: vec3u,
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3u
) {
    let NUM_BLKS = SCAN_TASKS[MAX_LEVEL].x;
    let BLK_IDX = gid.x;

    if (BLK_IDX < NUM_BLKS) {
        BUF_SCAN_K[BLK_IDX] = (
            BUF_SCAN_K[BLK_IDX] +
            BUF_SCAN_KPLUS[wid.x] // OFFSET
        );
    }
}


@compute @workgroup_size(256) // 每个工作组256线程，将原始数据分为若干块
fn SCAN_LEVEL_0(
    @builtin(global_invocation_id) gid: vec3u,
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3u
) {
    let NUM_SLOTS = SCAN_TASKS[0].x; // NUM_SLOTS
    let SLOT_IDX = gid.x;

    var REG = vec2u(0u);
    if (SLOT_IDX < NUM_SLOTS) {
        // 只有槽位末尾填不满256的块会分支跳过
        let DEPTH = BUF_BBOX_SLOTS[SLOT_IDX];
        let BBOX_IDX = BUF_SLOT_2_BBOX[SLOT_IDX];
        let META = BUF_BBOX_METADATA[BBOX_IDX];

        let SEG_BASE = META.MEM.x;

        let XY = CALC_SLOTXY(
            SLOT_IDX - SEG_BASE,
            DEPTH,
            META.BOX_X,
            META.BOX_Y
        );

        REG = (XY - vec2u(META.BOX_X.x, META.BOX_Y.x));
    }

    SHM_MOMENT[lid] = REG;
    
    workgroupBarrier(); // 等待单个块填充完毕

    // Blelloch up-sweep。
    for (var LEVEL = 0u; LEVEL < 8u; LEVEL += 1u) {
        let ACTIVE = 128u >> LEVEL;

        if (lid < ACTIVE) {
            let HALF = 1u << LEVEL;
            let IDX = (lid + 1u) * (HALF << 1u) - 1u;
            SHM_MOMENT[IDX] = (
                SHM_MOMENT[IDX] +
                SHM_MOMENT[IDX - HALF]
            );
        }

        workgroupBarrier();
    }

    // 启动一个线程
    // 上扫完毕后，数组最后一个值是块总和
    if (lid == 0u) {
        // 将k + 1层的结果数组初始化为局部块总和
        // 对于不同kernel需要切换bindgroup指向不同buffer
        // 例如，当前kernel的SCAN_KPLUS代表k + 1层的SCAN_K，k + 1层的SCAN_KPLUS代表k + 2层的SCAN_K

        // 如果块数量超过工作组尺寸，那么当前层不是最高层
        // 最高层不需要写入BUF_SCAN_KPLUS，但是需要绑定一个dummy buffer
        if (NUM_SLOTS > 256u) {
            BUF_SCAN_KPLUS[wid.x] = SHM_MOMENT[255u]; 
        }

        // 末尾置零，下扫的初始化步骤。
        SHM_MOMENT[255u] = vec2u(0u);
    }

    workgroupBarrier();

    // Blelloch down-sweep，生成 exclusive prefix。
    for (var i = 8u; i > 0u; i -= 1u) {
        let LEVEL = i - 1u;
        let ACTIVE = 128u >> LEVEL;

        if (lid < ACTIVE) {
            let HALF = 1u << LEVEL;
            let IDX = (lid + 1u) * (HALF << 1u) - 1u;

            let LEFT = SHM_MOMENT[IDX - HALF];
            let PARENT = SHM_MOMENT[IDX];

            SHM_MOMENT[IDX - HALF] = PARENT;
            SHM_MOMENT[IDX] = (PARENT + LEFT);
        }

        workgroupBarrier();
    }

    // Exclusive prefix + 当前元素 = inclusive prefix。
    // 写入BUF_PREFIX，第0级特有操作
    if (SLOT_IDX < NUM_SLOTS) {
        let EXCL = SHM_MOMENT[lid];
        let INCL = (EXCL + REG);

        BUF_PREFIX[SLOT_IDX] = INCL;
    }

}


@compute @workgroup_size(256)
fn OFFSET_LEVEL_0(
    @builtin(global_invocation_id) gid: vec3u,
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3u
) {
    let NUM_SLOTS = SCAN_TASKS[0].x;
    let SLOT_IDX = gid.x;

    if (SLOT_IDX < NUM_SLOTS) {
        BUF_PREFIX[SLOT_IDX] = (
            BUF_PREFIX[SLOT_IDX] +
            BUF_SCAN_KPLUS[wid.x]
        );
    }
}


@compute @workgroup_size(256)
fn SCAN_LEVEL_K(
    @builtin(global_invocation_id) gid: vec3u,
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3u
) {
    let NUM_BLKS = SCAN_TASKS[CT_LEVEL].x;

    let BLK_IDX = gid.x;

    var REG = vec2u(0u);
    if (BLK_IDX < NUM_BLKS) {
        REG = BUF_SCAN_K[BLK_IDX]; // 已在前一个kernel的up-sweep结束时初始化
    }
    
    SHM_MOMENT[lid] = REG;

    workgroupBarrier();

    // Blelloch up-sweep。
    for (var LEVEL = 0u; LEVEL < 8u; LEVEL += 1u) {
        let ACTIVE = 128u >> LEVEL;

        if (lid < ACTIVE) {
            let HALF = 1u << LEVEL;
            let IDX = (lid + 1u) * (HALF << 1u) - 1u;
            SHM_MOMENT[IDX] = (
                SHM_MOMENT[IDX] +
                SHM_MOMENT[IDX - HALF]
            );
        }

        workgroupBarrier();
    }

    if (lid == 0u) {
        if (NUM_BLKS > 256u) {
            BUF_SCAN_KPLUS[wid.x] = SHM_MOMENT[255u];
        }

        SHM_MOMENT[255u] = vec2u(0u);
    }

    workgroupBarrier();

    // Blelloch down-sweep，生成 exclusive prefix。
    for (var i = 8u; i > 0u; i -= 1u) {
        let LEVEL = i - 1u;
        let ACTIVE = 128u >> LEVEL;

        if (lid < ACTIVE) {
            let HALF = 1u << LEVEL;
            let IDX = (lid + 1u) * (HALF << 1u) - 1u;

            let LEFT = SHM_MOMENT[IDX - HALF];
            let PARENT = SHM_MOMENT[IDX];

            SHM_MOMENT[IDX - HALF] = PARENT;
            SHM_MOMENT[IDX] = (PARENT + LEFT);
        }

        workgroupBarrier();
    }

    if (BLK_IDX < NUM_BLKS) {
        BUF_SCAN_K[BLK_IDX] = SHM_MOMENT[lid];
    }
}

fn CALC_SLOTXY(SLOT_ID: u32, DEPTH: u32, BOX_X: vec2u, BOX_Y: vec2u) -> vec2u {
    // bbox 使用 edge 坐标系
    let W = (BOX_X.y - BOX_X.x) >> 1u;
    let H = (BOX_Y.y - BOX_Y.x) >> 1u;

    // 四个 CASE 是逐段减去前面方向长度后的局部槽号，其合法区间是四个前缀段
    // 越界时 u32 回绕成极大值，被 select 条件剔除
    let CASE_T = SLOT_ID;
    let CASE_R = SLOT_ID - W;
    let CASE_B = SLOT_ID - (W + H);
    let CASE_L = SLOT_ID - ((W << 1u) + H);

    return select(
        select(
            select(
                select(
                    vec2u(0u),
                    vec2u(~DEPTH, BOX_Y.y - (CASE_L << 1u) - 1u),   // l: 写入时取反
                    CASE_L < H
                ),
                vec2u(BOX_X.y - (CASE_B << 1u) - 1u, DEPTH),        // b: 写入时不取反
                CASE_B < W
            ),
            vec2u(DEPTH, BOX_Y.x + (CASE_R << 1u) + 1u),            // r: 写入时不取反
            CASE_R < H
        ),
        vec2u(BOX_X.x + (CASE_T << 1u) + 1u, ~DEPTH),               // t: 写入时取反
        CASE_T < W
    );
}