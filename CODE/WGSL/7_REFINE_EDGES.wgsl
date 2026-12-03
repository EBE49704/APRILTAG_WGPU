struct T_BBOX {
    IMGIDX: vec2u, // y是tag id
    MEM: vec2u,
    // 复用两个vec2u字段存储直线表达式C
    C0: f32,
    C1: f32,
    C2: f32,
    C3: f32,
    PT_A: vec2f,
    PT_B: vec2f,
    PT_C: vec2f,
    PT_D: vec2f,
}

struct T_PARAMS {
    SIZE: vec2u, // 图像尺寸
    INV_SIZE: vec2f,
    SIZE4x4: vec2u, // ceil(W / 4), ceil(H / 4)
    SIZE8x4: vec2u, // ceil(W / 8), ceil(H / 4)
    SIZE2x2: vec2u, // SIZE8x4 << vec2u(2u, 1u)
    CONFIG: vec2u
}

@group(0) @binding(0) var<uniform> params: T_PARAMS;
@group(0) @binding(1) var<storage, read_write> NUM_BBOXS: u32;
@group(0) @binding(2) var<storage, read_write> BUF_BBOX_META: array<T_BBOX>;
@group(0) @binding(3) var TEX_UNDIST: texture_2d_array<f32>;
@group(0) @binding(4) var smp: sampler;

// 坐标不超过32767
struct T_MOMENT {
    MX: f32,
    MY: f32,
    MXX: f32,
    MXY: f32,
    MYY: f32,
    N: f32,
    // 逐 lane 的幅度积分 Σ max(DIFF,0)，累加后除以 TASK 得到"逐边平均阶跃"
    AMP: f32
}

const ZERO_MOMENT = T_MOMENT(); // 构造器留空表示零值初始化

// 边可信度校验：用"一次统计量"衡量这条边是否真有黑→白阶跃。
// AMP = Σ max(DIFF,0) 是逐 lane 的幅度积分，≈ 2×阶跃高度；它不随窗口加宽而膨胀
// （零均值噪声在求和中相消），而二次统计量 SUM_W = Σ DIFF² 会把噪声能量也累加，
// 窗口越宽噪声底越高 —— 这正是旧判据 SUM_W > 0 在大窗口下失效、必须限定 ±2 的原因。
// 实测标定（HI2_LONG / tag25h9，±4 窗口，逐边取四边最小）：
//   虚假 ID 12 条 max 0.099；正常真实 p5 0.389 / min 0.225；
//   被旧判据剔除的真实标签 p5 0.128。
// 0.12 ≈ 2×(15/255)，与二值化器的 LOW_CONTRAST_THR 对齐：
// 对比度连二值化门限都不到的边，亚像素拟合没有意义。
const MIN_EDGE_STEP = 0.12f; // 逐边平均阶跃下限（归一化灰度）

var<workgroup> SHM_PT_A: vec2f;
var<workgroup> SHM_PT_B: vec2f;
var<workgroup> SHM_DIR: vec2f;

var<workgroup> SHM_TASK: u32;
var<workgroup> SHM_VALID: bool;
var<workgroup> SHM_IMGIDX: u32;

// 猜想，由于大尺度的标签采样密集，从二值化轮廓拟合直线的误差应该不大，不需要密集的refine采样点
// 对于小尺度标签，64个采样点几乎等于边长。
const NUM_MAX_SAMP = 64u; // 若修改此处，规约部分要手动修改
var<workgroup> SHM_MOMENT: array<T_MOMENT, NUM_MAX_SAMP>;
@compute @workgroup_size(NUM_MAX_SAMP)
// dispatch_size = NUM_BBOXS * 4
// DISPATCH_A
fn REFINE_EDGES(
    @builtin(global_invocation_id) gid: vec3u,
    @builtin(workgroup_id) wid: vec3u,
    @builtin(local_invocation_index) lid: u32
) {
    let BBOX_ID = wid.x >> 2u; // 每个工作组处理一条边
    let EDGE_TYPE = wid.x & 3u;
    if (lid == 0u) {
        let META = BUF_BBOX_META[BBOX_ID];
        SHM_VALID = bool(extractBits(META.IMGIDX.x, 31u, 1u));
        SHM_IMGIDX = extractBits(META.IMGIDX.x, 0u, 31u);

        // 只有一个线程，分支也没关系。
        if (SHM_VALID) {
            switch EDGE_TYPE {
                case 0u: {
                    SHM_PT_A = META.PT_A;
                    SHM_PT_B = META.PT_B;
                }

                case 1u: {
                    SHM_PT_A = META.PT_B;
                    SHM_PT_B = META.PT_C;
                }

                case 2u: {
                    SHM_PT_A = META.PT_C;
                    SHM_PT_B = META.PT_D;
                }

                case 3u: {
                    SHM_PT_A = META.PT_D;
                    SHM_PT_B = META.PT_A;
                }

                default: {}
            }

            let MAX_SAMP = f32(NUM_MAX_SAMP);
            let VEC = SHM_PT_B - SHM_PT_A;
            let LEN = length(VEC);
            let TASK = min(NUM_MAX_SAMP, u32(LEN));

            SHM_TASK = TASK;
            SHM_DIR = VEC / LEN;
        }
    }

    workgroupBarrier();

    if (!SHM_VALID) {
        return;
    }

    // 梯度采样
    var REG = ZERO_MOMENT;
    if (lid < SHM_TASK) {
        //let T = (f32(lid) + 1f) / (f32(SHM_TASK) + 1f);
        let T = (f32(lid) + 0.5f) / f32(SHM_TASK);
        let BASE = mix(
            SHM_PT_A,
            SHM_PT_B,
            T
        );

        // 屏幕坐标系，边拓扑为顺时针
        let CCW90 = vec2f(SHM_DIR.y, -SHM_DIR.x); // 指向tag外侧，即图像中的白色区域。

        let LAYER = SHM_IMGIDX >> 2u;
        let LANE_IDX = SHM_IMGIDX & 3u;

        var SUM_W = 0f;
        var SUM_OFFSET = 0f;
        var SUM_AMP = 0f;
        // 正负4像素邻域，步长0.25
        // 判据已改为幅度型（MIN_EDGE_STEP），对窗口宽度近似不变，
        // 因此窗口可按初始角点误差的需要放宽（例如 ±4），不会再连带放宽剔除策略。
        for (var i = 0u; i < 33u; i += 1u) {
            let OFFSET = (f32(i) * 0.25f) - 4f; 
            let PT_W = (CCW90 * (OFFSET + 0.25f)) + BASE;
            let PT_B = (CCW90 * (OFFSET - 0.25f)) + BASE;

            // 每通道一张图像
            // PT_* 是像素索引坐标，而texel中心位于 (i + 0.5)，故采样前统一加半个像素
            let DIFF = (
                textureSampleLevel(TEX_UNDIST, smp, (PT_W + vec2f(0.5f)) * params.INV_SIZE, LAYER, 0f) -
                textureSampleLevel(TEX_UNDIST, smp, (PT_B + vec2f(0.5f)) * params.INV_SIZE, LAYER, 0f)
            )[LANE_IDX];

            let DP = max(DIFF, 0f); // 限制梯度方向
            let W = DP * DP;

            SUM_W += W;
            SUM_OFFSET += OFFSET * W;
            SUM_AMP += DP; // 一次统计量：幅度积分
        }

        let VAILD = SUM_W > 0f;
        let BEST_OFFSET = SUM_OFFSET / select(1f, SUM_W, VAILD);

        let XY = (CCW90 * BEST_OFFSET) + BASE;
        let P = (XY - SHM_PT_A) * f32(VAILD); // 使用局部坐标，降低精度损失
        REG = T_MOMENT(
            P.x,
            P.y,
            P.x * P.x,
            P.x * P.y,
            P.y * P.y,
            f32(VAILD),
            SUM_AMP
        );
    }

    SHM_MOMENT[lid] = REG;

    workgroupBarrier();

    // 规约求总和
    for (var ACTIVE = 32u; ACTIVE > 0u; ACTIVE >>= 1u) {
        if (lid < ACTIVE) {
            SHM_MOMENT[lid] = ADD_MOMENT(
                SHM_MOMENT[lid],
                SHM_MOMENT[lid + ACTIVE]
            ); // 结果在 SHM[0]
        }
        workgroupBarrier();
    }

    // 计算协方差
    if (lid == 0u) {
        let M = SHM_MOMENT[0u];

        // ---- 边可信度校验：这条边的平均阶跃必须够强 ----
        // AMP 只累加正梯度，落在布料/背景纹理上的假四边形幅度极低；
        // 真实标签的外圈白边保证每条边都存在真实阶跃。
        // 该判据对窗口宽度近似不变，故采样窗可按初始角点误差放宽而不损失剔除能力。
        // 同时覆盖 N==0（原逻辑要留到 INTERSECT_EDGES 才拦）与 N<=2
        // （任意 2~3 个点必可完美拟合出直线，残差恒为 0，无法用拟合质量判别）。
        if (M.AMP < f32(SHM_TASK) * MIN_EDGE_STEP) {
            BUF_BBOX_META[BBOX_ID].IMGIDX.x &= 0x7FFFFFFFu; // 置为无效
            return;
        }

        // N 倍协方差；整体乘以正因子不改变 (A, B) 的方向，故无需除 N
        let CXX = M.MXX * M.N - M.MX * M.MX;
        let CXY = M.MXY * M.N - M.MX * M.MY;
        let CYY = M.MYY * M.N - M.MY * M.MY;

        let DIFF = CXX - CYY;
        let TWICE_CXY = CXY + CXY;
        let HYPOT = length(vec2f(DIFF, TWICE_CXY));

        var A = 0f;
        var B = 0f;
        var C = 0f;
        if (HYPOT > 0f) { // ==0：各向同性点云（如全部重合），无唯一方向
            // 较小特征值的特征向量 = 直线法向 (A, B)。
            // 两支互为反向，都指向同一特征向量；取 DIFF 与 HYPOT 异号的一支避免相消
            A = select(TWICE_CXY, DIFF - HYPOT, DIFF < 0f);
            B = select(-DIFF - HYPOT, TWICE_CXY, DIFF < 0f);

            // 直线过质心 c = SHM_PT_A + (MX, MY)/N，且 A*c.x + B*c.y + C = 0
            C = (
                -dot(vec2f(A, B), SHM_PT_A) - 
                (dot(vec2f(A, B), vec2f(M.MX, M.MY)) / M.N)
            );
        }

        // 输出
        switch EDGE_TYPE {
            case 0u: {
                BUF_BBOX_META[BBOX_ID].PT_A = vec2f(A, B);
                BUF_BBOX_META[BBOX_ID].C0 = C;
            }

            case 1u: {
                BUF_BBOX_META[BBOX_ID].PT_B = vec2f(A, B);
                BUF_BBOX_META[BBOX_ID].C1 = C;
            }

            case 2u: {
                BUF_BBOX_META[BBOX_ID].PT_C = vec2f(A, B);
                BUF_BBOX_META[BBOX_ID].C2 = C;
            }

            case 3u: {
                BUF_BBOX_META[BBOX_ID].PT_D = vec2f(A, B);
                BUF_BBOX_META[BBOX_ID].C3 = C;
            }

            default: {}
        }

    }
}

// indirect dispatch
// DISPATCH_C
@compute @workgroup_size(64)
fn INTERSECT_EDGES(
    @builtin(global_invocation_id) gid: vec3u
) {
    let BBOX_ID = gid.x;
    if (BBOX_ID >= NUM_BBOXS) {
        return;
    }
    
    let META = BUF_BBOX_META[BBOX_ID];

    // 四边形是否成立已由上游 MAX_QUAD 判定，此处只跳过已被置为无效的 bbox。
    if (!bool(extractBits(META.IMGIDX.x, 31u, 1u))) {
        return;
    }

    // 归一化后法向为单位向量，则齐次交点的 w 分量即为两直线夹角的正弦值
    let E0 = NORMALIZE_LINE(vec3f(META.PT_A, META.C0));
    let E1 = NORMALIZE_LINE(vec3f(META.PT_B, META.C1));
    let E2 = NORMALIZE_LINE(vec3f(META.PT_C, META.C2));
    let E3 = NORMALIZE_LINE(vec3f(META.PT_D, META.C3));

    // 法向为零向量说明该边拟合失败（协方差 HYPOT == 0），此时求交会退化为 0/0
    if (
        all(E0.xy == vec2f(0f)) ||
        all(E1.xy == vec2f(0f)) ||
        all(E2.xy == vec2f(0f)) ||
        all(E3.xy == vec2f(0f))
    ) {
        BUF_BBOX_META[BBOX_ID].IMGIDX.x &= 0x7FFFFFFFu; // 置为无效
        return;
    }

    // MAX_QUAD 已把相邻边夹角限制在约 [25.8°, 154.2°]（|cos| <= 0.9，|sin| >= 0.436），
    // 而角点取自轮廓点、refine 只把直线挪动约 ±2 像素，
    // 故此处不再重复校验近平行、角点是否在图内以及凸性。
    BUF_BBOX_META[BBOX_ID].PT_A = INTERSECT_LINES(E3, E0);
    BUF_BBOX_META[BBOX_ID].PT_B = INTERSECT_LINES(E0, E1);
    BUF_BBOX_META[BBOX_ID].PT_C = INTERSECT_LINES(E1, E2);
    BUF_BBOX_META[BBOX_ID].PT_D = INTERSECT_LINES(E2, E3);
}

// 归一化直线系数，使法向成为单位向量（C 同步缩放）。
// 单位法向下 abs(w) 即两直线夹角的正弦值，且 C 处于像素尺度，
// 叉积各项量级一致，不会因大数相消损失精度。
// 法向为零向量说明该边拟合失败（HYPOT == 0），此时原样返回零直线，由调用方拦截。
fn NORMALIZE_LINE(L: vec3f) -> vec3f {
    let LEN = length(L.xy);
    return L / select(1f, LEN, LEN > 0f);
}

// 两直线 dot(L.xy, p) + L.z = 0 的交点，返回齐次坐标 (x * w, y * w, w)。
fn CROSS_LINE(L0: vec3f, L1: vec3f) -> vec3f {
    return vec3f(
        L0.y * L1.z - L0.z * L1.y,
        L0.z * L1.x - L0.x * L1.z,
        L0.x * L1.y - L0.y * L1.x
    );
}

// 由齐次坐标求角点。w 不接近 0 由上游 MAX_QUAD 的夹角约束保证，无需再判断。
fn INTERSECT_LINES(L0: vec3f, L1: vec3f) -> vec2f {
    let H = CROSS_LINE(L0, L1);
    return H.xy / H.z;
}

fn ADD_MOMENT(a: T_MOMENT, b: T_MOMENT) -> T_MOMENT {
    return T_MOMENT(
        a.MX + b.MX,
        a.MY + b.MY,
        a.MXX + b.MXX,
        a.MXY + b.MXY,
        a.MYY + b.MYY,
        a.N + b.N,
        a.AMP + b.AMP
    );
}