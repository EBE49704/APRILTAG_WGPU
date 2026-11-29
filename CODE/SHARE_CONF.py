import av
import math
import struct
import wgpu

class CLS_CONFS:
    def __init__(self, device, W, H, NUM_STAG_LAYERS, NUM_MAX_TAGS, DIR_WGSL, IS_FLIPLR):
        self.ALIGNMENT = device.limits["min-storage-buffer-offset-alignment"]
        
        self.T_SCALAR = 4
        self.T_VEC2 = 8
        self.T_VEC3 = 12
        self.T_VEC4 = 16
        
        self.T_STATE = 3 * self.T_VEC2
        self.T_BBOX = 8 * self.T_VEC2
        self.T_BBOX_CAND = 6 * self.T_SCALAR
        self.T_MOMENT = 1 * self.T_VEC2
        self.T_TAG = 5 * self.T_VEC2
        
        self.BASE_CT_EDGE = 0
        self.BASE_CT_BBOX = self.ALIGNMENT
        self.BASE_CT_SLOTS = self.ALIGNMENT * 2
        self.BASE_CT_LEVEL = self.ALIGNMENT * 3
        self.BASE_MAX_LEVEL = self.ALIGNMENT * 4
        self.BASE_CT_BBOX_CAND = self.ALIGNMENT * 5
        self.BASE_BATCHBASE = 0
        self.BASE_CT_DETECTED_TAG = self.ALIGNMENT
        
        # 计算尺寸
        self.IS_FLIPLR = IS_FLIPLR
        self.DIR_WGSL = DIR_WGSL
        self.W, self.H = W, H
        
        self.NUM_STAG_LAYERS = NUM_STAG_LAYERS
        self.NUM_RGBA_LAYERS = self.NUM_STAG_LAYERS // 4
        self.TILE8x4_W = math.ceil(self.W / 8)
        self.TILE8x4_H = math.ceil(self.H / 4)
        self.TILE4x4_W = self.TILE8x4_W * 2
        self.TILE4x4_H = self.TILE8x4_H
        self.TILE2x2_W = self.TILE8x4_W * 4
        self.TILE2x2_H = self.TILE8x4_H * 2
        self.NUM_TILE2x2 = self.TILE2x2_W * self.TILE2x2_H
        
        # 计算工作组大小
        self.WG_WH = (math.ceil(self.W / 8), math.ceil(self.H / 8), self.NUM_RGBA_LAYERS)
        self.WG_MINMAX = (math.ceil(self.TILE4x4_W / 8), math.ceil(self.TILE4x4_H / 8), self.NUM_RGBA_LAYERS)
        self.WG_PACK = (math.ceil(self.TILE8x4_W / 8), math.ceil(self.TILE8x4_H / 8), self.NUM_RGBA_LAYERS)
        self.WG_TILE2x2_STAG = (math.ceil(self.TILE2x2_W / 8), math.ceil(self.TILE2x2_H / 8), self.NUM_STAG_LAYERS)
        self.WG_TILE2x2_RGBA = (math.ceil(self.TILE2x2_W / 8), math.ceil(self.TILE2x2_H / 8), self.NUM_RGBA_LAYERS)
        
        # 估算极限情况
        self.NUM_MAX_1DTASK = 256 * 65535 # @workgroup_size(256)
        
        self.NUM_MAX_8CONN = math.ceil(self.H / 2) * math.ceil(self.W / 2)
        self.NUM_MAX_8CONN *= self.NUM_STAG_LAYERS
        
        # 注意此处对应wgsl ALLOC_BBOX函数的过滤逻辑，最小32x32像素
        self.NUM_MAX_BBOX = (self.W // 2) * (self.H // 2) // 16
        self.NUM_MAX_BBOX *= self.NUM_STAG_LAYERS
        self.NUM_BBOX_SLOT = self.NUM_MAX_BBOX * 128 # 128是32x32块的周长
        
        # 打印信息
        print("估计参数一览")
        print("NUM_MAX_BBOX", self.NUM_MAX_BBOX)
        print("NUM_BBOX_SLOT:", self.NUM_BBOX_SLOT)
        if self.NUM_BBOX_SLOT > self.NUM_MAX_1DTASK:
            print("一维任务受@workgroup_size(256)限制，将NUM_BBOX_SLOT钳制为:", self.NUM_MAX_1DTASK)
            print("运行时edge过多可能会导致图像缺失（极端情况下），如果发生，尝试调整LOW_CONTRAST阈值或NUM_STAG_LAYERS")
            
            self.NUM_BBOX_SLOT = self.NUM_MAX_1DTASK
        
        self.NUM_SCAN_LV = int(math.ceil(math.log(self.NUM_BBOX_SLOT, 2) / 8))

        # 计算缓冲区大小
        self.SIZE_BUF_LABEL = self.NUM_TILE2x2 * self.NUM_STAG_LAYERS * self.T_SCALAR
        self.NUM_MAX_TAGS = NUM_MAX_TAGS + (NUM_MAX_TAGS % 2)
        self.SIZE_TAGS = self.NUM_MAX_TAGS * self.T_TAG
        
        # 创建辅助buffer
        # self.BUF_DEBUG = device.create_buffer(size=self.W * self.H * self.T_VEC4, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST)
        # self.BUF_DEBUG = device.create_buffer(size=self.TILE8x4_H * self.TILE8x4_W * self.T_SCALAR, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST)
        
        self.BUF_PARAMS = device.create_buffer_with_data(
            data=struct.pack(
                "<2I2f8I", 
                self.W, self.H, 
                1 / self.W, 1 / self.H,
                self.TILE4x4_W, self.TILE4x4_H,
                self.TILE8x4_W, self.TILE8x4_H,
                self.TILE2x2_W, self.TILE2x2_H,
                (int(IS_FLIPLR) << 31) | (self.NUM_MAX_TAGS >> 1), self.NUM_TILE2x2
            ), 
            usage=wgpu.BufferUsage.UNIFORM
        )
        
        self.BUF_CT = device.create_buffer(
            size=6 * self.ALIGNMENT,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
        )
        
        self.BUF_CT_SAVE = device.create_buffer(
            size=2 * self.ALIGNMENT,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
        )
        
        self.BUF_DISPATCH_A = device.create_buffer_with_data(
            data=struct.pack("<3I", 0, 1, 1),
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.INDIRECT
        )
        
        self.BUF_DISPATCH_B = device.create_buffer_with_data(
            data=struct.pack("<3I", 0, 1, 1),
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.INDIRECT
        )
        
        self.BUF_DISPATCH_C = device.create_buffer_with_data(
            data=struct.pack("<3I", 0, 1, 1),
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.INDIRECT
        )
        
        # BUF_BBOX_CAND 复用池：住户在时间上互斥，池尺寸取候选/槽位两边的较大值。
        # 表里直接给出对齐后的 (BASE, LEN)，BKE_CCL / PREFIX_XY 查表即可，不再各写一份公式。
        ALIGN = max(256, self.ALIGNMENT)
        SUB_BBOX_POOL = [
            ("BUF_SLOT_2_BBOX", self.NUM_BBOX_SLOT * self.T_SCALAR),
            ("BUF_SCAN_TASKS",  self.NUM_SCAN_LV * self.T_VEC2),
        ] + [
            (f"BUF_SCAN_KPLUS_{m}", math.ceil(self.NUM_BBOX_SLOT / 256 ** m) * self.T_MOMENT)
            for m in range(1, self.NUM_SCAN_LV + 1)
        ]
        
        self.VIEW_BBOX_POOL = {}
        POOL_END = 0
        for NAME, NBYTES in SUB_BBOX_POOL:
            LEN = ALIGN * math.ceil(NBYTES / ALIGN)
            self.VIEW_BBOX_POOL[NAME] = (POOL_END, LEN)
            POOL_END += LEN
        
        self.SIZE_BBOX_CAND = max(self.NUM_MAX_8CONN * self.T_BBOX_CAND, POOL_END)
        
        
CONF = None

def INIT(*args, **kwargs):
    global CONF
    
    CONF = CLS_CONFS(*args, **kwargs)


# NUM_MAX_BBOX极限公式依据（AI提供）

# 一般构造：斜向阶梯带 → ≈ W·H/99
# 核心思路：一个 bbox 只要在一个方向上做到 32+1 的隔离，另一个方向只需 1 px 间隙（4 连通：2 px 宽带 + 1 px 空 = 节距 3；8 连通：1 px 线 + 2 条空对角线 = 节距 3）。于是极限是 W/3 × H/33，而不是 W/33 × H/33。

# 4 连通构造：取对角线 d = c−r，把 d ≡ s, s+1 (mod 3) 的两条相邻对角线组成一条“带”（每行 2 px），带间恰好隔 1 条空对角线；沿行每 33 行取 32 行一段（段间空 1 行）。每段 64 px，bbox 32×33，段间只可能对角接触。

# 代码块


# K4 = max_{s∈{0,1,2}} Σ_{d0≡s (mod 3)} ⌊(L'(d0)+1)/33⌋
# L'(d0) = min(H, W-1-d0) - max(0, -d0)          // 该带的有效行数
# 复核结果（构造 + 邻接检查，全部合法）：

# W×H	公式 F	4 连通可达	8 连通可达	W·H/99
# 256²	49	588	588	662
# 512²	225	2490	2505	2648
# 1000²	900	9810	9810	10101
# 2000²	3600	39780	39840	40404
# 1024×768	713	7682	7705	7944
# 2000×300	540	5922	5922	6061
# 比值稳定在 ≈ 33/3 = 11 倍。

# 可证明的上界（可作为安全兜底）：

# 4 连通：每域跨 ≥32 行，同一行内不同域至少隔 1 px ⇒ 每行 ≤ ⌈W/2⌉ 个；且每域 ≥32+32−1 = 63 px：
# 代码块


# K4 ≤ min( ⌊H·⌈W/2⌉/32⌋ , ⌊W·H/63⌋ )  ≈ W·H/64
# 8 连通：2×2 像素块在 8 邻接下是团（块内任意两点都邻接）⇒ 每个 2×2 块最多属于一个连通域；每域 bbox ≥32×32 ⇒ 至少占 16 个 2×2 块：
# 代码块


# K8 ≤ ⌊W/2⌋·⌊H/2⌋ / 16  ≈ W·H/64
# 所以真实极限落在 W·H/99 ~ W·H/64 之间（构造 1/99，上界 1/64），绝不是 1/1089。

# 三、8 连通规则下的极限公式
# 关键差异：8 连通禁止角接触，4 连通的“风车”（偏移 1）失效；且 8 连通下 bbox 32×32 的最省形状是 32 px 对角线段（4 连通要 63 px）。

# 间距推导：两条平行对角线 d 与 d+Δ。

# Δ=1、Δ=2：存在点对 (r, r+d) 与 (r−1, r+d+Δ)，Chebyshev 距离 = 1 → 8-邻接；
# Δ=3：由奇偶性，最近距离恒为 2 → 安全。
# 所以对角线节距为 3；沿对角线再按 32 px 一段、段间空 1 px（节距 33 行）。

# 代码块


# K8(W,H) = max_{s∈{0,1,2}}  Σ_{d ≡ s (mod 3)}  ⌊(L_d + 1) / 33⌋

# L_d = min(H, W-d)      (d ≥ 0)
#       min(H+d, W)      (d < 0)        // 对角线 d 在图像内的像素数
# 复核：1000² → 9810；2000² → 39840；1024×768 → 7705；2000×300 → 5922（全部 bbox=32×32、8 邻接 0）。✅

# 渐近闭式：

# 代码块


# K8 ≈ Σ_d L_d / 33 = (W·H/3) / 33 = W·H / 99
# 若需要“不依赖图像内容”的硬上界，用 ⌊W/2⌋·⌊H/2⌋/16。

# 小尺寸交叉验证（m=n=2 的缩小版，精确穷举）：4×4 时公式=1，4 连通精确最大=3，8 连通精确最大=2。8 连通下 2>1 也成立，说明即使形状限定为 L 型、规则改成 8 连通，公式仍不是上界。
