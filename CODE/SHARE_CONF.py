import av
import math
import struct
import wgpu

class CLS_CONFS:
    def __init__(self, device, W, H, NUM_STAG_LAYERS, DIR_WGSL, IS_FLIPLR):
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
        self.BASE_CT_DETECT_TASK = 0
        self.BASE_CT_DETECTED_TAG = self.ALIGNMENT
        
        # 计算尺寸
        self.IS_FLIPLR = IS_FLIPLR
        self.DIR_WGSL = DIR_WGSL
        self.W, self.H = W, H
        
        self.NUM_STAG_LAYERS = NUM_STAG_LAYERS
        self.NUM_RGBA_LAYERS = math.ceil(self.NUM_STAG_LAYERS / 4)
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
        
        self.NUM_SCAN_LV = int(math.ceil(math.log(self.NUM_BBOX_SLOT, 2) / 8))
        
        # 打印信息
        print("估计参数一览")
        print("NUM_MAX_BBOX", self.NUM_MAX_BBOX)
        print("NUM_BBOX_SLOT:", self.NUM_BBOX_SLOT)
        if self.NUM_BBOX_SLOT > self.NUM_MAX_1DTASK:
            print("一维任务受@workgroup_size(256)限制，将NUM_BBOX_SLOT钳制为:", self.NUM_MAX_1DTASK)
            print("运行时edge过多可能会导致图像缺失（极端情况下），如果发生，尝试调整LOW_CONTRAST阈值或NUM_STAG_LAYERS")
            
            self.NUM_BBOX_SLOT = self.NUM_MAX_1DTASK
        
        
        
        
        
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
                (int(IS_FLIPLR) << 31) | self.NUM_STAG_LAYERS, self.NUM_TILE2x2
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
        
        # 计算缓冲区大小
        self.SIZE_BBOX_CAND = self.NUM_MAX_8CONN * self.T_BBOX_CAND
        self.SIZE_BUF_LABEL = self.NUM_TILE2x2 * self.NUM_STAG_LAYERS * self.T_SCALAR
        
        # 复用内存
        self.BASE_BBOX_CAND = 0
        self.REMAIN_BBOX_CAND = self.SIZE_BBOX_CAND
        
        
    

CONF = None

def INIT(*args, **kwargs):
    global CONF
    
    CONF = CLS_CONFS(*args, **kwargs)
