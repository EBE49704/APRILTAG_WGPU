import av
import math
import struct
import wgpu

class CLS_CONFS:
    def __init__(self, device, W, H, NUM_STAG_LAYERS, DIR_WGSL, IS_FLIPLR, NUM_ITER):        
        self.T_SCALAR = 4
        self.T_VEC2 = 8
        self.T_VEC3 = 12
        self.T_VEC4 = 16
        
        self.T_STATE = 3 * self.T_VEC2
        self.T_BBOX = 8 * self.T_VEC2
        self.T_MOMENT = 1 * self.T_VEC2
        
        self.BASE_CT_EDGE = 0
        self.BASE_CT_BBOX = 32
        self.BASE_CT_SLOTS = 64
        self.BASE_CT_LEVEL = 96
        self.BASE_MAX_LEVEL = 128
        
        # 计算尺寸
        self.IS_FLIPLR = IS_FLIPLR
        self.DIR_WGSL = DIR_WGSL
        self.W, self.H = W, H
        
        self.NUM_STAG_LAYERS = NUM_STAG_LAYERS
        self.NUM_RGBA_LAYERS = math.ceil(self.NUM_STAG_LAYERS / 4)
        self.MINMAX_W = math.ceil(self.W / 4)
        self.MINMAX_H = math.ceil(self.H / 4)
        self.PACK_W = math.ceil(self.W / 8)
        self.PACK_H = math.ceil(self.H / 4)
        self.HSEAM_W = self.PACK_W
        self.HSEAM_H = math.ceil(self.PACK_H / 16) * 2
        self.VSEAM_W = math.ceil(self.PACK_W / 8) * 2
        self.VSEAM_H = self.PACK_H
        
        
        
        # 计算工作组大小
        self.WG_WH = (math.ceil(self.W / 8), math.ceil(self.H / 8), self.NUM_RGBA_LAYERS)
        self.WG_MINMAX = (math.ceil(self.MINMAX_W / 8), math.ceil(self.MINMAX_H / 8), self.NUM_RGBA_LAYERS)
        self.WG_PACK = (math.ceil(self.PACK_W / 8), math.ceil(self.PACK_H / 8), self.NUM_RGBA_LAYERS)
        self.WG_ALLOC_EDGE_BUF = (math.ceil(self.PACK_W / 8), math.ceil(self.PACK_H / 16), self.NUM_STAG_LAYERS)
        self.WG_LINK_H = (math.ceil(self.PACK_W / 64), math.floor(self.PACK_H / 16), self.NUM_STAG_LAYERS)
        self.WG_LINK_V = (math.floor(self.PACK_W / 8), math.ceil(self.PACK_H / 64), self.NUM_STAG_LAYERS)
        
        # 估算极限情况
        self.NUM_MAX_1DTASK = 256 * 65535 # @workgroup_size(256)
        self.NUM_MAX_EDGES = math.ceil((self.W * self.H) / 2) * 4 # 假设棋盘格排列，有一半的像素拥有4条边
        self.NUM_MAX_EDGES *= self.NUM_STAG_LAYERS
        
        if NUM_ITER is None:
            self.NUM_ITER = int(math.ceil(
                math.log((self.H + self.W) * 2, 4) # 任意凸型的曼哈顿周长等于它的包围盒周长，可将图像尺寸视作包围盒极限。
            ))
            
        else:
            self.NUM_ITER = NUM_ITER
        
        self.IS_ITER_EVEN = self.NUM_ITER % 2 == 0
        
        self.NUM_MAX_BBOX = int((self.W + 1) / 33) * int((self.H + 1) / 33) * self.NUM_STAG_LAYERS # 注意此处对应wgsl ALLOC_BBOX函数的过滤逻辑，假设L型32x32单像素线条密集排列而不连通（4连通）
        self.NUM_BBOX_SLOT = self.NUM_MAX_BBOX * 128 # 128是32x32块的周长
        
        self.NUM_SCAN_LV = int(math.ceil(math.log(self.NUM_BBOX_SLOT, 2) / 8))
        
        
        # 打印信息
        print("估计参数一览")
        print("NUM_MAX_EDGES:", self.NUM_MAX_EDGES)
        if self.NUM_MAX_EDGES > self.NUM_MAX_1DTASK:
            print("一维任务受@workgroup_size(256)限制，将NUM_MAX_EDGES钳制为:", self.NUM_MAX_1DTASK)
            print("运行时edge过多可能会导致图像缺失（极端情况下），调整LOW_CONTRAST阈值或NUM_STAG_LAYERS")
            
            self.NUM_MAX_EDGES = self.NUM_MAX_1DTASK
        
        print("NUM_ITER", self.NUM_ITER)
        print("NUM_MAX_BBOX", self.NUM_MAX_BBOX)
        print("NUM_BBOX_SLOT", self.NUM_BBOX_SLOT)
        
        
        
        # 创建辅助buffer
        self.BUF_DEBUG = device.create_buffer(size=self.W * self.H * self.T_VEC4, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST)
        
        self.BUF_PARAMS = device.create_buffer_with_data(
            data=struct.pack(
                "<2I2f10I", 
                self.W, self.H, 
                1 / self.W, 1 / self.H,
                self.MINMAX_W, self.MINMAX_H,
                self.PACK_W, self.PACK_H,
                self.HSEAM_W, self.HSEAM_H,
                self.VSEAM_W, self.VSEAM_H,
                int(IS_FLIPLR), 0
            ), 
            usage=wgpu.BufferUsage.UNIFORM
        )
        
        self.BUF_CT = device.create_buffer(
            size=192,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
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
        self.SIZE_BUF_EDGES = self.NUM_MAX_EDGES * self.T_SCALAR
        self.SIZE_ITER_STATE = self.NUM_MAX_EDGES * self.T_STATE
        
        # 复用内存
        self.BASE_ITER_STATE = 0
        self.REMAIN_ITER_STATE = self.SIZE_ITER_STATE
        
        
    

CONF = None

def INIT(*args, **kwargs):
    global CONF
    
    CONF = CLS_CONFS(*args, **kwargs)
