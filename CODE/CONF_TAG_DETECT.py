import wgpu

import HELPER
import SHARE_CONF
CONF = None

def INIT_BUF_AND_BIND(
    device,
    TAG_TYPE,
    BUF_BBOX_META,
    TEX_UNDIST,
    SMP
):
    # 初始化BINDS
    LUT_DIR = {
        "tag25h9": "/LUT_25H9_ROT4.bin",
        "tag36h11": "/LUT_36H11_NONROT.bin"
    }
    with open(CONF.DIR_WGSL + LUT_DIR[TAG_TYPE], "rb") as f:
        LUT = f.read()
        
    UNIFORM = device.create_buffer_with_data(
        data=LUT,
        usage=wgpu.BufferUsage.UNIFORM
    )
    
    BINDS = {
        0: {"buffer": UNIFORM, "offset": 0, "size": UNIFORM.size},
        1: {"buffer": CONF.BUF_PARAMS, "offset": 0, "size": CONF.BUF_PARAMS.size},
        2: {"buffer": BUF_BBOX_META, "offset": 0, "size": BUF_BBOX_META.size},
        3: TEX_UNDIST.create_view(dimension="2d-array"),
        4: SMP,
        #7: {"buffer": CONF.BUF_DEBUG, "offset": 0, "size": CONF.BUF_DEBUG.size},
    }
    
    return BINDS


def INIT_PIPE_AND_BG(device, TAG_TYPE, BINDS):
    SHADER_DIR = {
        "tag25h9": "/6_DETECT_25H9.wgsl",
        "tag36h11": "/6_DETECT_36H11.wgsl"
    }
    with open(CONF.DIR_WGSL + SHADER_DIR[TAG_TYPE], "r", encoding="utf-8") as f:
        CODE = f.read()
    
    MOD = device.create_shader_module(code=CODE)
    
    PIPE_CONF = {
        "TAG_DETECT": [0, 1, 2, 3, 4]
    }
    
    PIPES, BGS = HELPER.AUTO_PIPES(device, MOD, BINDS, PIPE_CONF)
    
    return PIPES, BGS


def INIT(
    device,
    TAG_TYPE,
    BUF_BBOX_META,
    TEX_UNDIST,
    SMP
):
    global CONF
    CONF = SHARE_CONF.CONF
    
    BINDS = INIT_BUF_AND_BIND(
        device,
        TAG_TYPE,
        BUF_BBOX_META,
        TEX_UNDIST,
        SMP
    )
    
    PIPES, BGS = INIT_PIPE_AND_BG(device, TAG_TYPE, BINDS)
    
    return PIPES["TAG_DETECT"], BGS["TAG_DETECT"]