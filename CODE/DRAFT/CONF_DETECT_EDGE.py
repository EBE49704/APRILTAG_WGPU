import wgpu

import HELPER
import SHARE_CONF
CONF = None


def INIT_BUF_AND_BIND(device, TEX_PACKS):
    # 初始化BUFFER
    TEX_LUT_H = device.create_texture(
        size=(CONF.HSEAM_W, CONF.HSEAM_H, CONF.NUM_STAG_LAYERS),
        format=wgpu.TextureFormat.rg32uint,
        usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.STORAGE_BINDING
    )
    
    TEX_LUT_V = device.create_texture(
        size=(CONF.VSEAM_W, CONF.VSEAM_H, CONF.NUM_STAG_LAYERS),
        format=wgpu.TextureFormat.rgba32uint,
        usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.STORAGE_BINDING
    )
    
    BUF_EDGES = device.create_buffer(size=CONF.SIZE_BUF_EDGES, usage=wgpu.BufferUsage.STORAGE)
    
    BUF_EDGEXY = device.create_buffer(size=CONF.SIZE_BUF_EDGES, usage=wgpu.BufferUsage.STORAGE)
    
    BUF_EDGE_IMGIDX = device.create_buffer(size=CONF.SIZE_BUF_EDGES, usage=wgpu.BufferUsage.STORAGE)
    
    # 初始化BIND
    BINDS = {
        0: {"buffer": CONF.BUF_PARAMS, "offset": 0, "size": CONF.BUF_PARAMS.size},
        1: TEX_PACKS.create_view(dimension="2d-array"),
        2: {"buffer": CONF.BUF_CT, "offset": CONF.BASE_CT_EDGE, "size": 4},
        3: {"buffer": BUF_EDGES, "offset": 0, "size": BUF_EDGES.size},
        4: {"buffer": BUF_EDGEXY, "offset": 0, "size": BUF_EDGEXY.size},
        5: {"buffer": BUF_EDGE_IMGIDX, "offset": 0, "size": BUF_EDGE_IMGIDX.size},
        6: TEX_LUT_H.create_view(dimension="2d-array"),
        7: TEX_LUT_V.create_view(dimension="2d-array"),
        8: TEX_LUT_H.create_view(dimension="2d-array"),
        9: TEX_LUT_V.create_view(dimension="2d-array"),
        10: {"buffer": CONF.BUF_DISPATCH_A, "offset": 0, "size": CONF.BUF_DISPATCH_A.size},
        
        #11: {"buffer": CONF.BUF_CT, "offset": CONF.BASE_CT_EDGE, "size": 4},
        #12: {"buffer": CONF.BUF_DEBUG, "offset": 0, "size": CONF.BUF_DEBUG.size}
    }
    
    return (
        BINDS,
        BUF_EDGES, BUF_EDGEXY, BUF_EDGE_IMGIDX
    )


def INIT_PIPE_AND_BG(device, BINDS):
    with open(CONF.DIR_WGSL + "/1_DETECT_EDGE_OPT.wgsl", "r", encoding="utf-8") as f:
        CODE = f.read()
    
    MOD = device.create_shader_module(code=CODE)
    
    PIPE_CONF = {
        "ALLOC_EDGE_BUF": [0, 1, 2, 3, 4, 5, 6, 7],
        "LINK_SEAM_H": [0, 3, 8],
        "LINK_SEAM_V": [0, 2, 3, 9, 10],
    }
    
    PIPES, BGS = HELPER.AUTO_PIPES(device, MOD, BINDS, PIPE_CONF)
    
    return PIPES, BGS


def INIT(device, TEX_PACKS):
    global CONF
    CONF = SHARE_CONF.CONF
    
    (
        BINDS,
        BUF_EDGES, BUF_EDGEXY, BUF_EDGE_IMGIDX
    ) = INIT_BUF_AND_BIND(device, TEX_PACKS)
    
    PIPES, BGS = INIT_PIPE_AND_BG(device, BINDS)
    
    return (
        PIPES, BGS,
        BUF_EDGES, BUF_EDGEXY, BUF_EDGE_IMGIDX
    )