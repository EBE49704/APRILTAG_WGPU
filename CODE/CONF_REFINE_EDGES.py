import wgpu

import HELPER
import SHARE_CONF
CONF = None

def INIT_BUF_AND_BIND(
    device,
    BUF_BBOX_META,
    TEX_UNDIST,
    SMP
):
    BINDS = {
        0: {"buffer": CONF.BUF_PARAMS, "offset": 0, "size": CONF.BUF_PARAMS.size},
        1: {"buffer": CONF.BUF_CT, "offset": CONF.BASE_CT_BBOX, "size": 4},
        2: {"buffer": BUF_BBOX_META, "offset": 0, "size": BUF_BBOX_META.size},
        3: TEX_UNDIST.create_view(dimension="2d-array"),
        4: SMP
    }
    
    return BINDS


def INIT_PIPE_AND_BG(device, BINDS):
    with open(CONF.DIR_WGSL + "/7_REFINE_EDGES.wgsl", "r", encoding="utf-8") as f:
        CODE = f.read()
    
    MOD = device.create_shader_module(code=CODE)
    
    PIPE_CONF = {
        "REFINE_EDGES": [0, 2, 3, 4],
        "INTERSECT_EDGES": [1, 2] # 不再使用 params，auto布局中只含 NUM_BBOXS 与 BUF_BBOX_META
    }
    
    PIPES, BGS = HELPER.AUTO_PIPES(device, MOD, BINDS, PIPE_CONF)
    
    return PIPES, BGS

def INIT(
    device,
    BUF_BBOX_META,
    TEX_UNDIST,
    SMP
):
    global CONF
    CONF = SHARE_CONF.CONF
    
    BINDS = INIT_BUF_AND_BIND(
        device,
        BUF_BBOX_META,
        TEX_UNDIST,
        SMP
    )
    
    PIPES, BGS = INIT_PIPE_AND_BG(device, BINDS)
    
    return PIPES, BGS
