import wgpu

import HELPER
import SHARE_CONF
CONF = None


PIPE_CONF = {
    "INIT_CAND_BUF": [
        1, # NUM_BBOXS
        3, # BUF_BBOX_META
        4, # BUF_PREFIX
        5, # BUF_TOP10_CAND
        8, # DISPATCH_B：为 BITONIC_SORT 写任务数
        9, # CT_DETECT_TASK
    ],
    
    "DETECT_CORNER": [
        0, # NUM_SLOTS
        2, # BUF_SLOT_2_BBOX
        3, # BUF_BBOX_META
        4, # BUF_PREFIX
        6, # BUF_TOP10_CAND_W
    ],
    
    "BITONIC_SORT": [
        1, # NUM_BBOXS
        3, # BUF_BBOX_META
        5, # BUF_TOP10_CAND
        7, # DISPATCH_A：为 REFINE_EDGES 写任务数
    ],
}


def INIT_BUF_AND_BIND(
    device,
    VIEW_SLOT_2_BBOX,
    BUF_BBOX_META,
    BUF_PREFIX
):
    BUF_TOP10_CAND = device.create_buffer(size=CONF.NUM_MAX_BBOX * 128 * CONF.T_SCALAR, usage=wgpu.BufferUsage.STORAGE)
    
    # # debug
    # BASE_CORNER_DEBUG = CONF.BASE_LABEL
    # (   
        # CONF.REMAIN_LABEL,
        # CONF.BASE_LABEL,
        # LEN_CORNER_DEBUG
        
    # ) = HELPER.CALC_MEM_ALLOC(
        # "BUF_LABEL",
        # "BUF_CORNER_DEBUG",
        # CONF.REMAIN_LABEL,
        # CONF.BASE_LABEL,
        
        # CONF.NUM_BBOX_SLOT * CONF.T_SCALAR
    # )
    
    # CONF.VIEW_CORNER_DEBUG = (BASE_CORNER_DEBUG, LEN_CORNER_DEBUG)
    
    # 初始化BINDS
    BINDS = {
        0: {"buffer": CONF.BUF_CT, "offset": CONF.BASE_CT_SLOTS, "size": 4},
        1: {"buffer": CONF.BUF_CT, "offset": CONF.BASE_CT_BBOX, "size": 4},
        2: {"buffer": CONF.FREE_BBOX_CAND, "offset": VIEW_SLOT_2_BBOX[0], "size": VIEW_SLOT_2_BBOX[1]},
        3: {"buffer": BUF_BBOX_META, "offset": 0, "size": BUF_BBOX_META.size},
        4: {"buffer": BUF_PREFIX, "offset": 0, "size": BUF_PREFIX.size},
        
        5: {"buffer": BUF_TOP10_CAND, "offset": 0, "size": BUF_TOP10_CAND.size},
        6: {"buffer": BUF_TOP10_CAND, "offset": 0, "size": BUF_TOP10_CAND.size},
        
        7: {"buffer": CONF.BUF_DISPATCH_A, "offset": 0, "size": CONF.BUF_DISPATCH_A.size},
        8: {"buffer": CONF.BUF_DISPATCH_B, "offset": 0, "size": CONF.BUF_DISPATCH_B.size},
        9: {"buffer": CONF.BUF_CT_SAVE, "offset": CONF.BASE_CT_DETECT_TASK, "size": 4}
        
        # 9: {"buffer": CONF.FREE_LABEL, "offset": BASE_CORNER_DEBUG, "size": LEN_CORNER_DEBUG},
    }
    
    return (
        BINDS,
        BUF_TOP10_CAND
    )


def INIT_PIPE_AND_BG(device, BINDS):
    with open(CONF.DIR_WGSL + "/4_GEN_CAND_CORNER.wgsl", "r", encoding="utf-8") as f:
        CODE = f.read()
    
    MOD = device.create_shader_module(code=CODE)
    
    PIPES, BGS = HELPER.AUTO_PIPES(device, MOD, BINDS, PIPE_CONF)
    
    return (
        PIPES, BGS
    )


def INIT(
    device,
    VIEW_SLOT_2_BBOX,
    BUF_BBOX_META,
    BUF_PREFIX
):
    global CONF
    CONF = SHARE_CONF.CONF
    
    (
        BINDS,
        BUF_TOP10_CAND
        
    ) = INIT_BUF_AND_BIND(
        device,
        VIEW_SLOT_2_BBOX,
        BUF_BBOX_META,
        BUF_PREFIX
    )
    
    (
        PIPES, BGS
        
    ) = INIT_PIPE_AND_BG(device, BINDS)
    
    return (
        PIPES, BGS,
        BUF_TOP10_CAND
    )
