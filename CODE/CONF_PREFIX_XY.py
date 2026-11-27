import wgpu
import math

import HELPER
import SHARE_CONF
CONF = None


PIPE_CONF = {
    "SCAN_TASKMGR": [
        0, # CT_LEVEL
        1, # MAX_LEVEL
        2, # DISPATCH_SCAN
        3, # SCAN_TASKS
    ],
    
    "OFFSET_TASKMGR": [
        0, # CT_LEVEL
        1, # MAX_LEVEL
        2, # DISPATCH_SCAN
        3, # SCAN_TASKS
    ],
    
    "SCAN_LEVEL_0": [
        3, # SCAN_TASKS
        4, # BUF_BBOX_SLOTS
        5, # BUF_SLOT_2_BBOX
        6, # BUF_BBOX_METADATA
        7, # BUF_PREFIX
        10 # BUF_SCAN_KPLUS
    ],
    
    "SCAN_LEVEL_K": [
        0, # CT_LEVEL，SCAN_TASKS[CT_LEVEL]
        3, # SCAN_TASKS
        9, # BUF_SCAN_K
        10 # BUF_SCAN_KPLUS
    ],
    
    "OFFSET_LEVEL_0": [
        3, # SCAN_TASKS
        7, # BUF_PREFIX
        10 # BUF_SCAN_KPLUS
    ],
    
    "OFFSET_LEVEL_K": [
        1, # MAX_LEVEL，SCAN_TASKS[MAX_LEVEL]
        3, # SCAN_TASKS
        9, # BUF_SCAN_K
        10 # BUF_SCAN_KPLUS
    ],
}


def INIT_BUF_AND_BIND(
    device,
    VIEW_SCAN_TASKS,
    BUF_BBOX_SLOTS,
    VIEW_SLOT_2_BBOX,
    BUF_BBOX_META
):
    BUF_PREFIX = device.create_buffer(size=CONF.NUM_BBOX_SLOT * CONF.T_MOMENT, usage=wgpu.BufferUsage.STORAGE)
    
    # 复用内存
    VIEWS_SCAN_KPLUS = [] # (base, len)
    for m in range(1, CONF.NUM_SCAN_LV + 1):
        BASE = CONF.BASE_BBOX_CAND
        (    
            CONF.REMAIN_BBOX_CAND,
            CONF.BASE_BBOX_CAND,
            LEN
        
        ) = HELPER.CALC_MEM_ALLOC(
            "BUF_BBOX_CAND",
            f"level {m - 1} BUF_SCAN_KPLUS",
            CONF.REMAIN_BBOX_CAND,
            CONF.BASE_BBOX_CAND,
            
            math.ceil(CONF.NUM_BBOX_SLOT / 256 ** m) * CONF.T_MOMENT
        )
        
        VIEWS_SCAN_KPLUS.append((BASE, LEN)) # 绑定时，BUF_SCAN_K在列表中的位置是k-1
    
    
    # 初始化BINDS
    BINDS = {
        0: {"buffer": CONF.BUF_CT, "offset": CONF.BASE_CT_LEVEL, "size": 4},
        1: {"buffer": CONF.BUF_CT, "offset": CONF.BASE_MAX_LEVEL, "size": 4},
        2: {"buffer": CONF.BUF_DISPATCH_B, "offset": 0, "size": CONF.BUF_DISPATCH_B.size},
        3: {"buffer": CONF.FREE_BBOX_CAND, "offset": VIEW_SCAN_TASKS[0], "size": VIEW_SCAN_TASKS[1]},
        
        4: {"buffer": BUF_BBOX_SLOTS, "offset": 0, "size": BUF_BBOX_SLOTS.size},
        5: {"buffer": CONF.FREE_BBOX_CAND, "offset": VIEW_SLOT_2_BBOX[0], "size": VIEW_SLOT_2_BBOX[1]},
        6: {"buffer": BUF_BBOX_META, "offset": 0, "size": BUF_BBOX_META.size},
        
        7: {"buffer": BUF_PREFIX, "offset": 0, "size": BUF_PREFIX.size},
        
        # 9、10 由 INIT_BG 按层覆写
    }
    
    return (
        BINDS,
        VIEWS_SCAN_KPLUS,
        BUF_PREFIX
    )


def INIT_PIPE_AND_BGL(device):
    with open(CONF.DIR_WGSL + "/3_PREFIX_XY.wgsl", "r", encoding="utf-8") as f:
        MOD = device.create_shader_module(code=f.read())
    
    PIPES = {}
    BGL = {}
    
    for NAME in PIPE_CONF:
        PIPES[NAME], BGL[NAME] = HELPER.AUTO_PIPE_AND_BGL(device, MOD, NAME)
    
    return (
        PIPES, BGL
    )


def INIT_BG(
    device,
    BGL,
    BINDS,
    VIEWS_SCAN_KPLUS
):
    def MAKE(NAME):
        return device.create_bind_group(
            label=NAME,
            layout=BGL[NAME],
            entries=HELPER.MAKE_BG_ENTRY(PIPE_CONF[NAME], BINDS)
        )
    
    # 第 0 层的 SCAN_KPLUS 视图
    BINDS[10] = {"buffer": CONF.FREE_BBOX_CAND, "offset": VIEWS_SCAN_KPLUS[0][0], "size": VIEWS_SCAN_KPLUS[0][1]}
    
    BGS_TASKMGR = {
        NAME: MAKE(NAME)
        for NAME in ("SCAN_TASKMGR", "OFFSET_TASKMGR")
    }
    
    BGS_SCAN = [MAKE("SCAN_LEVEL_0")]
    BGS_OFFSET = [MAKE("OFFSET_LEVEL_0")]
    
    for i in range(1, CONF.NUM_SCAN_LV):
        BASE, LEN = VIEWS_SCAN_KPLUS[i - 1]
        PLUS_BASE, PLUS_LEN = VIEWS_SCAN_KPLUS[i]
        BINDS[9] = {"buffer": CONF.FREE_BBOX_CAND, "offset": BASE, "size": LEN}
        BINDS[10] = {"buffer": CONF.FREE_BBOX_CAND, "offset": PLUS_BASE, "size": PLUS_LEN}
        
        BGS_SCAN.append(MAKE("SCAN_LEVEL_K"))
        BGS_OFFSET.append(MAKE("OFFSET_LEVEL_K"))
    
    return (
        BGS_SCAN, BGS_OFFSET, BGS_TASKMGR
    )


def INIT(
    device,
    VIEW_SCAN_TASKS,
    BUF_BBOX_SLOTS,
    VIEW_SLOT_2_BBOX,
    BUF_BBOX_META
):
    global CONF
    CONF = SHARE_CONF.CONF
    
    (
        BINDS,
        VIEWS_SCAN_KPLUS,
        BUF_PREFIX
    
    ) = INIT_BUF_AND_BIND(
        device,
        VIEW_SCAN_TASKS,
        BUF_BBOX_SLOTS,
        VIEW_SLOT_2_BBOX,
        BUF_BBOX_META
    )
    
    PIPES, BGL = INIT_PIPE_AND_BGL(device)
    
    (
        BGS_SCAN, BGS_OFFSET, BGS_TASKMGR
        
    ) = INIT_BG(
        device,
        BGL,
        BINDS,
        VIEWS_SCAN_KPLUS
    )
    
    return (
        BGS_SCAN, BGS_OFFSET, BGS_TASKMGR,
        PIPES,
        BUF_PREFIX
    )
