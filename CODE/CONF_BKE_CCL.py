import wgpu
import HELPER
import SHARE_CONF
CONF = None

def INIT_BUF_AND_BIND(
    device,
    TEX_TILE2x2,
    TEX_PACKS
):
    # 初始化BUFFER
    BUF_LABEL = device.create_buffer(size=CONF.SIZE_BUF_LABEL, usage=wgpu.BufferUsage.STORAGE)
    BUF_BBOX_CAND = device.create_buffer(size=CONF.SIZE_BBOX_CAND, usage=wgpu.BufferUsage.STORAGE)
    BUF_BBOX_META = device.create_buffer(size=CONF.NUM_MAX_BBOX * CONF.T_BBOX, usage=wgpu.BufferUsage.STORAGE)
    BUF_BBOX_SLOTS = device.create_buffer(size=CONF.NUM_BBOX_SLOT * CONF.T_SCALAR, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST)
    
    CONF.FREE_BBOX_CAND = BUF_BBOX_CAND
    # 复用内存
    BASE_SLOT_2_BBOX = CONF.BASE_BBOX_CAND
    (
        CONF.REMAIN_BBOX_CAND,
        CONF.BASE_BBOX_CAND,
        LEN_SLOT_2_BBOX
        
    ) = HELPER.CALC_MEM_ALLOC(
        "BUF_BBOX_CAND",
        "BUF_SLOT_2_BBOX",
        CONF.REMAIN_BBOX_CAND,
        CONF.BASE_BBOX_CAND,
        
        CONF.NUM_BBOX_SLOT * CONF.T_SCALAR
    )
    
    BASE_SCAN_TASKS = CONF.BASE_BBOX_CAND
    (
        CONF.REMAIN_BBOX_CAND,
        CONF.BASE_BBOX_CAND,
        LEN_SCAN_TASKS
        
    ) = HELPER.CALC_MEM_ALLOC(
        "BUF_BBOX_CAND",
        "BUF_SCAN_TASKS",
        CONF.REMAIN_BBOX_CAND,
        CONF.BASE_BBOX_CAND,
        
        CONF.NUM_SCAN_LV * CONF.T_VEC2
    )
    
    # 初始化BINDS
    BINDS_1 = {
        0: {"buffer": CONF.BUF_PARAMS, "offset": 0, "size": CONF.BUF_PARAMS.size},
        1: TEX_PACKS.create_view(dimension="2d-array"),
        2: {"buffer": BUF_LABEL, "offset": 0, "size": BUF_LABEL.size},
        3: TEX_TILE2x2.create_view(dimension="2d-array"),
    }
    
    BINDS_2 = {
        0: {"buffer": CONF.BUF_PARAMS, "offset": 0, "size": CONF.BUF_PARAMS.size},
        1: {"buffer": BUF_LABEL, "offset": 0, "size": BUF_LABEL.size},
        2: {"buffer": BUF_LABEL, "offset": 0, "size": BUF_LABEL.size},
        3: TEX_TILE2x2.create_view(dimension="2d-array"),
        
        4: {"buffer": CONF.BUF_CT, "offset": CONF.BASE_CT_BBOX_CAND, "size": 4},
        5: {"buffer": CONF.BUF_CT, "offset": CONF.BASE_CT_BBOX_CAND, "size": 4},
        6: {"buffer": CONF.BUF_CT, "offset": CONF.BASE_CT_BBOX, "size": 4},
        
        7: {"buffer": BUF_BBOX_CAND, "offset": 0, "size": BUF_BBOX_CAND.size},
        8: {"buffer": BUF_BBOX_CAND, "offset": 0, "size": BUF_BBOX_CAND.size},
        9: {"buffer": BUF_BBOX_META, "offset": 0, "size": BUF_BBOX_META.size},
        
        10: {"buffer": CONF.BUF_CT, "offset": CONF.BASE_CT_SLOTS, "size": 4},
        11: {"buffer": CONF.BUF_CT, "offset": CONF.BASE_CT_SLOTS, "size": 4},
        
        12: {"buffer": BUF_BBOX_SLOTS, "offset": 0, "size": BUF_BBOX_SLOTS.size},
        13: {"buffer": CONF.FREE_BBOX_CAND, "offset": BASE_SLOT_2_BBOX, "size": LEN_SLOT_2_BBOX},
        
        14: {"buffer": CONF.BUF_DISPATCH_A, "offset": 0, "size": CONF.BUF_DISPATCH_A.size},
        15: {"buffer": CONF.BUF_DISPATCH_B, "offset": 0, "size": CONF.BUF_DISPATCH_B.size},
        16: {"buffer": CONF.BUF_DISPATCH_C, "offset": 0, "size": CONF.BUF_DISPATCH_C.size},
        17: {"buffer": CONF.FREE_BBOX_CAND, "offset": BASE_SCAN_TASKS, "size": LEN_SCAN_TASKS},
    }
    
    return (
        BINDS_1,
        BINDS_2,
        BUF_BBOX_META,
        BUF_BBOX_SLOTS,
        (BASE_SLOT_2_BBOX, LEN_SLOT_2_BBOX),
        (BASE_SCAN_TASKS, LEN_SCAN_TASKS)
    )


def INIT_PIPE_AND_BG(device, BINDS_1, BINDS_2):
    with open(CONF.DIR_WGSL + "/1_BKE_CCL_INIT.wgsl", "r", encoding="utf-8") as f:
        CODE_1 = f.read()
    
    MOD_1 = device.create_shader_module(code=CODE_1)
    
    with open(CONF.DIR_WGSL + "/2_BKE_CCL_UNION_FIND.wgsl", "r", encoding="utf-8") as f:
        CODE_2 = f.read()
    
    MOD_2 = device.create_shader_module(code=CODE_2)

    PIPE_CONF_1 = {
        "INIT_LABEL": [0, 1, 2, 3]
    }
    
    PIPE_CONF_2 = {
        "COMPRESSION": [0, 1],
        "MERGE": [0, 2, 3],
        "ALLOC_BBOX": [0, 1, 4, 7],
        "COORD_EXTREME": [0, 1, 3, 5, 8, 16],
        "ALLOC_SLOTS": [1, 5, 7, 10, 6, 9],
        "ENVELOPE": [0, 11, 14, 15, 16, 17, 6, 3, 1, 9, 12, 13]
    }

    PIPES_1, BGS_1 = HELPER.AUTO_PIPES(device, MOD_1, BINDS_1, PIPE_CONF_1)
    PIPES_2, BGS_2 = HELPER.AUTO_PIPES(device, MOD_2, BINDS_2, PIPE_CONF_2)
    
    PIPES_1.update(PIPES_2)
    BGS_1.update(BGS_2)
    
    return PIPES_1, BGS_1


def INIT(
    device,
    TEX_TILE2x2,
    TEX_PACKS
):
    global CONF
    CONF = SHARE_CONF.CONF
    
    (
        BINDS_1,
        BINDS_2,
        BUF_BBOX_META,
        BUF_BBOX_SLOTS,
        VIEW_SLOT_2_BBOX,
        VIEW_SCAN_TASKS
        
    ) = INIT_BUF_AND_BIND(
        device,
        TEX_TILE2x2,
        TEX_PACKS
    )
    
    (
        PIPES,
        BGS
        
    ) = INIT_PIPE_AND_BG(
        device, BINDS_1, BINDS_2
    )
    
    return(
        PIPES, BGS,
        BUF_BBOX_META,
        BUF_BBOX_SLOTS,
        VIEW_SLOT_2_BBOX,
        VIEW_SCAN_TASKS
    )
    