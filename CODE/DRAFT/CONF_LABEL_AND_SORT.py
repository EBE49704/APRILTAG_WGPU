import wgpu

import HELPER
import SHARE_CONF
CONF = None

def INIT_BUF_AND_BIND(
    device,
    BUF_EDGES, BUF_EDGEXY, BUF_EDGE_IMGIDX
):
    # 初始化BUFFER
    BUF_ITER_STATE_A = device.create_buffer(
        size=CONF.SIZE_ITER_STATE,
        usage=wgpu.BufferUsage.STORAGE
    )
            
    BUF_ITER_STATE_B = device.create_buffer(
        size=CONF.SIZE_ITER_STATE,
        usage=wgpu.BufferUsage.STORAGE
    )
    
    BUF_EDGE_2_BBOX = device.create_buffer(
        size=CONF.SIZE_BUF_EDGES,
        usage=wgpu.BufferUsage.STORAGE
    )
    
    BUF_BBOX_SLOTS = device.create_buffer(
        size=CONF.NUM_BBOX_SLOT * CONF.T_SCALAR,
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
    )
    
    BUF_ITER_END = BUF_ITER_STATE_B if CONF.IS_ITER_EVEN else BUF_ITER_STATE_A
    BUF_ITER_FREE = BUF_ITER_STATE_A if CONF.IS_ITER_EVEN else BUF_ITER_STATE_B
    
    # 复用内存
    BASE_BBOX_METADATA = CONF.BASE_ITER_STATE
    (
        CONF.REMAIN_ITER_STATE,
        CONF.BASE_ITER_STATE,
        LEN_BBOX_METADATA
        
    ) = HELPER.CALC_MEM_ALLOC(
        "BUF_ITER_STATE",
        "BUF_BBOX_METADATA",
        CONF.REMAIN_ITER_STATE,
        CONF.BASE_ITER_STATE,
        
        CONF.NUM_MAX_BBOX * CONF.T_BBOX
    )
    
    BASE_SLOT_2_BBOX = CONF.BASE_ITER_STATE
    (
        CONF.REMAIN_ITER_STATE,
        CONF.BASE_ITER_STATE,
        LEN_SLOT_2_BBOX
        
    ) = HELPER.CALC_MEM_ALLOC(
        "BUF_ITER_STATE",
        "BUF_SLOT_2_BBOX",
        CONF.REMAIN_ITER_STATE,
        CONF.BASE_ITER_STATE,
        
        CONF.NUM_BBOX_SLOT * CONF.T_SCALAR
    )
    
    BASE_SCAN_TASKS = CONF.BASE_ITER_STATE
    (
        CONF.REMAIN_ITER_STATE,
        CONF.BASE_ITER_STATE,
        LEN_SCAN_TASKS
    ) = HELPER.CALC_MEM_ALLOC(
        "BUF_ITER_STATE",
        "BUF_SCAN_TASKS",
        CONF.REMAIN_ITER_STATE,
        CONF.BASE_ITER_STATE,
        
        CONF.NUM_SCAN_LV * CONF.T_VEC2
    )
    
    # 初始化BINDS
    BINDS = {
        0: {"buffer": CONF.BUF_PARAMS, "offset": 0, "size": CONF.BUF_PARAMS.size},
        1: {"buffer": CONF.BUF_CT, "offset": CONF.BASE_CT_EDGE, "size": 4},
        2: {"buffer": BUF_EDGES, "offset": 0, "size": BUF_EDGES.size},
        3: {"buffer": BUF_EDGEXY, "offset": 0, "size": BUF_EDGEXY.size},
        4: {"buffer": BUF_EDGE_IMGIDX, "offset": 0, "size": BUF_EDGE_IMGIDX.size},
        5: {"buffer": BUF_ITER_STATE_A, "offset": 0, "size": BUF_ITER_STATE_A.size},
        6: {"buffer": BUF_ITER_STATE_B, "offset": 0, "size": BUF_ITER_STATE_B.size},
        
        7: {
            "buffer": BUF_ITER_END,
            "offset": 0,
            "size": BUF_ITER_END.size
        }, # 根据迭代次数决定应该取哪个buffer的数据
        
        8: {"buffer": CONF.BUF_CT, "offset": CONF.BASE_CT_BBOX, "size": 4},
        9: {"buffer": CONF.BUF_CT, "offset": CONF.BASE_CT_SLOTS, "size": 4},
        10: {"buffer": BUF_EDGE_2_BBOX, "offset": 0, "size": BUF_EDGE_2_BBOX.size},
        11: {"buffer": BUF_ITER_FREE, "offset": BASE_BBOX_METADATA, "size": LEN_BBOX_METADATA},
        13: {"buffer": BUF_BBOX_SLOTS, "offset": 0, "size": BUF_BBOX_SLOTS.size},
        
        14: {"buffer": CONF.BUF_CT, "offset": CONF.BASE_CT_SLOTS, "size": 4},
        15: {"buffer": BUF_BBOX_SLOTS, "offset": 0, "size": BUF_BBOX_SLOTS.size},
        16: {"buffer": BUF_ITER_FREE, "offset": BASE_SLOT_2_BBOX, "size": LEN_SLOT_2_BBOX},
        17: {"buffer": CONF.BUF_DISPATCH_B, "offset": 0, "size": CONF.BUF_DISPATCH_B.size},
        18: {"buffer": CONF.BUF_DISPATCH_C, "offset": 0, "size": CONF.BUF_DISPATCH_C.size},
        19: {"buffer": CONF.BUF_CT, "offset": CONF.BASE_CT_BBOX, "size": 4},
        20: {"buffer": BUF_ITER_FREE, "offset": BASE_SCAN_TASKS, "size": LEN_SCAN_TASKS},
        
        #19: {"buffer": CONF.BUF_DEBUG, "offset": 0, "size": CONF.BUF_DEBUG.size},
    }
    
    return (
        BINDS,
        (BASE_SCAN_TASKS, LEN_SCAN_TASKS),
        BUF_BBOX_SLOTS,
        (BASE_SLOT_2_BBOX, LEN_SLOT_2_BBOX),
        (BASE_BBOX_METADATA, LEN_BBOX_METADATA),
        BUF_ITER_FREE
    )


def INIT_BGL(device):
    return device.create_bind_group_layout(
        label="ITER_MAXID",
        entries=[
            {
                "binding": 1,  # NUM_EDGES
                "visibility": wgpu.ShaderStage.COMPUTE,
                "buffer": {
                    "type": "storage",
                },
            },
            {
                "binding": 2,  # BUF_EDGES
                "visibility": wgpu.ShaderStage.COMPUTE,
                "buffer": {
                    "type": "read-only-storage",
                },
            },
            {
                "binding": 5,  # BUF_ITER_STATE_A
                "visibility": wgpu.ShaderStage.COMPUTE,
                "buffer": {
                    "type": "storage",
                },
            },
            {
                "binding": 6,  # BUF_ITER_STATE_B
                "visibility": wgpu.ShaderStage.COMPUTE,
                "buffer": {
                    "type": "storage",
                },
            },
        ]
    )


def INIT_PIPE_AND_BG(device, BINDS, BGL):
    with open(CONF.DIR_WGSL + "/2_LABEL_AND_SORT.wgsl", "r", encoding="utf-8") as f:
        CODE = f.read()
    
    MOD = device.create_shader_module(code=CODE)
    
    PIPE_CONF = {
        "ITER_INIT": [0, 1, 2, 3, 5],
        "ALLOC_BBOX": [1, 2, 4, 7, 8, 9, 10, 11],
        "PROJECT_EDGE": [0, 1, 3, 7, 10, 11, 13, 14, 16, 17, 18, 19, 20],
        
        #"SHOW_BBOX": [0, 14, 15, 16, 11, 12, 19]
    }
    
    PIPES, BGS = HELPER.AUTO_PIPES(device, MOD, BINDS, PIPE_CONF)
    
    PL = device.create_pipeline_layout(bind_group_layouts=[BGL])
    PIPES.update({
        "ITER_MAXID": device.create_compute_pipeline(
            layout=PL,
            compute={"module": MOD, "entry_point": "ITER_MAXID"}
        )
    })
    
    BGS.update({
        "ITER_EVEN": device.create_bind_group(
            layout=BGL,
            entries=[
                {"binding": 1, "resource": BINDS[1]},
                {"binding": 2, "resource": BINDS[2]},
                
                {"binding": 5, "resource": BINDS[5]},
                {"binding": 6, "resource": BINDS[6]},
            ]
        ),
        
        "ITER_ODD": device.create_bind_group(
            layout=BGL,
            entries=[
                {"binding": 1, "resource": BINDS[1]},
                {"binding": 2, "resource": BINDS[2]},
                
                {"binding": 5, "resource": BINDS[6]},
                {"binding": 6, "resource": BINDS[5]},
            ]
        )
    })
    
    return PIPES, BGS


def INIT(
    device,
    BUF_EDGES, BUF_EDGEXY, BUF_EDGE_IMGIDX
):
    global CONF
    CONF = SHARE_CONF.CONF
    
    (
        BINDS,
        VIEW_SCAN_TASKS,
        BUF_BBOX_SLOTS,
        VIEW_SLOT_2_BBOX,
        VIEW_BBOX_METADATA,
        BUF_ITER_FREE
        
    ) = INIT_BUF_AND_BIND(
        device,
        BUF_EDGES, BUF_EDGEXY, BUF_EDGE_IMGIDX
    )
    
    BGL = INIT_BGL(device)
    
    PIPES, BGS = INIT_PIPE_AND_BG(device, BINDS, BGL)
    
    return (
        PIPES, BGS,
        VIEW_SCAN_TASKS,
        BUF_BBOX_SLOTS,
        VIEW_SLOT_2_BBOX,
        VIEW_BBOX_METADATA,
        BUF_ITER_FREE
    )
    
    
    
    