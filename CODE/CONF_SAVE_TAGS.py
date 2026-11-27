import wgpu

import HELPER
import SHARE_CONF
CONF = None

def INIT_BUF_AND_BIND(
    device,
    NUM_MAX_TAGS,
    BUF_BBOX_META
):
    BUF_DETECTED_TAGS = device.create_buffer(
        size=NUM_MAX_TAGS * CONF.T_TAG,
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
    )
    
    BINDS = {
        0: {"buffer": CONF.BUF_PARAMS, "offset": 0, "size": CONF.BUF_PARAMS.size},
        1: {"buffer": CONF.BUF_CT_SAVE, "offset": CONF.BASE_CT_DETECTED_TAG, "size": 4},
        2: {"buffer": CONF.BUF_CT_SAVE, "offset": CONF.BASE_CT_DETECT_TASK, "size": 4},
        3: {"buffer": CONF.BUF_CT, "offset": CONF.BASE_CT_BBOX, "size": 4},
        4: {"buffer": BUF_BBOX_META, "offset": 0, "size": BUF_BBOX_META.size},
        5: {"buffer": BUF_DETECTED_TAGS, "offset": 0, "size": BUF_DETECTED_TAGS.size},
    }
    
    return BINDS, BUF_DETECTED_TAGS


def INIT_PIPE_AND_BG(device, BINDS):
    with open(CONF.DIR_WGSL + "/8_SAVE_TAGS.wgsl", "r", encoding="utf-8") as f:
        CODE = f.read()
    
    MOD = device.create_shader_module(code=CODE)
    
    PIPE_CONF = {
        "SAVE_TAGS": [0, 1, 2, 3, 4, 5]
    }
    
    PIPES, BGS = HELPER.AUTO_PIPES(device, MOD, BINDS, PIPE_CONF)
    
    return PIPES, BGS


def INIT(
    device,
    NUM_MAX_TAGS,
    BUF_BBOX_META
):
    global CONF
    CONF = SHARE_CONF.CONF
    
    (
        BINDS,
        BUF_DETECTED_TAGS
        
    ) = INIT_BUF_AND_BIND(
        device,
        NUM_MAX_TAGS,
        BUF_BBOX_META
    )
    
    PIPES, BGS = INIT_PIPE_AND_BG(device, BINDS)
    
    return (
        PIPES["SAVE_TAGS"],
        BGS["SAVE_TAGS"],
        BUF_DETECTED_TAGS
    )