import numpy as np
import itertools
import wgpu

import HELPER
import SHARE_CONF
CONF = None

def GEN_LUT():
    CAND_QUADS = sorted(itertools.combinations(range(10), 4), key=lambda x: x[::-1])  # 查找表1， 210元素
    BUCKET = {}
    for QUAD in CAND_QUADS:
        A, B, C, D = QUAD
        EDGES = (
            (A, B),
            (B, C),
            (C, D),
            (D, A)
        )
        
        for EDGE in EDGES:
            if EDGE not in BUCKET:
                BUCKET[EDGE] = len(BUCKET)

    CAND_EDGES = list(BUCKET.keys())  # 查找表2，70元素

    EDGE_2_EDGEID = [255] * 100  # 查找表3，100元素
    for EDGE, EDGE_ID in BUCKET.items():
        i, j = EDGE
        EDGE_2_EDGEID[i * 10 + j] = EDGE_ID
    
    return (
        CAND_QUADS + ([(0, 0, 0, 0)] * 6),  # 210 -> 216
        CAND_EDGES + ([(0, 0)] * 10),  # 70 -> 80
        EDGE_2_EDGEID + ([0] * 12)  # 100 -> 112
    )

def INIT_BUF_AND_BIND(
    device,
    BUF_BBOX_META,
    BUF_PREFIX,
    BUF_TOP10_CAND
):
    # 初始化查找表
    ARR_VEC4U = np.zeros((27, 4), dtype=np.uint32)
    CAND_QUADS, CAND_EDGES, EDGE_2_EDGEID = GEN_LUT()
    
    ITER = iter(CAND_QUADS)
    for i in range(27):
        for j in range(4):
            A1, B1, C1, D1 = next(ITER)
            A2, B2, C2, D2 = next(ITER)
            
            ARR_VEC4U[i, j] = (
                A1 | (B1 << 4) | (C1 << 8) | (D1 << 12) |
                (A2 << 16) | (B2 << 20) | (C2 << 24) | (D2 << 28)
            )
    
    # ITER = iter(CAND_EDGES)
    # for i in range(5):
        # for j in range(4):
            # A1, B1 = next(ITER)
            # A2, B2 = next(ITER)
            # A3, B3 = next(ITER)
            # A4, B4 = next(ITER)
            
            # ARR_VEC4U[i + 27, j] = (
                # A1 | (B1 << 4) | (A2 << 8) | (B2 << 12) |
                # (A3 << 16) | (B3 << 20) | (A4 << 24) | (B4 << 28)
            # )
    
    # ITER = iter(EDGE_2_EDGEID)
    # for i in range(7):
        # for j in range(4):
            # ARR_VEC4U[i + 27 + 5, j] = (
                # next(ITER) | (next(ITER) << 8) | (next(ITER) << 16) | (next(ITER) << 24)
            # )
    
    # 写入buffer
    UNI_QUAD_LUT = device.create_buffer_with_data(
        data=ARR_VEC4U, 
        usage=wgpu.BufferUsage.UNIFORM
    )
    
    # 初始化BINDS
    BINDS = {
        0: {"buffer": UNI_QUAD_LUT, "offset": 0, "size": UNI_QUAD_LUT.size},
        1: {"buffer": CONF.BUF_PARAMS, "offset": 0, "size": CONF.BUF_PARAMS.size},
        2: {"buffer": BUF_BBOX_META, "offset": 0, "size": BUF_BBOX_META.size},
        3: {"buffer": BUF_PREFIX, "offset": 0, "size": BUF_PREFIX.size},
        4: {"buffer": BUF_TOP10_CAND, "offset": 0, "size": BUF_TOP10_CAND.size},
    }
    
    return BINDS


def INIT_PIPE_AND_BG(device, BINDS):
    with open(CONF.DIR_WGSL + "/5_MAX_QUAD.wgsl", "r", encoding="utf-8") as f:
        CODE = f.read()
    
    MOD = device.create_shader_module(code=CODE)
    
    PIPE_CONF = {
        "MAX_QUAD": [0, 2, 3, 4] 
    }
    
    PIPES, BGS = HELPER.AUTO_PIPES(device, MOD, BINDS, PIPE_CONF)
    
    return PIPES, BGS


def INIT(
    device,
    BUF_BBOX_META,
    BUF_PREFIX,
    BUF_TOP10_CAND
):
    global CONF
    CONF = SHARE_CONF.CONF
    
    BINDS = INIT_BUF_AND_BIND(
        device,
        BUF_BBOX_META,
        BUF_PREFIX,
        BUF_TOP10_CAND
    )
    
    PIPES, BGS = INIT_PIPE_AND_BG(device, BINDS)
    
    return PIPES["MAX_QUAD"], BGS["MAX_QUAD"]