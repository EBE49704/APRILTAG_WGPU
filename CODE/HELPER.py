import math
import av
import json
import numpy as np

def u32_to_hash_rgb(arr: np.ndarray) -> np.ndarray:
    """
    用简单哈希把 uint32 映射到更均匀的 RGB
    """
    arr = np.asarray(arr, dtype=np.uint32)
    
    # 经典 32-bit 混合哈希
    x = arr * np.uint32(2654435761)          # golden ratio
    x ^= x >> 16
    x *= np.uint32(2246822519)
    x ^= x >> 13
    x *= np.uint32(3266489917)
    x ^= x >> 16
    
    r = (x >> 16) & 0xFF
    g = (x >>  8) & 0xFF
    b =  x        & 0xFF
    
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def JSON_READ(PATH):
    with open(PATH, 'r', encoding='utf-8') as f:
    
        return json.load(f)


def GET_WH(PATH_VID):
    with av.open(PATH_VID) as CNTR:
        STREAM = CNTR.streams.video[0]
        
        return STREAM.width, STREAM.height


def CALC_MB(x):
    
    return x / (1024 ** 2)


def ALIGN_BYTE_256(x):
    
    return 256 * int(math.ceil(x / 256))


def AUTO_PIPE_AND_BGL(device, MOD, NAME):
    PIPE = device.create_compute_pipeline(layout="auto", compute={"module": MOD, "entry_point": NAME})
    BGL = PIPE.get_bind_group_layout(0)
    
    return PIPE, BGL


def MAKE_BG_ENTRY(SLOT_IDS, BINDS):
    
    return [
        {"binding": SLOT_ID, "resource": BINDS[SLOT_ID]}
        for SLOT_ID in SLOT_IDS
    ]


def AUTO_PIPES(device, MOD, BINDS, PIPE_CONF):
    PIPES = {}
    BGS = {}
    
    for NAME, SLOT_IDS in PIPE_CONF.items():
        PIPE, BGL = AUTO_PIPE_AND_BGL(device, MOD, NAME)
        BG = device.create_bind_group(
            layout=BGL,
            entries=MAKE_BG_ENTRY(SLOT_IDS, BINDS)
        )
        
        PIPES[NAME] = PIPE
        BGS[NAME] = BG
    
    return PIPES, BGS


def CALC_MEM_ALLOC(NAME_POOL, NAME_SUB, REMAIN, BASE, LEN):
    USE = ALIGN_BYTE_256(LEN)
    
    if REMAIN < USE:
        
        raise ValueError(f"{NAME_POOL} 可用空闲 {CALC_MB(REMAIN)} MB，{NAME_SUB} 需要 {CALC_MB(USE)} MB，无法分配。")
        
    else:
        
       print(f"复用 {NAME_POOL}，分配给 {NAME_SUB} 占用 {CALC_MB(USE)} MB，剩余 {CALC_MB(REMAIN - USE)} MB")
    
    return (
        REMAIN - USE,
        BASE + USE,
        USE
    )



