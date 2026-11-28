import av
import ctypes as C
import itertools
import queue
import threading
import wgpu
import struct

lib = C.CDLL("libturbojpeg.dll")

u8p = C.POINTER(C.c_ubyte)
i32p = C.POINTER(C.c_int)

lib.tjInitDecompress.restype = C.c_void_p

lib.tjDecompress2.argtypes = [
    C.c_void_p, u8p, C.c_ulong,
    u8p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int
]

lib.tjDestroy.argtypes = [C.c_void_p]


def INIT_STAG(device, W, H, LINESIZE, NUM_LAYERS, NUM_SLOTS):
    BUF_SIZE = (LINESIZE * H) * NUM_LAYERS
    
    TEX_STAG = device.create_texture(
        size=(W, H, NUM_LAYERS),
        format=wgpu.TextureFormat.r8unorm,
        usage=wgpu.TextureUsage.COPY_DST | wgpu.TextureUsage.TEXTURE_BINDING
    )
    
    STAG_SLOTS = queue.Queue(maxsize=NUM_SLOTS)
    STAG_BUFS = []
    
    for ID in range(NUM_SLOTS):
        BUF = device.create_buffer(
            size=BUF_SIZE,
            usage=wgpu.BufferUsage.MAP_WRITE | wgpu.BufferUsage.COPY_SRC,
            mapped_at_creation=True
        )
        
        MEM_VIEW = BUF._experimental_get_mapped_range(0, BUF.size) # 注意，依赖实验方法实现零拷贝
        STAG_BUFS.append([BUF, MEM_VIEW])
        STAG_SLOTS.put(ID)
    
    return STAG_BUFS, STAG_SLOTS, TEX_STAG


def THREAD_DMUX(
    PATH, NUM_LAYERS,
    STAG_BUFS, STAG_SLOTS,
    TASK_DEC, DEC_THREADS, TASK_GPU_UPLOAD
):
    # 启动1个demux线程
    CYCLE = itertools.cycle(range(NUM_LAYERS))
    STAG_ID = None
    
    CNTR = av.open(PATH)
    STREAM = CNTR.streams.video[0]
    for PAK_IDX, PAK in enumerate(CNTR.demux(STREAM)):
        if next(CYCLE) == 0:
            STAG_ID = STAG_SLOTS.get()
        
        TASK_DEC.put((PAK_IDX, PAK, STAG_ID))
    
    # 收尾
    for _ in DEC_THREADS:
        TASK_DEC.put(None)
    
    for T in DEC_THREADS:
        T.join()
    
    CNTR.close()
    
    # 提交未填满的缓冲区
    REMAIN = (PAK_IDX + 1) % NUM_LAYERS
    if PAK_IDX >= 0 and REMAIN > 0:
        STAG_BUF, STAG_MV = STAG_BUFS[STAG_ID]
        
        U32.pack_into(STAG_MV, 0, (PAK_IDX // NUM_LAYERS) * NUM_LAYERS)  # 写入layer0的PAKIDX
        STAG_BUF.unmap() # 此时上传数据
        STAG_BUFS[STAG_ID][1] = None
        TASK_GPU_UPLOAD.put(STAG_ID)
    
    TASK_GPU_UPLOAD.put(None)
    print("[THREAD_DMUX] Done. Frame count:", PAK_IDX)

U32 = struct.Struct("<I")
def THREAD_DEC(
    W, H, LINESIZE, NUM_LAYERS,
    TASK_DEC, TASK_GPU_UPLOAD,
    STAG_BUFS, STAG_REMAIN,
    
):  
    # 启动NUM_WORKERS个线程
    hnd = lib.tjInitDecompress()
    
    while True:
        TASK = TASK_DEC.get()
        if TASK is None:
            break
        
        PAK_IDX, PAK, STAG_ID = TASK
        STAG_BUF, STAG_MV = STAG_BUFS[STAG_ID]
        
        JPG_LEN = PAK.buffer_size
        if JPG_LEN:
            JPG_PTR = C.cast(PAK.buffer_ptr, C.POINTER(C.c_ubyte))
            
            OFFSET = (H * LINESIZE) * (PAK_IDX % NUM_LAYERS) # 取模操作使得layer索引顺序与帧的时间顺序相同
            IMG_BUF = (C.c_ubyte * (H * LINESIZE)).from_buffer(STAG_MV, OFFSET)
            
            ret = lib.tjDecompress2(hnd, JPG_PTR, JPG_LEN, IMG_BUF, W, LINESIZE, H, 6, 0) # TJPF_GRAY
            if ret < 0:
                print(f"JPEG decode error, PAK_IDX: {PAK_IDX}") # 假设gpu buffer初始化为0，解码失败视作黑屏
                #ctypes.memset(IMG_BUF, 0, H*LINESIZE)
            
            del IMG_BUF
        
        if next(STAG_REMAIN[STAG_ID]) == 0:
            U32.pack_into(STAG_MV, 0, (PAK_IDX // NUM_LAYERS) * NUM_LAYERS)  # 注意，占用layer0的4个像素，写入layer0的PAKIDX
            STAG_BUF.unmap() # 此时上传数据
            STAG_BUFS[STAG_ID][1] = None
            
            TASK_GPU_UPLOAD.put(STAG_ID)
    
    lib.tjDestroy(hnd)


def THREAD_GPU_RECYCLE(STAG_BUFS, STAG_SLOTS, TASK_GPU_RECYCLE):
    # 1个线程
    while True:
        TASK = TASK_GPU_RECYCLE.get()
        if TASK is None:
            break

        STAG_ID, PROMISE = TASK
        PROMISE.sync_wait()

        BUF = STAG_BUFS[STAG_ID][0]
        MEM_VIEW = BUF._experimental_get_mapped_range(0, BUF.size)
        STAG_BUFS[STAG_ID][1] = MEM_VIEW
        STAG_SLOTS.put(STAG_ID)


def INIT_THREAD(
    device, PATH_VID, W, H, LINESIZE,
    NUM_STAG_LAYERS, NUM_DEC_WORKERS, NUM_STAG_SLOTS
):
    TASK_DEC = queue.Queue(maxsize=NUM_DEC_WORKERS * 2)
    TASK_GPU_UPLOAD = queue.Queue(maxsize=NUM_DEC_WORKERS)
    TASK_GPU_RECYCLE = queue.Queue(maxsize=NUM_STAG_SLOTS)
    
    STAG_BUFS, STAG_SLOTS, TEX_STAG = INIT_STAG(device, W, H, LINESIZE, NUM_STAG_LAYERS, NUM_STAG_SLOTS)
    STAG_REMAIN = [
        itertools.cycle(range(NUM_STAG_LAYERS - 1, -1, -1)) # 注意，依赖cpython itertools gil特性实现原子操作
        for _ in range(NUM_STAG_SLOTS)
    ]
    
    DEC_THREADS = []
    for _ in range(NUM_DEC_WORKERS):
        T = threading.Thread(
            target=THREAD_DEC,
            args=(
                W, H, LINESIZE, NUM_STAG_LAYERS,
                TASK_DEC, TASK_GPU_UPLOAD,
                STAG_BUFS, STAG_REMAIN,
            ),
            daemon=True
        )
        
        T.start()
        DEC_THREADS.append(T)
    
    THRD_DMUX = threading.Thread(
        target=THREAD_DMUX,
        args=(
            PATH_VID, NUM_STAG_LAYERS,
            STAG_BUFS, STAG_SLOTS,
            TASK_DEC, DEC_THREADS, TASK_GPU_UPLOAD
        ),
        daemon=True
    )
    
    THRD_RECYCLE = threading.Thread(
        target=THREAD_GPU_RECYCLE,
        args=(STAG_BUFS, STAG_SLOTS, TASK_GPU_RECYCLE),
        daemon=True
    )
    
    THRD_DMUX.start()
    THRD_RECYCLE.start()
    
    return (
        STAG_BUFS, TEX_STAG,
        TASK_GPU_UPLOAD, TASK_GPU_RECYCLE
    )