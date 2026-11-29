import wgpu
import numpy as np
import HELPER
import SHARE_CONF
CONF = None

def GET_UNDIST_MAP(PATH_CONF, W, H):
    import cv2

    def SCALE_K(K, W, H, CALIB_W, CALIB_H):
        K = K.copy()
        S_X =  W / CALIB_W
        S_Y = H / CALIB_H
        if abs(S_X - S_Y) < 1e-5:  # 是否等比缩放
            K[0, 0] *= S_X
            K[1, 1] *= S_Y
            K[0, 2] *= S_X
            K[1, 2] *= S_Y

        else:

            raise ValueError(f'WRONG RATIO, INPUT:({W} x {H}), CALIB:({CALIB_W} x {CALIB_H}), CHECK THE CALIB FILE.')
        
        return K
    
    CONF = HELPER.JSON_READ(PATH_CONF)
    IS_FISH = CONF.get("IS_FISH", False)
    IS_FLIPLR = CONF.get("IS_FLIPLR", False)  # 此标志代表标定数据是否来自镜像图像

    print("[CONF_UNDIST_AND_THR] 传入了标定文件，命令行参数的IS_FLIPLR将被忽略，以标定文件为准")
    print(f"[CONF_UNDIST_AND_THR] IS_FLIPLR: {IS_FLIPLR}")

    CALIB_W, CALIB_H = CONF["W"], CONF["H"]
    K = np.array(CONF["K"], dtype=np.float64).reshape(3, 3)
    NEW_K = np.array(CONF["NEW_K"], dtype=np.float64).reshape(3, 3)
    D = np.array(CONF["D"], dtype=np.float64)
    
    K = SCALE_K(K, W, H, CALIB_W, CALIB_H)
    NEW_K = SCALE_K(NEW_K, W, H, CALIB_W, CALIB_H)
    
    if IS_FISH:  # 鱼眼
        MAP_X, MAP_Y = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), NEW_K, (W, H), cv2.CV_32FC1)

    else:
        MAP_X, MAP_Y = cv2.initUndistortRectifyMap(K, D, None, NEW_K, (W, H), cv2.CV_32FC1)
    
    if IS_FLIPLR:
        MAP = np.dstack((MAP_X, MAP_Y))

        return np.ascontiguousarray(MAP[:, ::-1, :])
    
    else:

        return np.dstack((MAP_X, MAP_Y))


def INIT_BUF_AND_BIND(
    device,
    TEX_STAG,
    PATH_UNDIST_CONF=None
):
    # 初始化参数
    IS_UNDIST = PATH_UNDIST_CONF != ""
    
    # 初始化BUFFER
    if IS_UNDIST:
        TEX_RGBA = device.create_texture(
            size=(CONF.W, CONF.H, CONF.NUM_RGBA_LAYERS),
            format=wgpu.TextureFormat.rgba8unorm,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.STORAGE_BINDING
        )
        
        TEX_UNDISTMAP = device.create_texture(
            size=(CONF.W, CONF.H, 1),
            format=wgpu.TextureFormat.rg32float,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST
        )
        
        device.queue.write_texture(
            {"texture": TEX_UNDISTMAP},
            GET_UNDIST_MAP(PATH_UNDIST_CONF, CONF.W, CONF.H),
            {"bytes_per_row": CONF.W * 8, "rows_per_image": CONF.H},
            (CONF.W, CONF.H, 1)
        )
    
    # 无论是否去畸变都要用到
    # 默认为clamp-to-edge
    SMP = device.create_sampler(
        # address_mode_u="mirror-repeat",
        # address_mode_v="mirror-repeat",
        mag_filter=wgpu.FilterMode.linear,
        min_filter=wgpu.FilterMode.linear,
    )
    
    TEX_UNDIST = device.create_texture(
        size=(CONF.W, CONF.H, CONF.NUM_RGBA_LAYERS),
        format=wgpu.TextureFormat.rgba8unorm,
        usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.STORAGE_BINDING
    )
    
    TEX_TILE2x2 = device.create_texture(
        size=(CONF.TILE2x2_W, CONF.TILE2x2_H, CONF.NUM_RGBA_LAYERS),
        format=wgpu.TextureFormat.rgba16uint,
        usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.STORAGE_BINDING
    )
    
    TEX_PACKS = device.create_texture(
        size=(CONF.TILE8x4_W, CONF.TILE8x4_H, CONF.NUM_RGBA_LAYERS),
        format=wgpu.TextureFormat.rgba32uint,
        usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.STORAGE_BINDING
    )
    
    # 初始化BIND
    BINDS = {
        0: {"buffer": CONF.BUF_PARAMS, "offset": 0, "size": CONF.BUF_PARAMS.size},
        1: TEX_STAG.create_view(dimension="2d-array"),
        
        6: TEX_UNDIST.create_view(dimension="2d-array"),
        7: TEX_UNDIST.create_view(dimension="2d-array"),
        8: TEX_TILE2x2.create_view(dimension="2d-array"),
        9: TEX_TILE2x2.create_view(dimension="2d-array"),
        10: TEX_PACKS.create_view(dimension="2d-array"),
        11: {"buffer": CONF.BUF_CT_SAVE, "offset": CONF.BASE_BATCHBASE, "size": 4},
        # 11: {"buffer": CONF.BUF_DEBUG, "offset": 0, "size": CONF.BUF_DEBUG.size}
    }
    
    if IS_UNDIST:
        BINDS.update({
            2: TEX_RGBA.create_view(dimension="2d-array"),
            3: TEX_RGBA.create_view(dimension="2d-array"),
            4: TEX_UNDISTMAP.create_view(),
            5: SMP
        })
    
    return (
        IS_UNDIST, BINDS,
        TEX_TILE2x2,
        TEX_PACKS,
        TEX_UNDIST,
        SMP
    )


def INIT_PIPE_AND_BG(device, IS_UNDIST, BINDS):
    with open(CONF.DIR_WGSL + "/0_UNDIST_AND_THR_OPT.wgsl", "r", encoding="utf-8") as f:
        CODE = f.read()
    
    MOD = device.create_shader_module(code=CODE)
    PIPE_CONF = {
        "MINMAX_4x4": [0, 7, 8],
        "PACK_U32": [0, 7, 9, 10]
    }
    
    if IS_UNDIST:
        PIPE_CONF.update({
            "PACK_UNDIST": [0, 1, 2, 11],
            "UNDIST": [0, 3, 4, 5, 6]
        })
        
    else:
        PIPE_CONF.update({
            "PACK_BYPASS": [0, 1, 6, 11]
        })
    
    PIPES, BGS = HELPER.AUTO_PIPES(device, MOD, BINDS, PIPE_CONF)
    
    return PIPES, BGS


def INIT(
    device,
    TEX_STAG,
    PATH_UNDIST_CONF = None
):
    global CONF
    CONF = SHARE_CONF.CONF
    
    (
        IS_UNDIST, BINDS,
        TEX_TILE2x2,
        TEX_PACKS,
        TEX_UNDIST,
        SMP
        
    ) = INIT_BUF_AND_BIND(
        device,
        TEX_STAG,
        PATH_UNDIST_CONF
    )
    
    (
        PIPES,
        BGS
        
    ) = INIT_PIPE_AND_BG(
        device, IS_UNDIST, BINDS
    )
    
    return (
        PIPES, BGS,
        IS_UNDIST,
        TEX_TILE2x2,
        TEX_PACKS,
        TEX_UNDIST,
        SMP
    )
    