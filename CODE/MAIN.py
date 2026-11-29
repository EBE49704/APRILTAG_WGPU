import VID_DEC
import HELPER
import SHARE_CONF
CONF = None
import CONF_UNDIST_AND_THR
import CONF_BKE_CCL
import CONF_PREFIX_XY
import CONF_GEN_CAND_CORNER
import CONF_MAX_QUAD
import CONF_TAG_DETECT
import CONF_REFINE_EDGES
import CONF_SAVE_TAGS

import argparse
import wgpu
import time
import os
import numpy as np
import struct


if __name__ == '__main__':
    # 参数配置（命令行接口，PATH_VID 与 TAG_TYPE 必填，其余为可选参数）
    ARG_PARSER = argparse.ArgumentParser(
        description="从视频中检测 AprilTag 并输出 .TAGS 文件"
    )
    ARG_PARSER.add_argument(
        "--PATH_VID", required=True,
        help="输入视频路径（必填）"
    )
    ARG_PARSER.add_argument(
        "--TAG_TYPE", required=True, choices=["tag25h9", "tag36h11"],
        help="标签类型（必填）：tag25h9 或 tag36h11"
    )
    ARG_PARSER.add_argument(
        "--ADAPT_IDX", type=int, default=0,
        help="wgpu 适配器索引（默认：0，即上方列举结果中的第一个）"
    )
    ARG_PARSER.add_argument(
        "--NUM_STAG_LAYERS", type=int, default=16,
        help="暂存缓冲的层数（默认：16）"
    )
    ARG_PARSER.add_argument(
        "--NUM_DEC_WORKERS", type=int, default=8,
        help="视频解码线程数（默认：8）"
    )
    ARG_PARSER.add_argument(
        "--NUM_STAG_SLOTS", type=int, default=4,
        help="暂存槽位数（默认：4）"
    )
    ARG_PARSER.add_argument(
        "--NUM_MAX_TAGS", type=int, default=2520000,
        help="标签结果最大容量（默认：2520000，即 10min、120fps、35tag/帧）"
    )
    ARG_PARSER.add_argument(
        "--IS_FLIPLR", action="store_true",
        help="启用水平镜像（默认：关闭）；若启用去畸变，是否镜像由CALIB_CONF决定，覆盖此项设置"
    )
    # 注意，镜像设置只能使角点坐标恢复正常，还需要手动处理内参（假设镜像相机按原样标定）。
    ARG_PARSER.add_argument(
        "--PATH_CALIB_CONF", type=str, default="",
        help="标定参数JSON路径，用于去畸变（默认：空字符串，即不去畸变）"
    )
    ARGS = ARG_PARSER.parse_args()
    
    ADAPT_IDX = ARGS.ADAPT_IDX
    NUM_STAG_LAYERS = ARGS.NUM_STAG_LAYERS
    NUM_DEC_WORKERS = ARGS.NUM_DEC_WORKERS
    NUM_STAG_SLOTS = ARGS.NUM_STAG_SLOTS
    NUM_MAX_TAGS = ARGS.NUM_MAX_TAGS
    TAG_TYPE = ARGS.TAG_TYPE
    IS_FLIPLR = ARGS.IS_FLIPLR
    PATH_VID = ARGS.PATH_VID
    PATH_CALIB_CONF = ARGS.PATH_CALIB_CONF
    DIR_WGSL = os.path.dirname(os.path.abspath(__file__)) + "/WGSL"

    # 校验数值
    if NUM_STAG_LAYERS % 4 > 0:
        raise ValueError("[MAIN] NUM_STAG_LAYERS必须是4的倍数")
    
    # 初始化
    adapters = wgpu.gpu.enumerate_adapters_sync()

    print("可用适配器：")
    for i, a in enumerate(adapters):
        print(f"[{i}] {a.summary}")
        # 更详细信息：
        print(a.info)
    device = adapters[ADAPT_IDX].request_device_sync()
    
    W, H = HELPER.GET_WH(PATH_VID)
    LINESIZE = HELPER.ALIGN_BYTE_256(W)
    
    SHARE_CONF.INIT(device, W, H, NUM_STAG_LAYERS, NUM_MAX_TAGS, DIR_WGSL, IS_FLIPLR)
    CONF = SHARE_CONF.CONF
    
    # 初始化解码模块
    (
        STAG_BUFS, TEX_STAG,
        TASK_GPU_UPLOAD, TASK_GPU_RECYCLE
        
    ) = VID_DEC.INIT_THREAD(
        device, PATH_VID, W, H, LINESIZE,
        NUM_STAG_LAYERS, NUM_DEC_WORKERS, NUM_STAG_SLOTS
    )
    
    # 初始化wgpu资源
    # PIPE_0
    (
        PIPES_0, BGS_0,
        IS_UNDIST,
        TEX_TILE2x2,
        TEX_PACKS,
        TEX_UNDIST,
        SMP
        
    ) = CONF_UNDIST_AND_THR.INIT(
        device,
        TEX_STAG,
        PATH_CALIB_CONF
    )
    
    # BKE
    (
        PIPES_BKE, BGS_BKE,
        BUF_BBOX_META,
        BUF_BBOX_SLOTS,
        VIEW_SLOT_2_BBOX,
        VIEW_SCAN_TASKS
        
    ) = CONF_BKE_CCL.INIT(
        device,
        TEX_TILE2x2,
        TEX_PACKS
    )
    
    
    # SCAN
    (
        BGS_SCAN, BGS_OFFSET,
        BGS_TASKMGR,
        PIPES_PREFIX,
        BUF_PREFIX
        
    ) = CONF_PREFIX_XY.INIT(
        device,
        VIEW_SCAN_TASKS,
        BUF_BBOX_SLOTS,
        VIEW_SLOT_2_BBOX,
        BUF_BBOX_META
    )
    
    # PEAK
    (
        PIPES_PEAK, BGS_PEAK,
        BUF_TOP10_CAND
        
    ) = CONF_GEN_CAND_CORNER.INIT(
        device,
        VIEW_SLOT_2_BBOX,
        BUF_BBOX_META,
        BUF_PREFIX
    )
    
    # FIT
    PIPE_FIT, BG_FIT = CONF_MAX_QUAD.INIT(
        device,
        BUF_BBOX_META,
        BUF_PREFIX,
        BUF_TOP10_CAND
    )
    
    # TAG
    PIPE_TAG, BG_TAG = CONF_TAG_DETECT.INIT(
        device,
        TAG_TYPE,
        BUF_BBOX_META,
        TEX_UNDIST,
        SMP
    )
    
    # REFINE
    PIPES_REFINE, BGS_REFINE = CONF_REFINE_EDGES.INIT(
        device,
        BUF_BBOX_META,
        TEX_UNDIST,
        SMP
    )
    
    # SAVE
    (
        PIPE_SAVE,
        BG_SAVE,
        BUF_DETECTED_TAGS
        
    ) = CONF_SAVE_TAGS.INIT(
        device,
        BUF_BBOX_META
    )
    
    # # debug QUAD
    # with open(CONF.DIR_WGSL + "/DEBUG_SHOW_QUAD.wgsl", "r", encoding="utf-8") as f:
        # TEST_CODE = f.read()
    
    # TEST_MOD = device.create_shader_module(code=TEST_CODE)
    
    # TEST_BINDS = {
        # 0: {"buffer": CONF.BUF_PARAMS, "offset": 0, "size": CONF.BUF_PARAMS.size},
        # 1: {"buffer": CONF.BUF_CT, "offset": CONF.BASE_CT_BBOX, "size": 4},
        # 2: {"buffer": BUF_BBOX_META, "offset": 0, "size": BUF_BBOX_META.size},
        # 3: {"buffer": CONF.BUF_DEBUG, "offset": 0, "size": CONF.BUF_DEBUG.size},
    # }
    
    # TEST_CONF = {
        # "SHOW": [0, 1, 2, 3]
    # }
    
    # PIPES_TEST, BGS_TEST = HELPER.AUTO_PIPES(device, TEST_MOD, TEST_BINDS, TEST_CONF)
    
    # # debug PEAK
    # with open(CONF.DIR_WGSL + "/DEBUG_SHOW_PEAK.wgsl", "r", encoding="utf-8") as f:
        # TEST_CODE = f.read()
    
    # TEST_MOD = device.create_shader_module(code=TEST_CODE)
    
    # TEST_BINDS = {
        # 0: {"buffer": CONF.BUF_PARAMS, "offset": 0, "size": CONF.BUF_PARAMS.size},
        # 1: {"buffer": CONF.BUF_CT, "offset": CONF.BASE_CT_SLOTS, "size": 4},
        # 2: {"buffer": FREE_BBOX_CAND, "offset": VIEW_SLOT_2_BBOX[0], "size": VIEW_SLOT_2_BBOX[1]},
        # 3: {"buffer": BUF_BBOX_META, "offset": 0, "size": BUF_BBOX_META.size},
        
        # 5: {"buffer": FREE_BBOX_CAND, "offset": VIEW_PREFIX[0], "size": VIEW_PREFIX[1]},
        # 7: {"buffer": CONF.BUF_DEBUG, "offset": 0, "size": CONF.BUF_DEBUG.size},
        # 8: {"buffer": FREE_BBOX_CAND, "offset": CONF.VIEW_CORNER_DEBUG[0], "size": CONF.VIEW_CORNER_DEBUG[1]}
    # }
    
    # TEST_CONF = {
        # "SHOW": [0, 1, 2, 3, 5, 7, 8]
    # }
    
    # PIPES_TEST, BGS_TEST = HELPER.AUTO_PIPES(device, TEST_MOD, TEST_BINDS, TEST_CONF)
    
    # DEBUG_LAYER = 0 # 叠加灰度背景所用的层，必须与DEBUG_SHOW_QUAD.wgsl中的过滤条件(LAYER != 0u)一致
    # 循环开始
    TIME_START = time.perf_counter()
    while True:
        STAG_ID = TASK_GPU_UPLOAD.get()
        if STAG_ID is None:
            break
        
        STAG_BUF = STAG_BUFS[STAG_ID][0]
        
        # # 用于叠加角点结果的灰度背景，注意layer要与DEBUG_SHOW kernel中相同
        # # 每层为 H 行、行步长 LINESIZE 字节（行尾有对齐填充），行内仅前 W 字节有效
        # # 注意：这里取的是原始灰度帧，若启用去畸变(PATH_UNDIST_CONF)，角点位于去畸变坐标，
        # # 需改为回读TEX_UNDIST才能与背景完全对齐
        # DEBUG_STAG_IMG = np.frombuffer(
            # device.queue.read_buffer(
                # STAG_BUF,
                # buffer_offset=DEBUG_LAYER * H * LINESIZE,
                # size=H * LINESIZE
            # ),
            # dtype=np.uint8
        # ).reshape(H, LINESIZE)[:, :W]
        
        # if IS_FLIPLR:
            # # 打包/去畸变阶段做过水平镜像，灰度背景同样镜像后才能与角点对齐
            # DEBUG_STAG_IMG = DEBUG_STAG_IMG[:, ::-1]
        
        # DEBUG_STAG_IMG = np.ascontiguousarray(DEBUG_STAG_IMG)
        
        
        ENC = device.create_command_encoder()
        
        # buffer转纹理
        ENC.copy_buffer_to_texture(
            {
                "buffer": STAG_BUF,
                "offset": 0,
                "bytes_per_row": LINESIZE,
                "rows_per_image": H,
            },
            {
                "texture": TEX_STAG,
                "mip_level": 0,
                "origin": (0, 0, 0),
            },
            (W, H, NUM_STAG_LAYERS),
        )
        
        # 清零辅助buffer
        # ENC.clear_buffer(CONF.BUF_DEBUG)
        ENC.clear_buffer(CONF.BUF_CT)
        ENC.clear_buffer(BUF_BBOX_SLOTS)
        
        # 计算着色器开始
        PASS = ENC.begin_compute_pass()
        
        # 去畸变管线
        if IS_UNDIST:
            PASS.set_pipeline(PIPES_0["PACK_UNDIST"])
            PASS.set_bind_group(0, BGS_0["PACK_UNDIST"])
            PASS.dispatch_workgroups(*CONF.WG_WH)
            
            PASS.set_pipeline(PIPES_0["UNDIST"])
            PASS.set_bind_group(0, BGS_0["UNDIST"])
            PASS.dispatch_workgroups(*CONF.WG_WH)
        
        else:
            PASS.set_pipeline(PIPES_0["PACK_BYPASS"])
            PASS.set_bind_group(0, BGS_0["PACK_BYPASS"])
            PASS.dispatch_workgroups(*CONF.WG_WH)
        
        PASS.set_pipeline(PIPES_0["MINMAX_4x4"])
        PASS.set_bind_group(0, BGS_0["MINMAX_4x4"])
        PASS.dispatch_workgroups(*CONF.WG_MINMAX)
        
        PASS.set_pipeline(PIPES_0["PACK_U32"])
        PASS.set_bind_group(0, BGS_0["PACK_U32"])
        PASS.dispatch_workgroups(*CONF.WG_PACK)
        
        # 连通域管线
        PASS.set_pipeline(PIPES_BKE["INIT_LABEL"])
        PASS.set_bind_group(0, BGS_BKE["INIT_LABEL"])
        PASS.dispatch_workgroups(*CONF.WG_PACK)
        
        PASS.set_pipeline(PIPES_BKE["COMPRESSION"])
        PASS.set_bind_group(0, BGS_BKE["COMPRESSION"])
        PASS.dispatch_workgroups(*CONF.WG_TILE2x2_STAG)
        
        PASS.set_pipeline(PIPES_BKE["MERGE"])
        PASS.set_bind_group(0, BGS_BKE["MERGE"])
        PASS.dispatch_workgroups(*CONF.WG_TILE2x2_STAG)
        
        PASS.set_pipeline(PIPES_BKE["COMPRESSION"])
        PASS.set_bind_group(0, BGS_BKE["COMPRESSION"])
        PASS.dispatch_workgroups(*CONF.WG_TILE2x2_STAG)
        
        PASS.set_pipeline(PIPES_BKE["ALLOC_BBOX"])
        PASS.set_bind_group(0, BGS_BKE["ALLOC_BBOX"])
        PASS.dispatch_workgroups(*CONF.WG_TILE2x2_STAG)
        
        PASS.set_pipeline(PIPES_BKE["COORD_EXTREME"])
        PASS.set_bind_group(0, BGS_BKE["COORD_EXTREME"])
        PASS.dispatch_workgroups(*CONF.WG_TILE2x2_RGBA)
        
        PASS.set_pipeline(PIPES_BKE["ALLOC_SLOTS"])
        PASS.set_bind_group(0, BGS_BKE["ALLOC_SLOTS"])
        PASS.dispatch_workgroups_indirect(CONF.BUF_DISPATCH_C, 0)
        
        PASS.set_pipeline(PIPES_BKE["ENVELOPE"])
        PASS.set_bind_group(0, BGS_BKE["ENVELOPE"])
        PASS.dispatch_workgroups(*CONF.WG_TILE2x2_RGBA)
        
        # 前缀和管线
        PASS.set_pipeline(PIPES_PREFIX["SCAN_LEVEL_0"])
        PASS.set_bind_group(0, BGS_SCAN[0])
        PASS.dispatch_workgroups_indirect(CONF.BUF_DISPATCH_B, 0)
        
        # SCAN
        for i in range(1, CONF.NUM_SCAN_LV):
            PASS.set_pipeline(PIPES_PREFIX["SCAN_TASKMGR"])
            PASS.set_bind_group(0, BGS_TASKMGR["SCAN_TASKMGR"])
            PASS.dispatch_workgroups(1)
            
            PASS.set_pipeline(PIPES_PREFIX["SCAN_LEVEL_K"])
            PASS.set_bind_group(0, BGS_SCAN[i])
            PASS.dispatch_workgroups_indirect(CONF.BUF_DISPATCH_B, 0)
        
        # OFFSET
        for i in range(CONF.NUM_SCAN_LV - 1, 0, -1):
            PASS.set_pipeline(PIPES_PREFIX["OFFSET_TASKMGR"])
            PASS.set_bind_group(0, BGS_TASKMGR["OFFSET_TASKMGR"])
            PASS.dispatch_workgroups(1)
            
            PASS.set_pipeline(PIPES_PREFIX["OFFSET_LEVEL_K"])
            PASS.set_bind_group(0, BGS_OFFSET[i])
            PASS.dispatch_workgroups_indirect(CONF.BUF_DISPATCH_B, 0)
        
        PASS.set_pipeline(PIPES_PREFIX["OFFSET_TASKMGR"])
        PASS.set_bind_group(0, BGS_TASKMGR["OFFSET_TASKMGR"])
        PASS.dispatch_workgroups(1)
        
        PASS.set_pipeline(PIPES_PREFIX["OFFSET_LEVEL_0"])
        PASS.set_bind_group(0, BGS_OFFSET[0])
        PASS.dispatch_workgroups_indirect(CONF.BUF_DISPATCH_B, 0)
        
        # PEAK
        PASS.set_pipeline(PIPES_PEAK["INIT_CAND_BUF"])
        PASS.set_bind_group(0, BGS_PEAK["INIT_CAND_BUF"])
        PASS.dispatch_workgroups_indirect(CONF.BUF_DISPATCH_C, 0)
        
        PASS.set_pipeline(PIPES_PEAK["DETECT_CORNER"])
        PASS.set_bind_group(0, BGS_PEAK["DETECT_CORNER"])
        PASS.dispatch_workgroups_indirect(CONF.BUF_DISPATCH_A, 0)
        
        PASS.set_pipeline(PIPES_PEAK["BITONIC_SORT"])
        PASS.set_bind_group(0, BGS_PEAK["BITONIC_SORT"])
        PASS.dispatch_workgroups_indirect(CONF.BUF_DISPATCH_B, 0)
        
        # FIT
        PASS.set_pipeline(PIPE_FIT)
        PASS.set_bind_group(0, BG_FIT)
        PASS.dispatch_workgroups_indirect(CONF.BUF_DISPATCH_B, 0)
        
        # TAG
        PASS.set_pipeline(PIPE_TAG)
        PASS.set_bind_group(0, BG_TAG)
        PASS.dispatch_workgroups_indirect(CONF.BUF_DISPATCH_B, 0)
        
        # REFINE
        PASS.set_pipeline(PIPES_REFINE["REFINE_EDGES"])
        PASS.set_bind_group(0, BGS_REFINE["REFINE_EDGES"])
        PASS.dispatch_workgroups_indirect(CONF.BUF_DISPATCH_A, 0)
        
        PASS.set_pipeline(PIPES_REFINE["INTERSECT_EDGES"])
        PASS.set_bind_group(0, BGS_REFINE["INTERSECT_EDGES"])
        PASS.dispatch_workgroups_indirect(CONF.BUF_DISPATCH_C, 0)
        
        # SAVE
        PASS.set_pipeline(PIPE_SAVE)
        PASS.set_bind_group(0, BG_SAVE)
        PASS.dispatch_workgroups_indirect(CONF.BUF_DISPATCH_C, 0)
        
        # # debug
        # PASS.set_pipeline(PIPES_TEST["SHOW"])
        # PASS.set_bind_group(0, BGS_TEST["SHOW"])
        # PASS.dispatch_workgroups_indirect(CONF.BUF_DISPATCH_A, 0)
        
        # 提交
        PASS.end()
        device.queue.submit([ENC.finish()])
        
        # 回收资源
        PROMISE = STAG_BUF.map_async(wgpu.MapMode.WRITE)
        TASK_GPU_RECYCLE.put((STAG_ID, PROMISE))
        
        
        
        
        
        
        #调试
        # # 角点可视化
        # GPUBUF_DEBUG = device.queue.read_buffer(CONF.BUF_DEBUG)
        # IMG = np.frombuffer(GPUBUF_DEBUG, dtype=np.uint32).reshape(CONF.H, CONF.W, 4)
        # # 回传的角点图（BGR）
        # CORNER = cv2.cvtColor(IMG.astype(np.uint8), cv2.COLOR_RGBA2BGR)
        
        # # 灰度图像叠加到角点图：BUF_DEBUG已清零，alpha非0的像素即DEBUG_SHOW写入的角点
        # CANVAS = cv2.cvtColor(DEBUG_STAG_IMG, cv2.COLOR_GRAY2BGR)
        # MASK_CORNER = IMG[:, :, 3] != 0
        # CANVAS[MASK_CORNER] = CORNER[MASK_CORNER]
        
        # cv2.imshow("", CANVAS)
        # cv2.waitKey(0)
        
        
        # 自实现阈值可视化
        # PACK = np.frombuffer(GPUBUF_DEBUG, dtype=np.uint32).reshape(CONF.TILE8x4_H, CONF.TILE8x4_W)
        # BITS = (PACK[:, :, None] >> np.arange(32, dtype=np.uint32)) & 1
        # BLKS = BITS.reshape((CONF.TILE8x4_H, CONF.TILE8x4_W, 4, 8))
        # IMG = BLKS.transpose(0, 2, 1, 3).reshape((CONF.TILE8x4_H * 4, CONF.TILE8x4_W * 8)) * 255
        # cv2.imshow("", IMG[:CONF.H, :CONF.W].astype(np.uint8))
        # cv2.waitKey(0)
        
    
    device.queue.on_submitted_work_done_sync()
    
    print("[MAIN] Done. Time Elapsed:", time.perf_counter()-TIME_START)
    
    # 输出数据
    T_TAG = np.dtype([
        ('PAK_IDX', '<u4'),
        ('TAG_ID',  '<u4'),
        ('CORNERS', '<f4', (4, 2))
    ])
    
    CT_TAGS = int.from_bytes(
        device.queue.read_buffer(CONF.BUF_CT_SAVE, buffer_offset=CONF.BASE_CT_DETECTED_TAG, size=4),
        "little",
        signed=False
    )
    print("[MAIN] CT_TAGS", CT_TAGS)

    if CT_TAGS > CONF.NUM_MAX_TAGS:
        CT_TAGS = CONF.NUM_MAX_TAGS
        print("[MAIN] clamp to NUM_MAX_TAGS", CT_TAGS)
    
    if CT_TAGS:
        GPUBUF_TAGS = device.queue.read_buffer(BUF_DETECTED_TAGS, 0, CT_TAGS * 40)
        TAGS = np.frombuffer(GPUBUF_TAGS, dtype=T_TAG)
        TAGS.sort(order="PAK_IDX")
        
        OUT_DIR = os.path.dirname(os.path.abspath(PATH_VID))
        CAM_NAME = os.path.splitext(os.path.basename(PATH_VID))[0]
        OUT_PATH = f'{OUT_DIR}/{CAM_NAME}.{TAG_TYPE}.TAGS'
        MAGIC = 2509 if TAG_TYPE == "tag25h9" else 3611
        with open(OUT_PATH, "wb") as f:
            f.write(struct.pack('<IIII', MAGIC, CT_TAGS, W, H))
            f.write(TAGS)
    
        print(OUT_PATH)
    