@echo off
chcp 65001 >nul
set PYTHONUTF8=1
python ./CODE/MAIN.py ^
--PATH_VID "../../HI2_LONG.NUT" ^
--TAG_TYPE "tag25h9" ^
--PATH_CALIB_CONF "" ^
--ADAPT_IDX 0 ^
--NUM_STAG_LAYERS 16 ^
--NUM_DEC_WORKERS 8 ^
--NUM_STAG_SLOTS 4
pause