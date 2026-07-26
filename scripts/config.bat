@echo off

rem Input image
set "IMAGE=images\demo_fruits.JPG"

rem SAM settings
set "SAM_MODE=raw"
set "USE_POST_PROCESS=--post-process"

rem Result mode used by CLIP indexing and Viewer
set "RESULT_MODE=raw_tree_refine"

exit /b 0
