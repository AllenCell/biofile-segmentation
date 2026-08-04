@echo off
REM ===========================================================================
REM  5_process_and_train.bat
REM  All-in-one: headless "bfs batch" over the chosen plates, then AUTO-kick-off
REM  label-free fine-tuning (nuclei + cell) once processing finishes.  You give
REM  the plate barcodes and the number of stacks to use for training + eval.
REM  Double-click to run.  (Use 3_batch_process + 4_train_labelfree to split it.)
REM
REM  The training recipe (recipe.md / run.sh) and the training report
REM  (model_selection.csv + per-candidate metrics + the seg-eval comparison to the
REM  FL segmentation ground truth) are always written.
REM ===========================================================================
setlocal

set "SRC=C:\dev\BFS2_main_source_aicsfiles\BFS"
if defined BFS_SRC_PATH set "SRC=%BFS_SRC_PATH%"
set "BFS=C:\dev\BFS2_2.26.1_3.14\BFS"
if defined BFS_INSTALL_PATH set "BFS=%BFS_INSTALL_PATH%"
set "PROJ_ROOT=%BFS%\project"
if defined BFS_LABELFREE_ROOT set "PROJ_ROOT=%BFS_LABELFREE_ROOT%"
set "ZOO=%BFS%\models\labelfree"
set "TRAIN_OUT=%BFS%\training"

REM  Beaker (cloud) settings - used only if you choose target=beaker below.
set "BEAKER_CLUSTER=ai2/jupiter-cirrascale-2"
set "BEAKER_BUDGET=ai2/bfs2"
set "BEAKER_WORKSPACE=ai2/bfs2"
REM  BFS_STAGES (not STAGES): a bare STAGES is generic enough that an unrelated
REM  value already in the environment would silently change the pipeline.
if not defined BFS_STAGES set "BFS_STAGES=preprocess,segment,features,track,plugins,postprocess"
set "STAGES=%BFS_STAGES%"

REM  ---- training knobs (defaults: 30 epochs / test_split 0.2 = production recipe) ----
set "N_EPOCHS=30"
set "SCOPE=per-barcode"
REM  Auto-detect GPUs: dual -> train nuclei+cell in PARALLEL (0,1); single -> SEQUENTIAL (0).
set "GPU_DEVICES=0"
for /f %%i in ('nvidia-smi -L 2^>nul ^| find /c "GPU"') do if %%i GEQ 2 set "GPU_DEVICES=0,1"

set "PY=%BFS%\.venv\Scripts\python.exe"
set "PATH=%BFS%\.venv\Scripts;%PATH%"

if not exist "%PY%" ( echo ERROR: Python not found at "%PY%" & pause & exit /b 1 )
if not exist "%SRC%\scripts\process_and_train.py" (
    echo ERROR: process_and_train.py not found under "%SRC%\scripts". Fix SRC at the top.
    pause & exit /b 1
)
if not exist "%ZOO%\Nikon_40x_WI_case1\nuclei\epoch_590.ckpt" (
    echo ERROR: base checkpoints not found under "%ZOO%".
    pause & exit /b 1
)

echo Project root - where the built plate folders live (batch outputs go here too).
set /p "PROJ_ROOT=  Project root [%PROJ_ROOT%]: "
set "PROJ_ROOT=%PROJ_ROOT:"=%"
echo.
echo Training output dir - rankings, recipes and reports are written here.
set /p "TRAIN_OUT=  Training output [%TRAIN_OUT%]: "
set "TRAIN_OUT=%TRAIN_OUT:"=%"
echo.

echo Which plates (barcodes) to process + train?  blank = every built plate.
echo Example: 3500008771,3500008806
set "BARCODES=all"
set /p "BARCODES=  Barcodes [all]: "
echo.
echo Which params to run with:  default (canonical) ^| no_batch_norm ^| batch_norm
set "PARAMS_VARIANT=no_batch_norm"
set /p "PARAMS_VARIANT=  Params [no_batch_norm]: "
echo.
echo Target:  local (GPU here) ^| beaker (cloud spec/submit; uses the beaker\ S3 filelist).
echo   (beaker processes only; train on Beaker separately via labelfree_train --target beaker)
set "TARGET=local"
set /p "TARGET=  Target [local]: "
set "BEAKER_ARG="
if /I "%TARGET%"=="beaker" set "BEAKER_ARG=--target beaker --beaker-cluster %BEAKER_CLUSTER% --beaker-budget %BEAKER_BUDGET% --beaker-workspace %BEAKER_WORKSPACE% --beaker-submit"

REM  Nest outputs by run-type so no_batch_norm / batch_norm runs don't overwrite each other.
set "RUN_TYPE=%PARAMS_VARIANT%"
if /I "%PARAMS_VARIANT%"=="default" set "RUN_TYPE=no_batch_norm"
set "RUNTYPE_ARG=--run-type %RUN_TYPE%"
if /I "%RUN_TYPE%"=="batch_norm" set "RUNTYPE_ARG=--run-type batch_norm --scaffold-from-run no_batch_norm"

echo.
echo Stacks (positions) per plate for training + eval.  Blank = all processed.
set "STACKS="
set /p "STACKS=  Stacks per plate [all]: "

echo.
echo Eval held-out fraction (ranking / seg-eval).  e.g. 0.2 = 1 of 5 held out.
set "TEST_SPLIT=0.2"
set /p "TEST_SPLIT=  Test split [%TEST_SPLIT%]: "

set "LIMIT_ARG="
if not "%STACKS%"=="" set "LIMIT_ARG=--limit-stacks %STACKS%"

REM  Detect the CP3 (Cellpose 3) denoise env so denoise doesn't need conda on PATH.
set "CP3_PY="
if exist "%BFS%\.venv-cp3\Scripts\python.exe" set "CP3_PY=%BFS%\.venv-cp3\Scripts\python.exe"
if "%CP3_PY%"=="" if exist "%USERPROFILE%\miniforge3\envs\bfs2-cp3\python.exe" set "CP3_PY=%USERPROFILE%\miniforge3\envs\bfs2-cp3\python.exe"
if "%CP3_PY%"=="" if exist "%USERPROFILE%\anaconda3\envs\bfs2-cp3\python.exe" set "CP3_PY=%USERPROFILE%\anaconda3\envs\bfs2-cp3\python.exe"
set "CP3_ARG="
if not "%CP3_PY%"=="" set "CP3_ARG=--cp3-python "%CP3_PY%""
if not "%CP3_PY%"=="" echo Using CP3 denoise python: %CP3_PY%

echo.
echo Optimize denoise contrast per-plate from float-stats (y) or use processing_parameters.csv as-is (N)?
set "OPT_CONTRAST=y"
set /p "OPT_CONTRAST=  Optimize contrast [y]: "
set "OPT_ARG="
if /I "%OPT_CONTRAST%"=="y" set "OPT_ARG=--optimize-contrast"

set "OPT_SCOPE="
if /I "%OPT_CONTRAST%"=="y" set "OPT_SCOPE=plate"
if defined OPT_SCOPE (
    echo.
    echo Optimize-contrast scope: plate = one recast for the whole plate; position = per-position recast
    echo   written as per-row filelist columns ^(constant across each position's timepoints^).
)
if defined OPT_SCOPE set /p "OPT_SCOPE=  Optimize-contrast scope plate/position [plate]: "
if defined OPT_SCOPE set "OPT_ARG=%OPT_ARG% --optimize-contrast-scope %OPT_SCOPE%"

echo.
echo Stages to run (comma list). Valid: preprocess,segment,features,classify,track,plugins,postprocess
echo   classify needs a trained phenotype classifier; plugins run optional analysis plugins.
set /p "STAGES=  Stages [%STAGES%]: "

REM  When classify is selected, point the run at a trained classifier (blank clears it -> train new).
REM  Match classify as an exact comma token, tolerant of spaces around commas.
set "STAGES_NS=%STAGES: =%"
set "WANT_CLS="
echo ,%STAGES_NS%, | find /i ",classify," >nul && set "WANT_CLS=1"
set "CLASSIFIER_MODEL="
if defined WANT_CLS (
    echo.
    echo Classifier .pkl for the classify stage ^(blank = train a new model from annotations^).
    set /p "CLASSIFIER_MODEL=  Classifier model []: "
)
if defined CLASSIFIER_MODEL set "CLASSIFIER_MODEL=%CLASSIFIER_MODEL:"=%"
set "CLS_ARG="
if defined WANT_CLS set "CLS_ARG=--classifier-model "%CLASSIFIER_MODEL%""

echo.
echo Process + train plates=%BARCODES%  stacks=%STACKS%  epochs=%N_EPOCHS%  split=%TEST_SPLIT%  gpus=%GPU_DEVICES%
echo.
echo.
echo Extra training flags -- feature-parity passthrough to bfs train_labelfree_select.
echo   e.g. --cnr-gate --cnr-gate-min 5 --oversample-fraction 0.3 --class-fraction-rules "mitotic^>=1:0.3"
echo   loss sweep: --loss-candidates "l1,l1grad_boundary,l1grad_boundary+tversky" ^(per-candidate loss axis^)
set "TRAIN_EXTRA="
set /p "TRAIN_EXTRA=  Extra train flags []: "

"%PY%" "%SRC%\scripts\process_and_train.py" --project-root "%PROJ_ROOT%" --barcodes "%BARCODES%" --variant windows --params-variant %PARAMS_VARIANT% %RUNTYPE_ARG% --stages "%STAGES%" --gpu %LIMIT_ARG% %CP3_ARG% %CLS_ARG% %OPT_ARG% %BEAKER_ARG% --train --init-nuclei "%ZOO%\Nikon_40x_WI_case1\nuclei\epoch_590.ckpt" --init-cell "%ZOO%\Nikon_40x_WI_case1\cell\epoch_707.ckpt" --compartments "nuclei,cell" --scope %SCOPE% --n-epochs %N_EPOCHS% --test-split %TEST_SPLIT% --training-output "%TRAIN_OUT%" --gpu-devices "%GPU_DEVICES%" %TRAIN_EXTRA%
if errorlevel 1 ( echo. & echo Process/train reported failures ^(see above^). & pause & exit /b 1 )

echo.
echo Done. Recipes + training report + seg-eval under:
echo    %TRAIN_OUT%\training\^<model^>_selection\model_selection.csv
echo Each run folder is self-contained: filelist in paths_csv\file_list.csv, params in
echo    configs\processing_parameters.csv ^(so it reloads in the GUI and re-runs headless^).
pause
