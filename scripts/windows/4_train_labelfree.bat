@echo off
REM ===========================================================================
REM  4_train_labelfree.bat
REM  Headless label-free training over the PROCESSED datasets under the project root.
REM  Trains BOTH compartments (nuclei + cell) from the Nikon_40x_WI_case1 base
REM  checkpoints, ranking each on its own held-out split.  Double-click to run.
REM
REM  Run AFTER you have processed the datasets (GUI tuning + run, or bfs batch),
REM  so each project has a configs\processing_parameters.csv.  Only such projects
REM  are trained.
REM ===========================================================================
setlocal enabledelayedexpansion

set "SRC=C:\dev\BFS2_main_source_aicsfiles\BFS"
set "BFS=C:\dev\BFS2_2.26.1_3.14\BFS"
if defined BFS_SRC_PATH set "SRC=%BFS_SRC_PATH%"
if defined BFS_INSTALL_PATH set "BFS=%BFS_INSTALL_PATH%"
set "PROJ_ROOT=%BFS%\project"
if defined BFS_LABELFREE_ROOT set "PROJ_ROOT=%BFS_LABELFREE_ROOT%"
REM  Default to the batch_norm run (train on the normalized data) if it exists, else no_batch_norm.
if exist "%PROJ_ROOT%\batch_norm" ( set "PROJ_ROOT=%PROJ_ROOT%\batch_norm" ) else ( if exist "%PROJ_ROOT%\no_batch_norm" set "PROJ_ROOT=%PROJ_ROOT%\no_batch_norm" )
set "ZOO=%BFS%\models\labelfree"
set "OUTPUT_DIR=%BFS%\training"

REM  --- tuning knobs (defaults: 30 epochs, batch_size 8, test_split 0.2 = production recipe; edit N_EPOCHS for a quick run) ---
set "N_EPOCHS=30"
set "TEST_SPLIT=0.2"
set "SCOPE=per-barcode"
REM  Auto-detect GPUs: dual -> train nuclei+cell in PARALLEL (0,1); single -> SEQUENTIAL (0).
set "GPU_DEVICES=0"
for /f %%i in ('nvidia-smi -L 2^>nul ^| find /c "GPU"') do if %%i GEQ 2 set "GPU_DEVICES=0,1"

set "PY=%BFS%\.venv\Scripts\python.exe"
REM  labelfree_train.py shells out to the `bfs` CLI; put the venv's Scripts dir on PATH
REM  the way 3_/5_ do (it also resolves `bfs` next to the interpreter as a fallback).
set "PATH=%BFS%\.venv\Scripts;%PATH%"

REM  Set BFS_NONINTERACTIVE=1 to suppress the pauses (exit codes unchanged) for unattended runs.
set "PAUSE=pause"
if defined BFS_NONINTERACTIVE set "PAUSE=rem"

if not exist "%PY%" ( echo ERROR: Python not found at "%PY%" & %PAUSE% & exit /b 1 )
if not exist "%SRC%\scripts\labelfree_train.py" (
    echo ERROR: labelfree_train.py not found under "%SRC%\scripts". Fix SRC at the top.
    %PAUSE% & exit /b 1
)
if not exist "%ZOO%\Nikon_40x_WI_case1\nuclei\epoch_590.ckpt" (
    echo ERROR: base checkpoints not found under "%ZOO%".
    %PAUSE% & exit /b 1
)
if not exist "%ZOO%\Nikon_40x_WI_case1\cell\epoch_707.ckpt" ( echo ERROR: cell base checkpoint not found under "%ZOO%". & %PAUSE% & exit /b 1 )

echo Project root - where the PROCESSED plate folders live.
set /p "PROJ_ROOT=  Project root [%PROJ_ROOT%]: "
set "PROJ_ROOT=%PROJ_ROOT:"=%"
echo.
echo Training output dir - rankings, recipes and reports are written here.
set /p "OUTPUT_DIR=  Training output [%OUTPUT_DIR%]: "
set "OUTPUT_DIR=%OUTPUT_DIR:"=%"
echo.
echo Which params to train on:  default (canonical) ^| no_batch_norm ^| batch_norm
set "PARAMS_VARIANT=default"
set /p "PARAMS_VARIANT=  Params [default]: "
echo.

REM  Build --projects "bc=dir,bc=dir" from every processed project (has configs\ params).
REM  Activate the chosen params variant onto the canonical CSV so training reads it.
set "PROJECTS="
for /d %%D in ("%PROJ_ROOT%\*") do (
    if exist "%%D\configs\processing_parameters.csv" (
        if /I not "%PARAMS_VARIANT%"=="default" (
            if exist "%%D\configs\processing_parameters_%PARAMS_VARIANT%.csv" (
                REM  This overwrites the canonical CSV; back it up first so a wrong
                REM  variant choice is recoverable (nothing else restores it). An
                REM  unchecked copy would let a failed backup through and the
                REM  overwrite below would be unrecoverable, so abort instead.
                REM  `if errorlevel N` and not a comparison against the ERRORLEVEL
                REM  variable: this sits inside a for /d ( ) block, where variables
                REM  are expanded once at parse time and would read stale.
                if not exist "%%D\configs\processing_parameters.canonical_backup.csv" (
                    copy /Y "%%D\configs\processing_parameters.csv" "%%D\configs\processing_parameters.canonical_backup.csv" >nul
                    if errorlevel 1 (
                        echo ERROR: could not back up "%%D\configs\processing_parameters.csv".
                        echo        Refusing to overwrite it with the %PARAMS_VARIANT% variant.
                        %PAUSE% & exit /b 1
                    )
                )
                copy /Y "%%D\configs\processing_parameters_%PARAMS_VARIANT%.csv" "%%D\configs\processing_parameters.csv" >nul
                if errorlevel 1 (
                    echo ERROR: could not activate the %PARAMS_VARIANT% variant for "%%D".
                    echo        The canonical CSV is preserved at processing_parameters.canonical_backup.csv
                    %PAUSE% & exit /b 1
                )
            )
        ) else (
            REM  "default" means the CANONICAL params, but a previous variant run
            REM  replaced processing_parameters.csv in place. Without restoring the
            REM  backup, a "default" run silently trains on whichever variant ran
            REM  last while the console reports "default".
            if exist "%%D\configs\processing_parameters.canonical_backup.csv" (
                copy /Y "%%D\configs\processing_parameters.canonical_backup.csv" "%%D\configs\processing_parameters.csv" >nul
                if errorlevel 1 (
                    echo ERROR: could not restore the canonical params for "%%D".
                    echo        Refusing to train on a stale variant labelled default.
                    %PAUSE% & exit /b 1
                )
            )
        )
        if defined PROJECTS (
            set "PROJECTS=!PROJECTS!,%%~nxD=%%D"
        ) else (
            set "PROJECTS=%%~nxD=%%D"
        )
    )
)
if not defined PROJECTS (
    echo No processed projects found under "%PROJ_ROOT%".
    echo Process the datasets first ^(GUI run or bfs batch^), then re-run this.
    %PAUSE% & exit /b 1
)

REM  Guard the --projects arg against the ~8191-char Windows command-line limit.
set "LEN=0"
:projlen
if not "!PROJECTS:~%LEN%,1!"=="" ( set /a LEN+=1 & goto :projlen )
if %LEN% GTR 7000 (
    echo ERROR: --projects argument too long (%LEN% chars) for the Windows command line. Train fewer barcodes per run. & %PAUSE% & exit /b 1
)

echo Training nuclei + cell over:
echo    !PROJECTS!
echo epochs=%N_EPOCHS%  test-split=%TEST_SPLIT%  scope=%SCOPE%  gpus=%GPU_DEVICES%
echo.
echo.
echo Extra training flags -- feature-parity passthrough to bfs train_labelfree_select.
echo   e.g. --cnr-gate --cnr-gate-min 5 --oversample-fraction 0.3 --class-fraction-rules "mitotic^>=1:0.3"
echo   loss sweep: --loss-candidates "l1,l1grad_boundary,l1grad_boundary+tversky" ^(per-candidate loss axis^)
set "TRAIN_EXTRA="
set /p "TRAIN_EXTRA=  Extra train flags []: "

"%PY%" "%SRC%\scripts\labelfree_train.py" --projects "!PROJECTS!" --init-nuclei "%ZOO%\Nikon_40x_WI_case1\nuclei\epoch_590.ckpt" --init-cell "%ZOO%\Nikon_40x_WI_case1\cell\epoch_707.ckpt" --compartments "nuclei,cell" --scope %SCOPE% --n-epochs %N_EPOCHS% --test-split %TEST_SPLIT% --output-dir "%OUTPUT_DIR%" --gpu-devices "%GPU_DEVICES%" %TRAIN_EXTRA%
if errorlevel 1 ( echo. & echo Training failed ^(see above^). & %PAUSE% & exit /b 1 )

echo.
echo Done. Rankings + reproducible recipes under:
echo    %OUTPUT_DIR%\training\^<model^>_selection\model_selection.csv
%PAUSE%
