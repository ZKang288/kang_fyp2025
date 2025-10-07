@echo off
REM Change this path if your Anaconda is installed somewhere else
CALL "C:\Users\zhenk\anaconda3\Scripts\activate.bat" tbm-ml

REM Change directory to your project folder
cd /d "C:\Users\zhenk\OneDrive\Desktop\nus stuff\3. Year 3\Sem 2\CE4103 FYP\Kang dt_lining-main"

:menu
REM Ask user for inputs (press Enter to use Python defaults)
set /p epochs=Enter number of epochs (default from script if blank): 
set /p batch=Enter batch size: 
set /p lr=Enter learning rate: 
set /p exp=Enter experiment name: 
set /p hidden=Enter hidden layers list (e.g. [128,256,128,64,16]) (default from script if blank): 

REM Build command dynamically
set CMD=python "tbm_nn 7 Oct.py"
if not "%epochs%"=="" set CMD=%CMD% --epochs %epochs%
if not "%batch%"=="" set CMD=%CMD% --batch_size %batch%
if not "%lr%"=="" set CMD=%CMD% --lr %lr%
if not "%exp%"=="" set CMD=%CMD% --exp_name %exp%
if not "%hidden%"=="" set CMD=%CMD% --hidden_layers "%hidden%"

REM Run the script
%CMD%

REM Ask whether to rerun
set /p choice=Do you want to run another experiment? (y/n): 
if /I "%choice%"=="y" goto menu

echo Exiting...
pause