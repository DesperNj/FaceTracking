@echo off

cmake --version

:: Check the exit code of the previous command
IF %ERRORLEVEL% NEQ 0 (
    echo CMake is not installed. Exiting...
    exit /b %ERRORLEVEL%
)

:: For x64 architecture use
set Architecture=x64

:: For x86 architecture use
:: set Architecture=Win32

set BuildFolder="cmake-build-vs-%Architecture%"
:: set BuildTarget="gShell"

:: Check if directory exists
if not exist "%BuildFolder%" (
    mkdir "%BuildFolder%"
)

cd "%BuildFolder%"

cmake .. -A %Architecture% 
:: cmake --build . --target %BuildTarget% -j15

pause
