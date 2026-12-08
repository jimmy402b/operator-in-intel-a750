@echo off
set "VS2022INSTALLDIR=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" > nul 2>&1
"C:\Users\JimmyLin\Documents\JimmyLin_Workspace_2026\eggs_cpu_proto\results\xpu\sycl\bin\panel6_quadrature.exe"
exit /b %ERRORLEVEL%
