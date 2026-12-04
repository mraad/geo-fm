@echo off
rem Copy geo-fm arcpy scripts and cases to a local work folder, run run_all.py, copy csv/json back. Arg: name filter.
set W=%USERPROFILE%\geofm-work
robocopy \\Mac\Home\GWorkspace\geo-fm\arcpy %W%\arcpy *.py /NFL /NDL /NJH /NJS >nul
robocopy \\Mac\Home\GWorkspace\geo-fm\results\arcpy_cases %W%\cases *.csv /NFL /NDL /NJH /NJS >nul
"C:\Program Files\ArcGIS\Pro\bin\Python\envs\arcgispro-py3\python.exe" %W%\arcpy\run_all.py %W%\cases %W%\out %1
robocopy %W%\out \\Mac\Home\GWorkspace\geo-fm\results\arcpy *.csv *.json /S /XD work.gdb /NFL /NDL /NJH /NJS >nul
