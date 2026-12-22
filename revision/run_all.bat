@echo off
rem Runs seeds 1 to 5 one after another (many hours). Safe to stop and start again.
for %%S in (1 2 3 4 5) do call revision\run_seed.bat %%S
python revision\07_aggregate.py