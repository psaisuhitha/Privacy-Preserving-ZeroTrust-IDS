@echo off
rem Trains and evaluates A, B, C, D for ONE seed. Safe to run again: finished models are skipped.   Usage: revision\run_seed.bat 1
set S=%1
if "%S%"=="" (echo usage: revision\run_seed.bat SEED & exit /b 1)
set M=revision\models\seed%S%
set R=revision\results\seed%S%
if not exist %R% mkdir %R%
if not exist %M%\A\lnn_final.keras python revision\04_train_A_seed.py --seed %S% > %R%\log_A.txt 2>&1
python revision\06_evaluate_model.py --model %M%\A\lnn_final.keras --tag A --seed %S%
if not exist %M%\fl_noniid_B.keras python revision\05_federated_seed.py --seed %S% --mode fl --partition noniid --rounds 20 --tag _B > %R%\log_B.txt 2>&1
python revision\06_evaluate_model.py --model %M%\fl_noniid_B.keras --tag B --seed %S%
if not exist %M%\fl_noniid_C.keras python revision\05_federated_seed.py --seed %S% --mode fl --partition noniid --norm layer --no_dropout --rounds 20 --tag _C > %R%\log_C.txt 2>&1
python revision\06_evaluate_model.py --model %M%\fl_noniid_C.keras --tag C --seed %S%
if not exist %M%\fl_dp_noniid_D.keras python revision\05_federated_seed.py --seed %S% --mode fl_dp --partition noniid --sigma 1.0 --no_dropout --rounds 20 --tag _D > %R%\log_D.txt 2>&1
python revision\06_evaluate_model.py --model %M%\fl_dp_noniid_D.keras --tag D --seed %S%
echo seed %S% finished
