@echo off
REM Full pipeline: data -> neural networks -> spike reports -> evaluation -> app
python src\ingest.py || goto :err
python src\enrich.py || goto :err
python src\explain.py || goto :err
python src\evaluate.py || goto :err
python app.py
goto :eof
:err
echo Pipeline stopped - see the error above.
