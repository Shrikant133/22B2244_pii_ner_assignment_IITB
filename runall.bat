@echo off
echo Starting training...
python src/train.py --model_name distilbert-base-uncased --train data/train.jsonl --dev data/dev.jsonl --out_dir out --batch_size 16 --epochs 5

echo Predicting on dev set...
python src/predict.py --model_dir out --input data/dev.jsonl --output out/dev_pred.json

echo Evaluating dev set...
python src/eval_span_f1.py --gold data/dev.jsonl --pred out/dev_pred.json

echo Predicting on stress set...
python src/predict.py --model_dir out --input data/stress.jsonl --output out/stress_pred.json

echo Evaluating stress set...
python src/eval_span_f1.py --gold data/stress.jsonl --pred out/stress_pred.json

echo Measuring latency...
python src/measure_latency.py --model_dir out --input data/dev.jsonl --runs 50

echo Done!
pause