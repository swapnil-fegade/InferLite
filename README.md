Environment
```conda activate inferlite```

Benchmarking 
```python src/benchmark.py --model pytorch```
```python src/benchmark.py --model fp32```
```python src/benchmark.py --model int8```

# To run the engine independently
```python -m src.engine```

# Run from the InferLite project root:
```python -m uvicorn api.main:app --host 127.0.0.1 --port 8000```

# DashBoard
```python -m streamlit run dashboard/app.py```