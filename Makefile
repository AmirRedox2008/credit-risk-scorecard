.PHONY: setup data pipeline smoke test app api

setup:
	pip install -r requirements.txt

data:
	python scripts/download_data.py

pipeline:
	python scripts/run_pipeline.py

smoke:
	python scripts/smoke_test.py

test:
	pytest tests/ -v

app:
	streamlit run app/dashboard.py

api:
	uvicorn api.main:app --reload --port 8000
