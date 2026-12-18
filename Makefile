.PHONY: install test evals run a2a ui docker lint
export LLM_MODE ?= offline

install:
	pip install -r requirements.txt

test:
	pytest

evals:
	python evals/run_evals.py

run:
	uvicorn loan_agent.api:app --reload --port 8001

a2a:
	uvicorn loan_agent.a2a_server:app --reload --port 9001

ui:
	streamlit run frontend/app.py

docker:
	docker compose up --build

lint:
	ruff check .
