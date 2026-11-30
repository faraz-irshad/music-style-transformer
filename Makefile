VENV := .venv-inference
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
UVICORN := $(VENV)/bin/uvicorn

.PHONY: setup doctor demo run test clean

setup:
	@bash scripts/setup.sh

doctor:
	@bash scripts/doctor.sh

demo:
	@bash scripts/doctor.sh --quiet || true
	@echo "Starting API in demo mode..."
	@ACCOMPANIMENT_MODE=demo $(UVICORN) \
		accompaniment.interface.api.main:app \
		--host 127.0.0.1 --port 8000 &
	@sleep 2
	@echo "Starting web dev server..."
	@cd web && npm run dev -- --host 127.0.0.1 &
	@sleep 2
	@xdg-open http://127.0.0.1:5173 2>/dev/null || open http://127.0.0.1:5173 2>/dev/null || \
		echo "Open http://127.0.0.1:5173 in your browser."

run:
	@bash scripts/doctor.sh --quiet
	@echo "Starting API in real mode..."
	@ACCOMPANIMENT_MODE=real $(UVICORN) \
		accompaniment.interface.api.main:app \
		--host 127.0.0.1 --port 8000 &
	@sleep 2
	@echo "Starting web dev server..."
	@cd web && npm run dev -- --host 127.0.0.1 &
	@sleep 2
	@xdg-open http://127.0.0.1:5173 2>/dev/null || open http://127.0.0.1:5173 2>/dev/null || \
		echo "Open http://127.0.0.1:5173 in your browser."

test:
	PYTHONPATH=src $(PYTHON) -m pytest tests/ -v

clean:
	find . -type d -name __pycache__ -not -path './.venv-inference/*' | xargs rm -rf
	find . -type d -name '*.egg-info' -not -path './.venv-inference/*' | xargs rm -rf
	find . -name '*.pyc' -not -path './.venv-inference/*' -delete
