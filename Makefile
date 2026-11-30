.PHONY: setup doctor demo run test clean

setup:
	@echo "Setup target will be implemented in Phase 8."

doctor:
	@echo "Doctor target will be implemented in Phase 8."

demo:
	@echo "Demo target will be implemented in Phase 8."

run:
	@echo "Run target will be implemented in Phase 8."

test:
	.venv-inference/bin/python -m pytest tests/ -v

clean:
	@echo "Clean target will be implemented in Phase 8."
