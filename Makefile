.PHONY: install demo eval test api mcp notebook gifs

install:
	pip install -r requirements-dev.txt && pip install -e .

demo:
	python -m multi_agent_ops_platform.cli demo

eval:
	python -m multi_agent_ops_platform.cli eval

test:
	python -m pytest tests/ -q

api:
	uvicorn multi_agent_ops_platform.api:app --reload

mcp:
	python -m multi_agent_ops_platform.mcp_server

notebook:
	python scripts/build_notebook.py

gifs:
	python scripts/make_readme_gifs.py
