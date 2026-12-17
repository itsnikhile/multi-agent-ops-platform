FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pyproject.toml .
COPY src ./src
COPY data ./data
RUN pip install --no-cache-dir -e .
EXPOSE 8000
CMD ["uvicorn", "multi_agent_ops_platform.api:app", "--host", "0.0.0.0", "--port", "8000"]
