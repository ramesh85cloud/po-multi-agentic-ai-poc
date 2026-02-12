FROM python:3.13-slim

WORKDIR /app 

# install uv itself
RUN pip install uv

# copy dependency definitions
COPY pyproject.toml uv.lock* ./

# install deps into the system Python
RUN uv pip install --system --no-cache .

# copy source code
COPY . .

ENV PYTHONPATH=/app

EXPOSE 8000
CMD ["uvicorn", "agents.po_app:app", "--host", "0.0.0.0", "--port", "8000"]
