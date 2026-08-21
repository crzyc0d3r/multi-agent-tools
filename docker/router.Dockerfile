# DATA PLANE. Small, no eval frameworks, no arbitrary grader code -- this is the
# container that faces callers, and it must not be able to execute a grader.
FROM python:3.13-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY requirements-router.txt .
RUN pip install --no-cache-dir -r requirements-router.txt

COPY switchboard/ ./switchboard/

RUN useradd -r -u 10001 switchboard && chown -R switchboard /app
USER switchboard

EXPOSE 4000
CMD ["uvicorn", "switchboard.router.app:app", "--host", "0.0.0.0", "--port", "4000"]
