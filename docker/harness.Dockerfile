# CONTROL PLANE. Runs inspect_ai and grader code.
#
# §10 security posture: every candidate eval framework executes arbitrary Python
# or JS graders and custom providers -- ARBITRARY CODE EXECUTION IS THE DEFAULT
# POSTURE. This image therefore holds only the EVAL virtual key, never provider
# keys, runs unprivileged, and publishes no ports.
FROM python:3.13-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY requirements-harness.txt .
RUN pip install --no-cache-dir -r requirements-harness.txt

COPY switchboard/ ./switchboard/
COPY vendor/ ./vendor/

RUN useradd -r -u 10002 harness && chown -R harness /app
USER harness

# Pre-flight only by default: prints what a sweep would cost and exits.
# Dispatch is opt-in and requires --limit (first slice: --limit 2 --k 3).
CMD ["python", "-m", "switchboard.harness.run", "--kind", "smoke"]
