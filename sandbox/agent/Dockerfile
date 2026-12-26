FROM python:3.11-slim
RUN useradd --uid 10001 --create-home runner
WORKDIR /work
COPY --chown=runner:runner pyproject.toml README.md ./
COPY --chown=runner:runner src ./src
RUN pip install --no-cache-dir .
USER runner
# The image stays up; experiments are started with `docker compose exec agent python -m agentsec.cli ...`
# Run experiments with: docker compose exec agent python -m agentsec.cli --model local
CMD ["sleep", "infinity"]
