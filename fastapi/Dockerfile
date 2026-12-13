FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /usr/local/bin/uv

RUN useradd --create-home --user-group app && install -d -o app -g app /app /data
WORKDIR /app

COPY pyproject.toml uv.lock ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

COPY alembic.ini ./
COPY migrations ./migrations

ENV PATH="/app/.venv/bin:$PATH"
WORKDIR /data
USER app
EXPOSE 8000

CMD ["sh", "-c", "alembic -c /app/alembic.ini upgrade head && exec uvicorn face_service.main:app --host 0.0.0.0 --port 8000"]
