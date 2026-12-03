FROM node:24-bookworm-slim AS frontend
WORKDIR /ui
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# Keep the workbench's Python 3.12 environment separate from the NumPy 1.x
# dependencies used by the evaluated legacy predictor.
FROM python:3.12-slim-bookworm AS workbench-runtime
WORKDIR /opt/workbench
RUN pip install --no-cache-dir uv==0.13.9
COPY pyproject.toml uv.lock ./
COPY workbench/ workbench/
RUN uv sync --frozen --no-dev --no-editable --python /usr/local/bin/python3.12
COPY --from=frontend /ui/dist web/dist

FROM python:3.11.12-slim-bookworm AS serving-model

WORKDIR /bundle
COPY deployment/ .
RUN python unpack_model.py /verified

FROM python:3.11.12-slim-bookworm

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl nginx \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY backend /app/backend
COPY src /app/src
COPY run.py .
COPY prepare_runtime.py .
COPY --from=serving-model /verified/rgcn_v2.pt /app/models/rgcn_v2.pt
COPY --from=serving-model /verified/pgexplainer.pt /app/models/pgexplainer.pt

# Prepare public source data during the build, so cold starts do not fetch
# and extract several GB before the HTTP worker can answer.
RUN ENABLE_PREDICTIONS=true REQUIRE_GRAPH_EXPLAINER=true python prepare_runtime.py \
    && rm -f dataset/ogbl_biokg/split/random/valid.pt \
             dataset/ogbl_biokg/split/random/test.pt

ENV FLASK_ENV=production

COPY --from=workbench-runtime /usr/local/bin/python3.12 /usr/local/bin/python3.12
COPY --from=workbench-runtime /usr/local/lib/libpython3.12.so.1.0 /usr/local/lib/
COPY --from=workbench-runtime /usr/local/lib/python3.12 /usr/local/lib/python3.12
COPY --from=workbench-runtime /opt/workbench /opt/workbench
COPY deployment/nginx.conf /etc/nginx/nginx.conf
COPY deployment/serve.py /app/deployment/serve.py
COPY deployment/verify_public.py /app/deployment/verify_public.py
RUN ldconfig \
    && useradd --create-home --uid 10001 workbench \
    && /opt/workbench/.venv/bin/python -c "import fastapi, psycopg, sqlalchemy; assert __import__('sys').version_info[:2] == (3, 12)" \
    && nginx -t
ARG APP_REVISION=development
ENV APP_REVISION=$APP_REVISION \
    WORKBENCH_DATABASE_URL=sqlite:////data/workbench/evidence.db \
    WORKBENCH_FRONTEND_DIR=/opt/workbench/web/dist \
    WORKBENCH_MAX_PARALLEL=2 \
    WORKBENCH_RETENTION_DAYS=30 \
    PYTHONUNBUFFERED=1

EXPOSE 8080

CMD ["python", "deployment/serve.py"]
