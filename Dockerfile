FROM python:3.12-slim
# Hugging Face Spaces runs the container as user 1000; Cloud Run accepts it too. The app writes its model cache
# (replay/) and quota state (~/.cache/finzeta) at run time, so the files belong to that user.
RUN useradd -m -u 1000 user
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user . .
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PORT=7860
# Precompute the two slow start-up steps (corpus screening, walk-forward fits) into the image; start-up reuses them.
ENV DESK_WARM_CACHE=/home/user/.warm
RUN DESK_LLM=replay DESK_OFFLINE=1 python -c "from desk.data import load; from desk.llm import LLM; from desk.pipeline import Desk; Desk(load('data'), LLM())"
EXPOSE 7860
CMD ["python", "-m", "desk", "serve", "--data", "data"]
