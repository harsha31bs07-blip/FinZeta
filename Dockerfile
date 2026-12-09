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
EXPOSE 7860
CMD ["python", "-m", "desk", "serve", "--data", "data"]
