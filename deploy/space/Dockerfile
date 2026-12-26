# Hugging Face Docker Space running the Streamlit app (HF retired the Streamlit SDK type).
FROM python:3.12-slim

# libgomp1: LightGBM's OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Spaces run containers as uid 1000; the app writes data/, reports/ and predictions/ under its home
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# dependencies first so code-only updates reuse the cached layer
COPY --chown=user requirements.txt pyproject.toml README.md ./
COPY --chown=user src ./src
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .
EXPOSE 7860
CMD ["streamlit", "run", "streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
