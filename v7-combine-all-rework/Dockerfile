# Container image for running the pipeline or the dashboard on any machine.
#
#   docker build -t stockai .
#   docker run --rm -it --env-file .env -v "%cd%/data:/app/data" -v "%cd%/outputs:/app/outputs" ^
#              -v "%cd%/models:/app/models" stockai python -m stockai all --config config/quick.yaml
#   docker run --rm -it --env-file .env -p 8501:8501 -v "%cd%/data:/app/data" ^
#              -v "%cd%/outputs:/app/outputs" -v "%cd%/models:/app/models" stockai
#
# (On Mac/Linux replace "%cd%" with "$(pwd)" and the ^ line breaks with \.)
# The .env file with the Alpaca keys is passed at run time and is never
# copied into the image.

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip \
 && pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

COPY config ./config
COPY stockai ./stockai
COPY app ./app
COPY .streamlit ./.streamlit
COPY tests ./tests
COPY pytest.ini ./

EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
