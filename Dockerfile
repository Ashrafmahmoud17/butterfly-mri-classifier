FROM python:3.12-slim
WORKDIR /app
ENV HF_HOME=/tmp/hf-cache MPLCONFIGDIR=/tmp/mpl
COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY app.py .
COPY models ./models
COPY static ./static
EXPOSE 7860
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","7860"]
