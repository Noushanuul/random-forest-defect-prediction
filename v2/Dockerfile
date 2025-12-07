FROM python:3.10-slim

WORKDIR /app

COPY requirements_v2.txt .
RUN pip install --no-cache-dir -r requirements_v2.txt

COPY model_v2.joblib .
COPY features_v2.txt .
COPY app_v2.py .

EXPOSE 5000

CMD ["python", "app_v2.py"]
