FROM python:3.10-slim

WORKDIR /app

COPY requirements_v1.txt .
RUN pip install --no-cache-dir -r requirements_v1.txt

COPY model_v1.joblib .
COPY features_v1.txt .
COPY app_v1.py .

EXPOSE 5000

CMD ["python", "app_v1.py"]
