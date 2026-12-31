FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libxcb1 \
    && rm -rf /var/lib/apt/lists/*


WORKDIR /app

# Install dependencies
COPY requirements.lock.txt .
RUN pip install --no-cache-dir --default-timeout=120 --retries 10 -r requirements.lock.txt


# Copy backend source
COPY . .

EXPOSE 8000

CMD ["python", "start.py"]

