FROM python:3.11.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["sh", "-c", "until python -c 'import socket; socket.create_connection((\"kafka\", 9092), 5)' 2>/dev/null; do echo 'Waiting for Kafka broker...'; sleep 10; done; exec python main.py"]
