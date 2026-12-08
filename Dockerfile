FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY core/ ./core/
COPY server.py ./server.py

ENV PORT=8787
EXPOSE 8787

CMD ["python", "server.py"]
