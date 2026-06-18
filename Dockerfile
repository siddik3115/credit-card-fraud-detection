# Dockerfile for Streamlit deployment
FROM python:3.11-slim

WORKDIR /app

# Install dependencies first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app source
COPY . .

EXPOSE 8501

# Streamlit needs to listen on 0.0.0.0 inside containers
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
