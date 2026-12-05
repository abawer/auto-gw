FROM python:3.12-alpine
WORKDIR /app
COPY server.py .
USER 1000:1000
ENV PYTHONDONTWRITEBYTECODE=1
CMD ["python3", "server.py"]
