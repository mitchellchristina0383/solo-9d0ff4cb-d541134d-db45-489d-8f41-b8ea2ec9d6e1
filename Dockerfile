FROM python:3.11-slim

WORKDIR /app
COPY app/ ./app/

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

# 仅用标准库，无需 pip 安装
CMD ["python", "-m", "app.server"]
