# One image for the server and every hospital. Only the code is copied in;
# each container gets its data files from docker-compose.yml volumes.
# AI Disclosure: This file is AI generated. I did not think it'd be beneficial to manually write dockerfiles for this class
FROM python:3.13-slim
WORKDIR /app
RUN pip install --no-cache-dir numpy
COPY fed/ fed/
COPY models/ models/
ENV PYTHONUNBUFFERED=1
