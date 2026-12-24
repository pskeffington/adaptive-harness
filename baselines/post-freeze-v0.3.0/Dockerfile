FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src AH_CONFIG=/etc/adaptive-harness/harness.json AH_DB=/var/lib/adaptive-harness/harness.sqlite
RUN groupadd --gid 10001 harness && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin harness \
    && install -d -o 10001 -g 10001 -m 0700 /var/lib/adaptive-harness
WORKDIR /app
COPY src ./src
COPY LICENSE README.md ./
COPY deploy/k8s/harness.json /etc/adaptive-harness/harness.json
USER 10001:10001
VOLUME /var/lib/adaptive-harness
EXPOSE 8790
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8790/health', timeout=3)"]
ENTRYPOINT ["python", "-m", "adaptive_harness"]
CMD ["serve"]
