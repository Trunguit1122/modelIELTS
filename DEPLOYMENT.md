# 🚀 IELTS AI Scoring System - Docker Deployment Guide

Complete guide for deploying the IELTS AI Scoring API using Docker.

---

## Table of Contents

- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Deployment Methods](#deployment-methods)
- [Production Deployment](#production-deployment)
- [Troubleshooting](#troubleshooting)
- [Performance Tuning](#performance-tuning)

---

## Prerequisites

### Required
- Docker Engine 20.10+
- Docker Compose 2.0+
- 4GB+ RAM
- 10GB+ disk space

### Optional
- NVIDIA GPU + nvidia-docker (for faster inference)
- Domain name + SSL certificate (for production)

### Installation

**Ubuntu/WSL2:**
```bash
# Install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh

# Install Docker Compose
sudo apt-get install docker-compose-plugin

# Verify installation
docker --version
docker compose version
```

**Windows/Mac:**  
Download Docker Desktop: https://www.docker.com/products/docker-desktop

---

## Quick Start

## Method 1: Docker Compose (Recommended)

## Method 1: Docker Compose (Recommended)

**Best for:** Development and quick deployment

```bash
# Clone repository
git clone <your-repo-url>
cd ielts-ai-scoring

# Start services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

✅ API available at: **http://localhost:8000**  
📖 Documentation: **http://localhost:8000/docs**

---

## Method 2: Manual Docker Build

**Best for:** Custom configurations

### Build Image

```bash
docker build -t ielts-scoring-api:latest .
```

Build takes ~10-15 minutes depending on internet speed.

### Run Container

```bash
docker run -d \
  --name ielts-api \
  -p 8000:8000 \
  --memory="4g" \
  --restart unless-stopped \
  ielts-scoring-api:latest
```

### Container Management

```bash
# View logs
docker logs -f ielts-api

# Stop container
docker stop ielts-api

# Start container
docker start ielts-api

# Remove container
docker rm -f ielts-api

# Access container shell
docker exec -it ielts-api bash

# View resource usage
docker stats ielts-api
```

---

## Method 3: Export/Import for Offline Deployment

**Best for:** Deploying to machines without internet

### Export Image

```bash
# Build image first
docker build -t ielts-scoring-api:latest .

# Export to tar file (~3-4GB)
docker save -o ielts-api.tar ielts-scoring-api:latest

# Compress for transfer (optional)
gzip ielts-api.tar  # Creates ielts-api.tar.gz
```

### Import on Target Machine

```bash
# Copy ielts-api.tar to target machine

# Load image
docker load -i ielts-api.tar

# Run container
docker run -d \
  --name ielts-api \
  -p 8000:8000 \
  --memory="4g" \
  ielts-scoring-api:latest

# Verify
curl http://localhost:8000/health
```

---

## Method 4: Docker Hub Distribution

**Best for:** Public sharing or team collaboration

### Push to Docker Hub

```bash
# Login to Docker Hub
docker login

# Tag image
docker tag ielts-scoring-api:latest YOUR_USERNAME/ielts-scoring-api:latest
docker tag ielts-scoring-api:latest YOUR_USERNAME/ielts-scoring-api:v1.0.0

# Push to Docker Hub
docker push YOUR_USERNAME/ielts-scoring-api:latest
docker push YOUR_USERNAME/ielts-scoring-api:v1.0.0
```

### Pull and Run (Anyone)

```bash
# Pull image
docker pull YOUR_USERNAME/ielts-scoring-api:latest

# Run
docker run -d \
  -p 8000:8000 \
  --name ielts-api \
  YOUR_USERNAME/ielts-scoring-api:latest
```

---

## Production Deployment

### 1. Environment Configuration

Create `.env` file:

```bash
# .env
ENVIRONMENT=production
LOG_LEVEL=info
MAX_WORKERS=4
ENABLE_WHISPER=true
```

Update `docker-compose.yml`:

```yaml
services:
  ielts-api:
    build: .
    env_file:
      - .env
    ports:
      - "8000:8000"
    restart: always
    deploy:
      resources:
        limits:
          memory: 8G
          cpus: '4'
        reservations:
          memory: 4G
          cpus: '2'
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 40s
```

### 2. NGINX Reverse Proxy (SSL + Load Balancing)

**nginx.conf:**

```nginx
upstream ielts_api {
    server localhost:8000;
}

server {
    listen 80;
    server_name api.yourdomain.com;
    
    # Redirect to HTTPS
    return 301 https://$server_name$request_uri;
}

server {
    listen 443 ssl http2;
    server_name api.yourdomain.com;
    
    # SSL certificates
    ssl_certificate /etc/ssl/certs/cert.pem;
    ssl_certificate_key /etc/ssl/private/key.pem;
    
    # Security headers
    add_header X-Frame-Options "SAMEORIGIN" always;
    add_header X-Content-Type-Options "nosniff" always;
    add_header X-XSS-Protection "1; mode=block" always;
    
    # Proxy settings
    location / {
        proxy_pass http://ielts_api;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        
        # Timeouts for long-running requests
        proxy_read_timeout 300s;
        proxy_connect_timeout 75s;
    }
    
    # Increase upload size for audio files
    client_max_body_size 25M;
}
```

### 3. Docker Compose with NGINX

**docker-compose.prod.yml:**

```yaml
version: '3.8'

services:
  ielts-api:
    build: .
    container_name: ielts-api
    restart: always
    environment:
      - ENVIRONMENT=production
    deploy:
      resources:
        limits:
          memory: 8G
    networks:
      - app-network
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3

  nginx:
    image: nginx:alpine
    container_name: nginx-proxy
    restart: always
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf:ro
      - ./ssl:/etc/ssl:ro
    depends_on:
      - ielts-api
    networks:
      - app-network

networks:
  app-network:
    driver: bridge
```

Run:
```bash
docker-compose -f docker-compose.prod.yml up -d
```

### 4. GPU Support (CUDA)

For faster inference with NVIDIA GPUs:

**Dockerfile.gpu:**

```dockerfile
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

# Install Python
RUN apt-get update && apt-get install -y python3.11 python3-pip

# ... rest same as Dockerfile
```

**docker-compose.gpu.yml:**

```yaml
services:
  ielts-api:
    build:
      context: .
      dockerfile: Dockerfile.gpu
    runtime: nvidia
    environment:
      - NVIDIA_VISIBLE_DEVICES=all
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

---

## Deployment Methods

### Cloud Platforms

#### AWS ECS/Fargate

```bash
# Push to ECR
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <account>.dkr.ecr.us-east-1.amazonaws.com

docker tag ielts-scoring-api:latest <account>.dkr.ecr.us-east-1.amazonaws.com/ielts-api:latest
docker push <account>.dkr.ecr.us-east-1.amazonaws.com/ielts-api:latest
```

#### Google Cloud Run

```bash
# Build and push
gcloud builds submit --tag gcr.io/PROJECT_ID/ielts-api

# Deploy
gcloud run deploy ielts-api \
  --image gcr.io/PROJECT_ID/ielts-api \
  --platform managed \
  --region us-central1 \
  --memory 4Gi \
  --timeout 300
```

#### Azure Container Instances

```bash
az container create \
  --resource-group myResourceGroup \
  --name ielts-api \
  --image ielts-scoring-api:latest \
  --cpu 2 \
  --memory 4 \
  --ports 8000
```

---

## Troubleshooting

## Troubleshooting

### Common Issues

#### 1. Container won't start

```bash
# Check logs for errors
docker logs ielts-scoring-api

# Common causes:
# - Port 8000 already in use
# - Insufficient memory
# - Missing model files
```

**Solution:**
```bash
# Change port
docker run -d -p 8080:8000 ielts-scoring-api:latest

# Increase memory
docker run -d --memory="8g" -p 8000:8000 ielts-scoring-api:latest

# Verify models exist
docker exec ielts-api ls -lh /app/ielts-writing-v3-classification/
```

#### 2. Out of Memory (OOM)

```bash
# Check container memory usage
docker stats ielts-scoring-api
```

**Solution:**
```bash
# Increase memory limit in docker-compose.yml
deploy:
  resources:
    limits:
      memory: 8G

# Or disable Whisper to save memory
# Set ENABLE_WHISPER=false in app.py
```

#### 3. Models loading slow

Models take 30-60 seconds to load on first startup.

```bash
# Check loading progress
docker logs -f ielts-scoring-api

# Wait for this message:
# "✅ API ready! (Some models may be unavailable)"
```

#### 4. Permission denied errors

```bash
# Fix file permissions
sudo chown -R $(whoami):$(whoami) .

# Or run with sudo (not recommended)
sudo docker-compose up -d
```

#### 5. Network errors

```bash
# Check if container is running
docker ps -a

# Check network connectivity
docker exec ielts-api ping -c 3 google.com

# Restart Docker daemon
sudo systemctl restart docker
```

#### 6. API returns 500 errors

```bash
# Check detailed logs
docker logs ielts-scoring-api --tail 100

# Restart container
docker restart ielts-scoring-api
```

---

## Performance Tuning

### 1. Optimize Memory Usage

```yaml
# docker-compose.yml
services:
  ielts-api:
    environment:
      - TRANSFORMERS_CACHE=/tmp
      - HF_HOME=/tmp
    deploy:
      resources:
        limits:
          memory: 6G
        reservations:
          memory: 3G
```

### 2. Enable Multi-worker (CPU)

Update `app.py`:
```python
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        workers=4,  # Add multiple workers
        log_level="info"
    )
```

### 3. Use GPU for Inference

```dockerfile
# Use CUDA base image
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04
```

```yaml
# docker-compose.yml
services:
  ielts-api:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

### 4. Cache Model Loading

Models are loaded once on startup and cached in memory.

### 5. Monitor Performance

```bash
# Resource usage
docker stats ielts-scoring-api

# Response times
curl -w "@curl-format.txt" -o /dev/null -s http://localhost:8000/health

# Create curl-format.txt:
time_namelookup:  %{time_namelookup}\n
time_connect:  %{time_connect}\n
time_total:  %{time_total}\n
```

---

## Testing Deployment

### Health Check

```bash
curl http://localhost:8000/health
```

Expected output:
```json
{
  "status": "healthy",
  "device": "cpu",
  "models": {
    "writing": true,
    "speaking": true,
    "whisper": true
  }
}
```

### Load Testing

```bash
# Install Apache Bench
sudo apt-get install apache2-utils

# Simple load test (100 requests, 10 concurrent)
ab -n 100 -c 10 -H "Content-Type: application/json" \
  -p test_payload.json \
  http://localhost:8000/api/writing/score
```

---

## Monitoring & Logging

### View Logs

```bash
# Real-time logs
docker logs -f ielts-scoring-api

# Last 100 lines
docker logs --tail 100 ielts-scoring-api

# Logs since timestamp
docker logs --since 2024-12-06T10:00:00 ielts-scoring-api

# Export logs to file
docker logs ielts-scoring-api > api_logs.txt 2>&1
```

### Log Levels

Set in environment:
```yaml
environment:
  - LOG_LEVEL=info  # debug, info, warning, error
```

### Persistent Logs

```yaml
services:
  ielts-api:
    volumes:
      - ./logs:/app/logs
    logging:
      driver: "json-file"
      options:
        max-size: "10m"
        max-file: "3"
```

---

## Backup & Restore

### Backup Models

```bash
# Backup model directories
tar -czf models-backup-$(date +%Y%m%d).tar.gz \
  ielts-writing-v3-classification/ \
  speaking-cefr-roberta/
```

### Backup Container Data

```bash
# Export container
docker export ielts-api > ielts-api-backup.tar

# Create image from container
docker commit ielts-api ielts-api-backup:$(date +%Y%m%d)
docker save ielts-api-backup:$(date +%Y%m%d) > backup.tar
```

### Restore

```bash
# Restore models
tar -xzf models-backup-20241206.tar.gz

# Restore container
docker load < backup.tar
docker run -d -p 8000:8000 ielts-api-backup:20241206
```

---

## Security Best Practices

### 1. Use Non-root User

Add to Dockerfile:
```dockerfile
RUN useradd -m -u 1000 apiuser
USER apiuser
```

### 2. Limit Container Capabilities

```yaml
services:
  ielts-api:
    cap_drop:
      - ALL
    cap_add:
      - NET_BIND_SERVICE
    security_opt:
      - no-new-privileges:true
```

### 3. Use Secrets for API Keys

```yaml
services:
  ielts-api:
    secrets:
      - api_key

secrets:
  api_key:
    file: ./secrets/api_key.txt
```

### 4. Network Isolation

```yaml
networks:
  frontend:
    driver: bridge
  backend:
    driver: bridge
    internal: true  # No external access
```

---

## Cleanup

```bash
# Stop and remove containers
docker-compose down

# Remove container and volumes
docker-compose down -v

# Remove all unused containers/images
docker system prune -a

# Remove specific image
docker rmi ielts-scoring-api:latest

# Remove build cache
docker builder prune -a
```

---

## Additional Resources

- 📖 [Docker Documentation](https://docs.docker.com/)
- 🐳 [Docker Compose Reference](https://docs.docker.com/compose/)
- 🚀 [FastAPI Deployment](https://fastapi.tiangolo.com/deployment/)
- 🎯 [Project README](README.md)
- 📚 [Technical Docs](AI_MODEL_DOCUMENTATION.md)

---

**Questions?** Open an issue on GitHub!

Last updated: December 2025
