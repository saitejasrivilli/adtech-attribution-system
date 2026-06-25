================================================================================
MULTITOUCH ATTRIBUTION SYSTEM - PRODUCTION DEPLOYMENT GUIDE
================================================================================

🎯 OVERVIEW
This guide covers deploying the MultiTouch Attribution System in production
with PostgreSQL, Docker, and Kubernetes.

================================================================================
📋 PREREQUISITES
================================================================================

- Docker & Docker Compose
- Kubernetes cluster (EKS, GKE, AKS)
- kubectl CLI
- PostgreSQL 15+
- Python 3.11+

================================================================================
🚀 LOCAL DEVELOPMENT SETUP
================================================================================

1. Clone Repository
   git clone https://github.com/saitejasrivilli/adtech-attribution-system.git
   cd adtech-attribution-system/production

2. Create Virtual Environment
   python3.11 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt

3. Start Docker Compose Stack
   docker-compose up -d

   This starts:
   - PostgreSQL (port 5432)
   - PgAdmin (port 5050)
   - Attribution API (port 8000)
   - Redis (port 6379)

4. Verify Services
   curl http://localhost:8000/health
   
   Expected response:
   {"status": "healthy", "timestamp": "2026-05-05T..."}

5. Access API Documentation
   Open browser: http://localhost:8000/docs

================================================================================
🔐 AUTHENTICATION & SETUP
================================================================================

Demo Users (Pre-configured):
- Admin: admin@company.com / admin123
- Analyst: analyst@company.com / analyst123
- Viewer: viewer@company.com / viewer123

Login Example:
curl -X POST "http://localhost:8000/auth/login" \
  -H "Content-Type: application/json" \
  -d '{"email": "admin@company.com", "password": "admin123"}'

Response:
{
  "access_token": "eyJ0eXAiOiJKV1QiLCJhbGc...",
  "token_type": "bearer",
  "role": "admin"
}

Use Token:
curl -X GET "http://localhost:8000/attribution/models" \
  -H "Authorization: Bearer YOUR_TOKEN"

================================================================================
📊 API ENDPOINTS
================================================================================

AUTHENTICATION
- POST /auth/login
  Request: {"email": "...", "password": "..."}
  Response: {"access_token": "...", "token_type": "bearer", "role": "..."}

ATTRIBUTION SCORING
- POST /attribution/score
  Request: {
    "user_id": "user123",
    "touchpoints": [
      {"channel": "google_search", "timestamp": "2026-05-05T...", "cost": 50},
      {"channel": "facebook", "timestamp": "2026-05-05T...", "cost": 30}
    ],
    "converted": true,
    "conversion_value": 100
  }
  Response: {
    "user_id": "user123",
    "model_scores": {...},
    "recommended_model": "xgboost",
    "confidence": 0.85
  }

- GET /attribution/models
  Lists all available attribution models

A/B TESTING
- POST /ab-testing/create
  Request: {
    "test_name": "linear_vs_markov",
    "control_model": "linear",
    "variant_model": "markov",
    "sample_size": 1000
  }
  Response: {"test_id": "test_1", "status": "created", ...}

- GET /ab-testing/{test_id}/status
  Get current test status and progress

- POST /ab-testing/{test_id}/record?model_used=linear
  Record journey result for test

- GET /ab-testing/{test_id}/results
  Get test results and winner recommendation

- POST /ab-testing/{test_id}/stop
  Stop test and get final results

BUDGET OPTIMIZATION
- POST /budget/optimize
  Request: {"total_budget": 100000, "method": "roi"}
  Response: {
    "method": "roi",
    "total_budget": 100000,
    "allocation": {
      "google_search": {
        "current_budget": 50000,
        "recommended_budget": 55000,
        "change": 5000,
        "change_percent": 10.0
      },
      ...
    }
  }

- GET /budget/recommendations
  Get channel-level budget recommendations

================================================================================
🐳 DOCKER DEPLOYMENT
================================================================================

Build Docker Image:
docker build -t attribution-api:latest .

Run Locally:
docker run -p 8000:8000 \
  -e DATABASE_URL="postgresql://user:pass@localhost/db" \
  attribution-api:latest

Push to Registry (ECR, DockerHub):
docker tag attribution-api:latest YOUR_REGISTRY/attribution-api:latest
docker push YOUR_REGISTRY/attribution-api:latest

================================================================================
☸️ KUBERNETES DEPLOYMENT
================================================================================

1. Create Namespace & Secrets
   kubectl apply -f kubernetes.yaml

2. Verify Deployment
   kubectl get pods -n attribution
   kubectl logs -n attribution deployment/attribution-api

3. Port Forward (Testing)
   kubectl port-forward -n attribution svc/attribution-api-service 8000:80

4. Access API
   curl http://localhost:8000/health

5. View PostgreSQL Data (PgAdmin inside cluster)
   kubectl port-forward -n attribution svc/postgres 5432:5432
   psql -h localhost -U attribution_user -d attribution_db

================================================================================
🔧 PRODUCTION CONFIGURATION
================================================================================

Environment Variables:
export DATABASE_URL="postgresql://user:pass@host:5432/db"
export JWT_SECRET="your-very-secure-secret-key"
export LOG_LEVEL="info"

Database Initialization:
from models import init_db
init_db("postgresql://user:pass@host/db")

SSL/TLS (Recommended):
- Use Let's Encrypt for HTTPS
- Configure in nginx/ingress
- Update DATABASE_URL to use sslmode=require

Redis Caching:
- Enabled for model predictions
- TTL: 1 hour for attribution scores
- Configure in attribution_api.py

================================================================================
📈 MONITORING & OBSERVABILITY
================================================================================

Health Checks:
GET /health
Returns: {"status": "healthy", "timestamp": "..."}

Metrics to Monitor:
- Attribution API response time (P50, P95, P99)
- PostgreSQL connection pool usage
- Model inference latency (per model)
- A/B test sample collection rate

Logging:
- All requests logged to stdout
- Structured JSON logging in production
- Log rotation configured

Kubernetes Monitoring:
kubectl top pods -n attribution
kubectl top nodes

================================================================================
🚀 SCALING STRATEGY
================================================================================

Horizontal Scaling (More Replicas):
- API: 3-10 replicas (auto-scales on CPU/memory)
- Database: Read replicas for analytics queries
- Redis: Cluster mode for caching

Vertical Scaling (More Resources):
- Increase CPU/memory limits in kubernetes.yaml
- Use larger Postgres instance for large data

Load Testing:
pip install locust

Create locustfile.py:
from locust import HttpUser, task

class AttributionUser(HttpUser):
    @task
    def score_journey(self):
        self.client.post("/attribution/score", json={...})

Run test:
locust -f locustfile.py --host=http://localhost:8000

================================================================================
🔄 CI/CD PIPELINE
================================================================================

GitHub Actions Example (.github/workflows/deploy.yml):

name: Deploy Attribution API
on:
  push:
    branches: [main]

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v2
    
    - name: Build Docker Image
      run: docker build -t attribution-api:${{ github.sha }} .
    
    - name: Push to Registry
      run: |
        docker tag attribution-api:${{ github.sha }} YOUR_REGISTRY/attribution-api:latest
        docker push YOUR_REGISTRY/attribution-api:latest
    
    - name: Deploy to K8s
      run: |
        kubectl set image deployment/attribution-api \
          attribution-api=YOUR_REGISTRY/attribution-api:latest \
          -n attribution

================================================================================
🧪 TESTING
================================================================================

Unit Tests:
pytest tests/

Integration Tests:
pytest tests/integration/

Load Tests:
locust -f locustfile.py --host=http://localhost:8000

API Tests:
curl -X POST http://localhost:8000/attribution/score \
  -H "Authorization: Bearer TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"user_id": "test", "touchpoints": [...], "converted": true, "conversion_value": 100}'

================================================================================
📊 DATABASE MAINTENANCE
================================================================================

Backup PostgreSQL:
pg_dump -U attribution_user -d attribution_db > backup.sql

Restore from Backup:
psql -U attribution_user -d attribution_db < backup.sql

Archive Old Data:
DELETE FROM attribution_results
WHERE created_at < NOW() - INTERVAL '90 days';

Create Index on Hot Columns:
CREATE INDEX idx_journey_user ON user_journeys(user_id);
CREATE INDEX idx_attribution_model ON attribution_results(model_name);

================================================================================
🔐 SECURITY BEST PRACTICES
================================================================================

1. Secrets Management
   - Use Kubernetes Secrets (not ConfigMaps)
   - Rotate JWT secret regularly
   - Store database credentials securely

2. Database Security
   - Use strong passwords
   - Enable SSL/TLS for connections
   - Restrict network access (VPC/security groups)
   - Regular backups

3. API Security
   - Rate limiting (100 req/min per user)
   - Input validation (Pydantic models)
   - CORS enabled for trusted origins only
   - JWT token expiration (30 minutes)

4. Deployment Security
   - Use private image registries
   - Scan images for vulnerabilities
   - Run containers as non-root
   - Pod security policies enabled

================================================================================
📞 TROUBLESHOOTING
================================================================================

API won't start:
- Check DATABASE_URL is correct
- Verify PostgreSQL is running: psql -U attribution_user -d attribution_db
- Check logs: docker logs attribution_api

Database connection errors:
- Verify host/port: psql -h localhost -p 5432
- Check credentials in .env
- Ensure PostgreSQL is accessible from API container

Port conflicts:
- Change port in docker-compose.yml or kubernetes.yaml
- Check: lsof -i :8000

Kubernetes pod crashing:
- Check logs: kubectl logs -n attribution deployment/attribution-api
- Check events: kubectl describe pod -n attribution POD_NAME
- Check resources: kubectl top pods -n attribution

Performance issues:
- Monitor with: kubectl top pods/nodes
- Check database queries: Enable query logging
- Profile API: Use cProfile

================================================================================
✅ DEPLOYMENT CHECKLIST
================================================================================

Pre-deployment:
☐ Environment variables configured
☐ Database initialized and backed up
☐ JWT secret generated (strong random string)
☐ SSL/TLS certificates ready
☐ Monitoring/alerting configured

Deployment:
☐ Docker image built and tested
☐ Kubernetes manifests reviewed
☐ Secrets created in K8s
☐ Database migrations run
☐ Health checks passing

Post-deployment:
☐ API endpoints responding (curl /health)
☐ Authentication working (token generation)
☐ Database connectivity verified
☐ Monitoring dashboards live
☐ Alerts configured
☐ Load balancer routing traffic
☐ Backups automated
☐ Logs aggregation working

================================================================================
📞 SUPPORT & RESOURCES
================================================================================

Documentation:
- FastAPI: https://fastapi.tiangolo.com/
- SQLAlchemy: https://www.sqlalchemy.org/
- Kubernetes: https://kubernetes.io/docs/
- PostgreSQL: https://www.postgresql.org/docs/

Issues:
- GitHub: https://github.com/saitejasrivilli/adtech-attribution-system/issues
- Email: support@company.com

Maintenance Schedule:
- Daily: Monitor logs & alerts
- Weekly: Review metrics, backups
- Monthly: Security patches, dependency updates
- Quarterly: Load testing, capacity planning

================================================================================
Last Updated: May 2026
Version: 1.0.0
================================================================================
