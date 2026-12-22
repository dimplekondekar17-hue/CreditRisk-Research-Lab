# Deployment guide

Deployment requires explicit account authorization and approval. Check service pricing before enabling any service.

1. Train on authorized data. Review holdout metrics, fairness and model-card limitations. Generate SHAP figures and verify local API and dashboard.
2. Compute the model SHA-256 with python -c "import hashlib; print(hashlib.file_digest(open('artifacts/model.joblib','rb'),'sha256').hexdigest())".
3. Store the trusted model in durable private object storage that permits authorized HTTPS retrieval. Avoid public model objects and expiring URLs that cannot be refreshed at restart. Keep the URL and checksum in service secrets. A managed persistent disk mounted at MODEL_PATH is an alternative when supported.
4. With approval, create a GitHub repository and push source only. Review .gitignore and staged files first. Do not push data, artifacts, credentials or MLflow stores.
5. With approval, create a Render Docker web service from the repository using render.yaml or the Dockerfile. Set MODEL_URL, MODEL_SHA256 and CORS_ORIGINS to the exact Vercel origin. For a mounted model set MODEL_PATH to its location instead. The startup process downloads and verifies the object when needed. Health check is /health.
6. Verify the Render health, model-info and a hypothetical prediction. Set frontend/config.js to the public HTTPS backend URL and commit the change with approval.
7. With approval, import the repository into Vercel. Set the root directory to frontend, use the Other static framework preset, and deploy without a build step. Update CORS_ORIGINS with the final Vercel origin and redeploy the backend if needed.
8. Open the public frontend and test navigation, prediction, explanation and error states. Record verified URLs and screenshots in README. Check service restart and artifact retrieval.

This project has no database because it does not persist user submissions. Introduce PostgreSQL only if a defined retention and application-data requirement arises. Do not log application payloads.
