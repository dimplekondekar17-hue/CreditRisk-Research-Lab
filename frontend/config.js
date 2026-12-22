// Public deployments use the aggregate research snapshot. Local sessions use FastAPI.
window.API_BASE = ["localhost", "127.0.0.1"].includes(location.hostname)
  ? "http://localhost:8000" : "";
