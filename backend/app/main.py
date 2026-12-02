
from fastapi import FastAPI

app = FastAPI(
    title="NeuroQuest API",
    description="Interactive Reinforcement Learning Laboratory",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Welcome to NeuroQuest!",
        "status": "Backend is running",
        "project": "NeuroQuest"
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "service": "NeuroQuest Backend"
    }
