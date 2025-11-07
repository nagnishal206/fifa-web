import uvicorn
import os
from fastapi.staticfiles import StaticFiles
from ModelServingArchitecture.app import app

static_dir = os.path.dirname(os.path.abspath(__file__))
app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

def main():
    print("Starting FIFA Prediction API Server...")
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=5000
    )


if __name__ == "__main__":
    main()
