# rec-sys-sih2025

## Backend API

This project includes a FastAPI backend (`api.py`) that exposes all three recommender models (collaborative, content-based, and hybrid) through a single service.

### Setup

1. Create and activate a Python environment (optional but recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

### Running the API

From the project root (`rec-sys-sih2025`), run:

```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

or directly with Python:

```bash
python api.py
```

### Main Endpoints

- `GET /health` – health check.
- `POST /recommend/collaborative` – body: `{ "student_id": "S12", "top_n": 5 }`.
- `POST /recommend/content` – body: `{ "watched_video": "Introduction to Control Systems", "top_n": 5 }`.
- `POST /recommend/hybrid` – body: `{ "student_id": "S12", "top_n": 10, "collab_weight": 0.6, "content_weight": 0.4 }`.
- `POST /recommend/all` – body: `{ "student_id": "S12", "watched_video": "Introduction to Control Systems", "top_n": 5 }` to get results from all three models in one response.

You can integrate these endpoints with any frontend or mobile app by sending JSON requests to the running server.