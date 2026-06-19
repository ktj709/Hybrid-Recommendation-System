from typing import List, Dict, Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


# -----------------------------
# App initialization
# -----------------------------

app = FastAPI(title="Recommendation API", version="1.0.0")

# Enable CORS for all origins (frontend can access the API)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)


# -----------------------------
# Model loading
# -----------------------------

COLLAB_MODEL_PATH = "collaborative_recommender.pkl"
CONTENT_MODEL_PATH = "content_based_recommender.pkl"
HYBRID_MODEL_PATH = "hybrid_recommender_system.pkl"


def load_pickle(path: str) -> Any:
    try:
        return joblib.load(path)
    except FileNotFoundError:
        raise RuntimeError(f"Model file not found: {path}")


collab_recommender_data = load_pickle(COLLAB_MODEL_PATH)
content_recommender_data = load_pickle(CONTENT_MODEL_PATH)
hybrid_recommender_data = load_pickle(HYBRID_MODEL_PATH)


# -----------------------------
# Request models
# -----------------------------


class CollaborativeRequest(BaseModel):
    student_id: str
    top_n: int = 5


class ContentRequest(BaseModel):
    watched_video: str
    top_n: int = 5


class HybridRequest(BaseModel):
    student_id: str
    top_n: int = 10
    collab_weight: float = 0.6
    content_weight: float = 0.4


class AllRecommendationsRequest(BaseModel):
    student_id: str
    watched_video: str
    top_n: int = 5
    hybrid_top_n: int | None = None
    collab_weight: float = 0.6
    content_weight: float = 0.4


# -----------------------------
# Collaborative filtering logic
# -----------------------------


def recommend_collaborative_videos(student_id: str, top_n: int = 5) -> List[Dict[str, Any]]:
    user_similarity_df = collab_recommender_data["user_similarity_df"]
    user_item_matrix = collab_recommender_data["user_item_matrix"]
    df = collab_recommender_data["original_df"]

    if student_id not in user_similarity_df.index:
        raise HTTPException(status_code=404, detail="Student not found")

    similar_users = user_similarity_df[student_id].sort_values(ascending=False)[1:]

    user_courses = user_item_matrix.loc[student_id]
    watched = user_courses[user_courses > 0].index.tolist()

    recommendations: Dict[str, float] = {}
    for other_user in similar_users.index[:10]:
        similarity_score = float(similar_users[other_user])
        other_scores = user_item_matrix.loc[other_user]

        for course, score in other_scores.items():
            if course not in watched and score > 0:
                weighted_score = float(score) * similarity_score
                recommendations[course] = recommendations.get(course, 0.0) + weighted_score

    top_courses = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)[:top_n]

    video_recommendations: List[Dict[str, Any]] = []
    for course, score in top_courses:
        course_videos = df[df["Course"] == course][["Video_Title", "Video_URL"]].drop_duplicates()

        for _, video in course_videos.iterrows():
            video_recommendations.append(
                {
                    "Course": course,
                    "Video_Title": str(video["Video_Title"]),
                    "Video_URL": str(video["Video_URL"]),
                    "Recommendation_Score": round(float(score), 3),
                }
            )

    return video_recommendations


# -----------------------------
# Content-based filtering logic
# -----------------------------


def recommend_content_videos(watched_video: str, top_n: int = 5) -> List[Dict[str, Any]]:
    video_map: pd.DataFrame = content_recommender_data["video_category_map"]

    if watched_video not in video_map["Video_Title"].values:
        raise HTTPException(status_code=404, detail="Video not found in dataset")

    category = video_map.loc[video_map["Video_Title"] == watched_video, "Category"].values[0]

    recs = video_map[
        (video_map["Category"] == category)
        & (video_map["Video_Title"] != watched_video)
    ]

    if recs.empty:
        return []

    recs = recs.sample(min(top_n, len(recs)), random_state=42)

    results: List[Dict[str, Any]] = []
    for _, row in recs.iterrows():
        results.append(
            {
                "Video_Title": str(row["Video_Title"]),
                "Video_URL": str(row["Video_URL"]),
                "Category": str(row["Category"]),
            }
        )

    return results


# -----------------------------
# Hybrid recommender logic
# -----------------------------


def collaborative_filtering_scores(
    student_id: str,
    user_similarity_df: pd.DataFrame,
    user_item_matrix: pd.DataFrame,
) -> Dict[str, float]:
    if student_id not in user_similarity_df.index:
        return {}

    similar_users = user_similarity_df[student_id].sort_values(ascending=False)[1:]
    user_courses = user_item_matrix.loc[student_id]
    watched_courses = user_courses[user_courses > 0].index.tolist()

    recommendations: Dict[str, float] = {}
    for other_user in similar_users.index[:10]:
        similarity_score = float(similar_users[other_user])
        other_scores = user_item_matrix.loc[other_user]

        for course, score in other_scores.items():
            if course not in watched_courses and score > 0:
                weighted_score = float(score) * similarity_score
                recommendations[course] = recommendations.get(course, 0.0) + weighted_score

    return recommendations


def content_based_filtering_scores(
    student_id: str,
    df: pd.DataFrame,
    video_category_map: pd.DataFrame,
) -> Dict[str, float]:
    if student_id not in df["Student_ID"].values:
        return {}

    user_data = df[df["Student_ID"] == student_id]
    category_preferences = user_data.groupby("Category")["Interaction_Score"].sum()

    if len(category_preferences) > 0:
        max_score = float(category_preferences.max())
        if max_score > 0:
            category_preferences = category_preferences / max_score

    watched_courses = user_data["Course"].unique()

    content_scores: Dict[str, float] = {}
    for _, row in video_category_map.iterrows():
        course = row["Course"]
        category = row["Category"]

        if course not in watched_courses and category in category_preferences.index:
            content_scores[course] = content_scores.get(course, 0.0) + float(
                category_preferences[category]
            )

    return content_scores


def get_popular_videos(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    video_popularity = df.groupby("Video_Title").agg(
        {
            "Interaction_Score": "sum",
            "Student_ID": "nunique",
            "Video_URL": "first",
            "Category": "first",
            "Course": "first",
        }
    ).reset_index()

    video_popularity["Popularity_Score"] = (
        video_popularity["Interaction_Score"] * video_popularity["Student_ID"]
    )

    top_videos = video_popularity.nlargest(top_n, "Popularity_Score")
    return top_videos[["Video_Title", "Video_URL", "Course", "Category", "Popularity_Score"]]


def recommend_hybrid_videos(
    student_id: str,
    top_n: int = 10,
    collab_weight: float = 0.6,
    content_weight: float = 0.4,
) -> List[Dict[str, Any]]:
    user_similarity_df = hybrid_recommender_data["user_similarity_df"]
    user_item_matrix = hybrid_recommender_data["user_item_matrix"]
    video_category_map = hybrid_recommender_data["video_category_map"]
    df = hybrid_recommender_data["original_df"]

    if abs(collab_weight + content_weight - 1.0) > 0.01:
        collab_weight = 0.6
        content_weight = 0.4

    collab_scores = collaborative_filtering_scores(student_id, user_similarity_df, user_item_matrix)
    content_scores = content_based_filtering_scores(student_id, df, video_category_map)

    if not collab_scores and not content_scores:
        popular_df = get_popular_videos(df, top_n)
        return [
            {
                "Video_Title": str(row["Video_Title"]),
                "Video_URL": str(row["Video_URL"]),
                "Course": str(row["Course"]),
                "Category": str(row["Category"]),
                "Popularity_Score": float(row["Popularity_Score"]),
            }
            for _, row in popular_df.iterrows()
        ]

    def normalize_scores(scores: Dict[str, float]) -> Dict[str, float]:
        if not scores:
            return {}
        max_score = max(scores.values())
        min_score = min(scores.values())
        if max_score == min_score:
            return {k: 1.0 for k in scores.keys()}
        return {k: (v - min_score) / (max_score - min_score) for k, v in scores.items()}

    collab_normalized = normalize_scores(collab_scores)
    content_normalized = normalize_scores(content_scores)

    all_courses = set(collab_normalized.keys()) | set(content_normalized.keys())
    hybrid_scores: Dict[str, float] = {}

    for course in all_courses:
        collab_score = collab_normalized.get(course, 0.0)
        content_score = content_normalized.get(course, 0.0)
        hybrid_scores[course] = collab_weight * collab_score + content_weight * content_score

    watched_videos = df[df["Student_ID"] == student_id]["Video_Title"].unique()

    video_recommendations: List[Dict[str, Any]] = []
    for course, score in hybrid_scores.items():
        course_videos = video_category_map[video_category_map["Course"] == course]

        for _, video in course_videos.iterrows():
            if video["Video_Title"] not in watched_videos:
                video_recommendations.append(
                    {
                        "Video_Title": str(video["Video_Title"]),
                        "Video_URL": str(video["Video_URL"]),
                        "Course": str(course),
                        "Category": str(video["Category"]),
                        "Hybrid_Score": round(float(score), 4),
                        "Collaborative_Score": round(
                            float(collab_normalized.get(course, 0.0)), 4
                        ),
                        "Content_Score": round(
                            float(content_normalized.get(course, 0.0)), 4
                        ),
                    }
                )

    video_recommendations.sort(key=lambda x: x["Hybrid_Score"], reverse=True)
    return video_recommendations[:top_n]


# -----------------------------
# API endpoints
# -----------------------------


@app.get("/health")
async def health_check() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/recommend/collaborative")
async def recommend_collaborative(req: CollaborativeRequest) -> Dict[str, Any]:
    results = recommend_collaborative_videos(req.student_id, req.top_n)
    return {"student_id": req.student_id, "results": results}


@app.post("/recommend/content")
async def recommend_content(req: ContentRequest) -> Dict[str, Any]:
    results = recommend_content_videos(req.watched_video, req.top_n)
    return {"watched_video": req.watched_video, "results": results}


@app.post("/recommend/hybrid")
async def recommend_hybrid(req: HybridRequest) -> Dict[str, Any]:
    results = recommend_hybrid_videos(
        req.student_id,
        top_n=req.top_n,
        collab_weight=req.collab_weight,
        content_weight=req.content_weight,
    )
    return {
        "student_id": req.student_id,
        "collab_weight": req.collab_weight,
        "content_weight": req.content_weight,
        "results": results,
    }


@app.post("/recommend/all")
async def recommend_all(req: AllRecommendationsRequest) -> Dict[str, Any]:
    hybrid_top_n = req.hybrid_top_n or req.top_n

    collab_results = recommend_collaborative_videos(req.student_id, req.top_n)
    content_results = recommend_content_videos(req.watched_video, req.top_n)
    hybrid_results = recommend_hybrid_videos(
        req.student_id,
        top_n=hybrid_top_n,
        collab_weight=req.collab_weight,
        content_weight=req.content_weight,
    )

    return {
        "student_id": req.student_id,
        "watched_video": req.watched_video,
        "top_n": req.top_n,
        "hybrid_top_n": hybrid_top_n,
        "collab_weight": req.collab_weight,
        "content_weight": req.content_weight,
        "collaborative": collab_results,
        "content_based": content_results,
        "hybrid": hybrid_results,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
