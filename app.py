import streamlit as st
import pandas as pd
import joblib
import os

# Set page config for widescreen and custom tab name
st.set_page_config(
    page_title="Recommender System Tester",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Injection of custom CSS styling for premium look (Dark Glassmorphism UI)
st.markdown("""
<style>
    /* Gradient Background & Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [data-testid="stAppViewContainer"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    /* Sleek Title & Subtitle Styling */
    .app-header {
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
        letter-spacing: -1px;
    }
    
    .app-subtitle {
        color: #9ca3af;
        font-size: 1.1rem;
        margin-bottom: 2rem;
        font-weight: 400;
    }
    
    /* Glassmorphic Metric Cards */
    .metric-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
        backdrop-filter: blur(5px);
        -webkit-backdrop-filter: blur(5px);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(99, 102, 241, 0.4);
    }
    
    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #818cf8 0%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    
    .metric-label {
        color: #9ca3af;
        font-size: 0.9rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Recommendation Cards */
    .rec-card {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1rem;
        transition: all 0.3s ease;
    }
    
    .rec-card:hover {
        background: rgba(255, 255, 255, 0.04);
        border-color: rgba(168, 85, 247, 0.3);
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.2);
    }
    
    .rec-course {
        color: #a855f7;
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.25rem;
    }
    
    .rec-title {
        color: #f3f4f6;
        font-size: 1.15rem;
        font-weight: 600;
        margin-bottom: 0.75rem;
        line-height: 1.4;
    }
    
    /* Custom Badges */
    .badge {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        font-size: 0.75rem;
        font-weight: 600;
        border-radius: 50px;
        margin-right: 0.5rem;
        margin-bottom: 0.5rem;
    }
    
    .badge-category {
        background-color: rgba(99, 102, 241, 0.15);
        color: #a5b4fc;
        border: 1px solid rgba(99, 102, 241, 0.3);
    }
    
    .badge-score {
        background-color: rgba(16, 185, 129, 0.15);
        color: #6ee7b7;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    
    /* Styled Button/Link */
    .btn-youtube {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        background-color: #ef4444;
        color: white !important;
        font-weight: 600;
        font-size: 0.85rem;
        text-decoration: none !important;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        margin-top: 0.5rem;
        transition: background-color 0.2s ease;
    }
    
    .btn-youtube:hover {
        background-color: #dc2626;
    }
    
</style>
""", unsafe_allow_html=True)


# -----------------------------
# Data & Model Caching
# -----------------------------

MODEL_PATH = "hybrid_recommender_system.pkl"

@st.cache_resource(show_spinner="Loading Hybrid Recommender PKL Model...")
def load_recommender_data():
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model file not found: `{MODEL_PATH}`. Please build it first.")
        st.stop()
    return joblib.load(MODEL_PATH)

recommender_data = load_recommender_data()
df = recommender_data['original_df']
user_similarity_df = recommender_data['user_similarity_df']
user_item_matrix = recommender_data['user_item_matrix']
video_category_map = recommender_data['video_category_map']

# Map interaction scores if not done
if "Interaction_Score" not in df.columns:
    interaction_map = recommender_data.get('interaction_map', {
        'watched': 1, 'liked': 2, 'commented': 3, 'shared': 4
    })
    df["Interaction_Score"] = df["Interaction_Type"].map(interaction_map)


# -----------------------------
# Recommendation Algorithmic Logic
# -----------------------------

def get_collaborative_scores(student_id):
    if student_id not in user_similarity_df.index:
        return {}
    
    # Get similar users
    similar_users = user_similarity_df[student_id].sort_values(ascending=False)[1:]
    user_courses = user_item_matrix.loc[student_id]
    watched_courses = user_courses[user_courses > 0].index.tolist()
    
    recommendations = {}
    # Aggregate scores from top 10 similar users
    for other_user in similar_users.index[:10]:
        similarity_score = float(similar_users[other_user])
        other_scores = user_item_matrix.loc[other_user]
        
        for course, score in other_scores.items():
            if course not in watched_courses and score > 0:
                weighted_score = float(score) * similarity_score
                recommendations[course] = recommendations.get(course, 0.0) + weighted_score
                
    return recommendations

def get_content_scores(student_id):
    if student_id not in df['Student_ID'].values:
        return {}
    
    # Analyze student's category interests
    student_data = df[df['Student_ID'] == student_id]
    category_preferences = student_data.groupby('Category')['Interaction_Score'].sum()
    
    if len(category_preferences) > 0:
        max_score = float(category_preferences.max())
        if max_score > 0:
            category_preferences = category_preferences / max_score
            
    watched_courses = student_data['Course'].unique()
    
    content_scores = {}
    for _, row in video_category_map.iterrows():
        course = row['Course']
        category = row['Category']
        
        if course not in watched_courses and category in category_preferences.index:
            content_scores[course] = content_scores.get(course, 0.0) + float(category_preferences[category])
            
    return content_scores

def fetch_popular_videos(top_n=10):
    video_popularity = df.groupby('Video_Title').agg({
        'Interaction_Score': 'sum',
        'Student_ID': 'nunique',
        'Video_URL': 'first',
        'Category': 'first',
        'Course': 'first'
    }).reset_index()
    
    video_popularity['Popularity_Score'] = (
        video_popularity['Interaction_Score'] * video_popularity['Student_ID']
    )
    
    top_videos = video_popularity.nlargest(top_n, 'Popularity_Score')
    return top_videos

def get_hybrid_recommendations(student_id, top_n=10, collab_weight=0.6, content_weight=0.4):
    collab_scores = get_collaborative_scores(student_id)
    content_scores = get_content_scores(student_id)
    
    # Fallback to popular videos if new user with no history
    if not collab_scores and not content_scores:
        pop_df = fetch_popular_videos(top_n)
        return [
            {
                'Video_Title': str(row['Video_Title']),
                'Video_URL': str(row['Video_URL']),
                'Course': str(row['Course']),
                'Category': str(row['Category']),
                'Hybrid_Score': float(row['Popularity_Score']),
                'Collab_Score': 0.0,
                'Content_Score': 0.0,
                'Is_Fallback': True
            }
            for _, row in pop_df.iterrows()
        ]
        
    # Normalize Collaborative and Content scores to scale [0, 1]
    def normalize(scores):
        if not scores:
            return {}
        max_v = max(scores.values())
        min_v = min(scores.values())
        if max_v == min_v:
            return {k: 1.0 for k in scores.keys()}
        return {k: (v - min_v) / (max_v - min_v) for k, v in scores.items()}
        
    collab_norm = normalize(collab_scores)
    content_norm = normalize(content_scores)
    
    all_courses = set(collab_norm.keys()) | set(content_norm.keys())
    hybrid_scores = {}
    
    for course in all_courses:
        c_score = collab_norm.get(course, 0.0)
        cnt_score = content_norm.get(course, 0.0)
        hybrid_scores[course] = (collab_weight * c_score) + (content_weight * cnt_score)
        
    watched_videos = df[df['Student_ID'] == student_id]['Video_Title'].unique()
    
    video_recommendations = []
    for course, score in hybrid_scores.items():
        course_videos = video_category_map[video_category_map['Course'] == course]
        
        for _, video in course_videos.iterrows():
            if video['Video_Title'] not in watched_videos:
                video_recommendations.append({
                    'Video_Title': str(video['Video_Title']),
                    'Video_URL': str(video['Video_URL']),
                    'Course': str(course),
                    'Category': str(video['Category']),
                    'Hybrid_Score': round(float(score), 4),
                    'Collab_Score': round(float(collab_norm.get(course, 0.0)), 4),
                    'Content_Score': round(float(content_norm.get(course, 0.0)), 4),
                    'Is_Fallback': False
                })
                
    video_recommendations.sort(key=lambda x: x['Hybrid_Score'], reverse=True)
    return video_recommendations[:top_n]


def get_content_only_recommendations(watched_video, top_n=5):
    if watched_video not in video_category_map['Video_Title'].values:
        return []
    
    category = video_category_map.loc[video_category_map['Video_Title'] == watched_video, 'Category'].values[0]
    
    recs = video_category_map[
        (video_category_map['Category'] == category) &
        (video_category_map['Video_Title'] != watched_video)
    ]
    
    if recs.empty:
        return []
        
    recs = recs.sample(min(top_n, len(recs)), random_state=42)
    return recs.to_dict('records')


# -----------------------------
# UI Render
# -----------------------------

# App title and styling
st.markdown("<div class='app-header'>Hybrid Recommender System Dashboard</div>", unsafe_allow_html=True)
st.markdown("<div class='app-subtitle'>Evaluate, inspect, and benchmark recommender models on simulated user behavioral interactions.</div>", unsafe_allow_html=True)

# Overview metrics row
col_m1, col_m2, col_m3, col_m4 = st.columns(4)

with col_m1:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-value'>{df['Student_ID'].nunique()}</div>
        <div class='metric-label'>Students</div>
    </div>
    """, unsafe_allow_html=True)

with col_m2:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-value'>{df['Course'].nunique()}</div>
        <div class='metric-label'>Courses</div>
    </div>
    """, unsafe_allow_html=True)

with col_m3:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-value'>{video_category_map['Video_Title'].nunique()}</div>
        <div class='metric-label'>Unique Videos</div>
    </div>
    """, unsafe_allow_html=True)

with col_m4:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-value'>{len(df)}</div>
        <div class='metric-label'>Total Interactions</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")
st.write("")

# Main interface split
col_side, col_main = st.columns([1, 3])

with col_side:
    st.subheader("⚙️ Configuration")
    
    # 1. Student Selector
    unique_students = sorted(df['Student_ID'].unique(), key=lambda x: int(x[1:]) if x[1:].isdigit() else x)
    selected_student = st.selectbox(
        "Select Student Profile:",
        unique_students,
        index=unique_students.index("S12") if "S12" in unique_students else 0
    )
    
    # 2. Recommender Weights
    st.markdown("##### ⚖️ Weight Parameters")
    collab_weight = st.slider("Collaborative Filtering Weight", 0.0, 1.0, 0.6, step=0.05)
    content_weight = 1.0 - collab_weight
    st.caption(f"Complementary Content-based Weight: **{content_weight:.2f}**")
    
    # 3. Recommendations Count
    top_n = st.slider("Number of Recommendations", 1, 25, 10)

# Fetch user watch statistics
student_interactions = df[df['Student_ID'] == selected_student]
student_watched_count = student_interactions['Video_Title'].nunique()

with col_main:
    tab1, tab2, tab3 = st.tabs(["👤 Student Profile & History", "🎯 Recommendations", "🧪 Content-Based Sandbox"])
    
    # -----------------------------
    # TAB 1: Profile & History
    # -----------------------------
    with tab1:
        st.subheader(f"Profile: Student {selected_student}")
        
        col_prof1, col_prof2 = st.columns(2)
        with col_prof1:
            st.markdown(f"**Total Video Interactions:** `{len(student_interactions)}`")
            st.markdown(f"**Unique Courses Explored:** `{student_interactions['Course'].nunique()}`")
            st.markdown(f"**Unique Videos Watched:** `{student_watched_count}`")
            
        with col_prof2:
            st.markdown("**Core Interests (Interaction score by category):**")
            category_sums = student_interactions.groupby('Category')['Interaction_Score'].sum().sort_values(ascending=False)
            st.bar_chart(category_sums)
            
        st.write("---")
        st.subheader("Watched / Interacted Video Log")
        
        # Display table of watched videos
        log_df = student_interactions[['Course', 'Category', 'Video_Title', 'Interaction_Type', 'Grade']].drop_duplicates()
        st.dataframe(
            log_df,
            use_container_width=True
        )
        
    # -----------------------------
    # TAB 2: Recommendations
    # -----------------------------
    with tab2:
        st.subheader(f"Hybrid Recommendations for {selected_student}")
        
        with st.spinner("Generating hybrid recommendations..."):
            recs = get_hybrid_recommendations(
                student_id=selected_student,
                top_n=top_n,
                collab_weight=collab_weight,
                content_weight=content_weight
            )
            
        if not recs:
            st.info("No recommendations found.")
        else:
            if recs[0].get('Is_Fallback', False):
                st.warning("⚠️ New Student profile detected. Showing fallback popular videos.")
            
            # Loop through recommendations
            for idx, item in enumerate(recs):
                st.markdown(f"""
                <div class="rec-card">
                    <div class="rec-course">{item['Course']}</div>
                    <div class="rec-title">{idx+1}. {item['Video_Title']}</div>
                    <div>
                        <span class="badge badge-category">🏷️ {item['Category']}</span>
                        <span class="badge badge-score">⭐ Hybrid Score: {item['Hybrid_Score']:.4f}</span>
                        <span class="badge" style="background-color: rgba(255,255,255,0.05); color: #ccc;">👥 Collab: {item['Collab_Score']:.4f}</span>
                        <span class="badge" style="background-color: rgba(255,255,255,0.05); color: #ccc;">📖 Content: {item['Content_Score']:.4f}</span>
                    </div>
                    <a href="{item['Video_URL']}" target="_blank" class="btn-youtube">🎥 Watch on YouTube</a>
                </div>
                """, unsafe_allow_html=True)
                
    # -----------------------------
    # TAB 3: Content-Based Sandbox
    # -----------------------------
    with tab3:
        st.subheader("🧪 Content-Based Video-to-Video Sandbox")
        st.write("Select any video from the catalog to find other videos in the same category.")
        
        all_videos = sorted(video_category_map['Video_Title'].unique())
        selected_video = st.selectbox("Select Target Video:", all_videos)
        
        target_video_info = video_category_map[video_category_map['Video_Title'] == selected_video].iloc[0]
        st.info(f"**Course:** {target_video_info['Course']}  |  **Category:** {target_video_info['Category']}")
        
        sandbox_top_n = st.slider("Sandbox Recommendations", 1, 10, 5, key="sandbox_slider")
        
        if st.button("Generate Related Videos"):
            sandbox_recs = get_content_only_recommendations(selected_video, sandbox_top_n)
            
            if not sandbox_recs:
                st.info("No similar videos found in this category.")
            else:
                for idx, item in enumerate(sandbox_recs):
                    st.markdown(f"""
                    <div class="rec-card">
                        <div class="rec-course">{item['Course']}</div>
                        <div class="rec-title">{idx+1}. {item['Video_Title']}</div>
                        <div>
                            <span class="badge badge-category">🏷️ {item['Category']}</span>
                        </div>
                        <a href="{item['Video_URL']}" target="_blank" class="btn-youtube">🎥 Watch on YouTube</a>
                    </div>
                    """, unsafe_allow_html=True)
