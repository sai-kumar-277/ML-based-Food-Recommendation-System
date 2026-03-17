# Diet Data Cleaning & Recommendation System

# ── Imports ───────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from google.colab import files, drive
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    StackingRegressor,
)
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics.pairwise import cosine_similarity

# ── Mount Drive & Upload ──────────────────────────────────────────────────────
drive.mount("/content/drive")
files.upload()

# ── Load Data ─────────────────────────────────────────────────────────────────
df_food  = pd.read_csv("indian food.csv")
df_users = pd.read_csv("our data.csv")

print("Food dataset:", df_food.shape)
print("User dataset:", df_users.shape)

# ── Clean Food Dataset ────────────────────────────────────────────────────────
df_food.columns = (
    df_food.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
    .str.replace("(", "")
    .str.replace(")", "")
    .str.replace("µ", "u")
)

df_food.drop_duplicates(subset=["dish_name"], inplace=True)
df_food.reset_index(drop=True, inplace=True)

df_food["vitamin_c_mg"].fillna(df_food["vitamin_c_mg"].median(), inplace=True)
df_food["folate_ug"].fillna(df_food["folate_ug"].median(), inplace=True)

df_food.info()

# ── Clean User Dataset ────────────────────────────────────────────────────────
df_users.columns = (
    df_users.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
    .str.replace("(", "")
    .str.replace(")", "")
)

for col in ["age", "height_cm", "weight_kg", "steps_daily", "sleep_hours"]:
    if col in df_users.columns:
        df_users[col] = pd.to_numeric(df_users[col], errors="coerce")

for col in df_users.columns:
    if df_users[col].dtype in ("int64", "float64"):
        df_users[col].fillna(df_users[col].median(), inplace=True)
    elif df_users[col].dtype == "object":
        df_users[col].fillna("Unknown", inplace=True)

# ── Shared Utility ────────────────────────────────────────────────────────────
def to_list(x):
    if isinstance(x, str):
        return [i.strip().lower() for i in x.split(",")]
    return []

# Parse multi-select columns into lists
multi_select_fields = [
    "your_favourite_cuisinescoma_separated_values",
    "your_favourite_foods_top_10coma_separated_values",
    "foods_you_dislike_top_10coma_separated_values",
    "foods_you_are_allergic_to",
]
for col in multi_select_fields:
    if col in df_users.columns:
        df_users[col + "_list"] = df_users[col].apply(to_list)

if "foods_you_are_allergic_tocoma_separated_values" in df_users.columns:
    df_users["foods_you_are_allergic_to_list"] = df_users[
        "foods_you_are_allergic_tocoma_separated_values"
    ].apply(to_list)

print("User dataset cleaned:", df_users.shape)
df_users.info()

# ── Feature Engineering: Food ─────────────────────────────────────────────────
numeric_features = [
    "calories_kcal", "carbohydrates_g", "protein_g", "fats_g",
    "free_sugar_g", "fibre_g", "sodium_mg",
    "calcium_mg", "iron_mg", "vitamin_c_mg", "folate_ug",
]

X_food_numeric = df_food[numeric_features].copy()

for cat_col in ["category", "sub_category"]:
    if cat_col in df_food.columns:
        df_food = pd.get_dummies(df_food, columns=[cat_col], drop_first=True)

scaler = StandardScaler()
X_food_scaled = scaler.fit_transform(X_food_numeric)

# ── PCA ───────────────────────────────────────────────────────────────────────
pca3 = PCA(n_components=3)
food_pca_3d = pca3.fit_transform(X_food_scaled)
print("Explained variance (3D):", pca3.explained_variance_ratio_)

pca2 = PCA(n_components=2)
food_pca_2d = pca2.fit_transform(X_food_scaled)
print("Explained variance (2D):", pca2.explained_variance_ratio_)

np.save("/content/X_food_scaled.npy", X_food_scaled)
np.save("/content/food_pca_3d.npy",   food_pca_3d)
np.save("/content/food_pca_2d.npy",   food_pca_2d)

# ── Feature Engineering: Users ────────────────────────────────────────────────
def build_user_vector(row):
    vector = {}
    vector["veg_flag"] = 1 if "veg" in str(row.get("dietary_preference", "")).lower() else 0

    goal = str(row.get("goal_category", "")).lower()
    vector["goal_weight_loss"] = 1 if "weight loss" in goal else 0
    vector["goal_weight_gain"] = 1 if "weight gain" in goal else 0
    vector["goal_diabetes"]    = 1 if "diabetes"     in goal else 0

    fav_cuisines = row.get("your_favourite_cuisinescoma_separated_values_list", [])
    for cuisine in ["south_indian", "north_indian", "chinese", "italian", "snacks", "biryani"]:
        vector[f"cuisine_like_{cuisine}"] = 1 if cuisine in fav_cuisines else 0

    vector["disliked_count"] = len(row.get("foods_you_dislike_top_10coma_separated_values_list", []))
    vector["favfoods_count"] = len(row.get("your_favourite_foods_top_10coma_separated_values_list", []))
    return vector

df_user_features = pd.DataFrame(list(df_users.apply(build_user_vector, axis=1)))
df_user_features.to_csv("/content/user_features_processed.csv", index=False)

# ── ML Model Training ─────────────────────────────────────────────────────────
X = X_food_scaled
y = df_food["calories_kcal"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training size:", X_train.shape)
print("Testing  size:", X_test.shape)

lr   = LinearRegression()
tree = DecisionTreeRegressor(max_depth=10, random_state=42)
rf   = RandomForestRegressor(n_estimators=300, max_depth=15, random_state=42)
gbr  = GradientBoostingRegressor(learning_rate=0.05, n_estimators=300, random_state=42)

for model in [lr, tree, rf, gbr]:
    model.fit(X_train, y_train)

y_pred_lr   = lr.predict(X_test)
y_pred_tree = tree.predict(X_test)
y_pred_rf   = rf.predict(X_test)
y_pred_gbr  = gbr.predict(X_test)

stack = StackingRegressor(
    estimators=[
        ("lr",  LinearRegression()),
        ("rf",  RandomForestRegressor(n_estimators=200, random_state=42)),
        ("gbr", GradientBoostingRegressor(random_state=42)),
    ],
    final_estimator=RandomForestRegressor(n_estimators=150, random_state=42),
)
stack.fit(X_train, y_train)
y_pred_stack = stack.predict(X_test)

rmse_lr    = np.sqrt(mean_squared_error(y_test, y_pred_lr))
rmse_tree  = np.sqrt(mean_squared_error(y_test, y_pred_tree))
rmse_rf    = np.sqrt(mean_squared_error(y_test, y_pred_rf))
rmse_gbr   = np.sqrt(mean_squared_error(y_test, y_pred_gbr))
rmse_stack = np.sqrt(mean_squared_error(y_test, y_pred_stack))

print(f"LR    RMSE: {rmse_lr:.4f}  |  R²: {r2_score(y_test, y_pred_lr):.4f}")
print(f"DT    RMSE: {rmse_tree:.4f}  |  R²: {r2_score(y_test, y_pred_tree):.4f}")
print(f"RF    RMSE: {rmse_rf:.4f}  |  R²: {r2_score(y_test, y_pred_rf):.4f}")
print(f"GBR   RMSE: {rmse_gbr:.4f}  |  R²: {r2_score(y_test, y_pred_gbr):.4f}")
print(f"STACK RMSE: {rmse_stack:.4f}  |  R²: {r2_score(y_test, y_pred_stack):.4f}")

df_food["calorie_pred"]      = stack.predict(X_food_scaled)
df_food["calorie_fit_score"] = 1 / (1 + abs(df_food["calories_kcal"] - df_food["calorie_pred"]))

# ── Nutrition Similarity ──────────────────────────────────────────────────────
nutrition_similarity = cosine_similarity(food_pca_3d)

# ── Calorie Target (from df_users) ────────────────────────────────────────────
def calculate_daily_calories_from_row(user):
    age, height, weight = float(user["age"]), float(user["height_cm"]), float(user["weight_kg"])
    bmr = (10 * weight + 6.25 * height - 5 * age + 5) if user["gender"].lower() == "male" \
          else (10 * weight + 6.25 * height - 5 * age - 161)
    activity = user["what_is_your_daily_activity_level?"].lower()
    factors  = [("sedentary", 1.2), ("light", 1.375), ("moderate", 1.55), ("very", 1.725)]
    factor   = next((f for k, f in factors if k in activity), 1.9)
    return round(bmr * factor, 2)

df_users["daily_calorie_target"] = df_users.apply(calculate_daily_calories_from_row, axis=1)

# ── Shared Scoring Helpers ────────────────────────────────────────────────────
def compute_hybrid_score(taste_vec, nutrition_sim_row, calorie_score_vec, calorie_fit_vec):
    return (
        0.45 * taste_vec +
        0.25 * nutrition_sim_row +
        0.20 * calorie_score_vec +
        0.10 * calorie_fit_vec
    )

# ── Dataset-Based Recommendation ──────────────────────────────────────────────
def build_user_taste_vector(user_row, df_food):
    fav_foods    = set(user_row.get("your_favourite_foods_top_10coma_separated_values_list", []))
    fav_cuisines = set(user_row.get("your_favourite_cuisinescoma_separated_values_list", []))
    dislikes     = set(user_row.get("foods_you_dislike_top_10coma_separated_values_list", []))
    allergies    = set(user_row.get("foods_you_are_allergic_to_list", []))

    taste = []
    for _, food in df_food.iterrows():
        name  = str(food["dish_name"]).lower()
        score = 0
        if name in fav_foods:   score += 3
        if "cuisine" in df_food.columns and str(food.get("cuisine", "")).lower() in fav_cuisines:
            score += 2
        if name in dislikes:    score -= 5
        if name in allergies:   score -= 999
        taste.append(score)

    return np.array(taste)

def apply_health_filters(df_food, user_row):
    allowed = df_food.copy()
    pref    = user_row["dietary_preference"].lower()

    if "veg_nonveg" in df_food.columns and pref == "vegetarian":
        allowed = allowed[allowed["veg_nonveg"] == "veg"]
    elif "vegan" in df_food.columns and pref == "vegan":
        allowed = allowed[allowed["vegan"] == True]

    if user_row["do_you_have_diabetes?"] in ["Type 1", "Type 2"]:
        allowed = allowed[allowed["free_sugar_g"] < 10]
    if user_row["do_you_have_hypertension"] == "Yes":
        allowed = allowed[allowed["sodium_mg"] < 400]

    return allowed

def recommend_foods(user_id, df_users, df_food, nutrition_similarity):
    user_row        = df_users.iloc[user_id]
    taste_vec       = build_user_taste_vector(user_row, df_food)
    allowed_food    = apply_health_filters(df_food, user_row)
    allowed_indices = allowed_food.index.tolist()

    nutrition_sim_row = nutrition_similarity[allowed_indices[0]][allowed_indices]
    calorie_score_vec = (
        1 / (1 + abs(df_food.loc[allowed_indices, "calories_kcal"] - user_row["daily_calorie_target"]))
    ).values
    calorie_fit_vec   = df_food["calorie_fit_score"].values[allowed_indices]

    final_score = compute_hybrid_score(
        taste_vec[allowed_indices], nutrition_sim_row, calorie_score_vec, calorie_fit_vec
    )
    top_idx = np.argsort(final_score)[::-1][:10]
    return allowed_food.iloc[top_idx][["dish_name", "calories_kcal", "calorie_pred", "calorie_fit_score"]]

recommend_foods(0, df_users, df_food, nutrition_similarity)

# ── Interactive Questionnaire Recommendation ──────────────────────────────────
def calculate_daily_calories(user):
    age, height, weight = float(user["age"]), float(user["height_cm"]), float(user["weight_kg"])
    bmr    = (10 * weight + 6.25 * height - 5 * age + 5) if user["gender"].lower() == "male" \
             else (10 * weight + 6.25 * height - 5 * age - 161)
    al      = user["activity"].lower()
    factors = [("sedentary", 1.2), ("light", 1.375), ("moderate", 1.55), ("very", 1.725)]
    factor  = next((f for k, f in factors if k in al), 1.9)
    return round(bmr * factor, 2)

def build_taste_vector(user, df_food):
    fav_foods    = set(to_list(user["fav_foods"]))
    fav_cuisines = set(to_list(user["fav_cuisines"]))
    dislikes     = set(to_list(user["dislikes"]))
    allergies    = set(to_list(user["allergies"]))

    taste = []
    for _, food in df_food.iterrows():
        name  = str(food["dish_name"]).lower()
        score = 0
        if name in fav_foods:   score += 3
        if "cuisine" in df_food.columns and str(food.get("cuisine", "")).lower() in fav_cuisines:
            score += 2
        if name in dislikes:    score -= 5
        if name in allergies:   score -= 999
        taste.append(score)

    return np.array(taste)

def apply_questionnaire_health_filters(df_food, user):
    allowed = df_food.copy()
    if user["diabetes"].lower() == "yes":
        allowed = allowed[allowed["free_sugar_g"] < 10]
    if user["bp"].lower() == "yes":
        allowed = allowed[allowed["sodium_mg"] < 400]
    return allowed

def recommend_from_questionnaire(df_food, nutrition_similarity):
    print("\n======= USER QUESTIONNAIRE =======\n")
    user = {
        "age":         input("Age: "),
        "gender":      input("Gender (Male/Female): "),
        "height_cm":   input("Height (cm): "),
        "weight_kg":   input("Weight (kg): "),
        "activity":    input("Activity (sedentary/light/moderate/very active/athlete): "),
        "diabetes":    input("Do you have diabetes? (Yes/No): "),
        "bp":          input("High BP? (Yes/No): "),
        "fav_cuisines": input("Favourite cuisines (comma separated): "),
        "fav_foods":    input("Favourite foods (comma separated): "),
        "dislikes":     input("Foods you dislike (comma separated): "),
        "allergies":    input("Allergic foods (comma separated): "),
    }

    user["daily_calorie_target"] = calculate_daily_calories(user)
    print("Your estimated daily calorie need =", user["daily_calorie_target"], "kcal\n")

    taste_vec      = build_taste_vector(user, df_food)
    allowed        = apply_questionnaire_health_filters(df_food, user)
    allowed_idx    = allowed.index.tolist()
    nutrition_vec  = nutrition_similarity[allowed_idx[0]][allowed_idx]
    calorie_scores = np.array([1 / (1 + abs(c - user["daily_calorie_target"])) for c in allowed["calories_kcal"]])
    calorie_fit    = allowed["calorie_fit_score"].values

    final   = compute_hybrid_score(taste_vec[allowed_idx], nutrition_vec, calorie_scores, calorie_fit)
    top_idx = np.argsort(final)[::-1][:10]
    top     = allowed.iloc[top_idx][["dish_name", "calories_kcal", "calorie_pred", "calorie_fit_score"]]

    print("\n====== RECOMMENDED FOODS ======\n")
    print(top)
    return top

recommend_from_questionnaire(df_food, nutrition_similarity)

# ── Visualizations ────────────────────────────────────────────────────────────
corr_matrix = df_food.corr(numeric_only=True)

plt.figure(figsize=(14, 10))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix - Nutritional Features")
plt.tight_layout()
plt.show()

rmse_scores = {
    "Linear Regression": rmse_lr,
    "Decision Tree":     rmse_tree,
    "Random Forest":     rmse_rf,
    "Gradient Boosting": rmse_gbr,
    "Stacking Model":    rmse_stack,
}
r2_scores = {
    "Linear Regression": r2_score(y_test, y_pred_lr),
    "Decision Tree":     r2_score(y_test, y_pred_tree),
    "Random Forest":     r2_score(y_test, y_pred_rf),
    "Gradient Boosting": r2_score(y_test, y_pred_gbr),
    "Stacking Model":    r2_score(y_test, y_pred_stack),
}

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.bar(rmse_scores.keys(), rmse_scores.values(), color="orange")
plt.title("RMSE Comparison")
plt.xticks(rotation=45)
plt.ylabel("RMSE")

plt.subplot(1, 2, 2)
plt.bar(r2_scores.keys(), r2_scores.values(), color="green")
plt.title("R² Score Comparison")
plt.xticks(rotation=45)
plt.ylabel("R²")

plt.tight_layout()
plt.show()

df_metrics = pd.DataFrame({
    "Model":    list(rmse_scores.keys()),
    "RMSE":     list(rmse_scores.values()),
    "R² Score": list(r2_scores.values()),
})
print(df_metrics.to_string(index=False))

# ── Save Artifacts ────────────────────────────────────────────────────────────
joblib.dump(stack,  "stack_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(pca3,   "pca_model.pkl")
df_food.to_csv("food_dataset.csv", index=False)
print("Files saved successfully")

files.download("food_dataset.csv")
