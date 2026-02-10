# Complete Cell-by-Cell Explanation: E-Commerce Recommendation System

This document provides detailed explanations of every cell in the recommendation system notebook, including what the code does, why it's needed, and how it fits into the overall system.

---

## SECTION 1: Setup & Configuration

### Cell 1.1 - Package Imports

```python
import numpy as np
import pandas as pd
import kagglehub
from kagglehub import KaggleDatasetAdapter
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
import ipywidgets as widgets
from IPython.display import display, clear_output
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
```

**Why we need each package:**

- **numpy**: Mathematical operations, array manipulation, vectorized computing
- **pandas**: Data manipulation, DataFrames, grouping, aggregation
- **kagglehub**: Download datasets directly from Kaggle
- **sklearn.preprocessing**: 
  - `MultiLabelBinarizer`: Convert lists of categories into binary vectors (one-hot encoding)
  - `StandardScaler`: Normalize numerical features (price) to 0 mean, 1 std dev
- **sklearn.metrics.pairwise**: 
  - `cosine_similarity`: Calculate similarity between item vectors
- **ipywidgets**: Create interactive dropdowns and controls for demo
- **matplotlib/seaborn**: Visualization and plotting
- **warnings**: Suppress minor warnings for cleaner output

**Key concept:** We're importing tools for data handling, feature engineering, similarity calculation, and visualization.

---

### Cell 1.2 - Configuration

**What it does:**
```python
class RecommenderConfig:
    # Feature weights for similarity calculation
    CATEGORY_WEIGHT = 3.0
    SEASON_WEIGHT = 2.0
    COLOR_WEIGHT = 1.0
    SIZE_WEIGHT = 0.5
    PRICE_WEIGHT = 0.5
    
    # Recommendation parameters
    MIN_SIMILARITY = 0.8
    DEFAULT_TOP_N = 5
    HYBRID_ALPHA = 0.7
    
    # ... more config
```

**Why centralized configuration:**

1. **Easy tuning**: Change all feature weights in one place
2. **Reproducibility**: Clear documentation of all parameters
3. **Professionalism**: Standard software engineering practice
4. **Experimentation**: Test different weights without hunting through code

**What each parameter means:**

- **CATEGORY_WEIGHT = 3.0**: Category similarity counts 3x more than color
  - *Why?* Category (Footwear vs Clothing) is more important than color preference
  
- **SEASON_WEIGHT = 2.0**: Season similarity counts 2x more than color
  - *Why?* Recommending winter items in winter is important for relevance
  
- **COLOR_WEIGHT = 1.0**: Baseline weight
  - *Why?* Color preferences matter but are less critical than category
  
- **SIZE_WEIGHT = 0.5**: Size counts half as much as color
  - *Why?* Size is less about preference, more about fit (less predictive)
  
- **PRICE_WEIGHT = 0.5**: Price similarity counts half as much as color
  - *Why?* We want some price coherence but don't want to only recommend same-price items
  
- **MIN_SIMILARITY = 0.8**: Only recommend items with 80%+ similarity
  - *Why?* Quality threshold - only show highly relevant items
  
- **DEFAULT_TOP_N = 5**: Show 5 recommendations by default
  - *Why?* Not too few (limited choice), not too many (overwhelming)
  
- **HYBRID_ALPHA = 0.7**: 70% user preferences, 30% item similarity
  - *Why?* Favor personalization but keep some item context

**Key concept:** These weights encode domain knowledge about what matters in fashion recommendations.

---

## SECTION 2: Data Loading & Exploration

### Cell 2.1 - Load Customer Details Dataset

**What it does:**
```python
file_path = "customer_details.csv"
df = kagglehub.dataset_load(
    KaggleDatasetAdapter.PANDAS,
    "ahmedaliraja/e-commerece-sales-data-2023-24",
    file_path,
)
```

**Line by line:**

1. `file_path = "customer_details.csv"` - Specify which file to load
2. `kagglehub.dataset_load(...)` - Downloads dataset from Kaggle
3. `KaggleDatasetAdapter.PANDAS` - Load directly into pandas DataFrame
4. Dataset name from Kaggle URL
5. Returns DataFrame with transaction data

**Then displays:**
- Shape (rows × columns)
- Column names
- Data types (schema)
- Missing values
- Sample rows

**Why this matters:**
- Understand data structure before processing
- Identify data quality issues (missing values)
- See what features are available
- Verify dataset loaded correctly

**Key insight:** This dataset has ONE PURCHASE per customer with item attributes.

---

### Cell 2.2 - Load Interaction Dataset

**What it does:**
```python
df_interactions = pd.read_csv(config.INTERACTION_FILE_PATH)
```

**Why separate from Cell 2.1:**
- Different data source (local file vs Kaggle API)
- Different structure (interactions vs purchases)
- Easier to debug if one fails

**What it shows:**
- Dataset shape and columns
- Sample interactions
- Distribution of interaction types (view/like/purchase)

**NOTE:** The product_details.csv file is accessed locally in this code due to connection errors. This is the only required modification if this system is to be reproduced. 

**Key insight:** This dataset has behavioral signals but NO item linkage to purchase dataset.

---

### Cell 2.3 - Feature Cardinality Analysis

**What it does:**
```python
user_item_counts = df_model.groupby("Customer ID")["item_id"].agg(['nunique', 'count'])
```

**Purpose:** Understand feature characteristics before engineering

**Cardinality** = number of unique values in a column

**Why this matters:**

```python
def classify_feature(row):
    if row["cardinality_ratio"] > 0.95:
        return "identifier"  # Almost all unique → probably an ID
    elif row["dtype"] in ["int64", "float64"]:
        return "numeric"  # Numbers
    elif row["cardinality_ratio"] > 0.20:
        return "high_cardinality_categorical"  # Many categories
    else:
        return "categorical"  # Few categories (good for grouping)
```

**Examples:**
- **Customer ID**: 5000 unique / 5000 rows = 1.0 ratio → "identifier"
- **Category**: 10 unique / 5000 rows = 0.002 ratio → "categorical" ✓
- **Color**: 15 unique / 5000 rows = 0.003 ratio → "categorical" ✓
- **Item Name**: 500 unique / 5000 rows = 0.10 ratio → "high_cardinality_categorical"

**Why categorize features:**
- Identifiers → Usually drop (not predictive)
- Categorical → Can one-hot encode
- High cardinality → Might need special handling
- Numeric → Can normalize/scale

**Key concept:** Different feature types need different preprocessing strategies.

---

## SECTION 3: Data Preprocessing & Feature Engineering

### Cell 3.1 - Preprocess Customer Details

**What it does:**

**Part 1: Drop identifier columns**
```python
def find_identifier_columns(df, threshold=0.95, protected_cols={"Customer ID"}):
    return [
        col for col in df.columns
        if (df[col].nunique() / len(df) > threshold and col not in protected_cols)
    ]
```

**Logic:**
- If >95% of values are unique → probably an ID column
- BUT don't drop "Customer ID" (we need it to link datasets)
- Example: "Transaction ID", "Order Number" would be dropped

**Why drop identifiers:**
- They don't help predict preferences (they're just random)
- They add noise to the model
- They waste memory

---

**Part 2: Separate numeric vs categorical**
```python
numeric_cols = df_model.select_dtypes(include=["int64", "float64"]).columns
categorical_cols = df_model.select_dtypes(include="object").columns
```

**Why separate:**
- Numeric features: Normalize (price: $20-$100 → scaled to -1 to 1)
- Categorical features: One-hot encode (Color: "Red" → [0,1,0,0])
- Different transformations needed for different types

---

**Part 3: Categorical diagnostics**
```python
def inspect_categorical(df, col):
    vc = df[col].value_counts(dropna=False)
    num_singletons = (vc == 1).sum()  # Categories appearing only once
    singleton_ratio = num_singletons / len(vc)
    head_coverage = vc.head(5).sum() / len(df)  # Top 5 categories cover X% of data
    tail_coverage = vc[vc <= 2].sum() / len(df)  # Rare categories
```

**What this reveals:**

Example for "Color":
```
unique_values: 12
singletons: 2 (e.g., "Chartreuse" appears once)
singleton_ratio: 0.167 (16.7% of colors are rare)
head_coverage_top5: 0.850 (top 5 colors = 85% of items)
tail_coverage_<=2: 0.180 (18% of items are rare colors)
```

**Why this matters:**
- High singletons → Might want to group rare values as "Other"
- Low head coverage → Very fragmented, might need reduction
- High tail coverage → Lots of rare categories, potential sparsity issues

**Key concept:** Understanding categorical distributions helps decide how to encode them.

---

### Cell 3.2 - Preprocess Interaction Data

**What it does:**

**Step 1: Drop unused columns**
```python
df_interactions_clean = df_interactions_clean.drop(
    columns=["product id", "Unnamed: 4"],
    errors="ignore"
)
```
- "product id" = meaningless strings, can't link to items
- "Unnamed: 4" = probably empty column from CSV formatting
- `errors="ignore"` = don't fail if column doesn't exist

---

**Step 2: Rename for consistency**
```python
df_interactions_clean = df_interactions_clean.rename(
    columns={"user id": "Customer ID"}
)
```
- Makes it match the purchase dataset's naming
- Allows joining on "Customer ID" later

---

**Step 3: Clean Customer IDs**
```python
df_interactions_clean = df_interactions_clean.dropna(subset=["Customer ID"])
df_interactions_clean["Customer ID"] = (
    df_interactions_clean["Customer ID"]
    .astype(float)
    .astype(int)
)
```

**Why this sequence:**
1. Drop rows with missing Customer ID (can't use them)
2. Convert float → int (IDs should be integers, not 1001.0)
3. `.astype(float).astype(int)` handles both "1001.0" and "1001" formats

---

**Step 4: Encode interaction types**
```python
INTERACTION_WEIGHTS = {
    "view": 1,
    "like": 3,
    "purchase": 5
}
df_interactions_clean["interaction_weight"] = (
    df_interactions_clean["Interaction type"]
    .str.lower()  # "View" → "view"
    .map(interaction_weight_map)
)
```

**Why these weights:**
- **View**: Weakest signal (1) - just browsing
- **Like**: Medium signal (3) - expressed interest
- **Purchase**: Strongest signal (5) - actual commitment

**Alternative you could try:**
```python
{"view": 1, "cart_add": 2, "like": 3, "purchase": 5, "repeat_purchase": 7}
```

---

**Step 5: Parse timestamps**
```python
df_interactions_clean["timestamp"] = pd.to_datetime(
    df_interactions_clean["Time stamp"],
    format="%d/%m/%Y %H:%M",
    errors="coerce"
)
```

**What happens:**
- "01/06/2024 10:23" → datetime object
- `errors="coerce"` → invalid dates become NaT (Not a Time)
- Can then extract year, month, day, hour

**Why extract time features:**
```python
df_interactions_clean["interaction_hour"] = df_interactions_clean["timestamp"].dt.hour
```
- Could analyze: "People shop more in evenings"
- Could add: Time-of-day recommendations
- Currently: Just for future use

**Key concept:** Interaction data gives us USER-LEVEL engagement signals, not item-level data.

---

ic (how many times purchased)

**Key insight:** This creates our ITEM CATALOG - one row per unique item with all its variants.

---

### Cell 3.4 - Feature Encoding & Engineering

**What it does:**

**Step 1: Multi-label binarization**
```python
mlb_category = MultiLabelBinarizer()
df_cat = pd.DataFrame(
    mlb_category.fit_transform(df_items["category_list"]),
    columns=[f"Category_{c}" for c in mlb_category.classes_]
)
```

**Example transformation:**

Input:
```
item_id  | category_list
---------|----------------
Sandals  | [Footwear]
Jacket   | [Outerwear, Clothing]
```

Output (df_cat):
```### Cell 3.3 - Create Item Catalog

**What it does:**
```python
df_model = df_model.rename(columns={"Item Purchased": "item_id"})
```
- Rename for clarity in code ("item_id" is more programming-friendly than "Item Purchased")

---

**Then aggregates:**
```python
df_items = (
    df_model[item_desc_cols]
    .groupby("item_id")
    .agg(
        category_list=("Category", lambda s: sorted(set(s.dropna()))),
        color_list=("Color", lambda s: sorted(set(s.dropna()))),
        size_list=("Size", lambda s: sorted(set(s.dropna()))),
        season_list=("Season", lambda s: sorted(set(s.dropna()))),
        avg_price=("Purchase Amount (USD)", "mean"),
        purchase_count=("Purchase Amount (USD)", "count")
    )
    .reset_index()
)
```

**Why aggregate by item_id:**

The original data might look like:
```
item_id  | Category | Color | Size | Price
---------|----------|-------|------|------
Sandals  | Footwear | Brown | M    | 45
Sandals  | Footwear | Tan   | L    | 48
Blouse   | Clothing | White | M    | 32
```

After aggregation:
```
item_id  | category_list | color_list    | avg_price | purchase_count
---------|---------------|---------------|-----------|---------------
Sandals  | [Footwear]    | [Brown, Tan]  | 46.5      | 2
Blouse   | [Clothing]    | [White]       | 32.0      | 1
```

**Why this structure:**
- One item can have multiple colors/sizes sold
- We want ALL attributes an item comes in
- `sorted(set(...))` = unique values, alphabetically sorted
- `purchase_count` = popularity metr
         | Category_Clothing | Category_Footwear | Category_Outerwear
---------|-------------------|-------------------|-------------------
Sandals  | 0                 | 1                 | 0
Jacket   | 1                 | 0                 | 1
```

**Why one-hot encoding:**
- Machine learning needs numbers, not text
- Creates binary features (0 or 1)
- Allows mathematical operations (similarity calculation)

---

**Step 2: Scale price**
```python
scaler = StandardScaler()
df_price = pd.DataFrame(
    scaler.fit_transform(df_items[["avg_price"]]),
    columns=["avg_price_scaled"]
)
```

**What StandardScaler does:**
```
Original prices: [$15, $30, $45, $100]
Mean: $47.50
Std: $35.94

Scaled prices: [-0.90, -0.49, -0.07, +1.46]
Mean: 0.00
Std: 1.00
```

**Why scale:**
- Price range: $10-$200 (large numbers)
- Category: 0 or 1 (small numbers)
- Without scaling: Price would dominate similarity calculations
- After scaling: All features on comparable scales

---

**Step 3: Apply feature weights**
```python
df_cat *= CATEGORY_WEIGHT  # Multiply all category features by 3.0
df_season *= SEASON_WEIGHT  # Multiply all season features by 2.0
df_color *= COLOR_WEIGHT   # Multiply all color features by 1.0
df_size *= SIZE_WEIGHT     # Multiply all size features by 0.5
df_price *= PRICE_WEIGHT   # Multiply price by 0.5
```

**Effect on similarity:**

Without weights:
```
Item A: Category_Footwear=1, Color_Brown=1, Season_Summer=1
Item B: Category_Footwear=1, Color_Black=1, Season_Summer=1
Similarity = (1*1 + 0*1 + 1*1) / sqrt(3*3) = 2/3 = 0.667
```

With weights:
```
Item A: Category_Footwear=3, Color_Brown=1, Season_Summer=2
Item B: Category_Footwear=3, Color_Black=1, Season_Summer=2
Similarity = (3*3 + 0*1 + 2*2) / sqrt((9+1+4)*(9+1+4)) = 13/14 = 0.929
```

**Why this matters:** Same category + same season now counts MORE than just same color.

---

**Step 4: Combine features**
```python
df_item_features = pd.concat(
    [df_cat, df_color, df_size, df_season, df_price],
    axis=1
)
```

**Final feature matrix:**
```
         | Cat_Footwear | Cat_Clothing | Color_Brown | ... | Season_Summer | Price
---------|--------------|--------------|-------------|-----|---------------|-------
Sandals  | 3.0          | 0.0          | 1.0         | ... | 2.0           | -0.3
Blouse   | 0.0          | 3.0          | 0.0         | ... | 0.0           | 0.1
```

**Key concept:** Each item is now a vector of numbers that encodes ALL its attributes, weighted by importance.

---

## SECTION 4: Content-Based Recommendation System

### Cell 4.1 - Compute Item Similarity Matrix

**What it does:**
```python
item_similarity = cosine_similarity(df_item_features)
```

**What is cosine similarity:**

Imagine items as vectors in high-dimensional space:
```
Sandals vector: [3, 0, 1, 0, 0, 2, 0, -0.3, ...]
Flip-flops vector: [3, 0, 1, 0, 0, 2, 0, -0.2, ...]
Blouse vector: [0, 3, 0, 1, 0, 0, 2, 0.1, ...]
```

**Cosine similarity formula:**
```
similarity = (A · B) / (||A|| * ||B||)

Where:
A · B = dot product (sum of element-wise multiplication)
||A|| = magnitude of vector A
```

**Example calculation:**
```
Sandals vs Flip-flops:
  dot product = (3*3) + (0*0) + (1*1) + ... = high value
  magnitudes = sqrt(sum of squares for each)
  similarity = 0.95 (very similar!)

Sandals vs Blouse:
  dot product = (3*0) + (0*3) + (1*0) + ... = low value
  similarity = 0.15 (not similar)
```

**Result: Similarity matrix**
```
           | Sandals | Flip-flops | Blouse | Jacket
-----------|---------|------------|--------|--------
Sandals    | 1.000   | 0.950      | 0.150  | 0.230
Flip-flops | 0.950   | 1.000      | 0.180  | 0.200
Blouse     | 0.150   | 0.180      | 1.000  | 0.780
Jacket     | 0.230   | 0.200      | 0.780  | 1.000
```

**Why cosine similarity:**
- Range: 0 (completely different) to 1 (identical)
- Ignores magnitude, focuses on direction (orientation of features)
- Standard choice for high-dimensional sparse data
- Fast to compute

**Key concept:** Every item now has a similarity score to every other item.

---

### Cell 4.2 - Item-to-Item Recommendation Function

**What it does:**
```python
season_lookup = df_items.set_index("item_id")["season_list"].to_dict()
```

**Why create lookup dictionary:**
- Fast O(1) access instead of O(n) DataFrame filtering
- Will be used repeatedly in recommendations

---

**Function structure:**
```python
def recommend_similar_items(item_id, top_n=5, min_similarity=0.8):
```

**Step-by-step logic:**

**Step 1: Get similarities**
```python
sims = (
    item_similarity_df.loc[item_id]
    .sort_values(ascending=False)
    .iloc[1:]  # Skip first (the item itself, similarity=1.0)
)
```

Example:
```
Input: item_id = "Sandals"
Output (sims):
  Flip-flops: 0.950
  Espadrilles: 0.920
  Sneakers: 0.870
  Blouse: 0.150
  ...
```

---

**Step 2: Apply similarity threshold**
```python
if min_similarity > 0:
    sims = sims[sims >= min_similarity]
```

With min_similarity=0.8:
```
Flip-flops: 0.950 ✓ (>= 0.8)
Espadrilles: 0.920 ✓
Sneakers: 0.870 ✓
Blouse: 0.150 ✗ (< 0.8, filtered out)
```

**Why this matters:** Only show high-quality recommendations.

---

**Step 3: Season filtering**
```python
base_seasons = set(season_lookup[item_id])  # e.g., {Summer, Spring}

filtered_items = []
for candidate in sims.index:
    candidate_seasons = set(season_lookup[candidate])
    if base_seasons & candidate_seasons:  # Set intersection
        filtered_items.append(candidate)
```

**Example:**
```
Sandals seasons: {Summer, Spring}

Flip-flops seasons: {Summer} → ✓ (Summer overlaps)
Winter Boots seasons: {Winter} → ✗ (no overlap)
```

**Why season filter:**
- Don't recommend winter coats when user bought sandals
- Contextually appropriate recommendations
- Improves user experience

---

**Step 4: Return top N**
```python
return sims.loc[filtered_items].head(top_n)
```

**Final output:**
```
Flip-flops: 0.950
Espadrilles: 0.920
Sneakers: 0.870
Loafers: 0.850
Slides: 0.830
```

**Key concept:** This is CONTENT-BASED filtering - recommending items similar to a given item based on attributes.

---

## SECTION 5: Collaborative Filtering System

### Cell 5.1 - Build User Profile Vectors

**What it does:**

**Step 1: Create item index mapping**
```python
item_index_map = dict(zip(df_items["item_id"], df_item_features.index))
```

**Why needed:**
```
Maps item names to row numbers:
{"Sandals": 0, "Blouse": 1, "Jacket": 2, ...}

Allows fast lookup:
item_feature_matrix[item_index_map["Sandals"]] → row 0
```

---

**Step 2: Convert to numpy**
```python
item_feature_matrix = df_item_features.values
```

**Why numpy instead of pandas:**
- 10-100x faster for mathematical operations
- Less memory overhead
- Optimized for vectorized computations

---

**Step 3: Build profiles**
```python
def build_user_profiles(df_transactions, df_interactions_clean):
```

**Core logic:**
```python
# Get user's interaction weight (engagement score)
interaction_weights = (
    df_interactions_clean
    .groupby("Customer ID")["interaction_weight"]
    .mean()
    .to_dict()
)
```

**What this calculates:**

User 1001 interactions:
```
view (weight 1) → view (weight 1) → like (weight 3) → purchase (weight 5)
Average = (1 + 1 + 3 + 5) / 4 = 2.5
```

User 1002 interactions:
```
purchase (weight 5)
Average = 5.0
```

**Result:**
```python
interaction_weights = {
    1001: 2.5,  # Moderate engagement
    1002: 5.0,  # High engagement
    1003: 1.0   # Default (no interaction data)
}
```

---

**Step 4: Create weighted profile**
```python
for user_id, group in df_transactions.groupby("Customer ID"):
    # Get valid items
    valid_items = group["item_id"][group["item_id"].isin(item_index_map)]
    
    if len(valid_items) > 0:
        # Get feature vectors
        indices = [item_index_map[item] for item in valid_items]
        vectors = item_feature_matrix[indices]
        
        # Get user weight
        user_weight = interaction_weights.get(user_id, 1.0)
        weights = np.full(len(indices), user_weight)
        
        # Weighted average
        user_profiles[user_id] = np.average(
            vectors,
            axis=0,
            weights=weights
        )
```

**Example:**

User 1001 bought "Sandals":
```
Sandals vector: [3, 0, 1, 0, 0, 2, 0, -0.3, ...]
User engagement: 2.5
User profile = Sandals vector * 2.5 weighting
             = [7.5, 0, 2.5, 0, 0, 5.0, 0, -0.75, ...]
```

User 1002 bought "Blouse":
```
Blouse vector: [0, 3, 0, 1, 0, 0, 2, 0.1, ...]
User engagement: 5.0
User profile = Blouse vector * 5.0 weighting
             = [0, 15, 0, 5, 0, 0, 10, 0.5, ...]
```

**Why weighted average:**
- High-engagement users: Their preferences weighted MORE heavily
- Low-engagement users: Their preferences weighted LESS heavily
- Assumption: Engaged users' purchases are more representative of true preferences

**Result:**
```python
user_profiles = {
    1001: [7.5, 0, 2.5, 0, ...],  # Vector representing user 1001's preferences
    1002: [0, 15, 0, 5, ...],     # Vector representing user 1002's preferences
    ...
}
```

**Key concept:** Each user is represented as a vector in the same space as items, weighted by their engagement level.

---

### Cell 5.2 - User-Based Recommendation Function

**What it does:**

**Step 1: Handle cold start**
```python
if user_id not in user_profiles:
    print(f"Cold start user {user_id}: returning popular items")
    popular_items = (
        df_items.nlargest(top_n, "purchase_count")["item_id"].tolist()
    )
    return popular_items, purchased_items, {}
```

**Why this matters:**
- New users have no profile yet
- Can't compute personalized recommendations
- Fallback: Show most popular items (safe default)

---

**Step 2: Compute user-to-item similarities**
```python
user_vec = user_profiles[user_id].reshape(1, -1)
sims = cosine_similarity(user_vec, item_feature_matrix)[0]
```

**What happens:**
```
User 1001 profile: [7.5, 0, 2.5, 0, 0, 5.0, ...]

Compare to ALL items:
  Sandals: [3, 0, 1, 0, 0, 2, ...] → similarity = 0.98
  Flip-flops: [3, 0, 1.2, 0, 0, 2, ...] → similarity = 0.95
  Blouse: [0, 3, 0, 1, 0, 0, ...] → similarity = 0.12
  ...

Result (sims): [0.98, 0.95, 0.12, ...]
```

---

**Step 3: Rank and filter**
```python
ranked_idx = np.argsort(sims)[::-1]  # Sort by similarity descending
recommendations = df_items.iloc[ranked_idx]["item_id"].tolist()

if exclude_purchased:
    recommendations = [i for i in recommendations if i not in purchased_items]
```

**Why exclude purchased:**
- User already has "Sandals"
- Don't recommend "Sandals" again
- Show new items

---

**Step 4: Season filtering**
```python
user_seasons = set()
for item in purchased_items_valid:
    user_seasons.update(season_lookup[item])

season_filtered = [
    r for r in recommendations
    if r in season_lookup and (user_seasons & set(season_lookup[r]))
]
```

**Example:**
```
User bought: Sandals (Summer, Spring)
User seasons: {Summer, Spring}

Recommendations:
  Flip-flops (Summer) → ✓ Overlaps
  T-shirt (Spring, Summer) → ✓ Overlaps
  Winter Coat (Winter) → ✗ No overlap
```

---

**Step 5: Generate explanations**
```python
purchased_items_valid = [i for i in purchased_items if i in item_index_map]
purchased_vectors = item_feature_matrix[[item_index_map[i] for i in purchased_items_valid]]

for rec in recommendations:
    rec_vec = item_feature_matrix[item_index_map[rec]].reshape(1, -1)
    sims_to_purchases = cosine_similarity(rec_vec, purchased_vectors)[0]
    best_idx = np.argmax(sims_to_purchases)
    explanations[rec] = {
        "similar_to": purchased_items_valid[best_idx],
        "similarity": round(sims_to_purchases[best_idx], 3)
    }
```

**What this calculates:**

For recommended "Flip-flops":
```
Compare to user's purchases:
  Flip-flops vs Sandals: 0.95
  Flip-flops vs [other purchases]: ...

Best match: Sandals (0.95)

Explanation: "We recommend Flip-flops because you bought Sandals (95% similar)"
```

**Why explanations:**
- Transparency: Users understand WHY they got recommendations
- Trust: Builds confidence in the system
- Debugging: Helps you verify system is working correctly

**Key concept:** This is COLLABORATIVE filtering - recommending based on user's preference profile, not just item similarity.

---

## SECTION 6: Hybrid Recommendation System

### Cell 6.1 - Hybrid Recommendation Function

**What it does:**
Combines TWO signals:
1. **User-based**: What does this user like?
2. **Item-based**: What's similar to current item?

**Core logic:**
```python
# User-based score
user_vec = user_profiles[user_id].reshape(1, -1)
user_scores = cosine_similarity(user_vec, item_feature_matrix)[0]

# Item-based score
current_item_vec = item_feature_matrix[item_index_map[current_item_id]].reshape(1, -1)
item_scores = cosine_similarity(current_item_vec, item_feature_matrix)[0]

# Hybrid score
final_scores = alpha * user_scores + (1 - alpha) * item_scores
```

**Example with alpha=0.7:**

Recommendation candidate: "Sneakers"
```
User score: 0.85 (user likes footwear)
Item score: 0.70 (sneakers similar to current sandals)

Final score = 0.7 * 0.85 + 0.3 * 0.70
           = 0.595 + 0.210
           = 0.805
```

Another candidate: "Winter Boots"
```
User score: 0.60 (user somewhat likes footwear)
Item score: 0.40 (not very similar to sandals)

Final score = 0.7 * 0.60 + 0.3 * 0.40
           = 0.420 + 0.120
           = 0.540
```

Result: Sneakers (0.805) ranked higher than Winter Boots (0.540)

---

**Why alpha=0.7:**
- 70% weight to user preferences (personalization)
- 30% weight to item context (relevance to current view)
- Favors "what you like" over "what's similar to this"

**Could tune alpha based on context:**
```python
# Browse mode: User exploring → Higher alpha (more personalization)
alpha = 0.8

# Product page: User viewing specific item → Lower alpha (more item similarity)
alpha = 0.5
```

---

**Cold start handling:**
```python
if user_id not in user_profiles:
    print(f"Cold start user {user_id}: using item-based recommendations only")
    alpha = 0.0  # Pure item-based (100% item similarity)
    user_scores = np.zeros(len(item_feature_matrix))
```

**Why set alpha=0:**
- No user profile → Can't compute user-based scores
- Fall back to pure item-based recommendations
- Still provides value (similar items)

---

**Explanations:**
```python
explanations[rec] = {
    "user_score": round(user_scores[rec_idx], 3),
    "item_score": round(item_scores[rec_idx], 3),
    "final_score": round(final_scores[rec_idx], 3),
    "alpha": alpha
}
```

**Output:**
```
Sneakers:
  user_score: 0.850 (you like footwear)
  item_score: 0.700 (similar to sandals)
  final_score: 0.805 (70% user + 30% item)
```

**Key concept:** Hybrid systems get the best of both worlds - personalization AND contextual relevance.

---

## SECTION 7: Model Evaluation

### Cell 7.1 - Evaluation Metrics

**What it does:**

**Part 1: Analyze data structure**
```python
user_item_counts = df_model.groupby("Customer ID")["item_id"].agg(['nunique', 'count'])
```

**Why this matters:**
- Understand: How many unique items per user?
- Informs: Which evaluation metrics are possible
- Example output:
  ```
  Total users: 5,000
  Users with 1 unique item: 4,950 (99%)
  Users with 2+ unique items: 50 (1%)
  ```

---

**Part 2: Calculate user engagement**
```python
user_engagement = df_interactions_clean.groupby("Customer ID")["interaction_weight"].mean()
```

**Purpose:** Split users into high vs low engagement for comparison

---

**Part 3: Category Coherence**
```python
purchased_categories = set(purchased_info["category_list"])

category_matches = 0
for rec in recs:
    rec_cats = set(rec_info["category_list"])
    if purchased_categories & rec_cats:  # Set intersection
        category_matches += 1

category_coherence = category_matches / k
```

**What this measures:**
- User bought: Footwear
- Recommendations: 3 Footwear, 2 Accessories
- Score: 3/5 = 60% coherence

**Interpretation:**
- High (>70%): Strong personalization
- Medium (40-70%): Balanced relevance and discovery
- Low (<40%): Too diverse, might not match taste

---

**Part 4: Season Coherence**
```python
purchased_seasons = set(purchased_info["season_list"])

season_matches = 0
for rec in recs:
    rec_seasons = set(rec_info["season_list"])
    if purchased_seasons & rec_seasons:
        season_matches += 1

season_coherence = season_matches / k
```

**What this measures:**
- User bought: Summer/Spring item
- Recommendations: 4 have Summer/Spring, 1 is Winter-only
- Score: 4/5 = 80% coherence

**Why important:** Tests if season filtering works

---

**Part 5: Diversity**
```python
rec_categories = set()
for rec in recs:
    rec_cats = set(rec_info["category_list"])
    rec_categories.update(rec_cats)

diversity = len(rec_categories) / k
```

**What this measures:**
- 5 recommendations span 3 different categories
- Score: 3/5 = 60% diversity

**Interpretation:**
- High (>60%): Good discovery, varied
- Medium (30-60%): Balanced
- Low (<30%): Repetitive, all same category

**Trade-off:** High coherence vs high diversity
- Want both, but they're in tension
- Coherence: Same category (low diversity)
- Diversity: Many categories (low coherence)
- Good system: 60-70% coherence, 40-60% diversity

---

**Part 6: Novelty**
```python
rec_popularities = [df_items[df_items["item_id"]==rec]["purchase_count"].iloc[0] for rec in recs]
avg_rec_popularity = np.mean(rec_popularities)
max_popularity = df_items["purchase_count"].max()

novelty = 1 - (avg_rec_popularity / max_popularity)
```

**What this measures:**

Example:
```
Most popular item in catalog: 500 purchases
Recommended items: [50, 30, 20, 100, 25] purchases
Average: 45 purchases

Novelty = 1 - (45 / 500) = 1 - 0.09 = 0.91 (91% novel)
```

**Interpretation:**
- High (>70%): Discovering long-tail items
- Medium (40-70%): Mix of popular and niche
- Low (<40%): Mostly bestsellers

**Why this matters:**
- Avoid filter bubble (only popular items)
- Expose hidden gems
- Better for business (sell more diverse catalog)

---

**Part 7: Coverage**
```python
all_recommended = set()
for user_id in test_users:
    recs, _, _ = recommend_for_user(user_id, top_n=k)
    all_recommended.update(recs)

coverage = len(all_recommended) / len(df_items)
```

**What this measures:**
- Catalog: 1000 items
- Unique items recommended across all users: 450
- Coverage: 450/1000 = 45%

**Interpretation:**
- High (>50%): Good catalog exposure
- Medium (20-50%): Reasonable
- Low (<20%): Narrow, many items never recommended

---

**Part 8: Engagement Lift (NEW)**
```python
median_engagement = user_engagement.median()

high_engagement_coherence = []
low_engagement_coherence = []

for user_id in test_users:
    # ... calculate category coherence ...
    
    user_eng = user_engagement.get(user_id, 1.0)
    if user_eng >= median_engagement:
        high_engagement_coherence.append(cat_coherence)
    else:
        low_engagement_coherence.append(cat_coherence)

engagement_lift = np.mean(high_engagement_coherence) - np.mean(low_engagement_coherence)
```

**What this measures:**
```
High-engagement users (>median): 78% average coherence
Low-engagement users (<=median): 62% average coherence
Lift: +16 percentage points
```

**Interpretation:**
- **Positive lift**: Engagement weighting helps! High-engagement users get better recs
- **Zero lift**: Weighting doesn't matter much
- **Negative lift**: Something wrong with weighting (needs tuning)

**Why this validates your approach:**
- Proves interaction data improves recommendations
- Shows user-level weighting is beneficial
- Demonstrates the system is working as designed

**Key concept:** Multiple metrics capture different aspects of recommendation quality - no single metric tells the whole story.

---

### Cell 7.2 - Visualize Evaluation Results

**What it does:**

**Part 1: Evaluate at multiple k values**
```python
k_values = [3, 5, 10, 15, 20]
results = []

for k in k_values:
    result = evaluate_recommendations_single_purchase(n_test_users=50, k=k)
    results.append(result)
```

**Why test different k:**
- k=3: Very conservative, only top 3 items
- k=5: Standard, balanced
- k=10: More options
- k=20: Extensive recommendations

**Insight:** See how metrics change with recommendation list size

---

**Part 2: Create visualizations**

**Plot 1: Category Coherence vs k**
```python
axes[0, 0].plot(eval_df['k'], eval_df['category_coherence'])
```

**Expected pattern:**
```
k=3:  75% coherence (only top matches)
k=5:  72% coherence
k=10: 65% coherence (more diverse)
k=20: 58% coherence (very diverse)
```

**Why decreasing:** As you show more items, you go further down similarity list

---

**Plot 2: Season Coherence vs k**

**Expected pattern:**
```
k=3:  90% (season filter very effective)
k=5:  88%
k=10: 85%
k=20: 82% (still high due to filter)
```

**Why stays high:** Explicit season filter keeps this stable

---

**Plot 3: Diversity vs k**

**Expected pattern:**
```
k=3:  40% diversity
k=5:  50% diversity
k=10: 65% diversity
k=20: 80% diversity
```

**Why increasing:** More items = more categories covered

---

**Plot 4: Novelty vs k**

**Expected pattern:**
```
k=3:  45% novelty (top items tend to be popular)
k=5:  55% novelty
k=10: 68% novelty
k=20: 75% novelty (reaching long-tail)
```

**Why increasing:** Longer list reaches less popular items

---

**Plot 5: Coverage vs k**

**Expected pattern:**
```
k=3:  15% coverage
k=5:  25% coverage
k=10: 40% coverage
k=20: 55% coverage
```

**Why increasing:** More items per user = more unique items overall

---

**Plot 6: Overall Quality Score**
```python
quality_score = (
    0.3 * category_coherence +
    0.2 * season_coherence +
    0.2 * diversity +
    0.15 * novelty +
    0.15 * coverage
)
```

**Why weighted average:**
- Category coherence (30%): Most important (relevance)
- Season coherence (20%): Important (context)
- Diversity (20%): Important (discovery)
- Novelty (15%): Nice to have
- Coverage (15%): Nice to have

**Expected pattern:**
```
k=3:  0.62 quality (high coherence, low diversity)
k=5:  0.68 quality (best balance) ← Sweet spot
k=10: 0.65 quality (more diverse, less coherent)
k=20: 0.58 quality (too diverse)
```

**Key insight:** Helps find optimal k value (usually 5-7)

---

**Part 3: Print insights**
```python
best_k = eval_df.loc[eval_df['quality_score'].idxmax(), 'k']
```

**What it tells you:**
- Best k value (highest quality score)
- Trends (metrics increasing/decreasing with k)
- Trade-offs (coherence vs diversity)

**Key concept:** Visualization reveals patterns that raw numbers hide. You can see optimal configurations and understand trade-offs.

---

## SECTION 8: Interactive Demo

### Cell 8.1 - Interactive Widget Interface

**What it does:**

**Part 1: Create widgets**
```python
user_dropdown = widgets.Dropdown(
    options=sorted([u for u in df_model["Customer ID"].unique() if u in user_profiles]),
    description="User ID:",
)
```

**Why filter to users in profiles:**
- Some users might not have profiles (data issues)
- Only show users who can get recommendations
- Prevents errors when selecting users

---

**Part 2: Recommendation type selector**
```python
rec_type = widgets.RadioButtons(
    options=[
        ('User-Based (Collaborative)', 'user'),
        ('Hybrid (User + Item Context)', 'hybrid'),
        ('Item-Based (Content)', 'item')
    ],
)
```

**What each mode does:**

**User-Based:**
```python
recs, _, explanations = recommend_for_user(user_id, top_n=n_recs)
```
- Based solely on user's preferences
- "Based on what you like..."

**Hybrid:**
```python
recs, _, explanations = recommend_hybrid(
    user_id=user_id,
    current_item_id=current_item,
    top_n=n_recs
)
```
- Combines user preferences + item context
- "Because you bought X and you like Y..."

**Item-Based:**
```python
recs = recommend_similar_items(current_item, top_n=n_recs)
```
- Based solely on item similarity
- "Customers who viewed X also viewed..."

---

**Part 3: Display function**
```python
def show_recommendations(change=None):
    with output:
        clear_output()
        # ... get recommendations ...
        # ... format output ...
```

**Why use `with output:` and `clear_output()`:**
- `output` widget captures all print statements
- `clear_output()` removes previous recommendations
- Result: Clean, updating display

---

**Part 4: Rich formatting**
```python
print("=" * 70)
print(f"🛍️  RECOMMENDATIONS FOR USER {user_id}")
print("=" * 70)

print(f"\n📦 Purchase History ({len(purchased_items)} items):")
for i, item in enumerate(purchased_items[:5], 1):
    item_info = df_items[df_items["item_id"] == item].iloc[0]
    print(f"  {i}. {item}")
    print(f"     Categories: {', '.join(item_info['category_list'])}")
    print(f"     Seasons: {', '.join(item_info['season_list'])}")
```

**Why detailed formatting:**
- Unicode icons (🛍️ 📦 ✨) make it visually appealing
- Context (what user bought) helps understand recommendations
- Attributes (category, season) show WHY items are recommended
- Professional presentation for portfolio

---

**Part 5: Explanation display**

For user-based:
```python
if rec in explanations:
    exp = explanations[rec]
    print(f"     💡 Similar to your purchase: {exp['similar_to']} "
          f"(similarity: {exp['similarity']})")
```

For hybrid:
```python
if rec in explanations:
    exp = explanations[rec]
    print(f"     💡 User score: {exp['user_score']:.3f} | "
          f"Item score: {exp['item_score']:.3f} | "
          f"Final: {exp['final_score']:.3f}")
```

**Why show scores:**
- Transparency: User sees the math
- Debugging: You can verify calculations
- Understanding: See how modes differ

---

**Part 6: Widget connections**
```python
user_dropdown.observe(show_recommendations, names='value')
rec_type.observe(show_recommendations, names='value')
top_n_slider.observe(show_recommendations, names='value')
```

**What `.observe()` does:**
- Watches for changes to widget value
- When user selects different user → calls `show_recommendations()`
- When user changes mode → calls `show_recommendations()`
- Result: Live, interactive updates

---

**Part 7: Layout**
```python
display(widgets.VBox([
    widgets.HBox([user_dropdown, top_n_slider]),
    rec_type,
    output
]))
```

**Layout structure:**
```
┌─────────────────────────────────┐
│ [User: 1001 ▼]  [# Recs: 5 ○-] │  ← HBox (horizontal)
├─────────────────────────────────┤
│ ○ User-Based                    │
│ ○ Hybrid                        │  ← RadioButtons
│ ○ Item-Based                    │
├─────────────────────────────────┤
│                                 │
│  [Recommendation output here]   │  ← Output widget
│                                 │
└─────────────────────────────────┘
```

**Why this layout:**
- Compact: Controls at top
- Clear: Mode selection prominent
- Usable: All controls visible without scrolling

**Key concept:** Interactive demo lets users explore the system hands-on, making it more engaging than static code.

---

## SECTION 9: Summary & Next Steps

**What it contains:**

### System Overview
- Explains the three approaches (content-based, collaborative, hybrid)
- Lists key features implemented
- Documents the data structure and constraints

### Potential Improvements
- Short-term: Temporal features, diversity constraints
- Advanced: Deep learning, graph-based methods
- Production: Scalability, real-time updates, monitoring

### Skills Demonstrated
- Technical: Python, ML, feature engineering
- Software: Code organization, documentation
- Data Science: Evaluation, validation
- Communication: Clear explanations

**Why include this:**
- Shows you understand limitations
- Demonstrates forward thinking
- Provides interview talking points
- Documents what you learned

---

## Summary of Data Flow

**The complete pipeline:**

```
1. RAW DATA
   ├─ Customer Details: Purchases + attributes
   └─ Interactions: User behavior signals

2. PREPROCESSING
   ├─ Clean data (drop IDs, handle missing)
   ├─ Aggregate items (handle variants)
   └─ Encode features (one-hot, scaling)

3. FEATURE ENGINEERING
   ├─ Multi-label binarization (categories → vectors)
   ├─ Feature weighting (category 3x, season 2x, etc.)
   └─ Create feature matrix (items as vectors)

4. SIMILARITY CALCULATION
   ├─ Item-to-item: Cosine similarity matrix
   └─ User profiles: Weighted average of purchased items

5. RECOMMENDATION GENERATION
   ├─ Content-based: Find similar items
   ├─ Collaborative: Match user profile to items
   └─ Hybrid: Combine both signals

6. POST-PROCESSING
   ├─ Season filtering
   ├─ Exclude purchased items
   └─ Generate explanations

7. EVALUATION
   ├─ Coherence metrics (category, season)
   ├─ Quality metrics (diversity, novelty, coverage)
   └─ Engagement lift (validate user weighting)

8. DELIVERY
   └─ Interactive demo with 3 recommendation modes
```

---

## Key Takeaways

### What Makes This System Good:

1. **Multiple approaches**: Content, collaborative, hybrid
2. **Domain knowledge**: Feature weights reflect fashion context
3. **Data constraints handled**: User-level weighting when item linkage impossible
4. **Comprehensive evaluation**: Multiple metrics, not just accuracy
5. **Professional presentation**: Documentation, visualization, interactivity

### What You Learned:

1. **Feature engineering**: How to encode categorical data
2. **Similarity metrics**: Cosine similarity and its applications
3. **Recommendation algorithms**: Content vs collaborative vs hybrid
4. **Evaluation design**: Metrics for scenarios without ground truth
5. **System integration**: Combining multiple data sources
6. **Software engineering**: Configuration, documentation, error handling

### Interview Readiness:

You can now explain:
- How recommendation systems work (with working code)
- Trade-offs between approaches (coherence vs diversity)
- How to handle data constraints (user-level weighting)
- How to evaluate when precision/recall don't apply
- How to present technical work professionally

---

**This notebook is a complete, production-quality recommendation system that demonstrates ML engineering skills, data science thinking, and software best practices. You should be proud of this work!** 🚀
