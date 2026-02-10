# E-Commerce Recommendation System

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> A production-ready hybrid recommendation engine combining collaborative filtering and content-based approaches, designed to handle real-world e-commerce data constraints.

## 🎯 Overview

This recommendation system tackles a realistic scenario often overlooked in tutorials: **building personalized recommendations when you only have one purchase per customer** and behavioral data that can't be linked to specific items.

**Key Innovation:** User-level behavioral weighting integrates interaction data (views, likes, purchases) to improve recommendations even when item-level linkage is impossible.

### Business Context

- **Single purchase per customer** in transaction history
- **Separate interaction dataset** with views/likes but no item mapping
- **Need for personalization** despite limited purchase data
- **Real-world constraint** common in e-commerce startups and data warehouses

## ✨ Features

### Three Recommendation Approaches

1. **Content-Based Filtering**
   - Weighted feature similarity (Category 3x, Season 2x, Color 1x, Size 0.5x, Price 0.5x)
   - Season-aware filtering for contextual relevance
   - Item-to-item recommendations: "Customers who viewed this also liked..."

2. **Collaborative Filtering**
   - User preference profiles from purchase history
   - **Novel user-level engagement weighting** from interaction data
   - Cold start handling with popularity-based fallback

3. **Hybrid System**
   - Configurable blend (default: 70% user preferences, 30% item similarity)
   - Combines personalization with contextual relevance
   - Explainable scores showing contribution of each signal

### Custom Evaluation Framework

Traditional precision@k doesn't work with single-purchase data. Solution: Multi-dimensional quality metrics.

| Metric | Typical Score | Meaning |
|--------|---------------|---------|
| **Category Coherence** | 65-85% | Recommendations match user's category preference |
| **Season Coherence** | 75-95% | Seasonal filtering effectiveness |
| **Diversity** | 40-60% | Balance between relevance and discovery |
| **Novelty** | 50-70% | Long-tail item discovery vs. popularity bias |
| **Coverage** | 20-40% | Catalog exposure across all users |
| **Engagement Lift** | +10-20% | High-engagement users get better recommendations |

## 🚀 Quick Start

### Installation
```bash
# Clone repository
git clone https://github.com/DylanMcD91/Ecommerce_Recommendation_System.git
cd Ecommerce_Recommendation_System

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook notebooks/recommendation_system_final.ipynb
```

The notebook automatically downloads the dataset from Kaggle.

### Interactive Demo

The notebook includes an interactive widget to explore recommendations:
- Select any user
- Choose recommendation mode (User-based, Item-based, or Hybrid)
- Adjust number of recommendations
- See explanations for each recommendation

## 📊 Results

Evaluated on 100 test users with 5 recommendations each:

- **72.5%** category coherence (strong personalization)
- **88.3%** season coherence (effective filtering)
- **52.1%** diversity (good balance)
- **61.8%** novelty (healthy mix of popular and niche)
- **28.4%** catalog coverage (broad exposure)
- **+16.2%** engagement lift (validates user weighting)

## 🛠️ Technical Stack

- **Python 3.9+**
- **pandas & numpy**: Data manipulation
- **scikit-learn**: Feature encoding, scaling, similarity metrics
- **matplotlib & seaborn**: Visualization
- **Jupyter**: Interactive development
- **kagglehub**: Dataset management

## 📁 Project Structure
```
.
├── notebooks/
│   ├── recommendation_system_final.ipynb       # Main implementation
│   └── recommendation_system_educational.ipynb # Heavily commented version
├── docs/
│   ├── CELL_BY_CELL_EXPLANATION.md            # Complete code walkthrough
│   └── ...                                     # Additional documentation
├── images/                                     # Evaluation plots, screenshots
├── data/
│   └── README.md                               # Dataset instructions
├── requirements.txt                            # Dependencies
└── README.md                                   # This file
```

## 📚 Documentation

- **[Complete Code Walkthrough](docs/CELL_BY_CELL_EXPLANATION.md)**: Line-by-line explanation of every cell
- **[Educational Notebook](notebooks/recommendation_system_educational.ipynb)**: Heavily annotated version for learning

## 🎓 Key Learnings

This project demonstrates:

**Machine Learning:**
- Multi-label categorical encoding for high-dimensional data
- Feature engineering with domain knowledge
- Similarity-based recommendation algorithms
- Evaluation design without traditional ground truth

**Data Engineering:**
- Handling incomplete data linkage between datasets
- User-level aggregation strategies
- Scalable feature matrix operations

**Software Engineering:**
- Modular, well-documented code
- Configuration management
- Interactive visualization
- Professional project structure

## 🔮 Future Enhancements

**Short-term:**
- Temporal weighting (recent interactions matter more)
- Diversity constraints in generation
- A/B testing framework

**Advanced:**
- Matrix factorization (SVD/ALS)
- Neural collaborative filtering
- Graph-based recommendations
- Deep learning embeddings

**Production:**
- REST API with FastAPI
- Redis caching for real-time serving
- Dockerized deployment
- Model monitoring and drift detection

## 👤 Contact

**Dylan McDowell**

- 📧 Email: dylan.mcdowell91@gmail.com
- 💼 LinkedIn: www.linkedin.com/in/dylan-mcdowell-59943324a

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Dataset:** [E-commerce Sales Data 2023-24](https://www.kaggle.com/datasets/ahmedaliraja/e-commerece-sales-data-2023-24) by Ahmed Ali Raja
- **Inspiration:** Production recommendation systems at Netflix, Amazon, Spotify

---

⭐ **If you found this helpful, please star this repository!**# Ecommerce_Recommendation_System
Hybrid recommendation engine using collaborative and content-based filtering.
