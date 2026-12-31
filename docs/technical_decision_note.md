# Technical Decision Note

**Project:** End-to-End Telecom Customer Churn Prediction and AI-Powered Retention Recommendation System  
**Student Registration Number:** 268319H

### 1. Architecture and technology selection

The solution combines Azure Machine Learning, GitHub Actions, Google Gemini and Streamlit to deliver an end-to-end AI system. Azure ML provides managed training, experiment tracking, model registration and authenticated inference. GitHub Actions separates model training and deployment workflows, while Streamlit provides an interactive interface for demonstrating the integrated solution.

### 2. Machine learning model selection

Logistic Regression, Random Forest and Gradient Boosting were evaluated using cross-validation. Gradient Boosting was selected based on its superior cross-validation ROC-AUC. The deployed model achieved 80.62% accuracy, 84.34% ROC-AUC, 67.35% precision, 52.41% recall and 58.95% F1-score. Automated quality gates prevent models that fail the configured acceptance criteria from being registered. The thresholds were established as prototype acceptance criteria after initial experimentation.

### 3. Foundation model selection

Google Gemini 3.5 Flash-Lite was selected following managed foundation model accessibility constraints in Azure. Gemini generates contextual retention recommendations using the actual churn prediction and minimized customer information. Separating predictive inference from recommendation generation improves modularity and allows independent management of both components.

### 4. Security, reliability and deployment

GitHub Actions uses OpenID Connect for Azure authentication without storing a long-lived Azure client secret. The Azure inference endpoint requires authentication. Input validation, data minimization, prompt injection detection, strict local output schema validation and mandatory human approval indicators reduce foundation model risks. A deterministic fallback provides advisory recommendations when foundation model generation fails.

### 5. Validation and implementation evidence

The solution successfully passed 46 automated tests, 13 integration assertions and seven live endpoint security checks. Both successful model acceptance and deliberate quality gate rejection were demonstrated. Live Azure ML predictions, Gemini recommendations and simulated foundation model failure recovery were verified through the integrated application.

### 6. Trade-offs and limitations

The cross-cloud architecture introduces additional network latency and external service dependencies. The model's moderate recall limits its ability to identify all customers at risk of churn. The guardrails provide prototype-level protection rather than comprehensive production security. Human approval is represented as a mandatory recommendation requirement, not an implemented approval workflow. Model version 1 is retained as a rollback candidate, although live rollback has not been performed.

The solution prioritizes reproducibility, controlled deployment, operational reliability and responsible AI-assisted decision-making within the project constraints.