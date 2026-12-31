# Project Proposal – Applied AI Deployment

**Project Title:** End-to-End Telecom Customer Churn Prediction and AI-Powered Retention Recommendation System

**Student:** 268319H

## 1. Problem Statement

Telecommunication companies face significant revenue losses due to customer churn. Identifying customers who are likely to discontinue their services enables organisations to implement proactive customer retention strategies.

## 2. Project Objective

The objective is to develop and deploy an end-to-end AI solution that predicts telecom customer churn using machine learning and generates personalised retention recommendations using a managed foundation model.

## 3. Dataset

The publicly available IBM Telco Customer Churn dataset will be used to train and evaluate a binary classification model based on customer demographics, subscription information, service usage and billing characteristics.

## 4. Proposed Solution

### Machine Learning Component

- Automated data preprocessing and model training using Azure Machine Learning.
- Model evaluation using accuracy, precision, recall, F1-score and ROC-AUC.
- Automated quality gates to prevent unsuitable models from being registered.
- Model registration, versioning and deployment through an authenticated inference endpoint.
- Separate training and deployment workflows using GitHub Actions.

### Foundation Model Component

- Integration with a managed foundation model using Microsoft Foundry.
- Generation of customer retention recommendations based on churn predictions and relevant customer characteristics.
- Personally identifiable information protection, input validation, output validation and safety guardrails.
- Graceful failure handling when the foundation model service is unavailable.

## 5. Technologies

- Microsoft Azure
- Azure Machine Learning
- Microsoft Foundry
- Python and Scikit-learn
- MLflow
- GitHub and GitHub Actions
- Visual Studio Code

## 6. Expected Outcomes

A reproducible, cloud-based AI deployment solution demonstrating automated machine learning pipelines, model governance, secure inference, foundation model integration, CI/CD, responsible AI practices and operational reliability.

The completed solution will include source code, architecture documentation, testing evidence and deployment instructions.