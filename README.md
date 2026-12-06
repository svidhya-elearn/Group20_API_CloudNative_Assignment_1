
# Group20 – Telco Customer Churn DataOps Pipeline

## Project Overview
An API-driven cloud-native DataOps pipeline using Prefect Cloud and the IBM Telco Customer Churn dataset.

## Technologies
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Prefect Cloud

## Pipeline Activities
1. Load Telco Customer Churn dataset
2. Data preprocessing
3. Data quality checks
4. Exploratory Data Analysis
5. Correlation analysis
6. Publish execution summary and correlation table as Prefect artifacts

## Project Structure
- flows/: Prefect flow implementation
- data/: Input dataset
- outputs/: Generated results

## Deployment
The flow is deployed through Prefect Cloud using the GitHub repository as its source.
