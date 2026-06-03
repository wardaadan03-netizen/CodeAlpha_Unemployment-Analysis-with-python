# 🏆 Employment Intelligence System: Unemployment Analysis in India

An end-to-end data science project that analyzes unemployment trends in India during the COVID-19 pandemic using Python, data visualization, statistical analysis, and an interactive Streamlit dashboard.

## 📌 Project Overview

This project explores unemployment patterns across Indian states and regions before and during the COVID-19 pandemic. The analysis focuses on identifying trends, regional differences, and the economic impact of the pandemic through data cleaning, exploratory data analysis (EDA), visualization, and dashboard development.

## 🎯 Objectives

* Analyze unemployment rate trends across India.
* Study the impact of COVID-19 on unemployment levels.
* Compare unemployment patterns across states.
* Examine rural and urban employment differences.
* Create interactive visualizations and dashboards.
* Generate insights that can support policy and economic decision-making.

## 🛠️ Technologies Used

### Programming Language

* Python

### Libraries

* Pandas
* NumPy
* Matplotlib
* Plotly
* Streamlit

### Development Tools

* Jupyter Notebook
* VS Code
* Git & GitHub

## 📂 Project Structure

```text
Employment_Intelligence_System/
│
├── data/
│   ├── Unemployment in India.csv
│   └── Unemployment_Rate_upto_11_2020.csv
│
├── src/
│   ├── data_loader.py
│   ├── analysis.py
│   ├── visualization.py
│   └── main.py
│
├── dashboard/
│   └── app.py
│
├── outputs/
│   ├── figures/
│   └── reports/
│
├── requirements.txt
├── run.py
└── README.md
```

## 📊 Analysis Performed

### Data Cleaning

* Removed missing values
* Standardized column names
* Converted date fields into proper datetime format
* Handled inconsistent records

### Exploratory Data Analysis

* National unemployment trends
* State-wise unemployment comparison
* Rural vs Urban unemployment analysis
* Labour participation rate analysis
* COVID-19 impact assessment

### Visualizations

* Line Charts
* Bar Charts
* Heatmaps
* Scatter Plots
* Interactive Plotly Charts

## 🚀 Running the Project

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Analysis

```bash
python run.py
```

### Launch Dashboard

```bash
streamlit run dashboard/app.py
```

## 📈 Key Insights

* Unemployment rates increased significantly during the COVID-19 lockdown period.
* Several states experienced higher unemployment spikes than the national average.
* Urban regions showed stronger short-term impacts compared to many rural regions.
* Labour participation rates also fluctuated during the pandemic period.

## 📊 Dashboard Features

* Interactive unemployment trend analysis
* State-wise filtering
* Regional comparisons
* COVID-19 impact visualization
* Dynamic charts and graphs

## 💼 Skills Demonstrated

* Data Cleaning
* Exploratory Data Analysis (EDA)
* Data Visualization
* Statistical Analysis
* Dashboard Development
* Python Programming
* Git & GitHub
* Data Storytelling

## 📚 Dataset

The project uses publicly available unemployment datasets for India covering state-wise unemployment rates, labour participation rates, and employment estimates during 2019–2020.

## 🔮 Future Improvements

* Time Series Forecasting
* Machine Learning-Based Prediction Models
* State Risk Classification
* Automated Report Generation
* Cloud Deployment

## 🤝 Contributing

Contributions are welcome through pull requests and issue submissions.

## 📝 License

This project is licensed under the MIT License.

## ⭐ Acknowledgments

* Kaggle for providing the unemployment datasets.
* Open-source Python community for analytical tools and libraries.
