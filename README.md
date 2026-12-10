# 🚀 SentinelOps
### AI-Powered AIOps & Predictive Maintenance Platform

SentinelOps is an AI-powered IT Operations and Predictive Maintenance platform designed to monitor system health, detect anomalies, investigate potential root causes, and support proactive maintenance decisions using machine learning.

The platform combines system monitoring, industrial predictive maintenance, anomaly detection, intelligent alerting, and security monitoring through an interactive Streamlit dashboard.

---

## 🎯 Key Features

### 1. System Monitoring
- CPU utilization monitoring
- RAM and memory availability tracking
- Disk usage monitoring
- Network upload and download tracking
- System uptime monitoring

### 2. AI-Based Anomaly Detection
- Isolation Forest machine learning algorithm
- Automated identification of unusual system behaviour
- Anomaly result generation
- Historical anomaly tracking

### 3. Root Cause Analysis
- Automated investigation of detected anomalies
- Potential root-cause identification
- Evidence-based investigation reports
- Recommended corrective actions

### 4. Intelligent Alert Management
- Critical, High and other severity levels
- Automated alert generation
- SQLite-based alert storage
- Alert history tracking

### 5. Predictive Maintenance
- AI4I 2020 industrial predictive-maintenance dataset
- Machine failure prediction
- XGBoost and Random Forest models
- Industrial anomaly detection
- Maintenance risk analysis

### 6. Security Monitoring
- Windows event monitoring
- Security event analysis
- Security alert generation

### 7. Interactive Dashboard
- Streamlit-based interface
- System health analytics
- Machine learning predictions
- Risk analytics
- Maintenance insights
- Dataset exploration

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Dashboard | Streamlit |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Predictive Models | XGBoost, Random Forest |
| Anomaly Detection | Isolation Forest |
| Visualization | Plotly |
| Explainable AI | SHAP (optional) |
| Database | SQLite |
| System Monitoring | Psutil |
| Version Control | Git, GitHub |

---

## 📂 Project Structure

```text
SentinelOps/
│
├── authentication/
│   ├── access_control.py
│   ├── auth_manager.py
│   └── session_manager.py
│
├── dashboard/
│   └── app.py
│
├── database/
│   └── db_manager.py
│
├── models/
│   └── isolation_forest_system.joblib
│
├── monitoring/
│   ├── alert_engine.py
│   ├── anomaly_detector.py
│   ├── email_notifier.py
│   ├── health_analyzer.py
│   ├── metrics_logger.py
│   ├── process_monitor.py
│   ├── root_cause_analyzer.py
│   └── system_monitor.py
│
├── security/
│   ├── security_alerts.py
│   ├── security_analyzer.py
│   └── windows_event_monitor.py
│
├── data/
├── outputs/
├── api/
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/Satishpatil2006/SentinelOps.git
cd SentinelOps
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

If a requirements.txt file is available:

```bash
python -m pip install -r requirements.txt
```

### 4. Launch the dashboard

```bash
python -m streamlit run dashboard/app.py
```

---

## 🧠 Machine Learning

SentinelOps incorporates machine learning techniques for operational monitoring and predictive maintenance.

- Isolation Forest: Detects unusual system behaviour.
- XGBoost: Supports industrial machine-failure prediction.
- Random Forest: Provides an additional predictive modelling approach.
- SHAP: Optional model explainability.

---

## 🔬 Project Status

**Status: Active Development**

Core monitoring, anomaly detection, root-cause analysis, alert generation, database management, and industrial predictive-maintenance components have been developed.

Further integration, testing, documentation, and enhancements are ongoing.

---

## 🗺️ Future Roadmap

- [ ] Complete real-time dashboard integration
- [ ] Advanced process-level monitoring
- [ ] Enhanced alert management
- [ ] Security monitoring integration
- [ ] Email notification improvements
- [ ] Advanced predictive analytics
- [ ] Model performance monitoring
- [ ] Deployment and production-readiness testing

---

## 👨‍💻 Developer

**Satish Patil**

Artificial Intelligence & Data Science Engineering Student

GitHub: https://github.com/Satishpatil2006

LinkedIn: https://www.linkedin.com/in/satish-patil-6b555a330/

---

## ⚠️ Disclaimer

SentinelOps is an experimental AI & Data Science project developed for learning and research purposes. Predictions and root-cause findings are decision-support outputs and should not replace professional system administration or physical equipment inspections.

---

⭐ If you find this project interesting, consider giving the repository a star!