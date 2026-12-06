# Not accepted as inputs (removed after the fairness audit).
EXCLUDED_SENSITIVE = ["Age", "Gender", "MaritalStatus"]

# Text columns and the categories seen in training.
CATEGORIES = {
    "BusinessTravel": ["Non-Travel", "Travel_Frequently", "Travel_Rarely"],
    "Department": ["Human Resources", "Research & Development", "Sales"],
    "EducationField": [
        "Human Resources",
        "Life Sciences",
        "Marketing",
        "Medical",
        "Other",
        "Technical Degree",
    ],
    "JobRole": [
        "Healthcare Representative",
        "Human Resources",
        "Laboratory Technician",
        "Manager",
        "Manufacturing Director",
        "Research Director",
        "Research Scientist",
        "Sales Executive",
        "Sales Representative",
    ],
    "OverTime": ["No", "Yes"],
}

# Plausible (min, max) for each numeric column.
NUMERIC_RANGES = {
    "DailyRate": (1, 100_000),
    "DistanceFromHome": (0, 200),
    "Education": (1, 5),
    "EnvironmentSatisfaction": (1, 4),
    "HourlyRate": (1, 10_000),
    "JobInvolvement": (1, 4),
    "JobLevel": (1, 5),
    "JobSatisfaction": (1, 4),
    "MonthlyIncome": (1, 1_000_000),
    "MonthlyRate": (1, 1_000_000),
    "NumCompaniesWorked": (0, 50),
    "PercentSalaryHike": (0, 100),
    "PerformanceRating": (1, 4),
    "RelationshipSatisfaction": (1, 4),
    "StockOptionLevel": (0, 3),
    "TotalWorkingYears": (0, 60),
    "TrainingTimesLastYear": (0, 50),
    "WorkLifeBalance": (1, 4),
    "YearsAtCompany": (0, 60),
    "YearsInCurrentRole": (0, 60),
    "YearsSinceLastPromotion": (0, 60),
    "YearsWithCurrManager": (0, 60),
}

# Column order used when the pipeline was fitted (the raw columns minus dropped ones).
FEATURE_COLUMNS = [
    "BusinessTravel",
    "DailyRate",
    "Department",
    "DistanceFromHome",
    "Education",
    "EducationField",
    "EnvironmentSatisfaction",
    "HourlyRate",
    "JobInvolvement",
    "JobLevel",
    "JobRole",
    "JobSatisfaction",
    "MonthlyIncome",
    "MonthlyRate",
    "NumCompaniesWorked",
    "OverTime",
    "PercentSalaryHike",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]

# Risk bands shown to HR reviewers instead of a raw score.
HIGH_BAND = 0.70
