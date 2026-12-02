"""Central settings for the dashboard: file locations and fixed values."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "bank.csv"            # the dataset (separator ;)
REPO_MODEL = BASE_DIR / "model.joblib"       # model saved by train_model.py
PLAIN_MODEL = BASE_DIR / "model_plain.json"  # same model as plain numbers (made by export_plain_model.py)
EXPORT_SCRIPT = BASE_DIR / "export_plain_model.py"
OUTPUTS_DIR = BASE_DIR / "outputs"           # charts and tables from train_model.py
TRAIN_SCRIPT = BASE_DIR / "train_model.py"   # your original training script
APP_DATA = BASE_DIR / "app_data"             # used only if the model must be retrained
DB_PATH = BASE_DIR / "instance" / "history.db"

# Same assumed business numbers as train_model.py (they are assumptions, not data)
COST_PER_CALL = 5
PROFIT_PER_DEPOSIT = 60

MAX_UPLOAD_BYTES = 5 * 1024 * 1024           # 5 MB upload limit
MAX_RANK_ROWS = 50000

# The 15 input fields, in the order the model was trained on.
# kind = "number" or "choice". Choices are filled in from the saved encoders.
FIELDS = [
    {"name": "age", "label": "Age", "kind": "number", "min": 18, "max": 100, "default": 40,
     "help": "Age in years"},
    {"name": "job", "label": "Job", "kind": "choice", "default": "management",
     "help": "Type of job"},
    {"name": "marital", "label": "Marital status", "kind": "choice", "default": "married",
     "help": "Marital status"},
    {"name": "education", "label": "Education", "kind": "choice", "default": "secondary",
     "help": "Education level"},
    {"name": "default", "label": "Credit in default?", "kind": "choice", "default": "no",
     "help": "Has credit in default?"},
    {"name": "balance", "label": "Yearly balance (euros)", "kind": "number",
     "min": -20000, "max": 500000, "default": 1000, "help": "Average yearly balance in euros"},
    {"name": "housing", "label": "Housing loan?", "kind": "choice", "default": "yes",
     "help": "Has a housing loan?"},
    {"name": "loan", "label": "Personal loan?", "kind": "choice", "default": "no",
     "help": "Has a personal loan?"},
    {"name": "contact", "label": "Contact type", "kind": "choice", "default": "cellular",
     "help": "How the customer was contacted"},
    {"name": "day", "label": "Day of month", "kind": "number", "min": 1, "max": 31,
     "default": 15, "help": "Day of month of last contact (1-31)"},
    {"name": "month", "label": "Month", "kind": "choice", "default": "may",
     "help": "Month of last contact"},
    {"name": "campaign", "label": "Contacts in this campaign", "kind": "number",
     "min": 1, "max": 100, "default": 2, "help": "Number of contacts in this campaign"},
    {"name": "pdays", "label": "Days since last contact", "kind": "number",
     "min": -1, "max": 1000, "default": -1,
     "help": "Days since last campaign contact (-1 = never contacted)"},
    {"name": "previous", "label": "Earlier contacts", "kind": "number",
     "min": 0, "max": 100, "default": 0, "help": "Number of contacts before this campaign"},
    {"name": "poutcome", "label": "Previous campaign outcome", "kind": "choice",
     "default": "unknown", "help": "Outcome of the previous campaign"},
]
