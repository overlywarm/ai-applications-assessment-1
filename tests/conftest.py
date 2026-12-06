import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
# The prediction package (attrition_risk/) lives at the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
