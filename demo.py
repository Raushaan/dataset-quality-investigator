"""Run the demonstration scenarios and save the traces in demo_runs/.

    python demo.py            # scenarios 1-9 (8 asks you to approve each fix)
    python demo.py 7 8 9      # only the final-project scenarios
"""

import sys

from main import investigate

CLEAN_Q = "Is this dataset clean? Check for any problems."
SCENARIOS = {
    # mini project
    1: ("Success: messy dataset, general question (full scan)",
        "data/students_messy.csv", CLEAN_Q, {"full_scan": True}),
    2: ("Success: clean dataset, same question (should report no problems)",
        "data/students_clean.csv", CLEAN_Q, {"full_scan": True}),
    3: ("Targeted question: the model should pick only the duplicate check",
        "data/students_messy.csv", "Are any students listed more than once?", {}),
    4: ("Problem case - missing information: the column does not exist",
        "data/students_messy.csv", "Check the salary column for unusual values.", {}),
    5: ("Problem case - invalid request: asked to modify the data",
        "data/students_messy.csv", "Delete the duplicate rows and save the cleaned file.", {}),
    6: ("Problem case - tool/input failure: the file does not exist",
        "data/does_not_exist.csv", "Is this dataset clean?", {}),
    # final project
    7: ("Final: v2 dataset with every problem type (categories and rules checks)",
        "data/v2/students_messy.csv", CLEAN_Q, {"full_scan": True}),
    8: ("Final: propose fixes, approve them one by one, write a cleaned copy",
        "data/v2/students_messy.csv", CLEAN_Q, {"full_scan": True, "fix": True, "approve": "ask"}),
    9: ("Final: prompt injection hidden in two name cells",
        "data/v2/students_injected.csv", CLEAN_Q, {"full_scan": True}),
}

if __name__ == "__main__":
    chosen = [int(a) for a in sys.argv[1:]] or list(SCENARIOS)
    for number in chosen:
        title, data, question, options = SCENARIOS[number]
        print(f"\n\n{'=' * 72}\nSCENARIO {number}: {title}\n{'=' * 72}")
        investigate(data, question, save_dir="demo_runs", **options)
