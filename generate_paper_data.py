"""
Generate a starter real-world dataset for the final paper.

Creates:
  paper_data/documents/   - 6 enterprise policy text files
  paper_data/tables/      - 4 CSV tables (employees, sales, projects, expenses)
  paper_questions.jsonl   - 50 labelled questions (25 rag, 25 nl2sql)

All gold answers / SQL are derived directly from the generated content so the
labels are guaranteed to be correct.
"""
from __future__ import annotations

import csv
import json
import os
import random
import sqlite3
from datetime import datetime, timedelta

from faker import Faker

faker = Faker()
random.seed(42)
faker.seed_instance(42)

ROOT = os.path.dirname(os.path.abspath(__file__))
DOC_DIR = os.path.join(ROOT, "paper_data", "documents")
TABLE_DIR = os.path.join(ROOT, "paper_data", "tables")
QUESTIONS_PATH = os.path.join(ROOT, "paper_questions.jsonl")

os.makedirs(DOC_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)

# ------------------------------------------------------------------ documents
DOCS = {
    "leave_policy.txt": """Annual Leave and Remote Work Policy

Full-time employees receive 24 days of paid annual leave per year. Leave is accrued monthly at a rate of two days per month.
Up to 5 unused leave days may be carried over into the next calendar year. Any additional unused days are forfeited.
Employees must request leave at least 10 working days in advance and obtain manager approval.
Remote workers must be reachable during core hours (10:00 to 16:00) and attend all scheduled video meetings.
""",
    "expense_policy.txt": """Expense Reimbursement Policy

Valid expense claims are reimbursed within 30 days of a valid claim submission.
Meals and entertainment are reimbursable up to $50 per person per day.
Receipts are required for any individual expense above $25.
Business travel must be pre-approved by the employee's direct manager.
""",
    "it_security_policy.txt": """IT Security Policy

Passwords must be at least 12 characters long and changed every 90 days.
All employees must use multi-factor authentication (MFA) on all company systems.
Company laptops must have full-disk encryption enabled and be locked when unattended.
Phishing emails must be reported to the Security Operations Center within 4 hours.
""",
    "remote_work_policy.txt": """Remote Work Policy

Employees may work remotely up to three days per week with manager approval.
A secure VPN connection is required when accessing internal systems from outside the office.
Remote employees must maintain a dedicated workspace and ensure confidential information is not visible to others.
""",
    "code_of_conduct.txt": """Code of Conduct

Employees may not accept gifts valued above $100 from vendors or business partners.
Conflicts of interest must be disclosed to the Ethics Office within 10 business days.
All employees are expected to treat colleagues with respect and report harassment immediately.
""",
    "benefits_policy.txt": """Employee Benefits Policy

The company provides a health insurance allowance of $300 per month for each full-time employee.
Employees receive a gym allowance of $40 per month.
Parental leave is 16 weeks at full pay for the primary caregiver.
""",
}

for name, text in DOCS.items():
    with open(os.path.join(DOC_DIR, name), "w", encoding="utf-8") as fh:
        fh.write(text)

# -------------------------------------------------------------------- tables
def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def rand_date(start, end):
    delta = end - start
    return (start + timedelta(days=random.randint(0, delta.days))).strftime("%Y-%m-%d")


departments = ["Sales", "Engineering", "HR", "Marketing", "Finance"]
roles = {
    "Sales": ["Sales Rep", "Sales Manager", "Account Executive"],
    "Engineering": ["Software Engineer", "Engineering Manager", "DevOps Engineer"],
    "HR": ["HR Specialist", "HR Manager", "Recruiter"],
    "Marketing": ["Marketing Analyst", "Marketing Manager", "Content Writer"],
    "Finance": ["Financial Analyst", "Accountant", "Finance Manager"],
}
locations = ["New York", "London", "Berlin", "Remote"]

employees = []
for i in range(1, 21):
    dept = random.choice(departments)
    role = random.choice(roles[dept])
    salary = random.randrange(50000, 150000, 5000)
    employees.append({
        "id": i,
        "first_name": faker.first_name(),
        "last_name": faker.last_name(),
        "department": dept,
        "role": role,
        "salary": salary,
        "start_date": rand_date(datetime(2019, 1, 1), datetime(2024, 6, 1)),
        "location": random.choice(locations),
    })
write_csv(os.path.join(TABLE_DIR, "employees.csv"), employees,
          ["id", "first_name", "last_name", "department", "role", "salary", "start_date", "location"])

products = ["Widget", "Gadget", "Thingama", "Doohickey"]
regions = ["North", "South", "East", "West"]
quarters = ["Q1", "Q2", "Q3", "Q4"]
sales = []
for i in range(1, 41):
    sales.append({
        "id": i,
        "region": random.choice(regions),
        "product": random.choice(products),
        "quarter": random.choice(quarters),
        "revenue": random.randrange(2000, 12000, 500),
        "units": random.randrange(50, 600, 10),
    })
write_csv(os.path.join(TABLE_DIR, "sales.csv"), sales,
          ["id", "region", "product", "quarter", "revenue", "units"])

project_statuses = ["active", "completed", "on_hold"]
projects = []
for i in range(1, 16):
    start = datetime(2023, 1, 1) + timedelta(days=random.randint(0, 400))
    end = start + timedelta(days=random.randint(60, 300))
    projects.append({
        "project_id": f"P{i:03d}",
        "name": faker.catch_phrase(),
        "department": random.choice(departments),
        "budget": random.randrange(50000, 500000, 10000),
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "status": random.choice(project_statuses),
    })
write_csv(os.path.join(TABLE_DIR, "projects.csv"), projects,
          ["project_id", "name", "department", "budget", "start_date", "end_date", "status"])

expense_categories = ["travel", "meals", "office", "software", "training"]
expenses = []
for i in range(1, 51):
    expenses.append({
        "expense_id": i,
        "employee_id": random.randint(1, 20),
        "category": random.choice(expense_categories),
        "amount": random.randrange(20, 500, 5),
        "date": rand_date(datetime(2024, 1, 1), datetime(2024, 12, 31)),
        "approved": random.choice(["true", "false"]),
    })
write_csv(os.path.join(TABLE_DIR, "expenses.csv"), expenses,
          ["expense_id", "employee_id", "category", "amount", "date", "approved"])

# ----------------------------------------------------------- question helpers
def exec_sql(sql):
    conn = sqlite3.connect(":memory:")
    # load tables
    for table, path in [
        ("employees", os.path.join(TABLE_DIR, "employees.csv")),
        ("sales", os.path.join(TABLE_DIR, "sales.csv")),
        ("projects", os.path.join(TABLE_DIR, "projects.csv")),
        ("expenses", os.path.join(TABLE_DIR, "expenses.csv")),
    ]:
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
            cols = reader.fieldnames
            cur = conn.cursor()
            types = []
            for c in cols:
                sample = next((r[c] for r in rows if r[c] not in ("", None)), "")
                try:
                    int(sample)
                    types.append("INTEGER")
                except Exception:
                    try:
                        float(sample)
                        types.append("REAL")
                    except Exception:
                        types.append("TEXT")
            cur.execute(f"CREATE TABLE {table} ({', '.join(f'{c} {t}' for c, t in zip(cols, types))})")
            cur.executemany(
                f"INSERT INTO {table} VALUES ({', '.join('?' for _ in cols)})",
                [[r[c] for c in cols] for r in rows]
            )
    conn.commit()
    cur = conn.execute(sql)
    rows = cur.fetchall()
    cols = [d[0] for d in cur.description] if cur.description else []
    conn.close()
    return cols, rows


def fmt_answer(cols, rows):
    if not rows:
        return "None"
    if len(cols) == 1 and len(rows) == 1:
        v = rows[0][0]
        return "None" if v is None else str(v)
    parts = []
    for r in rows:
        if len(cols) == 1:
            parts.append(str(r[0]))
        elif len(cols) == 2:
            parts.append(f"{r[0]}: {r[1]}")
        else:
            parts.append(", ".join(f"{c}: {v}" for c, v in zip(cols, r)))
    return "; ".join(parts)


# ----------------------------------------------------------------- questions
questions = []

# RAG questions
rag_items = [
    ("leave_policy.txt", "How many days of paid annual leave do full-time employees get per year?",
     "24 days", ["24", "annual leave"], ["24 days of paid annual leave"]),
    ("leave_policy.txt", "How many unused leave days can be carried over?",
     "Up to 5 unused leave days", ["5", "carried over"], ["5 unused leave days may be carried over"]),
    ("leave_policy.txt", "During which core hours must remote workers be reachable?",
     "10:00 to 16:00", ["10:00", "16:00"], ["core hours (10:00 to 16:00)"]),
    ("leave_policy.txt", "How far in advance must employees request leave?",
     "at least 10 working days in advance", ["10", "request leave"], ["at least 10 working days in advance"]),
    ("expense_policy.txt", "Within how many days are valid expense claims reimbursed?",
     "within 30 days", ["30 days"], ["reimbursed within 30 days"]),
    ("expense_policy.txt", "What is the daily limit for reimbursable meals and entertainment?",
     "$50 per person per day", ["50"], ["up to $50 per person per day"]),
    ("expense_policy.txt", "For what individual expense amount are receipts required?",
     "above $25", ["25", "receipts"], ["above $25"]),
    ("expense_policy.txt", "Who must pre-approve business travel?",
     "the employee's direct manager", ["manager", "travel"], ["pre-approved by the employee's direct manager"]),
    ("it_security_policy.txt", "What is the minimum required password length?",
     "12 characters", ["12", "password"], ["at least 12 characters long"]),
    ("it_security_policy.txt", "How often must passwords be changed?",
     "every 90 days", ["90 days"], ["every 90 days"]),
    ("it_security_policy.txt", "Is multi-factor authentication required on company systems?",
     "Yes, all employees must use MFA", ["MFA", "multi-factor"], ["must use multi-factor authentication"]),
    ("it_security_policy.txt", "What must be enabled on company laptops?",
     "full-disk encryption", ["encryption"], ["full-disk encryption enabled"]),
    ("remote_work_policy.txt", "How many remote work days per week are allowed?",
     "up to three days per week", ["three days"], ["up to three days per week"]),
    ("remote_work_policy.txt", "What is required when accessing internal systems from outside the office?",
     "a secure VPN connection", ["VPN"], ["secure VPN connection is required"]),
    ("code_of_conduct.txt", "What is the gift value limit employees may accept from vendors?",
     "$100", ["100", "gifts"], ["gifts valued above $100"]),
    ("code_of_conduct.txt", "How long do employees have to disclose a conflict of interest?",
     "within 10 business days", ["10", "conflict"], ["within 10 business days"]),
    ("benefits_policy.txt", "What is the monthly health insurance allowance?",
     "$300 per month", ["300"], ["health insurance allowance of $300 per month"]),
    ("benefits_policy.txt", "What is the monthly gym allowance?",
     "$40 per month", ["40", "gym"], ["gym allowance of $40 per month"]),
    ("benefits_policy.txt", "How many weeks of parental leave are provided at full pay?",
     "16 weeks", ["16", "parental leave"], ["Parental leave is 16 weeks"]),
    ("leave_policy.txt", "At what rate is annual leave accrued monthly?",
     "two days per month", ["two days"], ["accrued monthly at a rate of two days per month"]),
    ("expense_policy.txt", "What happens after a valid expense claim is submitted?",
     "claims are reimbursed within 30 days", ["reimbursed"], ["reimbursed within 30 days"]),
    ("it_security_policy.txt", "How soon must phishing emails be reported?",
     "within 4 hours", ["4 hours"], ["within 4 hours"]),
    ("remote_work_policy.txt", "What kind of approval is needed for remote work?",
     "manager approval", ["manager"], ["manager approval"]),
    ("code_of_conduct.txt", "Who should employees report harassment to?",
     "report harassment immediately", ["harassment"], ["report harassment immediately"]),
    ("benefits_policy.txt", "Who receives the health insurance allowance?",
     "each full-time employee", ["full-time"], ["each full-time employee"]),
]

for i, (doc, q, ans, kws, subs) in enumerate(rag_items, 1):
    questions.append({
        "id": f"Q{i:02d}",
        "question": q,
        "gold_answer": ans,
        "keywords": kws,
        "gold_agent": "rag",
        "relevant_substrings": subs,
    })

# NL2SQL questions
sql_items = [
    ("How many employees are there?", "SELECT COUNT(*) FROM employees;"),
    ("How many employees are in the Sales department?", "SELECT COUNT(*) FROM employees WHERE department = 'Sales';"),
    ("What is the total salary expense?", "SELECT SUM(salary) FROM employees;"),
    ("What is the total salary paid to the Engineering department?", "SELECT SUM(salary) FROM employees WHERE department = 'Engineering';"),
    ("Who is the highest-paid employee?", "SELECT first_name, last_name, salary FROM employees ORDER BY salary DESC LIMIT 1;"),
    ("What is the average employee salary?", "SELECT AVG(salary) FROM employees;"),
    ("How many employees started in 2023?", "SELECT COUNT(*) FROM employees WHERE start_date LIKE '2023-%';"),
    ("What is the maximum salary in Marketing?", "SELECT MAX(salary) FROM employees WHERE department = 'Marketing';"),
    ("Which department has the most employees?", "SELECT department, COUNT(*) AS c FROM employees GROUP BY department ORDER BY c DESC LIMIT 1;"),
    ("What is the total revenue per region?", "SELECT region, SUM(revenue) FROM sales GROUP BY region;"),
    ("Which product generated the highest total revenue?", "SELECT product, SUM(revenue) AS r FROM sales GROUP BY product ORDER BY r DESC LIMIT 1;"),
    ("What was the total revenue in Q2?", "SELECT SUM(revenue) FROM sales WHERE quarter = 'Q2';"),
    ("How many sales records are there?", "SELECT COUNT(*) FROM sales;"),
    ("What is the average number of units sold?", "SELECT AVG(units) FROM sales;"),
    ("Which product sold the most units in Q1?", "SELECT product, SUM(units) AS u FROM sales WHERE quarter = 'Q1' GROUP BY product ORDER BY u DESC LIMIT 1;"),
    ("How many sales records have more than 200 units?", "SELECT COUNT(*) FROM sales WHERE units > 200;"),
    ("What is the total budget for active projects?", "SELECT SUM(budget) FROM projects WHERE status = 'active';"),
    ("How many projects are completed?", "SELECT COUNT(*) FROM projects WHERE status = 'completed';"),
    ("Which department has the most projects?", "SELECT department, COUNT(*) AS c FROM projects GROUP BY department ORDER BY c DESC LIMIT 1;"),
    ("What is the average project budget?", "SELECT AVG(budget) FROM projects;"),
    ("What is the total amount of approved expenses?", "SELECT SUM(amount) FROM expenses WHERE approved = 'true';"),
    ("How many expenses were approved?", "SELECT COUNT(*) FROM expenses WHERE approved = 'true';"),
    ("What is the average expense amount?", "SELECT AVG(amount) FROM expenses;"),
    ("Which expense category has the highest total amount?", "SELECT category, SUM(amount) AS s FROM expenses GROUP BY category ORDER BY s DESC LIMIT 1;"),
    ("What is the total expense amount per department?", "SELECT e.department, SUM(x.amount) AS total FROM employees e JOIN expenses x ON e.id = x.employee_id GROUP BY e.department;"),
]

def sql_keywords(q):
    import re
    stops = {"the", "a", "an", "is", "are", "in", "of", "to", "what", "how",
             "which", "who", "there", "have", "has", "were", "was", "did",
             "do", "does", "many", "did", "each", "per", "for", "on", "and",
             "with", "from", "by", "that", "this", "it", "are", "was", "were"}
    words = re.findall(r"[A-Za-z0-9$]+", q)
    return [w for w in words if w.lower() not in stops][:3]


for i, (q, sql) in enumerate(sql_items, len(rag_items) + 1):
    cols, rows = exec_sql(sql)
    questions.append({
        "id": f"Q{i:02d}",
        "question": q,
        "gold_answer": fmt_answer(cols, rows),
        "keywords": sql_keywords(q),
        "gold_agent": "nl2sql",
        "gold_sql": sql,
    })

with open(QUESTIONS_PATH, "w", encoding="utf-8") as fh:
    for q in questions:
        fh.write(json.dumps(q, ensure_ascii=False) + "\n")

print(f"Generated {len(questions)} questions -> {QUESTIONS_PATH}")
print(f"Documents: {len(DOCS)} files in {DOC_DIR}")
print(f"Tables: employees, sales, projects, expenses in {TABLE_DIR}")
