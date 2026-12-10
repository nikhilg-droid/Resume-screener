"""Write a handful of fictional resumes as PDFs for demos and manual testing.

Every person, email, phone number and address here is invented. The contact lines are there on
purpose: they show the PII scrubber masking them before any text reaches the LLM.

    python ml/make_sample_resumes.py            # writes data/sample_resumes/*.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

import fitz  # PyMuPDF

OUT = Path(__file__).resolve().parent.parent / "data" / "sample_resumes"

RESUMES = {
    "01_strong_match.pdf": """Aarav Mehtani
Data Analyst
Email: aarav.mehtani@example.com | Phone: +91 98765 01234
Address: 14 Lakeview Road, Koramangala, Bengaluru 560034

SUMMARY
Data analyst with 5 years of experience turning sales and operations data into dashboards and forecasts.

EXPERIENCE
Senior Data Analyst, Infosys (2022 - present)
- Built Power BI dashboards for 40+ retail stores; cut weekly reporting time by 60%.
- Wrote SQL pipelines on PostgreSQL and AWS Redshift; automated cleaning with Python and Pandas.
Data Analyst, Flipkart (2020 - 2022)
- Tableau dashboards for category managers; Excel modelling for pricing scenarios.

SKILLS
SQL, Python, Pandas, Power BI, Tableau, Excel modelling, AWS, Statistics

EDUCATION
B.Tech in Computer Science, VIT Vellore, 2020
""",
    "02_partial_no_python.pdf": """Diya Raghavan
Business Analyst
diya.r@example.com | +91 91234 56780

PROFILE
Business analyst with 2 years of experience in reporting and stakeholder communication.

EXPERIENCE
Business Analyst, Deloitte (2023 - present)
- Monthly KPI reports in Excel; pivot tables and Excel modelling for budget forecasts.
- Tableau dashboards for the finance team; ad-hoc SQL queries on MySQL.

SKILLS
Excel, Excel modelling, SQL, Tableau, PowerPoint, Communication

EDUCATION
MBA (Business Analytics), T A Pai Management Institute, 2023
B.Com, Christ University, 2021
""",
    "03_data_scientist_github.pdf": """Kabir Sethuraman
Data Scientist
kabir.s@example.com | +91 99887 76655 | github.com/octocat

SUMMARY
Data scientist with 4 years of experience building machine learning models in Python.

EXPERIENCE
Data Scientist, Swiggy (2022 - present)
- Demand forecasting with Python, Pandas and scikit-learn; models served with Docker on AWS.
- SQL feature pipelines on Snowflake.
Machine Learning Engineer, Mu Sigma (2021 - 2022)
- Churn models in Python; reports shared as Jupyter notebooks.

SKILLS
Python, Pandas, NumPy, scikit-learn, SQL, Docker, AWS, Git

EDUCATION
M.Sc in Statistics, University of Hyderabad, 2021
""",
    "04_fresher_intern.pdf": """Ishita Varadan
Graduate Analyst
ishita.v@example.com | 9000012345
Address: Flat 3B, 22 Park Street, Kolkata 700016

OBJECTIVE
Recent graduate looking for an entry-level data analyst role.

INTERNSHIP
Data Analytics Intern, Tata Consultancy Services (Jan 2025 - Jun 2025)
- Cleaned survey data with Python and Pandas; built a Power BI report for HR attrition.
- Wrote SQL queries for monthly headcount numbers.

PROJECTS
- IPL match analysis in Python (Pandas, Matplotlib).

SKILLS
Python, Pandas, SQL, Power BI, Excel

EDUCATION
B.Sc in Mathematics, St. Xavier's College Kolkata, 2025
""",
    "05_off_target_frontend.pdf": """Rohan Pillaiyar
Front-end Developer
rohan.p@example.com | +91 90000 11122

SUMMARY
Front-end developer with 3 years of experience building web apps.

EXPERIENCE
Front-end Developer, Zoho (2022 - present)
- React and TypeScript single-page apps; REST APIs in Node.js.
- Unit tests with Jest; CI on GitHub Actions.

SKILLS
JavaScript, TypeScript, React, Node.js, HTML, CSS, Git

EDUCATION
B.E. in Information Technology, Anna University, 2022
""",
    "06_bi_specialist.pdf": """Meera Kulkarnee
BI Lead
meera.k@example.com | +91 97654 32109

SUMMARY
Business intelligence lead with 8 years of experience in reporting, data modelling and team leadership.

EXPERIENCE
BI Lead, HDFC Bank (2021 - present)
- Leads a team of 5 analysts; Power BI and Tableau for 300 business users.
- Data models in SQL Server; Excel modelling for regulatory capital forecasts.
BI Developer, Accenture (2017 - 2021)
- SSIS and SQL ETL; Tableau dashboards.

SKILLS
SQL, Power BI, Tableau, Excel modelling, DAX, SQL Server, Leadership

EDUCATION
MBA in Finance, NMIMS Mumbai, 2017
B.Tech in Electronics, COEP Pune, 2015
""",
}


def write_pdf(path: Path, text: str) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)  # A4
    lines = text.strip("\n").splitlines()
    y = 56
    for i, line in enumerate(lines):
        if i == 0:
            size, font = 18, "hebo"
        elif line.isupper() and line.strip():
            size, font = 11, "hebo"
            y += 6
        else:
            size, font = 10, "helv"
        rect = fitz.Rect(56, y, 539, y + 200)
        spare = page.insert_textbox(rect, line or " ", fontsize=size, fontname=font)
        used = 200 - spare if spare >= 0 else size * 1.4
        y += max(used, size * 1.3) + 2
    doc.save(path)
    doc.close()


def main(out: Path = OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, text in RESUMES.items():
        write_pdf(out / name, text)
        print(out / name)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)
