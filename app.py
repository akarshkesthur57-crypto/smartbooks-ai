import os
import json
import re
import io
import hashlib
import secrets
import smtplib
import mimetypes
from email.message import EmailMessage
from datetime import datetime, date
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

try:
    DATABASE_URL = st.secrets.get("DATABASE_URL", os.environ.get("DATABASE_URL", ""))
except Exception:
    DATABASE_URL = os.environ.get("DATABASE_URL", "")

try:
    for secret_name in ["GEMINI_API_KEY", "SMTP_EMAIL", "SMTP_PASSWORD", "SMTP_HOST", "SMTP_PORT"]:
        if secret_name in st.secrets and not os.environ.get(secret_name):
            os.environ[secret_name] = str(st.secrets[secret_name])
except Exception:
    pass

GEMINI_MODEL = "gemini-3.5-flash-lite"


class PGConnection:
    def __init__(self):
        if not DATABASE_URL:
            raise RuntimeError("Database is not configured. Add DATABASE_URL to Streamlit secrets.")
        import psycopg
        self.conn = psycopg.connect(DATABASE_URL, sslmode="require")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self.conn.commit()
            else:
                self.conn.rollback()
        finally:
            self.conn.close()

    def execute(self, query, params=()):
        return self.conn.execute(query.replace("?", "%s"), params)


def db():
    return PGConnection()


def read_df(query, params=()):
    with db() as con:
        cur = con.execute(query, params)
        rows = cur.fetchall()
        return pd.DataFrame(rows, columns=[d.name for d in cur.description])


def init_db():
    with db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS businesses(
            id BIGSERIAL PRIMARY KEY, name TEXT NOT NULL, owner TEXT, created_at TEXT)""")
        con.execute("""CREATE TABLE IF NOT EXISTS transactions(
            id BIGSERIAL PRIMARY KEY, business_id BIGINT, tx_date TEXT, description TEXT,
            category TEXT, tx_type TEXT, amount DOUBLE PRECISION, confidence DOUBLE PRECISION DEFAULT 0,
            status TEXT DEFAULT 'Pending', source TEXT, created_at TEXT)""")
        con.execute("""CREATE TABLE IF NOT EXISTS documents(
            id BIGSERIAL PRIMARY KEY, filename TEXT, extracted_text TEXT,
            processing_status TEXT, created_at TEXT)""")
        con.execute("""CREATE TABLE IF NOT EXISTS approvals(
            id BIGSERIAL PRIMARY KEY, transaction_id BIGINT, decision TEXT,
            comments TEXT, created_at TEXT)""")
        con.execute("""CREATE TABLE IF NOT EXISTS ca_reports(
            id BIGSERIAL PRIMARY KEY, report_name TEXT, business_id BIGINT,
            status TEXT, created_at TEXT, ca_email TEXT, access_token_hash TEXT,
            portal_url TEXT, sent_at TEXT)""")
        con.execute("""CREATE TABLE IF NOT EXISTS ca_feedback(
            id BIGSERIAL PRIMARY KEY, report_id BIGINT, feedback TEXT,
            status TEXT DEFAULT 'New', created_at TEXT, analysis TEXT,
            owner_summary TEXT, corrected_file TEXT)""")
        con.execute("""CREATE TABLE IF NOT EXISTS agent_logs(
            id BIGSERIAL PRIMARY KEY, action TEXT, details TEXT, result TEXT, created_at TEXT)""")
        con.execute("""CREATE TABLE IF NOT EXISTS app_settings(
            setting_key TEXT PRIMARY KEY, setting_value TEXT)""")
        con.execute("ALTER TABLE ca_reports ADD COLUMN IF NOT EXISTS ca_email TEXT")
        con.execute("ALTER TABLE ca_reports ADD COLUMN IF NOT EXISTS access_token_hash TEXT")
        con.execute("ALTER TABLE ca_reports ADD COLUMN IF NOT EXISTS portal_url TEXT")
        con.execute("ALTER TABLE ca_reports ADD COLUMN IF NOT EXISTS sent_at TEXT")
        con.execute("ALTER TABLE ca_feedback ADD COLUMN IF NOT EXISTS analysis TEXT")
        con.execute("ALTER TABLE ca_feedback ADD COLUMN IF NOT EXISTS owner_summary TEXT")
        con.execute("ALTER TABLE ca_feedback ADD COLUMN IF NOT EXISTS corrected_file TEXT")
        count = con.execute("SELECT COUNT(*) FROM businesses").fetchone()[0]
        if count == 0:
            con.execute(
                "INSERT INTO businesses(name,owner,created_at) VALUES(?,?,?)",
                ("My Business", "Business Owner", datetime.now().isoformat())
            )


def log_agent(action, details, result):
    with db() as con:
        con.execute(
            "INSERT INTO agent_logs(action,details,result,created_at) VALUES(?,?,?,?)",
            (action, str(details), str(result), datetime.now().isoformat())
        )


def business_id():
    with db() as con:
        row = con.execute("SELECT id FROM businesses LIMIT 1").fetchone()
        return row[0]


def get_transactions():
    with db() as con:
        cur = con.execute("SELECT * FROM transactions ORDER BY tx_date DESC, id DESC")
        return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


def add_transaction(tx):
    amount = float(tx.get("amount", 0))
    if amount <= 0:
        raise ValueError("Amount must be positive.")
    tx_type = str(tx.get("type", "Expense")).title()
    if tx_type not in ("Income", "Expense"):
        raise ValueError("Transaction type must be Income or Expense.")
    tx_date = str(tx.get("date", date.today().isoformat()))
    datetime.strptime(tx_date, "%Y-%m-%d")
    with db() as con:
        cur = con.execute("""
            INSERT INTO transactions
            (business_id,tx_date,description,category,tx_type,amount,
             confidence,status,source,created_at)
            VALUES(?,?,?,?,?,?,?,?,?,?) RETURNING id
        """, (
            business_id(), tx_date, str(tx.get("description", "Transaction")),
            str(tx.get("category", "Other")), tx_type, amount,
            float(tx.get("confidence", 0)), "Pending",
            str(tx.get("source", "Manual")), datetime.now().isoformat()
        ))
        return cur.fetchone()[0]


def approve_transaction(tid, decision, comments=""):
    with db() as con:
        con.execute(
            "UPDATE transactions SET status=? WHERE id=?",
            (decision, int(tid))
        )
        con.execute("""
            INSERT INTO approvals(transaction_id,decision,comments,created_at)
            VALUES(?,?,?,?)
        """, (int(tid), decision, comments, datetime.now().isoformat()))


def financial_summary():
    df = get_transactions()
    if df.empty:
        return {"income": 0.0, "expenses": 0.0, "profit": 0.0, "pending": 0}
    approved = df[df["status"] == "Approved"]
    income = approved.loc[approved["tx_type"] == "Income", "amount"].sum()
    expenses = approved.loc[approved["tx_type"] == "Expense", "amount"].sum()
    return {
        "income": float(income), "expenses": float(expenses),
        "profit": float(income - expenses),
        "pending": int((df["status"] == "Pending").sum())
    }


def financial_ratios():
    s = financial_summary()
    if not s["income"]:
        return {"Net profit margin (%)": None, "Expense ratio (%)": None}
    return {
        "Net profit margin (%)": round(s["profit"] / s["income"] * 100, 2),
        "Expense ratio (%)": round(s["expenses"] / s["income"] * 100, 2)
    }


def gemini_client(api_key):
    from google import genai
    return genai.Client(api_key=api_key)


def parse_ai_json(response_text):
    text = (response_text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def extract_with_gemini(image_bytes, mime_type, api_key):
    from google.genai import types
    client = gemini_client(api_key)
    prompt = """
Read the accounting document and return JSON only:
{"transactions":[{"date":"YYYY-MM-DD","description":"text",
"category":"Sales/Rent/Salary/Utilities/Purchases/Other",
"type":"Income or Expense","amount":0.0,"confidence":0.0}],
"uncertain_entries":[],"notes":""}
Do not invent unclear dates or amounts. Flag uncertainty.
"""
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[prompt, types.Part.from_bytes(data=image_bytes, mime_type=mime_type)]
    )
    return parse_ai_json(response.text)


def extract_from_text(source_text, api_key):
    client = gemini_client(api_key)
    prompt = """
Extract accounting transactions from the text below. Return JSON only:
{"transactions":[{"date":"YYYY-MM-DD","description":"text",
"category":"Other","type":"Income or Expense","amount":0.0,"confidence":0.5}],
"uncertain_entries":[],"notes":""}
Do not invent missing values.
TEXT:
""" + source_text
    response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    return parse_ai_json(response.text)


def run_agent(result, source):
    accepted, warnings = [], []
    for item in result.get("transactions", []):
        try:
            amount = float(item.get("amount", 0))
            tx_type = str(item.get("type", "")).title()
            tx_date = str(item.get("date", ""))
            confidence = float(item.get("confidence", 0))
            if amount <= 0 or tx_type not in ("Income", "Expense"):
                warnings.append("Skipped an entry with an invalid amount or type.")
                continue
            datetime.strptime(tx_date, "%Y-%m-%d")
            accepted.append({
                "date": tx_date,
                "description": str(item.get("description", "Unclear")),
                "category": str(item.get("category", "Other")),
                "type": tx_type,
                "amount": amount,
                "confidence": max(0.0, min(confidence, 1.0)),
                "source": source
            })
        except (ValueError, TypeError):
            warnings.append("Skipped an entry with an invalid date or value.")
    log_agent("AI extraction and validation", source,
              f"{len(accepted)} valid entries; {len(warnings)} warnings")
    return accepted, warnings


def save_document(filename, extracted, status):
    with db() as con:
        con.execute("""
            INSERT INTO documents(filename,extracted_text,processing_status,created_at)
            VALUES(?,?,?,?)
        """, (filename, str(extracted), status, datetime.now().isoformat()))


def create_ca_report():
    df = get_transactions()
    approved = df[df["status"] == "Approved"].copy()
    if approved.empty:
        raise ValueError("No approved transactions are available for a CA report.")
    filename = f"SmartBooks_CA_Report_{datetime.now():%Y%m%d_%H%M%S}.xlsx"
    with db() as con:
        cur = con.execute("""
            INSERT INTO ca_reports(report_name,business_id,status,created_at)
            VALUES(?,?,?,?) RETURNING id
        """, (filename, business_id(), "Prepared", datetime.now().isoformat()))
        report_id = cur.fetchone()[0]
    return approved, filename, report_id


def excel_bytes(df):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Transactions")
        pd.DataFrame([financial_summary()]).to_excel(
            writer, index=False, sheet_name="Financial Summary"
        )
    buffer.seek(0)
    return buffer.getvalue()


def add_feedback(report_id, feedback):
    with db() as con:
        con.execute("""
            INSERT INTO ca_feedback(report_id,feedback,status,created_at)
            VALUES(?,?,?,?)
        """, (int(report_id), feedback, "New", datetime.now().isoformat()))
    log_agent("CA feedback", feedback, "Feedback saved in app")


def get_feedback():
    with db() as con:
        cur = con.execute("""
            SELECT f.*, r.report_name
            FROM ca_feedback f LEFT JOIN ca_reports r ON f.report_id=r.id
            ORDER BY f.created_at DESC
        """)
        return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


def get_reports():
    with db() as con:
        cur = con.execute("SELECT * FROM ca_reports ORDER BY created_at DESC")
        return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


def get_setting(key, default=""):
    with db() as con:
        row = con.execute(
            "SELECT setting_value FROM app_settings WHERE setting_key=?", (key,)
        ).fetchone()
    return row[0] if row else default


def save_setting(key, value):
    with db() as con:
        con.execute("""
            INSERT INTO app_settings(setting_key, setting_value) VALUES(?,?)
            ON CONFLICT(setting_key) DO UPDATE SET setting_value=excluded.setting_value
        """, (key, str(value)))


def make_portal_token(report_id):
    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    with db() as con:
        con.execute(
            "UPDATE ca_reports SET access_token_hash=? WHERE id=?",
            (token_hash, int(report_id))
        )
    return token


def find_report_by_token(token):
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    with db() as con:
        return con.execute("""
            SELECT id, report_name, status, ca_email
            FROM ca_reports WHERE access_token_hash=?
        """, (token_hash,)).fetchone()


def send_ca_email(report_id, filename, attachment, ca_email, portal_link):
    host = os.environ.get("SMTP_HOST", "smtp.gmail.com")
    port = int(os.environ.get("SMTP_PORT", "465"))
    sender = os.environ.get("SMTP_EMAIL", "")
    password = os.environ.get("SMTP_PASSWORD", "")
    if not sender or not password:
        raise RuntimeError(
            "Email is not configured. Add SMTP_EMAIL and SMTP_PASSWORD "
            "to Colab Secrets, then restart the Streamlit app."
        )
    msg = EmailMessage()
    msg["Subject"] = f"SmartBooks AI - Report for CA Review (#{report_id})"
    msg["From"] = sender
    msg["To"] = ca_email
    msg.set_content(
        "Dear Chartered Accountant,\\n\\n"
        "Please find the SmartBooks AI financial report attached. "
        "You can review the report and submit feedback or a corrected file "
        f"using this secure review link:\\n{portal_link}\\n\\n"
        "Regards,\\nSmartBooks AI"
    )
    msg.add_attachment(
        attachment,
        maintype="application",
        subtype="vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=filename
    )
    with smtplib.SMTP_SSL(host, port, timeout=30) as server:
        server.login(sender, password)
        server.send_message(msg)
    with db() as con:
        con.execute(
            "UPDATE ca_reports SET status='Sent', ca_email=?, portal_url=?, sent_at=? WHERE id=?",
            (ca_email, portal_link, datetime.now().isoformat(), int(report_id))
        )
    log_agent("CA report emailed", f"Report #{report_id} to {ca_email}",
              "Email sent successfully")


def analyze_ca_feedback(feedback, api_key):
    if not api_key:
        raise ValueError("Enter your Gemini API key in the sidebar to analyze feedback.")
    prompt = f"""
You are the bookkeeping assistant in SmartBooks AI. Analyze the Chartered
Accountant's feedback below. Do not claim to make accounting decisions or
change records. Return JSON only with these keys:
{{"key_points":["..."],"required_actions":["..."],"owner_summary":"...","priority":"Low, Medium, or High"}}
Explain the feedback in simple language for a small-business owner.
Clearly distinguish confirmed corrections from questions or suggestions.
CA FEEDBACK:
{feedback}
"""
    response = gemini_client(api_key).models.generate_content(
        model=GEMINI_MODEL, contents=prompt
    )
    result = parse_ai_json(response.text)
    return result


def save_ca_feedback(report_id, feedback, corrected_upload=None):
    corrected_path = ""
    if corrected_upload is not None:
        folder = Path("/content/smartbooks_ca_files")
        folder.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", corrected_upload.name)
        corrected_path = str(folder / f"{datetime.now():%Y%m%d%H%M%S}_{safe_name}")
        with open(corrected_path, "wb") as f:
            f.write(corrected_upload.getvalue())
    with db() as con:
        con.execute("""
            INSERT INTO ca_feedback(report_id,feedback,status,created_at,corrected_file)
            VALUES(?,?,?,?,?)
        """, (int(report_id), feedback, "New", datetime.now().isoformat(), corrected_path))
        con.execute(
            "UPDATE ca_reports SET status='Feedback Received' WHERE id=?",
            (int(report_id),)
        )
    log_agent("CA feedback received", f"Report #{report_id}", "Feedback saved for AI analysis")


def ca_portal_page(token):
    report = find_report_by_token(token)
    st.title("📘 SmartBooks AI — CA Review Portal")
    if not report:
        st.error("This review link is invalid. Please request a new link from the business owner.")
        st.stop()
    report_id, report_name, status, ca_email = report
    st.subheader(f"Report #{report_id}")
    st.write(f"**Report:** {report_name}")
    st.write(f"**Current status:** {status}")
    st.info("Please review the attached report from the email and submit your comments below.")
    with st.form("ca_portal_feedback"):
        feedback = st.text_area(
            "Your feedback / corrections",
            placeholder="Mention incorrect entries, missing documents, corrections, or recommendations...",
            height=180
        )
        corrected = st.file_uploader(
            "Upload corrected report (optional)",
            type=["xlsx", "xls", "pdf", "csv"]
        )
        submitted = st.form_submit_button("Submit feedback to business owner")
    if submitted:
        if not feedback.strip() and corrected is None:
            st.warning("Enter feedback or attach a corrected file before submitting.")
        else:
            save_ca_feedback(report_id, feedback.strip() or "CA uploaded a corrected file.", corrected)
            st.success("Thank you. Your feedback has been securely submitted to the business owner.")
            st.caption("You may close this page.")
    st.stop()


def process_feedback_row(feedback_id, feedback_text, api_key):
    result = analyze_ca_feedback(feedback_text, api_key)
    owner_summary = str(result.get("owner_summary", ""))
    analysis = json.dumps(result, ensure_ascii=False, indent=2)
    with db() as con:
        con.execute("""
            UPDATE ca_feedback SET analysis=?, owner_summary=?, status='Analyzed'
            WHERE id=?
        """, (analysis, owner_summary, int(feedback_id)))
    log_agent(
        "Gemini analyzed CA feedback",
        f"Feedback #{feedback_id}: {feedback_text}",
        f"Priority: {result.get('priority', 'Not specified')}; {owner_summary}"
    )
    return result


def main():
    st.set_page_config(page_title="SmartBooks AI", page_icon="📘", layout="wide")
    init_db()
    ca_token = st.query_params.get("ca_token", "")
    if ca_token:
        ca_portal_page(ca_token)

    st.title("📘 SmartBooks AI")
    st.caption("AI-assisted bookkeeping and financial insights for small businesses.")

    with st.sidebar:
        st.header("Workspace")
        business_name = st.text_input("Business name", value="My Business")
        api_key = st.text_input("Gemini API key", type="password",
                                value=os.environ.get("GEMINI_API_KEY", ""))
        st.caption("Your API key is used for document extraction in this session.")
        page = st.radio("Navigate", [
            "Dashboard", "Upload Documents", "Transactions", "Approvals",
            "Financial Analytics", "CA Reports", "CA Feedback",
            "Agent Activity", "Settings"
        ])

    if business_name.strip():
        with db() as con:
            con.execute("UPDATE businesses SET name=? WHERE id=?",
                        (business_name.strip(), business_id()))

    if page == "Dashboard":
        st.subheader("Business Dashboard")
        s = financial_summary()
        ratios = financial_ratios()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Approved income", f"₹{s['income']:,.2f}")
        c2.metric("Approved expenses", f"₹{s['expenses']:,.2f}")
        c3.metric("Net surplus", f"₹{s['profit']:,.2f}")
        c4.metric("Pending transactions", s["pending"])
        c5, c6 = st.columns(2)
        c5.metric("Net profit margin", "N/A" if ratios["Net profit margin (%)"] is None
                  else f"{ratios['Net profit margin (%)']:.2f}%")
        c6.metric("Expense ratio", "N/A" if ratios["Expense ratio (%)"] is None
                  else f"{ratios['Expense ratio (%)']:.2f}%")
        df = get_transactions()
        st.subheader("Recent transactions")
        st.dataframe(df.head(10), use_container_width=True, hide_index=True)
        if df.empty:
            st.info("Add a transaction or upload a document to get started.")

    elif page == "Upload Documents":
        st.subheader("Upload a receipt, bill, or account page")
        uploaded = st.file_uploader("Choose an image or text file",
                                    type=["png", "jpg", "jpeg", "webp", "txt"])
        if uploaded:
            st.write("File:", uploaded.name)
            if uploaded.type.startswith("image/"):
                st.image(uploaded, caption=uploaded.name, use_container_width=True)
            if st.button("Extract transactions with Gemini", type="primary"):
                if not api_key:
                    st.error("Add your Gemini API key in the sidebar first.")
                else:
                    try:
                        if uploaded.type.startswith("image/"):
                            result = extract_with_gemini(
                                uploaded.getvalue(), uploaded.type, api_key
                            )
                        else:
                            result = extract_from_text(
                                uploaded.getvalue().decode("utf-8", errors="replace"),
                                api_key
                            )
                        accepted, warnings = run_agent(result, uploaded.name)
                        save_document(uploaded.name, result, "Extracted")
                        if accepted:
                            st.session_state["review_entries"] = accepted
                            st.success(f"Extracted {len(accepted)} entries. Review them below.")
                        else:
                            st.warning("No valid transactions were extracted.")
                        if warnings:
                            for warning in warnings:
                                st.warning(warning)
                        if result.get("uncertain_entries"):
                            st.warning("The AI flagged uncertain entries. Check them carefully.")
                        if result.get("notes"):
                            st.info(result["notes"])
                    except Exception as exc:
                        st.error(f"Extraction failed: {exc}")

        entries = st.session_state.get("review_entries", [])
        if entries:
            st.subheader("Review extracted transactions before saving")
            edited = st.data_editor(pd.DataFrame(entries), num_rows="dynamic",
                                    use_container_width=True, key="review_editor")
            if st.button("Save reviewed transactions as Pending"):
                saved = 0
                for _, row in edited.iterrows():
                    try:
                        add_transaction({
                            "date": str(row["date"]),
                            "description": str(row["description"]),
                            "category": str(row["category"]),
                            "type": str(row["type"]),
                            "amount": float(row["amount"]),
                            "confidence": float(row.get("confidence", 0)),
                            "source": str(row.get("source", "AI document"))
                        })
                        saved += 1
                    except Exception as exc:
                        st.warning(f"One entry was not saved: {exc}")
                st.success(f"Saved {saved} transaction(s) for approval.")
                st.session_state["review_entries"] = []

    elif page == "Transactions":
        st.subheader("Transactions")
        with st.form("manual_transaction"):
            tx_date = st.date_input("Date", value=date.today())
            description = st.text_input("Description")
            category = st.selectbox("Category", [
                "Sales", "Rent", "Salary", "Utilities", "Purchases", "Food",
                "Transport", "Other"
            ])
            tx_type = st.selectbox("Type", ["Income", "Expense"])
            amount = st.number_input("Amount (₹)", min_value=0.0, step=100.0)
            submitted = st.form_submit_button("Add transaction")
        if submitted:
            try:
                add_transaction({
                    "date": tx_date.isoformat(), "description": description or "Transaction",
                    "category": category, "type": tx_type, "amount": amount,
                    "source": "Manual"
                })
                st.success("Transaction added as Pending approval.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
        st.dataframe(get_transactions(), use_container_width=True, hide_index=True)
        df = get_transactions()
        if not df.empty:
            st.download_button("Download transactions CSV",
                df.to_csv(index=False).encode("utf-8"),
                file_name="smartbooks_transactions.csv", mime="text/csv")

    elif page == "Approvals":
        st.subheader("Review pending transactions")
        pending = get_transactions()
        pending = pending[pending["status"] == "Pending"]
        if pending.empty:
            st.info("There are no pending transactions.")
        else:
            for _, row in pending.iterrows():
                with st.container(border=True):
                    st.write(f"**{row['description']}** — ₹{row['amount']:,.2f}")
                    st.caption(f"{row['tx_date']} · {row['category']} · {row['tx_type']} · {row['source']}")
                    a, b = st.columns(2)
                    if a.button("Approve", key=f"approve_{row['id']}"):
                        approve_transaction(row["id"], "Approved")
                        st.rerun()
                    if b.button("Reject", key=f"reject_{row['id']}"):
                        approve_transaction(row["id"], "Rejected")
                        st.rerun()

    elif page == "Financial Analytics":
        st.subheader("Financial Analytics")
        df = get_transactions()
        approved = df[df["status"] == "Approved"] if not df.empty else df
        if approved.empty:
            st.info("Approve transactions to see financial analytics.")
        else:
            chart = approved.groupby(["tx_date", "tx_type"], as_index=False)["amount"].sum()
            st.plotly_chart(px.bar(chart, x="tx_date", y="amount", color="tx_type",
                                   barmode="group", title="Income and expenses over time"),
                            use_container_width=True)
            category = approved.groupby(["category", "tx_type"], as_index=False)["amount"].sum()
            st.plotly_chart(px.pie(category, names="category", values="amount",
                                   title="Approved amounts by category"),
                            use_container_width=True)
            st.dataframe(pd.DataFrame([financial_summary()]), use_container_width=True)

    elif page == "CA Reports":
        st.subheader("Chartered Accountant Reports")
        st.caption("Generate an Excel report and send it directly to your CA for review.")
        ca_email = st.text_input("Chartered Accountant email", value=get_setting("ca_email"))
        portal_base = st.text_input(
            "Public SmartBooks app URL",
            value=get_setting("portal_base_url"),
            help="Use the deployed public app URL. The Colab preview URL is temporary and may not work for an external CA."
        )
        save_email = st.button("Save CA delivery settings")
        if save_email:
            if ca_email.strip():
                save_setting("ca_email", ca_email.strip())
            save_setting("portal_base_url", portal_base.strip().rstrip("?&"))
            st.success("CA delivery settings saved.")

        if st.button("Prepare CA Report", type="primary"):
            try:
                approved, filename, report_id = create_ca_report()
                report_data = excel_bytes(approved)
                st.session_state["ca_report_data"] = report_data
                st.session_state["ca_report_name"] = filename
                st.session_state["ca_report_id"] = report_id
                st.success(f"Report prepared: {filename}")
            except Exception as exc:
                st.error(str(exc))

        if st.session_state.get("ca_report_data"):
            st.download_button(
                "Download CA Excel report",
                st.session_state["ca_report_data"],
                file_name=st.session_state["ca_report_name"],
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
            if st.button("Email report to CA", type="primary"):
                recipient = ca_email.strip() or get_setting("ca_email")
                base = portal_base.strip().rstrip("?&") or get_setting("portal_base_url")
                if not recipient:
                    st.error("Enter and save the CA email address first.")
                elif not base:
                    st.error("Enter the public deployed app URL first so the CA can open the review portal.")
                else:
                    try:
                        rid = st.session_state["ca_report_id"]
                        token = make_portal_token(rid)
                        separator = "&" if "?" in base else "?"
                        portal_link = f"{base}{separator}ca_token={token}"
                        send_ca_email(
                            rid,
                            st.session_state["ca_report_name"],
                            st.session_state["ca_report_data"],
                            recipient,
                            portal_link
                        )
                        st.success("Report emailed to the CA successfully.")
                        st.markdown(f"CA review link: {portal_link}")
                    except Exception as exc:
                        st.error(f"Could not send report: {exc}")
        st.subheader("Report history")
        st.dataframe(get_reports(), use_container_width=True, hide_index=True)

    elif page == "CA Feedback":
        st.subheader("CA Feedback and AI Analysis")
        feedback_df = get_feedback()
        if feedback_df.empty:
            st.info("No CA feedback has been received yet. The CA can submit feedback through the secure link in the report email.")
        else:
            st.dataframe(feedback_df, use_container_width=True, hide_index=True)
            st.divider()
            st.subheader("Analyze feedback with Gemini")
            pending_feedback = feedback_df[feedback_df["status"] == "New"]
            if pending_feedback.empty:
                st.success("All received feedback has been analyzed.")
            else:
                choices = {
                    f"Feedback #{int(row.id)} — Report #{int(row.report_id)} — {str(row.created_at)}": row
                    for row in pending_feedback.itertuples()
                }
                selected_label = st.selectbox("Select feedback", list(choices))
                selected_row = choices[selected_label]
                st.write(selected_row.feedback)
                if st.button("Analyze selected feedback with Gemini", type="primary"):
                    try:
                        result = process_feedback_row(
                            selected_row.id, selected_row.feedback, api_key
                        )
                        st.success("Feedback analyzed and logged in Agent Activity.")
                        st.write("**Priority:**", result.get("priority", "Not specified"))
                        st.write("**What this means:**", result.get("owner_summary", ""))
                        st.write("**Key points:**")
                        for point in result.get("key_points", []):
                            st.write(f"- {point}")
                        st.write("**Recommended actions:**")
                        for action in result.get("required_actions", []):
                            st.write(f"- {action}")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Analysis failed: {exc}")

        st.caption("AI analysis is an aid. The business owner and CA must verify accounting corrections before changing approved transactions.")

    elif page == "Agent Activity":
        st.subheader("AI Agent Activity")
        with db() as con:
            cur = con.execute("SELECT * FROM agent_logs ORDER BY created_at DESC")
            logs = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
        st.dataframe(logs, use_container_width=True, hide_index=True)

    elif page == "Settings":
        st.subheader("Settings")
        st.write("Database: Supabase PostgreSQL")
        st.info("Your business records are stored in persistent cloud database storage.")
        st.markdown("**Email configuration required for automatic CA delivery**")
        st.write("Add these values to Colab Secrets: `SMTP_EMAIL`, `SMTP_PASSWORD`, and optionally `SMTP_HOST` / `SMTP_PORT`.")
        st.write("For Gmail, use a Google App Password (not your normal account password), with 2-Step Verification enabled.")
        st.write("Also set the deployed public app URL in the CA Reports page. Do not paste passwords or API keys into chat or source code.")



if __name__ == "__main__":
    main()
