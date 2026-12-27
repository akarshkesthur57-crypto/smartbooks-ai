# SmartBooks AI

Streamlit bookkeeping assistant with Gemini document extraction, approvals, financial analytics, CA report export/email, CA review portal, and CA feedback analysis.

## Deploy
1. Create a Supabase project and copy its PostgreSQL connection string (use the direct connection string; keep the password private).
2. Add this repository to Streamlit Community Cloud and set the main file to `app.py`.
3. In Streamlit app Settings → Secrets, add:

```toml
DATABASE_URL = "postgresql://postgres:YOUR_DB_PASSWORD@YOUR_DB_HOST:5432/postgres"
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
SMTP_EMAIL = "your-gmail@gmail.com"
SMTP_PASSWORD = "YOUR_GOOGLE_APP_PASSWORD"
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = "465"
```

4. Run `migrate_db.py` once from the original Colab environment after setting `DATABASE_URL`, to copy the existing `smartbooks.db` records into Supabase. Do not upload the `.db` file to GitHub.
5. After deployment, copy the public Streamlit app URL into the CA Reports page and save CA delivery settings.

Never commit secrets, database files, or real customer records to this public repository.
