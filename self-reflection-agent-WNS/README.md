# Self-Reflection Paystub Extraction Agent

A multi-agent pipeline built with CrewAI that extracts structured data from paystub PDFs. When extraction errors are detected, a reflection agent analyzes the mistake and stores a correction rule in persistent memory so future runs improve automatically.

---

## How It Works

```
PDF Input
   |
   v
[Extraction Agent]  <-- loads last 3 learnings from memory.json
   |
   v
[Validation Agent]
   |
   |-- is_valid: True  --> done, no reflection
   |
   |-- is_valid: False --> [Reflection Agent]
                               |
                               v
                           correction rule --> memory.json
```

Three agents run in sequence:

- **Extraction Agent** reads the PDF text and returns a structured JSON object with fields like employee name, pay period, gross pay, net pay, and total deductions. It primes itself with the last 3 learned correction rules before processing.
- **Validation Agent** checks the extracted data against business rules (date ordering, gross >= net, math consistency, confidence threshold).
- **Reflection Agent** fires only on validation failure. It diagnoses what went wrong and produces a correction rule that gets appended to `memory.json` for future runs.

Memory is capped at 20 entries. Only the 3 most recent learnings are injected into each extraction prompt to keep context tight.

---

## Project Structure

```
self-reflection-agent-WNS/
├── crewai_extraction.py   # main application
├── requirements.txt       # Python dependencies
├── .env                   # API credentials (not committed)
├── file.pdf               # input paystub document
├── memory.json            # auto-generated learnings (created on first run)
└── README.md
```

---

## Setup

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Configure environment variables**

Create a `.env` file in the project root:

```env
AWS_ACCESS_KEY_ID=your_access_key
AWS_SECRET_ACCESS_KEY=your_secret_key
AWS_DEFAULT_REGION=us-east-1
AWS_MODEL_ID=anthropic.claude-sonnet-4-5-20250929-v1:0
```

The LLM is served via AWS Bedrock. Make sure your IAM role or credentials have access to the model specified in `AWS_MODEL_ID`.

**3. Add your paystub PDF**

Place the PDF you want to process at `file.pdf` in the project root (or pass a custom path to `process_document()`).

---

## Running

```bash
python crewai_extraction.py
```

On success the script prints:

- Extraction confidence score
- Whether the data passed validation
- Any validation errors with field-level detail
- The reflection correction rule (if errors were found)
- The last 2 stored learnings from memory

---

## Output Schema

The extraction agent returns:

| Field | Type | Description |
|---|---|---|
| `employee_name` | string | Name on the paystub |
| `pay_period_start` | YYYY-MM-DD | Start of pay period |
| `pay_period_end` | YYYY-MM-DD | End of pay period |
| `pay_date` | YYYY-MM-DD | Date payment was issued |
| `gross_pay` | number | Total earnings before deductions |
| `net_pay` | number | Take-home pay |
| `total_deductions` | number | Sum of all deductions |
| `ytd_gross` | number | Year-to-date gross earnings |
| `confidence` | 0.0 - 1.0 | Model confidence in the extraction |

Validation requires `confidence >= 0.70` and checks that the math is internally consistent.

---

## Dependencies

| Package | Version |
|---|---|
| crewai | 0.130.0 |
| PyPDF2 | >= 3.0.1 |
| python-dotenv | 1.0.1 |
