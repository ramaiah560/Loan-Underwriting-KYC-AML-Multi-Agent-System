"""Synthetic sample data: applications, bureau records and (illustrative) credit policy.

All people, PANs and figures are invented. Replace with Lending Club / PaySim
data via scripts in ml/ for real experiments.
"""
from agentkit.rag import Document


def _normal_txns(salary: int) -> list[dict]:
    return [
        {"date": "2026-11-01", "amount": salary, "type": "credit", "channel": "neft", "country": "IN"},
        {"date": "2026-11-03", "amount": 18000, "type": "debit", "channel": "upi", "country": "IN"},
        {"date": "2026-11-10", "amount": 9000, "type": "debit", "channel": "card", "country": "IN"},
        {"date": "2026-11-20", "amount": 22000, "type": "debit", "channel": "neft", "country": "IN"},
        {"date": "2026-12-01", "amount": salary, "type": "credit", "channel": "neft", "country": "IN"},
    ]


SAMPLE_APPLICATIONS: dict[str, dict] = {
    "APP-1001": {
        "applicant": {
            "customer_id": "CUST-1", "name": "Ravi Kumar", "monthly_income": 150000, "loan_amount": 800000,
            "tenure_months": 60, "existing_emi": 10000, "years_employed": 6, "purpose": "home renovation",
        },
        "documents": {
            "id_proof": "Name: Ravi Kumar\nPAN: ABCPK1234M\nDOB: 1990-04-12\nAddress: 12 MG Road, Bengaluru\nValid till: 2031-01-01",
            "bank_statement": "Account holder: Ravi Kumar\nEmail: ravi.k@example.com\nPhone: 9876543210\nMonthly salary credit 150000",
        },
        "transactions": _normal_txns(150000),
    },
    "APP-1002": {
        "applicant": {
            "customer_id": "CUST-2", "name": "Sunita Rao", "monthly_income": 40000, "loan_amount": 1500000,
            "tenure_months": 36, "existing_emi": 12000, "years_employed": 1, "purpose": "car purchase",
        },
        "documents": {
            "id_proof": "Name: Sunita Rao\nPAN: BCDPR2345K\nDOB: 1995-09-30\nAddress: 4 Park Street, Kolkata\nValid till: 2029-06-30",
            "bank_statement": "Account holder: Sunita Rao\nMonthly salary credit 40000",
        },
        "transactions": _normal_txns(40000),
    },
    "APP-1003": {
        "applicant": {
            "customer_id": "CUST-3", "name": "Arjun Mehta", "monthly_income": 120000, "loan_amount": 500000,
            "tenure_months": 48, "existing_emi": 5000, "years_employed": 8, "purpose": "business expansion",
        },
        "documents": {
            "id_proof": "Name: Arjun Mehta\nPAN: CDEPM3456L\nDOB: 1985-01-20\nAddress: 77 Ring Road, Delhi\nValid till: 2032-03-15",
            "bank_statement": "Account holder: Arjun Mehta\nMonthly salary credit 120000",
        },
        "transactions": _normal_txns(120000) + [
            {"date": "2026-11-05", "amount": 49000, "type": "credit", "channel": "cash", "country": "IN"},
            {"date": "2026-11-09", "amount": 48500, "type": "credit", "channel": "cash", "country": "IN"},
            {"date": "2026-11-14", "amount": 49500, "type": "credit", "channel": "cash", "country": "IN"},
            {"date": "2026-11-21", "amount": 47000, "type": "credit", "channel": "cash", "country": "IN"},
            {"date": "2026-11-22", "amount": 180000, "type": "debit", "channel": "swift", "country": "IR"},
        ],
    },
    "APP-1004": {
        "applicant": {
            "customer_id": "CUST-4", "name": "Priya Nair", "monthly_income": 90000, "loan_amount": 300000,
            "tenure_months": 36, "existing_emi": 0, "years_employed": 4, "purpose": "education",
        },
        "documents": {
            "id_proof": "Name: Priya Nair\nPAN: DEFPN4567Q\nDOB: 1993-07-07\nAddress: 9 Marine Drive, Kochi\nValid till: 2023-05-01",
            "bank_statement": "Account holder: Priya Menon\nMonthly salary credit 90000",
        },
        "transactions": _normal_txns(90000),
    },
}

BUREAU_RECORDS: dict[str, dict] = {
    "ABCPK1234M": {"score": 790, "active_loans": 1, "defaults_24m": 0, "enquiries_6m": 1},
    "BCDPR2345K": {"score": 610, "active_loans": 3, "defaults_24m": 1, "enquiries_6m": 6},
    "CDEPM3456L": {"score": 760, "active_loans": 1, "defaults_24m": 0, "enquiries_6m": 2},
    "DEFPN4567Q": {"score": 720, "active_loans": 0, "defaults_24m": 0, "enquiries_6m": 1},
}

# Illustrative internal policy text (not real regulator wording).
POLICIES: list[Document] = [
    Document("CP-01", "Debt-to-income: total monthly obligations including the proposed EMI must not exceed 50% of verified net monthly income.", {"area": "credit"}),
    Document("CP-02", "Minimum bureau score: applicants with a bureau score below 650 are not eligible for unsecured personal loans.", {"area": "credit"}),
    Document("CP-03", "Past defaults: any default in the last 24 months requires rejection or senior credit committee review.", {"area": "credit"}),
    Document("KYC-01", "Identity documents must be valid on the date of application; expired documents cannot be accepted.", {"area": "kyc"}),
    Document("KYC-02", "The applicant name must match across identity proof, bank statement and application form; a name mismatch requires re-verification.", {"area": "kyc"}),
    Document("KYC-03", "The PAN must follow the format of five letters, four digits and one letter.", {"area": "kyc"}),
    Document("AML-01", "Cash deposits structured just below the 50,000 rupee reporting threshold are a red flag for structuring and must be escalated.", {"area": "aml"}),
    Document("AML-02", "Transfers to or from FATF high-risk jurisdictions require enhanced due diligence and a suspicious transaction report when unexplained.", {"area": "aml"}),
    Document("AML-03", "Large credits followed quickly by outward transfers of most of the amount indicate possible pass-through or layering activity.", {"area": "aml"}),
    Document("AML-04", "Accounts exhibiting anomalous transaction velocity, cash-in/out asymmetry, or balance-drain patterns in the top 1% of peer activity require enhanced AML review.", {"area": "aml"}),
]
