"""
Sample dummy policy records and demonstration claim-document requirements.
All data here is strictly for local demonstration and testing.
"""

from typing import Dict, List

# Dummy policy records for Tool A (Policy Details Lookup)
# Note: Customer IDs are dummy identifiers; no real PII is stored.
SAMPLE_POLICIES: List[Dict[str, str]] = [
    {
        "policy_id": "POL-1001",
        "customer_id": "CUST-DEMO-01",
        "policy_type": "Comprehensive Motor Insurance",
        "policy_status": "Active",
        "coverage_period": "2025-04-01 to 2026-03-31",
        "policy_category": "Motor",
        "coverage_limit": "INR 8,50,000 (IDV)",
        "notes": "Includes zero-depreciation add-on and roadside assistance (demo record).",
    },
    {
        "policy_id": "POL-1002",
        "customer_id": "CUST-DEMO-02",
        "policy_type": "Family Floater Health Insurance",
        "policy_status": "Active",
        "coverage_period": "2025-01-15 to 2026-01-14",
        "policy_category": "Health",
        "coverage_limit": "INR 10,00,000",
        "notes": "30-day initial waiting period; 24-month waiting period for listed procedures (demo record).",
    },
    {
        "policy_id": "POL-1003",
        "customer_id": "CUST-DEMO-03",
        "policy_type": "Standard Fire & Home Contents Policy",
        "policy_status": "Expired",
        "coverage_period": "2024-02-01 to 2025-01-31",
        "policy_category": "Home",
        "coverage_limit": "INR 25,00,000",
        "notes": "Policy expired; renewal required before new claims can be processed (demo record).",
    },
    {
        "policy_id": "POL-1004",
        "customer_id": "CUST-DEMO-04",
        "policy_type": "Third-Party Motor Liability",
        "policy_status": "Active",
        "coverage_period": "2025-06-10 to 2026-06-09",
        "policy_category": "Motor",
        "coverage_limit": "As per Motor Vehicles Act (Third-Party Only)",
        "notes": "Own-damage repairs are NOT covered under Third-Party Only policy (demo record).",
    },
    {
        "policy_id": "POL-1005",
        "customer_id": "CUST-DEMO-05",
        "policy_type": "Individual Health Guard Plan",
        "policy_status": "Suspended",
        "coverage_period": "2025-03-01 to 2026-02-28",
        "policy_category": "Health",
        "coverage_limit": "INR 5,00,000",
        "notes": "Policy suspended pending premium reconciliation (demo record).",
    },
]

# Explicitly defined DEMO claim document requirements for Tool B.
# These are demonstration rules only, NOT universal insurance rules.
DEMO_CLAIM_REQUIREMENTS: Dict[str, List[str]] = {
    "Motor Accident": [
        "Signed Claim Form",
        "Driving License Copy",
        "Vehicle Registration Certificate (RC)",
        "FIR / Police Report (if third-party injury or major collision)",
        "Repair Estimate / Garage Invoice",
        "Photos of Vehicle Damage",
    ],
    "Motor Theft": [
        "Signed Claim Form",
        "FIR Copy",
        "Untraced Police Report",
        "Vehicle Registration Certificate (RC)",
        "Original Vehicle Keys",
        "RTO Intimation Letter",
    ],
    "Health Hospitalization": [
        "Signed Claim Form",
        "Hospital Discharge Summary",
        "Itemized Hospital Bills & Payment Receipts",
        "Diagnostic & Lab Reports",
        "Doctor Prescription / Consultation Notes",
        "Photo ID Proof",
    ],
    "Home Burglary / Theft": [
        "Signed Claim Form",
        "FIR / Police Report",
        "List of Stolen Items with Approximate Value",
        "Purchase Invoices (where available)",
        "Photos of Forced Entry / Damage",
    ],
}

# Flattened list of all known document names for UI multi-select convenience
ALL_DEMO_DOCUMENTS: List[str] = sorted(
    {doc for docs in DEMO_CLAIM_REQUIREMENTS.values() for doc in docs}
)
