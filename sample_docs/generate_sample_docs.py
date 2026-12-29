"""
Generates sample demonstration insurance policy DOCX files in sample_docs/.
These are purely fictional demo documents for testing RAG and evaluation.
"""

import os
import docx

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def create_motor_policy_doc() -> str:
    doc = docx.Document()
    doc.add_heading("Sample Comprehensive Motor Insurance Policy Wording (Demo)", level=1)
    doc.add_paragraph(
        "DISCLAIMER: This is a fictional demonstration document created for educational "
        "and software testing purposes. It does not represent any real insurer or HDFC ERGO policy."
    )

    doc.add_heading("Section 1: Coverage Overview", level=2)
    doc.add_paragraph(
        "This Comprehensive Motor Insurance Policy covers loss or damage to the insured "
        "vehicle caused by accidental external means, fire, explosion, self-ignition, lightning, "
        "burglary, housebreaking, or theft, as well as third-party legal liability for bodily "
        "injury or property damage as per applicable motor vehicle laws."
    )
    doc.add_paragraph(
        "The Insured Declared Value (IDV) for demo policy POL-1001 is INR 8,50,000. "
        "Roadside assistance is included for breakdowns within 100 km of city limits."
    )

    doc.add_heading("Section 2: Deductibles and Zero Depreciation", level=2)
    doc.add_paragraph(
        "A compulsory deductible of INR 1,000 applies to private car claims under 1500cc "
        "and INR 2,000 for vehicles above 1500cc. With the Zero Depreciation add-on active, "
        "no depreciation is deducted on plastic, rubber, nylon, or fiberglass parts for up to "
        "two own-damage claims per policy year."
    )

    doc.add_heading("Section 3: General Exclusions", level=2)
    doc.add_paragraph(
        "The policy does not cover: (a) general wear and tear or mechanical/electrical breakdown; "
        "(b) damage caused while driving under the influence of intoxicating liquor or drugs; "
        "(c) driving without a valid and effective driving license; "
        "(d) consequential loss or depreciation in market value; "
        "(e) use of the vehicle outside the geographical area or for unauthorized commercial racing."
    )

    doc.add_heading("Section 4: Claim Intimation and Required Documents (Demo)", level=2)
    doc.add_paragraph(
        "Claims should be intimated within 48 hours of an accident or immediately upon theft. "
        "For a Motor Accident claim, the demo checklist includes: Signed Claim Form, Driving License Copy, "
        "Vehicle Registration Certificate (RC), FIR / Police Report (if third-party injury or major collision), "
        "Repair Estimate / Garage Invoice, and Photos of Vehicle Damage."
    )
    doc.add_paragraph(
        "For a Motor Theft claim, the demo checklist includes: Signed Claim Form, FIR Copy, "
        "Untraced Police Report, Vehicle Registration Certificate (RC), Original Vehicle Keys, "
        "and RTO Intimation Letter. All claim approvals remain subject to human surveyor verification."
    )

    path = os.path.join(OUTPUT_DIR, "Sample_Motor_Policy_Demo.docx")
    doc.save(path)
    return path


def create_health_policy_doc() -> str:
    doc = docx.Document()
    doc.add_heading("Sample Family Floater Health Insurance Policy Wording (Demo)", level=1)
    doc.add_paragraph(
        "DISCLAIMER: This is a fictional demonstration document created for educational "
        "and software testing purposes. It does not represent any real insurer or HDFC ERGO policy."
    )

    doc.add_heading("Section 1: In-Patient Hospitalization Coverage", level=2)
    doc.add_paragraph(
        "The policy covers reasonable and customary medical expenses incurred during "
        "in-patient hospitalization for a minimum period of 24 consecutive hours due to "
        "illness or accidental injury. Covered expenses include room rent (up to 1% of Sum Insured "
        "per day for standard rooms), ICU charges, surgeon fees, anesthetist fees, diagnostic tests, "
        "and prescribed medicines."
    )
    doc.add_paragraph(
        "Pre-hospitalization medical expenses are covered for 30 days prior to admission, and "
        "post-hospitalization expenses are covered for 60 days after discharge."
    )

    doc.add_heading("Section 2: Waiting Periods", level=2)
    doc.add_paragraph(
        "Initial Waiting Period: Claims for any illness other than accidental injury are not "
        "payable during the first 30 days from the policy inception date. "
        "Specific Illness Waiting Period: A 24-month waiting period applies to listed procedures "
        "such as cataract surgery, hernia repair, joint replacement, and sinusitis surgery. "
        "Pre-Existing Diseases (PED): Covered after 36 months of continuous renewal."
    )

    doc.add_heading("Section 3: Exclusions", level=2)
    doc.add_paragraph(
        "This policy excludes: cosmetic or aesthetic surgery unless medically necessary after an "
        "accident; experimental or unproven treatments; routine dental or optical checkups; "
        "non-medical items such as toiletries and administrative registration charges; "
        "and self-inflicted injuries."
    )

    doc.add_heading("Section 4: Health Claim Documentation (Demo)", level=2)
    doc.add_paragraph(
        "Reimbursement claims must be submitted within 15 days of hospital discharge. "
        "The demo document checklist for Health Hospitalization includes: Signed Claim Form, "
        "Hospital Discharge Summary, Itemized Hospital Bills & Payment Receipts, "
        "Diagnostic & Lab Reports, Doctor Prescription / Consultation Notes, and Photo ID Proof."
    )

    path = os.path.join(OUTPUT_DIR, "Sample_Health_Policy_Demo.docx")
    doc.save(path)
    return path


if __name__ == "__main__":
    p1 = create_motor_policy_doc()
    p2 = create_health_policy_doc()
    print(f"Created: {p1}")
    print(f"Created: {p2}")
