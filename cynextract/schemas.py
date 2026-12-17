"""Document-type ontology: which fields exist, how they are typed, and the
vocabulary used to find them. This is the *only* place that is document
specific; adding a new document type means adding a schema here (plus
optional validators), not writing a new parser."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FieldSpec:
    name: str
    vtype: str                      # name|address|date|money|id12|gstin|code|gender|company
    labels: tuple[str, ...]         # synonyms that may introduce the value
    # context keywords for typed-value mining (date / money / ids)
    pos: tuple[str, ...] = ()
    neg: tuple[str, ...] = ()
    required: bool = True


RENTAL = "rental_agreement"
IDCARD = "id_card"
INVOICE = "invoice"

SCHEMAS: dict[str, list[FieldSpec]] = {
    RENTAL: [
        FieldSpec("landlord_name", "name", ("landlord", "lessor", "owner")),
        FieldSpec("tenant_name", "name", ("tenant", "lessee")),
        FieldSpec("property_address", "address",
                  ("premises", "property address", "property", "demised premises", "address of premises")),
        FieldSpec("monthly_rent", "money", ("monthly rent", "rent per month", "monthly rental", "rent"),
                  pos=("rent", "rental", "monthly", "per month"),
                  neg=("deposit", "advance", "security", "maintenance", "stamp", "brokerage")),
        FieldSpec("security_deposit", "money",
                  ("security deposit", "refundable deposit", "deposit", "advance"),
                  pos=("deposit", "advance", "security", "refundable"),
                  neg=("monthly rent", "per month", "maintenance", "stamp", "brokerage")),
        FieldSpec("start_date", "date",
                  ("lease start", "start date", "commencement date", "commencing", "effective from", "w.e.f"),
                  pos=("commenc", "start", "begin", "effective", "w.e.f", "from"),
                  neg=("expir", "end", "until", "till", "stamp", "dated", "executed", "made on")),
        FieldSpec("end_date", "date",
                  ("lease end", "end date", "expiry date", "expires on", "ending on", "valid until", "valid till"),
                  pos=("end", "expir", "until", "till", "upto", "terminat", "valid"),
                  neg=("commenc", "start", "begin", "stamp", "dated", "executed", "made on")),
        FieldSpec("agreement_date", "date",
                  ("agreement date", "date of agreement", "executed on", "made on", "dated"),
                  pos=("made on", "dated", "executed", "agreement date", "date of agreement", "day of"),
                  neg=("commenc", "start", "end", "expir", "until", "stamp", "from")),
    ],
    IDCARD: [
        FieldSpec("name", "name", ("full name", "name of holder", "name")),
        FieldSpec("dob", "date", ("date of birth", "dob", "d.o.b", "born"),
                  pos=("birth", "dob", "d.o.b", "born"), neg=("issue", "valid", "printed")),
        FieldSpec("gender", "gender", ("gender", "sex")),
        FieldSpec("id_number", "id12", ("identity number", "id number", "id no", "uid", "number"),
                  pos=("id", "identity", "uid", "number"), neg=("enrol", "mobile", "phone", "vid")),
        FieldSpec("address", "address", ("residential address", "address", "resides at", "residence")),
    ],
    INVOICE: [
        FieldSpec("vendor_name", "company", ("supplier name", "sold by", "vendor", "supplier", "seller", "from")),
        FieldSpec("vendor_gstin", "gstin", ("supplier gstin", "gstin", "gst no", "gst number", "gstin/uin"),
                  pos=("supplier", "seller", "vendor", "from", "gstin", "gst"),
                  neg=("bill to", "buyer", "customer", "recipient", "billed to", "ship")),
        FieldSpec("invoice_number", "code", ("invoice number", "invoice no", "invoice #", "inv no", "bill no")),
        FieldSpec("invoice_date", "date", ("invoice date", "date of issue", "bill date", "dt", "date"),
                  pos=("invoice date", "invoice dt", "bill date", "date of issue", "date", "dt"),
                  neg=("due", "order", "delivery", "supply", "payment", "valid")),
        FieldSpec("buyer_name", "company", ("bill to", "billed to", "buyer", "customer", "consignee", "sold to")),
        FieldSpec("subtotal", "money",
                  ("subtotal", "sub total", "taxable value", "taxable amount", "amount before tax", "net amount"),
                  pos=("subtotal", "sub total", "taxable", "before tax", "net amount", "excl"),
                  neg=("grand", "payable", "gst", "igst", "cgst", "sgst", "incl", "tax @")),
        FieldSpec("gst_amount", "money", ("igst", "gst", "tax amount", "total tax", "tax"),
                  pos=("gst", "igst", "tax", "cgst"),
                  neg=("taxable", "before tax", "grand", "payable", "incl", "excl", "subtotal", "sub total")),
        FieldSpec("total", "money",
                  ("grand total", "total amount", "net payable", "amount payable", "total invoice value", "total"),
                  pos=("grand total", "net payable", "amount payable", "invoice value", "total amount", "total"),
                  neg=("sub", "taxable", "before", "gst", "tax ")),
    ],
}

# Labels that introduce *other* things on these documents. They stop address
# continuation and prevent a nearby distractor from being read as a value.
DISTRACTOR_LABELS = (
    "maintenance", "stamp", "notice period", "lock-in", "lock in", "witness", "signature",
    "purpose", "terms", "mobile", "phone", "email", "father", "enrolment", "enrollment",
    "due date", "order", "place of supply", "hsn", "pan", "bank", "ifsc", "account", "qty",
    "description", "item", "rate", "shipping", "ship to", "issued", "valid", "vid", "pin",
    "particulars", "schedule", "bill of", "payment", "terms of payment",
)

FIELD_ORDER = {k: [f.name for f in v] for k, v in SCHEMAS.items()}


def spec(doc_type: str, field: str) -> FieldSpec:
    for f in SCHEMAS[doc_type]:
        if f.name == field:
            return f
    raise KeyError(field)
