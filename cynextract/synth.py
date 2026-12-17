"""Synthetic document factory with exact ground truth.

Why synthetic?  Real tenant IDs / invoices are personal data (DPDP Act, UIDAI
masking rules) and Cynbit has no labelled corpus yet.  A parametric generator
gives (a) zero privacy risk, (b) perfectly known labels, (c) controlled
variation in *layout* and *scan quality* so we can measure exactly where the
pipeline breaks.  Layout "D" is never used during development and is used
only as an unseen-layout stress test.
"""
from __future__ import annotations

import json
import random
import subprocess
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import cv2
import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas

from .validators import add_months, gstin_check_char, verhoeff_check_digit

FIRST = ["Rajesh", "Anita", "Vikram", "Sunita", "Amit", "Priya", "Mohit", "Kavita", "Sanjay", "Neha",
         "Arjun", "Pooja", "Rahul", "Meena", "Deepak", "Ritu", "Karan", "Shweta", "Manish", "Divya",
         "Harish", "Nisha", "Gaurav", "Swati", "Rohit", "Anjali", "Vivek", "Komal", "Suresh", "Lata"]
LAST = ["Sharma", "Verma", "Gupta", "Meena", "Agarwal", "Joshi", "Rathore", "Shekhawat", "Saini", "Jain",
        "Choudhary", "Mathur", "Khandelwal", "Bhatt", "Singh", "Yadav", "Pareek", "Soni", "Goyal", "Mehta"]
BUILD = ["Sunrise Apartments", "Shree Residency", "Green Valley", "Lotus Heights", "Raj Villa",
         "Ganga Enclave", "Pink City Towers", "Maple Court", "Aravali Homes", "Krishna Nivas"]
LOCAL = ["C-Scheme", "Malviya Nagar", "Vaishali Nagar", "Mansarovar", "Jawahar Nagar", "Tonk Road",
         "Bani Park", "Raja Park", "Sodala", "Jagatpura", "Civil Lines", "Vidhyadhar Nagar"]
CITY = [("Jaipur", "Rajasthan", "3020"), ("Jodhpur", "Rajasthan", "3420"), ("Udaipur", "Rajasthan", "3130"),
        ("Kota", "Rajasthan", "3240"), ("Ajmer", "Rajasthan", "3050")]
CO_A = ["Shree", "Om", "Bharat", "Apex", "Nova", "Sigma", "Vertex", "Pinnacle", "Zenith", "Orbit", "Kalpana"]
CO_B = ["Traders", "Enterprises", "Solutions", "Industries", "Services", "Associates", "Infotech", "Logistics"]
CO_C = ["Pvt. Ltd.", "LLP", "& Co.", "India Pvt. Ltd.", "Pvt Ltd"]
ITEMS = ["Website development", "Cloud hosting (annual)", "SEO retainer", "Mobile app maintenance",
         "Data migration", "UI/UX design", "Technical audit", "Annual support contract", "Server setup",
         "Office stationery", "Laptop accessories", "Printing services"]
TITLES = ["Mr.", "Mrs.", "Ms.", "Shri", "Smt.", ""]


# ---------------------------------------------------------------- formatting
def indian_group(n: int | float, decimals: int = 0) -> str:
    s = f"{abs(n):.{decimals}f}"
    ip, _, fp = s.partition(".")
    if len(ip) > 3:
        head, tail = ip[:-3], ip[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        ip = ",".join(parts + [tail])
    return ip + ("." + fp if fp else "")


def fmt_money(rng: random.Random, n: int | float, decimals: int = 0) -> str:
    g = indian_group(n, decimals)
    return rng.choice([f"Rs. {g}/-", f"INR {g}", f"Rs.{g}", f"Rs. {g}"]) if decimals == 0 else g


_DATE_FMTS = ["%d/%m/%Y", "%d-%m-%Y", "%d %B %Y", "%d %b %Y", "%B %d, %Y", "%d.%m.%Y"]


def fmt_date(rng: random.Random, d: date, numeric_only: bool = False) -> str:
    fmts = _DATE_FMTS[:2] + _DATE_FMTS[5:] if numeric_only else _DATE_FMTS
    return d.strftime(rng.choice(fmts))


def person(rng: random.Random) -> str:
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def address(rng: random.Random) -> str:
    city, state, pin = rng.choice(CITY)
    return (f"Flat {rng.randint(101, 909)}, {rng.choice(BUILD)}, {rng.choice(LOCAL)}, "
            f"{city}, {state} {pin}{rng.randint(10, 99)}")


def company(rng: random.Random) -> str:
    return f"{rng.choice(CO_A)} {rng.choice(CO_B)} {rng.choice(CO_C)}"


def rand_date(rng: random.Random, lo: date, hi: date) -> date:
    return lo + timedelta(days=rng.randint(0, (hi - lo).days))


def make_id_number(rng: random.Random) -> str:
    base = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(10))
    return base + verhoeff_check_digit(base)


def make_gstin(rng: random.Random) -> str:
    state = rng.choice(["08", "07", "27", "29", "24", "09"])
    pan = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXY") for _ in range(5)) + \
          "".join(str(rng.randint(0, 9)) for _ in range(4)) + rng.choice("ABCDEFGHJKLMNPQRSTUVWXY")
    body = state + pan + str(rng.randint(1, 9)) + "Z"
    return body + gstin_check_char(body)


# ---------------------------------------------------------------- PDF canvas
class Sheet:
    def __init__(self, path: str, font: str = "Helvetica"):
        self.c = canvas.Canvas(path, pagesize=A4)
        self.W, self.H = A4
        self.y = self.H - 56
        self.font = font
        self.bold = {"Helvetica": "Helvetica-Bold", "Times-Roman": "Times-Bold",
                     "Courier": "Courier-Bold"}[font]

    def gap(self, n: float = 8):
        self.y -= n

    def text(self, x, s, size=10, bold=False, right=False, center=False, color=0):
        self.c.setFillGray(color)
        self.c.setFont(self.bold if bold else self.font, size)
        if right:
            self.c.drawRightString(x, self.y, s)
        elif center:
            self.c.drawCentredString(self.W / 2, self.y, s)
        else:
            self.c.drawString(x, self.y, s)

    def line(self, s, x=50, size=10, bold=False, center=False, dy=None, color=0):
        self.text(x, s, size, bold, center=center, color=color)
        self.y -= dy or size * 1.45

    def wrap(self, s: str, width: float, size: float, font=None) -> list[str]:
        font = font or self.font
        words, lines, cur = s.split(), [], ""
        for w in words:
            t = (cur + " " + w).strip()
            if stringWidth(t, font, size) <= width:
                cur = t
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines

    def para(self, s, x=50, width=495, size=10.5, leading=None):
        for ln in self.wrap(s, width, size):
            self.text(x, ln, size)
            self.y -= leading or size * 1.5
        self.y -= 4

    def kv_colon(self, label, value, x=50, size=10.5, width=495):
        lab = f"{label}: "
        wl = stringWidth(lab, self.bold, size)
        self.c.setFont(self.bold, size)
        self.c.drawString(x, self.y, lab)
        lines = self.wrap(value, width - wl, size)
        for i, ln in enumerate(lines):
            self.text(x + wl, ln, size)
            self.y -= size * 1.5
        if not lines:
            self.y -= size * 1.5

    def kv_gap(self, label, value, xl=50, xv=230, size=10.5, width=315):
        self.text(xl, label, size, bold=True)
        lines = self.wrap(value, width, size) or [""]
        for ln in lines:
            self.text(xv, ln, size)
            self.y -= size * 1.5
        self.c.setStrokeGray(0.8)
        self.c.line(xl, self.y + size * 0.7, xv + width, self.y + size * 0.7)
        self.y -= 2

    def kv_stack(self, label, value, x=50, size=11, width=480):
        self.text(x, label, 7.5, color=0.35)
        self.y -= 11
        for ln in self.wrap(value, width, size) or [""]:
            self.text(x, ln, size, bold=True)
            self.y -= size * 1.45
        self.y -= 4

    def save(self):
        self.c.showPage()
        self.c.save()


# ---------------------------------------------------------------- generators
@dataclass
class Doc:
    doc_type: str
    layout: str
    truth: dict
    pdf_path: str


def _title(s: Sheet, t: str):
    s.text(0, t, 15, bold=True, center=True)
    s.y -= 30


def gen_rental(rng: random.Random, layout: str, pdf: str) -> Doc:
    landlord, tenant = person(rng), person(rng)
    while tenant == landlord:
        tenant = person(rng)
    prop = address(rng)
    rent = rng.randrange(8000, 65001, 500)
    dep = rent * rng.choice([2, 3, 6])
    agr = rand_date(rng, date(2022, 1, 5), date(2026, 3, 25))
    start = agr + timedelta(days=rng.randint(0, 20))
    end = add_months(start, 11) - timedelta(days=1)
    maint = rng.randrange(500, 3500, 250)
    stamp = agr - timedelta(days=rng.randint(1, 6))
    notice = rng.choice(["one", "two", "three"])
    lt, tt = rng.choice(TITLES), rng.choice(TITLES)
    ln_, tn_ = f"{lt} {landlord}".strip(), f"{tt} {tenant}".strip()
    truth = dict(landlord_name=landlord, tenant_name=tenant, property_address=prop, monthly_rent=rent,
                 security_deposit=dep, start_date=start.isoformat(), end_date=end.isoformat(),
                 agreement_date=agr.isoformat())
    M = lambda n: fmt_money(rng, n)  # noqa: E731
    D = lambda d: fmt_date(rng, d)   # noqa: E731

    if layout == "A":     # prose (Times)
        s = Sheet(pdf, "Times-Roman")
        _title(s, "RENTAL AGREEMENT")
        s.para(f"This Rental Agreement is made on {D(agr)} between {ln_}, residing at {address(rng)}, "
               f"(hereinafter called the 'Landlord') and {tn_}, residing at {address(rng)}, "
               f"(hereinafter called the 'Tenant').", size=11.5)
        s.para(f"WHEREAS the Landlord is the lawful owner of the premises situated at {prop} and has agreed "
               f"to let the same to the Tenant on the following terms.", size=11.5)
        s.para(f"1. The tenancy shall commence from {D(start)} and shall continue until {D(end)}.", size=11.5)
        s.para(f"2. The Tenant shall pay a monthly rent of {M(rent)}, payable on or before the 5th day of "
               f"each calendar month.", size=11.5)
        s.para(f"3. The Tenant has paid an interest-free security deposit of {M(dep)}, refundable at the "
               f"time of vacating the premises.", size=11.5)
        s.para(f"4. The Tenant shall also pay maintenance charges of {M(maint)} per month to the society.", size=11.5)
        s.para(f"5. Either party may terminate this agreement by giving {notice} months' notice in writing.", size=11.5)
        s.para(f"Stamp paper was purchased on {D(stamp)}.", size=11.5)
        s.gap(30)
        s.text(60, "________________", 11)
        s.text(380, "________________", 11)
        s.y -= 14
        s.text(60, "Landlord", 10)
        s.text(380, "Tenant", 10)
    elif layout == "B":   # key: value
        s = Sheet(pdf, "Helvetica")
        _title(s, "RESIDENTIAL RENTAL AGREEMENT")
        rows = [("Landlord", ln_), ("Tenant", tn_), ("Premises", prop), ("Monthly Rent", M(rent)),
                ("Security Deposit", M(dep)), ("Start Date", D(start)), ("End Date", D(end)),
                ("Agreement Date", D(agr)), ("Maintenance", M(maint)), ("Stamp Paper Date", D(stamp)),
                ("Notice Period", f"{notice.capitalize()} months")]
        rng.shuffle(rows)
        for k, v in rows:
            s.kv_colon(k, v)
    elif layout == "C":   # two-column form, synonyms, no colons
        s = Sheet(pdf, "Helvetica")
        _title(s, "LEAVE AND LICENSE / LEASE DEED")
        rows = [("Lessor", ln_), ("Lessee", tn_), ("Demised Premises", prop), ("Rent per month", M(rent)),
                ("Refundable Deposit", M(dep)), ("Commencement Date", D(start)), ("Expiry Date", D(end)),
                ("Date of Agreement", D(agr)), ("Maintenance charges", M(maint)),
                ("Stamp paper dated", D(stamp)), ("Lock-in period", "Six months")]
        rng.shuffle(rows)
        for k, v in rows:
            s.kv_gap(k, v)
    else:                 # D: schedule of particulars (UNSEEN wording)
        s = Sheet(pdf, "Times-Roman")
        _title(s, "SCHEDULE OF PARTICULARS")
        rows = [("Name of Lessor", ln_), ("Name of Lessee", tn_), ("Description of Premises", prop),
                ("Rent payable per month", M(rent)), ("Interest-free security deposit", M(dep)),
                ("Term commences on", D(start)), ("Term ends on", D(end)), ("Executed on", D(agr)),
                ("Society maintenance (monthly)", M(maint)), ("Stamp duty paid on", D(stamp))]
        for i, (k, v) in enumerate(rows, 1):
            s.kv_gap(f"{i}. {k}", v, size=11, xv=260, width=285)
    s.save()
    return Doc("rental_agreement", layout, truth, pdf)


def gen_id(rng: random.Random, layout: str, pdf: str) -> Doc:
    name = person(rng)
    dob = rand_date(rng, date(1960, 1, 1), date(2004, 12, 31))
    gender = rng.choice(["Male", "Female"])
    idn = make_id_number(rng)
    addr = address(rng)
    issued = rand_date(rng, date(2015, 1, 1), date(2025, 6, 1))
    mobile = "9" + "".join(str(rng.randint(0, 9)) for _ in range(9))
    enrol = f"{rng.randint(1000, 9999)}/{rng.randint(10000, 99999)}/{rng.randint(10000, 99999)}"
    idn_s = f"{idn[:4]} {idn[4:8]} {idn[8:]}"
    truth = dict(name=name, dob=dob.isoformat(), gender=gender, id_number=idn, address=addr)
    s = Sheet(pdf, "Helvetica")
    s.text(0, "SAMPLE IDENTITY CARD (SYNTHETIC TEST DATA)", 13, bold=True, center=True)
    s.y -= 34
    ddob = fmt_date(rng, dob, numeric_only=True)
    if layout == "A":
        s.kv_colon("Name", name)
        s.kv_colon("Date of Birth", ddob)
        s.kv_colon("Gender", gender)
        s.kv_colon("ID Number", idn_s)
        s.kv_colon("Address", addr)
        s.kv_colon("Mobile", mobile)
        s.kv_colon("Enrolment No", enrol)
        s.kv_colon("Issued", fmt_date(rng, issued, True))
    elif layout == "B":
        s.kv_gap("Name of Holder", name)
        s.kv_gap("DOB", ddob)
        s.kv_gap("Sex", gender.upper() if rng.random() < .5 else gender)
        s.kv_gap("UID", idn_s)
        s.kv_gap("Residential Address", addr)
        s.kv_gap("Phone", mobile)
        s.kv_gap("Valid from", fmt_date(rng, issued, True))
    elif layout == "C":
        s.kv_stack("FULL NAME", name)
        s.kv_stack("DATE OF BIRTH", ddob)
        s.kv_stack("GENDER", gender)
        s.kv_stack("IDENTITY NUMBER", idn_s)
        s.kv_stack("ADDRESS", addr)
        s.kv_stack("MOBILE", mobile)
    else:                 # D: label-free card (UNSEEN)
        s.line(name, x=70, size=15, bold=True, dy=26)
        s.line(f"{ddob}   |   {gender}", x=70, size=11, dy=22)
        for ln in s.wrap(addr, 400, 10.5):
            s.line(ln, x=70, size=10.5)
        s.gap(18)
        s.line(idn_s, x=70, size=18, bold=True, dy=26)
        s.line(f"VID issued {fmt_date(rng, issued, True)}", x=70, size=8, color=0.4)
    s.save()
    return Doc("id_card", layout, truth, pdf)


def gen_invoice(rng: random.Random, layout: str, pdf: str) -> Doc:
    vendor, buyer = company(rng), company(rng)
    vg, bg = make_gstin(rng), make_gstin(rng)
    inv_no = rng.choice([f"INV-{rng.randint(2023, 2026)}-{rng.randint(1, 9999):05d}",
                         f"{rng.choice(['CYN', 'SHR', 'TX'])}/{rng.randint(23, 26)}-{rng.randint(24, 27)}/{rng.randint(1, 999):04d}",
                         f"{rng.choice(['A', 'B', 'GST'])}{rng.randint(10000, 99999)}"])
    d_inv = rand_date(rng, date(2023, 4, 1), date(2026, 11, 30))
    d_due = d_inv + timedelta(days=rng.choice([7, 15, 30]))
    n_items = rng.randint(1, 4)
    items = []
    for _ in range(n_items):
        q, r = rng.randint(1, 20), rng.randrange(500, 60000, 250)
        items.append((rng.choice(ITEMS), q, r, q * r))
    sub = float(sum(i[3] for i in items))
    gst = round(sub * 0.18, 2)
    total = round(sub + gst, 2)
    truth = dict(vendor_name=vendor, vendor_gstin=vg, invoice_number=inv_no, invoice_date=d_inv.isoformat(),
                 buyer_name=buyer, subtotal=sub, gst_amount=gst, total=total)
    dd = lambda d: fmt_date(rng, d)  # noqa: E731
    G = lambda x: indian_group(x, 2)  # noqa: E731
    font = rng.choice(["Helvetica", "Times-Roman", "Courier"]) if layout != "B" else "Helvetica"
    s = Sheet(pdf, font)

    def items_table(y_gap=6):
        s.gap(y_gap)
        s.text(50, "Description", 9.5, True); s.text(330, "Qty", 9.5, True)
        s.text(400, "Rate", 9.5, True); s.text(545, "Amount", 9.5, True, right=True)
        s.y -= 15
        for desc, q, r, a in items:
            s.text(50, desc, 9.5); s.text(330, str(q), 9.5)
            s.text(400, G(r), 9.5); s.text(545, G(a), 9.5, right=True)
            s.y -= 14
        s.gap(8)

    def totals(l1, l2, l3):
        for lab, val, b in ((l1, sub, False), (l2, gst, False), (l3, total, True)):
            s.text(330, lab, 10.5, b); s.text(545, G(val), 10.5, b, right=True)
            s.y -= 16

    if layout == "A":
        s.line(vendor, size=16, bold=True, center=True, dy=20)
        s.line(address(rng), size=9, center=True, dy=14)
        s.line(f"GSTIN: {vg}", size=10, center=True, dy=26)
        s.line("TAX INVOICE", size=13, bold=True, center=True, dy=26)
        s.kv_colon("Invoice No", inv_no)
        s.kv_colon("Invoice Date", dd(d_inv))
        s.kv_colon("Due Date", dd(d_due))
        s.gap(6)
        s.kv_colon("Bill To", buyer)
        s.kv_colon("Buyer GSTIN", bg)
        items_table()
        totals("Subtotal", "GST @ 18%", "Grand Total")
    elif layout == "B":
        s.line("INVOICE", size=15, bold=True, center=True, dy=28)
        s.kv_colon("Supplier", vendor)
        s.kv_colon("Supplier GSTIN", vg)
        s.kv_colon("Invoice #", inv_no)
        s.kv_colon("Date", dd(d_inv))
        s.kv_colon("Payment due", dd(d_due))
        s.kv_colon("Buyer", buyer)
        s.kv_colon("Buyer GSTIN", bg)
        items_table()
        totals("Taxable Value", "IGST 18%", "Total Amount")
    elif layout == "C":
        s.line("TAX INVOICE / BILL OF SUPPLY", size=13, bold=True, center=True, dy=28)
        s.kv_gap("Sold By", vendor)
        s.kv_gap("GST No.", vg)
        s.kv_gap("Bill No.", inv_no)
        s.kv_gap("Dt.", dd(d_inv))
        s.kv_gap("Customer", buyer)
        s.kv_gap("Customer GST No.", bg)
        items_table()
        totals("Amount before tax", "Tax", "Net Payable")
    else:                 # D: stacked, unseen vocabulary
        s.line("INVOICE", size=15, bold=True, center=True, dy=28)
        s.kv_stack("FROM", vendor)
        s.kv_stack("SUPPLIER TAX ID", vg)
        s.kv_stack("INVOICE REFERENCE", inv_no)
        s.kv_stack("ISSUED ON", dd(d_inv))
        s.kv_stack("DUE BY", dd(d_due))
        s.kv_stack("INVOICED TO", buyer)
        s.kv_stack("RECIPIENT TAX ID", bg)
        items_table()
        totals("Net value", "Tax (18%)", "Total Invoice Value (incl. tax)")
    s.save()
    return Doc("invoice", layout, truth, pdf)


GENERATORS = {"rental_agreement": gen_rental, "id_card": gen_id, "invoice": gen_invoice}


# ---------------------------------------------------------------- degradation
def rasterize(pdf: str, png: str, dpi: int = 200):
    out = png[:-4]
    subprocess.run(["pdftoppm", "-r", str(dpi), "-png", "-singlefile", pdf, out], check=True)


def degrade(img: np.ndarray, level: str, rng: np.random.Generator) -> np.ndarray:
    if level == "clean":
        return img
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    if level == "noisy":
        ang, blur, noise, contrast, sp, scale = rng.normal(0, 1.1), 0.9, 10, 0.88, 0.0, 1.0
    else:  # poor
        ang, blur, noise, contrast, sp, scale = rng.normal(0, 2.2), 1.2, 20, 0.75, 0.003, 0.75
    ang = float(np.clip(ang, -4, 4))
    if scale < 1:
        out = cv2.resize(out, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    out = cv2.warpAffine(out, M, (w, h), borderValue=(245, 245, 245))
    out = cv2.GaussianBlur(out, (0, 0), blur)
    out = 255 - (255 - out) * contrast                    # washed-out ink
    yy = np.linspace(0, 1, h)[:, None, None]
    out = out - 28 * yy * (1 if level == "poor" else 0.3)  # uneven lighting
    out = out + rng.normal(0, noise, out.shape)
    if sp:
        mask = rng.random(out.shape[:2])
        out[mask < sp / 2] = 0
        out[mask > 1 - sp / 2] = 255
    return np.clip(out, 0, 255).astype(np.uint8)


LEVELS = ("digital", "clean", "noisy", "poor")


def build_corpus(out_dir: str | Path, split: str, seed: int, n_per_cell: int,
                 layouts=("A", "B", "C"), levels=LEVELS) -> list[dict]:
    """Create PDFs (+ degraded PNG scans) and return the manifest rows."""
    out = Path(out_dir) / split
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)
    rows = []
    for dt, gen in GENERATORS.items():
        for lay in layouts:
            for lvl in levels:
                for i in range(n_per_cell):
                    did = f"{split}_{dt}_{lay}_{lvl}_{i:02d}"
                    pdf = str(out / f"{did}.pdf")
                    doc = gen(rng, lay, pdf)
                    path = pdf
                    if lvl != "digital":
                        png = str(out / f"{did}.png")
                        rasterize(pdf, png)
                        img = cv2.imread(png)
                        cv2.imwrite(png, degrade(img, lvl, nprng))
                        path = png
                    rows.append(dict(id=did, split=split, doc_type=dt, layout=lay, level=lvl,
                                     path=path, truth=doc.truth))
    with open(out / "manifest.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


def load_manifest(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(x) for x in f]
