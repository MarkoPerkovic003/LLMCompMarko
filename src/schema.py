from __future__ import annotations
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field

class LineItem(BaseModel):
    description: Optional[str] = None
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    total: Optional[float] = None

class ExtractedInvoice(BaseModel):
    invoice_number: Optional[str] = None
    invoice_date: Optional[str] = None  # ISO: YYYY-MM-DD bevorzugt
    total_amount: Optional[float] = None
    currency: Optional[str] = None
    vendor_name: Optional[str] = None
    vendor_vat: Optional[str] = None
    buyer_name: Optional[str] = None
    buyer_vat: Optional[str] = None
    purchase_order: Optional[str] = None
    line_items: Optional[List[LineItem]] = None
    raw_text: Optional[str] = None

class AgentRunResult(BaseModel):
    agent_name: str
    file_name: str
    success: bool
    error: Optional[str] = None
    latency_ms: Optional[int] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cost_estimate: Optional[float] = None
    model: Optional[str] = None
    data: Optional[ExtractedInvoice] = None
    raw_response: Optional[Dict[str, Any]] = None

DEFAULT_PROMPT = (
    "You are an expert at extracting structured data from invoices. "
    "Return ONLY valid JSON that matches the provided JSON Schema. "
    "If a field is missing, set it to null. Do not include markdown fences.\n\n"
    "Required fields: invoice_number, invoice_date, total_amount, currency, vendor_name.\n"
    "Optional fields: vendor_vat, buyer_name, buyer_vat, purchase_order, line_items[].\n\n"
    "Be careful with OCR artifacts: de-hyphenate split words, merge columns, "
    "and preserve decimal separators. If uncertain, use null."
)

JSON_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "properties": {
        "invoice_number": {"type": ["string", "null"]},
        "invoice_date": {"type": ["string", "null"]},
        "total_amount": {"type": ["number", "null"]},
        "currency": {"type": ["string", "null"]},
        "vendor_name": {"type": ["string", "null"]},
        "vendor_vat": {"type": ["string", "null"]},
        "buyer_name": {"type": ["string", "null"]},
        "buyer_vat": {"type": ["string", "null"]},
        "purchase_order": {"type": ["string", "null"]},
        "line_items": {
            "type": ["array", "null"],
            "items": {
                "type": "object",
                "properties": {
                    "description": {"type": ["string", "null"]},
                    "quantity": {"type": ["number", "null"]},
                    "unit_price": {"type": ["number", "null"]},
                    "total": {"type": ["number", "null"]},
                },
                "additionalProperties": True,
            },
        },
        "raw_text": {"type": ["string", "null"]},
    },
    "required": [
        "invoice_number",
        "invoice_date",
        "total_amount",
        "currency",
        "vendor_name",
    ],
    "additionalProperties": True,
}

DEFAULT_PRICING = {
    "input_per_million": 0.50,   # € / 1M input tokens (Beispielwerte)
    "output_per_million": 1.50,  # € / 1M output tokens
}
