from __future__ import annotations
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from .schema import AgentRunResult, ExtractedInvoice

# 👉 Falls du nur drei Felder bewerten willst, setze hier:
EVAL_FIELDS = ["invoice_number", "invoice_date", "total_amount"]
# Wenn du auch currency/vendor_name bewerten möchtest, nimm stattdessen:
# EVAL_FIELDS = ["invoice_number", "invoice_date", "total_amount", "currency", "vendor_name"]

class InvoiceData(BaseModel):
    invoice_number: str
    invoice_date: str
    total_amount: float

class InvoiceGroundTruth(BaseModel):
    invoice_number: str
    invoice_date: str
    total_amount: float

class GroundTruth(BaseModel):
    invoices: Dict[str, InvoiceGroundTruth]

def compute_metrics(ground_truth: Dict[str, Dict[str, any]], results: list) -> dict:
    """
    Compute accuracy metrics comparing extraction results against ground truth.
    """
    metrics = {
        "total": 0,
        "success": 0,
        "field_matches": {
            "invoice_number": 0,
            "invoice_date": 0,
            "total_amount": 0
        }
    }
    
    try:
        gt = GroundTruth(invoices=ground_truth)
        for filename, truth in gt.invoices.items():
            # Find matching results using model attributes
            file_results = [r for r in results if r.file_name == filename]
            if not file_results:
                continue
                
            metrics["total"] += 1
            for result in file_results:
                if not result.success or not result.data:
                    continue
                    
                data = result.data
                # Compare fields with safe float conversion
                if data.invoice_number == truth.invoice_number:
                    metrics["field_matches"]["invoice_number"] += 1
                if data.invoice_date == truth.invoice_date:
                    metrics["field_matches"]["invoice_date"] += 1
                if data.total_amount and abs(float(data.total_amount) - truth.total_amount) < 0.01:
                    metrics["field_matches"]["total_amount"] += 1
                    
                # Count full matches
                if (data.invoice_number == truth.invoice_number and
                    data.invoice_date == truth.invoice_date and
                    data.total_amount and 
                    abs(float(data.total_amount) - truth.total_amount) < 0.01):
                    metrics["success"] += 1
    except Exception as e:
        print(f"Error validating ground truth: {e}")

    return metrics
