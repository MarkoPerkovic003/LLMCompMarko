from __future__ import annotations
import asyncio  # Add this import
import dataclasses
import base64
import json
import time
from typing import Dict, Any, Optional
import httpx
import fitz  # PyMuPDF
import uuid
import os
import re

from .schema import (
    AgentRunResult,
    ExtractedInvoice,
    JSON_SCHEMA,
    DEFAULT_PRICING,
)

@dataclasses.dataclass
class AgentConfig:
    name: str
    endpoint: str
    api_key_env: str = "GENAI_API_KEY"
    model: str = "default"
    supports_pdf_upload: bool = True
    send_json_schema: bool = False  # Default False for Syntax Studio
    provider: str = "syntax_studio" # Default to Syntax Studio
    pricing: Dict[str, float] = dataclasses.field(default_factory=lambda: DEFAULT_PRICING)
    timeout_s: int = 120
    headers: Dict[str, str] = dataclasses.field(default_factory=dict)
    query: Dict[str, str] = dataclasses.field(default_factory=dict)

    @property
    def api_key(self) -> str:
        return os.environ[self.api_key_env]

class BaseAgentClient:
    def __init__(self, cfg: AgentConfig, http: httpx.AsyncClient):
        self.cfg = cfg
        self.http = http

    def _pricing(self) -> Dict[str, float]:
        p = DEFAULT_PRICING.copy()
        p.update(self.cfg.pricing or {})
        return p

    def _estimate_cost(self, input_tokens: Optional[int], output_tokens: Optional[int]) -> Optional[float]:
        if input_tokens is None and output_tokens is None:
            return None
        pr = self._pricing()
        i_cost = (input_tokens or 0) / 1_000_000 * pr["input_per_million"]
        o_cost = (output_tokens or 0) / 1_000_000 * pr["output_per_million"]
        return round(i_cost + o_cost, 6)

    async def extract(self, *, pdf_bytes: bytes, filename: str, prompt: str) -> AgentRunResult:
        raise NotImplementedError
    
    from typing import Any, Dict

def _nz(v):
    # leere Strings/None -> None
    return None if v is None or (isinstance(v, str) and v.strip() == "") else v

def _to_float(v):
    v = _nz(v)
    if v is None:
        return None
    try:
        return float(str(v).replace(",", "."))
    except Exception:
        return None

def adapt_german_invoice_output(d: Dict[str, Any]) -> Dict[str, Any]:
    """
    Erwartet von deinem Agenten (deutsch) etwa:
      {"Rechnungsnummer": "...", "Rechnungsdatum": "YYYY-MM-DD", "Gesamtbetrag": "1234.56" | 1234.56 | ""}
    und mappt auf unser internes Schema (englische Keys).
    """
    if not isinstance(d, dict):
        return {}
    return {
        "invoice_number": _nz(d.get("Rechnungsnummer")),
        "invoice_date": _nz(d.get("Rechnungsdatum")),
        "total_amount": _to_float(d.get("Gesamtbetrag")),
        # Nicht Teil deines Prompts → bleiben leer:
        "currency": None,
        "vendor_name": None,
    }

class GenericJSONAgent(BaseAgentClient):
    """
    Erwartet POST zum Endpoint und eine JSON- oder Multipart-Antwort mit:
    {
      "output": {...extrahiertes JSON...},
      "usage": {"input_tokens": int, "output_tokens": int}
    }
    Passe Payload/Keys an deine Plattform an.
    """

    async def extract(self, *, pdf_bytes: bytes, filename: str, prompt: str) -> AgentRunResult:
        t0 = time.perf_counter()
        headers = {"Authorization": f"Bearer {self.cfg.api_key}"}
        headers.update(self.cfg.headers)

        files = None
        data = None
        content = None

        if self.cfg.supports_pdf_upload:
            files = {"file": (filename, pdf_bytes, "application/pdf")}
            data = {
                "model": self.cfg.model,
                "prompt": prompt,
                "response_format": "json",
            }
            if self.cfg.send_json_schema:
                data["json_schema"] = json.dumps(JSON_SCHEMA)  # Schema als String
        else:
            b64 = base64.b64encode(pdf_bytes).decode("utf-8")
            data_url = f"data:application/pdf;base64,{b64}"
            payload = {
                "model": self.cfg.model,
                "prompt": prompt + "\nPDF_DATA_URL: " + data_url,
                "response_format": "json",
            }
            if self.cfg.send_json_schema:
                payload["json_schema"] = json.dumps(JSON_SCHEMA)  # Schema als String
            content = json.dumps(payload)
            headers.setdefault("Content-Type", "application/json")

        try:
            resp = await self.http.post(
                self.cfg.endpoint,
                headers=headers,
                params=self.cfg.query,
                data=data,
                files=files,
                content=content,
                timeout=self.cfg.timeout_s,
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            resp.raise_for_status()
            payload = resp.json()
            raw = payload.get("output") or payload  # viele Studios geben nur das Objekt zurück

            # deutsches JSON auf unser internes Schema mappen
            mapped = adapt_german_invoice_output(raw)

            usage = payload.get("usage", {})
            input_tokens = usage.get("input_tokens")
            output_tokens = usage.get("output_tokens")
            cost = self._estimate_cost(input_tokens, output_tokens)

            try:
                data_obj = ExtractedInvoice.model_validate(mapped)
                return AgentRunResult(
                    agent_name=self.cfg.name,
                    file_name=filename,
                    success=True,
                    latency_ms=latency_ms,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost_estimate=cost,
                    model=self.cfg.model,
                    data=data_obj,
                    raw_response=payload,
                )
            except Exception as ve:
                return AgentRunResult(
                    agent_name=self.cfg.name,
                    file_name=filename,
                    success=False,
                    error=f"Schema validation failed: {ve}",
                    latency_ms=latency_ms,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost_estimate=cost,
                    model=self.cfg.model,
                    raw_response=payload,
                )
        except httpx.HTTPError as e:
            return AgentRunResult(
                agent_name=self.cfg.name,
                file_name=filename,
                success=False,
                error=f"HTTP error: {e}",
                model=self.cfg.model,
            )
        except Exception as e:
            return AgentRunResult(
                agent_name=self.cfg.name,
                file_name=filename,
                success=False,
                error=f"Unexpected error: {e}",
                model=self.cfg.model,
            )

def pdf_to_image_data_urls(pdf_bytes: bytes, max_pages: int = 2, dpi: int = 144) -> list[str]:
    """
    Rendert die ersten max_pages des PDFs als PNG und liefert data:image/png;base64,... URLs.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    urls: list[str] = []
    try:
        for i, page in enumerate(doc):
            if i >= max_pages:
                break
            mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            b = pix.tobytes("png")
            urls.append("data:image/png;base64," + base64.b64encode(b).decode("utf-8"))
    finally:
        doc.close()
    return urls

def extract_json_from_response(response: dict) -> dict:
    try:
        message = response.get("choices", [{}])[0].get("message", {})
        content = message.get("content", "")
        
        # Try to extract JSON from the content
        try:
            # Look for JSON object in the text
            match = re.search(r'\{.*\}', content, re.DOTALL)
            if match:
                return json.loads(match.group(0))
        except:
            pass
            
        # If that fails, try parsing the whole content
        try:
            return json.loads(content)
        except:
            pass
            
        print(f"Could not extract JSON from response: {content[:200]}")
        return {}
        
    except Exception as e:
        print(f"Error extracting JSON: {e}")
        return {}

class SyntaxStudioAgent(BaseAgentClient):
    async def extract(self, *, pdf_bytes: bytes, filename: str, prompt: str) -> AgentRunResult:
        t0 = time.perf_counter()
        
        # Convert PDF once
        img_urls = pdf_to_image_data_urls(pdf_bytes, max_pages=2, dpi=144)
        print(f"Converted {len(img_urls)} pages to PNG")

        # Build request body
        body = {
            "model": self.cfg.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Du bist ein Assistent für die Extraktion von Rechnungsdaten. Antworte mit einem JSON-Objekt."
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Extrahiere folgende Daten aus der Rechnung und liefere sie als JSON:"
                                    "\n- Rechnungsnummer"
                                    "\n- Rechnungsdatum (YYYY-MM-DD)"
                                    "\n- Gesamtbetrag (als Zahl)"
                        }
                    ] + [
                        {
                            "type": "image_url",
                            "image_url": {"url": url}
                        } for url in img_urls
                    ]
                }
            ]
        }

        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.cfg.api_key
        }

        for attempt in range(3):
            try:
                print(f"Attempt {attempt + 1}/3:")
                print(f"Calling {self.cfg.endpoint}")
                
                resp = await self.http.post(
                    self.cfg.endpoint,
                    headers=headers,
                    json=body,
                    timeout=self.cfg.timeout_s
                )
                print(f"Response status: {resp.status_code}")
                
                if resp.status_code != 200:
                    print(f"Error response: {resp.text[:200]}")
                    if attempt < 2:
                        delay = 2 ** attempt
                        print(f"Retrying in {delay}s...")
                        await asyncio.sleep(delay)
                        continue
                    break
                
                resp.raise_for_status()
                payload = resp.json()
                print(f"Response payload: {json.dumps(payload, indent=2)[:200]}")

                # Extract JSON from response
                raw = extract_json_from_response(payload)
                mapped = adapt_german_invoice_output(raw)

                try:
                    data_obj = ExtractedInvoice.model_validate(mapped)
                    return AgentRunResult(
                        agent_name=self.cfg.name,
                        file_name=filename,
                        success=True,
                        latency_ms=int((time.perf_counter() - t0) * 1000),
                        input_tokens=payload.get("usage", {}).get("input_tokens"),
                        output_tokens=payload.get("usage", {}).get("output_tokens"),
                        cost_estimate=self._estimate_cost(
                            payload.get("usage", {}).get("input_tokens"),
                            payload.get("usage", {}).get("output_tokens")
                        ),
                        model=self.cfg.model,
                        data=data_obj,
                        raw_response=payload
                    )
                except Exception as ve:
                    print(f"Validation error: {ve}")
                    return AgentRunResult(
                        agent_name=self.cfg.name,
                        file_name=filename,
                        success=False,
                        error=f"Validation failed: {ve}",
                        model=self.cfg.model
                    )

            except Exception as e:
                print(f"Error on attempt {attempt + 1}: {e}")
                if attempt < 2:
                    delay = 2 ** attempt
                    print(f"Retrying in {delay}s...")
                    await asyncio.sleep(delay)
                    continue
                return AgentRunResult(
                    agent_name=self.cfg.name,
                    file_name=filename,
                    success=False,
                    error=str(e),
                    model=self.cfg.model
                )
