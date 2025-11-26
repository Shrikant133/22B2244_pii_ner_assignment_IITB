import json
import argparse
import torch
import re
from transformers import AutoTokenizer, AutoModelForTokenClassification
from labels import ID2LABEL, label_is_pii
import os


def bio_to_spans(text, offsets, label_ids):
    """Convert BIO labels to entity spans with improved boundary handling."""
    spans = []
    current_label = None
    current_start = None
    current_end = None

    for (start, end), lid in zip(offsets, label_ids):
        # Skip special tokens
        if start == 0 and end == 0:
            if current_label is not None:
                spans.append((current_start, current_end, current_label))
                current_label = None
            continue
        
        label = ID2LABEL.get(int(lid), "O")
        
        if label == "O":
            if current_label is not None:
                spans.append((current_start, current_end, current_label))
                current_label = None
            continue

        prefix, ent_type = label.split("-", 1)
        
        if prefix == "B":
            # Save previous entity
            if current_label is not None:
                spans.append((current_start, current_end, current_label))
            # Start new entity
            current_label = ent_type
            current_start = start
            current_end = end
            
        elif prefix == "I":
            if current_label == ent_type:
                # Continue current entity (expand to include this token)
                current_end = end
            else:
                # Mismatched I- tag, treat as new entity
                if current_label is not None:
                    spans.append((current_start, current_end, current_label))
                current_label = ent_type
                current_start = start
                current_end = end

    # Don't forget the last entity
    if current_label is not None:
        spans.append((current_start, current_end, current_label))

    return spans


def validate_entity(text, start, end, label):
    """Validate entity based on type-specific rules for higher precision."""
    span_text = text[start:end].strip()
    
    if not span_text:
        return False
    
    # Email validation
    if label == "EMAIL":
        # Must contain @ or "at"
        if '@' not in span_text and 'at' not in span_text.lower():
            return False
        # Should have domain indicators
        if 'dot' not in span_text.lower() and '.' not in span_text:
            return False
    
    # Credit card validation
    elif label == "CREDIT_CARD":
        # Must have at least 4 digits
        digits = re.findall(r'\d', span_text)
        if len(digits) < 4:
            return False
        # Common false positives: single words without digits
        if span_text.isalpha():
            return False
    
    # Phone validation
    elif label == "PHONE":
        # Must have at least 3 digits
        digits = re.findall(r'\d', span_text)
        if len(digits) < 3:
            return False
        # Should have phone-related words or enough digits
        has_phone_words = any(w in span_text.lower() for w in ['phone', 'number', 'call'])
        if not has_phone_words and len(digits) < 7:
            return False
    
    # Person name validation
    elif label == "PERSON_NAME":
        # Filter out very short names (likely errors)
        if len(span_text) < 2:
            return False
        # Filter out all-digit names
        if span_text.replace(' ', '').isdigit():
            return False
    
    # Date validation
    elif label == "DATE":
        # Must have at least one digit or month name
        has_digit = any(c.isdigit() for c in span_text)
        months = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 
                  'jul', 'aug', 'sep', 'oct', 'nov', 'dec',
                  'january', 'february', 'march', 'april', 'june',
                  'july', 'august', 'september', 'october', 'november', 'december']
        has_month = any(month in span_text.lower() for month in months)
        
        if not (has_digit or has_month):
            return False
    
    return True


def post_process_spans(text, spans):
    """Post-process spans to improve precision."""
    filtered_spans = []
    
    for start, end, label in spans:
        # Basic validation
        if start >= end or start < 0 or end > len(text):
            continue
        
        # Type-specific validation
        if validate_entity(text, start, end, label):
            filtered_spans.append((start, end, label))
    
    # Remove duplicates and overlaps (keep longer spans)
    if not filtered_spans:
        return []
    
    # Sort by start position
    filtered_spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    
    # Remove overlapping spans (keep first/longer one)
    final_spans = []
    for span in filtered_spans:
        overlaps = False
        for existing in final_spans:
            # Check if spans overlap
            if not (span[1] <= existing[0] or span[0] >= existing[1]):
                overlaps = True
                break
        if not overlaps:
            final_spans.append(span)
    
    return final_spans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="out")
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--input", default="data/dev.jsonl")
    ap.add_argument("--output", default="out/dev_pred.json")
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir if args.model_name is None else args.model_name)
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
    model.to(args.device)
    model.eval()

    results = {}

    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            text = obj["text"]
            uid = obj["id"]

            enc = tokenizer(
                text,
                return_offsets_mapping=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            offsets = enc["offset_mapping"][0].tolist()
            input_ids = enc["input_ids"].to(args.device)
            attention_mask = enc["attention_mask"].to(args.device)

            with torch.no_grad():
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = out.logits[0]
                pred_ids = logits.argmax(dim=-1).cpu().tolist()

            # Decode to spans
            spans = bio_to_spans(text, offsets, pred_ids)
            
            # Post-process for better precision
            spans = post_process_spans(text, spans)
            
            # Convert to output format
            ents = []
            for s, e, lab in spans:
                ents.append(
                    {
                        "start": int(s),
                        "end": int(e),
                        "label": lab,
                        "pii": bool(label_is_pii(lab)),
                    }
                )
            results[uid] = ents

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Wrote predictions for {len(results)} utterances to {args.output}")


if __name__ == "__main__":
    main()