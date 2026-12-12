import os
import json
import shutil
import uuid
import re
import fitz

base_dir = "/Users/raghavsanadhya/Desktop/programming/alltius_stuff/data/company_dataset_copy"
zalora_dir = os.path.join(base_dir, "ZALORA Invoices")
pdf_src_dir = os.path.join(zalora_dir, "invoices")
gt_src_dir = os.path.join(zalora_dir, "GT")

usable_dir = os.path.join(base_dir, "zalora_usable")
pdf_dst_dir = os.path.join(usable_dir, "PDF")
gt_dst_dir = os.path.join(usable_dir, "GT")

os.makedirs(pdf_dst_dir, exist_ok=True)
os.makedirs(gt_dst_dir, exist_ok=True)

TARGET_FIELDS = [
    'invoice_number',
    'invoice_date',
    'vendor_name',
    'customer_name',
    'amount_before_vat',
    'vat_or_gst_amount',
    'amount_after_vat',
    'wht',
    'currency'
]

RENAME_MAP = {
    'customer_legal_entity': 'customer_name',
    'total_amount_before_vat': 'amount_before_vat',
    'vat_gst': 'vat_or_gst_amount',
    'total_amount': 'amount_after_vat',
    'po_number': 'work_order',
    'vendor_bank_account_number': 'iban',
    'vendor_bank_swift': 'swift_code',
    'vendor_bank_name': 'bank_name'
}

def clean_amount(val):
    if val is None:
        return ""
    if isinstance(val, (int, float)):
        return val
    s = str(val).strip()
    if s == "" or s.lower() in ["none", "null", "nan", "N/A", "n/a", "N.A."]:
        return ""
    s_cleaned = re.sub(r'[^\d\.\-]', '', s)
    if not s_cleaned:
        return s
    try:
        if '.' in s_cleaned:
            return float(s_cleaned)
        else:
            return int(s_cleaned)
    except ValueError:
        return s

def normalize_metadata(metadata_list):
    # Dynamic check for customer_name variations
    for item in metadata_list:
        field = item.get('field', '')
        # If field starts with customer or contains legal_entity
        if field in RENAME_MAP:
            item['field'] = RENAME_MAP[field]
        elif 'customer' in field.lower() or 'legal_entity' in field.lower():
            if field != 'customer_address' and field != 'customer_vat_id':
                item['field'] = 'customer_name'

    # Flatten amount_info if it exists
    amount_info_item = None
    for item in metadata_list:
        if item.get('field') == 'amount_info':
            amount_info_item = item
            break
            
    fields_map = {item.get('field'): item for item in metadata_list if item.get('field') is not None}
    
    if amount_info_item and isinstance(amount_info_item.get('value'), list) and len(amount_info_item['value']) > 0:
        info = amount_info_item['value'][0]
        if isinstance(info, dict):
            mappings = {
                'amount_before_vat': 'amount_before_vat',
                'amount_after_vat': 'amount_after_vat',
                'vat_or_gst_amount': 'vat_or_gst_amount',
                'currency': 'currency'
            }
            for info_key, target_field in mappings.items():
                if info_key in info and target_field not in fields_map:
                    val = info[info_key]
                    val_score = "correct"
                    if isinstance(amount_info_item.get('value_score'), dict):
                        val_score = amount_info_item['value_score'].get(info_key, "correct")
                    new_item = {
                        "row_id": uuid.uuid4().hex[:8],
                        "field": target_field,
                        "value": val,
                        "value_score": val_score
                    }
                    metadata_list.append(new_item)
                    fields_map[target_field] = new_item

    # Normalize target fields
    for field in TARGET_FIELDS:
        if field in fields_map:
            item = fields_map[field]
            if field in ['amount_before_vat', 'vat_or_gst_amount', 'amount_after_vat', 'wht']:
                item['value'] = clean_amount(item.get('value'))
            else:
                if item.get('value') is not None:
                    item['value'] = str(item['value']).strip()
                else:
                    item['value'] = ""
            if 'value_score' not in item:
                item['value_score'] = "correct" if item['value'] != "" else "unknown"
        else:
            new_item = {
                "row_id": uuid.uuid4().hex[:8],
                "field": field,
                "value": "",
                "value_score": "unknown"
            }
            metadata_list.append(new_item)
            fields_map[field] = new_item
            
    return metadata_list

# Locate matched files
pdf_files = []
for root, dirs, files in os.walk(pdf_src_dir):
    for f in files:
        if f.lower().endswith('.pdf'):
            pdf_files.append(os.path.join(root, f))

moved_count = 0
naming_map = []

print(f"Scanning {len(pdf_files)} ZALORA PDFs...")

for p_path in pdf_files:
    # Get relative path from pdf_src_dir
    rel_path = os.path.relpath(p_path, pdf_src_dir)
    rel_dir = os.path.dirname(rel_path)
    base_name = os.path.basename(rel_path)
    json_name = os.path.splitext(base_name)[0] + ".json"
    g_path = os.path.join(gt_src_dir, rel_dir, json_name)
    
    if os.path.exists(g_path):
        # Open PDF to check page count
        try:
            doc = fitz.open(p_path)
            page_count = len(doc)
            doc.close()
            
            if page_count in [1, 2, 3]:
                # Unique filename prefix based on parent directory (vendor folder)
                clean_vendor_prefix = rel_dir.replace("/", "_").replace("\\", "_")
                new_pdf_name = f"{clean_vendor_prefix}_{base_name}"
                new_json_name = f"{clean_vendor_prefix}_{json_name}"
                
                pdf_dst = os.path.join(pdf_dst_dir, new_pdf_name)
                json_dst = os.path.join(gt_dst_dir, new_json_name)
                
                # Load and normalize GT JSON
                with open(g_path) as f:
                    data = json.load(f)
                if 'metadata' in data:
                    data['metadata'] = normalize_metadata(data['metadata'])
                else:
                    print(f"Warning: {json_name} missing metadata key")
                    
                # Write to destination
                with open(json_dst, 'w') as f:
                    json.dump(data, f, indent=2)
                    
                # Move PDF and remove source JSON
                shutil.move(p_path, pdf_dst)
                if os.path.exists(g_path):
                    os.remove(g_path)
                    
                moved_count += 1
                naming_map.append(f"ZALORA Invoices/invoices/{rel_path} -> zalora_usable/PDF/{new_pdf_name}")
                naming_map.append(f"ZALORA Invoices/GT/{rel_dir}/{json_name} -> zalora_usable/GT/{new_json_name}")
        except Exception as e:
            print(f"Error processing {rel_path}: {e}")

# Save naming map in zalora_usable
with open(os.path.join(usable_dir, "naming_map.txt"), "w") as f:
    f.write("\n".join(naming_map) + "\n")

print(f"Successfully processed and moved {moved_count} matched invoices to zalora_usable.")
