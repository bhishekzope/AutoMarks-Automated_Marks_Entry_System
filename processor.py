import cv2
import numpy as np
import easyocr
import pandas as pd
import os
import torch
from torchvision import transforms
from PIL import Image
from train import MnistCNN

print("Initializing EasyOCR...")
reader = easyocr.Reader(['en'], gpu=False)

print("Initializing MNIST Model...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
mnist_model = MnistCNN().to(device)

if os.path.exists('mnist_model.pth'):
    mnist_model.load_state_dict(torch.load('mnist_model.pth', map_location=device))
mnist_model.eval()

def preprocess_for_mnist(crop_img):
    gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    coords = cv2.findNonZero(thresh)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        thresh = thresh[y:y+h, x:x+w]
        
    height, width = thresh.shape
    max_dim = max(height, width)
    
    if max_dim == 0:
        return np.zeros((28, 28), dtype=np.uint8)
        
    canvas = np.zeros((max_dim + 10, max_dim + 10), dtype=np.uint8)
    y_off = (canvas.shape[0] - height) // 2
    x_off = (canvas.shape[1] - width) // 2
    canvas[y_off:y_off+height, x_off:x_off+width] = thresh
    
    canvas = cv2.resize(canvas, (28, 28), interpolation=cv2.INTER_AREA)
    return canvas

def predict_mark(crop_img):
    img_processed = preprocess_for_mnist(crop_img)
    if np.sum(img_processed) == 0:
        return '-'
        
    img_pil = Image.fromarray(img_processed)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    tensor = transform(img_pil).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = mnist_model(tensor)
        _, predicted = torch.max(outputs.data, 1)
        
    return str(predicted.item())

def process_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise Exception("Failed to load image")
        
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    
    hor_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    ver_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    
    hor_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, hor_kernel, iterations=2)
    ver_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, ver_kernel, iterations=2)
    
    table_mask = cv2.add(hor_lines, ver_lines)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    table_mask = cv2.dilate(table_mask, kernel, iterations=1)
    
    contours, hierarchy = cv2.findContours(table_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    cells = []
    img_debug = img.copy()
    if hierarchy is not None:
        for i, c in enumerate(contours):
            if hierarchy[0][i][2] == -1: # Innermost contours only
                x, y, w, h = cv2.boundingRect(c)
                if 500 < w*h < (img.shape[0]*img.shape[1]*0.2):
                    cells.append({'x': x, 'y': y, 'w': w, 'h': h, 'cx': x + w/2, 'cy': y + h/2})
                    cv2.rectangle(img_debug, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    
    cells.sort(key=lambda c: c['cy'])
    rows = []
    for c in cells:
        placed = False
        for r in rows:
            if abs(c['cy'] - r['avg_y']) < (c['h'] * 0.5):
                r['cells'].append(c)
                r['avg_y'] = sum(cell['cy'] for cell in r['cells']) / len(r['cells'])
                placed = True
                break
        if not placed:
            rows.append({'avg_y': c['cy'], 'cells': [c]})
            
    rows.sort(key=lambda r: r['avg_y'])
    for r in rows:
        r['cells'].sort(key=lambda c: c['cx'])
        
    results = reader.readtext(img_path)
    ocr_elements = []
    for (bbox, text, prob) in results:
        y_center = sum([p[1] for p in bbox]) / 4
        x_center = sum([p[0] for p in bbox]) / 4
        ocr_elements.append({'text': text.strip(), 'x': x_center, 'y': y_center, 'bbox': bbox})

    max_x = None
    obt_x = None
    for e in ocr_elements:
        t = e['text'].lower().replace('.', '').strip()
        if 'max' in t:
            max_x = e['x']
        if 'obt' in t or '0bt' in t:
            obt_x = e['x']
            
    if obt_x is None:
        obt_x = img.shape[1] * 0.75

    expected_q = [
        ('Q1.a', 2), ('Q1.b', 2), ('Q1.c', 2), ('Q1.d', 2), ('Q1.e', 2), ('Q1.f', 2),
        ('Q2.a', 5), ('Q2.b', 5),
        ('Q3.a', 5), ('Q3.b', 5)
    ]
    extracted_data = []
    q_index = 0
    
    for r in rows:
        if q_index >= len(expected_q):
            break
            
        row_texts = []
        for c in r['cells']:
            inside_elems = []
            for e in ocr_elements:
                if c['x'] < e['x'] < c['x'] + c['w'] and c['y'] < e['y'] < c['y'] + c['h']:
                    inside_elems.append(e)
            
            if not inside_elems:
                pad = 10
                for e in ocr_elements:
                    if c['x']-pad < e['x'] < c['x'] + c['w']+pad and c['y']-pad < e['y'] < c['y'] + c['h']+pad:
                        inside_elems.append(e)
                        
            inside_elems.sort(key=lambda x: x['x'])
            txt = " ".join([e['text'] for e in inside_elems]).lower()
            row_texts.append(txt)
            
        full_text = " ".join(row_texts)
        if 'max' in full_text or 'obt' in full_text or 'total' in full_text or 'sign' in full_text or 'eval' in full_text:
            continue
            
        has_subpart = any((t.replace('.', '').strip() in ['a', 'b', 'c', 'd', 'e', 'f']) for t in row_texts)
        if has_subpart or len(r['cells']) >= 3:
            q_name, q_max = expected_q[q_index]
            
            obt_cell = None
            for c in r['cells']:
                if abs(c['cx'] - obt_x) < img.shape[1] * 0.2:
                    if max_x and abs(c['cx'] - max_x) < abs(c['cx'] - obt_x):
                        continue
                    if obt_cell is None or abs(c['cx'] - obt_x) < abs(obt_cell['cx'] - obt_x):
                        obt_cell = c
            
            mark = '-'
            if obt_cell is not None:
                x, y, w, h = obt_cell['x'], obt_cell['y'], obt_cell['w'], obt_cell['h']
                
                # Map validation directly onto image for visual inspection
                cv2.rectangle(img_debug, (x, y), (x+w, y+h), (0, 0, 255), 3) 
                cv2.putText(img_debug, q_name, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                pad_x = int(w * 0.15)
                pad_y = int(h * 0.15)
                if h - 2*pad_y > 0 and w - 2*pad_x > 0:
                    crop_img = img[y+pad_y:y+h-pad_y, x+pad_x:x+w-pad_x]
                    
                    if crop_img.size > 0:
                        gray_crop = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
                        _, thresh_crop = cv2.threshold(gray_crop, 128, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
                        coords = cv2.findNonZero(thresh_crop)
                        
                        if coords is not None:
                            cx, cy, cw, ch = cv2.boundingRect(coords)
                            aspect_ratio = float(cw) / float(ch) if ch != 0 else 1.0
                            if aspect_ratio >= 1.25:
                                mark = '-'
                            else:
                                mark_pred = predict_mark(crop_img)
                                if mark_pred.isdigit():
                                    val = int(mark_pred)
                                    if val > q_max:
                                        if val == 7: mark = '1'
                                        else: mark = '-' # Nullify mark if constraint fails
                                    else:
                                        mark = mark_pred
            
            extracted_data.append({
                "question": q_name,
                "mark": mark
            })
            q_index += 1

    while len(extracted_data) < len(expected_q):
        extracted_data.append({
            "question": expected_q[len(extracted_data)][0],
            "mark": "-"
        })

    total = sum([int(m['mark']) for m in extracted_data if str(m['mark']).isdigit()])
    
    debug_filename = "debug_" + os.path.basename(img_path)
    debug_path = os.path.join(os.path.dirname(img_path), debug_filename)
    cv2.imwrite(debug_path, img_debug)
    
    return extracted_data, total, debug_filename

def export_to_excel(roll_number, extracted_data, total, output_path):
    row_data = {"Roll Number": roll_number}
    for item in extracted_data:
        row_data[item['question']] = item['mark']
    row_data["Total"] = total
    
    df_new = pd.DataFrame([row_data])
    
    if os.path.exists(output_path):
        df_existing = pd.read_excel(output_path)
        df_combined = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_combined = df_new
        
    cols = ["Roll Number"] + [m['question'] for m in extracted_data] + ["Total"]
    for col in cols:
        if col not in df_combined:
            df_combined[col] = "-"
            
    df_combined = df_combined[cols]
    df_combined.to_excel(output_path, index=False)
    return output_path
