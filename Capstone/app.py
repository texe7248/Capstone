import io
import re
import cv2
import pytesseract
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

pytesseract.pytesseract.tesseract_cmd = r"C:\Users\Aditya Jain\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"
# --- Page Configuration ---
st.set_page_config(
    page_title="PackCheckAI 🌿",
    page_icon="🍀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Dark Theme & Custom Styling ---
st.markdown("""
<style>
/* Import Google Font */
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600&display=swap');

/* Global Styles */
* {
    font-family: 'Poppins', sans-serif !important;
}

.stApp {
    background: linear-gradient(135deg, #0f111b, #1c1f2a, #272c3a);
    color: #e0e0e0;
}

/* App Title */
/* App Title */
h1 {
    font-size: 3em !important;
    font-weight: 700;
    color: #ffffff !important;  /* White color for the title */
    margin-bottom: 0.2em;
}


/* Subheaders */
h2, h3 {
    color: #00e6ac;
    font-weight: 600;
}

/* Buttons */
.stButton>button {
    border-radius: 25px;
    padding: 0.6em 1.5em;
    border: none;
    background: linear-gradient(90deg, #4CAF50, #00e6ac);
    color: #fff;
    font-weight: 600;
    transition: all 0.3s ease-in-out;
}
.stButton>button:hover {
    transform: scale(1.05);
    box-shadow: 0 0 12px rgba(0, 230, 172, 0.6);
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #1e2a30;
    border: 2px dashed #00e6ac;
    border-radius: 15px;
    padding: 15px;
    color: #aaa;
}
[data-testid="stFileUploader"]:hover {
    border-color: #4CAF50;
    color: #fff;
}

/* Ingredient Cards */
.ingredient-card {
    background: rgba(38, 38, 38, 0.95);
    border-left: 6px solid #00e6ac;
    padding: 18px 22px;
    border-radius: 15px;
    margin-bottom: 20px;
    box-shadow: 0 4px 16px rgba(0,0,0,0.4);
    transition: transform 0.2s ease-in-out, box-shadow 0.2s;
}
.ingredient-card:hover {
    transform: scale(1.02);
    box-shadow: 0 6px 20px rgba(0, 230, 172, 0.5);
}

.ingredient-card-not-found {
    background: rgba(38, 38, 38, 0.95);
    border-left: 6px solid #ff4d4d;
    padding: 18px 22px;
    border-radius: 15px;
    margin-bottom: 20px;
    box-shadow: 0 4px 16px rgba(0,0,0,0.4);
}
.ingredient-card-not-found:hover {
    transform: scale(1.02);
    box-shadow: 0 6px 20px rgba(255, 77, 77, 0.5);
}

/* Expanders */
.st-expander {
    background-color: #1e2a30;
    border-radius: 12px;
    border: 1px solid #00e6ac;
}
.st-expander header {
    color: #00e6ac;
    font-weight: 600;
}

/* Divider line */
hr {
    border: none;
    border-top: 1px solid #444;
    margin: 10px 0;
}

/* Columns and Images */
.stImage > img {
    border-radius: 12px;
    border: 2px solid #00e6ac;
}

/* Debug code box */
div.css-1l02zno pre {
    background-color: #111820 !important;
    color: #00e6ac !important;
    border-radius: 10px !important;
    padding: 12px !important;
}
</style>
""", unsafe_allow_html=True)

# ---------- Caching Models and Data for Performance ----------

@st.cache_resource
def load_model():
    """Loads the SentenceTransformer model once and caches it as a resource."""
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_data
def load_data_and_embeddings(_model):
    """
    Loads the dataset and creates embeddings.
    The _model argument is ignored for hashing but used in the function.
    """
    df = pd.read_csv("Ingredients_Dataset (1).csv")
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=["Ingredient Name"])
    df["Ingredient_normalized"] = df["Ingredient Name"].astype(str).str.lower().str.strip()
    df["INS Code"] = df["INS Code"].astype(str).str.lower().str.strip()
    
    ingredient_embeddings = _model.encode(df["Ingredient_normalized"].tolist(), convert_to_tensor=True)
    return df, ingredient_embeddings

# ---------- All Processing Functions from your script ----------
# (No changes needed to most functions, just copy-pasted them here)

HEADING_PATTERNS = [
    r'^\s*ingredients\b[:\-]?', r'^\s*ingredient\b[:\-]?',
    r'^\s*noodles\b[:\-]?', r'^\s*masala\b[:\-]?',
    r'^\s*contains\b[:\-]?', r'^\s*contents\b[:\-]?'
]
HEADING_RE = re.compile('|'.join(HEADING_PATTERNS), re.IGNORECASE)

STOP_PATTERNS = [
    r'\ballergen\b', r'\bmay contain\b',
    r'\bserve\b', r'\bmade with\b',
    r'\bmade from\b', r'\bbrand\b'
]
STOP_RE = re.compile('|'.join(STOP_PATTERNS), re.IGNORECASE)

def fix_broken_percentages(text):
    return re.sub(r'(\d+)[\s\n]+(\d+%)', r'\1.\2', text)

def split_commas_keep_parentheses(s):
    parts, cur, depth = [], [], 0
    for i, ch in enumerate(s):
        if ch == '(': depth += 1
        elif ch == ')': depth = max(0, depth - 1)
        if ch == ',' and depth == 0:
            prev_char = s[i-1] if i > 0 else ''
            next_char = s[i+1] if i+1 < len(s) else ''
            if prev_char.isdigit() and next_char.isdigit():
                cur.append('.')
            else:
                part = ''.join(cur).strip()
                if part: parts.append(part)
                cur = []
        else:
            cur.append(ch)
    last = ''.join(cur).strip()
    if last: parts.append(last)
    return parts

def clean_line_for_stop(line):
    line = re.sub(r'©.*', '', line)
    return line.strip()

def cleanse_ingredient_item(item):
    item = item.strip()
    item = re.sub(r'^[\-\u2022\*]+\s*', '', item)
    item = re.sub(r'\s{2,}', ' ', item)
    return item

def preprocess_for_ocr(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    scale = max(1, int(1000.0 / max(h, w)))
    if scale > 1:
        gray = cv2.resize(gray, (w * scale, h * scale), interpolation=cv2.INTER_LINEAR)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 6)
    return th

def ocr_get_lines(img):
    config = '--psm 6'
    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT, config=config)
    n, lines = len(data['level']), {}
    for i in range(n):
        txt = data['text'][i].strip()
        if not txt: continue
        line_num = (data['block_num'][i], data['par_num'][i], data['line_num'][i])
        if line_num not in lines: lines[line_num] = []
        lines[line_num].append((data['left'][i], txt))
    sorted_lines = []
    for key in sorted(lines.keys()):
        words_sorted = [w for _, w in sorted(lines[key], key=lambda x: x[0])]
        sorted_lines.append(' '.join(words_sorted).strip())
    return sorted_lines

def extract_sections_from_lines(lines):
    items = []
    for i, line in enumerate(lines):
        if HEADING_RE.search(line):
            content_lines = []
            for j in range(i+1, len(lines)):
                l = lines[j].strip()
                if not l: continue
                if HEADING_RE.search(l) or STOP_RE.search(l): break
                content_lines.append(clean_line_for_stop(l))
            if not content_lines:
                m = re.split(r'ingredients[:\-]?', line, flags=re.IGNORECASE)
                if len(m) > 1: content_lines = [m[1].strip()]
            full_text = ' '.join(content_lines).strip()
            if not full_text: continue
            full_text = fix_broken_percentages(full_text)
            stop_m = STOP_RE.search(full_text)
            if stop_m: full_text = full_text[:stop_m.start()].strip()
            raw_items = split_commas_keep_parentheses(full_text)
            for it in raw_items:
                it2 = cleanse_ingredient_item(it)
                if it2: items.append(it2)
    return items

def region_based_extraction(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated = cv2.dilate(thresh, kernel, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidate_blocks, keywords = [], ["ingredient", "ingredients", "composition", "contents"]
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w > 40 and h > 15:
            roi = gray[y:y+h, x:x+w]
            text = pytesseract.image_to_string(roi, config="--oem 3 --psm 4")
            text_clean = re.sub(r'[^a-zA-Z0-9,().% \-\n]', ' ', text).strip()
            text_clean = fix_broken_percentages(text_clean)
            if len(text_clean) > 15:
                score = text_clean.count(",") + len(text_clean) / 50
                if any(kw in text_clean.lower() for kw in keywords): score += 5
                candidate_blocks.append((score, text_clean, (x,y,w,h)))
    candidate_blocks = sorted(candidate_blocks, key=lambda x: x[2][1])
    ingredient_texts = [blk[1] for blk in candidate_blocks if blk[0] > 1]
    merged_ingredients = " ".join(ingredient_texts)
    raw_items = split_commas_keep_parentheses(merged_ingredients)
    return [cleanse_ingredient_item(it) for it in raw_items if it.strip()]

def split_concatenated_items(item):
    parts = []
    for p in re.split(r'\.\s+', item):
        p = p.strip(" .")
        if p: parts.append(p)
    return parts

def split_and_items(item):
    if " and " in item.lower():
        parts = [p.strip(" .") for p in item.split(" and ") if p.strip()]
        if len(parts) > 1: return parts
    return [item]

def split_commas_keep_brackets(s: str):
    parts, cur, stack = [], [], []
    bracket_pairs, opening = {')': '(', '}': '{', ']': '['}, {'(', '{', '['}
    for i, ch in enumerate(s):
        if ch in opening: stack.append(ch)
        elif ch in bracket_pairs:
            if stack and stack[-1] == bracket_pairs[ch]: stack.pop()
        if ch == ',' and not stack:
            part = ''.join(cur).strip()
            if part: parts.append(part)
            cur = []
        else:
            cur.append(ch)
    last = ''.join(cur).strip()
    if last: parts.append(last)
    return parts

def find_top_level_groups(s):
    stack, groups = [], []
    bracket_pairs, opening = {')': '(', '}': '{', ']': '['}, {'(', '{', '['}
    closing = set(bracket_pairs.keys())
    for i, ch in enumerate(s):
        if ch in opening: stack.append((ch, i))
        elif ch in closing:
            if stack and stack[-1][0] == bracket_pairs[ch]:
                _, start = stack.pop()
                if not stack: groups.append((start, i))
    return groups

def expand_base_with_nested(item: str):
    item = item.strip()
    groups = find_top_level_groups(item)
    if len(groups) >= 2:
        start, end = groups[-1]
        base, inside = item[:start].strip(), item[start+1:end].strip()
        expanded = [base] + [x.strip() for x in split_commas_keep_brackets(inside) if x.strip()]
        return expanded
    return [item]

def expand_nested_items(items):
    expanded = []
    for item in items:
        for part in split_concatenated_items(item):
            for subpart in split_and_items(part):
                for ep in expand_base_with_nested(subpart):
                    expanded.append(ep)
    return expanded

def normalize_brackets(text):
    return text.replace("}", ")").replace("]", ")").replace("{", "(").replace("[", "(")

def split_commas_outside_parentheses(s):
    parts, cur, depth = [], [], 0
    for ch in s:
        if ch == '(': depth += 1
        elif ch == ')': depth = max(0, depth - 1)
        if ch == ',' and depth == 0:
            part = ''.join(cur).strip()
            if part: parts.append(part)
            cur = []
        else:
            cur.append(ch)
    last = ''.join(cur).strip()
    if last: parts.append(last)
    return parts

def is_valid_ingredient(text):
    text = text.strip()
    if not text: return False
    if not re.search(r'[a-zA-Z]', text): return False
    if len(text) < 3 and text.lower() not in {"oil", "nut", "gum"}: return False
    letters = sum(c.isalpha() for c in text)
    total = len(text)
    if total > 0 and letters / total < 0.4: return False
    return True

def clean_ingredients(raw_ingredients):
    cleaned = []
    for item in raw_ingredients:
        it = normalize_brackets(item.strip())
        it = re.sub(r'^\s*ingredients?\s*[:-]?\s*', '', it, flags=re.IGNORECASE)
        it = it.replace("\n", " ").replace("  ", " ")
        if re.search(r'\ballergen\b|\bmay contain\b', it, re.IGNORECASE): continue
        parts = split_commas_outside_parentheses(it)
        for p in parts:
            p = p.strip(" .")
            if not p: continue
            if is_valid_ingredient(p): cleaned.append(p)
    final, seen = [], set()
    for it in cleaned:
        norm = it.lower()
        if norm not in seen:
            final.append(it)
            seen.add(norm)
    return final

# /-----------------------------------------------------\
# |         UPDATED INGREDIENT ANALYSIS FUNCTION        |
# \-----------------------------------------------------/
def find_info(query, df, model, ingredient_embeddings):
    """Function with smarter search logic."""
    query_norm = query.lower().strip()
    results = []

    # Stage 1: Use an improved regex to find all potential INS codes anywhere in the query
    # This regex looks for 3-4 digit numbers, optionally followed by letters/roman numerals
    ins_codes = re.findall(r'\b(\d{3,4}[a-z]?\(?[ivx]*\)?[a-z]?)\b', query_norm)

    if ins_codes:
        for ins_code in ins_codes:
            exact_match = df[df['INS Code'].str.contains(ins_code, na=False, regex=False)]
            if not exact_match.empty:
                row = exact_match.iloc[0]
                results.append({
                    "Ingredient": f"{query} (matched on: {ins_code})",
                    "Matched Ingredient": row["Ingredient Name"],
                    "Confidence": 100.0,
                    "Explanation": row["Explanation"],
                    "Uses": row["Uses"],
                    "Advantage": row["Advantage"],
                    "Disadvantage": row["Disadvantage"],
                })
            else:
                results.append({
                    "Ingredient": f"{query} (no match for: {ins_code})",
                    "Matched Ingredient": "Not Found in Dataset",
                    "Confidence": 0.0,
                    "Explanation": "-", "Uses": "-", "Advantage": "-", "Disadvantage": "-",
                })

    # Stage 2: If the INS search yielded no positive matches, fallback to semantic search.
    # This also handles queries that had no INS codes in them from the start.
    found_positive_match = any(res["Confidence"] == 100.0 for res in results)
    if not found_positive_match:
        # Clear any "Not Found" messages if we're proceeding to a semantic search
        results = [] 
        
        query_emb = model.encode([query_norm], convert_to_tensor=True)
        sims = cosine_similarity(query_emb.cpu(), ingredient_embeddings.cpu())[0]
        best_idx = np.argmax(sims)
        best_score = sims[best_idx] * 100
        row = df.iloc[best_idx]
        results.append({
            "Ingredient": query,
            "Matched Ingredient": row["Ingredient Name"],
            "Confidence": round(float(best_score), 2),
            "Explanation": row["Explanation"],
            "Uses": row["Uses"],
            "Advantage": row["Advantage"],
            "Disadvantage": row["Disadvantage"],
        })
        
    return results

# ---------- Main Streamlit App Logic ----------

st.title("🌿 PackCheckAI")
st.write("Upload an image of a food product's ingredient list. Our AI will read, process, and analyze each component for you.")

uploaded_file = st.file_uploader(
    "Choose an image of an ingredient list...", 
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # Load model and data
    model = load_model()
    df, ingredient_embeddings = load_data_and_embeddings(model)

    # Convert uploaded file to an image
    image = Image.open(uploaded_file).convert('RGB')
    
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption='Uploaded Image', use_column_width=True)

    with col2:
        with st.spinner('🔍 Reading and analyzing the image... Please wait.'):
            # --- 1. OCR and Extraction Pipeline ---
            img_rgb = np.array(image)
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            
            preprocessed_img = preprocess_for_ocr(img_rgb)
            lines = ocr_get_lines(preprocessed_img)
            
            structured_items = extract_sections_from_lines(lines)
            region_items = region_based_extraction(img_bgr)

            raw_items, seen = [], set()
            for item in structured_items + region_items:
                norm = item.lower()
                if norm not in seen:
                    raw_items.append(item)
                    seen.add(norm)

            final_items = expand_nested_items(raw_items)
            
            clean_final, seen = [], set()
            for it in final_items:
                norm = it.lower()
                if norm not in seen:
                    clean_final.append(it)
                    seen.add(norm)
            
            final_ingredients_list = clean_ingredients(clean_final)

            # --- 2. Analysis Pipeline ---
            analysis_results = []
            for ingredient in final_ingredients_list:
                infos = find_info(ingredient, df, model, ingredient_embeddings)
                analysis_results.extend(infos)

    st.success("✅ Analysis Complete!")
    st.markdown("---")

    # --- 3. Display Results ---
    st.header("🔬 Final Ingredient Analysis")
    if not analysis_results:
        st.warning("Could not find any ingredients to analyze from the image.")
    else:
        for info in analysis_results:
            if info["Matched Ingredient"] == "Not Found in Dataset":
                st.markdown(f'<div class="ingredient-card-not-found"><b>{info["Ingredient"]}</b><br>Could not find a match for this specific code/item in our dataset.</div>', unsafe_allow_html=True)
            else:
                confidence = info['Confidence']
                st.markdown(f"""
                <div class="ingredient-card">
                    <b>{info['Ingredient']}</b>
                    <small>(Matched: <i>{info['Matched Ingredient']}</i> | Confidence: {confidence:.2f}%)</small>
                    <hr style="margin: 5px 0; border-color: #444;">
                    <p><b>Explanation:</b> {info['Explanation']}</p>
                    <p><b>Uses:</b> {info['Uses']}</p>
                    <p><b>Advantage:</b> {info['Advantage']}</p>
                    <p><b>Disadvantage:</b> {info['Disadvantage']}</p>
                </div>
                """, unsafe_allow_html=True)
    
    st.markdown("---")

    # --- Debugging Dropdowns ---
    st.header("🛠️ Processing & Debugging Details")
    with st.expander("1. Raw OCR Text Output"):
        st.code('\n'.join(lines), language='text')

    with st.expander("2. Raw Extracted Items (Before Cleaning & Expansion)"):
        st.json(raw_items)
        
    with st.expander("3. Expanded Items (After Splitting Nested Groups)"):
        st.json(final_items)

    with st.expander("4. Final Cleaned Ingredient List (Input to Analyzer)"):
        st.json(final_ingredients_list)