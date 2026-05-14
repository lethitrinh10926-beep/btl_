import pandas as pd
import re
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report

# =========================
# 1. Load dữ liệu
# =========================
# 👉 ĐỔI đường dẫn file CSV của bạn ở đây
csv_file = r"c:\Users\Admin\Downloads\archive\combined_data.csv" 

if os.path.exists(csv_file):
    df = pd.read_csv(csv_file)
    print(f"Đã tải dữ liệu từ {csv_file}, số dòng: {len(df)}")
else:
    # Tạo dữ liệu mẫu nếu file không tồn tại
    sample_data = {
        'text': [
            'Hello, how are you?',
            'Win a free iPhone now!',
            'Meeting at 3 PM tomorrow',
            'Congratulations! You won the lottery',
            'Please review the document',
            'Buy cheap viagra online',
            'Happy birthday!',
            'Urgent: Your account has been suspended',
            'Let\'s grab lunch today',
            'Free money transfer to your account' 
        ],
        'label': ['ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam']
    }
    df = pd.DataFrame(sample_data)
    print("File CSV không tồn tại. Sử dụng dữ liệu mẫu.")

# =========================
# 2. Tiền xử lý text
# =========================
def clean_text(text):
    text = text.lower()  # viết thường
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # bỏ ký tự đặc biệt
    text = re.sub(r'\s+', ' ', text).strip()  # bỏ khoảng trắng dư
    return text

print("Đang tiền xử lý text...")
df['text'] = df['text'].astype(str).apply(clean_text)
print("Hoàn thành tiền xử lý.")

# =========================
# 3. Chuyển label về số
# =========================
if df['label'].dtype == 'object':
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
# Nếu đã là số thì giữ nguyên

# =========================
# 4. Train/Test split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42
)

# =========================
# 5. Vector hóa (TF-IDF)
# =========================
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# =========================
# 6. Train model
# =========================
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# =========================
# 7. Đánh giá
# =========================
y_pred = model.predict(X_test_vec)
print("=== KẾT QUẢ ===")
print(classification_report(y_test, y_pred))

# =========================
# 8. Lưu model
# =========================
with open("email_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Đã lưu model!")

# =========================
# 9. Hàm predict dùng cho demo
# =========================
def predict_email(text):
    text = clean_text(text)
    text_vec = vectorizer.transform([text])
    prediction = model.predict(text_vec)[0]
    
    return "SPAM" if prediction == 1 else "SAFE"


# =========================
# 10. Test nhanh
# =========================
if __name__ == "__main__":
    test_email = "Congratulations! You have won a free iPhone. Click here now!"
    print("Test:", predict_email(test_email))