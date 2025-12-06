# Sử dụng image Python chính thức
FROM python:3.9-slim

# Đặt thư mục làm việc trong container
WORKDIR /app

# Sao chép requirements và file code chính vào container
COPY requirements.txt .
COPY doan.py .

# Cài đặt pip mới nhất và các thư viện phụ thuộc
RUN pip install --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# Tự động chạy file chính khi container được khởi động
CMD ["python", "doan.py"]
