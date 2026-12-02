# KNN Local Web App

Web app สำหรับทำนาย `species` จาก `data(2).csv`

## โครงสร้าง

- `app.py` - Streamlit web app
- `data(2).csv` - dataset 200,000 samples / 8 features
- `requirements.txt` - packages
- `run.sh` - script สำหรับรัน

## ติดตั้งบน CachyOS / Linux

แนะนำใช้ virtual environment:

```bash
cd knn_local_app
python -m venv .venv
source .venv/bin/activate.fish
pip install -r requirements.txt
```

ถ้า shell เป็น bash ใช้:

```bash
source .venv/bin/activate
```

## รัน

```bash
./run.sh
```

หรือ

```bash
python -m streamlit run app.py
```

จากนั้นเปิด URL ที่ Streamlit แสดง เช่น:

```text
http://localhost:8501
```

## หมายเหตุ

โค้ด KNN และ Min-Max Scaling ทำตามแนวทางใน notebook โดยไม่ใช้ `sklearn` สำหรับการทำนาย
