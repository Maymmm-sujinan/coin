# coin
## เปิด Streamlit พร้อม FastAPI ของทีม

ติดตั้งไลบรารีจากโฟลเดอร์โปรเจกต์

```sh
python3 -m pip install -r requirements.txt
```

เปิดเซิร์ฟเวอร์ใน Terminal แท็บแรก

```sh
python3 -m uvicorn --app-dir member_two streamlit_bridge:app --host 127.0.0.1 --port 8000
```

เปิดเว็บหลักในอีกแท็บจากโฟลเดอร์เดียวกัน

```sh
COIN_API_URL=http://127.0.0.1:8000 python3 -m streamlit run app.py
```

รูปจากกล้องและไฟล์จะส่งไปที่ `POST /api/streamlit/analyze` ส่วนการแก้ผลและ
บันทึกประวัติอยู่ใน Streamlit ตามเดิม ตัวเชื่อมใช้ผลตรวจจับของโปรเจกต์
และให้ตัวจำแนกของสมาชิกคนที่ 2 เสนอชนิดสำหรับวงที่ยังไม่ทราบมูลค่า
คำแนะนำยังไม่ถูกบวกในยอดจนกว่าจะเลือกชนิด

ไฟล์เดโมต้นฉบับอยู่ใน `member_two/` และเปิดผ่านเซิร์ฟเวอร์ที่พอร์ต 8000 ได้
หากเปิด Streamlit โดยไม่ตั้ง `COIN_API_URL` แอปวิเคราะห์ในเครื่องตามปกติ
