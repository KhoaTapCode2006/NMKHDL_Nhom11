# Nhập môn Khoa học Dữ liệu - Đồ án Nhóm 11

**Chủ đề:** Thu thập mã nguồn LaTeX từ arXiv, phân tích cú pháp phân cấp xuyên phiên bản và xây dựng hệ thống Học Máy đối khớp tài liệu tham khảo (*arXiv Citation Reference Matching*).

---

## Tổng quan dự án

Đồ án được xây dựng theo quy trình Khoa học Dữ liệu khép kín gồm **3 Milestone liên hoàn**:

| Milestone | Mục tiêu chính | Đầu ra dữ liệu (Parquet) |
| :--- | :--- | :--- |
| **Milestone 1 - Data Crawling** | Khám phá và thu thập toàn bộ các phiên bản (`v1..vN`) mã nguồn `.tex`/`.bib` từ `export.arxiv.org`, loại bỏ ảnh nhị phân, thu thập metadata & tài liệu tham khảo từ Semantic Scholar API. | `papers`, `references` |
| **Milestone 2 - Hierarchical Parsing & Standardization** | Tìm đường biên dịch chính (`\input`/`\include`), dựng cây phân cấp theo phiên bản, chuẩn hóa công thức toán & làm sạch LaTeX, chuyển `\bibitem` sang BibTeX và khử trùng lặp xuyên phiên bản. | `elements`, `hierarchy`, `bibtex` |
| **Milestone 3 - Reference Matching Pipeline** | Làm sạch dữ liệu, gán nhãn thủ công (20 bài / 881 mục BibTeX) và gán nhãn tự động độ chuẩn xác cao (`Precision = 99.77%`), trích xuất 24 đặc trưng thuộc 6 nhóm, huấn luyện mô hình xếp hạng và đánh giá bằng **MRR@5**. | `predictions` |

---

## Liên kết tài nguyên & Bộ dữ liệu Hugging Face

- **Mã nguồn dự án (GitHub Repository):** <https://github.com/KhoaTapCode2006/NMKHDL_Nhom11>

| Thành viên | Khoảng arXiv ID được giao (`members.json`) | Số lượng ID | Dataset Hugging Face |
| :--- | :--- | ---: | :--- |
| **Nguyễn Nhật Tân** | `2407.17839–2407.21794`, `2408.00001–2408.01044` | 5.000 | [NhatTan09/Nhom11-24120437-NguyenNhatTan](https://huggingface.co/datasets/NhatTan09/Nhom11-24120437-NguyenNhatTan) |
| **Nguyễn Minh Hoàng** | `2411.13799–2411.18798` | 5.000 | [NMHoang/Nhom11-24120314-NguyenMinhHoang](https://huggingface.co/datasets/NMHoang/Nhom11-24120314-NguyenMinhHoang) |
| **Lê Tuấn Kiệt** | `2505.20666–2505.24878`, `2506.00001–2506.00787` | 5.000 | [LeeKietBaka/Nhom11-24120080-LeTuanKiet](https://huggingface.co/datasets/LeeKietBaka/Nhom11-24120080-LeTuanKiet) |
| **Trần Nguyễn Anh Khoa** | `2506.10788–2506.15787` | 5.000 | [KhoaTapCode/Nhom11-24120075-TranNguyenAnhKhoa](https://huggingface.co/datasets/KhoaTapCode/Nhom11-24120075-TranNguyenAnhKhoa) |
| **Tổng cộng** | **4 phân đoạn arXiv** | **20.000** | **6 bảng Parquet sharded / thành viên** |

---

## Thống kê tổng hợp toàn nhóm (20.000 bài báo)

| Thành viên | `papers` | `references` | `elements` | `hierarchy` | `bibtex` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Nguyễn Nhật Tân** | 5.000 | 96.096 | 2.169.186 | 3.194.600 | 180.638 |
| **Nguyễn Minh Hoàng** | 5.000 | 91.050 | 2.236.454 | 3.337.950 | 188.891 |
| **Lê Tuấn Kiệt** | 5.000 | 112.603 | 2.336.977 | 3.445.293 | 196.516 |
| **Trần Nguyễn Anh Khoa** | 5.000 | 100.211 | 2.318.041 | 3.777.326 | 184.001 |
| **Tổng toàn nhóm** | **20.000** | **399.960** | **9.060.658** | **13.755.169** | **750.046** |

- **Kết quả Milestone 3 trên toàn corpus 20.000 bài:** `15.631` bài có BibTeX, gán nhãn `1.582` bài (`20` manual + `1.562` auto chia đều 395–396 bài/thành viên), `76.632` dòng dự đoán (`predictions`), `2.555.971` cặp ứng viên; mô hình tốt nhất `logreg_C1 + id_override+one_to_one` đạt **`valid[manual] MRR@5 (Matchable) = 0.9178`** (`valid[all] = 0.9552`) và **`test[manual] MRR@5 (Matchable) = 1.0000`**.

---

## Hiệu năng hệ thống đo thực tế (20.000 bài báo)

### 1. Tổng hợp hiệu năng theo từng Milestone

| Giai đoạn | Quy mô đo thực tế | Tổng thời gian | Tốc độ trung bình | Tài nguyên & Độ tin cậy |
| :--- | :--- | ---: | ---: | :--- |
| **M1 - Crawl** *(trước tối ưu)* | 1.297 bài / 2.098 versions | 4.02 giờ | `11.22 s/bài` | `4.22 s/version` (Semantic Scholar chặn luồng arXiv) |
| **M1 - Crawl** *(sau tối ưu Keep-Alive + tách S2)* | **3.636 bài / 6.012 versions** | **8.80 giờ** | **`8.72 s/bài`** *(~413 bài/giờ)* | Nhanh hơn **28.7%**, S2 đạt `99.88%`, tuân thủ nhịp ≥ 3.0s/request |
| **M1 - Benchmark Google Colab CPU-only** *(chuẩn testbed đề bài)* | **50 bài / 83 versions** | **79.9 phút** (`4.792.5s`) | **Median `19.37 s/bài`** *(mean `95.78s` do S2 HTTP 429 trên IP dùng chung)* | Peak RAM **`151.96 MB`** (Avg `147.64 MB`, overhead `+32.34 MB`), đĩa `57.1 MiB` (giảm **`75.93%`**) |
| **M2 - Parse & Dedup** *(gộp 4 thành viên)* | **20.000 bài / 33.074 versions** | **5.24 giờ** (`18.878.5s`) | **`0.944 s/bài`** (`0.571 s/version`) | Peak RAM **`770–935 MB`** (Avg `242.0 MB`), `parse_success = 99.94%`, Dedup giảm **`34.28%`** elements |
| **M3 - Matching** *(5k cá nhân)* | 3.842 bài có BibTeX / 634.965 cặp | **14.3 phút** (`860.7s`) | **`0.172 s/bài`** *(tính trên 5k bài)* | Xuất đủ 6 bảng Parquet sharded (`243 MB`) |
| **M3 - Matching** *(20k toàn nhóm)* | 15.631 bài có BibTeX / 2.555.971 cặp | **16.9 phút** (`1.011.8s`) | **`0.051 s/bài`** *(tính trên 20k bài)* | Sinh `76.632` dòng `predictions.parquet` |

### 2. Chi tiết hiệu năng Milestone 2 theo từng thành viên (`parser_benchmark_stats.json`)

| Thành viên | Số bài / Versions | Tổng thời gian | Tốc độ trung bình | Peak / Avg RAM | Parse Success | Dedup Elements |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Nguyễn Nhật Tân** | 5.000 / 8.210 | 80.1 phút (`4.806.5s`) | `0.961 s/bài` | `770.31 / 213.81 MB` | `99.92%` | `-32.26%` |
| **Nguyễn Minh Hoàng** | 5.000 / 8.461 | 84.9 phút (`5.095.9s`) | `1.019 s/bài` | `851.06 / 183.64 MB` | `99.95%` | `-33.16%` |
| **Lê Tuấn Kiệt** | 5.000 / 8.325 | 80.8 phút (`4.848.0s`) | `0.970 s/bài` | `915.75 / 320.29 MB` | `99.95%` | `-32.32%` |
| **Trần Nguyễn Anh Khoa** | 5.000 / 8.078 | 68.8 phút (`4.128.2s`) | `0.826 s/bài` | `934.87 / 250.16 MB` | `99.95%` | `-38.75%` |
| **Tổng / Trung bình** | **20.000 / 33.074** | **5.24 giờ (`18.878.5s`)** | **`0.944 s/bài`** | **Max `934.87 MB` / Avg `241.98 MB`** | **`99.94%`** | **`-34.28%`** |

---

## Mục lục báo cáo

1. **Milestone 1 - Data Crawling:** Quy trình thu thập dữ liệu, kiểm định và thống kê hiệu năng.
2. **Milestone 2 - Hierarchical Parsing & Standardization:** Tổng quan phân tích cú pháp, Multi-File Gathering, dựng cây phân cấp, chuẩn hóa, khử trùng lặp và benchmark hiệu năng.
3. **Milestone 3 - Reference Matching Pipeline:** Data Cleaning, Gán nhãn thủ công, Auto-Labeling & Feature Engineering (24 đặc trưng / 6 nhóm), và Modeling, Evaluation & Error Analysis.

