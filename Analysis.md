# Phân tích kết quả Benchmark Hệ thống Memory cho AI Agent

Dựa trên kết quả benchmark thu được, dưới đây là phân tích chi tiết về hiệu năng, chi phí và các đánh đổi (trade-offs) giữa hai hệ thống Baseline Agent và Advanced Agent.

---

## 1. So sánh chi tiết hiệu năng và recall

| Chỉ số | Baseline Agent (Short) | Advanced Agent (Short) | Baseline Agent (Stress) | Advanced Agent (Stress) |
| :--- | :---: | :---: | :---: | :---: |
| **Cross-session recall** | 0.0% | **82.1%** | 0.0% | **100.0%** |
| **Response quality** | 21.4% | **100.0%** | 33.3% | **100.0%** |
| **Prompt tokens processed** | 1,260 | 1,741 | 21,987 | **9,550** |
| **Compactions** | 0 | 0 | 0 | **4** |

---

## 2. Vì sao Advanced Agent có recall tốt hơn Baseline Agent?
- **Baseline Agent** chỉ có bộ nhớ trong cùng một thread hội thoại (short-term session memory). Khi hệ thống benchmark tạo ra các câu hỏi kiểm tra ở một thread hoàn toàn mới (cross-session), Baseline Agent không có bất kỳ thông tin lịch sử nào và nhận kết quả **0% recall**.
- **Advanced Agent** tích hợp lớp lưu trữ thông tin bền vững bằng file markdown `User.md`. Ngay khi người dùng cung cấp thông tin, các thông tin ổn định (tên, nơi ở, nghề nghiệp, style trả lời) được trích xuất và lưu vào đĩa. Khi chuyển sang thread mới, agent có thể đọc lại profile này để trả lời chính xác, giúp đạt **82.1% - 100% recall**.

---

## 3. Vì sao Advanced Agent tốn token hơn ở hội thoại ngắn?
- Trong **Standard Benchmark** (hội thoại ngắn, không vượt ngưỡng compact):
  - Baseline Agent tiêu thụ **1,260 prompt tokens**.
  - Advanced Agent tiêu thụ **1,741 prompt tokens** (tăng ~38%).
- **Nguyên nhân**: Ở mỗi lượt chat, Advanced Agent luôn phải load toàn bộ nội dung của file `User.md` và các cấu trúc dữ liệu quản lý memory vào prompt context. Ở các hội thoại ngắn, chi phí cố định (overhead) này làm tổng lượng token xử lý cao hơn so với việc chỉ lưu lịch sử hội thoại thô của Baseline Agent.

---

## 4. Vì sao Compact Memory giúp Advanced Agent tối ưu ở hội thoại dài?
- Trong **Long-Context Stress Benchmark** (hội thoại rất dài, nhiều turns):
  - Baseline Agent phải mang theo toàn bộ lịch sử thô qua mỗi lượt, khiến lượng prompt token xử lý tăng phi mã lên tới **21,987 tokens**.
  - Advanced Agent kích hoạt bộ nén **Compact Memory** (4 lần compaction). Nó giữ lại các tin nhắn mới nhất và nén lịch sử cũ thành các chủ đề ngắn gọn (chỉ chiếm ~20 tokens thay vì hàng ngàn tokens thô). Nhờ đó, tổng lượng prompt token xử lý chỉ còn **9,550 tokens** (tiết kiệm **hơn 56%** chi phí ngữ cảnh).

---

## 5. Rủi ro về sự tăng trưởng của file memory (Memory Growth)
- Qua các phiên làm việc, file `User.md` sẽ tăng trưởng về dung lượng (trong benchmark tăng khoảng **183 B - 224 B**).
- **Rủi ro đi kèm**:
  1. **Nhập nhằng thông tin cũ/mới (Conflict Handling)**: Nếu người dùng thay đổi thông tin nhiều lần (ví dụ: chuyển từ Huế sang Đà Nẵng, chuyển từ Backend sang MLOps), hệ thống cần phải ghi đè chính xác thông tin mới thay vì lưu trữ song song cả hai, tránh việc AI trả lời mâu thuẫn.
  2. **Trôi dạt chủ đề (Memory Drift & Decay)**: Các preference ngắn hạn hoặc thông tin không còn giá trị vẫn bị lưu trữ vĩnh viễn, làm phình prompt context một cách không cần thiết.
  3. **Lưu sai thông tin (False Positives)**: Khi người dùng chỉ đùa hoặc hỏi câu hỏi giả định ("Hay là mình chuyển sang làm product manager nhỉ?"), agent có thể trích xuất nhầm đó là nghề nghiệp thật nếu không có bộ lọc confidence threshold phù hợp.
