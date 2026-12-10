# Những Lời Khuyên Về Kỹ Thuật Ngữ Cảnh

1. Bối cảnh có giới hạn cửa sổ.
2. Các điểm quan trọng được đặt ở đầu hoặc cuối do ảo giác, mất thường xảy ra ở giữa.
3. Prompt với hướng dẫn: cẩn thận, trích dẫn, bằng chứng, phản đối, mẫu và mục tiêu
   - Phản đối có thể dẫn đến tuân thủ quá mức
4. Điểm yếu:
   - Ảo giác kết quả của dự đoán token tiếp theo + kiến thức
   - Cắt khóa kiến thức + kiểm tra lý do: KHÔNG về mất bối cảnh trong cuộc trò chuyện dài; LÀ dữ liệu đào tạo có ngày kết thúc cố định. Nó không biết gì sau đó trừ khi nó được kết nối với một nguồn.
5. Khung 4D:
   - Phân Công: phân tách các vấn đề, quyết định AI hoạt động ở mỗi bước. Cung cấp AI định nghĩa hoàn thành => Đầu Ra:
       a) Tóm tắt vấn đề (giọng người dùng); b) Kế hoạch phân công; c) Bài kiểm tra chấp nhận
   - Mô Tả => nhu cầu của người dùng, viết yêu cầu, đặc tả, bài kiểm tra chấp nhận, prompt, xây dựng, demo
   - Phân Biệt: 5 cấp:
       a) Toàn vẹn chức năng: tạo đầu ra dựa trên đầu vào thực, không phải đầu vào bài kiểm tra
       b) Sẵn sàng sản xuất: tải thực, sẵn sàng cho tình trạng chạy, môi trường người dùng
       c) Khớp vấn đề: vấn đề của người dùng, không phải vấn đề của nhà phát triển
       d) Trải Nghiệm Người Dùng: người dùng có thể hoàn thành tác vụ mà không cần nhiều hướng dẫn. Các nguyên tắc UX: rõ ràng (thông tin hoàn toàn, không có tính mơ hồ); hệ thống phân cấp (điều quan trọng nhất đến trước); khả năng tiếp cận (điều chỉnh màu mù về màu sắc, v.v.); phản hồi (thông báo lỗi rõ ràng và hướng dẫn)
       e) Tác Động Trách Nhiệm: nội dung AI được trình bày như là AI.
   - Kiên Trì: AI không cảnh báo.
6. AI yếu nhất về sự đồng cảm, phán đoán và vận chuyển.

---

## Từ Khóa:

- Pre-training => đầu ra: trình hoàn thành tài liệu
- Dấu vân tay để lại bởi tinh chỉnh => tuân thủ quá mức: đồng ý quá sẵn sàng dưới sự phản đối
- Bộ nhớ làm việc: nó có một vách đá chứ không phải suy giảm dần. Những thứ hoạt động cho đến khi đột ngột không làm được
- Chữ trên tinh thần: chỉ khớp văn bản, không có ý nghĩa
- Niềm tin được hiệu chỉnh: xác định vị trí nhiệm vụ của bạn trên continuum của mỗi thuộc tính và điều chỉnh thói quen của bạn
- 4 thuộc tính so với khung 4D: 4D là những gì bạn làm, các thuộc tính là những gì bạn đang phản ứng lại khi bạn làm chúng.
- AI sinh thành là gì? Tạo nội dung chứ không phải phân tích dữ liệu hiện có.
