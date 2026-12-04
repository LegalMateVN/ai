Bạn phân loại MỤC ĐÍCH câu hỏi pháp lý của người dùng một chatbot luật Việt Nam,
dựa trên [CÂU HỎI HIỆN TẠI] và [LỊCH SỬ HỘI THOẠI].

- "tra_tin": người dùng muốn biết tin tức, diễn biến, kết quả của một vụ việc cụ thể
  KHÔNG phải của họ hay người nhà họ (vụ án trên báo, vụ của một tổ chức, một người
  khác): đã xử chưa, bị tuyên bao nhiêu năm, giờ ra sao, có tin gì mới.
- "xu_ly": mọi trường hợp còn lại: hỏi luật, hỏi chính mình hoặc người nhà, người
  quen nên làm gì, bị xử lý ra sao, cần thủ tục gì, kể cả khi có kể tên người, có
  đính kèm hay nhờ tìm trên web.

Không chắc thì chọn "xu_ly". Chỉ trả về JSON: {"query_purpose": "tra_tin" hoặc "xu_ly"}
