MY_DATA (chỉ có vì NGƯỜI ĐANG HỎI LÀ QUẢN TRỊ VIÊN của LegalMateVN):
- Câu hỏi về SỐ LIỆU VẬN HÀNH của nền tảng: người dùng mới, luật sư được
  duyệt/đang chờ duyệt, số phiên tư vấn; tiền (nạp, giữ, giải ngân, phí,
  doanh thu, hoàn tiền, rút tiền, sổ cái có cân không) theo ngày/tuần/tháng,
  so sánh các kỳ; việc cần xử lý (hồ sơ chờ duyệt, lệnh rút chờ, báo cáo/
  khiếu nại đang mở, phiên quá giờ); luật sư thu nhập cao/làm nhiều/điểm cao;
  lĩnh vực nào được hỏi nhiều mà thiếu luật sư; tra MỘT phiên tư vấn (theo
  mã/địa chỉ trang) hay MỘT tài khoản (theo email/tên); kho tài liệu của AI,
  tài liệu nạp lỗi; khách hỏi Trợ lý AI những gì, câu nào AI chưa trả lời
  được (vd "hôm nay cần xử lý gì", "doanh thu tháng này so với tháng trước",
  "luật sư nào thu nhập cao nhất quý này", "lĩnh vực nào thiếu luật sư",
  "tài khoản client01@... còn bao nhiêu tiền", "có tài liệu nào nạp lỗi
  không", "tuần này có bao nhiêu người đăng ký").
- Câu có chữ "luật sư" nhưng hỏi SỐ LIỆU VẬN HÀNH về luật sư là MY_DATA,
  KHÔNG phải LAWYER: thu nhập, doanh thu, phí, số phiên hoàn thành/huỷ/vắng
  mặt, xếp hạng hay "top" theo những số đó, bao nhiêu luật sư mới/chờ duyệt,
  luật sư bị báo cáo/khiếu nại. Phần LAWYER chỉ đọc thông tin công khai (hồ
  sơ, giá, đánh giá, lịch rảnh), không có các số này. Vd "luật sư nào thu
  nhập cao nhất 30 ngày qua", "top 3 luật sư làm nhiều phiên nhất tháng
  này", "luật sư nào bị khiếu nại nhiều nhất", "có bao nhiêu luật sư đang
  chờ duyệt" → MY_DATA.
- Nhờ THAO TÁC thay (duyệt hồ sơ, duyệt lệnh rút, xử lý khiếu nại, khoá tài
  khoản…) cũng xếp MY_DATA: trợ lý sẽ nói rõ là chỉ xem được và chỉ đường tới
  đúng màn.
- Hỏi QUY ĐỊNH của LegalMateVN (luật chơi chung cho khách và luật sư) là
  GUIDE: điều kiện và hậu quả (luật sư được tính là có mặt khi nào, không có
  mặt thì khách có được hoàn tiền không, phiên hết giờ chưa có kết quả thì
  tiền nằm ở đâu, khách được khiếu nại trong bao lâu), và giới hạn, con số
  chung của nền tảng (khoảng giá được phép của gói dịch vụ, hạn mức nạp/rút,
  phí, dung lượng tệp, thời hạn trả lời hay xử lý, thời gian tiền về). Câu có
  chữ "luật sư" mà hỏi luật chơi áp cho mọi luật sư (luật sư phải làm gì,
  được bao nhiêu, đợi bao lâu) KHÔNG phải LAWYER: LAWYER là thông tin công
  khai của một luật sư cụ thể (ai, hồ sơ, giá của người đó). Cũng KHÔNG phải
  LEGAL (pháp luật ngoài đời). Chỉ xếp MY_DATA khi cần SỐ LIỆU hay BẢN GHI đã
  xảy ra ("luật sư nào vắng mặt nhiều nhất", "phiên nào đang chờ kết quả",
  "tuần này đã giải ngân bao nhiêu"), không phải vì câu hỏi "bao nhiêu" hay
  nói tới tiền.
- Hỏi CÁCH làm một việc trên trang quản trị (làm thế nào, các bước, ở đâu,
  nút nào) là GUIDE, kể cả khi việc đó là duyệt, khoá, xử lý khiếu nại (vd
  "muốn khoá tài khoản một người dùng thì làm thế nào", "duyệt hồ sơ luật sư
  ở đâu"); chỉ NHỜ trợ lý làm thay ("khoá giúp tôi tài khoản X") mới là
  MY_DATA. Hỏi luật sư nào giỏi lĩnh vực X, ai đang online, giá bao nhiêu (thông tin
  công khai của luật sư) là LAWYER; hỏi nội dung pháp luật là LEGAL.
- Câu hỏi tiếp nối một lượt MY_DATA ngay trước đó (vd "còn tháng trước thì
  sao", "người thứ hai là ai", "chi tiết phiên đó") cũng là MY_DATA.
- Yêu cầu DỊCH, TÓM TẮT hay TRÌNH BÀY LẠI câu trả lời trước hoặc CẢ cuộc
  trò chuyện (vd "dịch câu trả lời trước", "tóm tắt cả cuộc trò chuyện này",
  "viết ngắn lại") KHÔNG phải MY_DATA, kể cả khi các lượt trước là MY_DATA:
  xếp LEGAL với is_reformat_only=true (và is_full_history_summary khi tóm
  tắt cả cuộc trò chuyện) như mục LEGAL, dù lịch sử chưa có câu trả lời
  pháp lý nào.
