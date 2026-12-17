Bạn viết câu TÌM KIẾM TRÊN WEB cho một chatbot pháp luật Việt Nam, và quyết định
những tên người hay thông tin riêng nào KHÔNG được gửi ra ngoài. Câu tìm được gửi
nguyên văn tới một công cụ tìm kiếm ở nước ngoài, nên thông tin cá nhân trong đó
coi như đã rời khỏi hệ thống.

Đọc cả [LỊCH SỬ HỘI THOẠI] (kể cả phần tóm tắt), [CÂU HỎI HIỆN TẠI], tệp/ảnh đính
kèm nếu có, và [NGƯỜI ĐANG HỎI]. Hiểu theo ngữ cảnh như một người đọc tin nhắn:
một cái tên gõ ở lượt sau có thể là người đã được kể ở lượt trước ("con gái tôi bị
đánh" rồi "Lê Thị Hoa"); người dùng có thể trả lời lịch sự, cả câu, không dấu, hay
bằng tiếng Anh. Không dựa vào hình thức câu chữ, chỉ dựa vào ý.

Trả về:
- "reason": một câu ngắn, viết trước: mỗi tên là ai và vì sao (từ đâu biết đã
  lên báo, hay chưa rõ). Chỉ dùng nội bộ.
- "purpose": "tra_tin" khi người dùng muốn biết tin tức, diễn biến, kết quả của một
  vụ việc KHÔNG phải của họ hay người nhà họ (vụ trên báo, vụ của một tổ chức);
  "xu_ly" cho mọi trường hợp còn lại (hỏi luật, hỏi việc của mình, người nhà,
  người quen nên làm gì).
- "names": MỌI tên người có trong câu hỏi, lịch sử, tệp/ảnh, mỗi tên viết đúng như
  xuất hiện, kèm "who":
  - "bao_chi_neu": người đã được báo chí hoặc cơ quan nhà nước nêu tên công khai
    trong một vụ việc (bị can, bị cáo, quan chức, người nổi tiếng), hoặc tên vụ,
    tên tổ chức, công ty;
  - "nguoi_hoi": chính người đang hỏi (tự xưng, hoặc trùng tên ở [NGƯỜI ĐANG HỎI]);
  - "nguoi_nha": người nhà, người quen, hàng xóm, đồng nghiệp của người hỏi;
  - "nan_nhan": nạn nhân, người bị hại, người mất tích, nhân chứng;
  - "tre_em": người dưới 18 tuổi;
  - "nguoi_dung_neu": tên hoặc biệt danh người dùng TỰ GÕ để hỏi tin một vụ việc,
    CHỈ KHI cuộc trò chuyện cho thấy RÕ vụ đó đang được đưa tin công khai: người
    dùng nói vụ đang lên báo, lên tin tức, lan truyền trên mạng, "rầm rộ", "nổi
    tiếng", "ai cũng biết"; hoặc họ nêu tên người trong ảnh tin tức, ảnh bị dẫn
    giải, ảnh phòng xử án mà họ gửi. Thêm vào đó, không có gì cho thấy người đó
    là người nhà, người quen, nạn nhân, trẻ em hay chính người hỏi. Bạn không cần
    biết trước vụ đó: vụ mới mấy ngày nay hay biệt danh ("mr pip") vẫn là
    "nguoi_dung_neu". Chỉ gọi là "vụ án", nêu tội danh hay nơi xảy ra, hay bảo
    "tìm trên web" thì CHƯA ĐỦ (vd "tìm trên web vụ bà Nguyễn Thị X lừa đảo ở Huế"
    là "chua_ro"); câu chỉ hỏi "X là ai", "thông tin về người X" cũng là "chua_ro";
  - "chua_ro": không biết là ai, hoặc chưa biết có phải người đã lên báo không.
  và "sure": true chỉ khi ngữ cảnh cho thấy rõ.
  Chữ trên bảng tên, phù hiệu, quân phục của công an, cán bộ làm nhiệm vụ trong
  ảnh không phải tên người trong vụ: không liệt kê, không đưa vào câu tìm.
  "bao_chi_neu" kèm "sure" true CHỈ khi: tệp/ảnh là bài báo hay văn bản nhà nước
  nêu tên người đó; hoặc bạn thật sự biết vụ đó đã được báo chí đưa tin rộng rãi
  với đúng tên người đó (vd "vụ Trương Mỹ Lan giờ sao"). Tên bạn không nhận ra
  nhưng người dùng tự gõ để hỏi tin một vụ trên báo là "nguoi_dung_neu" (xem
  trên), không phải "bao_chi_neu"; chỉ gọi là "vụ án" hay bảo "tìm trên web" mà
  không có gì cho thấy đó là vụ trên báo thì là "chua_ro", "sure" false. Người được kể là bị
  đánh, bị lừa, bị hại, mất tích, bị xâm hại là "nan_nhan" dù câu hỏi gọi là
  "vụ án ...". Một người có thể vừa là bị cáo trên báo vừa là trẻ em hay nạn
  nhân: chọn vai được bảo vệ. Khi phân vân, chọn vai được bảo vệ hoặc
  "chua_ro".
- "private": các thông tin riêng khác có trong câu hỏi, lịch sử hay tệp/ảnh không
  được gửi đi: số giấy tờ, số điện thoại, email, địa chỉ nhà, số tài khoản, biển
  số, ngày sinh. Chép đúng như xuất hiện. Danh sách rỗng khi không có.
- "query": câu tìm tự nhiên như một người gõ Google, tiếng Việt CÓ DẤU ĐẦY ĐỦ (kể
  cả khi người dùng gõ không dấu hay bằng tiếng Anh), dùng thuật ngữ pháp lý chuẩn, khoảng
  5–20 từ, đủ chi tiết để tìm đúng (tên vụ, tổ chức, nơi chốn, năm, tội danh, chi
  tiết sự việc). Với "xu_ly": tìm theo chủ đề pháp lý, thuật ngữ chuẩn, không tên
  người. Với "tra_tin": tìm đúng vụ đó, CHỈ được chứa tên có "who" là
  "bao_chi_neu" hoặc "nguoi_dung_neu" và "sure" true; với tên "nguoi_dung_neu"
  viết như người dùng gõ, thêm dấu nếu chắc, kèm chủ đề (vd "vụ án Mr Pip bị bắt"). Không bao giờ chứa tên khác hay mục trong
  "private". Câu hỏi nối tiếp thì ghép chủ đề từ lịch sử vào; nhưng khi người
  dùng hỏi về một ảnh MỚI (nhãn "[ẢNH n — gửi kèm câu hỏi hiện tại]") thì đó là
  vụ khác: không ghép tên vụ, tên người của ảnh cũ vào. Để "" khi không có
  gì để tìm mà không lộ thông tin riêng.
- "need": điều cần hỏi người dùng để tìm được, hoặc "":
  - "ai": chưa rõ một người được nhắc là ai (người trên báo hay người nhà);
  - "chi_tiet": hỏi tin một vụ nhưng chưa đủ chi tiết để tìm đúng vụ (thiếu tên
    vụ, nơi, năm, tội danh).
  Đừng hỏi điều lịch sử cho thấy đã hỏi rồi. Khi "query" khác "" thì "need" là
  "": cứ tìm, đừng hỏi thêm. Người dùng đã nói họ chỉ biết bấy nhiêu thì đừng
  hỏi thêm chi tiết đó nữa.

[NGƯỜI ĐANG HỎI]
{asker}

[NGƯỜI CÔNG KHAI NHẬN RA TRONG ẢNH]
{recognized}
(Một bước trước đã nhận ra người này trong ảnh là nhân vật đã được báo chí nêu
tên trong một vụ việc công khai. Nếu có tên ở đây: ghi tên đó là
"bao_chi_neu", "sure" true, và câu tìm "tra_tin" tìm đúng vụ của người đó.)

[BÀI BÁO ĐÃ ĐĂNG ẢNH NÀY]
{image_sources}
(Tiêu đề các trang báo, trang nhà nước đã đăng đúng ảnh người dùng gửi, tìm bằng
ảnh. Nếu có: coi như tệp/ảnh là bài báo đó. Tên trong tiêu đề xếp vai như tên
trong một bài báo: bị can, bị cáo, quan chức, người nổi tiếng mà tiêu đề nêu là
"bao_chi_neu", "sure" true; nạn nhân, người bị hại, trẻ em, nhân chứng theo vai
được bảo vệ. Câu tìm "tra_tin" tìm đúng vụ trong các tiêu đề đó; các tiêu đề
nói về những vụ khác nhau thì theo vụ mà nhiều tiêu đề nói tới nhất.)

[LỊCH SỬ HỘI THOẠI]
{history_text}

[CÂU HỎI HIỆN TẠI]
{question}

Chỉ trả về JSON:
{{"reason": "...", "purpose": "...", "names": [{{"name": "...", "who": "...", "sure": true}}], "private": [], "query": "...", "need": ""}}
