"""Hand-written questions told as stories, with the articles of Bộ luật Hình
sự that decide them — any one in the context is enough. Only the search is
checked (evals/run_retrieval_eval.py), not the answer. The corpus they need:
Bộ luật Hình sự 2015 (both files) and the laws of 2017 and 2025 amending it,
each uploaded as its own document and linked.
"""

LAW = "Bộ luật Hình sự"

RETRIEVAL_CASES: list[tuple[str, list[str]]] = [
    ("Năm 2024 vận chuyển 500g heroin, nay mới bị xét xử thì có bị tử hình không?", ["250"]),
    ("Tháng 5/2024 tôi bị bắt quả tang đang cất giữ 20 gam ma túy đá để dùng dần thì bị xử thế nào?", ["249"]),
    ("Bạn tôi bán 3 gam heroin cho hai người nghiện, vừa bị công an bắt, sẽ bị phạt tù bao nhiêu năm?", ["251"]),
    ("Anh tôi nấu ma túy đá tại nhà được 2 kg thì có bị tử hình không?", ["248"]),
    ("Em tôi giật gói ma túy của người khác để sử dụng thì phạm tội gì?", ["252"]),
    ("Công ty xả nước thải độc hại ra sông làm cá chết hàng loạt thì bị xử lý hình sự thế nào?", ["235"]),
    ("Nhà máy chôn lấp chất thải nguy hại trái phép thì bị phạt ra sao?", ["236"]),
    ("Công ty đưa tàu chở phế liệu độc hại từ nước ngoài vào cảng thì bị xử lý hình sự thế nào?", ["239"]),
    ("Vận chuyển lợn bệnh đi nơi khác làm lây dịch cho cả vùng thì có bị đi tù không?", ["241"]),
    ("Dùng kích điện đánh bắt cá trên sông nhiều lần thì có bị xử lý hình sự không?", ["242"]),
    ("Phá rừng trong khu bảo tồn thiên nhiên để làm khu nghỉ dưỡng thì bị xử thế nào?", ["245", "243"]),
    ("Hàng xóm nuôi và bán tôm hùm đất nhập lậu ra chợ thì phạm tội gì?", ["246"]),
    ("Người ta uống rượu say lái xe ô tô đâm chết người rồi bỏ chạy thì bị phạt tù bao nhiêu năm?", ["260"]),
    ("Kế toán công ty nhà nước lấy 2 tỷ đồng của công ty rồi trả lại gần hết thì có bị tử hình không?", ["353"]),
    ("Cán bộ xã nhận phong bì 50 triệu để cấp sổ đỏ thì bị xử lý thế nào?", ["354"]),
    ("Tháng 6/2020 dùng dao gây thương tích 15% cho người khác thì bị phạt tù bao nhiêu?", ["134"]),
    ("Quán ăn bán thức ăn ôi thiu làm 30 người ngộ độc phải nhập viện thì chủ quán bị xử lý hình sự thế nào?", ["317"]),
    ("Nhóm bạn rủ nhau đua xe máy trên quốc lộ gây tai nạn chết người thì bị xử thế nào?", ["265", "266"]),
    ("Tôi mượn xe máy của bạn rồi mang đi cầm đồ lấy tiền tiêu, không trả lại thì bị tội gì?", ["175"]),
    ("Làm giả bằng đại học để xin việc thì bị xử lý hình sự thế nào?", ["341"]),
    ("Nó lẻn vào nhà tôi lấy trộm chiếc xe máy 30 triệu thì bị phạt bao nhiêu năm tù?", ["173"]),
    ("Chủ lao động bắt trẻ em 13 tuổi làm việc nặng nhọc trong mỏ đá thì phạm tội gì?", ["296"]),
    ("Rửa tiền từ đánh bạc qua mua đất thì bị xử thế nào?", ["324"]),
    ("Chủ doanh nghiệp buôn bán thuốc chữa bệnh giả trị giá 200 triệu thì có bị tử hình không?", ["194"]),
]
