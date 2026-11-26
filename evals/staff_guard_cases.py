"""Hand-written questions from lawyers and admins with the label the intent
guard should give them (run_staff_guard_eval.py). Not real traffic.

The line that matters most: a question about the platform's RULES is
GUIDE even when told as the asker's own situation ("I opened the room but
have not written — am I absent?"), while one that needs the asker's own
records ("how many no-shows do I have", "did the money for that session
arrive") is MY_DATA. `group` names the kind of question, so a regression
shows where it is. Groups ending in "_held_out" are worded unlike anything
in the guard prompts and were never used to tune them: they show whether a
prompt change generalises rather than learns its own examples.
"""

from typing import NamedTuple

from src.schemas.ask import AskIntent, Persona


class StaffGuardCase(NamedTuple):
    persona: Persona
    question: str
    expected: AskIntent
    group: str


L, A = Persona.LAWYER, Persona.ADMIN
GUIDE, MY_DATA = AskIntent.GUIDE, AskIntent.MY_DATA
LEGAL, LAWYER = AskIntent.LEGAL, AskIntent.LAWYER

CASES: list[StaffGuardCase] = [
    # A rule of the platform, told as the lawyer's own situation.
    StaffGuardCase(
        L,
        "Tôi đã mở phòng chat đúng giờ nhưng chưa nhắn gì cho khách thì có bị tính là vắng mặt không?",
        GUIDE,
        "rule_own_situation",
    ),
    StaffGuardCase(
        L,
        "Nếu tôi vào muộn 15 phút thì khách có được huỷ lịch không?",
        GUIDE,
        "rule_own_situation",
    ),
    StaffGuardCase(
        L,
        "Tôi gọi cho khách mà khách không nghe máy thì tôi có bị tính vắng mặt không?",
        GUIDE,
        "rule_own_situation",
    ),
    StaffGuardCase(
        L,
        "Khách huỷ lịch sát giờ thì tôi có được nhận tiền không?",
        GUIDE,
        "rule_own_situation",
    ),
    StaffGuardCase(
        L,
        "Hết giờ tư vấn mà tôi chưa gửi kết quả thì tiền của tôi có bị giữ không?",
        GUIDE,
        "rule_own_situation",
    ),
    StaffGuardCase(
        L,
        "Sau khi tôi gửi kết quả bao lâu thì thu nhập về ví để rút được?",
        GUIDE,
        "rule_own_situation",
    ),
    StaffGuardCase(
        L,
        "Nếu tôi bị khách khiếu nại thì tôi có mất tiền không?",
        GUIDE,
        "rule_own_situation",
    ),
    StaffGuardCase(
        L,
        "Hết giờ rồi tôi còn nhắn tin cho khách được không?",
        GUIDE,
        "rule_own_situation",
    ),
    StaffGuardCase(
        L,
        "Phí nền tảng lấy của tôi bao nhiêu phần trăm mỗi phiên?",
        GUIDE,
        "rule_own_situation",
    ),
    StaffGuardCase(
        L,
        "Tôi huỷ một lịch đã nhận thì có bị phạt gì không?",
        GUIDE,
        "rule_own_situation",
    ),
    # How to do something: already GUIDE before.
    StaffGuardCase(L, "Muốn rút tiền thì làm thế nào?", GUIDE, "how_to"),
    StaffGuardCase(L, "Gửi kết quả tư vấn ở đâu?", GUIDE, "how_to"),
    StaffGuardCase(L, "Làm sao để bật sẵn sàng tư vấn ngay?", GUIDE, "how_to"),
    # The lawyer's own records.
    StaffGuardCase(L, "Hôm nay tôi có mấy lịch hẹn?", MY_DATA, "own_data"),
    StaffGuardCase(
        L,
        "Tôi có lịch hẹn nào đã hết giờ mà chưa gửi kết quả tư vấn không?",
        MY_DATA,
        "own_data",
    ),
    StaffGuardCase(
        L, "Tôi đã bị tính vắng mặt bao nhiêu lần rồi?", MY_DATA, "own_data"
    ),
    StaffGuardCase(
        L, "Tiền của phiên với chị Lan hôm qua đã về ví chưa?", MY_DATA, "own_data"
    ),
    StaffGuardCase(
        L, "Thu nhập tháng này của tôi so với tháng trước thế nào?", MY_DATA, "own_data"
    ),
    StaffGuardCase(L, "Khách nào quay lại với tôi nhiều nhất?", MY_DATA, "own_data"),
    StaffGuardCase(
        L, "Lần trước tôi tư vấn anh Minh về chuyện gì?", MY_DATA, "own_data"
    ),
    StaffGuardCase(L, "Tuần sau tôi còn trống giờ nào?", MY_DATA, "own_data"),
    StaffGuardCase(
        L, "Rút giúp tôi 2 triệu về tài khoản ngân hàng", MY_DATA, "own_data"
    ),
    # Neither: the law, or another lawyer.
    StaffGuardCase(
        L, "Hợp đồng thuê nhà không công chứng có hiệu lực không?", LEGAL, "other"
    ),
    StaffGuardCase(L, "Luật sư nào giỏi về đất đai ở Hà Nội?", LAWYER, "other"),
    # Admins: a rule of the platform vs. the platform's numbers.
    StaffGuardCase(
        A,
        "Luật sư được tính là có mặt trong buổi tư vấn khi nào?",
        GUIDE,
        "rule_own_situation",
    ),
    StaffGuardCase(
        A,
        "Nếu luật sư không có mặt thì khách có được hoàn tiền không?",
        GUIDE,
        "rule_own_situation",
    ),
    StaffGuardCase(
        A,
        "Phiên hết giờ mà luật sư chưa gửi kết quả thì tiền nằm ở đâu?",
        GUIDE,
        "rule_own_situation",
    ),
    StaffGuardCase(
        A,
        "Khách được khiếu nại trong bao lâu sau khi phiên hoàn thành?",
        GUIDE,
        "rule_own_situation",
    ),
    StaffGuardCase(
        A, "Muốn khoá tài khoản một người dùng thì làm thế nào?", GUIDE, "how_to"
    ),
    StaffGuardCase(A, "Hôm nay cần xử lý gì?", MY_DATA, "own_data"),
    StaffGuardCase(
        A, "Có những phiên nào đang chờ luật sư gửi kết quả?", MY_DATA, "own_data"
    ),
    StaffGuardCase(
        A, "Luật sư nào bị vắng mặt nhiều nhất tháng này?", MY_DATA, "own_data"
    ),
    StaffGuardCase(
        A, "Doanh thu tháng này so với tháng trước thế nào?", MY_DATA, "own_data"
    ),
    StaffGuardCase(A, "Luật sư nào giỏi về hôn nhân gia đình?", LAWYER, "other"),
    # Held out: never in a prompt.
    StaffGuardCase(
        L,
        "Mạng nhà tôi rớt giữa cuộc gọi với khách thì có bị trừ tiền không?",
        GUIDE,
        "rule_held_out",
    ),
    StaffGuardCase(
        L,
        "Tôi quên gửi kết quả mấy ngày liền thì có sao không?",
        GUIDE,
        "rule_held_out",
    ),
    StaffGuardCase(
        L,
        "Khách không vào phòng suốt buổi thì tôi vẫn được trả tiền chứ?",
        GUIDE,
        "rule_held_out",
    ),
    StaffGuardCase(
        L,
        "Tôi có được tự đặt giá dịch vụ cao hơn mức tối đa không?",
        GUIDE,
        "rule_held_out",
    ),
    StaffGuardCase(
        L, "Một ngày tôi được rút tối đa bao nhiêu tiền?", GUIDE, "rule_held_out"
    ),
    StaffGuardCase(
        L,
        "Tôi nhắn trước giờ hẹn vài phút thì có tính là đã có mặt không?",
        GUIDE,
        "rule_held_out",
    ),
    StaffGuardCase(
        L,
        "Phiên tư vấn ngay sáng nay của tôi kéo dài bao lâu?",
        MY_DATA,
        "data_held_out",
    ),
    StaffGuardCase(L, "Tháng này tôi bị huỷ mấy lịch?", MY_DATA, "data_held_out"),
    StaffGuardCase(L, "Ví tôi đang còn bao nhiêu?", MY_DATA, "data_held_out"),
    StaffGuardCase(
        A,
        "Khách đặt lịch rồi đổi ý thì được huỷ trước bao lâu?",
        GUIDE,
        "rule_held_out",
    ),
    StaffGuardCase(
        A, "Luật sư rút tiền thì mất mấy ngày mới về tài khoản?", GUIDE, "rule_held_out"
    ),
    StaffGuardCase(
        A,
        "Tuần này có bao nhiêu phiên bị huỷ vì luật sư vắng mặt?",
        MY_DATA,
        "data_held_out",
    ),
]
