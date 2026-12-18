"""冥渊单人普通战斗：按当前受益人选遗物、按速度选召唤兽。"""
import re

from local_vision import color_fraction, dialogue_panel, scaled_roi, template_matches
from quiz_core import QuizError

TITLE = (308, 64, 226, 41)
RECIPIENT = (367, 424, 160, 42)
COLUMNS = (140, 335, 530)
BUTTONS = (142, 349, 532, 55)
DAMAGE = ('忽视抗仙法', '加强仙法', '强力克', '攻击', '破防程度')
PRIORITIES = {
    '虎头怪': ('速度', '强力克', '攻击', '破防程度'),
    '忘忧子': ('治疗', '治愈', '速度'),
    '玄剑娥': DAMAGE, '神天兵': DAMAGE, '玄天姬': DAMAGE,
}


def loot_progress(view):
    match = re.fullmatch(r'选择战利品\(([1-7])/([67])\)', view.text(TITLE))
    if match and int(match[1]) <= int(match[2]):
        return int(match[1]), int(match[2])
    return None


def page_number(view):
    progress = loot_progress(view)
    return progress[0] if progress else None


def relic(view, left):
    view.inside((left, 217, 154, 123))
    name = view.text((left, 217, 154, 22))
    quality = view.text((left, 239, 154, 24))
    if not name or quality not in ('把玩遗物', '无价遗物'):
        raise QuizError('未确认已校准的把玩或无价遗物，未选择。')
    stats = []
    for top in ((270, 289, 308) if quality == '无价遗物' else (270, 289)):
        stat = view.text((left, top, 84, 19))
        value = view.text((left + 84, top, 70, 19))
        if not stat or not value:
            raise QuizError('遗物属性行缺失，未选择。')
        if '负速' in stat or value.startswith(('-', '−')) or ('速度' in stat and not value.startswith('+')):
            return name, ()
        # Greyed attributes do not apply to this character.
        roi = scaled_roi((left + 5, top, 70, 19), view.width, view.height)
        if color_fraction(view.frame, roi, (0, 0, 115), (135, 135, 225)) > .025:
            stats.append(stat)
    return name, tuple(stats)


def pet(view, left):
    view.inside((left, 157, 154, 166))
    name = view.text((left + 41, 157, 91, 23))
    speed = view.text((left + 64, 253, 75, 22))
    if (not name or view.text((left + 25, 208, 39, 65)) != '气血攻击速度'
            or not re.fullmatch('0|[1-9][0-9]{1,3}', speed)):
        raise QuizError('召唤兽或速度无法确认，未选择。')
    return name, int(speed)


def choose(view, number):
    progress = loot_progress(view)
    if dialogue_panel(view.frame) or not progress or progress[0] != number:
        raise QuizError('冥渊战利品页码变化，未选择。')
    if progress == (1, 7):
        raise QuizError('首领魂器须按已确认的独立策略选择，不作为普通遗物。')
    if number == progress[1]:
        if '召唤兽可合成' not in view.text((276, 425, 292, 38)):
            raise QuizError('未确认召唤兽选择页。')
        cards = tuple(pet(view, left) for left in COLUMNS)
        best = max(range(len(cards)), key=lambda i: cards[i][1])
        return '召唤兽', cards, best
    role = re.fullmatch(r'为(.+?)选择古遗物定位:.+', view.text(RECIPIENT))
    if not role or role[1] not in PRIORITIES:
        raise QuizError('无法确认古遗物受益人，未选择。')
    cards = tuple(relic(view, left) for left in COLUMNS)
    order = PRIORITIES[role[1]]
    best = next((i for stat in order for i, (_, stats) in enumerate(cards) if stat in stats), None)
    if best is None:
        best = next((i for i, (_, stats) in enumerate(cards) if any(s.startswith('抗') for s in stats)), None)
    if best is None:
        best = next((i for i, (_, stats) in enumerate(cards) if stats), None)
    if best is None:
        raise QuizError(f'{role[1]}未确认有效且不减速的卡片，未刷新或选择。')
    return role[1], cards, best


def choice_button(view, index):
    # Duplicate pets show an 已有N只 badge to the right of the label.
    view.inside(BUTTONS)
    buttons = tuple(view.find('选择', (x + 36, 358, 72, 41)) for x in COLUMNS)
    left = COLUMNS[index] + 13
    x, y, w, h = buttons[index]
    region = scaled_roi((left + 4, 362, 118, 29), view.width, view.height)
    if (x < left or y < 359 or x+w > left+127 or y+h > 396
            or color_fraction(view.frame, region, (108, 130, 0), (230, 242, 135)) < .5):
        raise QuizError('战利品选择按钮未亮起或越界。')
    return x, y, w, h


def select_loot(runner, view, number):
    role, cards, index = choose(view, number)
    progress = loot_progress(view)
    regions = tuple(scaled_roi((x, 159, 154, 177), view.width, view.height) for x in COLUMNS)

    def locate(current):
        if current is not view:
            if loot_progress(current) != progress or choose(current, number) != (role, cards, index):
                raise QuizError('战利品或受益人已变化，未选择。')
            for x, y, w, h in regions:
                if not template_matches(current.frame, view.frame[y:y+h, x:x+w], (x, y, w, h)):
                    raise QuizError('战利品卡片画面已变化，未选择。')
        return choice_button(current, index)

    runner.emit(f'冥渊战利品 {number}/{progress[1]}：{role}，选择第 {index+1} 张 {cards[index]}。')
    runner.tap(view, locate(view), locate=locate)
