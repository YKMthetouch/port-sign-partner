"""Strict, transport-free language parsing for explicitly addressed robot motion.

None means the caller may use its existing crane-command route. A robot-addressed
unsupported request returns a rejection and must not fall through to that route.
Recognition is only a nominal command proposal; no velocity, timing, transport,
authorization, position feedback or claim of accurate displacement is supplied.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import re
import unicodedata


LOCOMOTION_EXAMPLES = (
    "G1、前へ20センチ", "ロボット、後ろへ10cm", "G1、左へ10センチ移動",
    "G1、右へ30度旋回", "G1、左に20度回転", "G1、停止",
    "G1、前進", "G1、後退", "G1、右に回って",
)
LOCOMOTION_INTENTS = frozenset({"LOCOMOTION_MOVE", "LOCOMOTION_TURN", "LOCOMOTION_STOP"})
_PREFIX = re.compile(r"^(?:g1(?![a-z0-9])|ジーワン|じーわん|ジー1|じー1|ジイワン|じいわん|ロボット|ろぼっと)(?:さん|くん|君)?(?:本体)?(?:は|を)?[、,:：]*")
_NEGATION = re.compile(r"ない|なく|なけれ|ません|せず|ずに|禁止|不要|だめ|ダメ|駄目|(?:する|動く|進む|歩く|回る|止まる)な|don't|dont|donot|mustnot")
_CONDITION = re.compile(r"もし|なら|たら|場合|とき|時に|時は|まで|してから|した後|次に|その後")
_QUESTION = re.compile(r"[?？]|(?:ですか|ますか|でしょうか|なのか|できるか|くれるか|くれる|もらえる|可能か)$")
_COMBINATION = re.compile(r"そして|それから|続いて|続けて|または|もしくは|あるいは|および|及び|かつ|それと|[;；/]|(?:前|後ろ|左|右)と(?:前|後ろ|左|右)")
_DIRECTIONS = {
    "前": "forward", "まえ": "forward", "前方": "forward",
    "後ろ": "backward", "うしろ": "backward", "後方": "backward", "後": "backward",
    "左": "left", "ひだり": "left", "左側": "left",
    "右": "right", "みぎ": "right", "右側": "right",
}
_DIRECTION_RE = "(?:" + "|".join(sorted(_DIRECTIONS, key=len, reverse=True)) + ")"
_NUMBER_RE = r"(?:[0-9]+(?:\.[0-9]+)?|[〇零一二三四五六七八九十]+)"
_UNIT_RE = r"(?:センチメートル|せんちめーとる|センチ|せんち|メートル|めーとる|cm|m|度|ど|°)"
_QUANTITY_RE = rf"(?P<number>{_NUMBER_RE})(?P<unit>{_UNIT_RE})"
_DIRECTION_FIRST = re.compile(rf"(?P<direction>{_DIRECTION_RE})(?:方向)?(?:へ|に)?(?:{_QUANTITY_RE})?(?P<verb>.*)\Z")
_QUANTITY_FIRST = re.compile(rf"{_QUANTITY_RE}(?P<direction>{_DIRECTION_RE})(?:方向)?(?:へ|に)?(?P<verb>.*)\Z")
_MOVE_GENERIC = frozenset({"移動", "移動して", "移動する", "動いて", "動く", "歩いて", "歩く", "歩行", "歩行して", "歩行する", "進んで", "進む"})
_MOVE_FORWARD = frozenset({"前進", "前進して", "前進する"})
_MOVE_BACKWARD = frozenset({"後退", "後退して", "後退する", "下がって", "下がる", "さがって", "さがる", "バック", "バックして"})
_TURN = frozenset({"旋回", "旋回して", "旋回する", "回転", "回転して", "回転する", "回って", "回る", "まわって", "まわる", "向いて", "向く", "向きを変えて", "向きを変える"})
_STOP = frozenset({"停止", "停止して", "停止する", "止まって", "止まる", "止めて", "とまって", "とまる", "ていし", "ストップ", "歩行停止", "移動停止", "動作停止"})
_DEFAULT_FORWARD = _MOVE_FORWARD | {"進んで", "進む"}
_DEFAULT_BACKWARD = _MOVE_BACKWARD
_EXPLICIT_MOVE_ACTIONS = {**{x: "forward" for x in _DEFAULT_FORWARD}, **{x: "backward" for x in _DEFAULT_BACKWARD}}
_ACTION_FIRST = re.compile(rf"(?P<action>{'|'.join(sorted(_EXPLICIT_MOVE_ACTIONS, key=len, reverse=True))})(?:{_QUANTITY_RE})?\Z")
_QUANTITY_ACTION = re.compile(rf"{_QUANTITY_RE}(?P<action>{'|'.join(sorted(_EXPLICIT_MOVE_ACTIONS, key=len, reverse=True))})\Z")
_CENTIMETRE_UNITS = frozenset({"cm", "センチ", "せんち", "センチメートル", "せんちめーとる"})
_METRE_UNITS = frozenset({"m", "メートル", "めーとる"})
_ANGLE_UNITS = frozenset({"度", "ど", "°"})
_JA_DIRECTION = {"forward": "前", "backward": "後ろ", "left": "左", "right": "右"}
_DIGITS = {c: i for i, c in enumerate("〇一二三四五六七八九")}
_DIGITS["零"] = 0


def _number(text):
    if text is None:
        return None
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", text):
        try:
            return Decimal(text)
        except InvalidOperation:
            return None
    if "十" in text:
        match = re.fullmatch(r"([一二三四五六七八九]?)十([一二三四五六七八九]?)", text)
        if not match:
            return None
        return Decimal((_DIGITS[match[1]] if match[1] else 1) * 10 + (_DIGITS[match[2]] if match[2] else 0))
    if text and all(c in _DIGITS for c in text):
        return Decimal("".join(str(_DIGITS[c]) for c in text))
    return None


def _display(value):
    return format(value.normalize(), "f")


def parse_locomotion_instruction(text):
    """Return a recognized/rejected robot request, or None for the crane route.

    Explicit クレーン/合図 wording keeps the existing crane route. Robot-prefixed
    unknown phrases never fall through. Nominal limits are 5..30 cm / 5..30 deg;
    only a movement verb can select the 10 cm / 15 deg defaults.
    """
    if not isinstance(text, str) or not 1 <= len(text) <= 500 or not text.strip():
        raise ValueError("text must contain 1..500 characters")
    if any(unicodedata.category(c) in {"Cc", "Cf"} and c not in "\n\r\t" for c in text):
        raise ValueError("text contains unsupported control characters")
    normalized = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold())
    prefix = _PREFIX.match(normalized)
    if not prefix:
        return None
    body = normalized[prefix.end():].strip("。.!！、,")
    # Leave explicit crane/sign requests to the existing strict crane parser;
    # this function must never turn a crane move into a body displacement.
    if "クレーン" in body or "くれーん" in body or "合図" in body:
        return None
    result = {"status": "rejected", "intent": None, "reason": None,
              "normalized_text": normalized, "echo_text": "", "command": None}

    def reject(reason, echo):
        result.update(reason=reason, echo_text=echo)
        return result

    if _NEGATION.search(body):
        return reject("negated", "否定や禁止を含むため、G1本体は動かしません。")
    if _CONDITION.search(body):
        return reject("conditional", "条件付きの指示は実行しません。指示は一つずつ指定してください。")
    if _QUESTION.search(body):
        return reject("question", "質問として受け付けました。G1本体の動作には変換していません。")
    if _COMBINATION.search(body):
        return reject("combined_or_ambiguous", "複数や選択式の指示は実行しません。指示は一つずつ指定してください。")
    body = re.sub(r"^(?:どうぞ|どうか)", "", body)
    body = re.sub(r"(?:を)?(?:お願いします|おねがいします)(?:ね)?$", "", body)
    body = re.sub(r"(?:ください|下さい)(?:ね)?$", "", body)
    # A terminal ね is allowed only after the phrase is otherwise parsed.
    if body.endswith("ね"):
        body = body[:-1]
    if body in _STOP:
        result.update(status="recognized", intent="LOCOMOTION_STOP", reason=None,
                      echo_text="G1本体の歩行・旋回を停止します。", command={"type": "stop"})
        return result
    direction = None
    verb = ""
    number = None
    unit = None
    for pattern in (_ACTION_FIRST, _QUANTITY_ACTION):
        match = pattern.fullmatch(body)
        if match:
            direction = _EXPLICIT_MOVE_ACTIONS[match["action"]]
            verb = match["action"]
            number, unit = match["number"], match["unit"]
            break
    if direction is None:
        for pattern in (_DIRECTION_FIRST, _QUANTITY_FIRST):
            match = pattern.fullmatch(body)
            if match:
                direction = _DIRECTIONS[match["direction"]]
                verb, number, unit = match["verb"], match["number"], match["unit"]
                break
    if direction is None:
        return reject("unsupported_phrase", "G1本体への指示を特定できません。方向と距離、または旋回方向と角度を指定してください。")
    used_default = number is None
    value = _number(number)
    if number is not None and value is None:
        return reject("invalid_number", "距離や角度の数値を読み取れませんでした。")
    is_turn = unit in _ANGLE_UNITS or verb in _TURN
    if is_turn:
        if direction not in ("left", "right") or (verb and verb not in _TURN) or (unit is not None and unit not in _ANGLE_UNITS):
            return reject("direction_or_unit_mismatch", "旋回は左右の方向と角度で指定してください。")
        if used_default and verb not in _TURN:
            return reject("missing_action", "旋回する動作と方向を指定してください。")
        angle = Decimal(15) if used_default else value
        if not Decimal(5) <= angle <= Decimal(30):
            return reject("angle_out_of_range", "旋回角度は5度から30度で指定してください。指定値は変更していません。")
        result.update(status="recognized", intent="LOCOMOTION_TURN", reason=None,
            command={"type": "turn", "direction": direction, "angle_deg": float(angle),
                     "approximate": True, "used_default": used_default},
            echo_text=f"G1本体が{_JA_DIRECTION[direction]}へ約{_display(angle)}度旋回します。角度は目安です。")
        return result
    if verb and verb not in _MOVE_GENERIC | _MOVE_FORWARD | _MOVE_BACKWARD:
        return reject("unsupported_phrase", "G1本体への移動指示を特定できませんでした。")
    if (verb in _MOVE_FORWARD and direction != "forward") or (verb in _MOVE_BACKWARD and direction != "backward"):
        return reject("direction_or_unit_mismatch", "方向と動作が一致していないため実行しません。")
    if used_default and not verb:
        return reject("missing_action", "方向だけでは動かしません。距離または移動する動作を指定してください。")
    if used_default:
        distance = Decimal("0.10")
    elif unit in _CENTIMETRE_UNITS:
        distance = value / 100
    elif unit in _METRE_UNITS:
        distance = value
    else:
        return reject("direction_or_unit_mismatch", "移動距離はセンチまたはメートルで指定してください。")
    if not Decimal("0.05") <= distance <= Decimal("0.30"):
        return reject("distance_out_of_range", "移動距離は5センチから30センチで指定してください。指定値は変更していません。")
    result.update(status="recognized", intent="LOCOMOTION_MOVE", reason=None,
        command={"type": "move", "direction": direction, "distance_m": float(distance),
                 "approximate": True, "used_default": used_default},
        echo_text=f"G1本体が{_JA_DIRECTION[direction]}へ約{_display(distance * 100)}センチ移動します。距離は目安です。")
    return result
