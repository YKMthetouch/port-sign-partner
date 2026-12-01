"""Closed vocabulary for crane-support instructions; no device or model access.

Recognizing an instruction does not authorize machinery or supply a robot motion.
Only whole, supported phrases are accepted. Negation, alternatives, questions,
conditions and combined instructions never become an executable interpretation.
"""
from __future__ import annotations

from copy import deepcopy
import re
import unicodedata


MAX_COMMAND_TEXT = 500
COMMAND_CATALOG = {
    "MOVE_LEFT": {"label_ja": "左への水平移動", "example_utterance": "左へ移動",
        "aliases": ("左", "ひだり", "左へ", "左に", "左移動", "左へ移動", "左に移動", "左への移動", "左に動いて", "左へ動いて",
                    "左方向", "水平移動左", "横移動左", "左へ水平移動", "左に水平移動", "左へ横移動", "左に横移動",
                    "左へ動かして", "左に動かして", "左へ移動させて", "左に移動させて")},
    "MOVE_RIGHT": {"label_ja": "右への水平移動", "example_utterance": "右へ移動",
        "aliases": ("右", "みぎ", "右へ", "右に", "右移動", "右へ移動", "右に移動", "右への移動", "右に動いて", "右へ動いて",
                    "右方向", "水平移動右", "横移動右", "右へ水平移動", "右に水平移動", "右へ横移動", "右に横移動",
                    "右へ動かして", "右に動かして", "右へ移動させて", "右に移動させて")},
    "HOIST_UP": {"label_ja": "巻き上げ", "example_utterance": "巻き上げ",
        "aliases": ("巻き上げ", "まきあげ", "巻上げ", "巻き上げて", "巻上げて", "巻き上げる", "巻上", "巻き上げ開始",
                    "荷を上げて", "荷物を上げて", "荷を上げる", "ホイストアップ")},
    "HOIST_DOWN": {"label_ja": "巻き下げ", "example_utterance": "巻き下げ",
        "aliases": ("巻き下げ", "まきさげ", "巻下げ", "巻き下げて", "巻下げて", "巻き下げる", "巻下", "巻き下げ開始",
                    "巻き下ろし", "巻下ろし", "巻き下ろして", "荷を下げて", "荷物を下げて", "荷を下げる", "ホイストダウン")},
    "STOP": {"label_ja": "停止", "example_utterance": "停止",
        "aliases": ("停止", "ていし", "止まれ", "とまれ", "止まって", "止めて", "ストップ", "作業停止", "一時停止",
                    "中止", "中断", "やめて", "作業を停止", "作業を止めて")},
    "EMERGENCY_STOP": {"label_ja": "非常停止", "example_utterance": "非常停止",
        "aliases": ("非常停止", "ひじょうていし", "緊急停止", "きんきゅうていし", "緊急ストップ", "急停止", "エマージェンシーストップ", "emergency stop", "e-stop")},
    "WORK_COMPLETE": {"label_ja": "作業完了", "example_utterance": "作業完了",
        "aliases": ("作業完了", "さぎょうかんりょう", "作業終了", "完了", "終了", "終わり", "おわり", "作業おわり", "作業を終了", "作業が完了", "作業を完了")},
}
INTENTS = frozenset(COMMAND_CATALOG)
STOP_INTENTS = frozenset({"STOP", "EMERGENCY_STOP"})
APPLICATION_STOP_PHRASES = frozenset({"ロボット停止", "ロボットを停止", "ロボットを止めて",
    "アプリ停止", "アプリを停止", "アプリを止めて", "再生を中止", "再生停止", "動作を中断",
    "動作を止めて", "全部止めて", "中止", "中断", "やめて"})
COMMAND_PHRASES = tuple(dict.fromkeys(phrase for entry in COMMAND_CATALOG.values() for phrase in entry["aliases"]))
_IDENTIFIER = re.compile(r"[A-Za-z0-9_.:-]{1,128}\Z")
_NEGATION = re.compile(r"ない|なく|ません|不要|禁止|せず|ずに|じゃなく|ではなく|違う|だめ|ダメ|駄目|"
                       r"(?:する|行く|動く|動かす|上げる|下げる)な(?:$|[、。])|don't|dont|donot|mustnot")
_CONDITION = re.compile(r"もし|場合|なら|たら|ときは|時は")
_QUESTION = re.compile(r"[?？]|(?:ですか|ますか|でしょうか|なのか|できるか|できますか)$")


def _compact(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold())


_ALIASES = {_compact(alias): intent for intent, entry in COMMAND_CATALOG.items()
            for alias in (*entry["aliases"], intent)}


def get_command_catalog(*,signal_stop_motions=False):
    return [{"intent": intent, **deepcopy(entry), "aliases": list(entry["aliases"]),
             "motion_available": False, "effect": "trained_motion_request" if signal_stop_motions else
             "application_stop_only" if intent in STOP_INTENTS else "motion_unavailable"}
            for intent, entry in COMMAND_CATALOG.items()]


def is_application_stop(text):
    phrase = _compact(text).strip("、,。.!！:：")
    phrase = re.sub(r"(?:してください|お願いします|ください)$", "", phrase)
    return phrase in {_compact(value) for value in APPLICATION_STOP_PHRASES}


def normalize_command_request(payload):
    if not isinstance(payload, dict) or set(payload) != {"text", "source", "utterance_id"}:
        raise ValueError("Command requires exactly text, source and utterance_id")
    text = payload["text"]
    if not isinstance(text, str) or not 1 <= len(text) <= MAX_COMMAND_TEXT or not text.strip():
        raise ValueError("text must contain 1..500 characters")
    if any(unicodedata.category(char) in {"Cc", "Cf"} and char not in "\n\r\t" for char in text):
        raise ValueError("text contains unsupported control characters")
    if payload["source"] not in ("text", "voice"):
        raise ValueError("source must be text or voice")
    if not isinstance(payload["utterance_id"], str) or not _IDENTIFIER.fullmatch(payload["utterance_id"]):
        raise ValueError("utterance_id must be an ASCII identifier of 1..128 characters")
    return {"text": text.strip(), "source": payload["source"], "utterance_id": payload["utterance_id"]}


def parse_instruction(text):
    """Parse an explicit command, never free-form plans or conditional actions."""
    normalized = normalize_command_request({"text": text, "source": "text", "utterance_id": "parse"})["text"]
    compact = _compact(normalized)
    result = {"status": "rejected", "intent": None, "reason": None,
              "normalized_text": compact, "candidate_intents": [], "echo_text": ""}

    def reject(reason, message):
        result.update(reason=reason, echo_text=message)
        return result

    if _NEGATION.search(compact):
        return reject("negated", "否定や禁止を含む指示のため実行しません。実行したい合図を一つだけ指定してください。")
    if _CONDITION.search(compact):
        return reject("conditional", "条件付きの指示は実行しません。今の指示を一つだけ指定してください。")
    if _QUESTION.search(compact.rstrip("。.!！")):
        return reject("question", "質問として受け付けました。動作指示には変換していません。")
    phrase = compact.strip("、,。.!！:：")
    phrase = re.sub(r"^(?:g1|ロボット)(?:さん|くん|ちゃん)?[、,:：]*", "", phrase)
    phrase = re.sub(r"^クレーン(?:を|の)", "", phrase)
    # These are command wrappers only; arbitrary leading/trailing text is rejected.
    phrase = re.sub(r"^(?:どうぞ|どうか)", "", phrase)
    for _ in range(3):
        if phrase in _ALIASES:
            break
        shortened = re.sub(r"(?:してくださいね|してください|して下さい|をお願いします|お願いします|お願い|ください|下さい|してね|してよ|して|です)$", "", phrase)
        if shortened == phrase:
            break
        phrase = shortened
    phrase = re.sub(r"(?:の合図|合図)$", "", phrase)
    intent = _ALIASES.get(phrase)
    if intent:
        result.update(status="recognized", intent=intent, reason=None, candidate_intents=[intent],
                      echo_text=f"{COMMAND_CATALOG[intent]['label_ja']}の指示を受け付けました。")
        return result
    # Hints explain rejection; substring matches are never dispatched.
    candidates = {intent for alias, intent in _ALIASES.items() if alias and alias in phrase}
    if "EMERGENCY_STOP" in candidates:
        candidates.discard("STOP")  # Stop is a lexical part of emergency stop.
    result["candidate_intents"] = sorted(candidates)
    if len(candidates) > 1:
        return reject("ambiguous", "複数の合図が含まれるため実行しません。指示は一つずつ指定してください。")
    return reject("unsupported_phrase", "対応する指示を特定できません。左右移動、巻き上げ、巻き下げ、停止、非常停止、作業完了から指定してください。")
